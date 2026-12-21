//! Persistent core-pinned thread pool for heterogeneous ARM64 big.LITTLE execution.
//!
//! Uses cache-coherent atomic epoch/completion barriers (`SeqCst`/`Acquire`/`Release`)
//! with brief active spinning before Condvar parking so hot inference/GEMV/GEMM barriers
//! avoid Mutex contention, while pinning each worker via `sched_setaffinity(2)`.

use std::cell::UnsafeCell;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

use serde::Serialize;

#[cfg(target_arch = "aarch64")]
const SPIN_PAUSE_ITERS: u32 = 32_768;
#[cfg(not(target_arch = "aarch64"))]
const SPIN_PAUSE_ITERS: u32 = 4_096;

#[derive(Debug, Clone, Serialize)]
pub struct PoolAffinityStats {
    pub worker_count: usize,
    pub target_cores: Vec<usize>,
    pub pinned_workers: usize,
    pub observed_cpus: Vec<Option<usize>>,
}

struct JobSlot {
    fn_call: Option<unsafe fn(*const (), usize, usize)>,
    env_ptr: usize,
}

struct SharedState {
    // Advisory only. Job publication and completion still use epoch and pending_workers.
    conserve: AtomicBool,
    epoch: AtomicU64,
    shutdown: AtomicBool,
    pending_workers: AtomicUsize,
    parked_workers: AtomicUsize,
    caller_parked: AtomicBool,
    job: UnsafeCell<JobSlot>,
    work_mu: Mutex<()>,
    cv_work: Condvar,
    done_mu: Mutex<()>,
    cv_done: Condvar,
}

// SAFETY: `job` is written only while `pending_workers == 0` under `exec_lock` before
// publishing `epoch` with `Release`/`SeqCst`, and read-only by workers while `pending_workers > 0`.
unsafe impl Sync for SharedState {}

pub struct ClusterPool {
    target_cores: Vec<usize>,
    caller_participates: bool,
    pub(crate) narrow_k_quant_decode: bool,
    pub(crate) k_prefill_tiles: bool,
    shared: Arc<SharedState>,
    pinned_count: Arc<AtomicUsize>,
    observed_cpus: Vec<Arc<AtomicUsize>>,
    exec_lock: Mutex<()>,
    handles: Vec<JoinHandle<()>>,
}

impl SharedState {
    #[inline]
    fn spin_limit(&self) -> u32 {
        if self.conserve.load(Ordering::Relaxed) {
            SPIN_PAUSE_ITERS / 4
        } else {
            SPIN_PAUSE_ITERS
        }
    }
}

impl ClusterPool {
    /// Park idle workers sooner under pressure without slowing active kernels.
    pub(crate) fn conserve_idle_cycles(&self, enabled: bool) {
        self.shared.conserve.store(enabled, Ordering::Relaxed);
    }

    #[cfg(target_arch = "x86_64")]
    pub(crate) fn is_inference(&self) -> bool {
        self.caller_participates
    }

    /// Spawn one persistent worker thread per requested logical CPU ID and pin affinity.
    pub fn new(target_cores: &[usize]) -> Self {
        Self::build(target_cores, false)
    }

    pub(crate) fn for_inference(
        target_cores: &[usize],
        narrow_k_quant_decode: bool,
        k_prefill_tiles: bool,
    ) -> Self {
        let mut pool = Self::build(
            target_cores,
            cfg!(any(
                all(
                    target_arch = "aarch64",
                    any(target_os = "android", target_os = "linux")
                ),
                target_arch = "x86_64"
            )),
        );
        pool.narrow_k_quant_decode = narrow_k_quant_decode;
        pool.k_prefill_tiles = k_prefill_tiles;
        pool
    }

    fn build(target_cores: &[usize], caller_participates: bool) -> Self {
        let cores = if target_cores.is_empty() {
            vec![0]
        } else {
            target_cores.to_vec()
        };
        let worker_count = cores.len();
        let shared = Arc::new(SharedState {
            conserve: AtomicBool::new(false),
            epoch: AtomicU64::new(0),
            shutdown: AtomicBool::new(false),
            pending_workers: AtomicUsize::new(0),
            parked_workers: AtomicUsize::new(0),
            caller_parked: AtomicBool::new(false),
            job: UnsafeCell::new(JobSlot {
                fn_call: None,
                env_ptr: 0,
            }),
            work_mu: Mutex::new(()),
            cv_work: Condvar::new(),
            done_mu: Mutex::new(()),
            cv_done: Condvar::new(),
        });

        let pinned_count = Arc::new(AtomicUsize::new(0));
        let ready_count = Arc::new(AtomicUsize::new(0));
        let mut observed_cpus = Vec::with_capacity(worker_count);
        let mut handles = Vec::with_capacity(worker_count);

        for (worker_idx, &core_id) in cores.iter().enumerate() {
            if caller_participates && worker_idx == 0 {
                observed_cpus.push(Arc::new(AtomicUsize::new(usize::MAX)));
                continue;
            }
            let shared_w = Arc::clone(&shared);
            let pinned_w = Arc::clone(&pinned_count);
            let ready_w = Arc::clone(&ready_count);
            let cpu_slot = Arc::new(AtomicUsize::new(usize::MAX));
            let cpu_slot_w = Arc::clone(&cpu_slot);
            observed_cpus.push(cpu_slot);

            let handle = thread::Builder::new()
                .name(format!("pnpu-cpu{core_id}"))
                .spawn(move || {
                    if pin_current_thread_to_core(core_id) {
                        pinned_w.fetch_add(1, Ordering::Relaxed);
                    }
                    if let Some(cpu) = current_cpu_id() {
                        cpu_slot_w.store(cpu, Ordering::Relaxed);
                    }
                    ready_w.fetch_add(1, Ordering::Release);

                    let mut seen_epoch = 0u64;
                    loop {
                        // Lock-free atomic spin wait before falling back to Condvar sleep.
                        let limit = shared_w.spin_limit();
                        let mut spin = 0u32;
                        loop {
                            if shared_w.shutdown.load(Ordering::Acquire) {
                                return;
                            }
                            let cur = shared_w.epoch.load(Ordering::Acquire);
                            if cur != seen_epoch {
                                seen_epoch = cur;
                                break;
                            }
                            if spin >= limit {
                                shared_w.parked_workers.fetch_add(1, Ordering::SeqCst);
                                {
                                    let mut guard = shared_w.work_mu.lock().unwrap();
                                    while !shared_w.shutdown.load(Ordering::SeqCst)
                                        && shared_w.epoch.load(Ordering::SeqCst) == seen_epoch
                                    {
                                        guard = shared_w.cv_work.wait(guard).unwrap();
                                    }
                                }
                                shared_w.parked_workers.fetch_sub(1, Ordering::Release);
                                if shared_w.shutdown.load(Ordering::Acquire) {
                                    return;
                                }
                                seen_epoch = shared_w.epoch.load(Ordering::Acquire);
                                break;
                            }
                            spin += 1;
                            std::hint::spin_loop();
                        }

                        let (frame_fn, frame_env) = unsafe {
                            let slot = &*shared_w.job.get();
                            (slot.fn_call, slot.env_ptr)
                        };

                        if let Some(f) = frame_fn {
                            let _ =
                                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
                                    f(frame_env as *const (), worker_idx, worker_count);
                                }));
                            if let Some(cpu) = current_cpu_id() {
                                cpu_slot_w.store(cpu, Ordering::Relaxed);
                            }
                        }

                        if shared_w.pending_workers.fetch_sub(1, Ordering::SeqCst) == 1
                            && shared_w.caller_parked.load(Ordering::SeqCst)
                        {
                            let _guard = shared_w.done_mu.lock().unwrap();
                            shared_w.cv_done.notify_all();
                        }
                    }
                })
                .expect("failed to spawn pocketnpu worker thread");
            handles.push(handle);
        }

        while ready_count.load(Ordering::Acquire) < handles.len() {
            std::hint::spin_loop();
        }

        Self {
            target_cores: cores,
            caller_participates,
            narrow_k_quant_decode: false,
            k_prefill_tiles: false,
            shared,
            pinned_count,
            observed_cpus,
            exec_lock: Mutex::new(()),
            handles,
        }
    }

    pub fn worker_count(&self) -> usize {
        self.target_cores.len()
    }

    pub fn affinity_stats(&self) -> PoolAffinityStats {
        PoolAffinityStats {
            worker_count: self.target_cores.len(),
            target_cores: self.target_cores.clone(),
            pinned_workers: self.pinned_count.load(Ordering::Relaxed),
            observed_cpus: self
                .observed_cpus
                .iter()
                .map(|slot| {
                    let v = slot.load(Ordering::Relaxed);
                    if v == usize::MAX {
                        None
                    } else {
                        Some(v)
                    }
                })
                .collect(),
        }
    }

    /// Execute `job(worker_idx, num_workers)` synchronously across all workers in the pool.
    pub fn execute<F>(&self, job: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        if self.target_cores.len() <= 1 {
            job(0, 1);
            return;
        }

        let dispatch_guard = self.exec_lock.lock().unwrap();
        let worker_count = self.target_cores.len();

        unsafe fn invoke<F: Fn(usize, usize) + Sync>(env: *const (), idx: usize, count: usize) {
            let f = &*(env as *const F);
            f(idx, count);
        }

        unsafe {
            let slot = &mut *self.shared.job.get();
            slot.fn_call = Some(invoke::<F>);
            slot.env_ptr = (&job as *const F) as usize;
        }

        self.shared
            .pending_workers
            .store(self.handles.len(), Ordering::SeqCst);
        self.shared.epoch.fetch_add(1, Ordering::SeqCst);
        if self.shared.parked_workers.load(Ordering::SeqCst) > 0 {
            let _guard = self.shared.work_mu.lock().unwrap();
            self.shared.cv_work.notify_all();
        }

        // Keep the borrowed job frame alive until every background worker has returned,
        // including when the caller's row partition panics.
        let caller_result = if self.caller_participates {
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| job(0, worker_count)))
        } else {
            Ok(())
        };

        let limit = self.shared.spin_limit();
        let mut spin = 0u32;
        while self.shared.pending_workers.load(Ordering::Acquire) > 0 {
            if spin < limit {
                spin += 1;
                std::hint::spin_loop();
                continue;
            }
            self.shared.caller_parked.store(true, Ordering::SeqCst);
            {
                let mut guard = self.shared.done_mu.lock().unwrap();
                while self.shared.pending_workers.load(Ordering::SeqCst) > 0 {
                    guard = self.shared.cv_done.wait(guard).unwrap();
                }
            }
            self.shared.caller_parked.store(false, Ordering::Release);
        }

        unsafe {
            let slot = &mut *self.shared.job.get();
            slot.fn_call = None;
            slot.env_ptr = 0;
        }
        drop(dispatch_guard);
        if let Err(payload) = caller_result {
            std::panic::resume_unwind(payload);
        }
    }

    /// Execute `job(worker_idx, range)` across `workers`, automatically switching heterogeneous
    /// multi-cluster pools (`workers > 2` with non-uniform weights) to cache-aligned dynamic work
    /// stealing so fast big cores never stall at barriers waiting on straggling efficiency cores.
    pub fn execute_weighted<F>(&self, total_items: usize, weights: &[u32], job: F)
    where
        F: Fn(usize, Range<usize>) + Sync,
    {
        let workers = self.worker_count();
        let first_w = weights.first().copied().unwrap_or(100);
        let is_heterogeneous =
            workers > 2 && (0..workers).any(|i| weights.get(i).copied().unwrap_or(100) != first_w);
        if is_heterogeneous && total_items >= workers * 16 {
            self.execute_dynamic_aligned(total_items, 4, job);
            return;
        }
        if workers <= 32 {
            let mut stack_ranges: [Range<usize>; 32] = std::array::from_fn(|_| 0..0);
            fill_weighted_ranges(total_items, workers, weights, &mut stack_ranges[..workers]);
            self.execute(|idx, _| {
                let r = &stack_ranges[idx];
                if !r.is_empty() {
                    job(idx, r.clone());
                }
            });
            return;
        }
        let ranges = split_weighted_ranges(total_items, workers, weights);
        self.execute(|idx, _| {
            let r = ranges[idx].clone();
            if !r.is_empty() {
                job(idx, r);
            }
        });
    }

    /// Dynamic chunked work stealing with `chunk_align`-aligned ranges (`4` preserves vec_dot4 fast path).
    pub fn execute_dynamic_aligned<F>(&self, total_items: usize, chunk_align: usize, job: F)
    where
        F: Fn(usize, Range<usize>) + Sync,
    {
        if total_items == 0 {
            return;
        }
        let workers = self.worker_count();
        if workers <= 1 {
            job(0, 0..total_items);
            return;
        }
        let align = chunk_align.max(1);
        let raw_chunk = if self.narrow_k_quant_decode {
            (total_items / (workers * 32)).clamp(4, 64)
        } else {
            (total_items / (workers * 6)).max(16)
        };
        let chunk = raw_chunk.div_ceil(align) * align;
        let next = AtomicUsize::new(0);
        self.execute(|idx, _| loop {
            let start = next.fetch_add(chunk, Ordering::Relaxed);
            if start >= total_items {
                break;
            }
            let end = start.saturating_add(chunk).min(total_items);
            job(idx, start..end);
        });
    }
}

impl Drop for ClusterPool {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::SeqCst);
        self.shared.epoch.fetch_add(1, Ordering::SeqCst);
        {
            let _guard = self.shared.work_mu.lock().unwrap();
            self.shared.cv_work.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

fn fill_weighted_ranges(
    total_items: usize,
    workers: usize,
    weights: &[u32],
    out: &mut [Range<usize>],
) {
    if workers == 0 {
        return;
    }
    let total_weight: u64 = (0..workers)
        .map(|i| weights.get(i).copied().unwrap_or(100).max(1) as u64)
        .sum::<u64>()
        .max(1);
    let mut start = 0usize;
    let mut weight_prefix = 0u64;

    // Normalize using cumulative fractional boundaries so zero items are lost or duplicated.
    for (i, slot) in out.iter_mut().enumerate().take(workers) {
        let w = weights.get(i).copied().unwrap_or(100).max(1) as u64;
        weight_prefix += w;
        let end = if i + 1 == workers {
            total_items
        } else {
            ((total_items as u128 * weight_prefix as u128) / total_weight as u128) as usize
        };
        let clamped_end = end.max(start).min(total_items);
        *slot = start..clamped_end;
        start = clamped_end;
    }
}

/// Partition `0..total_items` contiguously across `workers` proportional to `weights`.
pub fn split_weighted_ranges(
    total_items: usize,
    workers: usize,
    weights: &[u32],
) -> Vec<Range<usize>> {
    let mut ranges = vec![0..0; workers];
    fill_weighted_ranges(total_items, workers, weights, &mut ranges);
    ranges
}

#[cfg(any(target_os = "linux", target_os = "android"))]
#[allow(clippy::unnecessary_cast)]
fn pin_current_thread_to_core(core_id: usize) -> bool {
    if core_id >= libc::CPU_SETSIZE as usize {
        return false;
    }
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut set);
        libc::CPU_SET(core_id, &mut set);
        libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set) == 0
    }
}

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetCurrentThread() -> isize;
    fn SetThreadAffinityMask(thread: isize, mask: usize) -> usize;
    fn GetCurrentProcessorNumber() -> u32;
    fn GetSystemCpuSetInformation(
        buffer: *mut u8,
        size: u32,
        written: *mut u32,
        process: isize,
        flags: u32,
    ) -> i32;
}

// Return one logical CPU per performance core for single-token decode
// and all performance threads for long prompt tiles. Leave custom,
// restricted and multi-group plans alone.
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
pub(crate) fn performance_cores(allowed: &[usize]) -> Option<(Vec<usize>, Vec<usize>)> {
    if allowed.len() > 64 || !allowed.iter().copied().eq(0..allowed.len()) {
        return None;
    }
    let mut storage = [0u64; 512];
    let mut written = 0;
    let capacity = std::mem::size_of_val(&storage);
    // SAFETY: storage is 8-byte aligned and sized in bytes for this call.
    if unsafe {
        GetSystemCpuSetInformation(
            storage.as_mut_ptr().cast(),
            capacity as u32,
            &mut written,
            0,
            0,
        )
    } == 0
        || written as usize > capacity
    {
        return None;
    }
    let mut bytes =
        unsafe { std::slice::from_raw_parts(storage.as_ptr().cast::<u8>(), written as usize) };
    let mut cpus = Vec::new();
    while !bytes.is_empty() {
        // SYSTEM_CPU_SET_INFORMATION has a variable stride, followed by
        // group, logical processor, core and efficiency class at 12/14/15/18.
        let size = u32::from_le_bytes(bytes.get(..4)?.try_into().ok()?) as usize;
        let entry = bytes.get(..size)?;
        if size < 20 || entry[4..8] != [0; 4] || entry[12..14] != [0; 2] {
            return None;
        }
        cpus.push((entry[14] as usize, entry[15], entry[18]));
        bytes = &bytes[size..];
    }
    if cpus.len() != allowed.len() || cpus.iter().any(|c| !allowed.contains(&c.0)) {
        return None;
    }
    let best = cpus.iter().map(|c| c.2).max()?;
    if cpus.iter().all(|c| c.2 == best) {
        return None;
    }
    select_performance_threads(&cpus, best)
}

#[cfg(any(test, all(target_os = "windows", target_arch = "x86_64")))]
fn select_performance_threads(
    cpus: &[(usize, u8, u8)],
    best: u8,
) -> Option<(Vec<usize>, Vec<usize>)> {
    let mut seen = [false; 256];
    let mut cores = Vec::new();
    let mut threads = Vec::new();
    for &(cpu, id, class) in cpus {
        if class != best {
            continue;
        }
        threads.push(cpu);
        if !std::mem::replace(&mut seen[id as usize], true) {
            cores.push(cpu);
        }
    }
    (cores.len() >= 2).then_some((cores, threads))
}
// On Linux x86-64, respect `sched_getaffinity`, keep one logical CPU per physical
// core for single-token decode (avoiding SMT contention on bandwidth-bound GEMV),
// and keep all allowed logical CPUs for wide prompt prefill.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[allow(clippy::unnecessary_cast)]
pub(crate) fn linux_allowed_x86_threads(cores: &[usize]) -> Option<(Vec<usize>, Vec<usize>)> {
    let mut allowed = Vec::with_capacity(cores.len());
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        if libc::sched_getaffinity(0, std::mem::size_of_val(&set), &mut set) != 0 {
            return None;
        }
        for &c in cores {
            if c < libc::CPU_SETSIZE as usize && libc::CPU_ISSET(c, &set) {
                allowed.push(c);
            }
        }
    }
    if allowed.is_empty() {
        return None;
    }
    let mut seen_phys = std::collections::BTreeSet::new();
    let mut decode = Vec::with_capacity(allowed.len());
    for &cpu in &allowed {
        let base = format!("/sys/devices/system/cpu/cpu{cpu}/topology");
        let pkg = std::fs::read_to_string(format!("{base}/physical_package_id"))
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .unwrap_or(0);
        let core_id = std::fs::read_to_string(format!("{base}/core_id"))
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok());
        match core_id {
            Some(cid) => {
                if seen_phys.insert((pkg, cid)) {
                    decode.push(cpu);
                }
            }
            None => decode.push(cpu),
        }
    }
    if decode.is_empty() {
        return None;
    }
    Some((decode, allowed))
}

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
fn bind_windows(core: usize) -> Option<usize> {
    if core >= usize::BITS as usize {
        return None;
    }
    // The kernel rejects masks outside the process affinity.
    let old = unsafe { SetThreadAffinityMask(GetCurrentThread(), 1usize << core) };
    (old != 0).then_some(old)
}
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
fn pin_current_thread_to_core(core_id: usize) -> bool {
    bind_windows(core_id).is_some()
}
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
fn current_cpu_id() -> Option<usize> {
    Some(unsafe { GetCurrentProcessorNumber() } as usize)
}

#[cfg(not(any(
    target_os = "linux",
    target_os = "android",
    all(target_os = "windows", target_arch = "x86_64")
)))]
fn pin_current_thread_to_core(_core_id: usize) -> bool {
    false
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn current_cpu_id() -> Option<usize> {
    let cpu = unsafe { libc::sched_getcpu() };
    if cpu >= 0 {
        Some(cpu as usize)
    } else {
        None
    }
}

#[cfg(not(any(
    target_os = "linux",
    target_os = "android",
    all(target_os = "windows", target_arch = "x86_64")
)))]
fn current_cpu_id() -> Option<usize> {
    None
}

/// Limits only the calling thread, and restores its original mask on every exit path.
pub(crate) struct DecodeAffinity {
    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    previous: usize,
    #[cfg(all(
        any(target_arch = "aarch64", target_arch = "x86_64"),
        any(target_os = "android", target_os = "linux")
    ))]
    previous: libc::cpu_set_t,
    _thread_local: std::marker::PhantomData<std::rc::Rc<()>>,
}

impl DecodeAffinity {
    #[allow(clippy::unnecessary_cast)]
    pub(crate) fn bind(core: Option<&usize>) -> Option<Self> {
        #[cfg(all(
            any(target_arch = "aarch64", target_arch = "x86_64"),
            any(target_os = "android", target_os = "linux")
        ))]
        unsafe {
            let core = *core?;
            let mut previous: libc::cpu_set_t = std::mem::zeroed();
            if core >= libc::CPU_SETSIZE as usize
                || libc::sched_getaffinity(0, std::mem::size_of_val(&previous), &mut previous) != 0
                || !libc::CPU_ISSET(core, &previous)
                || !pin_current_thread_to_core(core)
            {
                return None;
            }
            Some(Self {
                previous,
                _thread_local: std::marker::PhantomData,
            })
        }
        #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
        {
            Some(Self {
                previous: bind_windows(*core?)?,
                _thread_local: std::marker::PhantomData,
            })
        }
        #[cfg(not(any(
            all(target_os = "windows", target_arch = "x86_64"),
            all(
                any(target_arch = "aarch64", target_arch = "x86_64"),
                any(target_os = "android", target_os = "linux")
            )
        )))]
        {
            let _ = core;
            None
        }
    }
}
impl Drop for DecodeAffinity {
    fn drop(&mut self) {
        #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
        unsafe {
            SetThreadAffinityMask(GetCurrentThread(), self.previous);
        }
        #[cfg(all(
            any(target_arch = "aarch64", target_arch = "x86_64"),
            any(target_os = "android", target_os = "linux")
        ))]
        unsafe {
            libc::sched_setaffinity(0, std::mem::size_of_val(&self.previous), &self.previous);
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn hybrid_cpu_selection_keeps_siblings_for_prompt_only() {
        let topology = [
            (0, 0, 0),
            (1, 1, 1),
            (2, 2, 1),
            (3, 1, 1),
            (4, 2, 1),
            (5, 3, 0),
        ];
        assert_eq!(
            super::select_performance_threads(&topology, 1),
            Some((vec![1, 2], vec![1, 2, 3, 4]))
        );
        assert!(super::select_performance_threads(&topology[..2], 1).is_none());
    }

    use super::*;

    #[test]
    fn idle_policy_switch_preserves_partitions() {
        let pool = ClusterPool::build(&[0, 1], true);
        let sum = AtomicUsize::new(0);
        for i in 0..128 {
            pool.conserve_idle_cycles(i % 2 == 0);
            assert_eq!(
                pool.shared.spin_limit(),
                if i % 2 == 0 {
                    SPIN_PAUSE_ITERS / 4
                } else {
                    SPIN_PAUSE_ITERS
                }
            );
            pool.execute_weighted(127, &[1, 1], |_, r| {
                sum.fetch_add(r.len(), Ordering::Relaxed);
            });
        }
        assert_eq!(sum.load(Ordering::Relaxed), 128 * 127);
    }

    #[test]
    fn caller_and_workers_complete_each_partition_even_after_an_unwind() {
        let pool = ClusterPool::build(&[0, 1], true);
        let caller = thread::current().id();
        let completions = [AtomicUsize::new(0), AtomicUsize::new(0)];
        let failure = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pool.execute(|index, _| {
                if index == 0 {
                    panic!("test caller unwind");
                }
                completions[index].fetch_add(1, Ordering::Relaxed);
            });
        }));
        assert!(failure.is_err());
        assert_eq!(completions[1].load(Ordering::Relaxed), 1);
        pool.execute_weighted(1024, &[1, 1], |index, range| {
            assert_eq!(index == 0, thread::current().id() == caller);
            completions[index].fetch_add(range.len(), Ordering::Relaxed);
        });
        assert_eq!(completions[0].load(Ordering::Relaxed), 512);
        assert_eq!(completions[1].load(Ordering::Relaxed), 513);
    }

    #[cfg(all(
        target_arch = "aarch64",
        any(target_os = "android", target_os = "linux")
    ))]
    #[test]
    #[allow(clippy::unnecessary_cast)]
    fn affinity_scope_restores_callers_allowed_cpus() {
        let mask = || unsafe {
            let mut set: libc::cpu_set_t = std::mem::zeroed();
            assert_eq!(
                libc::sched_getaffinity(0, std::mem::size_of_val(&set), &mut set),
                0
            );
            (0..libc::CPU_SETSIZE as usize)
                .filter(|&i| libc::CPU_ISSET(i, &set))
                .collect::<Vec<_>>()
        };
        let before = mask();
        let current = current_cpu_id().unwrap();
        {
            let _guard = DecodeAffinity::bind(Some(&current)).expect("bind current CPU");
            assert_eq!(mask(), [current]);
        }
        assert_eq!(mask(), before);
    }

    #[test]
    fn weighted_ranges_cover_entire_iteration_space() {
        let weights = [218, 218, 94, 94, 94, 94, 94, 94];
        let ranges = split_weighted_ranges(2048, 8, &weights);
        assert_eq!(ranges.len(), 8);
        assert_eq!(ranges.first().unwrap().start, 0);
        assert_eq!(ranges.last().unwrap().end, 2048);
        for pair in ranges.windows(2) {
            assert_eq!(pair[0].end, pair[1].start);
        }
        let big_rows = ranges[0].len();
        let little_rows = ranges[2].len();
        assert!(big_rows > little_rows * 2);
    }

    #[test]
    fn pool_executes_repeated_weighted_dispatches_accurately() {
        let pool = ClusterPool::new(&[0, 1, 2, 3]);
        let mut data = vec![0usize; 1024];
        let data_addr = data.as_mut_ptr() as usize;

        for round in 1..=5 {
            pool.execute_weighted(1024, &[200, 200, 100, 100], |_worker, range| {
                let ptr = data_addr as *mut usize;
                for idx in range {
                    unsafe {
                        *ptr.add(idx) += round;
                    }
                }
            });
        }

        assert!(data.iter().all(|&v| v == 15));
    }

    #[test]
    fn dynamic_work_stealing_avoids_straggler_blocking_and_covers_all_items() {
        let pool = ClusterPool::new(&[0, 1, 2, 3]);
        let seen: Vec<AtomicUsize> = (0..1024).map(|_| AtomicUsize::new(0)).collect();
        let fast_count = AtomicUsize::new(0);
        let slow_count = AtomicUsize::new(0);

        pool.execute_weighted(1024, &[400, 400, 100, 100], |worker, range| {
            if worker == 3 {
                // Simulate throttled efficiency core stalling on a chunk while fast workers steal rest.
                std::thread::sleep(std::time::Duration::from_millis(12));
                slow_count.fetch_add(range.len(), Ordering::Relaxed);
            } else {
                fast_count.fetch_add(range.len(), Ordering::Relaxed);
            }
            for idx in range {
                seen[idx].fetch_add(1, Ordering::Relaxed);
            }
        });

        assert!(seen.iter().all(|c| c.load(Ordering::Relaxed) == 1));
        assert!(fast_count.load(Ordering::Relaxed) > slow_count.load(Ordering::Relaxed));
    }
}
