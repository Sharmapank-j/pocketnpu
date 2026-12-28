//! Bounded Paged Tensor Store, Adaptive LFU/LRU Expert Cache, Double-Buffered Layer Streaming,
//! and Asynchronous Prefetch Scheduler for out-of-core inference beyond physical RAM.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

use serde::Serialize;

use crate::bundle::ModelBundle;
use crate::expert_store::{
    discover_bundle_expert_geometry, read_expert_from_bundle_into, ExpertSliceLayout,
    ExpertStoreError, ExpertStoreReader, LayerExpertGeometry,
};

#[derive(Debug, Clone, Serialize)]
pub struct ExpertCacheConfig {
    pub budget_bytes: usize,
    pub io_threads: usize,
    pub verify_sidecar_checksums: bool,
    pub enable_prefetch: bool,
    pub decay_interval: u64,
}

impl Default for ExpertCacheConfig {
    fn default() -> Self {
        Self {
            budget_bytes: 512 * 1024 * 1024,
            io_threads: 2,
            verify_sidecar_checksums: false,
            enable_prefetch: true,
            decay_interval: 256,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct TensorStoreMetrics {
    pub expert_requests: u64,
    pub expert_cache_hits: u64,
    pub expert_cache_misses: u64,
    pub expert_evictions: u64,
    pub logical_expert_bytes_requested: u64,
    pub storage_bytes_read: u64,
    pub storage_read_ops: u64,
    pub prefetch_issued: u64,
    pub prefetch_hits: u64,
    pub cache_slots_total: usize,
    pub cache_slots_used: usize,
    pub cache_capacity_bytes: usize,
    pub cache_resident_bytes: usize,
}

impl TensorStoreMetrics {
    /// Fraction of logical expert weight bytes satisfied from RAM cache (`0.0..=1.0`).
    pub fn byte_weighted_hit_rate(&self) -> f64 {
        if self.logical_expert_bytes_requested == 0 {
            return 0.0;
        }
        let saved = self
            .logical_expert_bytes_requested
            .saturating_sub(self.storage_bytes_read);
        (saved as f64 / self.logical_expert_bytes_requested as f64).clamp(0.0, 1.0)
    }

    pub fn prefetch_accuracy(&self) -> f64 {
        if self.prefetch_issued == 0 {
            0.0
        } else {
            (self.prefetch_hits as f64 / self.prefetch_issued as f64).clamp(0.0, 1.0)
        }
    }
}

struct CachedSlotMeta {
    layer: usize,
    expert: usize,
    layout: ExpertSliceLayout,
    freq: u32,
    last_touch: u64,
    prefetched: bool,
    prefetch_counted: bool,
    data: Arc<Vec<u8>>,
}

struct PoolInner {
    slot_stride: usize,
    n_slots: usize,
    free_slots: Vec<usize>,
    slot_meta: Vec<Option<CachedSlotMeta>>,
    key_to_slot: HashMap<(usize, usize), usize>,
    touch_clock: u64,
    evictions: u64,
}

impl PoolInner {
    fn new(n_slots: usize, slot_stride: usize) -> Self {
        let slots = n_slots;
        let stride = slot_stride.max(64);
        Self {
            slot_stride: stride,
            n_slots: slots,
            free_slots: (0..slots).rev().collect(),
            slot_meta: (0..slots).map(|_| None).collect(),
            key_to_slot: HashMap::with_capacity(slots),
            touch_clock: 0,
            evictions: 0,
        }
    }

    fn select_victim_slot(&self) -> Option<usize> {
        let mut best: Option<(usize, u32, u64)> = None;
        for (idx, meta_opt) in self.slot_meta.iter().enumerate() {
            let Some(m) = meta_opt.as_ref() else {
                continue;
            };
            if Arc::strong_count(&m.data) > 1 {
                continue;
            }
            match best {
                None => best = Some((idx, m.freq, m.last_touch)),
                Some((_, bf, bt)) => {
                    if m.freq < bf || (m.freq == bf && m.last_touch < bt) {
                        best = Some((idx, m.freq, m.last_touch));
                    }
                }
            }
        }
        best.map(|(idx, _, _)| idx)
    }

    fn maybe_decay_frequencies(&mut self, decay_interval: u64) {
        if decay_interval == 0 || !self.touch_clock.is_multiple_of(decay_interval) {
            return;
        }
        for m in self.slot_meta.iter_mut().flatten() {
            m.freq >>= 1;
        }
    }
}

/// A live expert retains its immutable bytes across eviction-table compaction.
/// No cache mutex is held during matmul, so prefetch can publish concurrently.
pub struct PinnedExpertGuard {
    data: Arc<Vec<u8>>,
    layout: ExpertSliceLayout,
}

impl PinnedExpertGuard {
    pub fn slice<F, R>(&self, f: F) -> R
    where
        F: FnOnce(&[u8], ExpertSliceLayout) -> R,
    {
        f(&self.data[..self.layout.total_bytes], self.layout)
    }

    pub fn layout(&self) -> ExpertSliceLayout {
        self.layout
    }
}

enum ExpertSource {
    Sidecar(Arc<ExpertStoreReader>),
    BundleFallback {
        bundle: Arc<ModelBundle>,
        layers: HashMap<usize, LayerExpertGeometry>,
    },
}

impl ExpertSource {
    fn max_expert_bytes(&self) -> usize {
        match self {
            Self::Sidecar(r) => r.max_expert_bytes(),
            Self::BundleFallback { layers, .. } => {
                layers.values().map(|g| g.total_bytes()).max().unwrap_or(0)
            }
        }
    }

    fn read_expert_into(
        &self,
        layer: usize,
        expert: usize,
        dst: &mut [u8],
        verify_checksum: bool,
    ) -> Result<ExpertSliceLayout, ExpertStoreError> {
        match self {
            Self::Sidecar(r) => r.read_expert_into(layer, expert, dst, verify_checksum),
            Self::BundleFallback { bundle, layers } => {
                let geom = layers
                    .get(&layer)
                    .ok_or(ExpertStoreError::MissingExpert { layer, expert })?;
                read_expert_from_bundle_into(bundle, geom, expert, dst)
            }
        }
    }
}

struct PrefetchQueue {
    items: VecDeque<(usize, usize)>,
    pending_set: HashMap<(usize, usize), ()>,
    shutdown: bool,
}

type InflightWaiter = Arc<(Mutex<bool>, Condvar)>;

/// Bounded lazy expert cache + async `pread` prefetcher for MoE expert streaming.
pub struct ExpertCachePool {
    source: Arc<ExpertSource>,
    inner: Mutex<PoolInner>,
    inflight: Mutex<HashMap<(usize, usize), InflightWaiter>>,
    read_scratch_pool: Mutex<Vec<Vec<u8>>>,
    prefetch_q: Arc<(Mutex<PrefetchQueue>, Condvar)>,
    workers: Mutex<Vec<JoinHandle<()>>>,
    stopped: AtomicBool,
    config: ExpertCacheConfig,
    // Counters
    requests: AtomicU64,
    hits: AtomicU64,
    misses: AtomicU64,
    logical_bytes: AtomicU64,
    storage_bytes: AtomicU64,
    storage_ops: AtomicU64,
    prefetch_issued: AtomicU64,
    prefetch_hits: AtomicU64,
}

impl ExpertCachePool {
    /// Open using a contiguous `.pnpu-exp` sidecar (1 `pread` per miss).
    pub fn open_with_sidecar(
        sidecar: Arc<ExpertStoreReader>,
        config: ExpertCacheConfig,
    ) -> Arc<Self> {
        Self::new_from_source(Arc::new(ExpertSource::Sidecar(sidecar)), config)
    }

    /// Open directly over a `ModelBundle` without requiring an offline `.pnpu-exp` file.
    pub fn open_from_bundle(
        bundle: Arc<ModelBundle>,
        config: ExpertCacheConfig,
    ) -> Result<Arc<Self>, ExpertStoreError> {
        let layers_vec = discover_bundle_expert_geometry(&bundle)?;
        let mut layers = HashMap::with_capacity(layers_vec.len());
        for g in layers_vec {
            layers.insert(g.layer, g);
        }
        Ok(Self::new_from_source(
            Arc::new(ExpertSource::BundleFallback { bundle, layers }),
            config,
        ))
    }

    fn new_from_source(source: Arc<ExpertSource>, config: ExpertCacheConfig) -> Arc<Self> {
        let slot_stride = source.max_expert_bytes().max(64);
        let available = match &*source {
            ExpertSource::Sidecar(r) => r.expert_count(),
            ExpertSource::BundleFallback { layers, .. } => layers
                .values()
                .fold(0usize, |n, g| n.saturating_add(g.n_experts)),
        };
        let n_slots = (config.budget_bytes / slot_stride).min(available);
        let q = Arc::new((
            Mutex::new(PrefetchQueue {
                items: VecDeque::with_capacity(64),
                pending_set: HashMap::with_capacity(64),
                shutdown: false,
            }),
            Condvar::new(),
        ));

        let pool = Arc::new(Self {
            source,
            inner: Mutex::new(PoolInner::new(n_slots, slot_stride)),
            inflight: Mutex::new(HashMap::new()),
            read_scratch_pool: Mutex::new(Vec::with_capacity(8)),
            prefetch_q: q,
            workers: Mutex::new(Vec::new()),
            stopped: AtomicBool::new(false),
            config: config.clone(),
            requests: AtomicU64::new(0),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            logical_bytes: AtomicU64::new(0),
            storage_bytes: AtomicU64::new(0),
            storage_ops: AtomicU64::new(0),
            prefetch_issued: AtomicU64::new(0),
            prefetch_hits: AtomicU64::new(0),
        });

        let num_workers = if config.enable_prefetch && n_slots > 1 {
            config.io_threads.clamp(1, 4).min(n_slots - 1)
        } else {
            0
        };
        let mut handles = Vec::with_capacity(num_workers);
        for _ in 0..num_workers {
            let weak = Arc::downgrade(&pool);
            let queue = pool.prefetch_q.clone();
            handles.push(thread::spawn(move || worker_loop(weak, queue)));
        }
        *pool.workers.lock().unwrap() = handles;
        pool
    }

    /// Fetch `(layer, expert)`, pinning it against eviction until `PinnedExpertGuard` drops.
    pub fn acquire_expert(
        self: &Arc<Self>,
        layer: usize,
        expert: usize,
    ) -> Result<PinnedExpertGuard, ExpertStoreError> {
        self.requests.fetch_add(1, Ordering::Relaxed);
        if let Some(guard) = self.try_acquire_cached(layer, expert, true) {
            guard.slice(|_, l| {
                self.logical_bytes
                    .fetch_add(l.total_bytes as u64, Ordering::Relaxed);
            });
            self.hits.fetch_add(1, Ordering::Relaxed);
            return Ok(guard);
        }

        // Cache miss -> atomically pin the slot upon insertion (or immediately retry if a concurrent
        // prefetch was evicted between wait wakeup and pin).
        self.misses.fetch_add(1, Ordering::Relaxed);
        loop {
            if let Some(guard) = self.load_into_cache(layer, expert, false)? {
                guard.slice(|_, l| {
                    self.logical_bytes
                        .fetch_add(l.total_bytes as u64, Ordering::Relaxed);
                });
                return Ok(guard);
            }
            if let Some(guard) = self.try_acquire_cached(layer, expert, true) {
                guard.slice(|_, l| {
                    self.logical_bytes
                        .fetch_add(l.total_bytes as u64, Ordering::Relaxed);
                });
                return Ok(guard);
            }
        }
    }

    /// Deduplicate & acquire all unique experts in `experts` for one layer batch.
    pub fn acquire_expert_batch(
        self: &Arc<Self>,
        layer: usize,
        experts: &[usize],
    ) -> Result<HashMap<usize, PinnedExpertGuard>, ExpertStoreError> {
        let capacity = self.inner.lock().unwrap().n_slots;
        let mut out: HashMap<usize, PinnedExpertGuard> =
            HashMap::with_capacity(experts.len().min(capacity));
        for &e in experts {
            if out.contains_key(&e) {
                self.requests.fetch_add(1, Ordering::Relaxed);
                self.hits.fetch_add(1, Ordering::Relaxed);
                if let Some(existing) = out.get(&e) {
                    self.logical_bytes
                        .fetch_add(existing.layout().total_bytes as u64, Ordering::Relaxed);
                }
                continue;
            }
            if out.len() >= capacity {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "expert batch exceeds cache capacity",
                )
                .into());
            }
            let guard = self.acquire_expert(layer, e)?;
            out.insert(e, guard);
        }
        Ok(out)
    }

    /// Queue async prefetch hints without blocking CPU compute.
    pub fn submit_prefetch(&self, layer: usize, experts: &[usize]) {
        if !self.config.enable_prefetch || self.stopped.load(Ordering::Relaxed) {
            return;
        }
        let (lock, cv) = &*self.prefetch_q;
        let Ok(mut q) = lock.lock() else {
            return;
        };
        if q.shutdown {
            return;
        }
        let Ok(g) = self.inner.try_lock() else { return };
        let limit = g.n_slots.saturating_sub(1).min(64);
        for &e in experts {
            if q.items.len() >= limit {
                break;
            }
            let key = (layer, e);
            if g.key_to_slot.contains_key(&key) {
                continue;
            }
            if let std::collections::hash_map::Entry::Vacant(e) = q.pending_set.entry(key) {
                e.insert(());
                q.items.push_back(key);
                self.prefetch_issued.fetch_add(1, Ordering::Relaxed);
            }
        }
        cv.notify_all();
    }

    fn try_acquire_cached(
        self: &Arc<Self>,
        layer: usize,
        expert: usize,
        record_demand: bool,
    ) -> Option<PinnedExpertGuard> {
        let mut guard = self.inner.lock().ok()?;
        let slot = *guard.key_to_slot.get(&(layer, expert))?;
        guard.touch_clock += 1;
        let now = guard.touch_clock;
        guard.maybe_decay_frequencies(self.config.decay_interval);
        let (layout, data) = {
            let meta = guard.slot_meta[slot].as_mut()?;
            meta.last_touch = now;
            if record_demand {
                meta.freq = meta.freq.saturating_add(1);
                if meta.prefetched && !meta.prefetch_counted {
                    meta.prefetch_counted = true;
                    self.prefetch_hits.fetch_add(1, Ordering::Relaxed);
                }
            }
            (meta.layout, Arc::clone(&meta.data))
        };
        Some(PinnedExpertGuard { data, layout })
    }

    fn load_into_cache(
        self: &Arc<Self>,
        layer: usize,
        expert: usize,
        is_prefetch: bool,
    ) -> Result<Option<PinnedExpertGuard>, ExpertStoreError> {
        let key = (layer, expert);
        let notify_pair = {
            let mut map = self.inflight.lock().unwrap();
            if let Some(existing) = map.get(&key) {
                let wait_pair = existing.clone();
                drop(map);
                let (m, cv) = &*wait_pair;
                let mut done = m.lock().unwrap();
                while !*done {
                    done = cv.wait(done).unwrap();
                }
                return Ok(None);
            }
            let pair = Arc::new((Mutex::new(false), Condvar::new()));
            map.insert(key, pair.clone());
            pair
        };

        let res = (|| -> Result<Option<PinnedExpertGuard>, ExpertStoreError> {
            {
                let g = self.inner.lock().unwrap();
                if g.n_slots == 0 {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::OutOfMemory,
                        "expert exceeds cache budget",
                    )
                    .into());
                }
                if g.key_to_slot.contains_key(&key) || (is_prefetch && g.n_slots < 2) {
                    return Ok(None);
                }
            }
            let max_bytes = self.source.max_expert_bytes();
            let mut tmp = self
                .read_scratch_pool
                .lock()
                .unwrap()
                .pop()
                .unwrap_or_default();
            if tmp.len() < max_bytes {
                tmp.try_reserve_exact(max_bytes - tmp.len()).map_err(|_| {
                    std::io::Error::new(std::io::ErrorKind::OutOfMemory, "expert read buffer")
                })?;
                tmp.resize(max_bytes, 0);
            }
            let read_res = self.source.read_expert_into(
                layer,
                expert,
                &mut tmp,
                self.config.verify_sidecar_checksums,
            );
            let layout = read_res?;
            self.storage_ops.fetch_add(1, Ordering::Relaxed);
            self.storage_bytes
                .fetch_add(layout.total_bytes as u64, Ordering::Relaxed);

            let mut guard = self.inner.lock().unwrap();
            // The inflight entry gives this loader exclusive ownership of
            // this key. Never wait for a pin that may belong to this batch.
            let (slot, retired) = if let Some(s) = guard.free_slots.pop() {
                (s, None)
            } else if let Some(v) = guard.select_victim_slot() {
                let old = guard.slot_meta[v].take().expect("selected occupied slot");
                guard.key_to_slot.remove(&(old.layer, old.expert));
                guard.evictions += 1;
                (v, Arc::try_unwrap(old.data).ok())
            } else if is_prefetch {
                return Ok(None);
            } else {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::WouldBlock,
                    "all expert slots are in use",
                )
                .into());
            };
            let data = Arc::new(tmp);
            guard.touch_clock += 1;
            let now = guard.touch_clock;
            guard.slot_meta[slot] = Some(CachedSlotMeta {
                layer,
                expert,
                layout,
                freq: u32::from(!is_prefetch),
                last_touch: now,
                prefetched: is_prefetch,
                prefetch_counted: false,
                data: Arc::clone(&data),
            });
            guard.key_to_slot.insert(key, slot);
            let pinned_guard = (!is_prefetch).then_some(PinnedExpertGuard { data, layout });
            drop(guard);
            if let Some(buffer) = retired {
                let mut pool = self.read_scratch_pool.lock().unwrap();
                if pool.is_empty() {
                    pool.push(buffer);
                }
            }
            Ok(pinned_guard)
        })();

        {
            let mut map = self.inflight.lock().unwrap();
            map.remove(&key);
        }
        let (m, cv) = &*notify_pair;
        *m.lock().unwrap() = true;
        cv.notify_all();
        res
    }

    pub fn metrics(&self) -> TensorStoreMetrics {
        let g = self.inner.lock().unwrap();
        let used = g.slot_meta.iter().filter(|s| s.is_some()).count();
        let resident: usize = g
            .slot_meta
            .iter()
            .flatten()
            .map(|m| m.layout.total_bytes)
            .sum();
        TensorStoreMetrics {
            expert_requests: self.requests.load(Ordering::Relaxed),
            expert_cache_hits: self.hits.load(Ordering::Relaxed),
            expert_cache_misses: self.misses.load(Ordering::Relaxed),
            expert_evictions: g.evictions,
            logical_expert_bytes_requested: self.logical_bytes.load(Ordering::Relaxed),
            storage_bytes_read: self.storage_bytes.load(Ordering::Relaxed),
            storage_read_ops: self.storage_ops.load(Ordering::Relaxed),
            prefetch_issued: self.prefetch_issued.load(Ordering::Relaxed),
            prefetch_hits: self.prefetch_hits.load(Ordering::Relaxed),
            cache_slots_total: g.n_slots,
            cache_slots_used: used,
            cache_capacity_bytes: g.n_slots * g.slot_stride,
            cache_resident_bytes: resident,
        }
    }

    /// Evict cold, unpinned experts without copying remaining weight buffers.
    /// A live guard owns its bytes independently of the metadata slot index.
    pub fn shrink_to_bytes(&self, target_budget_bytes: usize) -> usize {
        let mut g = self.inner.lock().unwrap();
        let pinned = g
            .slot_meta
            .iter()
            .flatten()
            .filter(|m| Arc::strong_count(&m.data) > 1)
            .count();
        let slots = (target_budget_bytes / g.slot_stride)
            .max(pinned)
            .max(1)
            .min(g.n_slots);
        let mut released = 0;
        let mut scratch = self.read_scratch_pool.lock().unwrap();
        for buf in scratch.drain(..) {
            released += buf.capacity();
        }
        drop(scratch);
        if slots == g.n_slots {
            return released;
        }
        while g.key_to_slot.len() > slots {
            let Some(i) = g.select_victim_slot() else {
                break;
            };
            let m = g.slot_meta[i].take().expect("occupied victim");
            g.key_to_slot.remove(&(m.layer, m.expert));
            g.evictions += 1;
            released += m.data.capacity();
        }
        g.slot_meta.retain(Option::is_some);
        let used = g.slot_meta.len();
        g.key_to_slot.clear();
        for i in 0..used {
            let m = g.slot_meta[i].as_ref().unwrap();
            let key = (m.layer, m.expert);
            g.key_to_slot.insert(key, i);
        }
        g.slot_meta.resize_with(slots, || None);
        g.free_slots = (used..slots).rev().collect();
        g.n_slots = slots;
        drop(g);
        let mut q = self.prefetch_q.0.lock().unwrap();
        q.items.clear();
        q.pending_set.clear();
        released
    }

    /// Aggressively trim unpinned experts to `32 MiB` under Android low-memory warnings.
    pub fn trim_to_low_memory(&self) -> usize {
        self.shrink_to_bytes(32 * 1024 * 1024)
    }
}

impl Drop for ExpertCachePool {
    fn drop(&mut self) {
        self.stopped.store(true, Ordering::Relaxed);
        {
            let (lock, cv) = &*self.prefetch_q;
            if let Ok(mut q) = lock.lock() {
                q.shutdown = true;
                cv.notify_all();
            }
        }
        if let Ok(mut w) = self.workers.lock() {
            for handle in w.drain(..) {
                // The last owner can be a worker finishing an in-flight load.
                if handle.thread().id() != thread::current().id() {
                    let _ = handle.join();
                }
            }
        }
    }
}

fn worker_loop(
    weak: std::sync::Weak<ExpertCachePool>,
    queue: Arc<(Mutex<PrefetchQueue>, Condvar)>,
) {
    // Wait with only the queue alive, so the last client can release the cache slab.
    loop {
        let next = {
            let (lock, cv) = &*queue;
            let mut q = lock.lock().unwrap();
            while q.items.is_empty() && !q.shutdown {
                q = cv.wait(q).unwrap();
            }
            if q.shutdown {
                return;
            }
            let item = q.items.pop_front();
            if let Some(k) = item {
                q.pending_set.remove(&k);
            }
            item
        };
        if let Some((layer, expert)) = next {
            let Some(pool) = weak.upgrade() else {
                return;
            };
            let _ = pool.load_into_cache(layer, expert, true);
        }
    }
}

/// Reusable double-buffered layer staging arena for streaming non-resident layer tensors
/// (`UltraLowRam` / layer-by-layer mode) with immediate buffer recycling.
pub struct LayerStagingArena {
    buffers: [Mutex<Vec<u8>>; 2],
    active_idx: AtomicU64,
}

impl LayerStagingArena {
    pub fn new(max_layer_bytes: usize) -> Self {
        let sz = max_layer_bytes.max(4096);
        Self {
            buffers: [Mutex::new(vec![0u8; sz]), Mutex::new(vec![0u8; sz])],
            active_idx: AtomicU64::new(0),
        }
    }

    pub fn stage_tensor(
        &self,
        bundle: &ModelBundle,
        tensor_name: &str,
    ) -> Result<usize, ExpertStoreError> {
        let loc = bundle
            .tensor(tensor_name)
            .ok_or_else(|| crate::bundle::BundleError::TensorNotFound(tensor_name.to_string()))?;
        let need = loc.byte_size as usize;
        let idx = (self.active_idx.fetch_add(1, Ordering::Relaxed) & 1) as usize;
        let mut buf = self.buffers[idx].lock().unwrap();
        if buf.len() < need {
            buf.resize(need, 0);
        }
        loc.provider.read_at(loc.abs_offset, &mut buf[..need])?;
        Ok(idx)
    }

    pub fn stage_slice(
        &self,
        bundle: &ModelBundle,
        tensor_name: &str,
        rel_off: u64,
        byte_size: usize,
    ) -> Result<usize, ExpertStoreError> {
        let idx = (self.active_idx.fetch_add(1, Ordering::Relaxed) & 1) as usize;
        let mut buf = self.buffers[idx].lock().unwrap();
        if buf.len() < byte_size {
            buf.resize(byte_size, 0);
        }
        bundle.read_tensor_slice(tensor_name, rel_off, &mut buf[..byte_size])?;
        Ok(idx)
    }

    pub fn with_staged<F, R>(&self, buf_idx: usize, len: usize, f: F) -> R
    where
        F: FnOnce(&[u8]) -> R,
    {
        let buf = self.buffers[buf_idx & 1].lock().unwrap();
        f(&buf[..len])
    }
}

/// Router-aware predictive expert prefetcher tracking per-layer frequency & layer->next-layer co-activations.
/// Hints never affect or override true MoE router decisions.
pub struct ExpertTransitionPredictor {
    layer_popularity: Vec<Vec<u32>>,
    transitions: HashMap<(usize, usize), Vec<usize>>,
    n_layers: usize,
    max_hints: usize,
}

impl ExpertTransitionPredictor {
    pub fn new(n_layers: usize, n_experts: usize, max_hints: usize) -> Self {
        Self {
            layer_popularity: vec![vec![0; n_experts]; n_layers],
            transitions: HashMap::new(),
            n_layers,
            max_hints: max_hints.max(1),
        }
    }

    /// Observe actual router top-K choices at `layer` and queue next-layer prefetch hints cleanly.
    pub fn observe_and_prefetch(
        &mut self,
        layer: usize,
        selected: &[usize],
        prev_layer_primary: Option<usize>,
        cache: &ExpertCachePool,
    ) {
        if layer < self.n_layers {
            for &e in selected {
                if let Some(cnt) = self.layer_popularity[layer].get_mut(e) {
                    *cnt = cnt.saturating_add(1);
                }
            }
            if let (Some(prev_top), Some(&cur_top)) = (prev_layer_primary, selected.first()) {
                if layer > 0 {
                    let entry = self.transitions.entry((layer - 1, prev_top)).or_default();
                    if !entry.contains(&cur_top) {
                        if entry.len() >= self.max_hints {
                            entry.remove(0);
                        }
                        entry.push(cur_top);
                    }
                }
            }
        }
        let next_layer = layer + 1;
        if next_layer >= self.n_layers {
            return;
        }
        let mut hints = Vec::with_capacity(self.max_hints);
        if let Some(&cur_top) = selected.first() {
            if let Some(trans) = self.transitions.get(&(layer, cur_top)) {
                for &cand in trans {
                    if !hints.contains(&cand) {
                        hints.push(cand);
                    }
                }
            }
        }
        if hints.len() < self.max_hints {
            let pop = &self.layer_popularity[next_layer];
            let mut ranked: Vec<(usize, u32)> = pop
                .iter()
                .enumerate()
                .filter(|&(_, &c)| c > 0)
                .map(|(idx, &c)| (idx, c))
                .collect();
            ranked.sort_by_key(|a| std::cmp::Reverse(a.1));
            for (idx, _) in ranked {
                if hints.len() >= self.max_hints {
                    break;
                }
                if !hints.contains(&idx) {
                    hints.push(idx);
                }
            }
        }
        if !hints.is_empty() {
            cache.submit_prefetch(next_layer, &hints);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bundle::{BundleInputSpec, ModelBundle};
    use crate::expert_store::build_expert_store_sidecar;
    use crate::storage_provider::InMemoryStorageProvider;

    fn push_s(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn make_synthetic_moe_gguf(n_experts: u64) -> Vec<u8> {
        let hidden = 32u64;
        let inter = 32u64;
        let exp_bytes = (inter * 34) as usize;
        let total_3d = exp_bytes * (n_experts as usize);

        let mut buf = Vec::new();
        buf.extend_from_slice(&0x4655_4747u32.to_le_bytes());
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&3u64.to_le_bytes());
        buf.extend_from_slice(&4u64.to_le_bytes());

        let kv_str = |b: &mut Vec<u8>, k: &str, v: &str| {
            push_s(b, k);
            b.extend_from_slice(&8u32.to_le_bytes());
            push_s(b, v);
        };
        let kv_u32 = |b: &mut Vec<u8>, k: &str, v: u32| {
            push_s(b, k);
            b.extend_from_slice(&4u32.to_le_bytes());
            b.extend_from_slice(&v.to_le_bytes());
        };
        kv_str(&mut buf, "general.architecture", "qwen4exp");
        kv_u32(&mut buf, "qwen4exp.block_count", 1);
        kv_u32(&mut buf, "qwen4exp.attention.head_count_kv", 1);
        kv_u32(&mut buf, "qwen4exp.attention.key_length", 32);

        let mut rel = 0u64;
        for n in [
            "blk.0.ffn_gate_exps.weight",
            "blk.0.ffn_up_exps.weight",
            "blk.0.ffn_down_exps.weight",
        ] {
            push_s(&mut buf, n);
            buf.extend_from_slice(&3u32.to_le_bytes());
            buf.extend_from_slice(&hidden.to_le_bytes());
            buf.extend_from_slice(&inter.to_le_bytes());
            buf.extend_from_slice(&n_experts.to_le_bytes());
            buf.extend_from_slice(&8u32.to_le_bytes());
            buf.extend_from_slice(&rel.to_le_bytes());
            rel += total_3d as u64;
        }
        while buf.len() % 32 != 0 {
            buf.push(0);
        }
        for _ in 0..3 {
            for e in 0..n_experts as usize {
                for i in 0..exp_bytes {
                    buf.push(((e * 29 + i) & 0xff) as u8);
                }
            }
        }
        buf
    }

    #[test]
    fn live_guards_survive_trim_and_oversized_batches_fail_without_waiting() {
        let bundle = Arc::new(
            ModelBundle::discover_and_validate(&BundleInputSpec {
                extra_providers: vec![Arc::new(InMemoryStorageProvider::new(
                    "moe.gguf",
                    make_synthetic_moe_gguf(6),
                ))],
                discover_siblings: false,
                ..Default::default()
            })
            .unwrap(),
        );
        let size = discover_bundle_expert_geometry(&bundle).unwrap()[0].total_bytes();
        let open = |bytes| {
            ExpertCachePool::open_from_bundle(
                Arc::clone(&bundle),
                ExpertCacheConfig {
                    budget_bytes: bytes,
                    enable_prefetch: false,
                    ..Default::default()
                },
            )
            .unwrap()
        };
        let pool = open(3 * size);
        drop(pool.acquire_expert(0, 0).unwrap());
        drop(pool.acquire_expert(0, 1).unwrap());
        let pin = pool.acquire_expert(0, 2).unwrap();
        let first = pin.slice(|data, _| data.to_vec());
        assert!(pool.shrink_to_bytes(size) >= 2 * size);
        pin.slice(|data, _| {
            assert_eq!(data, first);
            assert!(pool.inner.try_lock().is_ok());
        });
        assert!(pool.acquire_expert(0, 4).is_err());
        drop(pin);
        assert!(pool.acquire_expert_batch(0, &[2, 3]).is_err());
        assert_eq!(pool.acquire_expert_batch(0, &[4, 4]).unwrap().len(), 1);
        let tiny = open(size - 1);
        assert!(tiny.acquire_expert(0, 0).is_err());
        assert_eq!(tiny.metrics().storage_read_ops, 0);
    }

    #[test]
    fn adaptive_expert_cache_evicts_lfu_respects_budget_and_tracks_prefetch() {
        let n_experts = 6u64;
        let bundle = Arc::new(
            ModelBundle::discover_and_validate(&BundleInputSpec {
                extra_providers: vec![Arc::new(InMemoryStorageProvider::new(
                    "moe.gguf",
                    make_synthetic_moe_gguf(n_experts),
                ))],
                discover_siblings: false,
                ..Default::default()
            })
            .unwrap(),
        );
        let exp_path =
            std::env::temp_dir().join(format!("pnpu_cache_pool_{}.pnpu-exp", std::process::id()));
        build_expert_store_sidecar(&bundle, &exp_path).unwrap();
        let sidecar = Arc::new(ExpertStoreReader::open_path(&exp_path).unwrap());
        let one_bytes = sidecar.max_expert_bytes();

        // Cache sized for ONLY 3 experts out of 6.
        let pool = ExpertCachePool::open_with_sidecar(
            sidecar,
            ExpertCacheConfig {
                budget_bytes: one_bytes * 3,
                io_threads: 1,
                verify_sidecar_checksums: true,
                enable_prefetch: true,
                decay_interval: 100,
            },
        );

        // Warm experts 0 & 1 heavily so LFU retains them while 2..5 evict.
        for _ in 0..4 {
            drop(pool.acquire_expert(0, 0).unwrap());
            drop(pool.acquire_expert(0, 1).unwrap());
        }
        drop(pool.acquire_expert(0, 2).unwrap());
        drop(pool.acquire_expert(0, 3).unwrap());
        drop(pool.acquire_expert(0, 4).unwrap());

        let m = pool.metrics();
        assert_eq!(m.cache_slots_total, 3);
        assert!(m.expert_evictions >= 2);

        // Hot expert 0 must still hit cleanly!
        let hits_before = m.expert_cache_hits;
        drop(pool.acquire_expert(0, 0).unwrap());
        assert!(pool.metrics().expert_cache_hits > hits_before);

        // Async prefetch expert 5 and wait briefly for background IO thread to populate cache.
        pool.submit_prefetch(0, &[5]);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
        while !pool.inner.lock().unwrap().key_to_slot.contains_key(&(0, 5)) {
            assert!(
                std::time::Instant::now() < deadline,
                "prefetch did not complete"
            );
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        drop(pool.acquire_expert(0, 5).unwrap());
        let m2 = pool.metrics();
        assert!(m2.prefetch_issued >= 1);
        assert!(m2.prefetch_hits >= 1);

        // Shrink budget down toward 1 slot and confirm slab capacity reclaims cleanly.
        let one_slot_bytes = m2.cache_capacity_bytes / m2.cache_slots_total.max(1);
        let reclaimed = pool.shrink_to_bytes(one_slot_bytes);
        assert!(reclaimed > 0);
        let m3 = pool.metrics();
        assert_eq!(m3.cache_slots_total, 1);

        let weak = Arc::downgrade(&pool);
        drop(pool);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
        while weak.strong_count() > 0 {
            assert!(
                std::time::Instant::now() < deadline,
                "idle worker retained the cache"
            );
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let _ = std::fs::remove_file(exp_path);
    }
}
