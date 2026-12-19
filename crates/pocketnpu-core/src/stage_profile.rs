//! Env-gated per-stage latency profiler (`POCKETNPU_STAGE_PROFILE=1`).
//!
//! When unset or `0`, `enabled()` resolves to a cached `false` with negligible branch cost.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::OnceLock;
use std::time::Instant;

#[repr(usize)]
#[derive(Clone, Copy, Debug)]
pub enum Stage {
    RmsNorm = 0,
    Rope = 1,
    SiluMul = 2,
    AddAssign = 3,
    KvWrite = 4,
    Attn = 5,
    QkvProj = 6,
    OProj = 7,
    FfnGateUp = 8,
    FfnDown = 9,
    LmHead = 10,
    Q8Quant = 11,
    Q8Transpose = 12,
    GemmWorkerCpu = 13,
    GemmWorkersMeta = 14,
}

const STAGE_COUNT: usize = 15;
const PHASE_COUNT: usize = 2;

static ENABLED: OnceLock<bool> = OnceLock::new();
static CURRENT_PHASE: AtomicUsize = AtomicUsize::new(0);
static NS: [[AtomicU64; STAGE_COUNT]; PHASE_COUNT] = [
    [const { AtomicU64::new(0) }; STAGE_COUNT],
    [const { AtomicU64::new(0) }; STAGE_COUNT],
];
static CALLS: [[AtomicU64; STAGE_COUNT]; PHASE_COUNT] = [
    [const { AtomicU64::new(0) }; STAGE_COUNT],
    [const { AtomicU64::new(0) }; STAGE_COUNT],
];

#[inline]
pub fn enabled() -> bool {
    *ENABLED.get_or_init(|| {
        std::env::var_os("POCKETNPU_STAGE_PROFILE")
            .is_some_and(|v| !v.is_empty() && v != "0" && v != "false")
    })
}

#[inline]
pub fn set_decode_phase(is_decode: bool) {
    if enabled() {
        CURRENT_PHASE.store(usize::from(is_decode), Ordering::Relaxed);
    }
}

#[inline]
pub fn record_workers_meta(workers: usize) {
    if enabled() {
        let p = CURRENT_PHASE.load(Ordering::Relaxed).min(1);
        NS[p][Stage::GemmWorkersMeta as usize].fetch_add(workers as u64, Ordering::Relaxed);
        CALLS[p][Stage::GemmWorkersMeta as usize].fetch_add(1, Ordering::Relaxed);
    }
}

pub struct ProfileGuard {
    phase: usize,
    stage: usize,
    start: Instant,
}

impl Drop for ProfileGuard {
    #[inline]
    fn drop(&mut self) {
        let dt = self.start.elapsed().as_nanos() as u64;
        NS[self.phase][self.stage].fetch_add(dt, Ordering::Relaxed);
        CALLS[self.phase][self.stage].fetch_add(1, Ordering::Relaxed);
    }
}

#[inline]
pub fn guard(stage: Stage) -> Option<ProfileGuard> {
    if !enabled() {
        return None;
    }
    Some(ProfileGuard {
        phase: CURRENT_PHASE.load(Ordering::Relaxed).min(1),
        stage: stage as usize,
        start: Instant::now(),
    })
}

pub fn reset() {
    for p in 0..PHASE_COUNT {
        for s in 0..STAGE_COUNT {
            NS[p][s].store(0, Ordering::Relaxed);
            CALLS[p][s].store(0, Ordering::Relaxed);
        }
    }
    CURRENT_PHASE.store(0, Ordering::Relaxed);
}

fn ns_ms(phase: usize, stage: Stage) -> f64 {
    NS[phase][stage as usize].load(Ordering::Relaxed) as f64 / 1_000_000.0
}

fn calls_of(phase: usize, stage: Stage) -> u64 {
    CALLS[phase][stage as usize].load(Ordering::Relaxed)
}

pub fn finish_and_print_stderr(
    prompt_tokens: usize,
    decode_steps: usize,
    prefill_ms: f64,
    decode_ms: f64,
) {
    if !enabled() {
        return;
    }
    for (phase_idx, label, total_ms, units) in [
        (0usize, "PREFILL", prefill_ms, prompt_tokens.max(1)),
        (1usize, "DECODE", decode_ms, decode_steps.max(1)),
    ] {
        let norm = ns_ms(phase_idx, Stage::RmsNorm);
        let rope = ns_ms(phase_idx, Stage::Rope);
        let silu = ns_ms(phase_idx, Stage::SiluMul);
        let add = ns_ms(phase_idx, Stage::AddAssign);
        let kv_w = ns_ms(phase_idx, Stage::KvWrite);
        let attn = ns_ms(phase_idx, Stage::Attn);
        let qkv = ns_ms(phase_idx, Stage::QkvProj);
        let oproj = ns_ms(phase_idx, Stage::OProj);
        let gate_up = ns_ms(phase_idx, Stage::FfnGateUp);
        let down = ns_ms(phase_idx, Stage::FfnDown);
        let lm = ns_ms(phase_idx, Stage::LmHead);
        let q8q = ns_ms(phase_idx, Stage::Q8Quant);
        let q8t = ns_ms(phase_idx, Stage::Q8Transpose);
        let worker_cpu = ns_ms(phase_idx, Stage::GemmWorkerCpu);
        let gemm_dispatches = calls_of(phase_idx, Stage::GemmWorkersMeta);
        let workers_sum = NS[phase_idx][Stage::GemmWorkersMeta as usize].load(Ordering::Relaxed);
        let avg_w = if gemm_dispatches > 0 {
            workers_sum as f64 / gemm_dispatches as f64
        } else {
            1.0
        };
        let gemm_wall_total = qkv + oproj + gate_up + down + lm;
        let gemm_body_wall = (gemm_wall_total - q8q - q8t).max(0.0);
        let ideal_gemm_wall = worker_cpu / avg_w.max(1.0);
        let sync_straggle = (gemm_body_wall - ideal_gemm_wall).max(0.0);
        let elem = norm + rope + silu + add;
        let accounted = elem + kv_w + attn + gemm_wall_total;
        let other = (total_ms - accounted).max(0.0);
        eprintln!(
            "[STAGE_PROFILE {label} n={units} total={total_ms:.2}ms ({:.2}ms/tok)] \
             Elem(norm={norm:.2},rope={rope:.2},silu={silu:.2},add={add:.2} | sum={elem:.2}) \
             KV(w={kv_w:.2},attn={attn:.2}) \
             Q8(quant={q8q:.2},pack={q8t:.2}) \
             GEMM_Wall(qkv={qkv:.2},o={oproj:.2},ffn_gu={gate_up:.2},ffn_d={down:.2},lm={lm:.2}) \
             WorkerCPU={worker_cpu:.2}(avgW={avg_w:.2},dispatches={gemm_dispatches}) \
             PoolSyncOrSkew={sync_straggle:.2} Other={other:.2}",
            total_ms / units as f64
        );
    }
    reset();
}
