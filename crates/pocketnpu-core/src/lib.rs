//! PocketNPU Core Runtime Foundations (Phase 1 -> Phase 2 bridge).
//!
//! Provides GGUF header inspection, quantization block geometry, kernel dispatch
//! routing for ARM64 NEON/dotprod, zRAM-safe model/KV memory budgeting, and
//! thermal-aware big.LITTLE execution plans derived from live `pocketnpu-hw` profiles.

pub mod backend;
pub mod bench;
pub mod bundle;
pub mod bundle_weights;
pub mod distributed;
pub mod engram;
pub mod expert_store;
pub mod gguf;
pub mod graph;
pub mod hybrid_moe;
pub mod hyper_conn;
pub mod kernels;
pub mod kernels_iq;
pub mod kernels_iq23;
pub mod kernels_x86;
pub mod kv_cache;
pub mod linear_attn;
pub mod loader;
pub mod memory;
pub mod model_format;
pub mod moe;
pub mod mtp;
pub mod ops;
pub mod pack;
pub mod pool;
pub mod quant;
pub mod runner;
pub mod runtime;
pub mod sampler;
pub mod scheduler;
pub mod stage_profile;
pub mod storage_provider;
pub mod tensor_store;
pub mod tile4;
pub mod tokenizer;
pub mod transformer;
pub mod vision;
pub mod vision_vlm;
