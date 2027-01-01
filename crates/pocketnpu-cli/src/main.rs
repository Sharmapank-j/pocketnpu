mod image_input;
mod offload;
mod serve;
use offload::PrefillOffload;

use std::path::PathBuf;
use std::process::ExitCode;

use pocketnpu_core::backend::BackendRegistry;
use pocketnpu_core::bench::{
    format_bench_text, format_quant_bench_text, run_benchmarks, run_quant_benchmarks,
    verify_mapped_gguf_kernels, BenchConfig, BenchmarkReport, GgufKernelSummary,
};
use pocketnpu_core::bundle::{BundleInputSpec, BundleReport, ModelBundle};
use pocketnpu_core::expert_store::{build_expert_store_sidecar, ExpertStoreBuildReport};
use pocketnpu_core::gguf::read_gguf_meta;
use pocketnpu_core::loader::{
    format_loader_text, verify_loader_on_path, verify_loader_synthetic, LoaderVerificationReport,
    MappedGgufFile, MemoryGatePolicy,
};
use pocketnpu_core::memory::{KvCacheDtype, ModelBudgetInput, ModelFitAssessment};
use pocketnpu_core::model_format::{inspect_model_format_path, ModelFormat};
use pocketnpu_core::mtp::MtpPolicy;
use pocketnpu_core::pack::{
    build_pnpu_pack_sidecar, build_synthetic_multi_quant_gguf, MappedPnpuPack, PackBuildReport,
};
use pocketnpu_core::pool::ClusterPool;
use pocketnpu_core::quant::QuantType;
use pocketnpu_core::runner::{
    format_generation_summary, generate_from_mapped_with_backend,
    run_synthetic_generation_selftest, GenerationConfig,
};
use pocketnpu_core::runtime::{BundleInferenceSession, BundleSessionConfig, BundleTurnReport};
use pocketnpu_core::sampler::SamplingParams;
use pocketnpu_core::scheduler::{
    AdaptiveResourceScheduler, AdaptiveScheduleDecision, AdaptiveScheduleInput,
    ClusterExecutionPlan, OperatingProfile,
};
use pocketnpu_core::tokenizer::ChatMessage;
use pocketnpu_core::transformer::{
    format_mapped_probe_text, format_transformer_report, probe_mapped_gguf_transformer,
    run_transformer_parity_suite, MappedTransformerProbe, PrefillGemmBackend,
    TransformerVerificationReport,
};
use pocketnpu_hw::report;
use pocketnpu_hw::HardwareProfile;
use pocketnpu_vulkan::{
    format_vulkan_report,
    opencl::{format_opencl_report, probe_opencl},
    run_vulkan_benchmarks_and_calibrate,
};
use serde::Serialize;

#[derive(Serialize)]
struct PlanJsonOutput {
    fit: ModelFitAssessment,
    plan: ClusterExecutionPlan,
    #[serde(skip_serializing_if = "Option::is_none")]
    schedule: Option<AdaptiveScheduleDecision>,
    #[serde(skip_serializing_if = "Option::is_none")]
    bundle: Option<BundleReport>,
}

#[derive(Serialize)]
struct BundleInspectJsonOutput {
    bundle: BundleReport,
    #[serde(skip_serializing_if = "Option::is_none")]
    exp_store: Option<ExpertStoreBuildReport>,
}

#[derive(Serialize)]
struct InspectJsonOutput<'a> {
    source: &'a str,
    report: &'a LoaderVerificationReport,
    #[serde(skip_serializing_if = "Option::is_none")]
    kernel_summary: Option<GgufKernelSummary>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pack_report: Option<PackBuildReport>,
    #[serde(skip_serializing_if = "Option::is_none")]
    transformer_probe: Option<MappedTransformerProbe>,
    #[serde(skip_serializing_if = "Option::is_none")]
    transformer_parity: Option<TransformerVerificationReport>,
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(cmd) = args.first().map(String::as_str) else {
        print_usage();
        return ExitCode::from(2);
    };

    match cmd {
        "hw-report" => run_hw_report(&args[1..]),
        "backends" => run_backends_cmd(&args[1..]),
        "plan" => run_plan(&args[1..]),
        "bench" => run_bench_cmd(&args[1..]),
        "inspect" => run_inspect_cmd(&args[1..]),
        "run" => run_generate_cmd(&args[1..]),
        "embed" => run_embed_cmd(&args[1..]),
        "image" => {
            let [_, path] = args.as_slice() else {
                eprintln!("Usage: pocketnpu image <JPEG-or-PNG>");
                return ExitCode::from(2);
            };
            if path == "--help" || path == "-h" {
                println!("Usage: pocketnpu image <JPEG-or-PNG>");
                return ExitCode::SUCCESS;
            }
            let result = image_input::read_pixels(path)
                .and_then(|rgb| pocketnpu_core::vision::classify_rgb(&rgb).map_err(String::from));
            match result {
                Ok(labels) => {
                    println!("{}", serde_json::to_string(&labels).unwrap());
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("{e}");
                    ExitCode::FAILURE
                }
            }
        }
        "serve" => serve::run_serve_cmd(&args[1..]),
        "version" | "--version" | "-V" => {
            println!("pocketnpu {}", env!("CARGO_PKG_VERSION"));
            ExitCode::SUCCESS
        }
        "-h" | "--help" | "help" => {
            print_usage();
            ExitCode::SUCCESS
        }
        other => {
            eprintln!("Unknown subcommand: {other}");
            print_usage();
            ExitCode::from(2)
        }
    }
}

fn run_hw_report(args: &[String]) -> ExitCode {
    let mut json = false;
    for arg in args {
        match arg.as_str() {
            "--json" => json = true,
            "-h" | "--help" => {
                println!("Usage: pocketnpu hw-report [--json]");
                return ExitCode::SUCCESS;
            }
            other => {
                eprintln!("Unknown flag for hw-report: {other}");
                return ExitCode::from(2);
            }
        }
    }

    let profile = HardwareProfile::collect();
    if json {
        print!("{}", report::to_json(&profile));
    } else {
        print!("{}", report::format_text(&profile));
    }
    ExitCode::SUCCESS
}

fn run_backends_cmd(args: &[String]) -> ExitCode {
    let mut json = false;
    let mut verify_vulkan = false;
    for arg in args {
        match arg.as_str() {
            "--json" => json = true,
            "--verify-vulkan" => verify_vulkan = true,
            "-h" | "--help" => {
                println!("Usage: pocketnpu backends [--json] [--verify-vulkan]");
                return ExitCode::SUCCESS;
            }
            other => {
                eprintln!("Unknown flag for backends: {other}");
                return ExitCode::from(2);
            }
        }
    }
    let hw = HardwareProfile::collect();
    let mut registry = BackendRegistry::discover(&hw);
    if verify_vulkan {
        match offload::PrefillOffload::verify_and_promote(&mut registry, false) {
            Ok(true) => {}
            Ok(false) => {
                eprintln!("Vulkan live parity self-test did not promote backend.");
            }
            Err(err) => {
                eprintln!("Vulkan self-test unavailable: {err}");
            }
        }
    }
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&registry)
                .unwrap_or_else(|e| format!("{{\"error\": {:?}}}", e.to_string()))
        );
    } else {
        println!(
            "=== PocketNPU Backend Registry (active CPU: {}) ===",
            registry.active_cpu_backend.as_str()
        );
        for b in &registry.backends {
            println!(
                "  {:<18} | {:<26} | default={} | {}",
                b.kind.as_str(),
                format!("{:?}", b.support),
                b.active_by_default,
                b.detail
            );
        }
    }
    ExitCode::SUCCESS
}

fn run_embed_cmd(args: &[String]) -> ExitCode {
    let mut model_path: Option<String> = None;
    let mut prompt: Option<String> = None;
    let mut normalize = true;
    let mut json = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                i += 1;
                model_path = args.get(i).cloned();
            }
            "--prompt" => {
                i += 1;
                prompt = args.get(i).cloned();
            }
            "--no-normalize" => normalize = false,
            "--json" => json = true,
            "-h" | "--help" => {
                println!(
                    "Usage: pocketnpu embed --model <PATH> --prompt <TEXT> [--no-normalize] [--json]"
                );
                return ExitCode::SUCCESS;
            }
            other => {
                eprintln!("Unknown flag for embed: {other}");
                return ExitCode::from(2);
            }
        }
        i += 1;
    }
    let (Some(mpath), Some(text)) = (model_path, prompt) else {
        eprintln!("embed requires --model <PATH> and --prompt <TEXT>");
        return ExitCode::from(2);
    };
    let mut cfg = BundleSessionConfig::default();
    cfg.spec.model_inputs = vec![mpath];
    match BundleInferenceSession::open(cfg, HardwareProfile::collect(), None)
        .and_then(|mut s| s.embed_text(&text, normalize, None))
    {
        Ok(vec) => {
            if json {
                let out = serde_json::json!({
                    "dims": vec.len(),
                    "normalized": normalize,
                    "embedding": vec,
                });
                println!("{}", serde_json::to_string_pretty(&out).unwrap());
            } else {
                println!(
                    "Embedding: dims={} normalized={} head={:?}",
                    vec.len(),
                    normalize,
                    &vec[..vec.len().min(8)]
                );
            }
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("Embedding failed: {e}");
            ExitCode::from(1)
        }
    }
}

fn run_bench_cmd(args: &[String]) -> ExitCode {
    let mut cfg = BenchConfig {
        run_memcpy: false,
        run_gemv: false,
        run_dotprod: false,
        run_gemm: false,
        warmup_ms: 500,
        measure_ms: 300,
    };
    let mut any_suite_selected = false;
    let mut quant_suite = false;
    let mut transformer_suite = false;
    let mut vulkan_suite = false;
    let mut opencl_suite = false;
    let mut json = false;

    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        match flag {
            "-h" | "--help" => {
                print_bench_usage();
                return ExitCode::SUCCESS;
            }
            "--memcpy" => {
                cfg.run_memcpy = true;
                any_suite_selected = true;
                i += 1;
            }
            "--gemv" => {
                cfg.run_gemv = true;
                any_suite_selected = true;
                i += 1;
            }
            "--dotprod" => {
                cfg.run_dotprod = true;
                any_suite_selected = true;
                i += 1;
            }
            "--gemm" => {
                cfg.run_gemm = true;
                any_suite_selected = true;
                i += 1;
            }
            "--quant" => {
                quant_suite = true;
                i += 1;
            }
            "--transformer" => {
                transformer_suite = true;
                i += 1;
            }
            "--vulkan" => {
                vulkan_suite = true;
                i += 1;
            }
            "--opencl" => {
                opencl_suite = true;
                i += 1;
            }
            "--all" => {
                cfg.run_memcpy = true;
                cfg.run_gemv = true;
                cfg.run_dotprod = true;
                cfg.run_gemm = true;
                any_suite_selected = true;
                i += 1;
            }
            "--quick" => {
                cfg.warmup_ms = 150;
                cfg.measure_ms = 150;
                i += 1;
            }
            "--json" => {
                json = true;
                i += 1;
            }
            "--warmup-ms" | "--measure-ms" => {
                let Some(val) = args.get(i + 1) else {
                    eprintln!("Missing value for flag: {flag}");
                    return ExitCode::from(2);
                };
                match val.parse::<u64>() {
                    Ok(ms) if ms > 0 => {
                        if flag == "--warmup-ms" {
                            cfg.warmup_ms = ms;
                        } else {
                            cfg.measure_ms = ms;
                        }
                    }
                    _ => {
                        eprintln!("Invalid {flag} value: {val}");
                        return ExitCode::from(2);
                    }
                }
                i += 2;
            }
            other => {
                eprintln!("Unknown flag for bench: {other}");
                return ExitCode::from(2);
            }
        }
    }

    let hw = HardwareProfile::collect();
    if opencl_suite && !any_suite_selected && !quant_suite && !transformer_suite && !vulkan_suite {
        let cl_rep = probe_opencl();
        if json {
            println!(
                "{}",
                serde_json::to_string_pretty(&cl_rep)
                    .unwrap_or_else(|e| format!("{{\"error\": {:?}}}", e.to_string()))
            );
        } else {
            print!("{}", format_opencl_report(&cl_rep));
        }
        return ExitCode::SUCCESS;
    }
    if vulkan_suite && !any_suite_selected && !quant_suite && !transformer_suite {
        let vrep = run_vulkan_benchmarks_and_calibrate();
        if json {
            println!(
                "{}",
                serde_json::to_string_pretty(&vrep)
                    .unwrap_or_else(|e| format!("{{\"error\": {:?}}}", e.to_string()))
            );
        } else {
            print!("{}", format_vulkan_report(&vrep));
        }
        let parity_ok = !vrep.available || vrep.parity_checks.iter().all(|c| c.passed);
        return if parity_ok {
            ExitCode::SUCCESS
        } else {
            ExitCode::from(1)
        };
    }
    if transformer_suite && !any_suite_selected && !quant_suite {
        let plan = ClusterExecutionPlan::from_hardware(&hw);
        let pool = (!plan.decode_cores.is_empty()).then(|| ClusterPool::new(&plan.decode_cores));
        match run_transformer_parity_suite(None, &hw.cpu.isa, &hw.memory, pool.as_ref(), None) {
            Ok(trep) => {
                if json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&trep)
                            .unwrap_or_else(|e| format!("{{\"error\": {:?}}}", e.to_string()))
                    );
                } else {
                    print!("{}", format_transformer_report(&trep));
                }
                return if trep.all_passed {
                    ExitCode::SUCCESS
                } else {
                    ExitCode::from(1)
                };
            }
            Err(e) => {
                eprintln!("Transformer parity suite failed: {e}");
                return ExitCode::from(1);
            }
        }
    }
    if quant_suite && !any_suite_selected {
        let qrep = run_quant_benchmarks(&hw, cfg.warmup_ms, cfg.measure_ms);
        if json {
            println!(
                "{}",
                serde_json::to_string_pretty(&qrep)
                    .unwrap_or_else(|e| format!("{{\"error\": {:?}}}", e.to_string()))
            );
        } else {
            print!("{}", format_quant_bench_text(&qrep));
        }
        return if qrep.all_parity_passed {
            ExitCode::SUCCESS
        } else {
            ExitCode::from(1)
        };
    }

    if !any_suite_selected {
        cfg.run_memcpy = true;
        cfg.run_gemv = true;
        cfg.run_dotprod = true;
        cfg.run_gemm = true;
    }

    let result = run_benchmarks(&hw, &cfg);
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&result)
                .unwrap_or_else(|e| format!("{{\"error\": {:?}}}", e.to_string()))
        );
    } else {
        print!("{}", format_bench_text(&result));
    }
    if quant_suite {
        let qrep = run_quant_benchmarks(&hw, cfg.warmup_ms, cfg.measure_ms);
        if json {
            println!(
                "{}",
                serde_json::to_string_pretty(&qrep)
                    .unwrap_or_else(|e| format!("{{\"error\": {:?}}}", e.to_string()))
            );
        } else {
            println!();
            print!("{}", format_quant_bench_text(&qrep));
        }
        if !qrep.all_parity_passed {
            return ExitCode::from(1);
        }
    }
    if transformer_suite {
        let plan = ClusterExecutionPlan::from_hardware(&hw);
        let pool = (!plan.decode_cores.is_empty()).then(|| ClusterPool::new(&plan.decode_cores));
        match run_transformer_parity_suite(None, &hw.cpu.isa, &hw.memory, pool.as_ref(), None) {
            Ok(trep) => {
                if json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&trep)
                            .unwrap_or_else(|e| format!("{{\"error\": {:?}}}", e.to_string()))
                    );
                } else {
                    println!();
                    print!("{}", format_transformer_report(&trep));
                }
                if !trep.all_passed {
                    return ExitCode::from(1);
                }
            }
            Err(e) => {
                eprintln!("Transformer parity suite failed: {e}");
                return ExitCode::from(1);
            }
        }
    }
    if vulkan_suite {
        let vrep = run_vulkan_benchmarks_and_calibrate();
        if json {
            println!(
                "{}",
                serde_json::to_string_pretty(&vrep)
                    .unwrap_or_else(|e| format!("{{\"error\": {:?}}}", e.to_string()))
            );
        } else {
            println!();
            print!("{}", format_vulkan_report(&vrep));
        }
        if vrep.available && vrep.parity_checks.iter().any(|c| !c.passed) {
            return ExitCode::from(1);
        }
    }
    ExitCode::SUCCESS
}

fn run_plan(args: &[String]) -> ExitCode {
    let mut params_b_override: Option<f64> = None;
    let mut quant_override: Option<QuantType> = None;
    let mut ctx: usize = 4096;
    let mut kv_dtype = KvCacheDtype::F16;
    let mut layers_override: Option<usize> = None;
    let mut kv_heads_override: Option<usize> = None;
    let mut head_dim_override: Option<usize> = None;
    let mut model_path: Option<String> = None;
    let mut mmproj_path: Option<String> = None;
    let mut mtp_path: Option<String> = None;
    let mut ple_path: Option<String> = None;
    let mut cache_dir: Option<PathBuf> = None;
    let mut bundle_mode = false;
    let mut profile = OperatingProfile::Balanced;
    let mut profile_requested = false;
    let mut offline_only = false;
    let mut mtp_policy = MtpPolicy::Auto;
    let mut calibrate = false;
    let mut json = false;

    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        if flag == "-h" || flag == "--help" {
            print_plan_usage();
            return ExitCode::SUCCESS;
        }
        if flag == "--json" {
            json = true;
            i += 1;
            continue;
        }
        if flag == "--offline" {
            offline_only = true;
            i += 1;
            continue;
        }
        if flag == "--calibrate" {
            calibrate = true;
            i += 1;
            continue;
        }
        if flag == "--bundle" {
            bundle_mode = true;
            i += 1;
            continue;
        }
        let Some(val) = args.get(i + 1) else {
            eprintln!("Missing value for flag: {flag}");
            return ExitCode::from(2);
        };
        match flag {
            "--model" => model_path = Some(val.clone()),
            "--mmproj" => {
                mmproj_path = Some(val.clone());
                bundle_mode = true;
            }
            "--mtp" => {
                mtp_path = Some(val.clone());
                bundle_mode = true;
            }
            "--ple" => {
                ple_path = Some(val.clone());
                bundle_mode = true;
            }
            "--cache-dir" => cache_dir = Some(PathBuf::from(val)),
            "--profile" => match OperatingProfile::parse(val) {
                Some(p) => {
                    profile = p;
                    profile_requested = true;
                }
                None => {
                    eprintln!("Unsupported --profile '{val}' (try max-performance|balanced|battery-saver|low-ram|ultra-low-ram|storage-streaming|offline-only|cloud-assisted)");
                    return ExitCode::from(2);
                }
            },
            "--mtp-policy" => match parse_mtp_policy(val) {
                Some(mp) => mtp_policy = mp,
                None => {
                    eprintln!("Unsupported --mtp-policy '{val}' (try auto|enable|disable)");
                    return ExitCode::from(2);
                }
            },
            "--params-b" => match val.parse::<f64>() {
                Ok(v) if v > 0.0 => params_b_override = Some(v),
                _ => {
                    eprintln!("Invalid --params-b value: {val}");
                    return ExitCode::from(2);
                }
            },
            "--quant" => match QuantType::parse(val) {
                Some(q) => quant_override = Some(q),
                None => {
                    eprintln!(
                        "Unsupported quant '{val}' (try Q4_K, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q5_K, Q6_K, Q8_K, IQ4_NL, IQ4_XS, F16, F32)"
                    );
                    return ExitCode::from(2);
                }
            },
            "--ctx" | "--context-len" => match val.parse::<usize>() {
                Ok(v) if v > 0 => ctx = v,
                _ => {
                    eprintln!("Invalid {flag} value: {val}");
                    return ExitCode::from(2);
                }
            },
            "--kv" => match KvCacheDtype::parse(val) {
                Some(k) => kv_dtype = k,
                None => {
                    eprintln!("Unsupported --kv value '{val}' (try F16 or Q8_0)");
                    return ExitCode::from(2);
                }
            },
            "--layers" => match val.parse::<usize>() {
                Ok(v) if v > 0 => layers_override = Some(v),
                _ => {
                    eprintln!("Invalid --layers value: {val}");
                    return ExitCode::from(2);
                }
            },
            "--kv-heads" => match val.parse::<usize>() {
                Ok(v) if v > 0 => kv_heads_override = Some(v),
                _ => {
                    eprintln!("Invalid --kv-heads value: {val}");
                    return ExitCode::from(2);
                }
            },
            "--head-dim" => match val.parse::<usize>() {
                Ok(v) if v > 0 => head_dim_override = Some(v),
                _ => {
                    eprintln!("Invalid --head-dim value: {val}");
                    return ExitCode::from(2);
                }
            },
            other => {
                eprintln!("Unknown flag for plan: {other}");
                return ExitCode::from(2);
            }
        }
        i += 2;
    }

    if offline_only {
        profile = OperatingProfile::OfflineOnly;
        profile_requested = true;
    }
    let mut params_b: f64 = 1.5;
    let mut quant = QuantType::Q4_K;
    let mut layers: usize = 28;
    let mut kv_heads: usize = 2;
    let mut head_dim: usize = 128;
    let mut exact_weights_bytes: Option<u64> = None;
    let mut discovered_bundle: Option<ModelBundle> = None;

    let is_bundle_path = bundle_mode
        || model_path.as_deref().is_some_and(|p| {
            PathBuf::from(p).is_dir() || p.starts_with("http://") || p.starts_with("https://")
        });
    if is_bundle_path && model_path.is_some() {
        let spec = BundleInputSpec {
            model_inputs: model_path.iter().cloned().collect(),
            mmproj_input: mmproj_path,
            mtp_input: mtp_path,
            ple_input: ple_path,
            cache_dir,
            offline_only: profile.requires_offline(),
            ..Default::default()
        };
        match ModelBundle::discover_and_validate(&spec) {
            Ok(b) => {
                let meta = &b.primary().meta;
                if meta.total_params > 0 {
                    params_b = meta.total_params as f64 / 1_000_000_000.0;
                }
                quant = meta.quant_type;
                layers = meta.n_layers;
                kv_heads = meta.kv_heads;
                head_dim = meta.head_dim;
                exact_weights_bytes = Some(b.components.iter().map(|c| c.provider.len()).sum());
                discovered_bundle = Some(b);
            }
            Err(e) => {
                eprintln!("Bundle validation failed: {e}");
                return ExitCode::from(2);
            }
        }
    } else if let Some(ref path) = model_path {
        match read_gguf_meta(path) {
            Ok(meta) => {
                if let Err(e) = meta.validate_bundle_llm_support() {
                    eprintln!("Incompatible GGUF '{path}': {e}");
                    return ExitCode::from(2);
                }
                if meta.total_params > 0 {
                    params_b = meta.total_params as f64 / 1_000_000_000.0;
                }
                quant = meta.quant_type;
                layers = meta.n_layers;
                kv_heads = meta.kv_heads;
                head_dim = meta.head_dim;
                exact_weights_bytes = meta.exact_weights_bytes;
            }
            Err(e) => {
                eprintln!("Failed to read GGUF header '{path}': {e}");
                return ExitCode::from(2);
            }
        }
    }

    if let Some(v) = params_b_override {
        params_b = v;
        exact_weights_bytes = None;
    }
    if let Some(q) = quant_override {
        quant = q;
        exact_weights_bytes = None;
    }
    if let Some(v) = layers_override {
        layers = v;
    }
    if let Some(v) = kv_heads_override {
        kv_heads = v;
    }
    if let Some(v) = head_dim_override {
        head_dim = v;
    }

    let hw = HardwareProfile::collect();
    let bench_report: Option<BenchmarkReport> = if calibrate {
        let cfg = BenchConfig {
            run_memcpy: true,
            run_gemv: true,
            run_dotprod: false,
            run_gemm: true,
            warmup_ms: 250,
            measure_ms: 200,
        };
        Some(run_benchmarks(&hw, &cfg))
    } else {
        None
    };

    let input = ModelBudgetInput {
        params_billions: params_b,
        weight_quant: quant,
        num_layers: layers,
        num_kv_heads: kv_heads,
        head_dim,
        context_len: ctx,
        kv_dtype,
        exact_weights_bytes,
    };
    let fit = ModelFitAssessment::estimate(&input, &hw.memory);
    let mut plan = ClusterExecutionPlan::from_hardware_calibrated(&hw, bench_report.as_ref());
    let (schedule_out, bundle_out) = if let Some(ref b) = discovered_bundle {
        let caps = b.primary().provider.capabilities();
        let total_b: u64 = b.components.iter().map(|c| c.provider.len()).sum();
        let sched = AdaptiveResourceScheduler::plan(&AdaptiveScheduleInput {
            hardware: &hw,
            memory: &hw.memory,
            storage: caps,
            benchmark: bench_report.as_ref(),
            profile,
            trunk_non_expert_bytes: b.primary().provider.len().min(usize::MAX as u64) as usize,
            total_model_bytes: total_b,
            requested_context_len: Some(ctx),
            requested_mtp_policy: mtp_policy,
        });
        (Some(sched), Some(b.summary_report()))
    } else if profile_requested {
        let default_caps = pocketnpu_core::storage_provider::StorageCapabilities {
            kind: pocketnpu_core::storage_provider::StorageTier::InternalFlash,
            total_bytes: exact_weights_bytes.unwrap_or(0),
            est_seq_mb_s: 500.0,
            est_rand_latency_us: 150.0,
            est_rand_iops: 30_000.0,
            energy_cost_score: 1,
            suitable_for_live_weights: true,
            supports_range_reads: true,
            is_remote: false,
            filesystem: None,
        };
        let sched = AdaptiveResourceScheduler::plan(&AdaptiveScheduleInput {
            hardware: &hw,
            memory: &hw.memory,
            storage: &default_caps,
            benchmark: bench_report.as_ref(),
            profile,
            trunk_non_expert_bytes: (fit.weights_kib.saturating_mul(1024)).min(usize::MAX as u64)
                as usize,
            total_model_bytes: fit.weights_kib.saturating_mul(1024),
            requested_context_len: Some(ctx),
            requested_mtp_policy: mtp_policy,
        });
        (Some(sched), None)
    } else {
        (None, None)
    };

    if let Some(schedule) = &schedule_out {
        plan.limit_threads(schedule.decode_threads, schedule.prefill_threads);
    }
    if json {
        if schedule_out.is_none() && bundle_out.is_none() {
            println!("{}", format_plan_json(&fit, &plan));
            return ExitCode::SUCCESS;
        }
        let payload = PlanJsonOutput {
            fit,
            plan,
            schedule: schedule_out,
            bundle: bundle_out,
        };
        println!(
            "{}",
            serde_json::to_string_pretty(&payload)
                .unwrap_or_else(|e| format!("{{\"error\": {:?}}}", e.to_string()))
        );
        return ExitCode::SUCCESS;
    }

    let strategy = quant.v1_kernel_strategy_for_cpu(&hw.cpu);

    println!("=== PocketNPU v1.0 Execution & Memory Plan ===");
    println!(
        "Model: {:.2}B {} | ctx={} | KV={} (layers={}, kv_heads={}, head_dim={})",
        params_b,
        quant.as_str(),
        ctx,
        kv_dtype.as_str(),
        layers,
        kv_heads,
        head_dim
    );
    println!("Kernel strategy: {:?}", strategy);
    println!("Weight layout mode: {:?}", plan.weight_layout);
    println!(
        "Decode-pinned cores (M=1): {:?} (max_decode_threads={})",
        plan.decode_cores, plan.max_decode_threads
    );
    if let Some(cal) = &plan.calibration_summary {
        println!("Calibration: {cal}");
    }
    if let Some(rec) = &plan.thermal_throttle_recommendation {
        println!("Thermal advisory: {rec}");
    }
    println!("Prefill core weights (per-mille of total work):");
    for share in &plan.prefill_shares {
        println!(
            "  core {:>2} [{}]: {:.1}%",
            share.core_id,
            share.role.as_str(),
            share.weight_permille as f64 / 10.0
        );
    }
    println!(
        "Memory fit: weights={:.1} MiB + kv={:.1} MiB + scratch={:.1} MiB = {:.1} MiB / safe_budget={:.1} MiB -> {}",
        fit.weights_kib as f64 / 1024.0,
        fit.kv_cache_kib as f64 / 1024.0,
        fit.scratch_arena_kib as f64 / 1024.0,
        fit.total_required_kib as f64 / 1024.0,
        fit.device_safe_budget_kib as f64 / 1024.0,
        if !fit.weights_known {
            "UNKNOWN QUANT GEOMETRY (cannot verify safe fit)"
        } else if fit.fits_without_zram_thrash {
            "FITS (no zRAM thrash)"
        } else {
            "EXCEEDS SAFE RAM BUDGET"
        }
    );
    if let Some(ref sched) = schedule_out {
        println!(
            "Profile [{}]: mode={:?} | expert_cache={} MiB | kv={} | ctx={} | prefill_t={} decode_t={} io_t={} | mtp={}",
            sched.profile.as_str(),
            sched.memory_mode,
            sched.expert_cache_budget_bytes / (1024 * 1024),
            sched.kv_dtype.as_str(),
            sched.max_context_len,
            sched.prefill_threads,
            sched.decode_threads,
            sched.io_threads,
            sched.mtp_recommended
        );
        for n in &sched.notes {
            println!("  note: {n}");
        }
    }

    ExitCode::SUCCESS
}

fn run_inspect_cmd(args: &[String]) -> ExitCode {
    let mut model_path: Option<String> = None;
    let mut mmproj_path: Option<String> = None;
    let mut mtp_path: Option<String> = None;
    let mut ple_path: Option<String> = None;
    let mut cache_dir: Option<PathBuf> = None;
    let mut bundle_mode = false;
    let mut offline_only = false;
    let mut self_test = false;
    let mut temp_dir: Option<PathBuf> = None;
    let mut verify_kernels = false;
    let mut verify_transformer = false;
    let mut kv_dtype = KvCacheDtype::F16;
    let mut pack_out: Option<PathBuf> = None;
    let mut exp_store_out: Option<PathBuf> = None;
    let mut json = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("--model expects a file path");
                    return ExitCode::from(2);
                };
                model_path = Some(val.clone());
            }
            "--mmproj" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("--mmproj expects a file path or URL");
                    return ExitCode::from(2);
                };
                mmproj_path = Some(val.clone());
                bundle_mode = true;
            }
            "--mtp" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("--mtp expects a file path or URL");
                    return ExitCode::from(2);
                };
                mtp_path = Some(val.clone());
                bundle_mode = true;
            }
            "--ple" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("--ple expects a file path or URL");
                    return ExitCode::from(2);
                };
                ple_path = Some(val.clone());
                bundle_mode = true;
            }
            "--cache-dir" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("--cache-dir expects a directory path");
                    return ExitCode::from(2);
                };
                cache_dir = Some(PathBuf::from(val));
            }
            "--bundle" => bundle_mode = true,
            "--offline" => offline_only = true,
            "--self-test" => self_test = true,
            "--verify-kernels" => verify_kernels = true,
            "--verify-transformer" => verify_transformer = true,
            "--kv" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("--kv expects F16 or Q8_0");
                    return ExitCode::from(2);
                };
                match KvCacheDtype::parse(val) {
                    Some(k) => kv_dtype = k,
                    None => {
                        eprintln!("Unsupported --kv '{val}' (expected F16 or Q8_0)");
                        return ExitCode::from(2);
                    }
                }
            }
            "--pack" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("--pack expects an output .pnpu-pack path");
                    return ExitCode::from(2);
                };
                pack_out = Some(PathBuf::from(val));
            }
            "--exp-store" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("--exp-store expects an output .pnpu-exp path");
                    return ExitCode::from(2);
                };
                exp_store_out = Some(PathBuf::from(val));
                bundle_mode = true;
            }
            "--temp-dir" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("--temp-dir expects a directory path");
                    return ExitCode::from(2);
                };
                temp_dir = Some(PathBuf::from(val));
            }
            "--json" => json = true,
            "-h" | "--help" => {
                print_inspect_usage();
                return ExitCode::SUCCESS;
            }
            other => {
                eprintln!("Unknown option for inspect: {other}");
                print_inspect_usage();
                return ExitCode::from(2);
            }
        }
        i += 1;
    }

    if model_path.is_none() && !self_test {
        eprintln!("inspect requires --model <PATH> or --self-test");
        print_inspect_usage();
        return ExitCode::from(2);
    }

    if let Some(ref mp) = model_path {
        if !bundle_mode && PathBuf::from(mp).is_file() {
            if let Ok(fmt_rep) = inspect_model_format_path(mp) {
                if !matches!(fmt_rep.format, ModelFormat::Gguf) {
                    if json {
                        println!("{}", serde_json::to_string_pretty(&fmt_rep).unwrap());
                    } else {
                        println!(
                            "Format: {} | tensors={} | executable={}\n{}",
                            fmt_rep.format.as_str(),
                            fmt_rep.tensor_count,
                            fmt_rep.executable_in_runtime,
                            fmt_rep.note
                        );
                    }
                    return ExitCode::SUCCESS;
                }
            }
        }
    }

    if bundle_mode
        || model_path.as_deref().is_some_and(|p| {
            PathBuf::from(p).is_dir() || p.starts_with("http://") || p.starts_with("https://")
        })
    {
        let mut model_inputs = Vec::new();
        if let Some(m) = model_path {
            model_inputs.push(m);
        }
        let spec = BundleInputSpec {
            model_inputs,
            mmproj_input: mmproj_path,
            mtp_input: mtp_path,
            ple_input: ple_path,
            cache_dir,
            offline_only,
            ..Default::default()
        };
        match ModelBundle::discover_and_validate(&spec) {
            Ok(bundle) => {
                let exp_store_rep = if let Some(ref out_p) = exp_store_out {
                    match build_expert_store_sidecar(&bundle, out_p) {
                        Ok(er) => Some(er),
                        Err(e) => {
                            eprintln!("Failed to build .pnpu-exp sidecar: {e}");
                            return ExitCode::from(1);
                        }
                    }
                } else {
                    None
                };
                let rep = bundle.summary_report();
                if json {
                    let payload = BundleInspectJsonOutput {
                        bundle: rep,
                        exp_store: exp_store_rep,
                    };
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&payload)
                            .unwrap_or_else(|e| format!("{{\"error\": {:?}}}", e.to_string()))
                    );
                } else {
                    println!("=== PocketNPU Multi-Component GGUF Bundle ===");
                    println!(
                        "Primary Arch : {} | Name: {}",
                        rep.primary_arch,
                        rep.model_name.as_deref().unwrap_or("<unnamed>")
                    );
                    println!(
                        "Shards/Index : split_count={} tensors={} total_weights={:.2} MiB",
                        rep.split_count,
                        rep.total_tensors_indexed,
                        rep.total_weight_bytes as f64 / (1024.0 * 1024.0)
                    );
                    println!(
                        "Components   : ple={} mmproj={} embedded_mtp={} external_mtp={} redundant_mtp={}",
                        rep.has_ple_table,
                        rep.has_mmproj,
                        rep.has_embedded_mtp,
                        rep.has_external_mtp,
                        rep.redundant_external_mtp
                    );
                    for c in &rep.components {
                        println!(
                            "  - [{}] {} | arch={} | {} tensors | {:.2} MiB | tier={} live_ok={}",
                            c.role,
                            c.source_id,
                            c.arch,
                            c.tensor_count,
                            c.file_bytes as f64 / (1024.0 * 1024.0),
                            c.storage.kind.as_str(),
                            c.storage.suitable_for_live_weights
                        );
                    }
                    for w in &rep.live_streaming_warnings {
                        println!("WARNING      : {w}");
                    }
                    if let Some(ref er) = exp_store_rep {
                        println!(
                            "ExpStore Built: {} | layers={} experts/layer={} max_exp={} KiB total={:.2} MiB",
                            er.out_path,
                            er.layers_packed,
                            er.experts_per_layer,
                            er.max_expert_bytes / 1024,
                            er.file_bytes as f64 / (1024.0 * 1024.0)
                        );
                    }
                }
                return ExitCode::SUCCESS;
            }
            Err(e) => {
                eprintln!("Bundle validation failed: {e}");
                return ExitCode::from(2);
            }
        }
    }

    let hw = HardwareProfile::collect();
    let mut temp_gguf_cleanup: Option<PathBuf> = None;

    let (source, report_res, active_path): (&str, _, Option<String>) =
        if let Some(ref path) = model_path {
            (
                path.as_str(),
                verify_loader_on_path(path, &hw.memory, None),
                Some(path.clone()),
            )
        } else if verify_kernels || pack_out.is_some() {
            let dir = temp_dir.clone().unwrap_or_else(std::env::temp_dir);
            let p = dir.join(format!(
                "pocketnpu_inspect_quant_{}.gguf",
                std::process::id()
            ));
            let bytes = build_synthetic_multi_quant_gguf(8, 512);
            if let Err(e) = std::fs::write(&p, &bytes) {
                eprintln!("Failed to create temp multi-quant GGUF: {e}");
                return ExitCode::from(1);
            }
            temp_gguf_cleanup = Some(p.clone());
            let p_str = p.to_string_lossy().into_owned();
            let res = verify_loader_on_path(&p_str, &hw.memory, None);
            ("synthetic_multi_quant_gguf", res, Some(p_str))
        } else {
            (
                "synthetic_4mib_gguf_self_test",
                verify_loader_synthetic(temp_dir.as_deref(), &hw.memory, 4 * 1024 * 1024),
                None,
            )
        };

    let report = match report_res {
        Ok(r) => r,
        Err(e) => {
            if let Some(p) = temp_gguf_cleanup {
                let _ = std::fs::remove_file(p);
            }
            eprintln!("Loader verification failed ({source}): {e}");
            return ExitCode::from(1);
        }
    };

    let mut kernel_summary: Option<GgufKernelSummary> = None;
    let mut pack_report: Option<PackBuildReport> = None;
    let mut transformer_probe: Option<MappedTransformerProbe> = None;
    let mut transformer_parity: Option<TransformerVerificationReport> = None;
    let mut pack_parity_ok = true;
    let mut transformer_ok = true;

    if (verify_kernels || pack_out.is_some() || (verify_transformer && model_path.is_some()))
        && active_path.is_some()
    {
        let p_str = active_path.as_deref().unwrap();
        match MappedGgufFile::open(p_str, &hw.memory, MemoryGatePolicy::Safe) {
            Ok(mapped) => {
                if verify_kernels {
                    kernel_summary = Some(verify_mapped_gguf_kernels(&mapped));
                }
                let mut opened_pack: Option<MappedPnpuPack> = None;
                if let Some(ref out_p) = pack_out {
                    match build_pnpu_pack_sidecar(
                        &mapped,
                        out_p,
                        &hw.cpu.isa,
                        &hw.memory,
                        MemoryGatePolicy::Safe,
                    ) {
                        Ok(rep) => {
                            if rep.packed_tensors > 0 {
                                match MappedPnpuPack::open(
                                    &out_p.to_string_lossy(),
                                    &hw.memory,
                                    MemoryGatePolicy::Safe,
                                ) {
                                    Ok(mp) => {
                                        if let Some(first) = mp.tensors().first() {
                                            let act = vec![0.02f32; first.cols];
                                            let mut out = vec![0.0f32; first.rows];
                                            if mp
                                                .gemv(&first.name, &act, &mut out, None, None)
                                                .is_err()
                                            {
                                                pack_parity_ok = false;
                                            }
                                        }
                                        opened_pack = Some(mp);
                                    }
                                    Err(e) => {
                                        eprintln!("Failed to mmap built .pnpu-pack: {e}");
                                        pack_parity_ok = false;
                                    }
                                }
                            }
                            pack_report = Some(rep);
                        }
                        Err(e) => {
                            eprintln!("Failed to build .pnpu-pack: {e}");
                            pack_parity_ok = false;
                        }
                    }
                }
                if verify_transformer && model_path.is_some() {
                    let plan = ClusterExecutionPlan::from_hardware(&hw);
                    let pool = (!plan.decode_cores.is_empty())
                        .then(|| ClusterPool::new(&plan.decode_cores));
                    match probe_mapped_gguf_transformer(
                        &mapped,
                        opened_pack.as_ref(),
                        kv_dtype,
                        16,
                        pool.as_ref(),
                        None,
                    ) {
                        Ok(probe) => {
                            if !probe.layer0_passed {
                                transformer_ok = false;
                            }
                            transformer_probe = Some(probe);
                        }
                        Err(e) => {
                            eprintln!("Transformer probe failed: {e}");
                            transformer_ok = false;
                        }
                    }
                }
            }
            Err(e) => {
                eprintln!("Failed to map GGUF for inspection: {e}");
                pack_parity_ok = false;
                if verify_transformer && model_path.is_some() {
                    transformer_ok = false;
                }
            }
        }
    }

    if verify_transformer && model_path.is_none() {
        let plan = ClusterExecutionPlan::from_hardware(&hw);
        let pool = (!plan.decode_cores.is_empty()).then(|| ClusterPool::new(&plan.decode_cores));
        match run_transformer_parity_suite(
            temp_dir.as_deref(),
            &hw.cpu.isa,
            &hw.memory,
            pool.as_ref(),
            None,
        ) {
            Ok(rep) => {
                if !rep.all_passed {
                    transformer_ok = false;
                }
                transformer_parity = Some(rep);
            }
            Err(e) => {
                eprintln!("Transformer parity self-test failed: {e}");
                transformer_ok = false;
            }
        }
    }

    if let Some(p) = temp_gguf_cleanup {
        let _ = std::fs::remove_file(p);
    }

    if json {
        let out = InspectJsonOutput {
            source,
            report: &report,
            kernel_summary: kernel_summary.clone(),
            pack_report: pack_report.clone(),
            transformer_probe: transformer_probe.clone(),
            transformer_parity: transformer_parity.clone(),
        };
        println!(
            "{}",
            serde_json::to_string_pretty(&out)
                .unwrap_or_else(|e| format!("{{\"error\": {:?}}}", e.to_string()))
        );
    } else {
        print!("{}", format_loader_text(source, &report));
        if let Some(ref ks) = kernel_summary {
            println!("--- Kernel Inspection ---");
            println!("Tensor Quants  : {:?}", ks.quant_counts);
            if let Some(ref tn) = ks.tested_tensor {
                println!(
                    "Tested Matrix  : {} [{}] shape={:?} rows_checked={}",
                    tn,
                    ks.tested_quant.as_deref().unwrap_or("?"),
                    ks.tested_shape,
                    ks.tested_rows_checked
                );
            }
            if let Some(ref par) = ks.parity_vs_dequant {
                println!(
                    "Kernel Parity  : cos={:.6} rms={:.6} max_abs={:.6} -> {}",
                    par.cosine_similarity,
                    par.rms_err,
                    par.max_abs_err,
                    if ks.kernel_passed { "PASS" } else { "FAIL" }
                );
            }
        }
        if let Some(ref pr) = pack_report {
            println!("--- .pnpu-pack Sidecar ---");
            println!(
                "Sidecar        : {} (v{}, isa={:#x}, {} bytes, packed={}, arm64_stripes={}, skipped_fallback={})",
                pr.out_path,
                pr.pack_version,
                pr.target_isa_flags,
                pr.file_bytes,
                pr.packed_tensors,
                pr.arm64_stripe_tensors,
                pr.skipped_fallback_tensors
            );
        }
        if let Some(ref tp) = transformer_probe {
            println!();
            print!("{}", format_mapped_probe_text(tp));
        }
        if let Some(ref tr) = transformer_parity {
            println!();
            print!("{}", format_transformer_report(tr));
        }
    }

    let kernel_ok = kernel_summary
        .as_ref()
        .map(|k| k.kernel_passed)
        .unwrap_or(true);
    if report.checksums_match_across_5_loads
        && report.arena_aligned_64
        && kernel_ok
        && pack_parity_ok
        && transformer_ok
    {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}

fn format_plan_json(fit: &ModelFitAssessment, plan: &ClusterExecutionPlan) -> String {
    let payload = PlanJsonOutput {
        fit: fit.clone(),
        plan: plan.clone(),
        schedule: None,
        bundle: None,
    };
    serde_json::to_string_pretty(&payload)
        .unwrap_or_else(|e| format!("{{\"error\": {:?}}}", e.to_string()))
}

fn parse_mtp_policy(val: &str) -> Option<MtpPolicy> {
    match val.trim().to_ascii_lowercase().as_str() {
        "auto" => Some(MtpPolicy::Auto),
        "enable" | "on" | "force" | "force-enable" | "true" => Some(MtpPolicy::ForceEnable),
        "disable" | "off" | "force-disable" | "false" => Some(MtpPolicy::ForceDisable),
        _ => None,
    }
}

fn run_generate_cmd(args: &[String]) -> ExitCode {
    use std::io::Write;

    let mut model_path: Option<String> = None;
    let mut pack_path: Option<String> = None;
    let mut mmproj_path: Option<String> = None;
    let mut mtp_path: Option<String> = None;
    let mut ple_path: Option<String> = None;
    let mut exp_store_path: Option<PathBuf> = None;
    let mut cache_dir: Option<PathBuf> = None;
    let mut bundle_mode = false;
    let mut profile = OperatingProfile::Balanced;
    let mut profile_overridden = false;
    let mut mtp_policy = MtpPolicy::Auto;
    let mut mtp_overridden = false;
    let mut enable_thinking = true;
    let mut effort_override: Option<serve::ReasoningEffort> = None;
    let mut max_tokens_overridden = false;
    let mut offline_only = false;
    let mut self_test = false;
    let mut use_pack = false;
    let mut temp_dir: Option<PathBuf> = None;
    let mut prompt: Option<String> = None;
    let mut image_path: Option<String> = None;
    let mut system: Option<String> = None;
    let mut raw_prompt = false;
    let mut max_tokens = 64usize;
    let mut ctx = 512usize;
    let mut ctx_overridden = false;
    let mut kv_dtype = KvCacheDtype::F16;
    let mut kv_overridden = false;
    let mut sampling = SamplingParams::default();
    let mut calibrate = false;
    let mut vulkan_prefill = false;
    let mut show_special = false;
    let mut json = false;

    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        match flag {
            "-h" | "--help" => {
                print_run_usage();
                return ExitCode::SUCCESS;
            }
            "--bundle" => bundle_mode = true,
            "--no-thinking" => enable_thinking = false,
            "--offline" => offline_only = true,
            "--self-test" => self_test = true,
            "--use-pack" => use_pack = true,
            "--raw" => raw_prompt = true,
            "--calibrate" => calibrate = true,
            "--vulkan-prefill" => vulkan_prefill = true,
            "--show-special" => show_special = true,
            "--json" => json = true,
            "--model" | "--pack" | "--mmproj" | "--mtp" | "--ple" | "--exp-store"
            | "--cache-dir" | "--profile" | "--mtp-policy" | "--effort" | "--prompt"
            | "--prompt-file" | "--image" | "--system" | "--max-tokens" | "--ctx"
            | "--context-len" | "--kv" | "--temp" | "--top-k" | "--top-p" | "--repeat-penalty"
            | "--seed" | "--temp-dir" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("Missing value for flag: {flag}");
                    return ExitCode::from(2);
                };
                match flag {
                    "--model" => model_path = Some(val.clone()),
                    "--pack" => pack_path = Some(val.clone()),
                    "--mmproj" => {
                        mmproj_path = Some(val.clone());
                        bundle_mode = true;
                    }
                    "--mtp" => {
                        mtp_path = Some(val.clone());
                        bundle_mode = true;
                    }
                    "--ple" => {
                        ple_path = Some(val.clone());
                        bundle_mode = true;
                    }
                    "--exp-store" => {
                        exp_store_path = Some(PathBuf::from(val));
                        bundle_mode = true;
                    }
                    "--cache-dir" => {
                        cache_dir = Some(PathBuf::from(val));
                        bundle_mode = true;
                    }
                    "--profile" => match OperatingProfile::parse(val) {
                        Some(p) => {
                            profile = p;
                            profile_overridden = true;
                        }
                        None => {
                            eprintln!("Unsupported --profile '{val}'");
                            return ExitCode::from(2);
                        }
                    },
                    "--mtp-policy" => match parse_mtp_policy(val) {
                        Some(mp) => {
                            mtp_policy = mp;
                            mtp_overridden = true;
                        }
                        None => {
                            eprintln!("Unsupported --mtp-policy '{val}' (try auto|enable|disable)");
                            return ExitCode::from(2);
                        }
                    },
                    "--prompt" => prompt = Some(val.clone()),
                    "--image" => image_path = Some(val.clone()),
                    "--prompt-file" => match std::fs::read_to_string(val) {
                        Ok(s) => prompt = Some(s),
                        Err(e) => {
                            eprintln!("Failed to read prompt file '{val}': {e}");
                            return ExitCode::from(2);
                        }
                    },
                    "--system" => system = Some(val.clone()),
                    "--temp-dir" => temp_dir = Some(PathBuf::from(val)),
                    "--effort" => match serve::ReasoningEffort::parse(val) {
                        Some(e) => {
                            effort_override = Some(e);
                            enable_thinking = e.enable_thinking();
                        }
                        None => {
                            eprintln!(
                                "Invalid --effort '{val}' (expected off | low | high | xhigh)"
                            );
                            return ExitCode::from(2);
                        }
                    },
                    "--max-tokens" => match val.parse::<usize>() {
                        Ok(v) if v > 0 => {
                            max_tokens = v;
                            max_tokens_overridden = true;
                        }
                        _ => {
                            eprintln!("Invalid --max-tokens: {val}");
                            return ExitCode::from(2);
                        }
                    },
                    "--ctx" | "--context-len" => match val.parse::<usize>() {
                        Ok(v) if v > 0 => {
                            ctx = v;
                            ctx_overridden = true;
                        }
                        _ => {
                            eprintln!("Invalid {flag}: {val}");
                            return ExitCode::from(2);
                        }
                    },
                    "--kv" => match KvCacheDtype::parse(val) {
                        Some(k) => {
                            kv_dtype = k;
                            kv_overridden = true;
                        }
                        None => {
                            eprintln!("Unsupported --kv '{val}' (expected F16 or Q8_0)");
                            return ExitCode::from(2);
                        }
                    },
                    "--temp" => match val.parse::<f32>() {
                        Ok(v) if v >= 0.0 => sampling.temperature = v,
                        _ => {
                            eprintln!("Invalid --temp: {val}");
                            return ExitCode::from(2);
                        }
                    },
                    "--top-k" => match val.parse::<usize>() {
                        Ok(v) => sampling.top_k = v,
                        _ => {
                            eprintln!("Invalid --top-k: {val}");
                            return ExitCode::from(2);
                        }
                    },
                    "--top-p" => match val.parse::<f32>() {
                        Ok(v) if (0.0..=1.0).contains(&v) => sampling.top_p = v,
                        _ => {
                            eprintln!("Invalid --top-p: {val}");
                            return ExitCode::from(2);
                        }
                    },
                    "--repeat-penalty" => match val.parse::<f32>() {
                        Ok(v) if v > 0.0 => sampling.repeat_penalty = v,
                        _ => {
                            eprintln!("Invalid --repeat-penalty: {val}");
                            return ExitCode::from(2);
                        }
                    },
                    "--seed" => match val.parse::<u64>() {
                        Ok(v) => sampling.seed = v,
                        _ => {
                            eprintln!("Invalid --seed: {val}");
                            return ExitCode::from(2);
                        }
                    },
                    _ => unreachable!(),
                }
            }
            other => {
                eprintln!("Unknown option for run: {other}");
                print_run_usage();
                return ExitCode::from(2);
            }
        }
        i += 1;
    }

    if model_path.is_none() && !self_test {
        eprintln!("run requires --model <PATH> or --self-test");
        print_run_usage();
        return ExitCode::from(2);
    }

    let hw = HardwareProfile::collect();
    let bench_report = if calibrate {
        let cfg = BenchConfig {
            run_memcpy: true,
            run_gemv: true,
            run_dotprod: false,
            run_gemm: true,
            warmup_ms: 150,
            measure_ms: 150,
        };
        Some(run_benchmarks(&hw, &cfg))
    } else {
        None
    };
    let bench_ref = bench_report.as_ref();
    let plan = ClusterExecutionPlan::from_hardware_calibrated(&hw, bench_ref);

    let default_prompt = if self_test {
        "hello pocket"
    } else {
        "Hello! Briefly introduce yourself."
    };

    if self_test && model_path.is_none() {
        let gen_cfg = GenerationConfig {
            prompt: prompt.unwrap_or_else(|| default_prompt.to_string()),
            system,
            raw_prompt: true,
            max_tokens,
            context_len: ctx,
            kv_dtype,
            sampling,
            show_special,
            ..GenerationConfig::default()
        };
        let res = run_synthetic_generation_selftest(
            temp_dir.as_deref(),
            &hw,
            use_pack,
            &gen_cfg,
            |piece| {
                if !json {
                    print!("{piece}");
                    let _ = std::io::stdout().flush();
                }
            },
        );
        return report_classic_exit(res, json);
    }

    let mpath = model_path.as_deref().unwrap();
    let is_dir_or_url = PathBuf::from(mpath).is_dir()
        || mpath.starts_with("http://")
        || mpath.starts_with("https://");
    let explicit_bundle = bundle_mode
        || is_dir_or_url
        || image_path.is_some()
        || mmproj_path.is_some()
        || mtp_path.is_some()
        || ple_path.is_some()
        || profile_overridden
        || mtp_overridden
        || !enable_thinking
        || offline_only;

    let dense = if explicit_bundle {
        None
    } else {
        match MappedGgufFile::open_dense(mpath, &hw.memory, MemoryGatePolicy::Safe) {
            Ok(mapped) => mapped,
            Err(pocketnpu_core::loader::LoaderError::Gguf(e)) => {
                eprintln!("Incompatible GGUF '{mpath}': {e}");
                return ExitCode::from(2);
            }
            Err(e) => {
                eprintln!("Failed to mmap GGUF '{mpath}': {e}");
                return ExitCode::from(1);
            }
        }
    };
    let Some(mapped) = dense else {
        let sess_cfg = BundleSessionConfig {
            spec: BundleInputSpec {
                model_inputs: vec![mpath.to_string()],
                mmproj_input: mmproj_path,
                mtp_input: mtp_path,
                ple_input: ple_path,
                cache_dir,
                discover_siblings: true,
                offline_only,
                ..Default::default()
            },
            profile: if offline_only {
                OperatingProfile::OfflineOnly
            } else {
                profile
            },
            mtp_policy,
            exp_store_path,
            pack_path: pack_path.map(PathBuf::from),
            context_len_override: if ctx_overridden { Some(ctx) } else { None },
            kv_dtype_override: if kv_overridden { Some(kv_dtype) } else { None },
            use_pack: true,
            enable_thinking,
            allow_mmproj_text_fallback: true,
            allow_remote_streaming: None,
        };
        let mut session = match BundleInferenceSession::open(sess_cfg, hw, bench_ref) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("Failed to open bundle session for '{mpath}': {e}");
                return ExitCode::from(2);
            }
        };

        let mut images = Vec::new();
        let mut user_prompt = prompt.unwrap_or_else(|| {
            if image_path.is_some() {
                "Describe the image concisely.".to_string()
            } else {
                default_prompt.to_string()
            }
        });
        if let Some(rest) = user_prompt.trim().strip_prefix("/effort ") {
            let level = rest.split_whitespace().next().unwrap_or("");
            if let Some(parsed) = serve::ReasoningEffort::parse(level) {
                effort_override = Some(parsed);
                // Preserve KV prefixes: update thinking mode without resetting cache.
                session.cfg.enable_thinking = parsed.enable_thinking();
                let rem = rest[level.len()..].trim().to_string();
                if !rem.is_empty() {
                    user_prompt = rem;
                }
            }
        }
        if let Some(e) = effort_override {
            if !max_tokens_overridden {
                max_tokens = e.default_max_tokens(max_tokens);
            }
        }
        if let Some(ref ipath) = image_path {
            if session.bundle.mmproj().is_some() {
                match image_input::read_rgb_image(ipath) {
                    Ok(rgb) => images.push(rgb),
                    Err(e) => {
                        eprintln!("{e}");
                        return ExitCode::from(2);
                    }
                }
            } else {
                match image_input::read_pixels(ipath).and_then(|rgb| {
                    pocketnpu_core::vision::image_context(&rgb).map_err(String::from)
                }) {
                    Ok(evidence) => user_prompt = format!("{user_prompt}\n\n{evidence}"),
                    Err(e) => {
                        eprintln!("{e}");
                        return ExitCode::from(2);
                    }
                }
            }
        }
        let mut chat_messages = Vec::new();
        if let Some(sys) = system {
            if !sys.trim().is_empty() {
                chat_messages.push(ChatMessage {
                    role: "system".to_string(),
                    content: sys,
                });
            }
        }
        chat_messages.push(ChatMessage {
            role: "user".to_string(),
            content: user_prompt.clone(),
        });
        let raw_opt = if raw_prompt {
            Some(user_prompt.as_str())
        } else {
            None
        };
        let mut vulkan_backend =
            PrefillOffload::requested(vulkan_prefill && !session.is_hybrid(), &session.plan);
        let rep = session.generate_turn(
            &chat_messages,
            raw_opt,
            &images,
            max_tokens,
            &sampling,
            show_special,
            vulkan_backend
                .as_mut()
                .map(|b| b as &mut dyn PrefillGemmBackend),
            |piece| {
                if !json {
                    print!("{piece}");
                    let _ = std::io::stdout().flush();
                }
            },
            || false,
        );
        return report_bundle_exit(rep, json);
    };

    let prompt = if let Some(path) = image_path {
        match image_input::read_pixels(&path)
            .and_then(|rgb| pocketnpu_core::vision::image_context(&rgb).map_err(String::from))
        {
            Ok(evidence) => format!(
                "{}\n\n{evidence}",
                prompt
                    .as_deref()
                    .unwrap_or("Which object is most likely in this photo?")
            ),
            Err(e) => {
                eprintln!("{e}");
                return ExitCode::from(2);
            }
        }
    } else {
        prompt.unwrap_or_else(|| default_prompt.to_string())
    };
    let gen_cfg = GenerationConfig {
        prompt,
        system,
        raw_prompt,
        max_tokens,
        context_len: ctx,
        kv_dtype,
        sampling,
        show_special,
        ..GenerationConfig::default()
    };

    let tok_data = match mapped.tokenizer_data() {
        Ok(t) => t,
        Err(e) => {
            eprintln!("Failed to read GGUF tokenizer '{mpath}': {e}");
            return ExitCode::from(1);
        }
    };
    let explicit_or_auto_pack = pack_path.or_else(|| {
        let auto = format!("{mpath}.pnpu-pack");
        PathBuf::from(&auto).exists().then_some(auto)
    });
    let packed = if let Some(ref pp) = explicit_or_auto_pack {
        match MappedPnpuPack::open(pp, &hw.memory, MemoryGatePolicy::Safe) {
            Ok(p) => Some(p),
            Err(e) => {
                eprintln!("Warning: ignoring .pnpu-pack '{pp}': {e}");
                None
            }
        }
    } else {
        None
    };
    let mut vulkan_backend = PrefillOffload::requested(vulkan_prefill, &plan);
    let res = generate_from_mapped_with_backend(
        &mapped,
        packed.as_ref(),
        &tok_data,
        &plan,
        &hw,
        &gen_cfg,
        vulkan_backend
            .as_mut()
            .map(|b| b as &mut dyn PrefillGemmBackend),
        |piece| {
            if !json {
                print!("{piece}");
                let _ = std::io::stdout().flush();
            }
        },
    );
    report_classic_exit(res, json)
}

fn report_classic_exit(
    res: Result<pocketnpu_core::runner::GenerationResult, pocketnpu_core::runner::RunnerError>,
    json: bool,
) -> ExitCode {
    match res {
        Ok(report) => {
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&report)
                        .unwrap_or_else(|e| format!("{{\"error\": {:?}}}", e.to_string()))
                );
            } else {
                println!();
                println!();
                println!("{}", format_generation_summary(&report));
            }
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("Generation failed: {e}");
            ExitCode::from(1)
        }
    }
}

fn report_bundle_exit(
    res: Result<BundleTurnReport, pocketnpu_core::runtime::RuntimeError>,
    json: bool,
) -> ExitCode {
    match res {
        Ok(rep) => {
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&rep)
                        .unwrap_or_else(|e| format!("{{\"error\": {:?}}}", e.to_string()))
                );
            } else {
                println!();
                println!();
                println!("{}", format_generation_summary(&rep.generation));
                if let Some(ref ts) = rep.tensor_store {
                    println!(
                        "Cache/Storage  : hits={}/{} (byte_hit={:.1}%), read={:.2} MiB ({} ops), evictions={}, prefetch_acc={:.1}%",
                        ts.expert_cache_hits,
                        ts.expert_requests,
                        ts.byte_weighted_hit_rate() * 100.0,
                        ts.storage_bytes_read as f64 / (1024.0 * 1024.0),
                        ts.storage_read_ops,
                        ts.expert_evictions,
                        ts.prefetch_accuracy() * 100.0
                    );
                }
                if rep.multimodal_tokens_used > 0 {
                    println!(
                        "Multimodal     : {} vision tokens (encoder unloaded before decode)",
                        rep.multimodal_tokens_used
                    );
                }
                if let Some(ref note) = rep.mmproj_fallback_note {
                    println!("Multimodal note: {note}");
                }
                if let Some(ref reason) = rep.mtp_disabled_reason {
                    println!("MTP Status     : disabled ({reason})");
                } else if let (Some(d), Some(a)) = (rep.mtp_drafted, rep.mtp_accepted) {
                    println!("MTP Speculative: accepted {}/{} drafted tokens", a, d);
                }
            }
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("Bundle generation failed: {e}");
            ExitCode::from(1)
        }
    }
}

fn print_usage() {
    println!(
        "PocketNPU CLI\n\
         \n\
         Usage:\n\
           pocketnpu <COMMAND> [OPTIONS]\n\
         \n\
         Commands:\n\
           hw-report    Probe and display cross-platform hardware capabilities [--json]\n\
           backends     List verified and probed execution backends across CPU/GPU/NPU [--json]\n\
           plan         Compute memory and scheduler plan [--model <GGUF>] [--calibrate] [--json]\n\
           bench        Run pinned cluster bandwidth, NEON/DotProd/AVX2, quant & Vulkan benchmarks\n\
           inspect      Verify GGUF, SafeTensors, ONNX, .pnpu-pack, .pnpu-exp & Transformer parity\n\
           run          Run Phase 6 tokenizer + KV-cached streaming text generation [--model <PATH> | --self-test]\n\
           embed        Extract normalized embedding vector from a loaded model\n\
           image        Identify likely objects in a local JPEG or PNG\n\
           serve        Start OpenAI-compatible HTTP server (chat, completions & embeddings) [--port 8080]\n\
           version      Print version and exit\n"
    );
}

fn print_run_usage() {
    println!(
        "Usage: pocketnpu run [OPTIONS]\n\
           --model <PATH>         GGUF file, directory, split shard, or HTTP URL\n\
           --bundle               Auto-discover multi-shard / mmproj / mtp / ple bundle\n\
           --mmproj <PATH>        Optional multimodal projector GGUF\n\
           --mtp <PATH>           Optional external MTP head GGUF\n\
           --ple <PATH>           Optional external PLE/Engram table GGUF\n\
           --exp-store <PATH>     Optional 4 KiB-aligned .pnpu-exp contiguous expert store\n\
           --cache-dir <DIR>      Persistent local block cache directory\n\
           --profile <NAME>       max-performance | balanced | battery-saver | low-ram | ultra-low-ram | storage-streaming | offline-only | cloud-assisted\n\
           --mtp-policy <MODE>    auto | enable | disable (default: auto)\n\
           --no-thinking          Disable Qwen4 <think> reasoning tags\n\
           --effort <LEVEL>       off | low | high | xhigh (KV-preserving thinking mode)\n\
           --offline              Force offline-only mode (deny remote fetches)\n\
           --pack <PATH>          Optional .pnpu-pack sidecar (auto-detects <model>.pnpu-pack)\n\
           --self-test            Run offline Qwen2 synthetic GGUF end-to-end streaming self-test\n\
           --use-pack             Build and attach .pnpu-pack sidecar during --self-test\n\
           --prompt <TEXT>        User prompt (or pass --prompt-file <PATH>)\n\
           --image <PATH>         Attach local JPEG/PNG (phased mmproj ViT or fallback classifier)\n\
           --system <TEXT>        Optional system prompt for chat template\n\
           --raw                  Skip automatic chat template wrapping\n\
           --max-tokens <usize>   Max generated tokens (default: 64)\n\
           --ctx <usize>          KV cache sequence capacity (default: 512)\n\
           --kv <TYPE>            F16 | Q8_0 (default: F16)\n\
           --temp <f32>           Sampling temperature (0 = greedy, default: 0.7)\n\
           --top-k <usize>        Top-K filter (default: 40)\n\
           --top-p <f32>          Nucleus probability cutoff (default: 0.9)\n\
           --repeat-penalty <f32> Repetition penalty (default: 1.1)\n\
           --seed <u64>           PRNG seed (default: 42)\n\
           --calibrate            Calibrate cluster prefill weights before running\n\
           --vulkan-prefill       Try Vulkan for Q8_0/F32 batches of 8+ rows, with device and Q8 timing checks\n\
           --show-special         Emit control tokens during streaming\n\
           --temp-dir <DIR>       Override temporary directory for --self-test\n\
           --json                 Emit JSON telemetry summary"
    );
}

fn print_inspect_usage() {
    println!(
        "Usage: pocketnpu inspect [OPTIONS]\n\
           --model <PATH>      Verify zero-copy mmap + 5-load checksum parity on a GGUF file (or dir/URL with --bundle)\n\
           --bundle            Discover and validate multi-shard / mmproj / mtp / ple bundle via streaming headers\n\
           --mmproj <PATH>     Attach optional multimodal projector GGUF\n\
           --mtp <PATH>        Attach optional external MTP head GGUF\n\
           --ple <PATH>        Attach optional external PLE/Engram table GGUF\n\
           --offline           Resolve remote sources only from existing local cache blocks\n\
           --cache-dir <DIR>   Persistent local block cache directory for remote/removable sources\n\
           --exp-store <OUT>   Build and verify 4 KiB-aligned .pnpu-exp contiguous expert store from bundle\n\
           --self-test           Generate a synthetic GGUF and verify mmap, residency & arena\n\
           --verify-kernels      Verify Phase 4 tensor quant kernels & parity on the target GGUF\n\
           --verify-transformer  Verify Phase 5 Transformer layer-0 parity on model (or full synthetic suite with --self-test)\n\
           --kv <TYPE>           KV cache format for --verify-transformer: F16 | Q8_0 (default: F16)\n\
           --pack <OUT_PATH>     Generate & verify an aligned .pnpu-pack sidecar for Q4_0/Q8_0/Q4_K tensors\n\
           --temp-dir <DIR>      Override temporary directory for --self-test\n\
           --json                Emit structured JSON report"
    );
}

fn print_bench_usage() {
    println!(
        "Usage: pocketnpu bench [OPTIONS]\n\
           --memcpy            Run 32 MiB LPDDR4X memcpy bandwidth sweep\n\
           --gemv              Run NEON F32 GEMV (M=1 decode) sweep\n\
           --dotprod           Run Int8 DotProd (vdotq_s32) vs scalar GEMV sweep\n\
           --gemm              Run tiled NEON F32 GEMM (M=32 prefill) sweep\n\
           --quant             Run Phase 4 quantized kernel (Q4_0/Q8_0/Q4_K/Q5_K/Q6_K) & .pnpu-pack suite\n\
           --transformer       Run Phase 5 Llama + Qwen2/2.5 Transformer parity suite (F16/Q8_0 KV, >0.999 cos)\n\
           --vulkan            Run Phase 7 live Vulkan 1.1 compute shader parity & CPU/GPU crossover sweep\n\
           --opencl            Probe OpenCL GPU/Adreno compute units, clock, VRAM & FP16/DotProd support\n\
           --all               Run all Phase 2 benchmark suites (default)\n\
           --warmup-ms <u64>   Warmup duration per config (default: 500)\n\
           --measure-ms <u64>  Measurement duration per config (default: 300)\n\
           --quick             Short 150ms warmup / 150ms measure pass\n\
           --json              Emit structured JSON output"
    );
}

fn print_plan_usage() {
    println!(
        "Usage: pocketnpu plan [OPTIONS]\n\
           --model <PATH>      Auto-read params/quant/layers/kv-heads/head-dim (or bundle with --bundle)\n\
           --bundle            Discover multi-component bundle and run adaptive profile scheduler\n\
           --mmproj <PATH>     Optional multimodal projector GGUF\n\
           --mtp <PATH>        Optional external MTP head GGUF\n\
           --ple <PATH>        Optional external PLE/Engram table GGUF\n\
           --offline           Resolve remote sources only from existing local cache blocks\n\
           --cache-dir <DIR>   Persistent local block cache directory\n\
           --profile <NAME>    max-performance | balanced | battery-saver | low-ram | ultra-low-ram | storage-streaming | offline-only | cloud-assisted\n\
           --mtp-policy <MODE> auto | enable | disable\n\
           --params-b <f64>    Model parameters in billions (default: 1.5)\n\
           --quant <TYPE>      Q4_K | Q4_0 | Q4_1 | Q5_0 | Q5_1 | Q8_0 | Q2_K | Q3_K | Q5_K | Q6_K | Q8_K | IQ4_NL | IQ4_XS | F16 | F32 (default: Q4_K)\n\
           --ctx <usize>       Context length (default: 4096; alias: --context-len)\n\
           --kv <TYPE>         F16 | Q8_0 (default: F16)\n\
           --layers <usize>    Transformer layers (default: 28)\n\
           --kv-heads <usize>  GQA KV heads (default: 2)\n\
           --head-dim <usize>  Attention head dimension (default: 128)\n\
           --calibrate         Run quick microbenchmarks first to calibrate cluster weights\n\
           --json              Emit structured JSON instead of text"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn offline_commands_never_connect_to_a_model_server() {
        let socket = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        socket.set_nonblocking(true).unwrap();
        let url = format!("http://{}/model.gguf", socket.local_addr().unwrap());
        let args = vec!["--model".into(), url.clone(), "--offline".into()];
        assert_eq!(run_plan(&args), ExitCode::from(2));
        assert_eq!(run_inspect_cmd(&args), ExitCode::from(2));
        let args = vec![
            "--model".into(),
            url,
            "--profile".into(),
            "offline-only".into(),
        ];
        assert_eq!(run_plan(&args), ExitCode::from(2));
        assert!(matches!(socket.accept(), Err(e) if e.kind()==std::io::ErrorKind::WouldBlock));
    }

    #[test]
    fn plan_json_emits_valid_json_with_fit_and_plan() {
        let hw = HardwareProfile::collect();
        let input = ModelBudgetInput {
            params_billions: 1.54,
            weight_quant: QuantType::Q4_K,
            num_layers: 28,
            num_kv_heads: 2,
            head_dim: 128,
            context_len: 4096,
            kv_dtype: KvCacheDtype::F16,
            exact_weights_bytes: None,
        };
        let fit = ModelFitAssessment::estimate(&input, &hw.memory);
        let plan = ClusterExecutionPlan::from_hardware(&hw);
        let json_str = format_plan_json(&fit, &plan);
        let parsed: serde_json::Value =
            serde_json::from_str(&json_str).expect("plan --json output must be valid JSON");
        assert!(parsed
            .get("fit")
            .and_then(|f| f.get("weights_kib"))
            .is_some());
        assert!(parsed
            .get("plan")
            .and_then(|p| p.get("max_decode_threads"))
            .is_some());
    }

    #[test]
    fn inspect_self_test_verifies_checksum_and_arena() {
        let hw = HardwareProfile::collect();
        let report = verify_loader_synthetic(None, &hw.memory, 128 * 1024)
            .expect("synthetic loader self-test must pass");
        assert!(report.checksums_match_across_5_loads);
        assert!(report.arena_aligned_64);
        assert!(report.arena_peak_bytes > 0);
        let text = format_loader_text("synthetic_test", &report);
        assert!(text.contains("5-Load Parity  : PASS"));
    }

    #[test]
    fn phase4_quant_bench_helper_passes_parity() {
        let hw = HardwareProfile::collect();
        let rep = run_quant_benchmarks(&hw, 5, 10);
        assert!(rep.all_parity_passed);
        assert!(format_quant_bench_text(&rep).contains("ALL PASS"));
    }

    #[test]
    fn phase5_transformer_parity_suite_passes() {
        let hw = HardwareProfile::collect();
        let rep = run_transformer_parity_suite(None, &hw.cpu.isa, &hw.memory, None, None)
            .expect("phase 5 parity suite");
        assert!(rep.all_passed);
        assert!(format_transformer_report(&rep).contains("ALL PASS"));
    }

    #[test]
    fn phase6_run_self_test_generates_deterministic_output() {
        let hw = HardwareProfile::collect();
        let cfg = GenerationConfig {
            prompt: "hello pocket".to_string(),
            raw_prompt: true,
            max_tokens: 4,
            context_len: 32,
            kv_dtype: KvCacheDtype::F16,
            sampling: SamplingParams::greedy(),
            ..GenerationConfig::default()
        };
        let res = run_synthetic_generation_selftest(None, &hw, true, &cfg, |_| {})
            .expect("phase 6 synthetic run");
        assert!(res.used_pack);
        assert!(res.generated_tokens > 0);
        assert!(format_generation_summary(&res).contains("tok/s"));
    }
}
