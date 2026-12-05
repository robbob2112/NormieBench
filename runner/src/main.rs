use anyhow::{anyhow, bail, Context, Result};
use clap::{Parser, ValueEnum};
use reqwest::blocking::Client;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    cmp::Ordering,
    collections::BTreeMap,
    fs::{self, File, OpenOptions},
    io::{self, BufReader, BufWriter, Read, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::{
        atomic::{AtomicBool, Ordering as AtomicOrdering},
        Arc, Mutex,
    },
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
use sysinfo::{Disks, System};
use uuid::Uuid;

const VERSION: &str = env!("CARGO_PKG_VERSION");
const LLAMA_TAG: &str = "b10173";
const LLAMA_COMMIT: &str = "e9fa0781f";
const MODEL_REPO: &str = "Qwen/Qwen2.5-7B-Instruct-GGUF";
const MODEL_REVISION: &str = "bb5d59e06d9551d752d08b292a50eb208b07ab1f";
const MODEL_FILE: &str = "qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf";
const MODEL_SHA256: &str = "dfce12e3862a5283ccfb88221b48480e58745165de856439950d0f22590580db";
const MODEL_SIZE: u64 = 4_683_073_632;
const MODEL_TENSOR_SIZE: u64 = 4_677_120_000;
const MODEL_PARAMETERS: u64 = 7_615_616_512;
const SITE_URL: &str = "https://normiebench.com";
const SUBMIT_URL: &str = "https://normiebench.com/results";
const REF_PP: f64 = 100.0;
const REF_TG: f64 = 10.0;
const PROFILE_ID: &str = "nb-qwen25-7b-q4km-b10173-standard-v7";
const REPETITIONS: usize = 3;
const SCENARIOS: &[(&str, u64, u64)] = &[
    ("chat", 512, 256),
    ("general", 2048, 256),
    ("document", 4096, 256),
];
const EXPECTED_ROWS: &[(u64, u64)] = &[(2048, 0), (0, 128), (512, 256), (2048, 256), (4096, 256)];
const GPU_LAYER_CANDIDATES: &[i32] = &[99, 24, 16, 8, 4, 1];
/// symmetric noise at the CV limit produces a range of about 1.35x the CV, so a
/// 3x multiplier means this gate only binds on asymmetric spread: exactly the
/// single-outlying-repetition case that MAD cannot see at three samples.
const BASKET_RANGE_LIMIT_MULTIPLIER: f64 = 3.0;
/// flash attention must be this much faster before it is adopted. A single
/// warmup cannot resolve the 1-3% differences seen on Vulkan, so only a decisive
/// win counts.
const FLASH_ATTENTION_MARGIN: f64 = 0.05;

struct ModelPart {
    name: &'static str,
    sha256: &'static str,
    bytes: u64,
}

const MODEL_PARTS: &[ModelPart] = &[
    ModelPart {
        name: "qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf",
        sha256: "dfce12e3862a5283ccfb88221b48480e58745165de856439950d0f22590580db",
        bytes: 3_993_201_344,
    },
    ModelPart {
        name: "qwen2.5-7b-instruct-q4_k_m-00002-of-00002.gguf",
        sha256: "539cf93f78e887edea1c04e2d7d8cdaca9d01dae9c9025bcb8accbe29df3d72a",
        bytes: 689_872_288,
    },
];

#[derive(Parser, Debug)]
#[command(version, about = "A quick, reproducible local LLM benchmark")]
struct Cli {
    /// compute device policy. Auto prefers a usable GPU and falls back to CPU.
    #[arg(long, value_enum, default_value_t = DevicePolicy::Auto)]
    device: DevicePolicy,

    /// measure with one specific engine instead of the automatic ladder.
    #[arg(long, value_enum, default_value_t = BackendChoice::Auto)]
    backend: BackendChoice,

    /// zero-based GPU index.
    #[arg(long, default_value_t = 0)]
    gpu_index: usize,

    /// use only the selected GPU, even when a tested whole-machine plan exists.
    #[arg(long)]
    single_gpu: bool,

    /// do not upload the result. A local JSON result is always saved.
    #[arg(long)]
    no_submit: bool,

    /// use an existing llama-bench executable instead of the managed download.
    #[arg(long)]
    engine: Option<PathBuf>,

    /// use an existing model file instead of the managed download.
    #[arg(long)]
    model: Option<PathBuf>,

    /// override the cache directory.
    #[arg(long)]
    cache_dir: Option<PathBuf>,

    /// print the final result as JSON in addition to saving it.
    #[arg(long)]
    json: bool,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, ValueEnum, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
enum DevicePolicy {
    Auto,
    Cpu,
    Gpu,
}

/// which engine to measure with. `Auto` keeps the qualification ladder, which is
/// what a one-command run does and what the leaderboard expects. Naming one
/// pins the run to it, so somebody comparing CUDA against Vulkan on their own
/// card gets the backend they asked for instead of whichever qualifies first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
#[value(rename_all = "lower")]
enum BackendChoice {
    Auto,
    Cpu,
    Cuda,
    Rocm,
    Sycl,
    Vulkan,
    Metal,
}

impl BackendChoice {
    fn backend(self) -> Option<Backend> {
        Some(match self {
            Self::Auto => return None,
            Self::Cpu => Backend::Cpu,
            Self::Cuda => Backend::Cuda,
            Self::Rocm => Backend::Rocm,
            Self::Sycl => Backend::Sycl,
            Self::Vulkan => Backend::Vulkan,
            Self::Metal => Backend::Metal,
        })
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
enum Backend {
    Cpu,
    Cuda,
    /// AMD. Covers the Linux ROCm package and the Windows HIP package; both are
    /// ggml-cuda compiled for HIP and both report `ROCm` in `backends`.
    Rocm,
    /// Intel discrete graphics via oneAPI.
    Sycl,
    Vulkan,
    Metal,
}

impl Backend {
    fn default_gpu_layers(self) -> i32 {
        if self == Self::Cpu {
            0
        } else {
            99
        }
    }

    fn track(self) -> &'static str {
        if self == Self::Cpu {
            "cpu"
        } else {
            "gpu"
        }
    }
}

#[derive(Clone, Copy)]
struct Asset {
    name: &'static str,
    sha256: &'static str,
    bytes: u64,
}

#[derive(Debug, Deserialize, Serialize, Clone, Default)]
struct BenchRow {
    #[serde(default)]
    build_commit: String,
    #[serde(default)]
    build_number: u64,
    #[serde(default)]
    cpu_info: String,
    #[serde(default)]
    gpu_info: String,
    #[serde(default)]
    backends: String,
    #[serde(default)]
    model_type: String,
    #[serde(default)]
    model_size: u64,
    #[serde(default)]
    model_n_params: u64,
    #[serde(default)]
    n_batch: u64,
    #[serde(default)]
    n_ubatch: u64,
    #[serde(default)]
    n_threads: u64,
    #[serde(default)]
    n_gpu_layers: i64,
    #[serde(default)]
    n_cpu_moe: i64,
    #[serde(default)]
    type_k: String,
    #[serde(default)]
    type_v: String,
    #[serde(default)]
    no_kv_offload: bool,
    #[serde(default)]
    flash_attn: i64,
    #[serde(default)]
    split_mode: String,
    #[serde(default)]
    main_gpu: i64,
    #[serde(default)]
    devices: String,
    #[serde(default)]
    load_mode: String,
    #[serde(default)]
    tensor_split: String,
    #[serde(default)]
    tensor_buft_overrides: String,
    #[serde(default)]
    embeddings: bool,
    #[serde(default)]
    no_op_offload: i64,
    #[serde(default)]
    no_host: bool,
    #[serde(default)]
    n_prompt: u64,
    #[serde(default)]
    n_gen: u64,
    #[serde(default)]
    n_depth: u64,
    #[serde(default)]
    avg_ns: f64,
    #[serde(default)]
    stddev_ns: f64,
    #[serde(default)]
    avg_ts: f64,
    #[serde(default)]
    stddev_ts: f64,
    #[serde(default)]
    samples_ns: Vec<f64>,
    #[serde(default)]
    samples_ts: Vec<f64>,
}

#[derive(Debug, Serialize)]
struct Hardware {
    os: String,
    os_version: String,
    kernel_version: String,
    arch: String,
    power_source: String,
    system_model: String,
    cpu: String,
    physical_cores: usize,
    logical_cores: usize,
    performance_cores: Option<usize>,
    cpu_frequency_mhz: u64,
    ram_bytes: u64,
    /// capacity as fitted, which is how a machine is sold. ram_bytes is what the
    /// os can address - an igpu carve-out and firmware reservations come off it,
    /// so a 16gb handheld reports ~11.6 gib.
    ram_installed_bytes: Option<u64>,
    ram_type: Option<String>,
    ram_speed_mhz: Option<u32>,
    gpu: String,
    gpu_memory_bytes: Option<u64>,
    /// whether accelerator memory is shared with the system, which changes how
    /// the figure above should be read.
    gpu_memory_unified: Option<bool>,
    gpu_driver: String,
}

#[derive(Debug, Serialize, Clone)]
struct TemperatureSample {
    elapsed_ms: u64,
    gpu_c: Option<f64>,
    cpu_c: Option<f64>,
}

#[derive(Debug, Serialize)]
struct Telemetry {
    source: Option<String>,
    samples: Vec<TemperatureSample>,
    gpu_start_c: Option<f64>,
    gpu_max_c: Option<f64>,
    gpu_end_c: Option<f64>,
    cpu_start_c: Option<f64>,
    cpu_max_c: Option<f64>,
    cpu_end_c: Option<f64>,
}

#[derive(Debug, Serialize)]
struct ScenarioScore {
    name: &'static str,
    prompt_tokens: u64,
    generated_tokens: u64,
    measured_seconds: f64,
    reference_seconds: f64,
    score: f64,
}

#[derive(Debug, Serialize)]
struct Scores {
    score: f64,
    prompt_tokens_per_second: f64,
    generation_tokens_per_second: f64,
    basket_seconds: f64,
    reference_basket_seconds: f64,
    scenarios: Vec<ScenarioScore>,
    basket_cv_percent: f64,
    basket_range_percent: f64,
    max_row_cv_percent: f64,
    stable: bool,
}

#[derive(Debug, Serialize)]
struct Timings {
    setup_ms: u64,
    download_ms: u64,
    warmup_ms: u64,
    benchmark_ms: u64,
    benchmark_attempts: u8,
    total_ms: u64,
}

#[derive(Debug, Serialize)]
struct Software {
    runner_version: &'static str,
    llama_cpp_tag: String,
    build_commit: String,
    build_number: u64,
    model_revision: String,
    model_sha256: String,
    model_files: Vec<ModelIdentity>,
}

#[derive(Debug, Serialize)]
struct ModelIdentity {
    filename: String,
    sha256: String,
    bytes: u64,
}

#[derive(Debug, Serialize)]
struct Sampling {
    applicable: bool,
    seed: Option<u64>,
    temperature: Option<f64>,
    explanation: &'static str,
}

#[derive(Debug, Serialize)]
struct Execution {
    mode: &'static str,
    device_count: usize,
    device_indices: Vec<usize>,
    split_mode: String,
    tensor_split: String,
    flash_attention: bool,
    gpu_layers: i32,
    threads: usize,
}

#[derive(Debug, Serialize)]
struct ResultDocument {
    schema_version: u8,
    benchmark_version: &'static str,
    benchmark_profile: &'static str,
    requested_device: DevicePolicy,
    backend: Backend,
    track: &'static str,
    gpu_index: usize,
    machine_id: String,
    created_at_unix: u64,
    comparable: bool,
    sampling: Sampling,
    execution: Execution,
    hardware: Hardware,
    software: Software,
    scores: Scores,
    workloads: Vec<BenchRow>,
    telemetry: Telemetry,
    timings: Timings,
}

fn main() {
    if let Err(error) = run() {
        eprintln!("\nerror: {error:#}");
        if crash_reporting_enabled() {
            match submit_crash(&error) {
                Ok(id) => eprintln!("Error report: {id}"),
                Err(report_error) => {
                    eprintln!("Error report could not be sent: {report_error:#}")
                }
            }
        }
        std::process::exit(1);
    }
}

fn run() -> Result<()> {
    let cli = Cli::parse();
    let managed_engine = cli.engine.is_none();
    let managed_model = cli.model.is_none();
    if (!managed_engine || !managed_model) && !cli.no_submit {
        bail!("custom --engine or --model inputs require --no-submit");
    }
    if cli.gpu_index > 64 {
        bail!("--gpu-index must be between 0 and 64");
    }
    let total_started = Instant::now();
    print_banner(&cli);

    let cache = cli
        .cache_dir
        .clone()
        .or_else(|| dirs::cache_dir().map(|path| path.join("normiebench")))
        .ok_or_else(|| anyhow!("could not determine a cache directory"))?;
    fs::create_dir_all(&cache)?;

    let setup_started = Instant::now();
    let mut hardware = detect_hardware(cli.gpu_index);
    preflight_resources(&hardware)?;
    let candidates = match cli.backend.backend() {
        // A named backend is a single candidate with no fallback. Falling back
        // would answer a different question than the one asked, and quietly:
        // the point of naming it is to measure that engine or find out it
        // cannot run here.
        Some(backend) => {
            if engine_assets(backend).is_err() {
                bail!(
                    "no {backend:?} engine is packaged for {}/{}",
                    std::env::consts::OS,
                    std::env::consts::ARCH
                );
            }
            // say so up front rather than after a 322 mib download and a warmup
            // that only times out
            if backend == Backend::Rocm && !hip_runtime_available() {
                bail!(
                    "the rocm engine needs amd's hip {MIN_HIP_MAJOR} runtime and it isn't \
                     installed - the display driver only ships hip 6. install amd's hip sdk, \
                     or run without --backend to use vulkan"
                );
            }
            vec![backend]
        }
        None => backend_candidates(cli.device, &hardware)?,
    };
    println!("CPU      {}", hardware.cpu);
    println!("GPU      {}", hardware.gpu);
    println!(
        "Memory   {:.1} GiB",
        hardware.ram_bytes as f64 / 1_073_741_824.0
    );
    println!("Power    {}", hardware.power_source);
    if hardware.power_source == "battery" {
        eprintln!(
            "Warning: battery power detected; this run will be saved locally but not ranked. Plug in the machine and rerun for a comparable result."
        );
    }
    println!(
        "Mode     {:?} -> {}",
        cli.device,
        describe_candidates(&candidates)
    );
    let setup_ms = elapsed_ms(setup_started);

    let download_started = Instant::now();
    let model = match &cli.model {
        Some(path) => validate_model(path)?,
        None => provision_model(&cache)?,
    };
    let mut download_ms = elapsed_ms(download_started);
    let mut warmup_ms = 0_u64;

    // walk the ladder. Every candidate is qualified by a real warmup before it is
    // accepted, so an unsupported GPU architecture, a missing runtime, or a
    // backend that aborts outright costs a download and falls through instead of
    // failing the run.
    let mut qualified = None;
    let mut last_error = None;
    for (index, candidate) in candidates.iter().copied().enumerate() {
        if index > 0 {
            eprintln!("Falling back to {candidate:?}.");
        }
        match qualify_backend(
            &cache,
            &cli,
            &hardware,
            &model,
            candidate,
            &mut download_ms,
            &mut warmup_ms,
        ) {
            Ok(result) => {
                qualified = Some(result);
                break;
            }
            Err(error) => {
                // every packaged backend is the same llama.cpp build with a
                // different compute library, so a missing C runtime stops all of
                // them. Falling through would download two more engines to
                // reproduce one environment problem.
                if is_missing_runtime_error(&error) {
                    return Err(error);
                }
                eprintln!("{candidate:?} did not qualify: {error:#}");
                last_error = Some(error);
            }
        }
    }
    let qualified = qualified.ok_or_else(|| {
        last_error.unwrap_or_else(|| anyhow!("no packaged backend qualified on this machine"))
    })?;
    let selected = qualified.backend;
    let flash_attn = qualified.flash_attn;
    let engine = qualified.engine;
    let gpu_layers = qualified.gpu_layers;
    let benchmark_threads = qualified.threads;
    let plan = qualified.plan;
    let telemetry = qualified.telemetry;
    println!(
        "Backend  {selected:?} / {} / {gpu_layers} offloaded layers / {benchmark_threads} threads",
        plan.label()
    );
    if selected == Backend::Cpu && classify_gpu_vendor(&hardware.gpu) != GpuVendor::None {
        if let Some(hint) = accelerated_fallback_hint(&hardware) {
            eprintln!(
                "
Note: this run is CPU-only, but a GPU is present.
  {hint}"
            );
        }
    }
    // ask the engine itself how much memory the chosen accelerator has. This is
    // what lets the site say which model sizes a machine can actually hold.
    let device_memory = detect_device_memory(&engine, selected, &plan);
    if device_memory.bytes.is_some() {
        hardware.gpu_memory_bytes = device_memory.bytes;
    }
    hardware.gpu_memory_unified = device_memory.unified;

    if let Some(estimate) = estimate_measured_seconds(&qualified.warmup_rows, selected) {
        println!(
            "Estimated  about {} of measured work",
            format_duration(estimate)
        );
        if estimate > 600.0 {
            eprintln!(
                "This machine will take a while. The workload is identical on every machine and is deliberately not shortened for slower hardware, because that would make the scores incomparable. Ctrl+C now if this is a bad time; the run produces no result until it finishes."
            );
        }
    }
    let benchmark_started = Instant::now();
    println!("Running the fixed Standard benchmark...");
    let bench_args = [
        "-p", "2048", "-n", "128", "-pg", "512,256", "-pg", "2048,256", "-pg", "4096,256", "-r",
        "3",
    ];
    let mut rows = execute_bench(
        &engine,
        &model,
        RunConfig {
            backend: selected,
            gpu_layers,
            plan: plan.clone(),
            threads: benchmark_threads,
            flash_attn,
        },
        &bench_args,
        MEASURE_TIMEOUT,
    )?;
    let mut benchmark_attempts = 1;
    let first_scores = calculate_scores(&rows, variation_limit(selected))?;
    if !first_scores.stable {
        println!(
            "Score-basket variation was {:.2}% ({:.2}% spread); retrying once while the device is warm...",
            first_scores.basket_cv_percent, first_scores.basket_range_percent
        );
        let retry_rows = execute_bench(
            &engine,
            &model,
            RunConfig {
                backend: selected,
                gpu_layers,
                plan: plan.clone(),
                threads: benchmark_threads,
                flash_attn,
            },
            &bench_args,
            MEASURE_TIMEOUT,
        )?;
        benchmark_attempts = 2;
        let retry_scores = calculate_scores(&retry_rows, variation_limit(selected))?;
        // prefer an attempt that actually qualifies. When both or neither do,
        // prefer the smaller full spread rather than the smaller MAD, because
        // MAD cannot distinguish the two at three samples.
        let retry_is_better = match (retry_scores.stable, first_scores.stable) {
            (true, false) => true,
            (false, true) => false,
            _ => retry_scores.basket_range_percent < first_scores.basket_range_percent,
        };
        if retry_is_better {
            rows = retry_rows;
        }
    }
    let benchmark_ms = elapsed_ms(benchmark_started);
    let telemetry = telemetry.stop();

    verify_rows(
        &rows,
        selected,
        gpu_layers,
        benchmark_threads,
        flash_attn,
        &plan,
    )?;
    let scores = calculate_scores(&rows, variation_limit(selected))?;
    let ending_power_source = detect_power_source();
    if ending_power_source == "battery" {
        if hardware.power_source != "battery" {
            eprintln!(
                "Warning: battery power was detected at the end of the test; \
                 this run will not be ranked."
            );
        }
        hardware.power_source = "battery".to_owned();
    } else if hardware.power_source == "unknown" && ending_power_source == "ac" {
        hardware.power_source = ending_power_source;
    }
    let first = rows.first().context("llama-bench returned no rows")?;
    if selected != Backend::Cpu && !first.gpu_info.trim().is_empty() {
        hardware.gpu = if plan.is_multi() {
            "2x AMD FirePro D700".to_owned()
        } else {
            first.gpu_info.trim().to_owned()
        };
    }
    let comparable = scores.stable
        && managed_engine
        && managed_model
        && hardware.power_source != "battery"
        && first.n_batch == 512
        && first.n_ubatch == 512
        && first.build_number == 10173;

    let result = ResultDocument {
        schema_version: 6,
        benchmark_version: VERSION,
        benchmark_profile: PROFILE_ID,
        requested_device: cli.device,
        backend: selected,
        track: selected.track(),
        gpu_index: cli.gpu_index,
        machine_id: machine_id(&cache)?,
        created_at_unix: SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs(),
        comparable,
        sampling: Sampling {
            applicable: false,
            seed: None,
            temperature: None,
            explanation: "llama-bench uses synthetic tokens and excludes tokenization and sampling",
        },
        execution: Execution {
            mode: plan.mode(),
            device_count: plan.device_count(),
            device_indices: plan.gpu_indices.clone(),
            split_mode: plan.split_mode.clone(),
            tensor_split: plan.tensor_split.clone(),
            flash_attention: flash_attn,
            gpu_layers,
            threads: benchmark_threads,
        },
        hardware,
        software: Software {
            runner_version: VERSION,
            llama_cpp_tag: if managed_engine { LLAMA_TAG } else { "custom" }.to_owned(),
            build_commit: first.build_commit.clone(),
            build_number: first.build_number,
            model_revision: if managed_model {
                MODEL_REVISION.to_owned()
            } else {
                "custom-unverified".to_owned()
            },
            model_sha256: if managed_model {
                MODEL_SHA256.to_owned()
            } else {
                "custom-unverified".to_owned()
            },
            model_files: if managed_model {
                MODEL_PARTS
                    .iter()
                    .map(|part| ModelIdentity {
                        filename: part.name.to_owned(),
                        sha256: part.sha256.to_owned(),
                        bytes: part.bytes,
                    })
                    .collect()
            } else {
                Vec::new()
            },
        },
        scores,
        workloads: rows,
        telemetry,
        timings: Timings {
            setup_ms,
            download_ms,
            warmup_ms,
            benchmark_ms,
            benchmark_attempts,
            total_ms: elapsed_ms(total_started),
        },
    };

    let result_path = cache.join("last-result.json");
    let encoded = serde_json::to_vec_pretty(&result)?;
    fs::write(&result_path, &encoded)?;
    print_result(&result, &result_path);
    if cli.json {
        println!("{}", String::from_utf8_lossy(&encoded));
    }

    if !cli.no_submit {
        match submit(&result) {
            Ok(id) => {
                println!("Uploaded  {id}");
                println!("Result    {SITE_URL}/#{id}");
            }
            Err(error) => eprintln!("Upload failed; local result was kept: {error:#}"),
        }
    } else {
        println!("Upload   disabled");
    }
    Ok(())
}

/// wall time of the combined warmup row, used to compare configurations. The
/// warmup is a single `-pg` row, so this is the only row that exercises both
/// prompt processing and generation.
fn combined_warmup_seconds(rows: &[BenchRow]) -> Option<f64> {
    let row = rows.iter().find(|row| row.n_prompt > 0 && row.n_gen > 0)?;
    (row.avg_ns > 0.0 && row.avg_ns.is_finite()).then(|| row.avg_ns / 1e9)
}

struct QualifiedBackend {
    backend: Backend,
    flash_attn: bool,
    engine: PathBuf,
    gpu_layers: i32,
    threads: usize,
    plan: DevicePlan,
    warmup_rows: Vec<BenchRow>,
    telemetry: TelemetryHandle,
}

fn describe_candidates(candidates: &[Backend]) -> String {
    candidates
        .iter()
        .map(|backend| format!("{backend:?}"))
        .collect::<Vec<_>>()
        .join(" -> ")
}

/// provision, warm up, and qualify one candidate backend. An accelerated
/// candidate must actually report an accelerated backend in its warmup rows;
/// a package that silently falls back to CPU internally is rejected here so it
/// cannot be published as a GPU result.
fn qualify_backend(
    cache: &Path,
    cli: &Cli,
    hardware: &Hardware,
    model: &Path,
    backend: Backend,
    download_ms: &mut u64,
    warmup_ms: &mut u64,
) -> Result<QualifiedBackend> {
    let download_started = Instant::now();
    let engine = match &cli.engine {
        Some(path) => validate_engine(path)?,
        None => provision_engine(cache, backend)?,
    };
    *download_ms += elapsed_ms(download_started);

    let threads = benchmark_thread_count(hardware, backend);
    let telemetry = start_telemetry(backend, cli.gpu_index);
    let warmup_started = Instant::now();
    println!("\nWarming up {backend:?}...");
    let single_plan = DevicePlan::single(cli.gpu_index);
    let mut plan = approved_whole_machine_plan(cli, hardware, &engine, backend)
        .unwrap_or_else(|| single_plan.clone());
    let mut gpu_layers = backend.default_gpu_layers();
    let mut flash_attn = plan.requires_flash_attention();
    let mut warmup = execute_bench(
        &engine,
        model,
        RunConfig {
            backend,
            gpu_layers,
            plan: plan.clone(),
            threads,
            flash_attn,
        },
        &warmup_args(backend),
        QUALIFY_TIMEOUT,
    );
    // A process that never reached main() says nothing about how many layers
    // fit. Stop here rather than retrying at every offload size and then in
    // every remaining backend, each of which fails identically.
    if let Err(error) = &warmup {
        if is_missing_runtime_error(error) {
            bail!("{MISSING_RUNTIME_MARKER}: {MISSING_RUNTIME_HELP}");
        }
        if is_timeout_error(error) {
            return Err(anyhow!("{error:#}"));
        }
    }
    if backend != Backend::Cpu && warmup.is_err() {
        // A transient driver or allocator hiccup at full offload would otherwise
        // pin this machine at a lower layer count for the entire measured run
        // and permanently understate its score, so confirm the failure once
        // before walking the ladder down.
        println!("Full offload did not start; confirming before reducing layers...");
        warmup = execute_bench(
            &engine,
            model,
            RunConfig {
                backend,
                gpu_layers,
                plan: plan.clone(),
                threads,
                flash_attn,
            },
            &warmup_args(backend),
            QUALIFY_TIMEOUT,
        );
    }
    if plan.is_multi()
        && (warmup.is_err() || warmup.as_ref().is_ok_and(|rows| !rows_report_gpu(rows)))
    {
        eprintln!("Whole-machine plan did not qualify; retrying the selected GPU only.");
        plan = single_plan;
        flash_attn = false;
        warmup = execute_bench(
            &engine,
            model,
            RunConfig {
                backend,
                gpu_layers,
                plan: plan.clone(),
                threads,
                flash_attn,
            },
            &warmup_args(backend),
            QUALIFY_TIMEOUT,
        );
    }
    if backend != Backend::Cpu
        && (warmup.is_err() || warmup.as_ref().is_ok_and(|rows| !rows_report_gpu(rows)))
    {
        for &candidate in GPU_LAYER_CANDIDATES.iter().skip(1) {
            println!("GPU memory fit: trying {candidate} offloaded layers...");
            let attempt = execute_bench(
                &engine,
                model,
                RunConfig {
                    backend,
                    gpu_layers: candidate,
                    plan: plan.clone(),
                    threads,
                    flash_attn,
                },
                &warmup_args(backend),
                QUALIFY_TIMEOUT,
            );
            if attempt.as_ref().is_ok_and(|rows| rows_report_gpu(rows)) {
                gpu_layers = candidate;
                warmup = attempt;
                println!("GPU memory fit: using {candidate} offloaded layers");
                break;
            }
            warmup = attempt;
        }
    }
    // flash attention is mathematically the same attention, so picking it per
    // machine keeps the work identical while each backend takes its faster path -
    // same reasoning as one machine on cuda and another on vulkan. measured -2.7%
    // to +10%, so forcing it either way penalises someone. the margin has to be
    // decisive because one warmup is noisy.
    if !plan.requires_flash_attention() {
        flash_attn = false;
    }
    if !plan.requires_flash_attention() {
        if let Ok(baseline) = warmup.as_ref() {
            if let Some(reference) = combined_warmup_seconds(baseline) {
                let probe = execute_bench(
                    &engine,
                    model,
                    RunConfig {
                        backend,
                        gpu_layers,
                        plan: plan.clone(),
                        threads,
                        flash_attn: true,
                    },
                    &warmup_args(backend),
                    QUALIFY_TIMEOUT,
                );
                if let Ok(rows) = probe.as_ref() {
                    if let Some(candidate) = combined_warmup_seconds(rows) {
                        let honoured = rows.iter().all(|row| row.flash_attn == 1);
                        if honoured && candidate < reference * (1.0 - FLASH_ATTENTION_MARGIN) {
                            println!(
                                "Flash attention is {:.1}% faster here; enabling it.",
                                (1.0 - candidate / reference) * 100.0
                            );
                            flash_attn = true;
                            warmup = probe;
                        }
                    }
                }
            }
        }
    }
    *warmup_ms += elapsed_ms(warmup_started);

    let rows = match warmup {
        Ok(rows) if backend == Backend::Cpu || rows_report_gpu(&rows) => rows,
        Ok(_) => {
            drop(telemetry.stop());
            bail!("llama-bench did not report an accelerated backend");
        }
        Err(error) => {
            drop(telemetry.stop());
            return Err(error);
        }
    };
    Ok(QualifiedBackend {
        backend,
        flash_attn,
        engine,
        gpu_layers,
        threads,
        plan,
        warmup_rows: rows,
        telemetry,
    })
}

/// explains why a machine with a real GPU ended up on the CPU track. A silently
/// correct CPU result is worse than a loud one here: the user concludes their
/// hardware is unsupported when the actual cause is usually fixable.
#[cfg(target_os = "linux")]
fn accelerated_fallback_hint(_hardware: &Hardware) -> Option<String> {
    for card in drm_gpu_cards() {
        if card.driver == "radeon" {
            return Some(format!(
                "{} is bound to the legacy `radeon` kernel driver, which has no Vulkan support at all; Mesa's RADV driver requires `amdgpu`. Pre-GCN2 cards are opt-in, so add `amdgpu.si_support=1 radeon.si_support=0` to the kernel command line and reboot to enable the accelerated path. This is not a limitation of the card.",
                card.name
            ));
        }
        if card.driver.is_empty() {
            return Some(format!(
                "{} has no kernel driver bound, so no Vulkan device exists. Install the distribution's Mesa Vulkan drivers (mesa-vulkan-drivers or vulkan-radeon) and confirm with `vulkaninfo --summary`.",
                card.name
            ));
        }
    }
    None
}

#[cfg(not(target_os = "linux"))]
fn accelerated_fallback_hint(hardware: &Hardware) -> Option<String> {
    (classify_gpu_vendor(&hardware.gpu) != GpuVendor::None).then(|| {
        format!(
            "{} was detected but no packaged accelerated engine qualified on it. Check that the GPU driver is current and that the vendor runtime is installed.",
            hardware.gpu
        )
    })
}

fn print_banner(cli: &Cli) {
    println!("normiebench {VERSION}");
    println!("Universal Standard profile: {PROFILE_ID}");
    println!(
        "Model download is ~{:.2} GiB and is cached after the first run.\n",
        MODEL_SIZE as f64 / 1_073_741_824.0
    );
    println!(
        "Submission: {}. A local JSON result is always saved.\n",
        if cli.no_submit {
            "local only"
        } else {
            "automatic after a successful run"
        }
    );
}

fn detect_hardware(gpu_index: usize) -> Hardware {
    let mut system = System::new_all();
    system.refresh_all();
    let cpu = system
        .cpus()
        .first()
        .map(|value| value.brand().trim().to_owned())
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| "Unknown CPU".to_owned());
    let gpu = detect_gpu_details(gpu_index);
    let modules = raw_smbios_table().and_then(|table| parse_smbios_memory(&table));
    Hardware {
        os: System::name().unwrap_or_else(|| std::env::consts::OS.to_owned()),
        os_version: System::long_os_version().unwrap_or_default(),
        kernel_version: System::kernel_version().unwrap_or_default(),
        arch: std::env::consts::ARCH.to_owned(),
        power_source: detect_power_source(),
        system_model: detect_system_model(),
        cpu,
        physical_cores: system.physical_core_count().unwrap_or(0),
        logical_cores: system.cpus().len(),
        performance_cores: performance_core_count(),
        cpu_frequency_mhz: system
            .cpus()
            .first()
            .map(|cpu| cpu.frequency())
            .unwrap_or(0),
        ram_bytes: system.total_memory(),
        // prefer the os count of fitted memory, else sum the smbios modules. on
        // macos hw.memsize is already fitted capacity. linux stays unset rather
        // than passing MemTotal off as installed - it excludes firmware
        // reservations and would understate every apu.
        ram_installed_bytes: installed_memory_bytes()
            .or_else(|| {
                modules
                    .as_ref()
                    .map(|found| found.installed_bytes)
                    .filter(|bytes| *bytes > 0)
            })
            .or_else(|| cfg!(target_os = "macos").then(|| system.total_memory())),
        ram_type: modules.as_ref().and_then(|found| found.kind.clone()),
        ram_speed_mhz: modules.as_ref().and_then(|found| found.speed_mhz),
        gpu: gpu.name,
        gpu_memory_bytes: gpu.memory_bytes,
        gpu_memory_unified: None,
        gpu_driver: gpu.driver,
    }
}

fn detect_power_source() -> String {
    #[cfg(target_os = "windows")]
    {
        use windows_sys::Win32::System::Power::{GetSystemPowerStatus, SYSTEM_POWER_STATUS};

        let mut status = SYSTEM_POWER_STATUS::default();
        if unsafe { GetSystemPowerStatus(&mut status) } != 0 {
            return match status.ACLineStatus {
                0 => "battery",
                1 => "ac",
                _ => "unknown",
            }
            .to_owned();
        }
    }
    #[cfg(target_os = "macos")]
    {
        if let Some(output) = command_text("pmset", &["-g", "batt"]) {
            if output.contains("AC Power") {
                return "ac".to_owned();
            }
            if output.contains("Battery Power") {
                return "battery".to_owned();
            }
        }
    }
    #[cfg(target_os = "linux")]
    {
        if let Some(source) = linux_power_source(Path::new("/sys/class/power_supply")) {
            return source.to_owned();
        }
    }
    "unknown".to_owned()
}

#[cfg(target_os = "linux")]
fn linux_power_source(root: &Path) -> Option<&'static str> {
    let entries = fs::read_dir(root).ok()?;
    let mut has_battery = false;
    let mut battery_discharging = false;
    let mut external_online = false;
    for entry in entries.flatten() {
        let path = entry.path();
        let supply_type = fs::read_to_string(path.join("type"))
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase();
        if supply_type == "battery" {
            has_battery = true;
            let status = fs::read_to_string(path.join("status"))
                .unwrap_or_default()
                .trim()
                .to_ascii_lowercase();
            battery_discharging |= status == "discharging";
        } else if matches!(
            supply_type.as_str(),
            "mains" | "usb" | "usb_c" | "usb-c" | "usb_pd" | "usb-pd"
        ) {
            external_online |= fs::read_to_string(path.join("online"))
                .ok()
                .is_some_and(|value| value.trim() == "1");
        }
    }
    classify_power_source(has_battery, battery_discharging, external_online)
}

#[cfg(target_os = "linux")]
fn classify_power_source(
    has_battery: bool,
    battery_discharging: bool,
    external_online: bool,
) -> Option<&'static str> {
    if external_online || (has_battery && !battery_discharging) {
        Some("ac")
    } else if battery_discharging {
        Some("battery")
    } else {
        None
    }
}

fn preflight_resources(hardware: &Hardware) -> Result<()> {
    const MIN_RAM_BYTES: u64 = 6 * 1024 * 1024 * 1024;
    if hardware.ram_bytes < MIN_RAM_BYTES {
        bail!(
            "this 7B profile needs at least 6 GiB of system memory; detected {:.1} GiB",
            hardware.ram_bytes as f64 / 1_073_741_824.0
        );
    }
    let mut system = System::new();
    system.refresh_memory();
    if system.available_memory() < 5 * 1024 * 1024 * 1024 {
        bail!(
            "not enough memory is currently available; close applications until at least 5 GiB is free"
        );
    }
    Ok(())
}

fn ensure_model_download_space(cache: &Path) -> Result<()> {
    const DOWNLOAD_HEADROOM: u64 = 2 * 1024 * 1024 * 1024;
    let canonical_cache = cache.canonicalize().unwrap_or_else(|_| cache.to_path_buf());
    let disks = Disks::new_with_refreshed_list();
    if let Some(disk) = disks
        .iter()
        .filter(|disk| canonical_cache.starts_with(disk.mount_point()))
        .max_by_key(|disk| disk.mount_point().as_os_str().len())
    {
        let required = MODEL_SIZE + DOWNLOAD_HEADROOM;
        if disk.available_space() < required {
            bail!(
                "not enough free disk space for the verified model download; need about {:.1} GiB, available {:.1} GiB",
                required as f64 / 1_073_741_824.0,
                disk.available_space() as f64 / 1_073_741_824.0
            );
        }
    }
    Ok(())
}

struct GpuDetails {
    name: String,
    memory_bytes: Option<u64>,
    driver: String,
}

fn detect_gpu_details(gpu_index: usize) -> GpuDetails {
    if let Some(value) = command_text(
        "nvidia-smi",
        &[
            "--query-gpu=name,memory.total,driver_version",
            "--format=csv,noheader,nounits",
        ],
    ) {
        if let Some(selected) = value
            .lines()
            .map(str::trim)
            .filter(|line| !line.is_empty())
            .nth(gpu_index)
        {
            let parts: Vec<_> = selected.split(',').map(str::trim).collect();
            return GpuDetails {
                name: parts.first().copied().unwrap_or("NVIDIA GPU").to_owned(),
                memory_bytes: parts
                    .get(1)
                    .and_then(|value| value.parse::<u64>().ok())
                    .map(|mib| mib * 1024 * 1024),
                driver: parts.get(2).copied().unwrap_or_default().to_owned(),
            };
        }
    }
    #[cfg(target_os = "windows")]
    {
        if let Some(value) = command_text(
            "powershell",
            &[
                "-NoProfile",
                "-Command",
                "(Get-CimInstance Win32_VideoController | Where-Object {$_.Name -notmatch 'Microsoft|Basic'} | Select-Object -ExpandProperty Name)",
            ],
        ) {
            if let Some(selected) = value
                .lines()
                .map(str::trim)
                .filter(|line| !line.is_empty())
                .nth(gpu_index)
            {
                return GpuDetails {
                    name: selected.to_owned(),
                    memory_bytes: None,
                    driver: String::new(),
                };
            }
        }
    }
    #[cfg(target_os = "macos")]
    {
        if let Some(value) = command_text("system_profiler", &["SPDisplaysDataType"]) {
            if let Some(name) = value
                .lines()
                .filter_map(|line| line.trim().strip_prefix("Chipset Model:"))
                .nth(gpu_index)
            {
                return GpuDetails {
                    name: name.trim().to_owned(),
                    memory_bytes: None,
                    driver: String::new(),
                };
            }
        }
    }
    #[cfg(target_os = "linux")]
    {
        if let Some(value) = command_text("lspci", &[]) {
            if let Some(line) = value
                .lines()
                .filter(|line| {
                    let lower = line.to_ascii_lowercase();
                    lower.contains("vga") || lower.contains("3d controller")
                })
                .nth(gpu_index)
            {
                let driver = drm_gpu_cards()
                    .into_iter()
                    .nth(gpu_index)
                    .map(|card| card.driver)
                    .unwrap_or_default();
                return GpuDetails {
                    name: line
                        .split_once(": ")
                        .map(|(_, name)| name.trim())
                        .unwrap_or(line)
                        .to_owned(),
                    memory_bytes: None,
                    driver,
                };
            }
        }
        // lspci is absent from minimal images and never sees an ARM SoC GPU,
        // which meant every Raspberry Pi, Jetson, and RK3588-class board
        // reported "no supported GPU" and could not run the accelerated track
        // at all, despite shipping a Vulkan engine for exactly that hardware.
        if let Some(card) = drm_gpu_cards().into_iter().nth(gpu_index) {
            return GpuDetails {
                name: card.name,
                memory_bytes: None,
                driver: card.driver,
            };
        }
    }
    GpuDetails {
        name: "No supported GPU detected".to_owned(),
        memory_bytes: None,
        driver: String::new(),
    }
}

#[cfg(target_os = "linux")]
struct DrmCard {
    name: String,
    driver: String,
}

#[cfg(target_os = "linux")]
fn drm_gpu_cards() -> Vec<DrmCard> {
    let Ok(entries) = fs::read_dir("/sys/class/drm") else {
        return Vec::new();
    };
    let mut cards = Vec::new();
    for entry in entries.flatten() {
        let file_name = entry.file_name();
        let Some(name) = file_name.to_str() else {
            continue;
        };
        // only cardN is a render device; cardN-HDMI-A-1 and friends are
        // connectors and would otherwise shift every GPU index.
        let Some(index) = name
            .strip_prefix("card")
            .and_then(|suffix| suffix.parse::<u32>().ok())
        else {
            continue;
        };
        let device = entry.path().join("device");
        let driver = fs::read_to_string(device.join("uevent"))
            .unwrap_or_default()
            .lines()
            .find_map(|line| line.strip_prefix("DRIVER=").map(str::to_owned))
            .unwrap_or_default();
        // device-tree GPUs expose a usable product string here, which is far
        // more readable on the leaderboard than a bare driver name.
        let compatible = fs::read_to_string(device.join("of_node/compatible"))
            .ok()
            .and_then(|value| {
                value
                    .split('\0')
                    .map(str::trim)
                    .find(|token| !token.is_empty())
                    .map(str::to_owned)
            });
        let label = match (compatible, driver.is_empty()) {
            (Some(compatible), false) => format!("{compatible} ({driver})"),
            (Some(compatible), true) => compatible,
            (None, false) => driver.clone(),
            (None, true) => continue,
        };
        cards.push((
            index,
            DrmCard {
                name: label,
                driver,
            },
        ));
    }
    cards.sort_by_key(|(index, _)| *index);
    cards.into_iter().map(|(_, card)| card).collect()
}

fn detect_system_model() -> String {
    #[cfg(target_os = "windows")]
    if let Some(value) = command_text(
        "powershell",
        &[
            "-NoProfile",
            "-Command",
            "(Get-CimInstance Win32_ComputerSystem | Select-Object -First 1 -ExpandProperty Model)",
        ],
    ) {
        return value.trim().to_owned();
    }
    #[cfg(target_os = "macos")]
    if let Some(value) = command_text("system_profiler", &["SPHardwareDataType"]) {
        for line in value.lines() {
            if let Some(model) = line.trim().strip_prefix("Model Name:") {
                return model.trim().to_owned();
            }
        }
    }
    #[cfg(target_os = "linux")]
    for path in [
        "/proc/device-tree/model",
        "/sys/devices/virtual/dmi/id/product_name",
    ] {
        if let Ok(value) = fs::read_to_string(path) {
            let clean = value.trim_matches(char::from(0)).trim();
            if !clean.is_empty() {
                return clean.to_owned();
            }
        }
    }
    String::new()
}

fn benchmark_thread_count(hardware: &Hardware, backend: Backend) -> usize {
    let _ = backend;
    resolve_thread_count(hardware.physical_cores, hardware.logical_cores)
}

/// one thread per physical core. When the platform cannot report physical cores
/// this used to silently collapse to a single thread, and because every later
/// check only compares the engine's effective thread count against the same
/// requested value, a catastrophically slow single-threaded run still validated
/// and published. Falling back to half the logical count approximates the usual
/// two-way SMT topology; a bare logical count is the last resort.
fn resolve_thread_count(physical_cores: usize, logical_cores: usize) -> usize {
    if physical_cores > 0 {
        return physical_cores;
    }
    if logical_cores > 1 {
        return (logical_cores / 2).max(1);
    }
    logical_cores.max(1)
}

/// the warmup carries a short standalone generation row alongside the combined
/// row. A combined row alone cannot separate prompt rate from generation rate,
/// which made the runtime estimate depend on an assumed ratio between them - on
/// a FirePro D700, whose real ratio is 5:1 rather than the assumed 25:1, that
/// produced a 23-minute projection for an 11-minute run. Thirty-two tokens costs
/// a couple of seconds and makes both rates measured.
fn warmup_args(backend: Backend) -> Vec<&'static str> {
    if backend == Backend::Cpu {
        vec!["-p", "0", "-n", "32", "-pg", "512,32", "-r", "1"]
    } else {
        // the probe must exercise the phase the benefit lives in. Flash attention
        // barely affects prefill but transforms generation at depth, so a
        // prompt-dominated warmup understates it enough to fall below the adoption
        // threshold and leave the gain unclaimed.
        vec!["-p", "0", "-n", "32", "-pg", "4096,128", "-r", "1"]
    }
}

/// rough projection of the measured phase, printed before it starts so a user on
/// slow hardware learns the cost up front instead of by waiting through it.
///
/// the warmup is a single combined row and therefore cannot separate prompt rate
/// from generation rate on its own, so this assumes a backend-typical ratio
/// between the two. That makes the result approximate by construction. It is
/// presentation only and never touches scoring, validation, or the result
/// document.
fn estimate_measured_seconds(warmup_rows: &[BenchRow], backend: Backend) -> Option<f64> {
    let combined = warmup_rows
        .iter()
        .find(|row| row.n_prompt > 0 && row.n_gen > 0)?;
    let generation = warmup_rows
        .iter()
        .find(|row| row.n_prompt == 0 && row.n_gen > 0)?;
    let combined_seconds = combined.avg_ns / 1e9;
    let generation_seconds = generation.avg_ns / 1e9;
    if combined_seconds <= 0.0 || generation_seconds <= 0.0 {
        return None;
    }
    let generation_rate = generation.n_gen as f64 / generation_seconds;
    // subtract the combined row's own generation cost to isolate prompt time.
    let prompt_seconds = combined_seconds - combined.n_gen as f64 / generation_rate;
    if prompt_seconds <= 0.0 || !prompt_seconds.is_finite() {
        return None;
    }
    let prompt_rate = combined.n_prompt as f64 / prompt_seconds;
    if prompt_rate <= 0.0 || !prompt_rate.is_finite() {
        return None;
    }
    // the measured phase covers longer contexts than the warmup, where attention
    // costs more per token with flash attention off.
    // calibrated against a full D700 run: rates alone projected 10.0 minutes for
    // an 11.6 minute measured phase, the balance being long-context attention.
    let overhead = if backend == Backend::Cpu { 1.30 } else { 1.25 };
    let prompt_tokens = EXPECTED_ROWS.iter().map(|&(prompt, _)| prompt).sum::<u64>();
    let generated_tokens = EXPECTED_ROWS
        .iter()
        .map(|&(_, generated)| generated)
        .sum::<u64>();
    let repetitions = REPETITIONS as f64;
    let seconds = prompt_tokens as f64 * repetitions / prompt_rate
        + generated_tokens as f64 * repetitions / generation_rate;
    Some(seconds * overhead)
}

fn variation_limit(backend: Backend) -> f64 {
    if backend == Backend::Cpu {
        7.5
    } else {
        5.0
    }
}

/// what SMBIOS knows about the fitted memory, reduced to the facts worth
/// publishing.
#[derive(Debug, Default, PartialEq, Eq)]
struct MemoryModules {
    installed_bytes: u64,
    kind: Option<String>,
    speed_mhz: Option<u32>,
}

/// SMBIOS memory types worth naming. Deliberately not exhaustive: an unknown
/// code yields no type rather than a guess, because "DDR4" on a machine that
/// actually has DDR5 is worse than saying nothing.
fn smbios_memory_type(code: u8) -> Option<&'static str> {
    Some(match code {
        0x18 => "DDR3",
        0x1A => "DDR4",
        0x1B => "LPDDR",
        0x1C => "LPDDR2",
        0x1D => "LPDDR3",
        0x1E => "LPDDR4",
        0x22 => "DDR5",
        0x23 => "LPDDR5",
        _ => return None,
    })
}

/// walks smbios and sums the type 17 (memory device) records. pure over the raw
/// table so it's testable anywhere - only fetching the bytes is platform
/// specific. every read is bounds-checked: this is firmware data and a bad
/// table must not panic a run.
fn parse_smbios_memory(table: &[u8]) -> Option<MemoryModules> {
    let mut found = MemoryModules::default();
    let mut populated = false;
    let mut offset = 0_usize;
    while offset + 4 <= table.len() {
        let structure_type = table[offset];
        let length = table[offset + 1] as usize;
        if length < 4 || offset + length > table.len() {
            break;
        }
        if structure_type == 127 {
            break;
        }
        if structure_type == 17 {
            let field = |at: usize, width: usize| -> Option<u64> {
                if at + width > length {
                    return None;
                }
                let mut value = 0_u64;
                for index in 0..width {
                    value |= u64::from(table[offset + at + index]) << (8 * index);
                }
                Some(value)
            };
            // size is in megabytes unless bit 15 is set, in which case it is
            // kilobytes. 0x7FFF defers to the 32-bit Extended Size field, 0xFFFF
            // means unknown, and 0 means the slot is empty.
            let size = field(0x0C, 2).unwrap_or(0);
            let bytes = match size {
                0 | 0xFFFF => 0,
                0x7FFF => field(0x1C, 4).unwrap_or(0) * 1024 * 1024,
                other if other & 0x8000 != 0 => (other & 0x7FFF) * 1024,
                other => other * 1024 * 1024,
            };
            if bytes > 0 {
                populated = true;
                found.installed_bytes += bytes;
                if found.kind.is_none() {
                    found.kind = field(0x12, 1)
                        .and_then(|code| smbios_memory_type(code as u8))
                        .map(str::to_owned);
                }
                if found.speed_mhz.is_none() {
                    // configured speed is what the modules actually run at;
                    // Speed is only their rating, so XMP-off memory would
                    // otherwise be reported at a speed it never reaches.
                    let configured = field(0x20, 2).filter(|value| *value > 0);
                    let rated = field(0x15, 2).filter(|value| *value > 0);
                    found.speed_mhz = configured.or(rated).map(|value| value as u32);
                }
            }
        }
        // past the formatted area lies the string table, terminated by two
        // consecutive nulls.
        let mut cursor = offset + length;
        while cursor + 1 < table.len() && !(table[cursor] == 0 && table[cursor + 1] == 0) {
            cursor += 1;
        }
        offset = cursor + 2;
    }
    populated.then_some(found)
}

#[cfg(target_os = "windows")]
fn raw_smbios_table() -> Option<Vec<u8>> {
    use windows_sys::Win32::System::SystemInformation::GetSystemFirmwareTable;
    const RSMB: u32 = u32::from_be_bytes(*b"RSMB");
    let needed = unsafe { GetSystemFirmwareTable(RSMB, 0, std::ptr::null_mut(), 0) };
    if needed == 0 {
        return None;
    }
    let mut buffer = vec![0_u8; needed as usize];
    let written = unsafe { GetSystemFirmwareTable(RSMB, 0, buffer.as_mut_ptr().cast(), needed) };
    if written == 0 || written as usize > buffer.len() {
        return None;
    }
    buffer.truncate(written as usize);
    // RawSMBIOSData prefixes the table with four version bytes and a u32 length.
    (buffer.len() > 8).then(|| buffer.split_off(8))
}

#[cfg(not(target_os = "windows"))]
fn raw_smbios_table() -> Option<Vec<u8>> {
    // Linux keeps the DMI tables at 0400 root-owned, and a benchmark has no
    // business asking for root. macOS does not expose SMBIOS at all.
    None
}

#[cfg(target_os = "windows")]
fn installed_memory_bytes() -> Option<u64> {
    use windows_sys::Win32::System::SystemInformation::GetPhysicallyInstalledSystemMemory;
    let mut kilobytes = 0_u64;
    (unsafe { GetPhysicallyInstalledSystemMemory(&mut kilobytes) } != 0).then_some(kilobytes * 1024)
}

#[cfg(not(target_os = "windows"))]
fn installed_memory_bytes() -> Option<u64> {
    None
}

#[cfg(target_os = "windows")]
fn performance_core_count() -> Option<usize> {
    performance_cpu_sets().map(|(core_count, _)| core_count)
}

#[cfg(target_os = "windows")]
fn performance_cpu_sets() -> Option<(usize, Vec<u32>)> {
    use windows_sys::Win32::System::SystemInformation::{
        CpuSetInformation, GetSystemCpuSetInformation, SYSTEM_CPU_SET_INFORMATION,
    };

    let mut required = 0_u32;
    unsafe {
        GetSystemCpuSetInformation(
            std::ptr::null_mut(),
            0,
            &mut required,
            std::ptr::null_mut(),
            0,
        );
    }
    if required == 0 {
        return None;
    }
    let unit_size = std::mem::size_of::<SYSTEM_CPU_SET_INFORMATION>();
    let mut buffer =
        vec![SYSTEM_CPU_SET_INFORMATION::default(); (required as usize).div_ceil(unit_size)];
    let succeeded = unsafe {
        GetSystemCpuSetInformation(
            buffer.as_mut_ptr(),
            required,
            &mut required,
            std::ptr::null_mut(),
            0,
        )
    };
    if succeeded == 0 {
        return None;
    }
    // one entry per efficiency class: the distinct physical cores in it, and
    // every logical processor id belonging to it.
    #[derive(Default)]
    struct CoreClass {
        cores: std::collections::BTreeSet<(u16, u8)>,
        processor_ids: Vec<u32>,
    }
    let mut classes: BTreeMap<u8, CoreClass> = BTreeMap::new();
    let mut offset = 0_usize;
    let buffer_start = buffer.as_ptr().cast::<u8>();
    while offset + unit_size <= required as usize {
        let information = unsafe {
            &*(buffer_start
                .add(offset)
                .cast::<SYSTEM_CPU_SET_INFORMATION>())
        };
        if information.Size == 0 {
            break;
        }
        if information.Type == CpuSetInformation {
            let cpu_set = unsafe { information.Anonymous.CpuSet };
            let class = classes.entry(cpu_set.EfficiencyClass).or_default();
            class.cores.insert((cpu_set.Group, cpu_set.CoreIndex));
            class.processor_ids.push(cpu_set.Id);
        }
        offset += information.Size as usize;
    }
    if classes.len() < 2 {
        return None;
    }
    classes
        .last_key_value()
        .map(|(_, class)| (class.cores.len(), class.processor_ids.clone()))
}

#[cfg(not(target_os = "windows"))]
fn performance_core_count() -> Option<usize> {
    None
}

fn pin_cpu_benchmark_process(_: &std::process::Child, _: Backend) -> Result<()> {
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GpuVendor {
    Nvidia,
    Amd,
    Intel,
    Apple,
    Unknown,
    None,
}

/// vendor strings arrive decorated as `Intel(R) Arc(TM) A770`, which breaks
/// naive substring matching on model families. Strip the marks and collapse
/// whitespace before matching anything.
fn normalize_gpu_name(gpu: &str) -> String {
    let lower = gpu.to_ascii_lowercase();
    let stripped = lower
        .replace("(r)", "")
        .replace("(tm)", "")
        .replace("(c)", "");
    stripped.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn classify_gpu_vendor(gpu: &str) -> GpuVendor {
    let lower = normalize_gpu_name(gpu);
    if lower.contains("no supported") || lower.trim().is_empty() {
        return GpuVendor::None;
    }
    if lower.contains("nvidia")
        || lower.contains("geforce")
        || lower.contains("quadro")
        || lower.contains("tesla")
    {
        return GpuVendor::Nvidia;
    }
    if lower.contains("amd")
        || lower.contains("radeon")
        || lower.contains("vega")
        || lower.contains("navi")
        || lower.starts_with("gfx")
    {
        return GpuVendor::Amd;
    }
    if lower.contains("intel") || lower.contains("iris") || lower.contains("arc ") {
        return GpuVendor::Intel;
    }
    if lower.contains("apple") {
        return GpuVendor::Apple;
    }
    GpuVendor::Unknown
}

/// the hip package only ships kernels for the gfx targets listed below, taken
/// from the code objects actually embedded in ggml-hip.dll: gfx1030/1031/1032,
/// gfx110x and gfx120x. rdna2's low end is gfx1034 with no kernels, so a 6500
/// would pay a 307 mib download to end up on vulkan anyway.
fn amd_supports_rocm_package(gpu: &str) -> bool {
    let lower = normalize_gpu_name(gpu);
    if lower.contains("graphics") && !lower.contains("pro") {
        // "radeon 780m graphics", "radeon graphics" and similar are integrated
        return false;
    }
    let supported = [
        // gfx1030-1032
        "rx 6600",
        "rx 6650",
        "rx 6700",
        "rx 6750",
        "rx 6800",
        "rx 6900",
        "rx 6950",
        "pro w6600",
        "pro w6800",
        "pro w6900", // gfx1100-1102
        "rx 7600",
        "rx 7700",
        "rx 7800",
        "rx 7900",
        "pro w7500",
        "pro w7600",
        "pro w7700",
        "pro w7800",
        "pro w7900", // gfx1200-1201
        "rx 9060",
        "rx 9070",
    ];
    supported.iter().any(|token| lower.contains(token))
}

/// the pinned engine links hip 7 (`amdhip64_7.dll`, `llama-...-rocm-7.2-x64`).
const MIN_HIP_MAJOR: u32 = 7;

/// `amdhip64_7.dll` -> `Some(7)`. the unversioned `amdhip64.dll` predates this
/// naming and is always older than what the engine wants, so it stays unmatched.
fn hip_runtime_major(file_name: &str) -> Option<u32> {
    file_name
        .to_ascii_lowercase()
        .strip_prefix("amdhip64_")?
        .strip_suffix(".dll")?
        .parse()
        .ok()
}

/// the adrenalin driver only ships hip 6; hip 7 comes with amd's separate hip
/// sdk. windows resolves imports by exact filename, so with only hip 6 present
/// ggml-hip.dll fails to load with error 126, llama-bench silently keeps just
/// the cpu backend, and -ngl is ignored - every rung of the offload ladder is
/// really a slow cpu run. cheap to check, and it saves a 307 mib download.
fn hip_runtime_available() -> bool {
    if cfg!(windows) {
        let Some(root) = std::env::var_os("SystemRoot") else {
            return false;
        };
        let Ok(entries) = fs::read_dir(PathBuf::from(root).join("System32")) else {
            return false;
        };
        entries.filter_map(Result::ok).any(|entry| {
            hip_runtime_major(&entry.file_name().to_string_lossy())
                .is_some_and(|major| major >= MIN_HIP_MAJOR)
        })
    } else {
        // linux keeps the soname next to the rest of rocm, which is a separate
        // install from the display driver there too.
        let soname = format!("libamdhip64.so.{MIN_HIP_MAJOR}");
        [
            "/opt/rocm/lib",
            "/usr/lib/x86_64-linux-gnu",
            "/usr/lib64",
            "/usr/lib",
        ]
        .iter()
        .any(|dir| Path::new(dir).join(&soname).exists())
    }
}

/// Intel's oneAPI packages target discrete Arc. Integrated Iris/UHD parts fall
/// through to Vulkan, which is comparable there and far smaller to download.
fn intel_supports_sycl_package(gpu: &str) -> bool {
    let lower = normalize_gpu_name(gpu);
    ["arc a", "arc b", "arc pro"]
        .iter()
        .any(|token| lower.contains(token))
}

/// ordered list of backends to attempt. Each entry is qualified by a real warmup
/// before it is accepted, and a failure falls through to the next entry, so an
/// unsupported driver or GPU architecture degrades instead of failing the run.
/// this is what the pinned Metal path lacked when it aborted on a FirePro D700.
fn backend_candidates(policy: DevicePolicy, hardware: &Hardware) -> Result<Vec<Backend>> {
    if policy == DevicePolicy::Cpu {
        return Ok(vec![Backend::Cpu]);
    }
    let os = std::env::consts::OS;
    let arch = std::env::consts::ARCH;
    let vendor = classify_gpu_vendor(&hardware.gpu);
    let mut candidates: Vec<Backend> = Vec::new();

    if os == "macos" {
        if arch == "aarch64" {
            candidates.push(Backend::Metal);
        } else {
            // intel macs use bundled vulkan over moltenvk and skip metal. measured,
            // not assumed. every discrete gpu in an
            // Intel Mac reports `has unified memory = false`, and ggml-metal's
            // non-shared-buffer path aborts on `GGML_ASSERT(buf_src)` - an
            // upstream gap, since every Apple Silicon part has unified memory.
            // on a FirePro D700 with a patched engine that does not abort, Metal
            // still managed only 14.9 prompt / 2.8 generation tokens per second
            // against MoltenVK's 64.7 / 14.3, and lost even to the Xeon CPU's
            // 16.3 / 6.9, because the GPU reports no simdgroup matrix support.
            // adding Metal here would cost a wasted download and a failed warmup
            // at best, and a result five times too slow at worst.
            candidates.push(Backend::Vulkan);
        }
    } else if vendor != GpuVendor::None {
        match vendor {
            GpuVendor::Nvidia => {
                // no upstream Linux CUDA package exists, so Linux NVIDIA still
                // runs Vulkan and is understated relative to Windows.
                if os == "windows" && arch == "x86_64" {
                    candidates.push(Backend::Cuda);
                }
            }
            GpuVendor::Amd if arch == "x86_64" && amd_supports_rocm_package(&hardware.gpu) => {
                if hip_runtime_available() {
                    candidates.push(Backend::Rocm);
                } else {
                    println!(
                        "Note      rocm skipped: it needs amd's hip {MIN_HIP_MAJOR} runtime, and \
                         the display driver only ships hip 6. using vulkan."
                    );
                }
            }
            GpuVendor::Intel if arch == "x86_64" && intel_supports_sycl_package(&hardware.gpu) => {
                candidates.push(Backend::Sycl);
            }
            _ => {}
        }
        candidates.push(Backend::Vulkan);
    }

    // only offer backends this build actually ships an engine for.
    candidates.retain(|backend| engine_assets(*backend).is_ok());
    candidates.dedup();

    if candidates.is_empty() {
        if policy == DevicePolicy::Gpu {
            bail!("GPU mode was requested, but no accelerated engine is packaged for {os}/{arch} with this GPU");
        }
        return Ok(vec![Backend::Cpu]);
    }
    if policy == DevicePolicy::Auto {
        candidates.push(Backend::Cpu);
    }
    Ok(candidates)
}

fn validate_engine(path: &Path) -> Result<PathBuf> {
    if !path.is_file() {
        bail!("llama-bench executable not found: {}", path.display());
    }
    Ok(path.to_path_buf())
}

fn validate_model(path: &Path) -> Result<PathBuf> {
    if !path.is_file() {
        bail!("model not found: {}", path.display());
    }
    verify_sha256(path, MODEL_SHA256)
        .context("custom model does not match the benchmark profile")?;
    let second = path.with_file_name(MODEL_PARTS[1].name);
    verify_sha256(&second, MODEL_PARTS[1].sha256)
        .context("the second verified GGUF split must be beside the first")?;
    Ok(path.to_path_buf())
}

fn provision_model(cache: &Path) -> Result<PathBuf> {
    let model_dir = cache.join("models").join(MODEL_REVISION);
    let path = model_dir.join(MODEL_FILE);
    let cached = MODEL_PARTS.iter().all(|part| {
        let part_path = model_dir.join(part.name);
        part_path.is_file() && verify_sha256(&part_path, part.sha256).is_ok()
    });
    if cached {
        println!("Model    cached and verified");
        return Ok(path);
    }
    ensure_model_download_space(cache)?;
    println!("Model    downloading pinned Qwen2.5 7B Q4_K_M...");
    for part in MODEL_PARTS {
        let url = format!(
            "https://huggingface.co/{MODEL_REPO}/resolve/{MODEL_REVISION}/{}",
            part.name
        );
        download_verified_with_retries(
            &url,
            &model_dir.join(part.name),
            part.sha256,
            Some(part.bytes),
        )?;
    }
    Ok(path)
}

fn provision_engine(cache: &Path, backend: Backend) -> Result<PathBuf> {
    let engine_cache_tag = if cfg!(all(target_os = "macos", target_arch = "x86_64")) {
        match backend {
            Backend::Vulkan => format!("{LLAMA_TAG}-macos12-vulkan-r1"),
            _ => format!("{LLAMA_TAG}-macos12-r1"),
        }
    } else {
        LLAMA_TAG.to_owned()
    };
    let root = cache
        .join("engines")
        .join(format!("{engine_cache_tag}-{backend:?}").to_ascii_lowercase());
    let binary_name = if cfg!(windows) {
        "llama-bench.exe"
    } else {
        "llama-bench"
    };
    let assets = engine_assets(backend)?;
    let manifest = assets
        .iter()
        .map(|asset| format!("{} {} {}", asset.sha256, asset.bytes, asset.name))
        .collect::<Vec<_>>()
        .join("\n");
    let marker = root.join(".normiebench-engine-complete");
    let cache_complete = fs::read_to_string(&marker)
        .map(|value| value.trim() == manifest.trim())
        .unwrap_or(false);
    if cache_complete {
        if let Some(path) = find_file(&root, binary_name)? {
            #[cfg(target_os = "windows")]
            copy_windows_runtime_dlls(
                &root,
                path.parent().context("engine has no parent directory")?,
            )?;
            println!("Engine   cached {}", path.display());
            return Ok(path);
        }
    }
    if root.exists() {
        fs::remove_dir_all(&root).with_context(|| {
            format!(
                "could not replace incomplete engine cache {}",
                root.display()
            )
        })?;
    }
    fs::create_dir_all(&root)?;
    for asset in &assets {
        let url = engine_asset_url(asset);
        let archive = root.join(asset.name);
        println!("Engine   downloading {}", asset.name);
        download_verified_with_retries(&url, &archive, asset.sha256, Some(asset.bytes))?;
        extract_archive(&archive, &root)?;
        fs::remove_file(&archive).ok();
    }
    let path = find_file(&root, binary_name)?
        .ok_or_else(|| anyhow!("{binary_name} was not found in the verified release archive"))?;
    #[cfg(target_os = "windows")]
    copy_windows_runtime_dlls(
        &root,
        path.parent().context("engine has no parent directory")?,
    )?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mut permissions = fs::metadata(&path)?.permissions();
        permissions.set_mode(0o755);
        fs::set_permissions(&path, permissions)?;
    }
    fs::write(&marker, format!("{manifest}\n"))?;
    Ok(path)
}

#[cfg(target_os = "windows")]
fn copy_windows_runtime_dlls(root: &Path, destination: &Path) -> Result<()> {
    for entry in fs::read_dir(root)? {
        let path = entry?.path();
        if path.is_dir() {
            copy_windows_runtime_dlls(&path, destination)?;
        } else if path.extension().and_then(|value| value.to_str()) == Some("dll") {
            let target = destination.join(
                path.file_name()
                    .context("runtime DLL did not have a filename")?,
            );
            if path != target {
                fs::copy(&path, target)?;
            }
        }
    }
    Ok(())
}

fn engine_assets(backend: Backend) -> Result<Vec<Asset>> {
    let os = std::env::consts::OS;
    let arch = std::env::consts::ARCH;
    let assets = match (os, arch, backend) {
        ("windows", "x86_64", Backend::Cpu) => vec![Asset {
            name: "llama-b10173-bin-win-cpu-x64.zip",
            sha256: "5446b53737195422fca305e5f45027f46f51670a3a2062f885d78e5ec1968366",
            bytes: 18_337_911,
        }],
        ("windows", "aarch64", Backend::Cpu) => vec![Asset {
            name: "llama-b10173-bin-win-cpu-arm64.zip",
            sha256: "174664ff6da77f89f3113230ab5b941f86689f451a4d346583d1aa8f87a70427",
            bytes: 12_182_581,
        }],
        ("windows", "x86_64", Backend::Vulkan) => vec![Asset {
            name: "llama-b10173-bin-win-vulkan-x64.zip",
            sha256: "16bc3d7670eab46ebe1e012b1759246942b7eb0bb8a82e0b9bf4e4bd36f6e0d4",
            bytes: 33_626_801,
        }],
        ("windows", "x86_64", Backend::Cuda) => vec![
            Asset {
                name: "llama-b10173-bin-win-cuda-12.4-x64.zip",
                sha256: "f1b9b12ec2939a5db94b98aa83ce88c532215bd6880d2dd296b66e09efc8ccbe",
                bytes: 246_760_483,
            },
            Asset {
                name: "cudart-llama-bin-win-cuda-12.4-x64.zip",
                sha256: "8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6",
                bytes: 391_443_627,
            },
        ],
        ("linux", "x86_64", Backend::Cpu) => vec![Asset {
            name: "llama-b10173-bin-ubuntu-x64.tar.gz",
            sha256: "0dd14e9ffd6564263ef46b259818eee5addea453281f3572ffaa93c01949b32f",
            bytes: 16_429_212,
        }],
        ("linux", "aarch64", Backend::Cpu) => vec![Asset {
            name: "llama-b10173-bin-ubuntu-arm64.tar.gz",
            sha256: "603b4c534f13dd9792d894e761e9caec8b447795bda0fd9de2b36944f6244537",
            bytes: 13_328_957,
        }],
        ("linux", "x86_64", Backend::Vulkan) => vec![Asset {
            name: "llama-b10173-bin-ubuntu-vulkan-x64.tar.gz",
            sha256: "9955136899cd69433ab97f06d8980e639ad020a12b8446019600f500a62f834a",
            bytes: 32_407_728,
        }],
        ("linux", "x86_64", Backend::Rocm) => vec![Asset {
            name: "llama-b10173-bin-ubuntu-rocm-7.2-x64.tar.gz",
            sha256: "5f3cb9bd9a177c6b62f8dd2acd9e3d709bf8a8356909df52bda396e1353f3d26",
            bytes: 128_042_938,
        }],
        ("windows", "x86_64", Backend::Rocm) => vec![Asset {
            name: "llama-b10173-bin-win-hip-radeon-x64.zip",
            sha256: "b366e3024d6f0b3ee45d8002c0f52677973c98d60461089b6f1af47bc3c84ab4",
            bytes: 322_660_646,
        }],
        ("linux", "x86_64", Backend::Sycl) => vec![Asset {
            name: "llama-b10173-bin-ubuntu-sycl-fp16-x64.tar.gz",
            sha256: "6d0efda31eb1d2645ea95b551bf450c6889c1abaf7117be8f7487e11b30b88e0",
            bytes: 52_997_016,
        }],
        ("windows", "x86_64", Backend::Sycl) => vec![Asset {
            name: "llama-b10173-bin-win-sycl-x64.zip",
            sha256: "93c310bf7c5bb51cd7a1f6aa690659fa25146d76463a796a5af3d55e2f398a52",
            bytes: 119_840_036,
        }],
        ("linux", "aarch64", Backend::Vulkan) => vec![Asset {
            name: "llama-b10173-bin-ubuntu-vulkan-arm64.tar.gz",
            sha256: "8507984f8ad28c03b620c77b05143a17358fd673a8397b7d306c809fa1cdf42d",
            bytes: 26_483_915,
        }],
        ("macos", "aarch64", Backend::Metal | Backend::Cpu) => vec![Asset {
            name: "llama-b10173-bin-macos-arm64.tar.gz",
            sha256: "fcbe78bae047bd36a5c87f36a456b437ab0e8ba32336fb75583127e6013f8809",
            bytes: 10_924_935,
        }],
        ("macos", "x86_64", Backend::Metal | Backend::Cpu) => vec![Asset {
            name: "normiebench-llama-b10173-macos12-x64-r1.tar.gz",
            sha256: "b8268ed1a56f08b2ce4a50a078e78b5e96d724c771956c17c4f192f64099b8af",
            bytes: 15_672_543,
        }],
        ("macos", "x86_64", Backend::Vulkan) => vec![Asset {
            name: "normiebench-llama-b10173-macos12-x64-vulkan-r1.tar.gz",
            sha256: "209502ea267b77bad7f0c24f6d5e5cb07bcd259c4831aa46a9dd8e50f0fcaea5",
            bytes: 35_721_329,
        }],
        _ => bail!("no verified llama.cpp artifact for {os}/{arch}/{backend:?}"),
    };
    Ok(assets)
}

fn engine_asset_url(asset: &Asset) -> String {
    if asset.name.starts_with("normiebench-") {
        format!("https://normiebench.com/downloads/engines/{}", asset.name)
    } else {
        format!(
            "https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}/{}",
            asset.name
        )
    }
}

fn download_verified(
    url: &str,
    destination: &Path,
    expected_sha: &str,
    expected_size: Option<u64>,
) -> Result<()> {
    if let Some(parent) = destination.parent() {
        fs::create_dir_all(parent)?;
    }
    let temporary = destination.with_extension("part");
    if let Some(size) = expected_size {
        if promote_complete_partial(&temporary, destination, expected_sha, size)? {
            println!("         verified completed download");
            return Ok(());
        }
    }
    let client = Client::builder()
        .timeout(Duration::from_secs(1800))
        .user_agent(format!("normiebench/{VERSION}"))
        .build()?;
    let existing = fs::metadata(&temporary)
        .map(|value| value.len())
        .unwrap_or(0);
    let mut request = client.get(url);
    if existing > 0 {
        request = request.header(reqwest::header::RANGE, format!("bytes={existing}-"));
        println!(
            "         resuming at {:.0} MiB",
            existing as f64 / 1_048_576.0
        );
    }
    let mut response = request.send()?.error_for_status()?;
    let resumed = existing > 0 && response.status() == reqwest::StatusCode::PARTIAL_CONTENT;
    let starting_at = if resumed { existing } else { 0 };
    let total =
        expected_size.or_else(|| response.content_length().map(|length| length + starting_at));
    let file = if resumed {
        OpenOptions::new()
            .create(true)
            .append(true)
            .open(&temporary)?
    } else {
        File::create(&temporary)?
    };
    let mut output = BufWriter::new(file);
    let mut buffer = vec![0_u8; 1024 * 1024];
    let mut written = starting_at;
    let transfer_started = Instant::now();
    let mut last_report = transfer_started;
    print_download_progress(written, total, 0, Duration::ZERO);
    loop {
        let count = response.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        output.write_all(&buffer[..count])?;
        written += count as u64;
        let now = Instant::now();
        if now.duration_since(last_report) >= Duration::from_millis(500) {
            print_download_progress(
                written,
                total,
                written.saturating_sub(starting_at),
                transfer_started.elapsed(),
            );
            last_report = now;
        }
    }
    output.flush()?;
    print_download_progress(
        written,
        total,
        written.saturating_sub(starting_at),
        transfer_started.elapsed(),
    );
    println!();
    if let Some(size) = expected_size {
        if written != size {
            fs::remove_file(&temporary).ok();
            bail!("download size mismatch: expected {size} bytes, received {written}");
        }
    }
    verify_sha256(&temporary, expected_sha)?;
    if destination.exists() {
        fs::remove_file(destination)?;
    }
    fs::rename(temporary, destination)?;
    Ok(())
}

fn download_verified_with_retries(
    url: &str,
    destination: &Path,
    expected_sha: &str,
    expected_size: Option<u64>,
) -> Result<()> {
    let mut last_error = None;
    for attempt in 1..=3 {
        match download_verified(url, destination, expected_sha, expected_size) {
            Ok(()) => return Ok(()),
            Err(error) => {
                eprintln!("         download attempt {attempt}/3 failed: {error:#}");
                last_error = Some(error);
                if attempt < 3 {
                    thread::sleep(Duration::from_secs(1 << (attempt - 1)));
                }
            }
        }
    }
    Err(last_error.unwrap_or_else(|| anyhow!("download failed without an error")))
}

fn print_download_progress(written: u64, total: Option<u64>, transferred: u64, elapsed: Duration) {
    let line = download_progress_line(written, total, transferred, elapsed);
    print!("\r{line:<96}");
    io::stdout().flush().ok();
}

fn download_progress_line(
    written: u64,
    total: Option<u64>,
    transferred: u64,
    elapsed: Duration,
) -> String {
    const BAR_WIDTH: usize = 20;
    let elapsed_seconds = elapsed.as_secs_f64();
    let bytes_per_second = if elapsed_seconds > 0.0 {
        transferred as f64 / elapsed_seconds
    } else {
        0.0
    };
    let speed = if bytes_per_second > 0.0 {
        format!("{:.1} MiB/s", bytes_per_second / 1_048_576.0)
    } else {
        "-- MiB/s".to_owned()
    };

    match total {
        Some(total) if total > 0 => {
            let fraction = (written as f64 / total as f64).clamp(0.0, 1.0);
            let completed = (fraction * BAR_WIDTH as f64).floor() as usize;
            let bar = format!(
                "{}{}",
                "#".repeat(completed),
                "-".repeat(BAR_WIDTH.saturating_sub(completed))
            );
            let eta = if bytes_per_second > 0.0 && written < total {
                format_duration((total - written) as f64 / bytes_per_second)
            } else if written >= total {
                "0s".to_owned()
            } else {
                "--".to_owned()
            };
            format!(
                "         [{bar}] {:>5.1}%  {}/{}  {speed}  ETA {eta}",
                fraction * 100.0,
                format_download_size(written),
                format_download_size(total),
            )
        }
        _ => format!(
            "         {} downloaded  {speed}",
            format_download_size(written)
        ),
    }
}

fn format_download_size(bytes: u64) -> String {
    const GIB: f64 = 1_073_741_824.0;
    const MIB: f64 = 1_048_576.0;
    if bytes as f64 >= GIB {
        format!("{:.2} GiB", bytes as f64 / GIB)
    } else {
        format!("{:.1} MiB", bytes as f64 / MIB)
    }
}

fn format_duration(seconds: f64) -> String {
    if !seconds.is_finite() || seconds < 0.0 {
        return "--".to_owned();
    }
    let seconds = seconds.round() as u64;
    if seconds >= 3600 {
        format!("{}h {:02}m", seconds / 3600, (seconds % 3600) / 60)
    } else if seconds >= 60 {
        format!("{}m {:02}s", seconds / 60, seconds % 60)
    } else {
        format!("{seconds}s")
    }
}

fn promote_complete_partial(
    temporary: &Path,
    destination: &Path,
    expected_sha: &str,
    expected_size: u64,
) -> Result<bool> {
    let Ok(metadata) = fs::metadata(temporary) else {
        return Ok(false);
    };
    if metadata.len() < expected_size {
        return Ok(false);
    }
    if metadata.len() > expected_size || verify_sha256(temporary, expected_sha).is_err() {
        fs::remove_file(temporary)?;
        return Ok(false);
    }
    if destination.exists() {
        fs::remove_file(destination)?;
    }
    fs::rename(temporary, destination)?;
    Ok(true)
}

fn verify_sha256(path: &Path, expected: &str) -> Result<()> {
    let mut reader = BufReader::new(File::open(path)?);
    let mut hasher = Sha256::new();
    io::copy(&mut reader, &mut hasher)?;
    let actual = hex::encode(hasher.finalize());
    if actual != expected {
        bail!(
            "SHA-256 mismatch for {}: expected {expected}, got {actual}",
            path.display()
        );
    }
    Ok(())
}

fn extract_archive(path: &Path, destination: &Path) -> Result<()> {
    let name = path
        .file_name()
        .and_then(|value| value.to_str())
        .unwrap_or_default();
    if name.ends_with(".zip") {
        let file = File::open(path)?;
        let mut archive = zip::ZipArchive::new(file)?;
        archive.extract(destination)?;
    } else if name.ends_with(".tar.gz") {
        let file = File::open(path)?;
        let decoder = flate2::read::GzDecoder::new(file);
        let mut archive = tar::Archive::new(decoder);
        archive.unpack(destination)?;
    } else {
        bail!("unsupported archive format: {}", path.display());
    }
    Ok(())
}

fn find_file(root: &Path, name: &str) -> Result<Option<PathBuf>> {
    if !root.exists() {
        return Ok(None);
    }
    for entry in fs::read_dir(root)? {
        let path = entry?.path();
        if path.is_dir() {
            if let Some(found) = find_file(&path, name)? {
                return Ok(Some(found));
            }
        } else if path.file_name().and_then(|value| value.to_str()) == Some(name) {
            return Ok(Some(path));
        }
    }
    Ok(None)
}

fn approved_whole_machine_plan(
    cli: &Cli,
    hardware: &Hardware,
    engine: &Path,
    backend: Backend,
) -> Option<DevicePlan> {
    if cli.single_gpu
        || cli.gpu_index != 0
        || backend != Backend::Vulkan
        || std::env::consts::OS != "linux"
        || !hardware
            .system_model
            .to_ascii_lowercase()
            .contains("macpro6,1")
    {
        return None;
    }
    let pci = command_text("lspci", &["-nn"])?;
    let d700_count = pci
        .lines()
        .filter(|line| {
            let lower = line.to_ascii_lowercase();
            (lower.contains("vga") || lower.contains("3d controller"))
                && lower.contains("1002:6798")
        })
        .count();
    if d700_count != 2 {
        return None;
    }
    let mut command = Command::new(engine);
    command
        .arg("--list-devices")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    sanitize_engine_environment(&mut command);
    let output = command.output().ok()?;
    let listing = String::from_utf8_lossy(&output.stdout);
    if output.status.success()
        && listing
            .lines()
            .any(|line| line.trim_start().starts_with("Vulkan0:"))
        && listing
            .lines()
            .any(|line| line.trim_start().starts_with("Vulkan1:"))
    {
        println!("Plan     verified dual FirePro D700 / tensor split / flash attention");
        Some(DevicePlan::dual_d700())
    } else {
        None
    }
}

/// restrict the child process to the accelerator plan being measured. Shared by
/// the benchmark and the device listing so the reported VRAM always belongs to
/// the device that actually ran the work.
fn sanitize_engine_environment(command: &mut Command) {
    for (key, _) in std::env::vars_os() {
        if is_engine_override(&key.to_string_lossy()) {
            command.env_remove(key);
        }
    }
}

fn is_engine_override(key: &str) -> bool {
    let upper = key.to_ascii_uppercase();
    upper.starts_with("GGML_")
        || upper.starts_with("LLAMA_ARG_")
        || upper.starts_with("RADV_")
        || matches!(
            upper.as_str(),
            "AMD_VULKAN_ICD"
                | "CUDA_VISIBLE_DEVICES"
                | "CUDA_DEVICE_ORDER"
                | "GPU_DEVICE_ORDINAL"
                | "GPU_MAX_HW_QUEUES"
                | "HIP_VISIBLE_DEVICES"
                | "ROCR_VISIBLE_DEVICES"
                | "HSA_OVERRIDE_GFX_VERSION"
                | "MESA_VK_DEVICE_SELECT"
                | "MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE"
                | "ONEAPI_DEVICE_SELECTOR"
                | "VK_DRIVER_FILES"
                | "VK_ICD_FILENAMES"
                | "VK_LOADER_DRIVERS_DISABLE"
                | "VK_LOADER_DRIVERS_SELECT"
        )
}

fn apply_device_selection(
    command: &mut Command,
    engine: &Path,
    backend: Backend,
    gpu_indices: &[usize],
) {
    let _ = engine;
    let visible = gpu_indices
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(",");
    match backend {
        Backend::Vulkan => {
            command.env("GGML_VK_VISIBLE_DEVICES", &visible);
            #[cfg(target_os = "macos")]
            if let Some(directory) = engine.parent() {
                let manifest = directory.join("MoltenVK_icd.json");
                if manifest.is_file() {
                    command
                        .env("VK_DRIVER_FILES", &manifest)
                        .env("VK_ICD_FILENAMES", manifest);
                }
            }
        }
        Backend::Cuda => {
            // nvidia-smi enumerates by PCI bus order but CUDA defaults to
            // FASTEST_FIRST, so without this the runner could benchmark one GPU
            // while labelling the result with another GPU's name, VRAM, and
            // temperature on a mixed multi-GPU machine.
            command.env("CUDA_DEVICE_ORDER", "PCI_BUS_ID");
            command.env("CUDA_VISIBLE_DEVICES", &visible);
        }
        Backend::Rocm => {
            command.env("HIP_VISIBLE_DEVICES", &visible);
            command.env("ROCR_VISIBLE_DEVICES", &visible);
        }
        Backend::Sycl => {
            if let Some(index) = gpu_indices.first() {
                command.env("ONEAPI_DEVICE_SELECTOR", format!("*:{index}"));
            }
        }
        Backend::Metal | Backend::Cpu => {}
    }
}

/// total memory of the accelerator that ran the benchmark, and whether that
/// memory is shared with the system, both read from the engine itself.
///
/// the unified flag matters as much as the number. Every integrated GPU reports
/// a driver-determined share of system RAM - measured at 57% on a Radeon 780M
/// and BC-250, 89% on a Renoir, 81% on an M1 Max - so the figure is the right
/// ceiling for the accelerated path, but presenting it as dedicated video memory
/// would hide that the CPU path on the same machine has more headroom.
fn detect_device_memory(engine: &Path, backend: Backend, plan: &DevicePlan) -> DeviceMemory {
    if backend == Backend::Cpu {
        return DeviceMemory::default();
    }
    let mut command = Command::new(engine);
    command
        .arg("--list-devices")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    sanitize_engine_environment(&mut command);
    apply_device_selection(&mut command, engine, backend, &plan.gpu_indices);
    let Ok(output) = command.output() else {
        return DeviceMemory::default();
    };
    if !output.status.success() {
        return DeviceMemory::default();
    }
    DeviceMemory {
        bytes: parse_device_memory_bytes(
            &String::from_utf8_lossy(&output.stdout),
            plan.device_count(),
        ),
        unified: parse_unified_memory(&String::from_utf8_lossy(&output.stderr)),
    }
}

#[derive(Default)]
struct DeviceMemory {
    bytes: Option<u64>,
    unified: Option<bool>,
}

/// both backends announce this during device init, in different shapes:
/// Vulkan as `| uma: 1 |` and Metal as `has unified memory = true`.
fn parse_unified_memory(listing: &str) -> Option<bool> {
    for line in listing.lines() {
        if let Some(rest) = line.split("uma:").nth(1) {
            let flag = rest.trim_start().chars().next()?;
            return Some(flag == '1');
        }
        if let Some(rest) = line.split("has unified memory").nth(1) {
            let value = rest.trim_start_matches([' ', '=']).trim();
            return Some(value.starts_with("true"));
        }
    }
    None
}

/// parses lines shaped like `  MTL0: Apple M1 Max (53084 MiB, 53083 MiB free)`.
/// Entries reporting zero total are host-side pseudo devices such as `BLAS` and
/// are skipped. The listing is already filtered to the selected accelerator, so
/// the first real entry is the right one.
fn parse_device_memory_bytes(listing: &str, device_count: usize) -> Option<u64> {
    let values = listing.lines().filter_map(|line| {
        let (_, description) = line.trim().split_once(": ")?;
        let open = description.rfind('(')?;
        let inside = description[open + 1..].trim_end_matches(')');
        let total = inside.split(',').next()?.trim();
        let mib = total.strip_suffix("MiB")?.trim().parse::<u64>().ok()?;
        (mib > 0).then_some(mib * 1024 * 1024)
    });
    let selected = values.take(device_count.max(1)).collect::<Vec<_>>();
    (!selected.is_empty()).then(|| selected.into_iter().sum())
}

/// everything about how one `llama-bench` invocation is configured, grouped so
/// the call sites stay readable as the profile gains dimensions.
#[derive(Clone, Debug)]
struct DevicePlan {
    gpu_indices: Vec<usize>,
    split_mode: String,
    devices: String,
    tensor_split: String,
}

impl DevicePlan {
    fn single(gpu_index: usize) -> Self {
        Self {
            gpu_indices: vec![gpu_index],
            split_mode: "layer".to_owned(),
            devices: "auto".to_owned(),
            tensor_split: "0.00".to_owned(),
        }
    }

    fn dual_d700() -> Self {
        Self {
            gpu_indices: vec![0, 1],
            split_mode: "tensor".to_owned(),
            devices: "Vulkan0/Vulkan1".to_owned(),
            tensor_split: "1.00/1.00".to_owned(),
        }
    }

    fn is_multi(&self) -> bool {
        self.gpu_indices.len() > 1
    }

    fn device_count(&self) -> usize {
        self.gpu_indices.len().max(1)
    }

    fn mode(&self) -> &'static str {
        if self.is_multi() {
            "whole-machine"
        } else {
            "single-device"
        }
    }

    fn label(&self) -> String {
        if self.is_multi() {
            format!("{} GPUs / {} split", self.device_count(), self.split_mode)
        } else {
            "single device".to_owned()
        }
    }

    fn requires_flash_attention(&self) -> bool {
        self.is_multi()
    }
}

#[derive(Clone)]
struct RunConfig {
    backend: Backend,
    gpu_layers: i32,
    plan: DevicePlan,
    threads: usize,
    flash_attn: bool,
}

fn apply_plan_arguments(command: &mut Command, plan: &DevicePlan) {
    if plan.is_multi() {
        command
            .args(["-dev", &plan.devices])
            .args(["-sm", &plan.split_mode])
            .args(["-ts", &plan.tensor_split]);
    }
}

/// windows STATUS_DLL_NOT_FOUND - the engine dies before main(), so it says
/// nothing about the model or memory. telling it apart from a failed allocation
/// matters, or the caller walks the whole offload ladder and then every backend
/// including cpu, where there's no vram to run out of.
const STATUS_DLL_NOT_FOUND: i32 = 0xC000_0135_u32 as i32;
const MISSING_RUNTIME_MARKER: &str = "the Microsoft Visual C++ Redistributable is missing";
const TIMED_OUT_MARKER: &str = "engine timed out";
const MISSING_RUNTIME_HELP: &str = "the llama.cpp engine links against vcruntime140.dll, \
which ships with that redistributable rather than with Windows, so the engine cannot start \
on a clean install. Install it once with:\n\n    \
winget install --id Microsoft.VCRedist.2015+.x64\n\n\
then run normiebench again. No other backend will work until it is present.";

fn is_missing_runtime(status: &std::process::ExitStatus) -> bool {
    cfg!(windows) && status.code() == Some(STATUS_DLL_NOT_FOUND)
}

fn is_missing_runtime_error(error: &anyhow::Error) -> bool {
    format!("{error:#}").contains(MISSING_RUNTIME_MARKER)
}

/// a warmup that never returned says nothing about how many layers fit, so
/// retrying at a smaller offload just hangs again. an rx 6600 on the hip package
/// spent the qualify timeout at every rung before reaching vulkan.
fn is_timeout_error(error: &anyhow::Error) -> bool {
    format!("{error:#}").contains(TIMED_OUT_MARKER)
}

/// a broken driver can leave llama-bench alive and making no progress. without
/// a bound the runner waits forever, which looks like a freeze, and the offload
/// ladder repeats the wait at every layer count. qualification is a small fixed
/// shape so it gets a short bound; a measured run on a slow cpu legitimately
/// takes tens of minutes.
const QUALIFY_TIMEOUT: Duration = Duration::from_secs(20 * 60);
const MEASURE_TIMEOUT: Duration = Duration::from_secs(6 * 60 * 60);

fn wait_with_timeout(
    mut child: std::process::Child,
    limit: Duration,
) -> Result<std::process::Output> {
    let stdout = child.stdout.take();
    let stderr = child.stderr.take();
    // drain both pipes on their own threads. Polling the exit status while a
    // full pipe blocks the child would deadlock instead of timing out.
    let out_reader = std::thread::spawn(move || {
        let mut buffer = Vec::new();
        if let Some(mut pipe) = stdout {
            std::io::Read::read_to_end(&mut pipe, &mut buffer).ok();
        }
        buffer
    });
    let err_reader = std::thread::spawn(move || {
        let mut buffer = Vec::new();
        if let Some(mut pipe) = stderr {
            std::io::Read::read_to_end(&mut pipe, &mut buffer).ok();
        }
        buffer
    });

    let deadline = Instant::now() + limit;
    let status = loop {
        match child.try_wait()? {
            Some(status) => break status,
            None if Instant::now() >= deadline => {
                child.kill().ok();
                child.wait().ok();
                bail!(
                    "{TIMED_OUT_MARKER}: llama-bench did not finish within {} minutes                      and was stopped; this usually means the graphics driver is not                      responding to this backend",
                    limit.as_secs() / 60
                );
            }
            None => std::thread::sleep(Duration::from_millis(200)),
        }
    };
    Ok(std::process::Output {
        status,
        stdout: out_reader.join().unwrap_or_default(),
        stderr: err_reader.join().unwrap_or_default(),
    })
}

fn execute_bench(
    engine: &Path,
    model: &Path,
    config: RunConfig,
    suite_args: &[&str],
    timeout: Duration,
) -> Result<Vec<BenchRow>> {
    let RunConfig {
        backend,
        gpu_layers,
        plan,
        threads,
        flash_attn,
    } = config;
    let mut command = Command::new(engine);
    command
        .arg("-m")
        .arg(model)
        .args(["-ngl", &gpu_layers.to_string()])
        .args(["-t", &threads.to_string()])
        .args(["-b", "512", "-ub", "512"])
        .args(["-fa", if flash_attn { "on" } else { "off" }])
        .args(["-lm", "mmap"])
        .args(suite_args);
    apply_plan_arguments(&mut command, &plan);
    command
        .args(["-o", "json"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    sanitize_engine_environment(&mut command);
    apply_device_selection(&mut command, engine, backend, &plan.gpu_indices);
    let mut child = command
        .spawn()
        .with_context(|| format!("could not start {}", engine.display()))?;
    if let Err(error) = pin_cpu_benchmark_process(&child, backend) {
        child.kill().ok();
        child.wait().ok();
        return Err(error);
    }
    let output = wait_with_timeout(child, timeout)
        .with_context(|| format!("could not wait for {}", engine.display()))?;
    if !output.status.success() {
        if is_missing_runtime(&output.status) {
            bail!("{MISSING_RUNTIME_MARKER}: {MISSING_RUNTIME_HELP}");
        }
        bail!(
            "llama-bench exited with {}\n{}",
            output.status,
            String::from_utf8_lossy(&output.stderr)
        );
    }
    serde_json::from_slice(&output.stdout).with_context(|| {
        format!(
            "could not parse llama-bench JSON\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        )
    })
}

fn verify_rows(
    rows: &[BenchRow],
    requested: Backend,
    expected_gpu_layers: i32,
    expected_threads: usize,
    expected_flash_attn: bool,
    plan: &DevicePlan,
) -> Result<()> {
    if rows.len() != EXPECTED_ROWS.len() {
        bail!(
            "expected {} benchmark workloads, received {}",
            EXPECTED_ROWS.len(),
            rows.len()
        );
    }
    for row in rows {
        if row.build_number != 10173 || row.build_commit != LLAMA_COMMIT {
            bail!(
                "engine build {} ({}) does not match pinned build 10173 ({LLAMA_COMMIT})",
                row.build_number,
                row.build_commit
            );
        }
        if row.n_batch != 512 || row.n_ubatch != 512 {
            bail!("effective batch settings do not match the profile");
        }
        if row.n_threads != expected_threads as u64 {
            bail!("engine did not use the requested thread count");
        }
        if row.model_size != MODEL_TENSOR_SIZE || row.model_n_params != MODEL_PARAMETERS {
            bail!("effective model metadata does not match the pinned Qwen2.5 7B model");
        }
        if row.type_k != "f16"
            || row.type_v != "f16"
            || row.no_kv_offload
            || row.flash_attn != i64::from(expected_flash_attn)
            || row.load_mode != "mmap"
            || row.split_mode != plan.split_mode
            || row.main_gpu != 0
            || row.devices != plan.devices
            || row.n_cpu_moe != 0
            || row.tensor_split != plan.tensor_split
            || row.tensor_buft_overrides != "none"
            || row.embeddings
            || row.no_op_offload != 0
            || row.no_host
            || row.n_depth != 0
        {
            bail!("effective inference settings do not match the Standard profile");
        }
        if row.n_gpu_layers != expected_gpu_layers as i64 {
            bail!("effective GPU offload does not match the selected track");
        }
        if row.samples_ns.len() != REPETITIONS || row.samples_ts.len() != REPETITIONS {
            bail!("expected {REPETITIONS} raw samples for every workload");
        }
        if row.avg_ns <= 0.0
            || !row.avg_ns.is_finite()
            || row.avg_ts <= 0.0
            || !row.avg_ts.is_finite()
            || row
                .samples_ns
                .iter()
                .any(|value| *value <= 0.0 || !value.is_finite())
            || row
                .samples_ts
                .iter()
                .any(|value| *value <= 0.0 || !value.is_finite())
        {
            bail!("invalid timing or throughput result");
        }
        let total_tokens = (row.n_prompt + row.n_gen) as f64;
        for (nanoseconds, throughput) in row.samples_ns.iter().zip(&row.samples_ts) {
            let calculated = total_tokens / (*nanoseconds / 1e9);
            if relative_difference(*throughput, calculated) > 0.01 {
                bail!("raw throughput does not match raw completion time");
            }
        }
        let mean_ns = row.samples_ns.iter().sum::<f64>() / row.samples_ns.len() as f64;
        let mean_ts = row.samples_ts.iter().sum::<f64>() / row.samples_ts.len() as f64;
        if relative_difference(row.avg_ns, mean_ns) > 0.01
            || relative_difference(row.avg_ts, mean_ts) > 0.01
        {
            bail!("reported averages do not match raw samples");
        }
    }
    let actual = rows[0].backends.to_ascii_lowercase();
    if requested != Backend::Cpu
        && actual.contains("cpu")
        && !actual.contains("cuda")
        && !actual.contains("vulkan")
        && !actual.contains("metal")
    {
        bail!("GPU was requested but llama-bench reported CPU execution");
    }
    for &(prompt, generated) in EXPECTED_ROWS {
        let row = find_row(rows, prompt, generated)?;
        debug_assert_eq!(row.samples_ns.len(), REPETITIONS);
    }
    Ok(())
}

fn relative_difference(left: f64, right: f64) -> f64 {
    (left - right).abs() / left.abs().max(right.abs()).max(f64::EPSILON)
}

fn rows_report_gpu(rows: &[BenchRow]) -> bool {
    rows.iter().any(|row| {
        let backend = row.backends.to_ascii_lowercase();
        backend
            .split(|character: char| !character.is_ascii_alphanumeric())
            .any(|name| matches!(name, "cuda" | "vulkan" | "metal" | "mtl"))
    })
}

fn find_row(rows: &[BenchRow], prompt: u64, generated: u64) -> Result<&BenchRow> {
    rows.iter()
        .find(|row| row.n_prompt == prompt && row.n_gen == generated)
        .ok_or_else(|| anyhow!("missing pp{prompt}/tg{generated} measurement"))
}

fn calculate_scores(rows: &[BenchRow], publishable_max_basket_cv_percent: f64) -> Result<Scores> {
    let max_row_cv_percent = rows.iter().map(robust_cv_percent).fold(0.0, f64::max);
    let mut scenarios = Vec::new();
    let mut basket_seconds = 0.0;
    let mut reference_basket_seconds = 0.0;
    let mut basket_samples_ns = vec![0.0; REPETITIONS];
    for &(name, prompt, generated) in SCENARIOS {
        let row = find_row(rows, prompt, generated)?;
        if row.samples_ns.len() != REPETITIONS {
            bail!("pp{prompt}/tg{generated} did not return {REPETITIONS} samples");
        }
        for (basket_sample, row_sample) in basket_samples_ns.iter_mut().zip(&row.samples_ns) {
            *basket_sample += row_sample;
        }
        let actual_seconds = median_ns(row) / 1e9;
        let reference_seconds = prompt as f64 / REF_PP + generated as f64 / REF_TG;
        let score = reference_seconds / actual_seconds * 1000.0;
        basket_seconds += actual_seconds;
        reference_basket_seconds += reference_seconds;
        scenarios.push(ScenarioScore {
            name,
            prompt_tokens: prompt,
            generated_tokens: generated,
            measured_seconds: round2(actual_seconds),
            reference_seconds: round2(reference_seconds),
            score: round2(score),
        });
    }
    let basket_cv_percent = robust_cv_values(&basket_samples_ns);
    let basket_range_percent = range_percent(&basket_samples_ns);
    let prompt_row = find_row(rows, 2048, 0)?;
    let generation_row = find_row(rows, 0, 128)?;
    Ok(Scores {
        score: round2(reference_basket_seconds / basket_seconds * 1000.0),
        prompt_tokens_per_second: round2(2048.0 / (median_ns(prompt_row) / 1e9)),
        generation_tokens_per_second: round2(128.0 / (median_ns(generation_row) / 1e9)),
        basket_seconds: round2(basket_seconds),
        reference_basket_seconds: round2(reference_basket_seconds),
        scenarios,
        basket_cv_percent: round2(basket_cv_percent),
        basket_range_percent: round2(basket_range_percent),
        max_row_cv_percent: round2(max_row_cv_percent),
        stable: basket_cv_percent <= publishable_max_basket_cv_percent
            && basket_range_percent
                <= publishable_max_basket_cv_percent * BASKET_RANGE_LIMIT_MULTIPLIER,
    })
}

fn median_ns(row: &BenchRow) -> f64 {
    if row.samples_ns.is_empty() {
        return row.avg_ns;
    }
    median_values(&row.samples_ns)
}

fn median_values(source: &[f64]) -> f64 {
    let mut values = source.to_vec();
    values.sort_by(|left, right| left.partial_cmp(right).unwrap_or(Ordering::Equal));
    let middle = values.len() / 2;
    if values.len().is_multiple_of(2) {
        (values[middle - 1] + values[middle]) / 2.0
    } else {
        values[middle]
    }
}

fn robust_cv_percent(row: &BenchRow) -> f64 {
    robust_cv_values(&row.samples_ns)
}

/// full spread relative to the median. `robust_cv_values` uses MAD, which is
/// degenerate at three samples: one deviation is always zero, so MAD collapses
/// to the smaller of the two remaining deviations and a single catastrophic
/// repetition reports the same variation as a perfectly clean run. This is the
/// gate that catches that case.
fn range_percent(samples: &[f64]) -> f64 {
    if samples.is_empty() {
        return 100.0;
    }
    let center = median_values(samples);
    if center <= 0.0 || !center.is_finite() {
        return 100.0;
    }
    if samples.len() < 2 {
        return 0.0;
    }
    let highest = samples.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let lowest = samples.iter().copied().fold(f64::INFINITY, f64::min);
    (highest - lowest) / center * 100.0
}

fn robust_cv_values(samples: &[f64]) -> f64 {
    if samples.is_empty() {
        return 100.0;
    }
    let center = median_values(samples);
    if center <= 0.0 || !center.is_finite() {
        return 100.0;
    }
    if samples.len() < 2 {
        return 0.0;
    }
    let mut deviations = samples
        .iter()
        .map(|sample| (sample - center).abs())
        .collect::<Vec<_>>();
    deviations.sort_by(|left, right| left.partial_cmp(right).unwrap_or(Ordering::Equal));
    let middle = deviations.len() / 2;
    let mad = if deviations.len() % 2 == 0 {
        (deviations[middle - 1] + deviations[middle]) / 2.0
    } else {
        deviations[middle]
    };
    1.4826 * mad / center * 100.0
}

fn round2(value: f64) -> f64 {
    (value * 100.0).round() / 100.0
}

struct TelemetryHandle {
    stop: Arc<AtomicBool>,
    samples: Arc<Mutex<Vec<TemperatureSample>>>,
    thread: Option<thread::JoinHandle<()>>,
    source: Option<String>,
}

impl TelemetryHandle {
    fn stop(mut self) -> Telemetry {
        self.stop.store(true, AtomicOrdering::Relaxed);
        if let Some(handle) = self.thread.take() {
            handle.join().ok();
        }
        let samples = self
            .samples
            .lock()
            .map(|value| value.clone())
            .unwrap_or_default();
        let gpu_values: Vec<_> = samples.iter().filter_map(|sample| sample.gpu_c).collect();
        let cpu_values: Vec<_> = samples.iter().filter_map(|sample| sample.cpu_c).collect();
        let stored_samples = downsample_temperature_samples(&samples, 600);
        Telemetry {
            source: self.source,
            samples: stored_samples,
            gpu_start_c: gpu_values.first().copied(),
            gpu_max_c: gpu_values.iter().copied().reduce(f64::max),
            gpu_end_c: gpu_values.last().copied(),
            cpu_start_c: cpu_values.first().copied(),
            cpu_max_c: cpu_values.iter().copied().reduce(f64::max),
            cpu_end_c: cpu_values.last().copied(),
        }
    }
}

fn downsample_temperature_samples(
    samples: &[TemperatureSample],
    maximum: usize,
) -> Vec<TemperatureSample> {
    if samples.len() <= maximum {
        return samples.to_vec();
    }
    if maximum < 2 {
        return samples.first().cloned().into_iter().collect();
    }
    let last = samples.len() - 1;
    (0..maximum)
        .map(|index| {
            let source = index * last / (maximum - 1);
            samples[source].clone()
        })
        .collect()
}

fn start_telemetry(backend: Backend, gpu_index: usize) -> TelemetryHandle {
    let nvidia_supported = backend == Backend::Cuda && nvidia_temperature_c(gpu_index).is_some();
    let drm_gpu_supported = backend == Backend::Vulkan && gpu_temperature_c().is_some();
    let cpu_supported = cpu_temperature_c().is_some();
    let stop = Arc::new(AtomicBool::new(false));
    let samples = Arc::new(Mutex::new(Vec::new()));
    if !nvidia_supported && !drm_gpu_supported && !cpu_supported {
        return TelemetryHandle {
            stop,
            samples,
            thread: None,
            source: None,
        };
    }
    let thread_stop = stop.clone();
    let thread_samples = samples.clone();
    let started = Instant::now();
    let handle = thread::spawn(move || {
        while !thread_stop.load(AtomicOrdering::Relaxed) {
            let gpu_c = if nvidia_supported {
                nvidia_temperature_c(gpu_index)
            } else if drm_gpu_supported {
                gpu_temperature_c()
            } else {
                None
            };
            let cpu_c = cpu_temperature_c();
            if gpu_c.is_some() || cpu_c.is_some() {
                if let Ok(mut samples) = thread_samples.lock() {
                    samples.push(TemperatureSample {
                        elapsed_ms: elapsed_ms(started),
                        gpu_c,
                        cpu_c,
                    });
                }
            }
            thread::sleep(Duration::from_secs(1));
        }
    });
    TelemetryHandle {
        stop,
        samples,
        thread: Some(handle),
        source: Some(
            [
                nvidia_supported.then_some("nvidia-smi"),
                drm_gpu_supported.then_some("drm-sysfs"),
                cpu_supported.then_some("linux-sysfs"),
            ]
            .into_iter()
            .flatten()
            .collect::<Vec<_>>()
            .join(","),
        ),
    }
}

fn nvidia_temperature_c(gpu_index: usize) -> Option<f64> {
    let index = gpu_index.to_string();
    command_text(
        "nvidia-smi",
        &[
            "-i",
            &index,
            "--query-gpu=temperature.gpu",
            "--format=csv,noheader,nounits",
        ],
    )
    .and_then(|value| value.lines().next()?.trim().parse().ok())
}

fn gpu_temperature_c() -> Option<f64> {
    #[cfg(target_os = "linux")]
    {
        let cards = fs::read_dir("/sys/class/drm").ok()?;
        for card in cards.flatten() {
            let name = card.file_name();
            let Some(name) = name.to_str() else {
                continue;
            };
            if !name
                .strip_prefix("card")
                .is_some_and(|suffix| suffix.chars().all(|char| char.is_ascii_digit()))
            {
                continue;
            }
            let Ok(sensors) = fs::read_dir(card.path().join("device/hwmon")) else {
                continue;
            };
            for sensor in sensors.flatten() {
                if let Ok(text) = fs::read_to_string(sensor.path().join("temp1_input")) {
                    if let Some(value) = parse_temperature_c(&text) {
                        return Some(value);
                    }
                }
            }
        }
        None
    }
    #[cfg(not(target_os = "linux"))]
    None
}

fn cpu_temperature_c() -> Option<f64> {
    #[cfg(target_os = "linux")]
    {
        let entries = fs::read_dir("/sys/class/thermal").ok()?;
        let mut fallback = None;
        for entry in entries.flatten() {
            let path = entry.path();
            if !path
                .file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.starts_with("thermal_zone"))
            {
                continue;
            }
            let value = fs::read_to_string(path.join("temp"))
                .ok()
                .and_then(|text| parse_temperature_c(&text));
            let sensor_type = fs::read_to_string(path.join("type"))
                .unwrap_or_default()
                .to_ascii_lowercase();
            if sensor_type.contains("cpu")
                || sensor_type.contains("soc")
                || sensor_type.contains("x86_pkg")
            {
                return value;
            }
            fallback = fallback.or(value);
        }
        fallback
    }
    #[cfg(not(target_os = "linux"))]
    None
}

#[cfg(any(target_os = "linux", test))]
fn parse_temperature_c(text: &str) -> Option<f64> {
    let raw = text.trim().parse::<f64>().ok()?;
    let value = if raw.abs() > 1000.0 {
        raw / 1000.0
    } else {
        raw
    };
    (-20.0..=150.0).contains(&value).then_some(value)
}

fn machine_id(cache: &Path) -> Result<String> {
    let path = cache.join("machine-id");
    if path.is_file() {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&path, fs::Permissions::from_mode(0o600))?;
        }
        let existing = fs::read_to_string(&path)?.trim().to_owned();
        if valid_machine_id(&existing) {
            return Ok(existing);
        }
    }
    let id = format!("nb-{}", Uuid::new_v4().simple());
    let temporary = cache.join("machine-id.new");
    fs::write(&temporary, &id)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&temporary, fs::Permissions::from_mode(0o600))?;
    }
    if path.exists() {
        fs::remove_file(&path)?;
    }
    fs::rename(&temporary, &path)?;
    Ok(id)
}

fn valid_machine_id(value: &str) -> bool {
    value.strip_prefix("nb-").is_some_and(|suffix| {
        suffix.len() == 32 && suffix.bytes().all(|byte| byte.is_ascii_hexdigit())
    })
}

fn submit(result: &ResultDocument) -> Result<String> {
    let response = Client::builder()
        .timeout(Duration::from_secs(30))
        .user_agent(format!("normiebench/{VERSION}"))
        .build()?
        .post(SUBMIT_URL)
        .json(result)
        .send()?
        .error_for_status()?;
    let body: BTreeMap<String, serde_json::Value> = response.json()?;
    Ok(body
        .get("id")
        .and_then(|value| value.as_str())
        .unwrap_or("accepted")
        .to_owned())
}

#[derive(Serialize)]
struct CrashReport {
    r#type: &'static str,
    stage: String,
    os: String,
    cpu: String,
    gpu: String,
    backend: String,
    version: &'static str,
    stderr: String,
    stdout: String,
    log_tail: String,
}

fn crash_reporting_enabled() -> bool {
    std::env::var("NORMIEBENCH_NO_SUBMIT").ok().as_deref() != Some("1")
        && !std::env::args().any(|argument| argument == "--no-submit")
}

fn classify_error_stage(message: &str) -> &'static str {
    let lower = message.to_ascii_lowercase();
    if lower.contains("download")
        || lower.contains("http")
        || lower.contains("checksum")
        || lower.contains("sha-256")
    {
        "download"
    } else if lower.contains("warmup") {
        "warmup"
    } else if lower.contains("llama-bench") || lower.contains("benchmark") {
        "benchmark"
    } else {
        "runner"
    }
}

fn redact_diagnostic(message: &str) -> String {
    let mut redacted = message.to_owned();
    for key in ["USERPROFILE", "HOME"] {
        if let Ok(value) = std::env::var(key) {
            if !value.is_empty() {
                redacted = redacted.replace(&value, "<home>");
            }
        }
    }
    redacted.chars().take(3000).collect()
}

fn submit_crash(error: &anyhow::Error) -> Result<String> {
    let message = format!("{error:#}");
    let hardware = detect_hardware(0);
    let report = CrashReport {
        r#type: "crash",
        stage: classify_error_stage(&message).to_owned(),
        os: format!("{} {}", std::env::consts::OS, std::env::consts::ARCH),
        cpu: hardware.cpu,
        gpu: hardware.gpu,
        backend: String::new(),
        version: VERSION,
        stderr: redact_diagnostic(&message),
        stdout: String::new(),
        log_tail: String::new(),
    };
    let response = Client::builder()
        .timeout(Duration::from_secs(8))
        .user_agent(format!("normiebench/{VERSION}"))
        .build()?
        .post(SUBMIT_URL)
        .json(&report)
        .send()?
        .error_for_status()?;
    let body: BTreeMap<String, serde_json::Value> = response.json()?;
    body.get("report_id")
        .and_then(|value| value.as_str())
        .map(str::to_owned)
        .context("error report response did not contain a report id")
}

fn print_result(result: &ResultDocument, path: &Path) {
    println!("\nResult");
    println!("Score     {:.2}", result.scores.score);
    println!(
        "Prompt    {:.2} t/s (pp2048)",
        result.scores.prompt_tokens_per_second
    );
    println!(
        "Generate  {:.2} t/s (tg128)",
        result.scores.generation_tokens_per_second
    );
    println!("Basket    {:.2} s", result.scores.basket_seconds);
    println!(
        "Stability {:.2}% basket / {:.2}% spread / {:.2}% max row ({})",
        result.scores.basket_cv_percent,
        result.scores.basket_range_percent,
        result.scores.max_row_cv_percent,
        if result.scores.stable {
            "stable"
        } else {
            "unstable"
        }
    );
    println!("Track     {} / {:?}", result.track, result.backend);
    println!("Saved     {}", path.display());
}

fn command_text(program: &str, args: &[&str]) -> Option<String> {
    let output = Command::new(program)
        .args(args)
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    String::from_utf8(output.stdout).ok()
}

fn elapsed_ms(started: Instant) -> u64 {
    started.elapsed().as_millis().min(u64::MAX as u128) as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bare_hardware() -> Hardware {
        Hardware {
            os: "test".to_owned(),
            os_version: String::new(),
            kernel_version: String::new(),
            arch: std::env::consts::ARCH.to_owned(),
            power_source: "ac".to_owned(),
            system_model: String::new(),
            cpu: "Test CPU".to_owned(),
            physical_cores: 4,
            logical_cores: 8,
            performance_cores: None,
            cpu_frequency_mhz: 0,
            ram_bytes: 16 * 1024 * 1024 * 1024,
            ram_installed_bytes: None,
            ram_type: None,
            ram_speed_mhz: None,
            gpu: String::new(),
            gpu_memory_bytes: None,
            gpu_memory_unified: None,
            gpu_driver: String::new(),
        }
    }

    fn valid_bench_rows() -> Vec<BenchRow> {
        EXPECTED_ROWS
            .iter()
            .map(|(prompt, generated)| {
                let nanoseconds = 1_000_000_000.0;
                let throughput = (*prompt + *generated) as f64;
                BenchRow {
                    build_commit: LLAMA_COMMIT.to_owned(),
                    build_number: 10173,
                    backends: "Vulkan".to_owned(),
                    model_size: MODEL_TENSOR_SIZE,
                    model_n_params: MODEL_PARAMETERS,
                    n_batch: 512,
                    n_ubatch: 512,
                    n_threads: 4,
                    n_gpu_layers: 99,
                    n_cpu_moe: 0,
                    type_k: "f16".to_owned(),
                    type_v: "f16".to_owned(),
                    no_kv_offload: false,
                    flash_attn: 0,
                    split_mode: "layer".to_owned(),
                    main_gpu: 0,
                    devices: "auto".to_owned(),
                    load_mode: "mmap".to_owned(),
                    tensor_split: "0.00".to_owned(),
                    tensor_buft_overrides: "none".to_owned(),
                    embeddings: false,
                    no_op_offload: 0,
                    no_host: false,
                    n_prompt: *prompt,
                    n_gen: *generated,
                    avg_ns: nanoseconds,
                    avg_ts: throughput,
                    samples_ns: vec![nanoseconds; REPETITIONS],
                    samples_ts: vec![throughput; REPETITIONS],
                    ..BenchRow::default()
                }
            })
            .collect()
    }

    #[test]
    fn fixed_reference_completion_times_score_exactly_one_thousand() {
        let rows = EXPECTED_ROWS
            .iter()
            .map(|(prompt, generated)| {
                let seconds = if *generated == 0 {
                    *prompt as f64 / REF_PP
                } else if *prompt == 0 {
                    *generated as f64 / REF_TG
                } else {
                    *prompt as f64 / REF_PP + *generated as f64 / REF_TG
                };
                BenchRow {
                    n_prompt: *prompt,
                    n_gen: *generated,
                    avg_ns: seconds * 1e9,
                    avg_ts: (*prompt + *generated) as f64 / seconds,
                    samples_ns: vec![seconds * 1e9; REPETITIONS],
                    samples_ts: vec![(*prompt + *generated) as f64 / seconds; REPETITIONS],
                    ..BenchRow::default()
                }
            })
            .collect::<Vec<_>>();
        assert_eq!(calculate_scores(&rows, 5.0).unwrap().score, 1000.0);
    }

    #[test]
    fn median_completion_time_uses_raw_nanosecond_samples() {
        let row = BenchRow {
            avg_ns: 9_999.0,
            samples_ns: vec![900.0, 1_000.0, 10_000.0],
            ..BenchRow::default()
        };
        assert_eq!(median_ns(&row), 1_000.0);
    }

    #[test]
    fn robust_variation_does_not_reject_one_scheduler_outlier() {
        let row = BenchRow {
            avg_ns: 1_000_000.0,
            samples_ns: vec![
                1_000_000.0,
                1_004_000.0,
                1_008_000.0,
                1_012_000.0,
                800_000.0,
            ],
            ..BenchRow::default()
        };
        assert!(robust_cv_percent(&row) < 5.0);
    }

    #[test]
    fn noisy_standalone_diagnostic_does_not_disqualify_a_stable_score_basket() {
        let mut rows = valid_bench_rows();
        rows[0].samples_ns = vec![1e9, 3e9, 5e9];
        let scores = calculate_scores(&rows, 5.0).unwrap();
        assert!(scores.stable);
        assert_eq!(scores.basket_cv_percent, 0.0);
        assert!(scores.max_row_cv_percent > 90.0);
    }

    #[test]
    fn unstable_score_basket_is_not_publishable() {
        let mut rows = valid_bench_rows();
        for row in rows
            .iter_mut()
            .filter(|row| row.n_prompt > 0 && row.n_gen == 256)
        {
            row.samples_ns = vec![1e9, 30e9, 60e9];
        }
        let scores = calculate_scores(&rows, 5.0).unwrap();
        assert!(!scores.stable);
        assert!(scores.basket_cv_percent > 90.0);
    }

    #[test]
    fn range_gate_rejects_the_single_outlier_that_mad_cannot_see() {
        let mut rows = valid_bench_rows();
        // one repetition ten times slower than the other two. At three samples
        // MAD collapses to the smaller deviation, so the CV is indistinguishable
        // from a perfectly clean run and only the spread reveals the outlier.
        for row in rows
            .iter_mut()
            .filter(|row| row.n_prompt > 0 && row.n_gen == 256)
        {
            row.samples_ns = vec![10e9, 10.01e9, 100e9];
        }
        let scores = calculate_scores(&rows, 5.0).unwrap();
        assert!(scores.basket_cv_percent < 1.0);
        assert!(scores.basket_range_percent > 100.0);
        assert!(!scores.stable);
    }

    #[test]
    fn clean_repetitions_still_qualify_under_both_gates() {
        let mut rows = valid_bench_rows();
        for row in rows
            .iter_mut()
            .filter(|row| row.n_prompt > 0 && row.n_gen == 256)
        {
            row.samples_ns = vec![10e9, 10.1e9, 10.2e9];
        }
        let scores = calculate_scores(&rows, 5.0).unwrap();
        assert!(scores.stable);
        assert!(scores.basket_range_percent < 5.0);
    }

    #[test]
    fn runtime_estimate_reproduces_a_real_measured_run() {
        // calibration point: the Mac Pro FirePro D700 measured 72.58 prompt and
        // 14.40 generated tokens/s and took 11.6 minutes of measured work. Its
        // 5:1 rate ratio is nothing like a modern GPU's, which is exactly why
        // both rates must be measured rather than assumed.
        let (prompt_rate, generation_rate) = (72.58, 14.40);
        let combined = 4096.0 / prompt_rate + 16.0 / generation_rate;
        let rows = vec![
            BenchRow {
                n_prompt: 0,
                n_gen: 32,
                avg_ns: 32.0 / generation_rate * 1e9,
                ..BenchRow::default()
            },
            BenchRow {
                n_prompt: 4096,
                n_gen: 16,
                avg_ns: combined * 1e9,
                ..BenchRow::default()
            },
        ];
        let estimate = estimate_measured_seconds(&rows, Backend::Vulkan).unwrap();
        let actual = 11.6 * 60.0;
        assert!(
            (estimate / actual - 1.0).abs() < 0.20,
            "estimate {estimate}s is more than 20% from the measured {actual}s"
        );
    }

    #[test]
    fn runtime_estimate_is_absent_rather_than_wrong_without_usable_warmup_data() {
        assert_eq!(estimate_measured_seconds(&[], Backend::Cpu), None);
        // A combined row on its own cannot separate the two rates.
        let combined_only = vec![BenchRow {
            n_prompt: 512,
            n_gen: 32,
            avg_ns: 1e9,
            ..BenchRow::default()
        }];
        assert_eq!(
            estimate_measured_seconds(&combined_only, Backend::Cpu),
            None
        );
        let zero_time = vec![
            BenchRow {
                n_prompt: 0,
                n_gen: 32,
                avg_ns: 0.0,
                ..BenchRow::default()
            },
            BenchRow {
                n_prompt: 512,
                n_gen: 32,
                avg_ns: 1e9,
                ..BenchRow::default()
            },
        ];
        assert_eq!(estimate_measured_seconds(&zero_time, Backend::Cpu), None);
    }

    #[test]
    fn thread_count_never_collapses_to_one_when_physical_cores_are_unknown() {
        assert_eq!(resolve_thread_count(14, 20), 14);
        assert_eq!(resolve_thread_count(0, 16), 8);
        assert_eq!(resolve_thread_count(0, 1), 1);
        assert_eq!(resolve_thread_count(0, 0), 1);
    }

    #[test]
    fn completed_partial_is_verified_and_promoted_without_an_http_request() {
        let directory =
            std::env::temp_dir().join(format!("normiebench-partial-{}", Uuid::new_v4()));
        fs::create_dir_all(&directory).unwrap();
        let destination = directory.join("model.gguf");
        let partial = destination.with_extension("part");
        let contents = b"complete model shard";
        fs::write(&partial, contents).unwrap();
        let expected_sha = hex::encode(Sha256::digest(contents));

        assert!(promote_complete_partial(
            &partial,
            &destination,
            &expected_sha,
            contents.len() as u64
        )
        .unwrap());
        assert_eq!(fs::read(&destination).unwrap(), contents);
        assert!(!partial.exists());
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn download_progress_includes_percent_speed_and_eta() {
        let line = download_progress_line(
            1_073_741_824,
            Some(4_294_967_296),
            1_073_741_824,
            Duration::from_secs(10),
        );
        assert!(line.contains("25.0%"));
        assert!(line.contains("1.00 GiB/4.00 GiB"));
        assert!(line.contains("102.4 MiB/s"));
        assert!(line.contains("ETA 30s"));
    }

    #[test]
    fn download_duration_is_compact_and_readable() {
        assert_eq!(format_duration(59.6), "1m 00s");
        assert_eq!(format_duration(125.0), "2m 05s");
        assert_eq!(format_duration(3_661.0), "1h 01m");
    }

    #[test]
    fn compatibility_engines_are_downloaded_from_normiebench() {
        let asset = Asset {
            name: "normiebench-llama-b10173-macos12-x64-r1.tar.gz",
            sha256: "unused",
            bytes: 1,
        };
        assert_eq!(
            engine_asset_url(&asset),
            "https://normiebench.com/downloads/engines/normiebench-llama-b10173-macos12-x64-r1.tar.gz"
        );
    }

    #[test]
    fn accelerator_memory_is_read_from_the_engines_own_device_listing() {
        let listing = "Available devices:
              MTL0: Apple M1 Max (53084 MiB, 53083 MiB free)
              BLAS: Accelerate (0 MiB, 0 MiB free)
";
        assert_eq!(
            parse_device_memory_bytes(listing, 1),
            Some(53_084 * 1024 * 1024)
        );

        // host-side pseudo devices report zero and must not be mistaken for VRAM.
        assert_eq!(
            parse_device_memory_bytes(
                "Available devices:
  BLAS: Accelerate (0 MiB, 0 MiB free)
",
                1,
            ),
            None
        );
        assert_eq!(
            parse_device_memory_bytes(
                "Available devices:
",
                1,
            ),
            None
        );
        assert_eq!(
            parse_device_memory_bytes(
                "  CUDA0: NVIDIA GeForce RTX 4070 Laptop GPU (8188 MiB, 7000 MiB free)",
                1,
            ),
            Some(8_188 * 1024 * 1024)
        );
    }

    #[test]
    fn unified_memory_is_read_from_either_backend_announcement() {
        // Vulkan and Metal report it in different shapes.
        assert_eq!(
            parse_unified_memory(
                "ggml_vulkan: 0 = AMD Radeon 780M Graphics (amd) | uma: 1 | fp16: 1"
            ),
            Some(true)
        );
        assert_eq!(
            parse_unified_memory("ggml_vulkan: 0 = Some Discrete Card (radv) | uma: 0 | fp16: 1"),
            Some(false)
        );
        assert_eq!(
            parse_unified_memory("ggml_metal_device_init: has unified memory    = true"),
            Some(true)
        );
        // the FirePro D700, whose lack of unified memory is why Metal aborts.
        assert_eq!(
            parse_unified_memory("ggml_metal_device_init: has unified memory    = false"),
            Some(false)
        );
        assert_eq!(parse_unified_memory("nothing relevant here"), None);
    }

    #[test]
    fn gpu_vendors_are_classified_from_reported_names() {
        assert_eq!(
            classify_gpu_vendor("NVIDIA GeForce RTX 4070 Laptop GPU"),
            GpuVendor::Nvidia
        );
        assert_eq!(
            classify_gpu_vendor("AMD Radeon RX 7900 XTX"),
            GpuVendor::Amd
        );
        assert_eq!(
            classify_gpu_vendor("Intel(R) Arc(TM) A770"),
            GpuVendor::Intel
        );
        assert_eq!(classify_gpu_vendor("Apple M1 Max"), GpuVendor::Apple);
        assert_eq!(
            classify_gpu_vendor("No supported GPU detected"),
            GpuVendor::None
        );
    }

    #[test]
    fn only_discrete_amd_cards_are_offered_the_large_rocm_package() {
        // guessing wrong costs a 128-322 MiB download before the ladder falls
        // back, so integrated parts must not qualify.
        assert!(amd_supports_rocm_package("AMD Radeon RX 7900 XTX"));
        assert!(amd_supports_rocm_package("AMD Radeon RX 6800"));
        assert!(amd_supports_rocm_package("AMD Radeon Pro W7900"));
        assert!(!amd_supports_rocm_package("AMD Radeon 780M Graphics"));
        assert!(!amd_supports_rocm_package("AMD Radeon Graphics"));
        assert!(!amd_supports_rocm_package("AMD Radeon RX Vega 11"));
        // ggml-hip.dll carries gfx1031/1032 code objects, so mid-range rdna2 is
        // a real hip target - what stopped the 6600 xt was the missing hip 7
        // runtime, not the card.
        assert!(amd_supports_rocm_package("AMD Radeon RX 6600 XT"));
        assert!(amd_supports_rocm_package("AMD Radeon RX 6700 XT"));
        assert!(amd_supports_rocm_package("AMD Radeon RX 7600"));
        // gfx1034, no kernels
        assert!(!amd_supports_rocm_package("AMD Radeon RX 6500 XT"));
        assert!(!amd_supports_rocm_package("AMD Radeon RX 6400"));
    }

    #[test]
    fn hip_runtime_versions_parse_from_the_dll_name() {
        assert_eq!(hip_runtime_major("amdhip64_7.dll"), Some(7));
        assert_eq!(hip_runtime_major("amdhip64_6.dll"), Some(6));
        assert_eq!(hip_runtime_major("AMDHIP64_10.DLL"), Some(10));
        // predates the versioned naming, so it is never new enough
        assert_eq!(hip_runtime_major("amdhip64.dll"), None);
        assert_eq!(hip_runtime_major("amdhip64_x.dll"), None);
        assert_eq!(hip_runtime_major("nvcuda.dll"), None);
    }

    #[test]
    fn legacy_amd_cards_are_routed_to_vulkan_not_rocm() {
        // the 2013 Mac Pro's FirePro D700 is Tahiti/GCN 1.0. ROCm dropped that
        // architecture long ago, so it must not be offered the large package;
        // its known-good path is Vulkan, which performed well under RADV.
        assert_eq!(classify_gpu_vendor("AMD FirePro D700"), GpuVendor::Amd);
        assert!(!amd_supports_rocm_package("AMD FirePro D700"));
        assert!(!amd_supports_rocm_package("AMD Radeon HD 7970"));
        assert!(!amd_supports_rocm_package("AMD Radeon Pro W5700"));
        // "Radeon Pro WX 7100" is Polaris/gfx803 and predates ROCm support,
        // while "Radeon Pro W7900" is RDNA3 and qualifies. The names differ by a
        // single character, so pin both.
        assert!(!amd_supports_rocm_package("AMD Radeon Pro WX 7100"));
        assert!(!amd_supports_rocm_package("Radeon Pro WX7100"));
        assert!(amd_supports_rocm_package("AMD Radeon Pro W7900"));
    }

    #[test]
    fn only_discrete_intel_arc_is_offered_the_sycl_package() {
        assert!(intel_supports_sycl_package(
            "Intel(R) Arc(TM) A770 Graphics"
        ));
        assert!(intel_supports_sycl_package("Intel Arc B580"));
        assert!(!intel_supports_sycl_package("Intel(R) Iris(R) Xe Graphics"));
        assert!(!intel_supports_sycl_package("Intel(R) UHD Graphics 770"));
    }

    #[test]
    fn explicit_cpu_mode_never_offers_an_accelerated_candidate() {
        let hardware = Hardware {
            gpu: "NVIDIA GeForce RTX 4070".to_owned(),
            ..bare_hardware()
        };
        assert_eq!(
            backend_candidates(DevicePolicy::Cpu, &hardware).unwrap(),
            vec![Backend::Cpu]
        );
    }

    #[test]
    fn auto_mode_always_ends_at_cpu_but_explicit_gpu_mode_does_not() {
        let hardware = Hardware {
            gpu: "NVIDIA GeForce RTX 4070".to_owned(),
            ..bare_hardware()
        };
        let auto = backend_candidates(DevicePolicy::Auto, &hardware).unwrap();
        assert_eq!(auto.last(), Some(&Backend::Cpu));
        if let Ok(gpu_only) = backend_candidates(DevicePolicy::Gpu, &hardware) {
            assert!(!gpu_only.contains(&Backend::Cpu));
        }
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn a_machine_with_no_detected_gpu_falls_straight_to_cpu_in_auto_mode() {
        let hardware = Hardware {
            gpu: "No supported GPU detected".to_owned(),
            ..bare_hardware()
        };
        assert_eq!(
            backend_candidates(DevicePolicy::Auto, &hardware).unwrap(),
            vec![Backend::Cpu]
        );
        assert!(backend_candidates(DevicePolicy::Gpu, &hardware).is_err());
    }

    #[test]
    fn sysfs_temperature_values_are_normalized_and_sanity_checked() {
        assert_eq!(parse_temperature_c("47000\n"), Some(47.0));
        assert_eq!(parse_temperature_c("58"), Some(58.0));
        assert_eq!(parse_temperature_c("999999"), None);
    }

    #[test]
    fn fatal_errors_are_grouped_into_useful_stages() {
        assert_eq!(classify_error_stage("HTTP download failed"), "download");
        assert_eq!(
            classify_error_stage("warmup failed qualification"),
            "warmup"
        );
        assert_eq!(classify_error_stage("llama-bench exited"), "benchmark");
        assert_eq!(classify_error_stage("could not determine cache"), "runner");
    }

    // naming a backend must not fall back. Falling back would answer a
    // different question than the one asked, and do it silently.
    #[test]
    fn a_named_backend_maps_to_exactly_one_candidate() {
        assert_eq!(BackendChoice::Auto.backend(), None, "auto keeps the ladder");
        for (choice, expected) in [
            (BackendChoice::Cpu, Backend::Cpu),
            (BackendChoice::Cuda, Backend::Cuda),
            (BackendChoice::Rocm, Backend::Rocm),
            (BackendChoice::Sycl, Backend::Sycl),
            (BackendChoice::Vulkan, Backend::Vulkan),
            (BackendChoice::Metal, Backend::Metal),
        ] {
            assert_eq!(choice.backend(), Some(expected));
        }
    }

    // SMBIOS is firmware-supplied, so the parser has to survive whatever a
    // vendor emits. These cases are the ones that would otherwise show up as a
    // wrong number on a leaderboard rather than as an error.
    fn memory_device(size: u16, kind: u8, rated: u16, configured: u16) -> Vec<u8> {
        let mut record = vec![0_u8; 0x22];
        record[0] = 17;
        record[1] = 0x22;
        record[0x0C..0x0E].copy_from_slice(&size.to_le_bytes());
        record[0x12] = kind;
        record[0x15..0x17].copy_from_slice(&rated.to_le_bytes());
        record[0x20..0x22].copy_from_slice(&configured.to_le_bytes());
        record.extend_from_slice(&[0, 0]); // empty string table
        record
    }

    #[test]
    fn smbios_memory_is_summed_across_modules() {
        let mut table = memory_device(8192, 0x22, 5600, 6400);
        table.extend(memory_device(8192, 0x22, 5600, 6400));
        table.extend_from_slice(&[127, 4, 0, 0, 0, 0]); // end-of-table
        let parsed = parse_smbios_memory(&table).expect("two populated modules");
        assert_eq!(parsed.installed_bytes, 16 * 1024 * 1024 * 1024);
        assert_eq!(parsed.kind.as_deref(), Some("DDR5"));
        // the configured clock, not the rating: memory running below its XMP
        // profile must not be published at a speed it never reaches.
        assert_eq!(parsed.speed_mhz, Some(6400));
    }

    #[test]
    fn empty_slots_and_unknown_types_are_not_invented() {
        let mut table = memory_device(0, 0x22, 0, 0); // unpopulated slot
        table.extend(memory_device(4096, 0x99, 0, 0)); // type we do not name
        table.extend_from_slice(&[127, 4, 0, 0, 0, 0]);
        let parsed = parse_smbios_memory(&table).expect("one populated module");
        assert_eq!(parsed.installed_bytes, 4 * 1024 * 1024 * 1024);
        assert_eq!(parsed.kind, None, "an unknown code must not become a guess");
        assert_eq!(parsed.speed_mhz, None);

        let only_empty = [memory_device(0, 0x1A, 0, 0), vec![127, 4, 0, 0, 0, 0]].concat();
        assert_eq!(parse_smbios_memory(&only_empty), None);
    }

    #[test]
    fn a_malformed_table_yields_nothing_rather_than_panicking() {
        assert_eq!(parse_smbios_memory(&[]), None);
        assert_eq!(parse_smbios_memory(&[17]), None);
        // length shorter than the header, and length running past the buffer.
        assert_eq!(parse_smbios_memory(&[17, 2, 0, 0]), None);
        assert_eq!(parse_smbios_memory(&[17, 0x22, 0, 0, 1, 2]), None);
        // truncated mid-record: the size field is not fully present.
        let truncated = &memory_device(8192, 0x22, 5600, 6400)[..0x0D];
        assert_eq!(parse_smbios_memory(truncated), None);
    }

    #[test]
    fn extended_size_covers_modules_above_32_gib() {
        let mut record = vec![0_u8; 0x22];
        record[0] = 17;
        record[1] = 0x22;
        record[0x0C..0x0E].copy_from_slice(&0x7FFF_u16.to_le_bytes());
        record[0x12] = 0x1A;
        record[0x1C..0x20].copy_from_slice(&65536_u32.to_le_bytes()); // 64 GiB in MB
        record.extend_from_slice(&[0, 0]);
        record.extend_from_slice(&[127, 4, 0, 0, 0, 0]);
        let parsed = parse_smbios_memory(&record).expect("one large module");
        assert_eq!(parsed.installed_bytes, 64 * 1024 * 1024 * 1024);
        assert_eq!(parsed.kind.as_deref(), Some("DDR4"));
    }

    // a warmup that hangs must not drag the ladder behind it - the rx 6600 spent
    // the timeout at every layer count before falling through to vulkan.
    #[test]
    fn a_timed_out_warmup_is_recognised_and_does_not_look_like_low_memory() {
        let timed_out = anyhow!("{TIMED_OUT_MARKER}: llama-bench did not finish");
        assert!(is_timeout_error(&timed_out));
        assert!(!is_missing_runtime_error(&timed_out));
        for other in [
            "llama-bench exited with exit code: 1",
            "could not parse JSON",
        ] {
            assert!(!is_timeout_error(&anyhow!("{other}")));
        }
    }

    // a missing C runtime kills the engine before main(). Left unrecognised it
    // looks like a failed allocation, and the runner walks the whole offload
    // ladder before repeating it on every remaining backend.
    #[test]
    fn a_missing_c_runtime_is_recognised_and_not_read_as_a_memory_problem() {
        let missing = anyhow!("{MISSING_RUNTIME_MARKER}: {MISSING_RUNTIME_HELP}");
        assert!(is_missing_runtime_error(&missing));
        assert!(
            format!("{missing:#}").contains("winget install"),
            "the message must tell the user how to fix it"
        );

        for unrelated in [
            "llama-bench exited with exit code: 1",
            "could not parse llama-bench JSON",
            "llama-bench exited with exit code: 0xc0000005",
        ] {
            assert!(
                !is_missing_runtime_error(&anyhow!("{unrelated}")),
                "{unrelated} must still fall through to the backend ladder"
            );
        }
    }

    #[test]
    fn crash_diagnostics_hide_home_paths() {
        let key = if cfg!(windows) { "USERPROFILE" } else { "HOME" };
        if let Ok(home) = std::env::var(key) {
            assert_eq!(
                redact_diagnostic(&format!("{home}/private/model.gguf")),
                "<home>/private/model.gguf"
            );
        }
    }

    #[test]
    fn macos_mtl_rows_are_recognized_as_gpu_accelerated() {
        let rows = vec![BenchRow {
            backends: "MTL,BLAS".to_owned(),
            ..BenchRow::default()
        }];
        assert!(rows_report_gpu(&rows));
    }

    #[test]
    fn cpu_only_rows_are_not_recognized_as_gpu_accelerated() {
        let rows = vec![BenchRow {
            backends: "CPU,BLAS".to_owned(),
            ..BenchRow::default()
        }];
        assert!(!rows_report_gpu(&rows));
    }

    #[test]
    fn effective_profile_settings_are_checked_before_a_result_is_saved() {
        let rows = valid_bench_rows();
        let plan = DevicePlan::single(0);
        assert!(verify_rows(&rows, Backend::Vulkan, 99, 4, false, &plan).is_ok());
        let mut changed = rows;
        changed[0].flash_attn = 1;
        assert!(verify_rows(&changed, Backend::Vulkan, 99, 4, false, &plan).is_err());
    }

    #[test]
    fn dual_plan_uses_llama_bench_group_delimiters() {
        let mut command = Command::new("llama-bench");
        apply_plan_arguments(&mut command, &DevicePlan::dual_d700());
        let args = command
            .get_args()
            .map(|value| value.to_string_lossy().into_owned())
            .collect::<Vec<_>>();
        assert_eq!(
            args,
            [
                "-dev",
                "Vulkan0/Vulkan1",
                "-sm",
                "tensor",
                "-ts",
                "1.00/1.00"
            ]
        );
    }

    #[test]
    fn dual_d700_rows_match_the_effective_profile() {
        let mut rows = valid_bench_rows();
        for row in &mut rows {
            row.flash_attn = 1;
            row.split_mode = "tensor".to_owned();
            row.devices = "Vulkan0/Vulkan1".to_owned();
            row.tensor_split = "1.00/1.00".to_owned();
        }
        assert!(verify_rows(
            &rows,
            Backend::Vulkan,
            99,
            4,
            true,
            &DevicePlan::dual_d700(),
        )
        .is_ok());
    }

    #[test]
    fn inherited_engine_tuning_is_not_part_of_the_profile() {
        for key in [
            "GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM",
            "LLAMA_ARG_N_GPU_LAYERS",
            "RADV_PERFTEST",
            "CUDA_VISIBLE_DEVICES",
            "HSA_OVERRIDE_GFX_VERSION",
            "MESA_VK_DEVICE_SELECT",
            "VK_DRIVER_FILES",
        ] {
            assert!(is_engine_override(key), "{key}");
        }
        for key in ["PATH", "SystemRoot", "LD_LIBRARY_PATH", "HIP_PATH"] {
            assert!(!is_engine_override(key), "{key}");
        }
    }

    #[test]
    fn invalid_cached_machine_id_is_replaced() {
        let directory =
            std::env::temp_dir().join(format!("normiebench-machine-id-{}", Uuid::new_v4()));
        fs::create_dir_all(&directory).unwrap();
        fs::write(directory.join("machine-id"), "broken").unwrap();
        let id = machine_id(&directory).unwrap();
        assert!(valid_machine_id(&id));
        assert_eq!(
            fs::read_to_string(directory.join("machine-id")).unwrap(),
            id
        );
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn long_temperature_logs_are_bounded_without_losing_endpoints() {
        let samples = (0..1_000)
            .map(|index| TemperatureSample {
                elapsed_ms: index,
                gpu_c: Some(index as f64),
                cpu_c: None,
            })
            .collect::<Vec<_>>();
        let reduced = downsample_temperature_samples(&samples, 600);
        assert_eq!(reduced.len(), 600);
        assert_eq!(reduced.first().unwrap().elapsed_ms, 0);
        assert_eq!(reduced.last().unwrap().elapsed_ms, 999);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_power_state_prefers_external_power_and_preserves_unknown_desktops() {
        assert_eq!(classify_power_source(true, true, false), Some("battery"));
        assert_eq!(classify_power_source(true, false, false), Some("ac"));
        assert_eq!(classify_power_source(true, true, true), Some("ac"));
        assert_eq!(classify_power_source(false, false, false), None);
    }
}
