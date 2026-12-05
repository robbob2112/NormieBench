import assert from "node:assert/strict";
import test from "node:test";
import worker, {
  calculateScores, cleanResult, validateResult,
  MAX_PROMPT_TOKENS_PER_SECOND, MAX_SCORE, REVIEW_SCORE_THRESHOLD,
} from "../worker.js";

const MODEL_SHA256 = "dfce12e3862a5283ccfb88221b48480e58745165de856439950d0f22590580db";
const PART_2_SHA256 = "539cf93f78e887edea1c04e2d7d8cdaca9d01dae9c9025bcb8accbe29df3d72a";
const PROFILE = "nb-qwen25-7b-q4km-b10173-standard-v7";
const ALLOW_SUBMISSIONS = {
  async limit() { return { success: true }; },
};

function row(prompt, generated, seconds) {
  const ns = seconds * 1e9;
  const throughput = (prompt + generated) / seconds;
  return {
    build_commit: "e9fa0781f",
    build_number: 10173,
    backends: "Vulkan",
    model_type: "qwen2 7B Q4_K_M",
    model_size: 4677120000,
    model_n_params: 7615616512,
    n_batch: 512,
    n_ubatch: 512,
    n_threads: 4,
    n_gpu_layers: 99,
    n_cpu_moe: 0,
    type_k: "f16",
    type_v: "f16",
    no_kv_offload: false,
    flash_attn: 0,
    split_mode: "layer",
    main_gpu: 0,
    devices: "auto",
    load_mode: "mmap",
    tensor_split: "0.00",
    tensor_buft_overrides: "none",
    embeddings: false,
    no_op_offload: 0,
    no_host: false,
    n_prompt: prompt,
    n_gen: generated,
    n_depth: 0,
    avg_ns: ns,
    avg_ts: throughput,
    samples_ns: [0.99, 1, 1.01].map(scale => ns * scale),
    samples_ts: [0.99, 1, 1.01].map(scale => throughput / scale),
  };
}

function validResult() {
  const body = {
    schema_version: 6,
    benchmark_version: "7.0.0-alpha.1",
    benchmark_profile: PROFILE,
    requested_device: "auto",
    backend: "vulkan",
    track: "gpu",
    gpu_index: 0,
    machine_id: "nb-1234567890abcdef1234567890abcdef",
    created_at_unix: 1785294000,
    comparable: true,
    hardware: {
      os: "Linux",
      os_version: "Example Linux",
      kernel_version: "6.12",
      arch: "aarch64",
      power_source: "ac",
      system_model: "Example board",
      cpu: "Example low-power CPU",
      physical_cores: 4,
      logical_cores: 4,
      ram_bytes: 8 * 1024 ** 3,
      gpu: "Integrated GPU",
    },
    software: {
      runner_version: "7.0.0-alpha.1",
      llama_cpp_tag: "b10173",
      build_commit: "e9fa0781f",
      build_number: 10173,
      model_revision: "bb5d59e06d9551d752d08b292a50eb208b07ab1f",
      model_sha256: MODEL_SHA256,
      model_files: [
        { filename: "qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf", sha256: MODEL_SHA256, bytes: 3993201344 },
        { filename: "qwen2.5-7b-instruct-q4_k_m-00002-of-00002.gguf", sha256: PART_2_SHA256, bytes: 689872288 },
      ],
    },
    workloads: [
      row(2048, 0, 20.48),
      row(0, 128, 12.8),
      row(512, 256, 30.72),
      row(2048, 256, 46.08),
      row(4096, 256, 66.56),
    ],
    execution: {
      mode: "single-device",
      device_count: 1,
      device_indices: [0],
      split_mode: "layer",
      tensor_split: "0.00",
      flash_attention: false,
      gpu_layers: 99,
      threads: 4,
    },
    telemetry: { source: null, samples: [] },
    timings: {
      setup_ms: 10,
      download_ms: 0,
      warmup_ms: 100,
      benchmark_ms: 300_000,
      benchmark_attempts: 1,
      total_ms: 300_110,
    },
  };
  const calculated = calculateScores(body);
  body.scores = {
    score: Math.round(calculated.score * 100) / 100,
    scenarios: calculated.scenarios,
    basket_cv_percent: calculated.basket_cv_percent,
    max_row_cv_percent: calculated.max_row_cv_percent,
    stable: true,
  };
  return body;
}

test("accepts the immutable Standard profile and recomputes its score", () => {
  const result = validResult();
  assert.deepEqual(validateResult(result), []);
  const clean = cleanResult(result);
  assert.equal(clean.schema_version, 6);
  assert.equal(clean.score, 1000);
  assert.equal(clean.scores.prompt_tokens_per_second, 100);
  assert.equal(clean.scores.generation_tokens_per_second, 10);
  assert.equal(clean.scores.basket_seconds, 143.36);
  assert.equal(clean.scores.scenarios.length, 3);
  assert.equal(clean.runs["qwen2.5-7b"].repetitions, 3);
});

test("rejects profile, workload, batch, repetition, and score changes", () => {
  for (const mutate of [
    value => { value.benchmark_profile = "different"; },
    value => { value.workloads.pop(); },
    value => { value.workloads[0].n_batch = 256; },
    value => { value.workloads[0].samples_ns.pop(); },
    value => { value.workloads[0].samples_ns.push(1); },
    value => { value.workloads[0].flash_attn = 1; },  // inconsistent across rows
    value => { value.workloads.forEach(w => { w.flash_attn = 2; }); },
    value => { value.workloads[1] = structuredClone(value.workloads[0]); },
    value => { value.workloads[0].n_threads = 3; },
    value => { value.software.runner_version = "different"; },
    value => { value.timings.total_ms = 1; },
    value => { value.scores.score *= 2; },
  ]) {
    const result = validResult();
    mutate(result);
    assert.notDeepEqual(validateResult(result), []);
  }
});

test("accepts one consistent partial GPU offload and rejects mixed offload", () => {
  const partial = validResult();
  for (const workload of partial.workloads) workload.n_gpu_layers = 16;
  partial.execution.gpu_layers = 16;
  assert.deepEqual(validateResult(partial), []);

  partial.workloads[0].n_gpu_layers = 8;
  assert.match(validateResult(partial).join(" "), /same GPU offload/);
});

test("accepts only the approved dual d700 whole-machine plan", () => {
  const result = validResult();
  result.hardware.system_model = "MacPro6,1";
  result.hardware.gpu = "2x AMD FirePro D700";
  result.execution = {
    mode: "whole-machine", device_count: 2, device_indices: [0, 1],
    split_mode: "tensor", tensor_split: "1.00/1.00",
    flash_attention: true, gpu_layers: 99, threads: 4,
  };
  for (const workload of result.workloads) {
    workload.split_mode = "tensor";
    workload.devices = "Vulkan0/Vulkan1";
    workload.tensor_split = "1.00/1.00";
    workload.flash_attn = 1;
  }
  assert.deepEqual(validateResult(result), []);
  result.execution.device_indices = [1, 0];
  assert.match(validateResult(result).join(" "), /Invalid execution plan/);
});

test("standalone diagnostic variation is reported without disqualifying a stable score basket", () => {
  const result = validResult();
  result.comparable = true;
  const workload = result.workloads[0];
  workload.samples_ns = [1, 3, 5].map(value => value * 1e9);
  workload.samples_ts = [1, 3, 5].map(value => workload.n_prompt / value);
  workload.avg_ns = 3e9;
  workload.avg_ts = workload.samples_ts.reduce((sum, value) => sum + value, 0) / 3;
  assert.deepEqual(validateResult(result), []);
  const clean = cleanResult(result);
  assert.equal(clean.comparable, true);
  assert.ok(clean.scores.max_row_cv_percent > clean.scores.basket_cv_percent);
});

test("battery-powered runs are valid but held off the leaderboard", () => {
  const result = validResult();
  result.hardware.power_source = "battery";
  assert.deepEqual(validateResult(result), []);
  assert.equal(cleanResult(result).comparable, false);
});

test("score doubles when every fixed workload finishes twice as fast", () => {
  const baseline = validResult();
  const faster = structuredClone(baseline);
  for (const workload of faster.workloads) {
    workload.samples_ns = workload.samples_ns.map(value => value / 2);
    workload.avg_ns /= 2;
    workload.samples_ts = workload.samples_ts.map(value => value * 2);
    workload.avg_ts *= 2;
  }
  const first = calculateScores(baseline).score;
  const second = calculateScores(faster).score;
  assert.ok(Math.abs(second / first - 2) < 1e-12);
});

class MemoryD1 {
  constructor() {
    this.rows = [];
    this.official = new Map();
    this.crashes = new Map();
  }

  prepare(sql) {
    const database = this;
    return {
      args: [],
      bind(...args) { this.args = args; return this; },
      async run() {
        if (sql.includes("INSERT INTO results")) {
          const [resultId, machineId, submittedAt, profile, status, payload] = this.args;
          database.rows.push({ resultId, machineId, submittedAt, profile, status, payload });
        } else if (sql.includes("DELETE FROM results")) {
          const [machineId, profile, status] = this.args;
          const matching = database.rows
            .filter(row => row.machineId === machineId && row.profile === profile && row.status === status)
            .sort((a, b) => b.submittedAt.localeCompare(a.submittedAt));
          const keep = new Set(matching.slice(0, 10).map(row => row.resultId));
          database.rows = database.rows.filter(row =>
            row.machineId !== machineId || row.profile !== profile || row.status !== status ||
              keep.has(row.resultId));
        } else if (sql.includes("INSERT INTO crash_reports")) {
          const [id, submittedAt, payload] = this.args;
          database.crashes.set(id, { id, submittedAt, payload });
        } else if (sql.includes("DELETE FROM crash_reports")) {
          const cutoff = Date.now() - 90 * 24 * 60 * 60 * 1000;
          for (const [id, report] of database.crashes) {
            if (Date.parse(report.submittedAt) < cutoff) database.crashes.delete(id);
          }
        }
        return { success: true };
      },
      async first() {
        if (sql.includes("SELECT 1 AS ok")) return { ok: 1 };
        if (sql.includes("official_machines")) {
          const displayName = database.official.get(this.args[0]);
          return displayName ? { display_name: displayName } : null;
        }
        return null;
      },
      async all() {
        const [currentProfile, previousProfile] = this.args;
        const accepted = database.rows
          .filter(row => row.status === "accepted" &&
            [currentProfile, previousProfile].includes(row.profile))
          .map(row => ({ payload: row.payload }));
        return { results: accepted };
      },
    };
  }
}

function request(body, ip = "192.0.2.10") {
  return new Request("https://example.test/results", {
    method: "POST",
    headers: { "Content-Type": "application/json", "CF-Connecting-IP": ip },
    body: JSON.stringify(body),
  });
}

test("POST stores an HMAC public id and GET returns the accepted record", async () => {
  const DB = new MemoryD1();
  const env = {
    DB,
    ID_HASH_KEY: "test-only-secret-with-enough-entropy",
    SUBMISSION_LIMITER: ALLOW_SUBMISSIONS,
      CRASH_LIMITER: ALLOW_SUBMISSIONS,
  };
  const post = await worker.fetch(request(validResult()), env);
  assert.equal(post.status, 200);
  const stored = await post.json();
  assert.match(stored.id, /^nb-[0-9a-f]{24}$/);
  assert.match(stored.owner_id, /^nb-[0-9a-f]{24}$/);
  assert.match(stored.result_id, /^[0-9a-f-]{36}$/);
  const get = await worker.fetch(new Request("https://example.test/results"), env);
  const response = await get.json();
  assert.equal(response.count, 1);
  assert.equal(response.results[0].score, 1000);
  assert.equal(response.results[0].workloads, undefined);
  assert.equal(response.results[0].owner_id, undefined);
  assert.equal(response.results[0].telemetry.samples, undefined);
  assert.equal(response.results[0].scores.prompt_tokens_per_second, 100);
  assert.equal(response.results[0].scores.generation_tokens_per_second, 10);
  assert.equal(response.results[0].gpu_index, 0);
  assert.equal(response.next_offset, null);
});

test("v6 and v7 results share the leaderboard", async () => {
  const DB = new MemoryD1();
  const previous = {
    id: "nb-previous0000000000000001", schema_version: 5, comparable: true,
    benchmark_profile: "nb-qwen25-7b-q4km-b10173-standard-v6",
  };
  DB.rows.push({
    resultId: "previous", machineId: previous.id, submittedAt: "2026-08-01T00:00:00Z",
    profile: previous.benchmark_profile, status: "accepted", payload: JSON.stringify(previous),
  });
  const current = validResult();
  DB.rows.push({
    resultId: "current", machineId: current.machine_id, submittedAt: "2026-08-02T00:00:00Z",
    profile: current.benchmark_profile, status: "accepted", payload: JSON.stringify(current),
  });
  const response = await worker.fetch(new Request("https://example.test/results"), { DB });
  const body = await response.json();
  assert.equal(body.count, 2);
  assert.deepEqual(body.results.map(result => result.schema_version).sort(), [5, 6]);
});

test("health endpoint checks the D1 binding and reports the active profile", async () => {
  const response = await worker.fetch(
    new Request("https://example.test/health"),
    { DB: new MemoryD1() },
  );
  assert.equal(response.status, 200);
  assert.deepEqual(await response.json(), {
    status: "ok",
    schema_version: 6,
    benchmark_profile: PROFILE,
    api_version: "7.0.0-alpha.1",
  });
});

test("unstable and datacenter results are held for review", async () => {
  for (const mutate of [
    body => {
      const workload = body.workloads[2];
      workload.samples_ns = [1, 30, 60].map(v => v * 1e9);
      workload.samples_ts = [1, 30, 60].map(v => (workload.n_prompt + workload.n_gen) / v);
      workload.avg_ns = 91e9 / 3;
      workload.avg_ts = workload.samples_ts.reduce((sum, value) => sum + value, 0) / 3;
    },
    body => { body.hardware.gpu = "NVIDIA H100 PCIe"; },
  ]) {
    const DB = new MemoryD1();
    const env = {
      DB,
      ID_HASH_KEY: "test-only-secret-with-enough-entropy",
      SUBMISSION_LIMITER: ALLOW_SUBMISSIONS,
      CRASH_LIMITER: ALLOW_SUBMISSIONS,
    };
    const body = validResult();
    mutate(body);
    body.scores.score = Math.round(calculateScores(body).score * 100) / 100;
    const response = await worker.fetch(request(body), env);
    assert.equal((await response.json()).status, "review");
    const get = await worker.fetch(new Request("https://example.test/results"), env);
    assert.equal((await get.json()).count, 0);
  }
});

test("rate limiting uses the connection address, not a client machine id", async () => {
  const keys = [];
  const env = {
    DB: new MemoryD1(),
    ID_HASH_KEY: "test-only-secret-with-enough-entropy",
    SUBMISSION_LIMITER: {
      async limit({ key }) { keys.push(key); return { success: false }; },
    },
  };
  const response = await worker.fetch(request(validResult(), "198.51.100.7"), env);
  assert.equal(response.status, 429);
  assert.deepEqual(keys, ["198.51.100.7"]);
});

test("registered machines remain official and crash reports remain private", async () => {
  const DB = new MemoryD1();
  const env = {
    DB,
    ID_HASH_KEY: "test-only-secret-with-enough-entropy",
    SUBMISSION_LIMITER: ALLOW_SUBMISSIONS,
      CRASH_LIMITER: ALLOW_SUBMISSIONS,
  };
  const first = await worker.fetch(request(validResult()), env);
  const { owner_id: ownerId } = await first.json();
  DB.official.set(ownerId, "Official test machine");
  await worker.fetch(request(validResult()), env);
  const get = await worker.fetch(new Request("https://example.test/results"), env);
  const official = (await get.json()).results.at(-1);
  assert.equal(official.source, "official");
  assert.equal(official.displayName, "Official test machine");

  const crash = await worker.fetch(request({
    type: "crash", stage: "benchmark", os: "linux", version: "7.0.0-alpha.1",
    stderr: "test failure",
  }), env);
  assert.match((await crash.json()).report_id, /^[0-9a-f-]{36}$/);
  assert.equal(DB.crashes.size, 1);
});

test("CPU and GPU histories on one private machine remain separate", async () => {
  const DB = new MemoryD1();
  const env = {
    DB,
    ID_HASH_KEY: "test-only-secret-with-enough-entropy",
    SUBMISSION_LIMITER: ALLOW_SUBMISSIONS,
      CRASH_LIMITER: ALLOW_SUBMISSIONS,
  };
  const gpuResponse = await worker.fetch(request(validResult()), env);
  const gpu = await gpuResponse.json();
  const cpuBody = validResult();
  cpuBody.backend = "cpu";
  cpuBody.track = "cpu";
  cpuBody.hardware.gpu = "Integrated GPU";
  for (const workload of cpuBody.workloads) {
    workload.backends = "CPU";
    workload.n_gpu_layers = 0;
  }
  cpuBody.execution.gpu_layers = 0;
  const cpuResponse = await worker.fetch(request(cpuBody), env);
  const cpu = await cpuResponse.json();
  assert.notEqual(gpu.id, cpu.id);
  assert.equal(gpu.owner_id, cpu.owner_id);
});

test("accepted history is bounded to ten runs per tested device", async () => {
  const DB = new MemoryD1();
  const env = {
    DB,
    ID_HASH_KEY: "test-only-secret-with-enough-entropy",
    SUBMISSION_LIMITER: ALLOW_SUBMISSIONS,
      CRASH_LIMITER: ALLOW_SUBMISSIONS,
  };
  for (let index = 0; index < 12; index++) {
    const body = validResult();
    body.created_at_unix += index;
    const response = await worker.fetch(request(body), env);
    assert.equal(response.status, 200);
  }
  assert.equal(DB.rows.filter(row => row.status === "accepted").length, 10);
});

test("a single outlying repetition is rejected even though MAD cannot see it", () => {
  const result = validResult();
  // At three samples one deviation from the median is always zero, so MAD
  // collapses to the smaller of the other two and this reports the same
  // variation as a perfectly clean run. Only the spread reveals it.
  for (const workload of result.workloads.filter(row => row.n_prompt > 0 && row.n_gen === 256)) {
    const seconds = [10, 10.01, 100];
    workload.samples_ns = seconds.map(value => value * 1e9);
    workload.samples_ts = seconds.map(value => (workload.n_prompt + workload.n_gen) / value);
    workload.avg_ns = workload.samples_ns.reduce((sum, value) => sum + value, 0) / 3;
    workload.avg_ts = workload.samples_ts.reduce((sum, value) => sum + value, 0) / 3;
  }
  result.scores.score = Math.round(calculateScores(result).score * 100) / 100;
  assert.deepEqual(validateResult(result), []);
  const clean = cleanResult(result);
  assert.ok(clean.scores.basket_cv_percent < 1);
  assert.ok(clean.scores.basket_range_percent > 100);
  assert.equal(clean.scores.stable, false);
  assert.equal(clean.comparable, false);
});

test("symmetric noise inside the limits still qualifies", () => {
  const result = validResult();
  const clean = cleanResult(result);
  assert.equal(clean.scores.stable, true);
  assert.ok(clean.scores.basket_range_percent <= 15);
});

test("physically impossible throughput is rejected outright", () => {
  // A diagnostic row alone cannot move the headline score, so this isolates the
  // physical ceiling from the score cap: 2,560 generated tokens/s is far beyond
  // what 4.4 GB of weight reads per token permits on any consumer memory bus.
  const diagnostic = validResult();
  const row = diagnostic.workloads.find(item => item.n_prompt === 0 && item.n_gen === 128);
  const seconds = 0.05;
  row.samples_ns = [seconds * 1e9, seconds * 1e9, seconds * 1e9];
  row.samples_ts = [128 / seconds, 128 / seconds, 128 / seconds];
  row.avg_ns = seconds * 1e9;
  row.avg_ts = 128 / seconds;
  assert.match(validateResult(diagnostic).join(" "), /physical limits/);

  // A basket claiming a thousandfold speedup exceeds the hard score cap and is
  // refused before any of that is reached.
  const everything = validResult();
  for (const workload of everything.workloads) {
    workload.samples_ns = workload.samples_ns.map(value => value / 1000);
    workload.samples_ts = workload.samples_ts.map(value => value * 1000);
    workload.avg_ns /= 1000;
    workload.avg_ts *= 1000;
  }
  everything.scores.score = 1_000_000;
  assert.notDeepEqual(validateResult(everything), []);
});

test("an implausible but internally consistent score is held for review", async () => {
  const env = {
    DB: new MemoryD1(),
    ID_HASH_KEY: "test-only-secret-with-enough-entropy",
    SUBMISSION_LIMITER: ALLOW_SUBMISSIONS,
    CRASH_LIMITER: ALLOW_SUBMISSIONS,
  };
  // between a plausible top-end part and the hard cap. prompt and generation
  // scale separately because one factor would blow the generation ceiling long
  // before the score reached the band - which is also how real hardware behaves.
  const body = validResult();
  for (const workload of body.workloads) {
    const promptShare = workload.n_prompt / MAX_PROMPT_TOKENS_PER_SECOND;
    const genShare = workload.n_gen / 420;
    const seconds = promptShare + genShare;
    workload.avg_ns = seconds * 1e9;
    workload.avg_ts = (workload.n_prompt + workload.n_gen) / seconds;
    workload.samples_ns = [0.99, 1, 1.01].map(scale => workload.avg_ns * scale);
    workload.samples_ts = [0.99, 1, 1.01].map(scale => workload.avg_ts / scale);
  }
  body.scores.score = Math.round(calculateScores(body).score * 100) / 100;
  assert.deepEqual(validateResult(body), [], "must clear every per-row ceiling");
  assert.ok(body.scores.score > REVIEW_SCORE_THRESHOLD && body.scores.score < MAX_SCORE,
    `expected a score inside the review band, got ${body.scores.score}`);
  const response = await worker.fetch(request(body), env);
  assert.equal((await response.json()).status, "review");
  const get = await worker.fetch(new Request("https://example.test/results"), env);
  assert.equal((await get.json()).count, 0);
});

test("effective settings must be real numbers, not coercible values", () => {
  for (const mutate of [
    value => { value.workloads[0].flash_attn = false; },
    value => { value.workloads[0].n_cpu_moe = []; },
    value => { value.workloads[0].n_depth = false; },
    value => { value.workloads[0].n_batch = "512"; },
  ]) {
    const result = validResult();
    mutate(result);
    assert.notDeepEqual(validateResult(result), []);
  }
});

test("crash reports from unrecognised runner versions are refused", async () => {
  const DB = new MemoryD1();
  const env = {
    DB,
    ID_HASH_KEY: "test-only-secret-with-enough-entropy",
    SUBMISSION_LIMITER: ALLOW_SUBMISSIONS,
    CRASH_LIMITER: ALLOW_SUBMISSIONS,
  };
  const rejected = await worker.fetch(request({
    type: "crash", stage: "benchmark", os: "linux", version: "totally-made-up",
    stderr: "test failure",
  }), env);
  assert.equal(rejected.status, 400);
  assert.equal(DB.crashes.size, 0);
});

test("distinct hardware claims are required to occupy distinct leaderboard slots", async () => {
  const env = {
    DB: new MemoryD1(),
    ID_HASH_KEY: "test-only-secret-with-enough-entropy",
    SUBMISSION_LIMITER: ALLOW_SUBMISSIONS,
    CRASH_LIMITER: ALLOW_SUBMISSIONS,
  };
  const first = validResult();
  const second = validResult();
  second.machine_id = "nb-fedcba0987654321fedcba0987654321";
  const sameHardware = await Promise.all([first, second].map(async body =>
    (await (await worker.fetch(request(body), env)).json()).id));
  assert.notEqual(sameHardware[0], sameHardware[1], "private id still separates machines");

  const renamed = validResult();
  renamed.hardware.gpu = "A completely different GPU";
  const renamedId = (await (await worker.fetch(request(renamed), env)).json()).id;
  assert.notEqual(renamedId, sameHardware[0], "claimed hardware participates in identity");
});

test("every packaged backend is accepted and must match the engine's own report", () => {
  for (const [backend, reported] of [
    ["cuda", "CUDA"], ["rocm", "ROCm"], ["sycl", "SYCL"],
    ["vulkan", "Vulkan"], ["metal", "MTL,BLAS"], ["cpu", "CPU"],
  ]) {
    const result = validResult();
    result.backend = backend;
    result.track = backend === "cpu" ? "cpu" : "gpu";
    for (const workload of result.workloads) {
      workload.backends = reported;
      if (backend === "cpu") workload.n_gpu_layers = 0;
    }
    if (backend === "cpu") result.execution.gpu_layers = 0;
    assert.deepEqual(validateResult(result), [], `${backend} should validate`);
  }

  // A package that silently ran on something else must not be publishable as
  // that backend.
  const mismatched = validResult();
  mismatched.backend = "rocm";
  for (const workload of mismatched.workloads) workload.backends = "Vulkan";
  assert.match(validateResult(mismatched).join(" "), /Backend mismatch/);

  const unknown = validResult();
  unknown.backend = "opencl";
  assert.match(validateResult(unknown).join(" "), /Invalid backend/);
});

test("flash attention may be on or off, but must be consistent across the run", () => {
  // Qualified per machine like the backend, since it computes equivalent
  // attention and only changes the execution path.
  for (const state of [0, 1]) {
    const result = validResult();
    for (const workload of result.workloads) workload.flash_attn = state;
    result.execution.flash_attention = state === 1;
    assert.deepEqual(validateResult(result), [], `flash_attn ${state} should validate`);
    assert.equal(cleanResult(result).workloads[0].flash_attn, state);
  }
  const mixed = validResult();
  mixed.workloads[0].flash_attn = 1;
  assert.match(validateResult(mixed).join(" "), /same flash-attention setting/);
});

test("scheduled retention removes private crash reports after ninety days", async () => {
  const DB = new MemoryD1();
  DB.crashes.set("old", {
    id: "old",
    submittedAt: new Date(Date.now() - 91 * 24 * 60 * 60 * 1000).toISOString(),
    payload: "{}",
  });
  DB.crashes.set("new", { id: "new", submittedAt: new Date().toISOString(), payload: "{}" });
  await worker.scheduled({}, { DB });
  assert.deepEqual([...DB.crashes.keys()], ["new"]);
});
