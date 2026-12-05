import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFile, stat } from "node:fs/promises";
import test from "node:test";

const root = new URL("../", import.meta.url);
const text = path => readFile(new URL(path, root), "utf8");

test("public pages contain valid inline JavaScript and a matching CSP hash", async () => {
  const [html, headers] = await Promise.all([text("index.html"), text("_headers")]);
  const script = html.match(/<script>([\s\S]*?)<\/script>/)?.[1];
  assert.ok(script, "index.html must contain its leaderboard script");
  assert.doesNotThrow(() => new Function(script));
  const hash = createHash("sha256").update(script, "utf8").digest("base64");
  assert.match(headers, new RegExp(`script-src[^\\n]*'sha256-${hash.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}'`));
  for (const header of [
    "Strict-Transport-Security",
    "X-Content-Type-Options",
    "Referrer-Policy",
    "Permissions-Policy",
    "Content-Security-Policy",
  ]) {
    assert.ok(headers.includes(header), `missing ${header}`);
  }
});

test("bootstrap scripts are served as text, not as a binary download", async () => {
  const headers = await text("_headers");
  // octet-stream makes ps 5.1 hand iex a byte[] instead of the script
  const rules = new Map();
  let current = null;
  for (const line of headers.split("\n")) {
    if (/^\S/.test(line) && !line.startsWith("#")) current = line.trim();
    else if (current && /^\s+\S/.test(line) && !line.trim().startsWith("#")) {
      const [name, ...rest] = line.trim().split(":");
      rules.set(`${current} ${name.toLowerCase()}`, rest.join(":").trim());
    }
  }
  for (const script of ["/run.ps1", "/run.sh"]) {
    const type = rules.get(`${script} content-type`);
    assert.ok(type, `${script} must declare an explicit Content-Type`);
    assert.match(type, /^text\/plain\b/, `${script} must be served as text/plain`);
  }
});

test("one-command URLs and release versions stay aligned", async () => {
  const files = await Promise.all([
    text("index.html"),
    text("about.html"),
    text("README.md"),
    text("run.ps1"),
    text("run.sh"),
  ]);
  assert.ok(files.every(value => !value.includes("normiebench.pages.dev")));
  assert.ok(files.every(value => !value.includes("github.com/brando69")));

  const [cargo, pipeline, powershell, shell, worker] = await Promise.all([
    text("runner/Cargo.toml"),
    text(".gitlab-ci.yml"),
    text("run.ps1"),
    text("run.sh"),
    text("worker.js"),
  ]);
  const versions = [
    cargo.match(/^version = "([^"]+)"/m)?.[1],
    pipeline.match(/RUNNER_VERSION: "([^"]+)"/)?.[1],
    powershell.match(/\$version = "([^"]+)"/)?.[1],
    shell.match(/^version="([^"]+)"/m)?.[1],
    worker.match(/const API_VERSION = "([^"]+)"/)?.[1],
  ];
  assert.ok(versions.every(Boolean));
  assert.equal(new Set(versions).size, 1, `release version mismatch: ${versions.join(", ")}`);
});

test("v6 stays immutable while v6 and v7 share the leaderboard", async () => {
  const [runner, previous, current, worker] = await Promise.all([
    text("runner/src/main.rs"),
    text("runner/profiles/universal-v6.json"),
    text("runner/profiles/universal-v7.json"),
    text("worker.js"),
  ]);
  const previousProfile = JSON.parse(previous);
  const currentProfile = JSON.parse(current);
  assert.equal(previousProfile.profile_id, "nb-qwen25-7b-q4km-b10173-standard-v6");
  assert.equal(currentProfile.profile_id, "nb-qwen25-7b-q4km-b10173-standard-v7");
  assert.equal(currentProfile.supersedes, previousProfile.profile_id);
  assert.ok([runner, worker].every(value => value.includes(currentProfile.profile_id)));
  assert.ok(worker.includes(previousProfile.profile_id));
  assert.ok(![runner, worker].some(value => value.includes("weighted geometric")));
  const profileRows = currentProfile.workloads
    .map(row => `${row.prompt_tokens},${row.generated_tokens}`);
  for (const fixedRow of ["512,256", "2048,256", "4096,256"]) {
    assert.ok(runner.includes(fixedRow), `runner missing ${fixedRow}`);
    assert.ok(profileRows.includes(fixedRow), `profile missing ${fixedRow}`);
  }
});

test("oversized Intel macOS engines use an immutable external redirect", async () => {
  const redirects = await text("_redirects");
  assert.match(
    redirects,
    /^\/downloads\/engines\/\* https:\/\/gitlab\.com\/brando69\/normiebench\/-\/raw\/[0-9a-f]{40}\/engine-assets\/:splat 302\s*$/,
  );
  assert.ok(!redirects.includes("/raw/main/"));
});

test("bundled engine archives match their published SHA-256 sidecars", async () => {
  for (const filename of [
    "normiebench-llama-b10173-macos12-x64-r1.tar.gz",
    "normiebench-llama-b10173-macos12-x64-vulkan-r1.tar.gz",
  ]) {
    const [archive, sidecar] = await Promise.all([
      readFile(new URL(`engine-assets/${filename}`, root)),
      text(`engine-assets/${filename}.sha256`),
    ]);
    const expected = sidecar.trim().split(/\s+/)[0];
    assert.match(expected, /^[a-f0-9]{64}$/);
    assert.equal(createHash("sha256").update(archive).digest("hex"), expected);
  }
});

test("self-hosted font and its license are shipped", async () => {
  const [font, license] = await Promise.all([
    stat(new URL("assets/jetbrains-mono-latin.woff2", root)),
    text("assets/OFL.txt"),
  ]);
  assert.ok(font.size > 10_000);
  assert.match(license, /SIL OPEN FONT LICENSE/i);
});

// nothing type-checks the inline script. a bad identifier in the panel
// builder throws during innerHTML and silently kills every row's click, so
// run the real script against a stub dom.
test("the leaderboard script renders a full result panel without throwing", async () => {
  const html = await text("index.html");
  const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];

  const result = {
    id: "nb-fixture0000000000000001", schema_version: 6, comparable: true,
    source: "community", track: "gpu", backend: "metal", os: "macOS", arch: "aarch64",
    benchmark_version: "7.0.0-alpha.1", benchmark_profile: "nb-qwen25-7b-q4km-b10173-standard-v7",
    gpu_index: 0, created_at_unix: 1785542400,
    ram_gb: 16, cpu: "Apple M4", gpu: "Apple M4", submitted_at: "2026-08-01T00:00:00Z",
    scores: {
      score: 2058.42, prompt_tokens_per_second: 220.01, generation_tokens_per_second: 22.24,
      basket_seconds: 69.65, basket_cv_percent: 0.15, basket_range_percent: 0.25,
      max_row_cv_percent: 0.24, stable: true,
      scenarios: [
        { name: "chat", measured_seconds: 14.1 },
        { name: "general", measured_seconds: 22.4 },
        { name: "document", measured_seconds: 33.1 },
      ],
    },
    runs: { "qwen2.5-7b": {
      standardScore: 2058.42, promptTokensPerSecond: 220.01, generationTokensPerSecond: 22.24,
      scenarios: [
        { name: "chat", measured_seconds: 14.1 },
        { name: "general", measured_seconds: 22.4 },
        { name: "document", measured_seconds: 33.1 },
      ],
      n_threads: 10, n_gpu_layers: 99, n_batch: 512, repetitions: 3,
    } },
    execution: {
      mode: "single-device", device_count: 1, device_indices: [0],
      split_mode: "layer", tensor_split: "0.00", flash_attention: true,
      gpu_layers: 99, threads: 10,
    },
    hardware: {
      power_source: "ac", system_model: "Mac16,10", physical_cores: 10, logical_cores: 10,
      ram_bytes: 17179869184, gpu_memory_bytes: 12712935424, gpu_memory_unified: true,
      gpu_driver: "", os_version: "macOS 26.4", kernel_version: "",
    },
    software: {
      runner_version: "7.0.0-alpha.1", llama_cpp_tag: "b10173",
      build_commit: "e9fa0781f1c25fc4fe8c86be1edc6970661ad6f0",
      model_revision: "bb5d59e06d9551d752d08b292a50eb208b07ab1f",
    },
    timings: { warmup_ms: 9000, benchmark_ms: 295000, download_ms: 0, total_ms: 310000 },
    telemetry: {},
  };

  const captured = {};
  const makeNode = id => ({
    _id: id, hidden: false, textContent: "", value: "",
    dataset: { os: "linux", ready: "1" },
    classList: { add() {}, remove() {}, contains: () => false },
    set innerHTML(value) { captured[id] = value; },
    get innerHTML() { return captured[id] ?? ""; },
    setAttribute() {}, click() {}, scrollIntoView() {}, onclick: null, oninput: null,
    querySelector: () => null, querySelectorAll: () => [],
  });
  const nodes = new Map();
  const node = id => { if (!nodes.has(id)) nodes.set(id, makeNode(id)); return nodes.get(id); };

  const sandbox = {
    document: { querySelector: selector => node(selector), querySelectorAll: () => [] },
    location: { hash: `#${result.id}`, origin: "https://normiebench.com", pathname: "/" },
    history: { replaceState() {} },
    navigator: { userAgent: "Mac", clipboard: { writeText: async () => {} } },
    requestAnimationFrame() {}, setTimeout, clearTimeout, CSS: { escape: v => v },
    console,
    fetch: async () => ({ ok: true, json: async () => ({ results: [result], next_offset: null }) }),
  };
  const keys = Object.keys(sandbox);
  new Function(...keys, script)(...keys.map(k => sandbox[k]));
  await new Promise(resolve => setTimeout(resolve, 50));

  const rendered = captured["#results"] ?? "";
  assert.ok(rendered.includes("result-row"), "expected the leaderboard rows to render");
  assert.ok(rendered.includes("2058"), "expected the score in the row");
  // The permalink in location.hash must expand that row, which builds the panel.
  assert.ok(rendered.includes("detail-row show"), "permalink should expand its result");
  for (const marker of ["what this machine can run", "speclist", "time to first token",
    "unified memory", "14B at Q4_K_M", "date tested", "2026-08-01 00:00 UTC",
    "benchmark profile", "selected GPU", "native Apple Metal", "macOS 26.4"]) {
    assert.ok(rendered.includes(marker), `panel missing "${marker}"`);
  }
});
