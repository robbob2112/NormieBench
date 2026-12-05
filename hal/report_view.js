(() => {
"use strict";

const note = document.getElementById("normiebench-report-note");
const files = document.getElementById("normiebench-report-files");
if (!note || !files || location.pathname !== "/llama/benchmark-results") return;

const panel = document.createElement("article");
panel.hidden = true;
panel.tabIndex = -1;
files.after(panel);
const unavailable = "Unavailable in this report";
const number = (value, places = 2) => Number.isFinite(value) ? value.toLocaleString(undefined, {
  maximumFractionDigits: places,
}) : null;
const measured = (value, unit) => number(value) === null ? null : number(value) + " " + unit;

function node(tag, text) {
  const element = document.createElement(tag);
  if (text !== undefined) element.textContent = text;
  return element;
}

function section(title, values) {
  const area = node("section");
  const list = node("dl");
  for (const [label, value] of values) list.append(node("dt", label), node("dd", value ?? unavailable));
  area.append(node("h3", title), list);
  return area;
}

function download(name, bytes) {
  const address = URL.createObjectURL(new Blob([bytes], {type:"application/json"}));
  const anchor = node("a");
  anchor.href = address;
  anchor.download = name;
  anchor.click();
  setTimeout(() => URL.revokeObjectURL(address), 1000);
}

function button(label, action) {
  const element = node("button", label);
  element.type = "button";
  element.onclick = action;
  return element;
}

function render(name, report, preview) {
  const plan = report.plan ?? {};
  const hw = report.hardware ?? {};
  const score = report.scores;
  const run = report.workloads?.[0] ?? {};
  const generation = report.workloads?.find(row => row.n_prompt === 0 && row.n_gen === 128) ?? {};
  const model = report.model ?? generation.model_type ?? plan.model_files?.[0]?.filename;
  const devices = plan.requested_devices ?? report.results?.map(row => row.device ?? "CPU") ?? [];
  const backend = devices[0]?.match(/^[A-Za-z]+/)?.[0] ?? "CPU";
  panel.replaceChildren(node("h2", report.suite ?? plan.suite ?? report.runner),
    node("p", [model, devices.join(" / "), report.status].filter(Boolean).join(" · ")));
  if (score) {
    const pp = score.prompt_tokens_per_second;
    const tg = score.generation_tokens_per_second;
    const firstToken = pp > 0 && tg > 0 ? [512,2048,4096].map(tokens => number(tokens/pp+1/tg)).join(" / ")+" s" : null;
    const denseReference = plan.model_files?.[0]?.sha256 ===
      "dfce12e3862a5283ccfb88221b48480e58745165de856439950d0f22590580db";
    panel.append(section("Performance", [
      ["Standard workload score", number(score.score)],
      ["Prompt processing · pp2048", measured(pp, "t/s")],
      ["Token generation · tg128", measured(tg, "t/s")],
      ...(score.scenarios ?? []).map(row => [row.name+" · "+row.prompt_tokens+" in / "+row.generated_tokens+" out",
        measured(row.measured_seconds, "s")]),
      ["Time to first token estimate · 512 / 2048 / 4096 tokens", firstToken],
      ["Maximum row variation", measured(score.max_row_cv_percent, "%")],
      ["Estimated model-weight bandwidth", denseReference && generation.model_size > 0 && tg > 0 ?
        measured(generation.model_size*tg/1e9, "GB/s") : null],
    ]));
    const resident = Object.entries(report.gpu_activity_by_pci ?? {})
      .filter(([,device]) => device.peak_resident_vram_kib >= 1024 * 1024)
      .map(([pci,device]) => pci+" · "+measured(device.peak_resident_vram_kib / 1048576,"GiB"));
    panel.append(section("What this run demonstrated", [
      ["Model actually tested", model],
      ["Model tensor size", generation.model_size > 0 ? measured(generation.model_size / 1073741824,"GiB") : null],
      ["Measured generation", measured(tg,"t/s")],
      ["Peak resident VRAM observed per active GPU", resident.join(", ") || null],
    ]));
  } else if (report.failure) {
    panel.append(section("Failure", [["Stage", report.failure.stage], ["Error type", report.failure.type],
      ["Local diagnostics", report.local_error]]));
  } else if (report.results) {
    panel.append(section("Coding benchmark results", report.results.map(row => [
      row.device ?? "CPU", row.smoke ? "Smoke test" + (row.grader_passed === undefined ? "" : " · grader evaluated one answer") :
      row.passed+" / "+row.tasks+" passed · "+measured(row.pass_at_1,"% pass@1"),
    ])));
  }
  panel.append(section("Hardware", [
    ["Tested device", devices.join(", ") || (plan.suite === "NormieBench" ? "CPU" : null)],
    ["Engine-reported GPU", run.gpu_info || null],
    ["CPU", hw.cpu], ["Logical CPU count", hw.logical_cpus],
    ["System memory", hw.memory_kib ? measured(hw.memory_kib / 1048576,"GiB") : null],
    ["Operating system", hw.os], ["Kernel", hw.kernel], ["Architecture", hw.arch],
  ]));
  panel.append(section("Benchmark record and telemetry", [
    ["Date tested", report.started_at],
    ["Backend", backend], ["Engine backends reported", run.backends || null],
    ["Execution", plan.split ? (run.split_mode ?? "split")+" · "+plan.split : devices.length===1 ? "Single device" : null],
    ["Suite profile or dataset", plan.profile ?? report.dataset_version],
    ["Runner", report.runner],
    ["llama.cpp build", run.build_number !== undefined ? run.build_number+" · "+run.build_commit : null],
    ["Effective settings", run.n_threads ? run.n_threads+" threads · "+run.n_gpu_layers+" GPU layers · "+
      run.n_batch+" batch / "+run.n_ubatch+" micro-batch · "+plan.repetitions+" repetitions · flash "+
      (run.flash_attn ? "on" : "off") : null],
    ["Score stability", score ? (score.stable ? "Stable" : "Unstable")+" · "+
      measured(score.basket_cv_percent,"% variation")+" · "+measured(score.basket_range_percent,"% spread") : null],
    ["Publication", "Local report"],
  ]));
  panel.append(button("Download local report JSON", () => download(name, JSON.stringify(report,null,2)+"\n")));
  if (preview) {
    const review = node("details");
    review.append(node("summary","Review the exact optional submission payload"),
      node("p","These bytes are for the Python report receiver. The public leaderboard requires a separately qualified run."),
      node("p","SHA-256 "+preview.sha256),node("pre", preview.body),
      button("Download exact payload", () => download(name.replace(/\.json$/, "-payload.json"),preview.body)));
    panel.append(review);
  }
  panel.hidden = false;
  panel.focus();
}

async function broker(data) {
  const response = await fetch("/llama/benchmark-control/api", {
    method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(data),
  });
  const result = await response.json();
  if (!response.ok || !result.ok) throw new Error(result.error || "Report request failed");
  return result;
}

async function openReport(name) {
  try {
    const result = await broker({op:"normiebench-report", name});
    render(name, result.report, result.review);
    history.replaceState(null, "", "#"+name);
  } catch (error) {
    note.textContent = error.message;
  }
}

async function refreshReports() {
  try {
    const state = await broker({op:"normiebench-state"});
    note.textContent = state.reports.length ? "Open a saved report to review its measurements and optional submission payload."
      : "No local reports have been saved yet.";
    files.replaceChildren(...state.reports.map(name => {
      const item = node("li");
      item.append(button(name, () => openReport(name)));
      return item;
    }));
    const name = location.hash.slice(1);
    if (state.reports.includes(name)) await openReport(name);
  } catch (error) {
    note.textContent = error.message;
  }
}

refreshReports();
})();
