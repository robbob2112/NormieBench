(() => {
"use strict";
const nb = (id) => document.getElementById("nb-" + id);
if (!nb("suite")) return;
let approved = null;
async function request(data) {
  const response = await fetch("/llama/benchmark-control/api", {
    method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(data)
  });
  const result = await response.json();
  if (!response.ok || !result.ok) throw new Error(result.error || "HAL request failed");
  return result;
}
function setStatus(message) { nb("status").textContent = message; }
function invalidate() {
  approved = null;
  nb("run").disabled = true;
  nb("plan").hidden = true;
}
function updateQueueGpus(gpus) {
  const legacy = document.getElementById("gpu");
  if (!legacy) return;
  const discovered = new Map(gpus.map(gpu => [gpu.id, gpu]));
  for (const [value, pci] of [["b65", "0000:04:00.0"], ["b65-1", "0000:09:00.0"]]) {
    const option = Array.from(legacy.options).find(item => item.value === value);
    const found = discovered.get(pci);
    if (option && found) option.text = [found.model, found.id].join(" · ");
    if (option) option.disabled = !found;
  }
}
async function refresh() {
  try {
    const state = await request({op: "normiebench-state"});
    const model = nb("model").value;
    const selected = new Set(Array.from(nb("gpu").selectedOptions, item => item.value));
    nb("model").replaceChildren(...state.models.map(name => new Option(name, name)));
    if (state.models.includes(model)) nb("model").value = model;
    nb("gpu").replaceChildren(...state.gpus.map(gpu => {
      const option = new Option([gpu.model, gpu.id, gpu.engine_id || "unsupported by this engine"].filter(Boolean).join(" · "),
                                gpu.id, false, selected.has(gpu.id));
      option.disabled = !gpu.engine_id;
      return option;
    }));
    updateQueueGpus(state.gpus);
    nb("reports").replaceChildren(...state.reports.map(name => {
      const li = document.createElement("li"), button = document.createElement("button");
      button.type = "button";
      button.textContent = "Download " + name;
      button.onclick = async () => {
        try {
          const result = await request({op: "normiebench-report", name});
          const url = URL.createObjectURL(new Blob([JSON.stringify(result.report, null, 2) + "\n"], {type:"application/json"}));
          const anchor = document.createElement("a");
          anchor.href = url; anchor.download = name; anchor.click();
          setTimeout(() => URL.revokeObjectURL(url), 1000);
        } catch (error) { setStatus(error.message); }
      };
      li.append(button);
      return li;
    }));
    if (state.active) setStatus("A local run is active.");
    else if (!state.reports.length) setStatus("No saved reports yet.");
    else setStatus("Saved reports are ready to review.");
  } catch (error) { setStatus(error.message); }
}
nb("suite").onchange = () => {
  const active = nb("suite").value === "normiebench";
  const queueForm = document.getElementById("createButton")?.closest("section");
  if (queueForm) queueForm.hidden = nb("suite").value !== "queue";
  nb("controls").hidden = !active;
  nb("reports-panel").hidden = !active;
  nb("standard").hidden = nb("suite").value !== "standardized";
  if (active) refresh();
};
for (const id of ["model","gpu","mode","split","flags"]) nb(id).addEventListener("change", invalidate);
nb("refresh").onclick = refresh;
nb("preview").onclick = async () => {
  invalidate();
  const selection = {model: nb("model").value, split: nb("split").value.trim(), split_mode: nb("mode").value,
    gpus: Array.from(nb("gpu").selectedOptions, item => item.value),
    flags: nb("flags").value.split("\n").map(flag => flag.trim()).filter(Boolean)};
  try {
    const result = await request({...selection, op:"normiebench-preview"});
    approved = {...selection, fingerprint:result.fingerprint};
    nb("plan").textContent = JSON.stringify(result.plan, null, 2);
    nb("plan").hidden = false;
    nb("run").disabled = false;
    setStatus("Review the plan before starting.");
  } catch (error) { setStatus(error.message); }
};
nb("run").onclick = async () => {
  if (!approved) return;
  const plan = approved;
  invalidate();
  try {
    const result = await request({...plan, op:"normiebench-run"});
    setStatus(result.message);
  } catch (error) { setStatus(error.message); }
};
if (location.hash === "#normiebench") nb("suite").value = "normiebench";
nb("suite").onchange();
if (nb("suite").value !== "normiebench") {
  request({op:"normiebench-gpus"}).then(result => updateQueueGpus(result.gpus))
    .catch(error => setStatus(error.message));
}
})();
