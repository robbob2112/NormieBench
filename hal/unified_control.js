(() => {
"use strict";
const by = id => document.getElementById(id);
const suite = by("suite");
if (!suite || !by("normie-extra")) return;
const originalConfigure = configure;
const originalSubmit = by("create").onsubmit;
const known = [
  ["humaneval", "HumanEval+ v0.1.10", "164 tasks"],
  ["mbpp", "MBPP+ v0.2.0", "378 tasks"],
  ["bigcodebench", "BigCodeBench Instruct v0.1.4", "Instruct split"],
  ["livecodebench", "LiveCodeBench release_v6", "1,055 code-generation tasks"]
];
const standard = new Map(known.map(item => [item[0], item]));
for (const [key,label] of known) suite.add(new Option(label, key));
suite.add(new Option("NormieBench · five workloads", "normiebench"));
const backend = by("backend");
backend.add(new Option("CPU", "cpu"));
const gpu = by("gpu");
const model = by("model");
const form = by("create");
const knobs = ["threads","batch","microbatch","flash","kv","sycl_graph","sycl_xmx"];
const pci = {"b65":"0000:04:00.0", "b65-1":"0000:09:00.0"};
const gpuAddress = value => pci[value] || (value?.startsWith("normie-pci:") ? value.slice(11) : null);
const gpuOption = address => Object.keys(pci).find(key=>pci[key]===address) || "normie-pci:"+address;
const extra = by("normie-extra");
const hiddenFields = ["duration","minutes","parallel","placement","schedule","cooldown","rearPercent"];
let catalog = null;
let requestFingerprint = null;
let previewModel = null;

async function request(data) {
  const response = await fetch("/llama/benchmark-control/api", {
    method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(data)
  });
  const result = await response.json();
  if (!response.ok || !result.ok) throw new Error(result.error || "Benchmark request failed");
  return result;
}
function describe(message) { by("normie-status").textContent = message; }
function clearPlan() {
  requestFingerprint = null;
  by("normie-plan").hidden = true;
  by("normie-run").disabled = true;
}
function currentTuning() {
  return Object.fromEntries(knobs.flatMap(key => {
    const value = by("normie-knob-"+key).value;
    return value ? [[key, value]] : [];
  }));
}
function applyTuning(selection) {
  for (const key of knobs) by("normie-knob-"+key).value = String(selection[key] ?? "");
}
function preferences() {
  const tune = currentTuning();
  const flags = [["threads","-t"],["batch","-b"],["microbatch","-ub"],["flash","-fa"]]
    .filter(([key]) => tune[key]).map(([key, flag]) => flag+"="+tune[key]);
  if (tune.kv) flags.push("-ctk="+tune.kv,"-ctv="+tune.kv);
  for (const [key,name] of [["sycl_graph","GGML_SYCL_ENABLE_GRAPH"],["sycl_xmx","GGML_SYCL_ENABLE_XMX"]]) {
    if (tune[key]) flags.push(name+"="+(tune[key]==="on"?"1":"0"));
  }
  flags.push(...by("normie-flags").value.split(/\r?\n/).map(row=>row.trim()).filter(Boolean));
  return flags;
}
function selection() {
  const value = gpu.value;
  const address=gpuAddress(value);
  const selected = value==="both"||value==="compare" ? Object.values(pci) : (address ? [address] : []);
  return {
    model:model.value, backend:backend.value, gpus:selected, compare:value==="compare",
    split:value==="both"?by("normie-split").value.trim():"",
    split_mode:by("normie-mode").value, flags:preferences()
  };
}
function refreshModels() {
  for (const name of Object.keys(catalog?.model_files || {})) {
    if (!Array.from(model.options).some(option => option.value===name)) {
      const option = new Option(name,name);
      option.dataset.normieOnly="true";
      model.add(option);
    }
  }
  for (const option of model.options) option.disabled = suite.value==="normiebench" &&
    catalog && !Object.hasOwn(catalog.model_files,option.value);
  if (model.selectedOptions[0]?.disabled) model.value=Array.from(model.options).find(item=>!item.disabled)?.value || "";
}
function sharedChoices() {
  const normie = suite.value==="normiebench";
  const standardSuite = standard.get(suite.value);
  const special = normie || !!standardSuite;
  extra.hidden = !special;
  by("normie-fields").hidden = !normie;
  by("normie-standard").hidden = !standardSuite;
  by("normie-json-row").hidden = !normie;
  by("normie-run").hidden = !normie;
  for (const id of hiddenFields) {
    const control = by(id);
    const label = control.closest("label");
    if (label) label.hidden = special;
    if (special) control.disabled = true;
    else if (id !== "minutes") control.disabled = false;
  }
  const advanced=by("advanced").closest("details");
  if (advanced) advanced.hidden=special;
  if (!special) {
    for (const option of Array.from(model.options)) if (option.dataset.normieOnly) option.remove();
    for (const option of Array.from(gpu.options)) if (option.dataset.normieOnly) option.remove();
    for (const option of gpu.options) option.disabled=false;
    for (const option of backend.options) option.disabled=option.value==="cpu";
    for (const row of model.options) row.disabled=false;
    if (backend.value==="cpu") backend.value="vulkan";
    by("createButton").textContent="Queue test";
    originalConfigure();
    return;
  }
  gpu.disabled=false;backend.disabled=false;suite.disabled=false;
  const discovered = new Map((catalog?.gpus ?? []).map(device=>[device.id,device]));
  for (const device of discovered.values()) {
    const value=gpuOption(device.id);
    if(normie && !Array.from(gpu.options).some(option=>option.value===value) &&
       Object.keys(device.engine_ids||{}).length) {
      const option=new Option(device.display_name||device.model,value);
      option.dataset.normieOnly="true";
      gpu.add(option);
    }
  }
  const listed = Array.from(gpu.options);
  for (const option of listed) {
    const address=gpuAddress(option.value);
    const device=discovered.get(address);
    if (address) {
      option.disabled=!device || !Object.keys(device.engine_ids||{}).length;
      if (device) option.text=[device.display_name||device.model,device.id].join(" · ");
    } else if (option.value==="cpu") option.disabled=!normie;
    else option.disabled=Object.values(pci).some(address=>!Object.keys(discovered.get(address)?.engine_ids||{}).length);
  }
  if (!gpu.value || gpu.selectedOptions[0]?.disabled) gpu.value=listed.find(option=>!option.disabled)?.value||"";
  for (const option of backend.options) {
    const addresses = gpu.value==="both"||gpu.value==="compare" ? Object.values(pci) : [gpuAddress(gpu.value)];
    option.disabled=option.value==="littlebit" || (gpu.value==="cpu" ? option.value!=="cpu" :
      !((catalog?.backends ?? ["sycl"]).includes(option.value) && addresses.every(address =>
        !!discovered.get(address)?.engine_ids?.[option.value])));
  }
  if (!backend.value || backend.selectedOptions[0]?.disabled) {
    backend.value=Array.from(backend.options).find(option=>!option.disabled)?.value||"";
  }
  by("normie-split-row").hidden=gpu.value!=="both";
  by("normie-split").disabled=gpu.value!=="both";
  by("normie-mode").disabled=gpu.value!=="both";
  for (const key of ["sycl_graph","sycl_xmx"]) {
    const input=by("normie-knob-"+key);
    input.disabled=backend.value!=="sycl";
    if(input.disabled) input.value="";
    input.closest("label").hidden=input.disabled;
  }
  refreshModels();
  by("createButton").textContent=normie?"Preview NormieBench run":"View suite details";
  by("createButton").disabled=normie && (!catalog || !model.value || !gpu.value || !backend.value);
  if (standardSuite) {
    by("normie-standard").textContent=standardSuite[1]+" · "+standardSuite[2]+
      ". HAL’s archived results are available below. Interactive execution requires a verified local evaluator.";
    by("createButton").disabled=false;
  }
}
configure=sharedChoices;
for (const id of ["model","gpu","backend","suite","placement"]) by(id).onchange=()=>{
  clearPlan();
  sharedChoices();
};
form.addEventListener("input",clearPlan);
form.onsubmit = async event => {
  if (suite.value!=="normiebench" && !standard.has(suite.value)) return originalSubmit(event);
  event.preventDefault();
  if (standard.has(suite.value)) {
    location.assign("http://10.10.0.202/standardized-benchmarks");
    return;
  }
  clearPlan();
  try {
    const data=selection();
    const preview=await request({...data,op:"normiebench-preview"});
    requestFingerprint=preview.fingerprint;
    previewModel=data;
    by("normie-plan").textContent=JSON.stringify(preview.plans || preview.plan,null,2);
    by("normie-plan").hidden=false;
    by("normie-run").disabled=false;
    describe("Review the exact workload and command. Results will stay on HAL.");
  } catch(error) { describe(error.message); }
};
by("normie-run").onclick=async()=>{
  if (!requestFingerprint || !previewModel) return;
  try {
    const response=await request({...previewModel,op:"normiebench-run",fingerprint:requestFingerprint});
    clearPlan();
    describe(response.message);
  } catch(error) { describe(error.message); }
};
by("normie-json").onchange=async()=>{
  try {
    const file=by("normie-json").files[0];
    if (!file || file.size>500000) throw new Error("Choose a NormieBench JSON report under 500 KB");
    const data=JSON.parse(await file.text());
    const plan=data.plan||data;
    if (plan.suite!=="NormieBench" || !Array.isArray(plan.requested_devices) || !Array.isArray(plan.model_files))
      throw new Error("This file does not contain a NormieBench run plan");
    suite.value="normiebench";
    const weight=plan.model_files[0]?.filename;
    const modelMatch=Object.entries(catalog?.model_files||{}).find(([,name])=>name===weight);
    if (modelMatch && Array.from(model.options).some(option=>option.value===modelMatch[0])) model.value=modelMatch[0];
    const devices=plan.requested_devices;
    const ids=devices.map(device=>(catalog?.gpus||[]).find(item=>Object.values(item.engine_ids||{}).includes(device)||item.engine_id===device)?.id);
    if(devices.length && ids.some(id=>!id)) throw new Error("A GPU in that report is unavailable on HAL");
    gpu.value=devices.length===2?"both":devices.length===0?"cpu":gpuOption(ids[0]);
    backend.value=devices[0]?.startsWith("Vulkan")?"vulkan":devices.length?"sycl":"cpu";
    by("normie-split").value=typeof plan.split==="string"?plan.split:"";
    const args=Array.isArray(plan.measured_command)?plan.measured_command:[];
    const splitIndex=args.indexOf("-sm");
    by("normie-mode").value=splitIndex>=0?args[splitIndex+1]:"layer";
    applyTuning({});
    by("normie-flags").value=Array.isArray(plan.custom_flags)?plan.custom_flags.filter(item=>typeof item==="string").slice(0,12).join("\n"):"";
    clearPlan();
    sharedChoices();
    describe(modelMatch?"Settings restored. Preview a fresh run before starting.":"Settings restored. Select an installed model before previewing.");
    if(!modelMatch) model.selectedIndex=-1;
  } catch(error) {describe(error.message);}
  finally {by("normie-json").value="";}
};
request({op:"normiebench-state"}).then(value=>{
  catalog=value;
  if(location.hash==="#normiebench") suite.value="normiebench";
  sharedChoices();
}).catch(error=>describe(error.message));
})();
