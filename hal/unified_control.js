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
by("createButton").parentElement.after(by("normie-status"),by("normie-plan"));
const fanOverride = by("benchmark-fan-override");
const fanPercent = by("benchmark-fan-percent");
fanOverride.onchange = () => {
  fanPercent.disabled = !fanOverride.checked;
  if (fanOverride.checked) by("parallel").checked = false;
};

function fanTuning() {
  return fanOverride.checked ? {fan_percent:Number.parseInt(fanPercent.value,10)} : {};
}

const originalMutate = mutate;
mutate = details => originalMutate(details.op === "create" && fanOverride.checked ?
  {...details,...fanTuning(),parallel:false} : details);
const knobs = ["threads","batch","microbatch","flash","kv","gpu_layers","load_mode","sycl_graph","sycl_xmx"];
const evalKnobs = ["threads","batch","microbatch","flash","kv","context","temperature","seed","max_tokens"];
const numericChoices = {
  threads: [[1,2,4,6,8,12,16,20,24,32,48,64,96,128], 1, 128],
  batch: [[32,64,128,256,512,768,1024,1536,2048,4096], 1, 2048],
  microbatch: [[32,64,128,256,512,768,1024,1536,2048], 1, 1024],
  context: [[2048,4096,8192,12288,16384,24576,32768], 2048, 32768],
  temperature: [[0,0.1,0.2,0.4,0.6,0.7,0.8,1], 0, 1],
  seed: [[0,1,42,123,1234,12345], 0, 2147483647],
  max_tokens: [[128,256,512,1024,2048,4096,8192,16384], 1, 16384],
  gpu_layers: [[1,8,16,24,32,48,64,99], 1, 65536],
};
const pci = {"b65":"0000:04:00.0", "b65-1":"0000:09:00.0"};
const gpuAddress = value => pci[value] || (value?.startsWith("normie-pci:") ? value.slice(11) : null);
const gpuOption = address => Object.keys(pci).find(key=>pci[key]===address) || "normie-pci:"+address;
const extra = by("normie-extra");
const hiddenFields = ["duration","minutes","parallel","rearPercent"];
let catalog = null;
let requestFingerprint = null;
let previewModel = null;
let previewKind = null;
let previewRevision = 0;
let busy = false;
const isEval = () => (catalog?.runnable_standard_suites||[]).includes(suite.value);
const savedDefaults = () => catalog?.model_defaults?.[JSON.stringify([suite.value,model.value,backend.value])];

function numericBounds(key, coding) {
  const [, minimum, maximum] = numericChoices[key];
  return [minimum, !coding && knobs.includes(key) ? 65536 : maximum];
}

function numericValue(key, raw, coding) {
  const [minimum, maximum] = numericBounds(key, coding);
  const value = Number(raw);
  return /^\d+(?:\.\d+)?$/.test(String(raw)) && value >= minimum && value <= maximum &&
    (key === "temperature" || Number.isInteger(value)) ? value : null;
}

function showTuningChoices(coding) {
  const saved = savedDefaults();
  const inherited = Object.fromEntries((saved?.flags ?? []).map(flag=>flag.split("=",2)));
  const map = {threads:"-t",batch:"-b",microbatch:"-ub",flash:"-fa",kv:"-ctk",gpu_layers:"-ngl",load_mode:"-lm",
    sycl_graph:"GGML_SYCL_ENABLE_GRAPH",sycl_xmx:"GGML_SYCL_ENABLE_XMX"};
  const overrides = coding ? saved?.tuning ?? {} : Object.fromEntries(Object.entries(map)
    .filter(([,flag])=>Object.hasOwn(inherited,flag))
    .map(([key,flag])=>[key,key.startsWith("sycl_") ? inherited[flag]==="1"?"on":"off" : inherited[flag]]));
  const defaults = {...(coding ? catalog?.coding_defaults : catalog?.normiebench_defaults), ...overrides};
  defaults.gpu_layers ??= backend.value==="cpu" ? 0 : 99;
  function label(key) {
    return defaults[key] === undefined ? "Backend default" : defaults[key]+" (default)";
  }
  for (const [key, [choices]] of Object.entries(numericChoices)) {
    const field = by("normie-knob-"+key);
    const current = numericValue(key, field.value, coding);
    const values = new Set(choices.filter(value => numericValue(key, value, coding) !== null));
    if (current !== null) values.add(current);
    field.replaceChildren(new Option(label(key), ""),
      ...Array.from(values).sort((a,b)=>a-b).map(value=>new Option(String(value),String(value))));
    if (current !== null) field.value = String(current);
  }
  for (const key of ["kv", "flash", "load_mode", "sycl_graph", "sycl_xmx"]) {
    const field = by("normie-knob-"+key);
    field.options[0].text = label(key);
  }
}

function showDefaultControls() {
  const saved = savedDefaults();
  by("normie-model-default-note").textContent = saved ? "Using saved defaults for this model, suite and backend."+
    ((saved.flags ?? []).length ? " Saved engine flags: "+saved.flags.join(", ")+".":"") :
    "Save current tuning as the default for this model, suite and backend.";
  by("normie-save-defaults").disabled = !catalog || !model.value || !backend.value;
  by("normie-reset-defaults").disabled = !saved;
}

function showDefaultsTable() {
  const table = by("normie-default-list");
  const rows = Object.entries(catalog?.model_defaults ?? {}).sort(([a],[b])=>a.localeCompare(b))
    .map(([key,settings])=>{
      const [suiteId, name, engine] = JSON.parse(key);
      const label = Array.from(suite.options).find(option=>option.value===suiteId)?.text ?? suiteId;
      const flags = settings.flags ?? Object.entries(settings.tuning ?? {}).map(([option,value])=>option+"="+value);
      const row = document.createElement("tr");
      for (const text of [name,label,engine,flags.join(", ")||"Suite defaults"]) {
        const cell = document.createElement("td");
        cell.textContent = text;
        row.append(cell);
      }
      return row;
    });
  table.tBodies[0].replaceChildren(...rows);
  table.hidden = !rows.length;
  by("normie-default-empty").hidden = !!rows.length;
}

function applyLegacyDefaults() {
  const stored = savedDefaults()?.tuning ?? {};
  for (const field of by("advanced").querySelectorAll("select")) {
    if (field.value === "" && Object.hasOwn(stored,field.name)) setTuning(field,stored[field.name]);
  }
}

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
  previewRevision += 1;
  requestFingerprint = null;
  previewModel = null;
  by("normie-plan").hidden = true;
  if (suite.value==="normiebench" || isEval()) updateQueueButton();
}
function updateQueueButton() {
  const button = by("createButton");
  button.textContent = requestFingerprint ? "Queue reviewed benchmark" : "Preview benchmark run";
  button.disabled = busy || !catalog || !model.value || !gpu.value || !backend.value;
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
  const flags = [["threads","-t"],["batch","-b"],["microbatch","-ub"],["flash","-fa"],
    ["gpu_layers","-ngl"],["load_mode","-lm"]]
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
  const data = {
    model:model.value, backend:backend.value, gpus:selected, compare:value==="compare",
    ...fanTuning(),
    placement:by("placement").value, cooldown_seconds: Number(by("cooldown").value)*60,
    not_before: by("placement").value!=="now" ? scheduled(by("schedule").value) : null,
    split:value==="both"?by("normie-split").value.trim():"",
    split_mode:by("normie-mode").value, flags:preferences()
  };
  if (isEval()) {
    const pairs=evalKnobs.flatMap(key=>{
      const value=by("normie-knob-"+key).value;
      return value ? [[key,Object.hasOwn(numericChoices,key)?Number(value):value]] : [];
    });
    return {...data,suite:suite.value,flags:[],tuning:Object.fromEntries(pairs)};
  }
  return data;
}
function refreshModels() {
  for (const name of Object.keys(catalog?.model_files || {})) {
    if (!Array.from(model.options).some(option => option.value===name)) {
      const option = new Option(name,name);
      option.dataset.normieOnly="true";
      model.add(option);
    }
  }
  for (const option of model.options) option.disabled = (suite.value==="normiebench" || isEval()) &&
    catalog && !Object.hasOwn(catalog.model_files,option.value);
  if (model.selectedOptions[0]?.disabled) model.value=Array.from(model.options).find(item=>!item.disabled)?.value || "";
}
function sharedChoices() {
  const normie = suite.value==="normiebench";
  const evalRun=isEval();
  const standardSuite = standard.get(suite.value);
  const special = normie || !!standardSuite;
  by("normie-status").hidden = !special;
  by("normie-default-controls").hidden = special && !normie && !evalRun;
  extra.hidden = !special;
  by("normie-fields").hidden = !normie && !evalRun;
  by("normie-eval-grid").hidden = !evalRun;
  by("normie-flag-row").hidden = !normie;
  by("normie-standard").hidden = !standardSuite;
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
    for (const field of by("advanced").querySelectorAll("select:not([multiple])")) {
      if (field.options[0].value === "") {
        const stored = savedDefaults()?.tuning?.[field.name];
        if (stored !== undefined) field.options[0].text = stored+" (default)";
      }
    }
    showDefaultControls();
    return;
  }
  gpu.disabled=false;backend.disabled=false;suite.disabled=false;
  by("placement").disabled=false;
  by("schedule").disabled=by("placement").value==="now";
  by("cooldown").disabled=gpu.value==="cpu";
  const discovered = new Map((catalog?.gpus ?? []).map(device=>[device.id,device]));
  for (const device of discovered.values()) {
    const value=gpuOption(device.id);
    if((normie||evalRun) && !Array.from(gpu.options).some(option=>option.value===value) &&
       (evalRun ? device.engine_ids?.sycl : Object.keys(device.engine_ids||{}).length)) {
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
      option.disabled=!device || (evalRun ? !device.engine_ids?.sycl : !Object.keys(device.engine_ids||{}).length);
      if (device) option.text=[device.display_name||device.model,device.id].join(" · ");
    } else if (option.value==="cpu") option.disabled=!normie&&!evalRun;
    else option.disabled=(evalRun&&option.value==="both")||
      Object.values(pci).some(address=>evalRun ? !discovered.get(address)?.engine_ids?.sycl :
        !Object.keys(discovered.get(address)?.engine_ids||{}).length);
  }
  if (!gpu.value || gpu.selectedOptions[0]?.disabled) gpu.value=listed.find(option=>!option.disabled)?.value||"";
  for (const option of backend.options) {
    const addresses = gpu.value==="both"||gpu.value==="compare" ? Object.values(pci) : [gpuAddress(gpu.value)];
    option.disabled=option.value==="littlebit" || (evalRun&&option.value==="vulkan") || (gpu.value==="cpu" ? option.value!=="cpu" :
      !((catalog?.backends ?? ["sycl"]).includes(option.value) && addresses.every(address =>
        !!discovered.get(address)?.engine_ids?.[option.value])));
  }
  if (!backend.value || backend.selectedOptions[0]?.disabled) {
    backend.value=Array.from(backend.options).find(option=>!option.disabled)?.value||"";
  }
  showTuningChoices(evalRun);
  for (const [key, hidden] of [["gpu_layers",!normie||backend.value==="cpu"],["load_mode",!normie]]) {
    const field = by("normie-knob-"+key);
    field.closest("label").hidden = hidden;
    field.disabled = hidden;
    if (hidden) field.value = "";
  }
  by("normie-split-row").hidden=gpu.value!=="both";
  by("normie-split").disabled=gpu.value!=="both";
  by("normie-mode").disabled=gpu.value!=="both";
  for (const key of ["sycl_graph","sycl_xmx"]) {
    const input=by("normie-knob-"+key);
    input.disabled=!normie||backend.value!=="sycl";
    if(input.disabled) input.value="";
    input.closest("label").hidden=input.disabled;
  }
  refreshModels();
  showDefaultControls();
  if (normie || evalRun) updateQueueButton();
  else by("createButton").textContent = "View suite details";
  if (standardSuite) {
    by("normie-standard").textContent=standardSuite[1]+" · "+standardSuite[2]+
      (evalRun?". Generated code is evaluated in an isolated local worker.":
        ". HAL’s archived results are available below. Interactive execution requires a verified local evaluator.");
    if (!evalRun) by("createButton").disabled=false;
  }
}
configure=sharedChoices;
for (const id of ["model","gpu","backend","suite","placement"]) by(id).onchange=()=>{
  if (["model","backend","suite"].includes(id)) clearTuningOverrides();
  clearPlan();
  sharedChoices();
};
form.addEventListener("input",clearPlan);

function clearTuningOverrides() {
  for (const key of new Set([...knobs,...evalKnobs])) by("normie-knob-"+key).value = "";
  by("normie-flags").value = "";
  for (const field of by("advanced").querySelectorAll("select")) setTuning(field,undefined);
}

async function changeDefaults(operation) {
  try {
    const choice = suite.value==="normiebench" || isEval() ? selection() : {
      model:model.value, backend:backend.value, gpu:gpu.value, tuning:readTuning(),
    };
    const result = await request({...choice, suite:suite.value, op:"normiebench-"+operation+"-defaults"});
    catalog.model_defaults = result.model_defaults;
    showDefaultsTable();
    clearTuningOverrides();
    clearPlan();
    sharedChoices();
    by("normie-model-default-note").textContent = operation==="save" ?
      "Saved this model's defaults on HAL." : "Reset this model to suite defaults.";
  } catch (error) { by("normie-model-default-note").textContent = error.message; }
}

by("normie-save-defaults").onclick = () => changeDefaults("save");
by("normie-reset-defaults").onclick = () => changeDefaults("reset");
form.onsubmit = async event => {
  if (suite.value!=="normiebench" && !standard.has(suite.value)) {
    applyLegacyDefaults();
    return originalSubmit(event);
  }
  event.preventDefault();
  if (standard.has(suite.value)&&!isEval()) {
    location.assign("http://10.10.0.202/standardized-benchmarks");
    return;
  }
  if (busy) return;
  const revision = previewRevision;
  busy = true;
  updateQueueButton();
  try {
    if (requestFingerprint && previewModel) {
      const response = await request({...previewModel,op:previewKind+"-run",fingerprint:requestFingerprint});
      clearPlan();
      describe(response.message);
      refresh();
      return;
    }
    const data=selection();
    previewKind=isEval()?"normiebench-standard":"normiebench";
    const preview=await request({...data,op:previewKind+"-preview"});
    if (revision !== previewRevision) return;
    requestFingerprint=preview.fingerprint;
    previewModel=data;
    const plan = preview.plans || preview.plan;
    by("normie-plan").textContent=JSON.stringify(fanOverride.checked ?
      {fan_target_percent:data.fan_percent,workload:plan} : plan,null,2);
    by("normie-plan").hidden=false;
    describe("Review the workload below, then choose Queue reviewed benchmark.");
  } catch(error) { describe(error.message); }
  finally {
    busy = false;
    if (suite.value==="normiebench" || isEval()) updateQueueButton();
  }
};
function showImport(applied, ignored) {
  const notes=by("normie-import-notes");
  notes.hidden=false;
  notes.textContent=[
    applied.length ? "Filled: "+applied.join(", ") : "No compatible fields were found.",
    ignored.length ? "Skipped: "+ignored.slice(0,30).join(", ")+(ignored.length>30?" and more":"") : "",
    "Review the form before starting a run."
  ].filter(Boolean).join("\n");
}
function genericImport(data) {
  const {recognized,ignored}=benchmarkJsonSettings(data);
  const applied=[];
  function apply(field,fn) {
    if (!recognized.has(field)) return;
    const record=recognized.get(field);
    if (fn(record.value)) applied.push(field);
    else ignored.push(record.path+" (unavailable or invalid here)");
  }
  function choose(control,value) {
    if(typeof value!=="string") return false;
    const name=value.trim().toLowerCase();
    const option=Array.from(control.options).find(item=>!item.disabled&&(item.value.toLowerCase()===name||
      item.text.toLowerCase()===name));
    if(!option)return false;
    control.value=option.value;
    return true;
  }
  apply("suite",value=>{
    if(typeof value!=="string") return false;
    const name=value.toLowerCase();
    const mapped=name.includes("normiebench")?"normiebench":known.find(([id,label])=>
      name===id||name===label.toLowerCase()||name.startsWith(label.toLowerCase().split(" v")[0]))?.[0];
    return choose(suite,mapped||value);
  });
  sharedChoices();
  apply("model",value=>choose(model,value));
  apply("gpus",value=>{
    const entries=Array.isArray(value)?value:[value];
    if(!entries.length)return choose(gpu,"cpu");
    if(entries.length>2||!entries.every(item=>typeof item==="string"))return false;
    const addresses=entries.map(item=>{
      const exact=(catalog?.gpus||[]).find(row=>row.id===item||
        row.display_name?.toLowerCase()===item.toLowerCase()||
        Object.values(row.engine_ids||{}).includes(item));
      return exact?.id;
    });
    if(entries.length===2) {
      return addresses.every(address=>Object.values(pci).includes(address)) &&
        new Set(addresses).size===2 && choose(gpu,isEval()?"compare":"both");
    }
    return addresses[0]?choose(gpu,gpuOption(addresses[0])):choose(gpu,entries[0]);
  });
  sharedChoices();
  apply("backend",value=>choose(backend,value));
  sharedChoices();
  const isNormie=suite.value==="normiebench";
  const coding=isEval();
  function tuning(key,value) {
    const target=by("normie-knob-"+key);
    if(!isNormie&&!coding) {
      const legacy=by("tuning-"+key);
      return legacy ? choose(legacy,JSON.stringify(value)) : false;
    }
    if(!(coding ? evalKnobs : knobs).includes(key)) return false;
    if(!target || target.disabled || !["string","number","boolean"].includes(typeof value))return false;
    const normalized=typeof value==="boolean"?(value?"on":"off"):String(value);
    if(!Object.hasOwn(numericChoices,key)) return choose(target,normalized);
    const imported = numericValue(key, normalized, coding);
    if(imported === null) return false;
    const text = String(imported);
    if(!Array.from(target.options).some(option=>option.value===text)) target.add(new Option(text+" (imported)",text));
    target.value=text;
    return true;
  }
  for(const key of [...knobs,"context","temperature","seed","max_tokens"]) apply(key,value=>tuning(key,value));
  apply("split_mode",value=>isNormie&&gpu.value==="both"&&choose(by("normie-mode"),value));
  apply("split",value=>{
    if(!isNormie||gpu.value!=="both")return false;
    const weights=Array.isArray(value)?value.join("/"):value;
    if(typeof weights!=="string"||!/^\d{1,3}\/\d{1,3}$/.test(weights))return false;
    by("normie-split").value=weights;return true;
  });
  apply("flags",value=>{
    if(!isNormie||!Array.isArray(value)||value.length>12||
      !value.every(item=>typeof item==="string"&&/^(?:-(?:t|b|ub|ctk|ctv|fa|ngl|lm)|GGML_SYCL_ENABLE_(?:GRAPH|XMX))=[A-Za-z0-9_.-]+$/.test(item)))return false;
    by("normie-flags").value=value.join("\n");return true;
  });
  apply("duration",value=>{
    if(isNormie||standard.has(suite.value)||!Number.isFinite(value)||value<1)return false;
    if(choose(by("duration"),String(value)))return true;
    if(!choose(by("duration"),"custom"))return false;
    by("minutes").value=String(value/60);
    by("duration").dispatchEvent(new Event("change"));return true;
  });
  clearPlan();
  showImport(applied,ignored);
}
by("normie-json").onchange=async()=>{
  try {
    const file=by("normie-json").files[0];
    if (!file || file.size>500000) throw new Error("Choose a benchmark JSON file under 500 KB");
    const data=JSON.parse(await file.text());
    const plan=data.plan||data;
    if (plan?.suite!=="NormieBench" || !Array.isArray(plan.requested_devices) || !Array.isArray(plan.model_files)) {
      genericImport(data);
      return;
    }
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
    showImport(["suite","GPU","backend","split","tuning flags",...(modelMatch?["model"]:[])],
      modelMatch?["result measurements and recorded commands"]:["model (choose an installed copy)","result measurements and recorded commands"]);
    if(!modelMatch) model.selectedIndex=-1;
  } catch(error) {showImport([], [error.message]);}
  finally {by("normie-json").value="";}
};
request({op:"normiebench-state"}).then(value=>{
  catalog=value;
  showDefaultsTable();
  if(location.hash==="#normiebench") suite.value="normiebench";
  sharedChoices();
}).catch(error=>describe(error.message));
})();
