/* Convert recognized benchmark settings to data for the shared operator form. */
"use strict";
function benchmarkJsonSettings(input) {
  if (Array.isArray(input) && input.length === 1) input = input[0];
  if (!input || typeof input !== "object" || Array.isArray(input)) {
    throw new Error("Choose one benchmark configuration or result object.");
  }
  const recognized = new Map();
  const ignored = [];
  const containers = new Set(["config","configuration","settings","parameters","options","tuning","execution","hardware","plan"]);
  const aliases = {
    suite:["suite","benchmark","benchmark_name","test_suite","benchmark_suite"],
    model:["model","model_name","model_id","model_tag"],
    backend:["backend","engine_backend","compute_backend","gpu_backend"],
    gpus:["gpu","gpus","device","devices","requested_devices","gpu_name","gpu_names"],
    split:["split","tensor_split","split_weights"],
    split_mode:["split_mode","distribution_mode"],
    flags:["flags","custom_flags","extra_flags"],
    threads:["threads","num_thread","n_threads","t"],
    batch:["batch","batch_size","n_batch","b"],
    microbatch:["microbatch","micro_batch","micro_batch_size","n_ubatch","ub"],
    flash:["flash","flash_attn","flash_attention","fa"],
    kv:["kv","kv_type","kv_cache_type","type_k","ctk"],
    sycl_graph:["sycl_graph","ggml_sycl_enable_graph"],
    sycl_xmx:["sycl_xmx","ggml_sycl_enable_xmx"],
    duration:["duration","duration_seconds","seconds"],
    context:["context","context_length","n_ctx","num_ctx"],
    temperature:["temperature","temp"],
    seed:["seed","rng_seed"],
    max_tokens:["max_tokens","max_new_tokens","generation_token_limit"],
    gpu_layers:["gpu_layers","n_gpu_layers","n_gpu_layers_offload","ngl"],
    load_mode:["load_mode","model_load_mode"],
  };
  const lookup = new Map(Object.entries(aliases).flatMap(([field,names]) => names.map(name=>[name,field])));
  const normalize = key => key.replace(/([a-z])([A-Z])/g,"$1_$2").toLowerCase().replace(/^[\s-]+/,"").replace(/[\s-]+/g,"_");
  function visit(object, prefix, depth) {
    for (const [key,value] of Object.entries(object)) {
      const word=normalize(key);
      const path=prefix+key;
      if (depth<2 && value && typeof value==="object" && !Array.isArray(value) && containers.has(word)) {
        visit(value,path+".",depth+1);
      } else if (lookup.has(word)) {
        const field=lookup.get(word);
        if (recognized.has(field)) {
          if (JSON.stringify(recognized.get(field).value)!==JSON.stringify(value)) ignored.push(path+" (conflicts with an earlier field)");
        } else {
          recognized.set(field,{path,value});
        }
      } else {
        ignored.push(path);
      }
    }
  }
  visit(input,"",0);
  return {recognized,ignored};
}
if (typeof module !== "undefined" && module.exports) module.exports = {benchmarkJsonSettings};
