# Development history

## 2026-12-05

- Added a standard-library Python runner implementing the imported workload, reference score, variability thresholds, explicit local model/engine paths, and approval fingerprints.
- Added offline success and failure reports, an opt-in preview-and-send utility and Windows unit checks. Public leaderboard compatibility remains unverified.
- Added the HAL suite panel, shared model and GPU inventory integration, authenticated report downloads, and a network-isolated launcher.
- Published report files atomically, added Linux per-process DRM evidence to local reports where the driver supports it, and refreshed existing queue GPU labels from HAL's inventory as soon as the control page opens.
- Exposed the existing HAL graph and XMX tuning controls for SYCL runs. The preview includes each explicitly selected engine environment variable.
- Put NormieBench and the coding suites in Benchmark Control's shared suite selector using the installed model inventory and PCI-identified GPU selection.
- Added local JSON import for compatible settings and a list of fields each suite skips. Report imports never run the workload automatically.
- Added a Vulkan backend with an explicit device mapping. HAL built its engine from llama.cpp revision `31953bc` with RPC and curl disabled using the signed Oracle SPIR-V headers.
- Added loopback-only model generation and isolated local graders for coding suites. Suite readiness depends on locally verified prerequisites.
- Added a readable HAL report with the measurements, hardware and run settings, and a byte-for-byte preview of the optional outgoing telemetry.
- Restored dropdown tuning controls. Default labels show the settings from the selected local suite, and valid JSON imports can add options beyond the presets.
- Added persistent model defaults scoped by suite and backend, a table showing saved settings, and controls to save or reset a selection. Defaults are resolved separately from display labels.
- Restored durable queue placement, scheduling, and optional cooldowns for local suites. The queue checks the approved fingerprint again at launch.
