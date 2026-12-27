# Development history

## 2026-12-27 — Local Qwen2.5 answer check

The initial JSON-only prompt failed on HAL. Guided v2 splits the rate by decimal place and allows 1,024 tokens for calculations. HAL returned 234 kWh and $27.71. The report preserves the full response and its parsed final line.

Added a standalone --functional PORT mode with a fixed energy question, token verification, greedy generation and answer validation. Tested against llama-server on HAL and checked correct and malformed replies with a loopback fixture.

## 2026-12-06

- Added Robert B, the date, and version 1.0 to the Python runner remarks. The benchmark protocol version is unchanged.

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
- Added offline preparation and worker validation for public reference payloads from the exact source-built Vulkan engine. The sender remains a separate, explicitly confirmed command.
- Backported the upstream EvalPlus `find_zero` test accounting fix in the isolated grader. Its reference now passes the base tests and still fails the published plus oracle. MBPP+ passed 378/378 reference answers with the documented 8 GiB per-process limit, within a bounded grading service.
- Enabled explicit public submission from the authenticated report page after the operator reviews the exact payload and types SEND. HAL records an attempt receipt before transmitting to avoid automated duplicates.
- Kept the primary Queue action above the expanded command preview so it stays in view.
- Grouped AI Benchmarks history, trials, and saved reports by HAL date with the current date expanded by default. Undated historical entries have a separate group.
- Redirected old HTTP report paths to the authenticated results page and kept direct links to saved queue results.
- Added an unchecked per-test fan override with an initial 70% choice. The exclusive queue job renews a short-lived lease and releases it on completion. HAL's thermal protections retain priority.
- Restored the original Rust result-document and crash-document shapes in the Python runner. The interactive Local or Submit choice precedes the run and both choices save the same JSON.
