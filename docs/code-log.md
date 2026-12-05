# Development history

## 2026-12-05

- Added a standard-library Python runner implementing the imported workload, reference score, variability thresholds, explicit local model/engine paths, and approval fingerprints.
- Added offline success and failure reports, an opt-in preview-and-send utility and Windows unit checks. Public leaderboard compatibility remains unverified.
- Added the HAL suite panel, shared model and GPU inventory integration, authenticated report downloads, and a network-isolated launcher.
- Published report files atomically, added Linux per-process DRM evidence to local reports where the driver supports it, and refreshed existing queue GPU labels from HAL's inventory as soon as the control page opens.
- Exposed the existing HAL graph and XMX tuning controls for SYCL runs. The preview includes each explicitly selected engine environment variable.
