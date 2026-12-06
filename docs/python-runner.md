# Python runner

Use the installed Python 3.11 or newer and a compatible, independently reviewed
local llama-bench executable and GGUF model. The runner uses the Python standard
library and has no network client. Prepare engine/model files separately and use
operating-system network isolation for the runner and native engine.

The standalone runner saves the original schema 6 JSON as `last-result.json`.
It accepts the original `--device`, `--backend`, `--gpu-index`, `--single-gpu`,
`--cache-dir`, `--no-submit`, and `--json` options. It uses devices exposed by
the engine you provide. An interactive run begins by asking Local or Submit.
`--no-submit` skips the question and keeps the report local. Use the reference
mode below for a public submission; custom runs use the same JSON schema
with `comparable` set to false. Optional telemetry has its original fields
with empty values because no automatic sampling is performed.

Use `--list-models` to list compatible local Ollama and LM Studio models.
You can add a directory with `--models-dir`, then pass a listed name as
`--installed-model` or use `--model` for a specific file.

From the repository root on Windows, preview the exact workload and commands:

```powershell
py -3.15 runner/normiebench.py --engine C:/path/llama-bench.exe --model C:/path/model.gguf --preview
```

On Linux, use `python3` and Linux paths. Add `--gpu SYCL0` (or the actual
identifier from your engine) to select a GPU. Repeat `--gpu` once and select a
compatible `--split-mode` and `--split` to try two devices. Use e.g.
`--flag=-fa=on` for explicit tuning. Run the same command without `--preview`
and type `RUN`, or supply the previously reviewed `--approved-plan` SHA-256.
The runner rechecks the plan and refuses a changed model or executable.

Successes and failures are separate files under `normiebench-reports`. Reports
include commands, settings, and local diagnostics, so review before sharing.
A separate `runner/review_upload.py` projects a small payload, previews its
exact bytes and receiver, and requires interactive confirmation with `--send`.
This preview/send utility targets a user-supplied report receiver. The Python
runner has not been qualified against the public leaderboard's full schema.
Custom models, engines, and tuned runs are local results.

HAL integration is in `hal/`. It uses the existing installed-model catalog,
hardware inventory, and authenticated benchmark-control broker. The worker
enters a separate network namespace and uses files already on HAL. Published
report downloads are available through the signed-in benchmark page.

## Public leaderboard reference results

`python3 runner/normiebench.py --reference` (or `runner/prepare_public.py`) prepares the same result shape from a source-built
`b10173` Vulkan engine and the exact two reference model shards. Run it
inside the same network isolation used for local benchmarks. It checks the
engine digest, model digests, selected accelerator count, and reported engine
build. Use a private pseudonym beginning with `nb-` for the public API's
required machine identifier. HAL keeps this payload separate from the local
report.

Run `python3 runner/normiebench.py --reference --help` for the reference
configuration. Both choices write the same report. Submit validates the saved
report against the upstream worker and asks for explicit approval before sending.

On HAL, open that report, expand the exact submission payload, review the
destination and the JSON, then type `SEND` to enable the submit button.
HAL saves a receipt for that payload before attempting the external request.

`node scripts/review-public-result.mjs <payload.json>` validates against the
checked-in upstream worker and shows the exact destination, bytes and digest.
It uses no network by default. With `--send`, it requires an interactive
`SEND` confirmation and transmits those same bytes. Live server acceptance
may also depend on its deployed worker and publication checks.
