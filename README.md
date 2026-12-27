# normiebench

## Local functional check

Start a dedicated llama.cpp server with Qwen2.5 7B Instruct Q4_K_M, then run the second command from the repository root in another terminal.

```sh
llama-server -m /path/to/model.gguf --host 127.0.0.1 --port 8080 -np 1
cargo run --locked --manifest-path runner/Cargo.toml -- --functional 8080
```

Use the first shard for a split GGUF. The check verifies the 32 question tokens against the server tokenizer and adds Qwen ChatML instructions. It requests greedy decoding with prompt reuse disabled and a 1,024-token limit. The server selects the first token from the completed prompt and continues from its own predictions.

The guided v2 prompt asks the model to split the rate into four decimal components and show its work. This guidance was selected after observing calculation errors on this question. The runner checks the final JSON line and retains all generated text.

Standard output contains a local JSON report with the answer, token IDs and timings. A passing response must contain numeric JSON fields `kWh` and `USD` equal to 234 and 27.71. A wrong or malformed answer returns a failing process status. Server or tokenizer errors also fail. Elapsed time covers the completion request and can include first-use overhead. This single question is a diagnostic. The regular synthetic benchmark and its leaderboard score are separate.

The original code was obtained from [normiebench.com](https://normiebench.com/). Upstream source is available in the [NormieBench GitLab project](https://gitlab.com/brando69/normiebench). The benchmark runner was rewritten in Python on the [python-port branch](https://github.com/robbob2112/NormieBench/tree/python-port).

The free and open-source one-click LLM benchmark for normal hardware.

normiebench compares local inference from low-power CPUs and ARM64 boards
through consumer GPUs. It uses one pinned model, engine, configuration, and
fixed-work profile so results are understandable and repeatable.

## Run

Run as a normal user; administrator/root access is not required.
For a ranked result, plug portable systems into external power and close other
heavy applications. Battery-powered runs are saved locally but are not ranked.

Windows PowerShell:

```powershell
irm https://normiebench.com/run.ps1 | iex
```

Linux and macOS:

```bash
curl -fsSL https://normiebench.com/run.sh | bash
```

Auto selects a supported GPU or falls back to CPU. Set
`NORMIEBENCH_DEVICE=cpu` or `gpu` to request one explicitly. Set
`NORMIEBENCH_GPU_INDEX=1` to select the second accelerator on a multi-GPU
system.

<!-- Codex: Document the source runner's consent and output options separately from the upstream downloads. -->
### Rust runner built from this repository

Results are saved locally by default. The runner prints the saved path. After
reviewing that JSON file, pass its path to `normiebench --submit-result FILE` to
send it to the public leaderboard service. The upload receipt says whether the
result was published or held for review. Community measurements are self-reported.

Use `--json` to write one result document to stdout with progress on stderr.
Use `--report-crash` to opt in to sending the runner version and failure stage
if the run fails. Set `NORMIEBENCH_NO_SUBMIT=1` to block both kinds of uploads.

The one-command launchers above fetch builds from the upstream site. To use
the runner described here, build it from this checkout with
`cargo build --manifest-path runner/Cargo.toml --release --locked`.

## Standard v7 profile

| Setting | Value |
|---|---|
| Model | Qwen2.5 7B Instruct Q4_K_M |
| Model download | 4,683,073,632 bytes (4.36 GiB), resumable and cached |
| Engine | llama.cpp `llama-bench` b10173 |
| Diagnostics | pp2048 prompt processing and tg128 generation |
| Scored interactions | 512+256 chat, 2,048+256 general, 4,096+256 document |
| Repetitions | Three per measured row; one warm retry if unstable |
| Score | Reference basket time divided by measured basket time |

Combined `-pg` measurements include prompt processing and generation after the
prompt is in context. The score represents one of each fixed interaction and
applies no weighting beyond the interaction mix itself. A machine that completes
the basket twice as quickly receives exactly twice the score. The leaderboard
reports prompt tokens/s and generation tokens/s beside every score rather than
combining unlike token phases into a single misleading throughput number.

Because prompt processing is compute bound and generation is memory-bandwidth
bound, and consumer hardware varies from roughly 3:1 to 50:1 between the two,
the score leans toward generation on fast accelerators and toward prompt
processing on slow CPUs. No fixed workload can equalise that, so normiebench
publishes both throughput figures instead of claiming the aggregate answers
every question. The normative profile is `runner/profiles/universal-v7.json`,
and https://normiebench.com/about explains the reasoning behind it.

v7 keeps the v6 model, engine, work, repetitions, and score formula. It removes
inherited engine-tuning variables before applying the profile and records the
effective execution plan. Single-device execution remains the default. A tested
whole-machine plan can use multiple accelerators when that is how the machine
runs the same work best; the first approved plan is Linux RADV/Vulkan on a dual
FirePro D700 Mac Pro 6,1, using both GPUs with tensor split and flash attention.
`--single-gpu` remains available for a one-device diagnostic. v6 and v7 results
share one leaderboard because their measured work and score formula are identical.
The v6 profile remains immutable for auditability.

Accelerated mode first tries full model offload. If the longest warmup does not
fit, it tries 24, 16, 8, 4, and 1 offloaded layers and keeps the highest passing
value. This admits useful low-VRAM hybrid GPU/CPU inference; auto falls back to
CPU only if no accelerated layer count works.

The runner performs a discarded warmup and retries once if the scored basket
fails either stability gate. It also reports the noisiest individual row for
diagnostics. The Worker recomputes all scores and stability from raw nanosecond
samples. Persistently unstable score baskets are held for review, as are
datacenter and ultra-high-end workstation accelerators and any score implausibly
far above the rest of the field.

`llama-bench` uses synthetic tokens and excludes tokenization and sampling, so
sampling temperature and seed do not apply. Model download, engine startup,
model loading, and application UI latency are also excluded from the score.
normiebench measures pinned single-stream inference compute, not answer quality
or every LLM use case. The complete normative profile is
`runner/profiles/universal-v7.json`, which the runner and the API are both
checked against by the test suite.

## Downloads and safety

The checksum-verified native runner downloads pinned `llama-bench` packages and
the two pinned GGUF files from the official Qwen Hugging Face repository. Most
engine packages are official llama.cpp release artifacts. Intel macOS uses
immutable Metal/CPU and Vulkan/MoltenVK builds of the same b10173 commit
targeting macOS 12, with runtime CPU dispatch and the legacy-compatible
Accelerate ABI. The Vulkan runtime is bundled, so users do not install an SDK
or system library. Pinned source recipes and the minimal compatibility patch
are in `scripts/`. Runner/model files and engine archives are SHA-256 verified,
cached per user, and never installed system-wide. A completion marker prevents
reuse of an interrupted engine extraction. A preflight checks minimum RAM and
download disk space.
First-run network downloads are approximately 4.38–4.40 GiB for
CPU/Vulkan/Metal or 4.96 GiB for Windows NVIDIA CUDA. Allow 8 GiB of free disk
space; repeat runs use the verified cache.

Completed results are saved locally. Submission contains allowlisted hardware,
software, raw measurement, timing, and optional temperature fields. The public
API returns summaries rather than raw timing or per-second temperature arrays.
A private random machine ID is HMAC-derived into a public ID by the Worker.
Connecting IP addresses are used transiently for rate limiting and are not
written to the normiebench results database.

The leaderboard retains up to ten accepted runs per machine, displays its best
score, and lets users inspect recent runs. Community results remain unverified
self-reports; “official” machines are registry-controlled.

## Development

```bash
npm ci
npm test
cd runner
cargo fmt --check
cargo test --locked
```

Cloudflare D1 migrations live in `migrations/`. The GitLab pipeline in
`.gitlab-ci.yml` builds every runner, verifies each binary against its
checksum, and deploys the site; it is the authoritative description of how a
release is produced.

## Release status

v7 is a release candidate pending the hardware matrix in the specification,
including N100-class CPU, Linux CPU/Vulkan, Linux ARM64, Windows CPU/CUDA/
Vulkan, Intel macOS/Vulkan, Apple Silicon/Metal, a partial-offload low-VRAM GPU,
and a high-end consumer GPU. Do not describe it as fully validated until that
matrix passes.

## License

[MIT License](LICENSE). llama.cpp is MIT licensed and Qwen2.5 is Apache 2.0
licensed.
