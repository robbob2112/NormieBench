# Python runner security review

- Both launchers execute the local Python runner. The runner imports no network client and provisions no dependency. The HAL broker builds argument vectors from a local model catalog, discovered supported GPU assignments, and an allowlist of tuning flags.
- HAL starts the runner as the unprivileged benchmark account in a new network and PID namespace. The verified probe had an empty routing table and a different network namespace from the host. The sandbox hides host runtime sockets and home directories and gives the runner a dedicated writable report directory.
- The input plan records the engine digest, model and shard digests, selected devices, workload, and exact argument vectors. The runner recalculates the plan before launching the engine. This establishes the identity of the approved assets. Native engine libraries and GPU drivers remain part of the trusted computing base.
- Local reports retain timing, permitted engine settings, device evidence, and local failure diagnostics. Rows discard arbitrary extra engine output keys. The separate outgoing payload excludes filesystem paths, hardware serials, machine identifiers, raw logs, and unrecognized fields. The crash payload contains only the stage, error class, and runner label.
- The upload helper previews the exact body and destination. Actual submission is an explicit interactive operation. It does not follow redirects. Public NormieBench leaderboard compatibility has not been qualified.
- HAL's report and run operations sit behind the existing authenticated benchmark-control gateway. The dashboard links to those operations. An unauthenticated request was served the sign-in page.

The Windows verification exercised the launcher, Python unit checks and local
plan preview. It did not execute the Windows native engine or alter Norton
quarantine. The historical bootstrap scripts downloaded and executed native
artifacts. Even a matching checksum from a release host establishes file
identity, not whether the file's behavior is safe.

HAL staged the upstream reference model separately and checked both file
digests against the profile. The local Vulkan engine was built from a pinned
llama.cpp source checkout with network features disabled. Standardized suites
use separately staged datasets and a loopback model server. The grading
process treats generated Python as untrusted. EvalPlus and LiveCodeBench use
a separate Bubblewrap sandbox. BigCodeBench uses a pinned rootless grader
container with networking disabled and isolated storage for the run.

The public API requires the exact model split hashes and llama.cpp build
`b10173` / `e9fa0781f`, matching workload settings and hardware fields, and a
private machine identifier. The measured HAL reference run reported build
number `0`, commit `unknown`, and an explicit `SYCL1` device. Its score is
valid for the local workload. The upload helper does not relabel it or send
that report to the public service.
