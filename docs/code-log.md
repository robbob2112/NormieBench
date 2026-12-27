# Development history

## 2026-12-27 — Local Qwen2.5 answer check

The initial JSON-only prompt failed on HAL. Guided v2 splits the rate by decimal place and allows 1,024 tokens for calculations. HAL returned 234 kWh and $27.71. The report preserves the full response and its parsed final line.

Added a standalone --functional PORT mode with a fixed energy question, token verification, greedy generation and answer validation. Tested against llama-server on HAL and checked correct and malformed replies with a loopback fixture.

## 2026-12-11

<!-- Codex: Record the Rust runner changes and the reason for each group. -->
- Made benchmark results local by default and added explicit submission of a reviewed file. The runner now distinguishes a published result from one held for review.
- Made crash reporting opt-in and limited it to version and failure stage so error text and hardware details stay local.
- Reserved stdout for the JSON result, with progress and status on stderr, so scripts can parse the output directly.
- Added cache locks, staged engine extraction, and atomic result writes so simultaneous runs can share the cache and keep separate results.
- Moved scoring, cache I/O, and submission into focused modules. Added checks for the published scoring profile, concurrent result writes, and submission receipts.
