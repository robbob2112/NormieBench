# NormieBench Python port

The original code was obtained from [normiebench.com](https://normiebench.com/). Upstream source is available in the [NormieBench GitLab project](https://gitlab.com/brando69/normiebench). This branch rewrites the benchmark runner in Python.

NormieBench measures local LLM throughput and completion time with llama-bench.
This branch runs the imported five-workload profile using Python's standard
library. Use a local GGUF model and a compatible local engine.

- [Run and review benchmark plans](docs/python-runner.md)
- [Security review and data handling](docs/security-review.md)
- [Development history](docs/code-log.md)

The runner writes results and failures locally. Uploads use a separate preview
and confirmation command. The imported Worker and leaderboard remain available
for reference. Python-port reports have not been qualified for that leaderboard.

The original NormieBench project, license, and source are at
[upstream GitLab](https://gitlab.com/brando69/normiebench).
