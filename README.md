# NormieBench Python port

## Local functional check

Start a dedicated llama.cpp server with Qwen2.5 7B Instruct Q4_K_M, then run the second command from the repository root in another terminal.

```sh
llama-server -m /path/to/model.gguf --host 127.0.0.1 --port 8080 -np 1
python runner/normiebench.py --functional 8080
```

Use the first shard for a split GGUF. The check verifies the 32 question tokens against the server tokenizer and adds Qwen ChatML instructions. It requests greedy decoding with prompt reuse disabled and a 1,024-token limit. The server selects the first token from the completed prompt and continues from its own predictions.

The guided v2 prompt asks the model to split the rate into four decimal components and show its work. This guidance was selected after observing calculation errors on this question. The runner checks the final JSON line and retains all generated text.

Standard output contains a local JSON report with the answer, token IDs and timings. A passing response must contain numeric JSON fields `kWh` and `USD` equal to 234 and 27.71. A wrong or malformed answer returns a failing process status. Server or tokenizer errors also fail. Elapsed time covers the completion request and can include first-use overhead. This single question is a diagnostic. The regular synthetic benchmark and its leaderboard score are separate.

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
