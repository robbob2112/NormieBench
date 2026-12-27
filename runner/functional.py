"""Local, greedy Qwen2.5 correctness check against llama-server."""

import http.client
import json
from pathlib import Path
import time


def run(port):
    profile = json.loads((Path(__file__).parent / "profiles/energy.json").read_text(encoding="utf-8"))

    def post(path, body):
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=180)
        try:
            connection.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
            response = connection.getresponse()
            if response.status != 200:
                raise RuntimeError(f"{path} returned HTTP {response.status}")
            return json.load(response)
        finally:
            connection.close()

    def tokenize(part):
        return post("/tokenize", {
            "content": profile[part], "add_special": False, "parse_special": True
        })["tokens"]

    question = tokenize("question")
    if question != profile["tokens"]:
        raise ValueError("Expected Qwen2.5 tokenizer")
    prompt = tokenize("prefix") + question + tokenize("suffix")
    start = time.monotonic()
    reply = post("/completion", {
        "prompt": prompt, "temperature": 0, "seed": 42, "n_predict": 1024,
        "cache_prompt": False, "stream": False
    })
    elapsed = time.monotonic() - start
    answer = reply["content"]
    try:
        final_line = answer.strip().removesuffix("```").rstrip().rpartition("\n")[2]
        parsed = json.loads(final_line)
    except json.JSONDecodeError:
        parsed = None
    passed = isinstance(parsed, dict) and all(
        parsed.get(key) == value for key, value in profile["expected"].items()
    )
    print(json.dumps({
        "publication": "local-only", "test": profile, "prompt_ids": prompt,
        "model": reply.get("model"), "answer": answer, "result": parsed, "passed": passed,
        "elapsed_seconds": elapsed, "timings": reply.get("timings")
    }, indent=2))
    return 0 if passed else 1
