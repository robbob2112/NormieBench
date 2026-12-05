"""Run the installed EvalPlus suites with a dedicated loopback llama.cpp server."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

SUITES = {
    "humaneval": ("HumanEval+", "v0.1.10", "HumanEvalPlus-v0.1.10.jsonl", 164),
    "mbpp": ("MBPP+", "v0.2.0", "MbppPlus-v0.2.0.jsonl", 378),
}
BASE = Path("/scratch/b65-model-testing/standardized")
CACHE = Path("/home/codex/.cache/evalplus")
SERVER = Path("/opt/hal-llama-v1.1.1.HCJwTtrT/bin/llama-server")
REPORTS = Path("/var/lib/hal-benchmarks/normiebench")
VENV = BASE / "evalplus"
LIBRARIES = ("/opt/intel/oneapi/2026.1/lib", "/opt/intel/oneapi/dnnl/2026.0/lib",
             "/opt/hal-llama-v1.1.1.HCJwTtrT/local")
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def api(port, route, payload=None, timeout=4):
    data = json.dumps(payload).encode() if payload is not None else None
    request = urllib.request.Request(f"http://127.0.0.1:{port}{route}", data,
                                     {"Content-Type": "application/json"})
    with HTTP.open(request, timeout=timeout) as response:
        return json.load(response)


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def server_arguments(config, selected, port):
    return [
        str(SERVER), "-m", config["model_path"], "--alias", "hal-evalplus",
        "--host", "127.0.0.1", "--port", str(port), "-np", "1", "--jinja", "--no-agent",
        "-ngl", "99" if selected else "0", "-t", str(config["threads"]),
        "-b", str(config["batch"]), "-ub", str(config["microbatch"]),
        "-fa", config["flash"], "-c", str(config["context"]),
        "-ctk", config["kv"], "-ctv", config["kv"],
    ]


def generate(directory, tasks, config, selected):
    from evalplus.sanitize import sanitize
    port = free_port()
    files = directory / "samples.jsonl"
    env = {"PATH": "/usr/bin:/bin", "LD_LIBRARY_PATH": ":".join(LIBRARIES)}
    if selected:
        device = selected.rsplit("L", 1)[1]
        env["ONEAPI_DEVICE_SELECTOR"] = f"level_zero:{device}"
        env["UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS"] = "1"
    log = directory / "engine.log"
    with log.open("w", encoding="utf-8") as stream:
        process = subprocess.Popen(server_arguments(config, selected, port), env=env, stdin=subprocess.DEVNULL,
                                   stdout=stream, stderr=subprocess.STDOUT)
        try:
            for _ in range(120):
                if process.poll() is not None:
                    raise RuntimeError("Local evaluation model failed to start")
                try:
                    if api(port, "/health").get("status") == "ok":
                        break
                except OSError:
                    pass
                time.sleep(1)
            else:
                raise TimeoutError("Local evaluation engine did not become ready")
            with files.open("x", encoding="utf-8") as output:
                for task in tasks:
                    response = api(port, "/v1/chat/completions", {
                        "model":"hal-evalplus", "temperature":config["temperature"],
                        "seed":config["seed"], "max_tokens":1024, "stream":False, "cache_prompt":False,
                        "messages":[{"role":"user", "content":"Complete this Python function. Return Python code only.\n\n"+task["prompt"]}],
                    }, 180)
                    answer=response["choices"][0]["message"]["content"] or ""
                    output.write(json.dumps({"task_id":task["task_id"],"solution":sanitize(answer,task["entry_point"])})+"\n")
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def evaluate(directory, dataset, dataset_name):
    cache=directory/"cache/evalplus"
    cache.mkdir(parents=True)
    shutil.copyfile(CACHE/dataset_name,cache/dataset_name)
    command=[
        "/usr/bin/bwrap","--unshare-all","--die-with-parent","--new-session","--cap-drop","ALL",
        "--clearenv","--setenv","HOME","/work","--setenv","XDG_CACHE_HOME","/work/cache",
        "--setenv","PATH","/usr/bin","--ro-bind","/usr","/usr",
        "--symlink","usr/lib64","/lib64","--symlink","usr/lib","/lib",
        "--proc","/proc","--dev","/dev","--tmpfs","/tmp",
        "--ro-bind",str(VENV),"/evalplus","--bind",str(directory),"/work","--chdir","/work",
        "/evalplus/bin/python","-m","evalplus.evaluate","--dataset",dataset,
        "--samples","/work/samples.jsonl","--parallel","4"
    ]
    with (directory/"evaluation.log").open("w",encoding="utf-8") as log:
        subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,timeout=3600,check=True)
    result=json.loads((directory/"samples_eval_results.json").read_text(encoding="utf-8"))
    return sum(all(row[0].get(key)=="pass" for key in ("base_status","plus_status"))
               for row in result["eval"].values())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan",required=True,type=Path)
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    config=json.loads(args.plan.read_text(encoding="utf-8"))
    if args.plan.parent == REPORTS and args.plan.name.startswith(".evalplus-plan-"):
        args.plan.unlink()
    dataset=config["suite"]
    name,version,file,count=SUITES[dataset]
    tasks=[json.loads(line) for line in (CACHE/file).read_text(encoding="utf-8").splitlines()]
    if len(tasks)!=count:
        raise SystemExit("Installed dataset count differs from the official suite")
    from normiebench import save
    started=datetime.now(timezone.utc).isoformat()
    result={"runner":"HAL local EvalPlus","started_at":started,"status":"failed","suite":name,
            "dataset_version":version,"model":config["model"],"settings":config["tuning"],
            "publication":"local-only","results":[]}
    try:
        with tempfile.TemporaryDirectory(prefix="evalplus-",dir=REPORTS) as folder:
            for i,device in enumerate(config["devices"] or [None]):
                run=Path(folder)/str(i)
                run.mkdir()
                selected=tasks[:1] if args.smoke else tasks
                generate(run,selected,config,device)
                if args.smoke:
                    result["results"].append({"device":device,"generated":1,"smoke":True})
                else:
                    passed=evaluate(run,dataset,file)
                    result["results"].append({"device":device,"tasks":count,"passed":passed,"pass_at_1":round(100*passed/count,2)})
        result["status"]="completed"
    except (OSError,ValueError,KeyError,RuntimeError,subprocess.SubprocessError) as error:
        result["failure"]={"stage":"standardized evaluation","type":type(error).__name__}
        result["local_error"]=str(error)
    path=save(REPORTS,result)
    print(path,flush=True)
    return 0 if result["status"]=="completed" else 1


if __name__=="__main__":
    raise SystemExit(main())
