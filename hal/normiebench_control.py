"""HAL benchmark-control adapter. Runs the Python runner with no external network."""
import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading

ROOT = Path("/opt/normiebench")
REPORTS = Path("/var/lib/hal-benchmarks/normiebench")
ENGINE = Path("/opt/hal-llama-v1.1.1.HCJwTtrT/bin/llama-bench")
CATALOG = Path("/opt/hal-dashboard")
LIBRARIES = tuple(map(Path, (
    "/opt/intel/oneapi/2026.1/lib", "/opt/intel/oneapi/dnnl/2026.0/lib",
    "/opt/hal-llama-v1.1.1.HCJwTtrT/local",
)))
# Existing HAL assignments, paired by PCI identity with the site hardware inventory.
ARC = {"0000:04:00.0": "SYCL0", "0000:09:00.0": "SYCL1"}
REPORT = re.compile(r"normiebench-[0-9]{8}T[0-9]{6}Z-[0-9a-f]{10}\.json")
LOCK = threading.Lock()
PROCESS = None


def import_path(path):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


def models(controller):
    from hal_model_catalog import NATIVE_PREFIX, native_models, native_weight
    presets = {NATIVE_PREFIX + item["id"]: item for item in native_models() if "id" in item}
    results = {}
    for model in controller.installed_models():
        if not model.get("benchmark"):
            continue
        name = model["name"]
        try:
            if name in presets:
                weight = native_weight(presets[name])
                if weight:
                    results[name] = weight[0]
            elif model.get("source") == "Ollama":
                digest = controller.model_weight(name, model["digest"])
                results[name] = Path("/data/ollama/models/blobs") / ("sha256-" + digest)
        except (OSError, ValueError, KeyError, StopIteration):
            continue
    return results


def gpus():
    import_path(CATALOG)
    import hardware_inventory
    return [{**gpu, "engine_id": ARC.get(gpu["id"])} for gpu in hardware_inventory.status()["gpus"]
            if gpu.get("present")]


def settings(data, available_models, available_gpus):
    model = available_models.get(data.get("model"))
    if model is None:
        raise ValueError("Choose an installed, compatible model")
    selected = data.get("gpus", [])
    if not isinstance(selected, list) or len(selected) > 2:
        raise ValueError("Choose CPU or at most two discovered GPUs")
    discovered = {gpu["id"]: gpu["engine_id"] for gpu in available_gpus if gpu["engine_id"]}
    if any(item not in discovered for item in selected):
        raise ValueError("Those GPUs are unavailable in this local engine")
    flags = data.get("flags", [])
    if not isinstance(flags, list) or len(flags) > 12 or not all(isinstance(flag, str) for flag in flags):
        raise ValueError("Enter one supported flag per line")
    cores = subprocess.check_output(["/usr/bin/lscpu", "-p=CORE,SOCKET"], text=True, timeout=3)
    count = len({line for line in cores.splitlines() if line and not line.startswith("#")})
    return argparse.Namespace(engine=ENGINE, model=model, gpu=[discovered[pci] for pci in selected],
                              split=data.get("split") or None, split_mode=data.get("split_mode", "layer"),
                              threads=count, flag=flags, library_dir=LIBRARIES)


def sandbox(selected, fingerprint):
    command = ["/usr/sbin/runuser", "-u", "codex", "--", "/usr/bin/bwrap", "--unshare-net",
               "--unshare-pid", "--die-with-parent", "--new-session", "--clearenv",
               "--setenv", "PATH", "/usr/bin:/bin", "--ro-bind", "/", "/",
               "--tmpfs", "/run", "--tmpfs", "/tmp", "--tmpfs", "/home", "--tmpfs", "/root",
               "--tmpfs", "/var", "--dev", "/dev", "--dev-bind", "/dev/dri", "/dev/dri",
               "--proc", "/proc", "--bind", str(REPORTS), str(REPORTS),
               "--chdir", str(ROOT), "/usr/bin/python3", str(ROOT / "runner/normiebench.py"),
               "--engine", str(selected.engine), "--model", str(selected.model),
               "--threads", str(selected.threads), "--reports", str(REPORTS),
               "--approved-plan", fingerprint, "--split-mode", selected.split_mode]
    if selected.split:
        command.extend(("--split", selected.split))
    for gpu in selected.gpu:
        command.extend(("--gpu", gpu))
    for directory in selected.library_dir:
        command.extend(("--library-dir", str(directory)))
    command.extend("--flag=" + flag for flag in selected.flag)
    return command


def dispatch(data, controller):
    global PROCESS
    operation = data["op"]
    if operation == "normiebench-report":
        name = data.get("name", "")
        if not isinstance(name, str) or not REPORT.fullmatch(name):
            raise ValueError("Choose a saved NormieBench report")
        path = REPORTS / name
        if path.resolve(strict=True) != path or path.stat().st_size > 500000:
            raise ValueError("Invalid report file")
        return {"report": json.loads(path.read_text(encoding="utf-8"))}
    current_gpus = gpus()
    if operation == "normiebench-gpus":
        return {"gpus": current_gpus}
    available_models = models(controller)
    if operation == "normiebench-state":
        files = sorted((path.name for path in REPORTS.glob("normiebench-*.json") if REPORT.fullmatch(path.name)),
                       reverse=True)
        return {"models": sorted(available_models), "gpus": current_gpus,
                "reports": files[:100], "active": PROCESS is not None and PROCESS.poll() is None}
    selected = settings(data, available_models, current_gpus)
    if selected.split_mode not in ("layer", "row", "tensor"):
        raise ValueError("Choose a supported split mode")
    import_path(ROOT / "runner")
    import normiebench
    preview = normiebench.plan(selected)
    preview_text = json.dumps(preview, indent=2, sort_keys=True)
    fingerprint = hashlib.sha256(preview_text.encode()).hexdigest()
    if operation == "normiebench-preview":
        return {"plan": preview, "fingerprint": fingerprint, "model": data["model"], "gpus": data.get("gpus", [])}
    if operation != "normiebench-run" or data.get("fingerprint") != fingerprint:
        raise ValueError("Review and approve the exact plan before starting")
    with LOCK:
        if PROCESS is not None and PROCESS.poll() is None:
            raise ValueError("A NormieBench run is already active")
        if controller.running():
            raise ValueError("The HAL benchmark queue is already running a benchmark")
        with (REPORTS / "last-run.log").open("w", encoding="utf-8") as log:
            PROCESS = subprocess.Popen(sandbox(selected, fingerprint), stdout=log, stderr=subprocess.STDOUT,
                                       stdin=subprocess.DEVNULL, start_new_session=True)
    return {"message": "Started locally with an isolated network namespace."}
