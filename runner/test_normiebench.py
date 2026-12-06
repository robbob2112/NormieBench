import argparse
import json
import pathlib
import re
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import normiebench as runner
import review_upload
import local_models
import result_document


class BenchTests(unittest.TestCase):
    def test_original_result_matches_rust_schema(self):
        rust = pathlib.Path(__file__).with_name("src").joinpath("main.rs").read_text(encoding="utf-8")
        model = runner.PROFILE["model"]["files"]
        rows = self.sample_rows()
        result = result_document.document(
            runner.PROFILE, rows, runner.scores(rows, False), model, {},
            dict(setup_ms=1, download_ms=0, warmup_ms=1, benchmark_ms=1,
                 benchmark_attempts=1, total_ms=3),
            backend="cpu", devices=[], created_at=0,
        )
        shapes = {"ResultDocument": result, "Sampling": result["sampling"],
                  "Execution": result["execution"], "Hardware": result["hardware"],
                  "Software": result["software"], "Scores": result["scores"],
                  "BenchRow": result["workloads"][0], "Telemetry": result["telemetry"],
                  "Timings": result["timings"], "ScenarioScore": result["scores"]["scenarios"][0],
                  "ModelIdentity": result["software"]["model_files"][0]}
        for name, document in shapes.items():
            with self.subTest(name=name):
                block = rust.split(f"struct {name} {{", 1)[1].split("\n}", 1)[0]
                self.assertEqual(set(document), set(re.findall(r"(?m)^    (\w+): ", block)))

    def sample_rows(self):
        data = []
        for prompt, generated in runner.shapes():
            value = (prompt / 100 + generated / 10) * 1e9
            data.append({"n_prompt": prompt, "n_gen": generated,
                         "samples_ns": [value] * 3, "n_gpu_layers": 0})
        return data

    def test_reference_score_and_shapes(self):
        scores = runner.scores(self.sample_rows(), accelerated=False)
        self.assertEqual(scores["score"], 1000)
        self.assertEqual(scores["basket_seconds"], 143.36)
        self.assertTrue(scores["stable"])
        self.assertEqual(runner.measured_args(),
                         "-p 2048 -n 128 -pg 512,256 -pg 2048,256 -pg 4096,256 -r 3".split())

    def test_discover_local_models_and_skip_later_shards(self):
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            model = root / "model-00001-of-00002.gguf"
            for path in (model, root / "model-00002-of-00002.gguf"):
                path.write_bytes(b"GGUF")
            (root / "invalid.gguf").write_bytes(b"text")
            with patch.object(pathlib.Path, "home", return_value=root), \
                    patch.dict(local_models.os.environ, {"OLLAMA_MODELS": str(root)}):
                choices = local_models.installed([root])
            self.assertEqual(list(choices.values()), [model.resolve()])

    def test_plan_no_process_or_network_and_guarded_flags(self):
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            model = root / "model.gguf"
            model.write_bytes(b"GGUFtest")
            settings = argparse.Namespace(engine=pathlib.Path(__file__), model=model,
                                          gpu=["Vulkan1", "Vulkan2"], split="1/2",
                                          split_mode="layer", threads=4, flag=["-fa=on"])
            with patch.object(runner.subprocess, "run", side_effect=AssertionError("started process")):
                result = runner.plan(settings)
            self.assertEqual(result["requested_devices"], ["Vulkan1", "Vulkan2"])
            self.assertIn("Vulkan1/Vulkan2", result["measured_command"])
            self.assertIn("1/2", result["measured_command"])
            settings.flag = ["--rpc=remote"]
            with self.assertRaises(ValueError):
                runner.plan(settings)

    def test_rejects_unverified_dual_use_and_bad_sample(self):
        with self.assertRaises(ValueError):
            runner.verify_devices([{"n_gpu_layers": 10, "devices": "Vulkan1"}],
                                  ["Vulkan1", "Vulkan2"])
        rows = self.sample_rows()
        rows[0]["samples_ns"][0] = float("nan")
        with self.assertRaises(ValueError):
            runner.scores(rows, False)

    def test_known_hal_sycl_tuning_is_explicit(self):
        settings = argparse.Namespace(threads=4, gpu=["SYCL0"],
            flag=["GGML_SYCL_ENABLE_GRAPH=1", "GGML_SYCL_ENABLE_XMX=0"])
        _, environment = runner.tuning_values(settings, True)
        self.assertEqual(environment, {"GGML_SYCL_ENABLE_GRAPH": "1", "GGML_SYCL_ENABLE_XMX": "0"})
        settings.gpu = ["Vulkan0"]
        with self.assertRaises(ValueError):
            runner.tuning_values(settings, True)

    def test_failures_never_export_raw_diagnostics(self):
        failure = {"status": "failed", "runner": "NormieBench Python",
                   "failure": {"stage": "benchmark", "type": "RuntimeError"},
                   "local_error": "~/private", "local_engine_stderr": "token secret"}
        self.assertEqual(review_upload.payload(failure), {
            "type": "crash", "runner": "NormieBench Python",
            "stage": "benchmark", "error_type": "RuntimeError"
        })

    def test_local_run_and_atomic_report(self):
        approved = {"requested_devices": [], "library_dirs": [],
                    "warmup_command": ["engine", "warmup"],
                    "measured_command": ["engine", "measure"]}
        samples = self.sample_rows()
        samples[0]["unneeded_engine_field"] = "discard"
        output = SimpleNamespace(stdout=json.dumps(samples))
        with patch.object(runner, "plan", return_value=approved), \
                patch.object(runner, "execute", return_value=output) as engine:
            report = runner.run(None, approved)
        self.assertEqual(engine.call_count, 2)
        self.assertEqual(report["scores"]["score"], 1000)
        self.assertNotIn("unneeded_engine_field", report["workloads"][0])
        with tempfile.TemporaryDirectory() as folder:
            directory = pathlib.Path(folder)
            path = runner.save(directory, report)
            self.assertEqual(json.loads(path.read_text())["scores"]["score"], 1000)
            self.assertEqual(list(directory.iterdir()), [path])


if __name__ == "__main__":
    unittest.main()
