"""Deterministic fake-JSONL regressions; never invoke a CUDA runtime."""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import wave

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
import cuda_ab
from official_benchmark import Sample, sha256

ADAPTER = '''
import json, sys, time
behavior = sys.argv[1]
for line in sys.stdin:
    q = json.loads(line)
    if behavior == "timeout":
        sys.stdout.write('{"partial":')
        sys.stdout.flush()
        time.sleep(30)
    out = {"id": q["id"], "device": "cuda", "valid": True,
           "iterations": q["iterations"], "input_sha256": "a"*64,
           "output_sha256": ("c" if behavior == "drift" else "b")*64,
           "cuda_event_ms": 2.0 if behavior == "baseline" else 1.0}
    print(json.dumps(out), flush=True)
if behavior == "exit":
    sys.exit(2)
'''

ENGINE = '''#!/usr/bin/env python3
import json, os, sys
mode = os.environ.get("NANO_CUDA_SM75")
if mode in ("0", "1"):
    effective = "all" if mode == "1" else "stock"
    print(f'CUDA selected device="Synthetic GPU" visible_ordinal=0 sm=75 requested={effective} mode={effective} reason="fixture"', file=sys.stderr)
    print('CUDA linear device="Synthetic GPU" sm=75 gemm=1 matvec=0 cpu_fallback=CPUFALLBACK', file=sys.stderr)
    if mode == "1":
        print("CUDA SM75 requested=all warp_calls=OPTCOUNT warp_long=3 warp_disabled=0 warp_no_lt=0 norm_submissions=0 self_submissions=0 gelu_calls=0 prompt_groups=0 proj_submissions=0 r4_outside_1_512=2 r4_short_tails=0 r4_calls_by_frames=", file=sys.stderr)
for line in sys.stdin:
    request = json.loads(line)
    row = {"device": "cuda", "weights": "nano.cuda.q8_0.v1",
           "threads": int(sys.argv[sys.argv.index("--threads")+1]), "text": "synthetic stock",
           "chunks": [{"text": "synthetic stock", "timestamp": [0.0, END]}],
           "alignment_error": None, "audio_seconds": 0.02, "audio_chunks": 1, "cuda_boundary_chunks": BOUNDARY,
           "load_s": 0.002, "inference_s": 0.001, "stages_s": {"encoder": 0.0005},
           "input": request["audio"]}
    print(json.dumps(row), flush=True)
'''


class HarnessTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.adapter = self.root / "adapter.py"
        self.adapter.write_text(ADAPTER)
        self.cases = self.root / "cases.jsonl"
        self.cases.write_text(json.dumps({"id": "demo", "shape": [1, 96], "dtype": "f32",
                                          "seed": 7, "iterations": 4}) + "\n")

    def read(self, path):
        return [json.loads(line) for line in path.read_text().splitlines()]

    def operator(self, behavior="candidate", timeout=3, out="out.jsonl"):
        output = self.root / out
        command = [sys.executable, "-B", str(ROOT / "benchmarks/cuda_ab.py"), "operator",
                   "--cases", str(self.cases), "--baseline-command",
                   json.dumps([sys.executable, str(self.adapter), "baseline"]),
                   "--candidate-command", json.dumps([sys.executable, str(self.adapter), behavior]),
                   "--baseline-source", str(self.adapter), "--candidate-source", str(self.adapter),
                   "--blocks", "2", "--warmup", "1", "--repeats", "2", "--timeout", str(timeout),
                   "--output", str(output)]
        result = subprocess.run(command, capture_output=True, text=True, timeout=15)
        return result, output

    def test_operator_balanced_serial_blocks_and_event_summary(self):
        result, output = self.operator()
        self.assertEqual(result.returncode, 0, result.stderr)
        data = self.read(output)
        self.assertEqual([(r["block"], r["arm"]) for r in data if r["type"] == "block_start"],
                         [(0, "baseline"), (0, "candidate"), (1, "candidate"), (1, "baseline")])
        self.assertEqual(sum(r.get("phase") == "cold" for r in data), 4)
        self.assertEqual(sum(r.get("phase") == "warm" for r in data), 8)
        self.assertEqual(sum(r["type"] == "process_exit" for r in data), 4)
        report = json.loads(result.stdout)
        self.assertEqual(report["per_case"][0]["primary_latency_change_pct"], -50.0)
        self.assertEqual(report["per_case"][0]["measured"], {"baseline": 4, "candidate": 4})
        self.assertEqual(report["configuration_sha256"], data[0]["configuration_sha256"])
        self.assertEqual(data[-1]["status"], "pass")

    def test_drift_never_produces_a_success_summary(self):
        result, output = self.operator("drift")
        self.assertEqual(result.returncode, 1)
        data = self.read(output)
        self.assertIn("strict stock output gate failed", result.stderr)
        self.assertTrue(any(r.get("gate_failure") for r in data if r["type"] == "sample"))
        self.assertFalse(any(r["type"] == "summary" for r in data))
        self.assertEqual(data[-1]["status"], "fail")

    def test_partial_line_timeout_and_child_nonzero(self):
        begin = time.monotonic()
        result, output = self.operator("timeout", timeout=0.5)
        self.assertEqual(result.returncode, 1)
        self.assertIn("timed out", result.stderr)
        self.assertLess(time.monotonic() - begin, 10)
        self.assertEqual(self.read(output)[-1]["status"], "fail")
        result, output = self.operator("exit", out="exit.jsonl")
        self.assertEqual(result.returncode, 1)
        self.assertIn("failed during shutdown", result.stderr)
        self.assertEqual(self.read(output)[-1]["status"], "fail")

    def test_existing_artifact_is_never_replaced(self):
        path = self.root / "out.jsonl"
        path.write_text("keep")
        result, _ = self.operator()
        self.assertEqual(result.returncode, 1)
        self.assertEqual(path.read_text(), "keep")

    def fake_engine(self, name, end, optcount=1, cpufallback=0, boundary=0):
        path = self.root / (name + ".py")
        path.write_text(ENGINE.replace("END", str(end)).replace("OPTCOUNT", str(optcount))
                        .replace("CPUFALLBACK", str(cpufallback)).replace("BOUNDARY", str(boundary)))
        path.chmod(0o755)
        return path

    def engine(self, gate, end, expected, out, modes=(), candidate_optcount=1,
               candidate_cpu=0, baseline_boundary=0, candidate_boundary=0):
        audio = self.root / "fixture.wav"
        with wave.open(str(audio), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(16000)
            wav.writeframes(bytes(640))
        sample = Sample("synthetic", "en", ROOT / "fixture.wav", sha256(audio), expected, expected,
                        boundary_words=[{"text": expected, "start": 0.0, "end": 0.01}])
        model = self.root / "metadata"
        for name in cuda_ab.METADATA:
            path = model / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("{}")
        pack = self.root / "synthetic.pack"
        pack.write_bytes(b"not a model")
        baseline = self.fake_engine("baseline", 0.01, boundary=baseline_boundary)
        candidate = self.fake_engine("candidate", end, candidate_optcount, candidate_cpu, candidate_boundary)
        output = self.root / out
        argv = ["engine", "--baseline", str(baseline), "--candidate", str(candidate),
                "--baseline-source", str(baseline), "--candidate-source", str(candidate),
                "--asset-root", str(self.root), "--model", str(model), "--pack", str(pack),
                "--sample-id", "synthetic", "--gate", gate, "--blocks", "2", "--repeats", "1",
                "--output", str(output), *modes]
        stdout, stderr = io.StringIO(), io.StringIO()
        with patch.object(cuda_ab, "load_samples", return_value=("synthetic", {sample.id: sample}, {})), \
                contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = cuda_ab.main(argv)
        return code, stdout.getvalue(), stderr.getvalue(), self.read(output)

    def test_same_binary_mode_controls_are_fingerprinted_and_dispatch_checked(self):
        code, _, err, rows = self.engine("stock", 0.01, "synthetic stock", "mode.jsonl",
                                          ("--baseline-sm75", "0", "--candidate-sm75", "1"))
        self.assertEqual(code, 0, err)
        self.assertEqual(rows[0]["environment"]["arm_sm75"], {"baseline": "0", "candidate": "1"})
        self.assertNotEqual(*rows[0]["environment"]["arm_dispatch_sha256"].values())
        exits = [r for r in rows if r["type"] == "process_exit"]
        self.assertTrue(all(("CUDA SM75 requested=all " in r["stderr_tail"]) ==
                            (r["arm"] == "candidate") for r in exits))

    def test_optimized_selector_with_only_shape_fallbacks_fails(self):
        code, _, err, rows = self.engine("stock", 0.01, "synthetic stock", "zero.jsonl",
            ("--baseline-sm75", "0", "--candidate-sm75", "1"), candidate_optcount=0)
        self.assertEqual(code, 1)
        self.assertIn("zero applicable kernel submissions", err)
        self.assertEqual(rows[-1]["status"], "fail")
        self.assertFalse(any(r["type"] == "summary" for r in rows))

    def test_unexpected_boundary_or_cpu_fallback_fails(self):
        modes = ("--baseline-sm75", "0", "--candidate-sm75", "1")
        code, _, err, rows = self.engine("stock", 0.01, "synthetic stock", "cpu-fallback.jsonl",
                                          modes, candidate_cpu=1)
        self.assertEqual(code, 1)
        self.assertIn("unexpected increase in CPU fallback", err)
        self.assertEqual(rows[-1]["status"], "fail")
        code, _, err, rows = self.engine("stock", 0.01, "synthetic stock", "boundary-fallback.jsonl",
                                          modes, baseline_boundary=1)
        self.assertEqual(code, 1)
        self.assertIn("lost stock resident boundary coverage", err)
        self.assertEqual(rows[-1]["status"], "fail")

    def test_engine_stock_gate_reports_official_gap_not_success_parity(self):
        code, out, err, rows = self.engine("stock", 0.01, "different", "stock.jsonl")
        self.assertEqual(code, 0, err)
        result = json.loads(out)
        self.assertEqual(result["official_exact_cases"]["candidate"]["official_text_exact"], 0)
        self.assertEqual(result["stock_gate"], "exact")
        self.assertAlmostEqual(result["aggregate"]["baseline"]["engine_rtfx"], 20.0)
        self.assertEqual(rows[-1]["status"], "pass")

    def test_engine_interval_drift_and_strict_official_gate(self):
        code, _, err, rows = self.engine("stock", 0.012, "synthetic stock", "interval.jsonl")
        self.assertEqual(code, 1)
        self.assertIn("strict stock output gate failed", err)
        self.assertEqual(rows[-1]["status"], "fail")
        code, _, err, rows = self.engine("official", 0.01, "different", "official.jsonl")
        self.assertEqual(code, 1)
        self.assertIn("strict official output gate failed", err)
        self.assertFalse(any(r["type"] == "summary" for r in rows))

    def test_summary_does_not_count_unrequested_intervals_as_failed(self):
        case = cuda_ab.Case("text-only", {}, {"audio_s": 2.0})
        records = [{"arm": arm, "block": block, "case": case.id, "phase": "warm",
                    "wall_s": 0.1, "result": {"inference_s": 0.09, "stages_s": {"encoder": 0.05}},
                    "quality": {"official_text_exact": True, "official_intervals_exact": None}}
                   for block in range(2) for arm in cuda_ab.ARMS]
        result = cuda_ab.summary([case], records, SimpleNamespace(kind="engine", blocks=2, repeats=1))
        self.assertIsNone(result["official_exact_cases"]["candidate"]["official_intervals_exact"])
        self.assertEqual(result["official_evaluated_cases"]["candidate"]["official_intervals_exact"], 0)
        self.assertEqual(result["official_exact_cases"]["candidate"]["official_text_exact"], 1)


if __name__ == "__main__":
    unittest.main()
