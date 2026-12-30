"""No-weight tests for conversion safety and reference measurement semantics."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))

import pack_cuda_q8
import native_benchmark
from cohere_nano_fast.cli import summarize_requests
from cohere_nano_fast.runtime import RunResult


class PackPublicationTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.source = self.root / "source.gguf"
        self.source.write_bytes(b"source")
        self.temporary = self.root / "completed-pack"
        self.temporary.write_bytes(b"pack")
        self.destination = self.root / "out.safetensors"

    def test_existing_file_is_not_replaced(self):
        self.destination.write_bytes(b"keep")
        with patch.object(pack_cuda_q8, "GGUFReader") as reader:
            with self.assertRaises(FileExistsError):
                pack_cuda_q8.pack(self.source, self.destination)
            reader.assert_not_called()
        self.assertEqual(self.destination.read_bytes(), b"keep")

    def test_new_and_explicit_replacement(self):
        pack_cuda_q8.publish_pack(self.temporary, self.source, self.destination, False)
        self.assertEqual(self.destination.read_bytes(), b"pack")
        # The pack() finally block removes the staging name; simulate a new pack.
        self.temporary.unlink()
        self.temporary.write_bytes(b"new")
        pack_cuda_q8.publish_pack(self.temporary, self.source, self.destination, True)
        self.assertEqual(self.destination.read_bytes(), b"new")
        self.assertEqual(self.source.read_bytes(), b"source")

    def test_source_alias_and_symlinks_are_rejected_even_with_force(self):
        with self.assertRaises(ValueError):
            pack_cuda_q8.validate_output(self.source, self.source, True)
        self.destination.hardlink_to(self.source)
        with self.assertRaises(ValueError):
            pack_cuda_q8.validate_output(self.source, self.destination, True)
        self.destination.unlink()
        self.destination.symlink_to(self.root / "missing")
        with self.assertRaises(ValueError):
            pack_cuda_q8.validate_output(self.source, self.destination, True)

    def test_atomic_publication_does_not_replace_concurrent_file(self):
        real_link = pack_cuda_q8.os.link

        def concurrent_link(source, output):
            self.destination.write_bytes(b"concurrent")
            return real_link(source, output)

        with patch.object(pack_cuda_q8.os, "link", side_effect=concurrent_link):
            with self.assertRaises(FileExistsError):
                pack_cuda_q8.publish_pack(self.temporary, self.source, self.destination, False)
        self.assertEqual(self.destination.read_bytes(), b"concurrent")


class ReferenceClockTests(unittest.TestCase):
    @staticmethod
    def sample(inference, wall):
        return RunResult("sample", inference, 12.0, "cpu", "float32", False), wall

    def test_single_request_has_no_warm_result(self):
        metrics = summarize_requests([self.sample(5.0, 6.0)], 2.0)
        self.assertEqual(metrics["setup_plus_first_request_wall_s"], 8.0)
        self.assertEqual(metrics["first_request_wall_rtfx"], 2.0)
        self.assertEqual(metrics["warm_runs"], 0)
        self.assertIsNone(metrics["steady_state_rtfx"])
        self.assertIsNone(metrics["median_inference_seconds"])

    def test_even_warm_sample_median_excludes_first_request(self):
        metrics = summarize_requests([
            self.sample(100.0, 101.0), self.sample(1.0, 2.0), self.sample(3.0, 4.0)
        ], 10.0)
        self.assertEqual(metrics["warm_runs"], 2)
        self.assertEqual(metrics["median_inference_seconds"], 2.0)
        self.assertEqual(metrics["warm_median_wall_s"], 3.0)
        self.assertEqual(metrics["median_rtfx"], 8.0)
        self.assertEqual(metrics["steady_state_rtfx"], 6.0)
        self.assertEqual(metrics["warm_aggregate_wall_rtfx"], 4.0)


class BenchmarkArmTests(unittest.TestCase):
    def test_pack_arm_needs_no_checkpoint_and_conceals_external_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            binary = root / "nano"
            binary.write_bytes(b"test executable")
            pack = root / "pack.safetensors"
            pack.write_bytes(b"test pack")
            model = root / "metadata"
            for name in ("config.json", "processor_config.json", "generation_config.json",
                         "tokenizer.json", "tokenizer_config.json", "alignment_tokenizer/tokenizer.json",
                         "alignment_tokenizer/tokenizer_config.json"):
                path = model / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("{}")
            command, evidence = native_benchmark.arm_configuration(binary, model, "cuda", pack, None, 1)
            self.assertIn(str(pack), command)
            self.assertNotIn(str(root), str(evidence))
            self.assertEqual(evidence["weight_sha256"], native_benchmark.sha256(pack))
            self.assertIsNone(evidence["model_sha256"])
            self.assertEqual(len(evidence["metadata_sha256"]), 7)
            native_benchmark.validate_device({"device": "cuda", "weights": "nano.cuda.q8_0.v1"}, evidence)
            with self.assertRaises(RuntimeError):
                native_benchmark.validate_device({"device": "cuda", "effective_device": "cpu",
                                                  "weights": "nano.cuda.q8_0.v1"}, evidence)
            with self.assertRaises(RuntimeError):
                native_benchmark.validate_device({"device": "cuda"}, evidence)
            with self.assertRaises(ValueError):
                native_benchmark.arm_configuration(binary, model, "cpu", pack, None, 1)


if __name__ == "__main__":
    unittest.main()
