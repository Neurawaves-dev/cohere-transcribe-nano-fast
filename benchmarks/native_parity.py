#!/usr/bin/env python3
"""Check native Nano stage dumps and verbatim text on a pinned mono WAV.

Run with the Python environment that provides PyTorch, safetensors, NumPy,
and soundfile. Use --help for the native binary and reference checkout paths.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models/cohere-transcribe-2.0-nano"
MANIFEST = ROOT / "benchmarks/manifests/cohere-nano-local-28.json"
CRISPASR_TOOLS = ROOT.parent / "cohere-transcribe-2-optimization/CrispASR/tools"
DEFAULT_SAMPLE = "fr_fr-1765__row_000184"
MAX_NEW_TOKENS = 506
REFERENCE_FILES = {
    "cohere_v2.py": "24e601d595441bc044c56d231b22a13e5c34ae4ab6064a6263107bf7d80dc518",
    "cohere_v2_torch.py": "ccc98f9966c5a0cc91af26c013487ca335bc56f83dfe4ba9fb89845d0b8dd964",
}

# The C++ and PyTorch FP32 paths use different FFT, matmul, and reduction kernels.
# The elementwise limit handles near-zero entries, and the relative RMS limit
# requires agreement across the tensor even when a few activations are large.
GATE = {"atol": 5e-3, "rtol": 5e-4, "max_relative_rms": 5e-4, "min_cosine": 0.999999}


def sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def compare_dump(path: Path, reference: np.ndarray) -> dict:
    result = {"shape": list(reference.shape), "passed": False}
    if reference.ndim != 2 or reference.size == 0:
        return {**result, "error": "expected a nonempty reference matrix"}

    expected_bytes = reference.size * np.dtype("<f4").itemsize
    actual_bytes = path.stat().st_size
    if actual_bytes != expected_bytes:
        return {**result, "expected_bytes": expected_bytes, "actual_bytes": actual_bytes}

    native = np.fromfile(path, dtype="<f4").reshape(reference.shape).astype(np.float64)
    reference = reference.astype(np.float64)
    if not (np.isfinite(native).all() and np.isfinite(reference).all()):
        return {**result, "error": "nonfinite values in the native or reference matrix"}

    absolute_error = np.abs(native - reference)
    rms = float(np.sqrt(np.mean(absolute_error ** 2)))
    ref_rms = float(np.sqrt(np.mean(reference ** 2)))
    native_rms = float(np.sqrt(np.mean(native ** 2)))
    relative_rms = rms / ref_rms if ref_rms else (None if rms else 0.0)
    if ref_rms and native_rms:
        cosine = float(np.clip(np.mean(native * reference) / (native_rms * ref_rms), -1.0, 1.0))
    else:
        cosine = 0.0 if rms else 1.0
    elementwise = bool(np.all(absolute_error <= GATE["atol"] + GATE["rtol"] * np.abs(reference)))
    return {
        **result,
        "max_abs": float(absolute_error.max()),
        "rms": rms,
        "relative_rms": relative_rms,
        "cosine": cosine,
        "elementwise_passed": elementwise,
        "passed": (elementwise and relative_rms is not None and relative_rms <= GATE["max_relative_rms"]
                   and cosine >= GATE["min_cosine"]),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=ROOT / "build/nano/nano")
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--crispasr-tools", type=Path, default=CRISPASR_TOOLS)
    parser.add_argument("--sample-id", default=DEFAULT_SAMPLE)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")

    model_dir = args.model_dir.resolve()
    tools = args.crispasr_tools.resolve()
    binary = args.binary.resolve()
    samples = json.loads(MANIFEST.read_text(encoding="utf-8"))["samples"]
    sample = next((item for item in samples if item["sample_id"] == args.sample_id), None)
    if sample is None:
        parser.error(f"sample ID not in {MANIFEST.name}: {args.sample_id}")
    audio_path = ROOT / sample["audio_path"]

    try:
        if not binary.is_file():
            parser.error(f"native binary is missing: {binary}")
        if sha256(audio_path) != sample["audio_sha256"]:
            parser.error(f"pinned audio digest mismatch: {audio_path}")
        for filename, digest in REFERENCE_FILES.items():
            path = tools / "reference_backends" / filename
            if sha256(path) != digest:
                parser.error(f"pinned reference source digest mismatch: {path}")

        config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        alignment = config["alignment_head_config"]
        stage_names = {
            "mel": "mel_spectrogram",
            "encoder": "encoder_output",
            "ctc_state": f"encoder_layer_{alignment['word_timestamp_layer']}",
            "boundary_state": f"encoder_layer_{alignment['word_boundary_layer']}",
        }

        sys.path.insert(0, str(tools))
        import safetensors  # The reference imports this only when called.
        import soundfile as sf
        import torch
        from reference_backends.cohere_v2 import dump

        torch.set_num_threads(args.threads)
        audio, sample_rate = sf.read(audio_path, dtype="float32")
        if sample_rate != 16000 or audio.ndim != 1:
            parser.error(f"expected a 16 kHz mono WAV: {audio_path}")

        language = sample["language"]
        os.environ["CRISPASR_COHERE_V2_REF_LANG"] = language
        os.environ["CRISPASR_COHERE_V2_REF_MODE"] = "verbatim"
        with tempfile.TemporaryDirectory(prefix="nano-parity-") as temp_dir:
            stage_dir = Path(temp_dir)
            native = subprocess.run(
                [str(binary), "--model", str(model_dir), "--language", language,
                 "--max-new-tokens", str(MAX_NEW_TOKENS), "--dump-dir", temp_dir, str(audio_path)],
                capture_output=True,
                text=True,
                env={**os.environ, "OPENBLAS_NUM_THREADS": str(args.threads)},
            )
            if native.returncode:
                parser.error(f"native CLI exited with code {native.returncode}: {native.stderr.strip()}")
            actual_text = json.loads(native.stdout)["text"]

            with contextlib.redirect_stdout(io.StringIO()):
                output = dump(model_dir=model_dir, audio=audio,
                              stages={*stage_names.values(), "generated_text"}, max_new_tokens=MAX_NEW_TOKENS)
            reference_text = output["generated_text"]
            stages = {name: compare_dump(stage_dir / f"{name}.f32", output[reference_name])
                      for name, reference_name in stage_names.items()}
    except (OSError, ImportError, KeyError, ValueError) as exc:
        parser.error(str(exc))

    transcript_match = actual_text == reference_text
    passed = all(stage["passed"] for stage in stages.values()) and transcript_match
    print(json.dumps({
        "sample_id": args.sample_id,
        "audio_sha256": sample["audio_sha256"],
        "language": language,
        "torch_version": torch.__version__,
        "safetensors_version": safetensors.__version__,
        "gate": GATE,
        "stages": stages,
        "native_transcript": actual_text,
        "reference_transcript": reference_text,
        "transcript_match": transcript_match,
        "passed": passed,
    }, ensure_ascii=False, indent=2, allow_nan=False))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
