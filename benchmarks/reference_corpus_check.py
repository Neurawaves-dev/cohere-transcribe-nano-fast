#!/usr/bin/env python3
"""Compare the checkpoint-based PyTorch reference with pinned Nano transcripts.

This uses CrispASR's independent reference implementation, not Transformers.
It checks transcript quality only; it does not evaluate timestamp alignment or
serve as a runtime performance benchmark.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "models/cohere-transcribe-2.0-nano"
DEFAULT_MANIFEST = ROOT / "benchmarks/manifests/cohere-nano-local-28.json"
DEFAULT_CRISPASR_TOOLS = ROOT.parent / "cohere-transcribe-2-optimization/CrispASR/tools"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--crispasr-tools", type=Path, default=DEFAULT_CRISPASR_TOOLS)
    parser.add_argument("--sample-id", action="append", default=[], help="sample ID; may be repeated")
    parser.add_argument("--limit", type=int, default=0, help="check only the first N selected samples")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--mode", choices=("verbatim", "clean"), default="verbatim")
    args = parser.parse_args()

    model_dir = args.model_dir.resolve()
    manifest_path = args.manifest.resolve()
    tools_dir = args.crispasr_tools.resolve()
    for required in (
        model_dir / "model.safetensors",
        model_dir / "config.json",
        model_dir / "processor_config.json",
        model_dir / "tokenizer.json",
        model_dir / "tests/samples.json",
        manifest_path,
        tools_dir / "reference_backends/cohere_v2.py",
    ):
        if not required.is_file():
            parser.error(f"required file is missing: {required}")

    manifest = json.loads(manifest_path.read_text())
    source = json.loads((model_dir / "tests/samples.json").read_text())
    manifest_samples = {sample["sample_id"]: sample for sample in manifest["samples"]}
    source_samples = {sample["sample_id"]: sample for sample in source["samples"]}

    selected = list(manifest["samples"])
    if args.sample_id:
        missing = sorted(set(args.sample_id) - set(manifest_samples))
        if missing:
            parser.error("sample ID not in manifest: " + ", ".join(missing))
        selected = [manifest_samples[sample_id] for sample_id in args.sample_id]
    if args.limit > 0:
        selected = selected[: args.limit]
    if not selected:
        parser.error("no samples selected")

    for sample in selected:
        sample_id = sample["sample_id"]
        if sample_id not in source_samples:
            parser.error(f"sample {sample_id} has no transcript reference in tests/samples.json")
        if sample["audio_sha256"] != source_samples[sample_id]["audio_sha256"]:
            parser.error(f"manifest/source audio hash disagreement for {sample_id}")
        audio_path = (ROOT / sample["audio_path"]).resolve()
        if not audio_path.is_file():
            parser.error(f"audio file is missing: {audio_path}")
        if sha256_file(audio_path) != sample["audio_sha256"]:
            parser.error(f"audio hash mismatch: {sample_id}")

    # The reference helper reads these variables for prompt construction.
    os.environ["CRISPASR_COHERE_V2_REF_MODE"] = args.mode
    sys.path.insert(0, str(tools_dir))
    try:
        import soundfile as sf
        import torch
        from reference_backends.cohere_v2 import dump
    except ImportError as exc:
        parser.error(f"reference dependencies unavailable in this Python: {exc}")

    torch.set_grad_enabled(False)
    torch.set_num_threads(max(1, args.threads))
    exact = 0
    for sample in selected:
        sample_id = sample["sample_id"]
        audio_path = (ROOT / sample["audio_path"]).resolve()
        audio, sample_rate = sf.read(audio_path, dtype="float32")
        if sample_rate != 16000 or audio.ndim != 1:
            parser.error(f"expected 16 kHz mono audio for {sample_id}")

        os.environ["CRISPASR_COHERE_V2_REF_LANG"] = sample["language"]
        with contextlib.redirect_stdout(io.StringIO()):
            result = dump(
                model_dir=model_dir,
                audio=audio,
                stages={"generated_text"},
                max_new_tokens=512,
            )
        actual = str(result["generated_text"])
        expected = source_samples[sample_id]["outputs"][args.mode]["transcript"]
        matched = actual == expected
        exact += int(matched)
        print(json.dumps({
            "sample_id": sample_id,
            "language": sample["language"],
            "duration_s": sample["duration_s"],
            "mode": args.mode,
            "exact_match": matched,
            "reference": expected,
            "hypothesis": actual,
        }, ensure_ascii=False))

    print(json.dumps({
        "summary": {
            "matched": exact,
            "total": len(selected),
            "exact_match_rate": exact / len(selected),
            "reference": "CrispASR independent checkpoint-based PyTorch; not Transformers",
            "timestamps_checked": False,
        }
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
