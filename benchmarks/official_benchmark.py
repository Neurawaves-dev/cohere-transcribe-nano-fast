#!/usr/bin/env python3
"""Measure the official Cohere Nano checkpoint through Transformers on CPU."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
SYNTHETIC = ROOT / "benchmarks/synthetic-data"
MANIFESTS = {
    "pinned": ROOT / "benchmarks/manifests/cohere-nano-local-28.json",
    "synthetic": SYNTHETIC / "prepared_manifest.json",
}
MODEL = ROOT / "models/cohere-transcribe-2.0-nano"

sys.path.insert(0, str(SYNTHETIC))
from run_runtime_benchmark import cpu_name, read_pcm, score, sha256
from score_timestamp_reference import one_run


@dataclass(frozen=True)
class Sample:
    id: str
    language: str
    audio: Path
    audio_sha256: str
    reference: str
    expected: str | None = None
    expected_prompt: list[int] | None = None
    boundary_words: list[dict] | None = None
    ctc_words: list[dict] | None = None
    ref_words: list[dict] | None = None


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def word_reference(words: list) -> list[dict]:
    return [{"text": text, "start": start, "end": end} for text, start, end in words]


def load_samples(corpus: str, transcript_mode: str) -> tuple[str, dict[str, Sample], dict]:
    manifest_path = MANIFESTS[corpus]
    manifest = read_json(manifest_path)
    provenance = {"manifest_sha256": sha256(manifest_path)}
    if corpus == "pinned":
        source = ROOT / manifest["source_samples_json"]
        source_hash = sha256(source)
        if source_hash != manifest["source_samples_json_sha256"]:
            raise ValueError("Pinned transcript manifest hash mismatch")
        provenance["source_samples_json_sha256"] = source_hash
        references = {row["sample_id"]: row for row in read_json(source)["samples"]}
        samples = {}
        for row in manifest["samples"]:
            sample_id = row["sample_id"]
            reference = references[sample_id]
            if (row["audio_sha256"], row["language"]) != (reference["audio_sha256"], reference["language"]):
                raise ValueError(f"Pinned manifest and source disagree for {sample_id}")
            expected = reference["outputs"][transcript_mode]
            samples[sample_id] = Sample(
                id=sample_id, language=row["language"], audio=ROOT / row["audio_path"],
                audio_sha256=row["audio_sha256"], reference=reference["reference"],
                expected=expected["transcript"], expected_prompt=expected["decoder_prompt_ids"],
                boundary_words=word_reference(expected["words"]), ctc_words=word_reference(expected["ctc_words"]),
            )
    else:
        timestamp_path = SYNTHETIC / "ref_timestamps.json"
        timestamp_refs = {}
        if timestamp_path.is_file():
            provenance["timestamp_reference_sha256"] = sha256(timestamp_path)
            timestamp_refs = {row["sample_id"]: row["result"]["segments"] for row in read_json(timestamp_path)["samples"]}
        samples = {
            row["sample_id"]: Sample(
                id=row["sample_id"], language=row["language"], audio=SYNTHETIC / row["audio_wav"],
                audio_sha256=row["audio_wav_sha256"], reference=row["text"],
                ref_words=timestamp_refs.get(row["sample_id"]),
            ) for row in manifest["samples"]
        }
    return manifest["corpus_id"], samples, provenance


def predict(model, processor, pcm, sample: Sample, mode: str, transcript_mode: str) -> dict:
    language = sample.language
    inputs = processor.apply_transcription_request(pcm, language=language, transcript_mode=transcript_mode)
    if sample.expected_prompt is not None and any(
        ids != sample.expected_prompt for ids in inputs["decoder_input_ids"].tolist()
    ):
        raise RuntimeError(f"Official processor prompt differs from the pinned prompt for {sample.id}")
    inputs = inputs.to(model.device, dtype=model.dtype)
    chunk_index = inputs["audio_chunk_index"]
    mask = inputs["attention_mask"]

    if mode == "forced":
        features = inputs["input_features"]
        heads = model.config.alignment_head_config
        encoder_outputs = model.model.encoder(
            features, attention_mask=mask,
            output_hidden_states=[heads.word_timestamp_layer + 1, heads.word_boundary_layer + 1],
        )
        logits = model.get_alignment_logits(encoder_outputs, features, mask)
        transcript = sample.reference
        texts_to_align = [transcript]
    else:
        options = {
            "text": {},
            "boundary": {"return_alignment_logits": True},
            "ctc": {"return_word_timestamp_logits": True},
        }
        result = model.generate(**inputs, **options[mode])
        sequences = result if mode == "text" else result.sequences
        transcript = processor.decode(sequences, skip_special_tokens=True, audio_chunk_index=chunk_index)[0]
        if mode == "text":
            return {"text": transcript}
        logits = result.alignment_logits
        texts_to_align = processor.decode(sequences, skip_special_tokens=True)

    alignment = processor.align_word_timestamps(
        texts_to_align, logits, mask, language=language, audio_chunk_index=chunk_index,
    )[0]
    return {
        "text": transcript,
        "words": alignment["chunks"],
        "alignment_error": alignment["alignment_error"],
        "unaligned_words": alignment["unaligned_words"],
    }


def timestamp_metrics(sample: Sample, mode: str, result: dict, duration: float) -> dict:
    words = [
        {"text": word["text"], "start_seconds": word["timestamp"][0], "end_seconds": word["timestamp"][1]}
        for word in result["words"]
    ]
    metrics = {
        "timed_words": len(words),
        "timestamps_valid": bool(words) and all(0 <= w["start_seconds"] <= w["end_seconds"] <= duration + 0.02 for w in words),
        "timestamps_monotonic": all(a["start_seconds"] <= b["start_seconds"] for a, b in zip(words, words[1:])),
    }
    reference = {"boundary": sample.boundary_words, "ctc": sample.ctc_words}.get(mode)
    source = "pinned model output"
    if reference is None:
        reference, source = sample.ref_words, "external ASR output"
    if reference is not None:
        metrics["timestamp_agreement"] = {"reference": source, **one_run(reference, words)}
    return metrics


def transformers_commit(transformers) -> str | None:
    source = Path(transformers.__file__).resolve().parents[2]
    if not (source / ".git").exists():
        return None
    return subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", choices=tuple(MANIFESTS), default="pinned")
    parser.add_argument("--mode", action="append", choices=("text", "boundary", "ctc", "forced"))
    parser.add_argument("--transcript-mode", choices=("verbatim", "clean"), default="verbatim")
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    parser.add_argument("--model-dir", type=Path, default=MODEL)
    parser.add_argument("--sample-id", action="append", default=[])
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True, help="new JSONL output file")
    args = parser.parse_args()
    if args.threads < 1 or args.repetitions < 1 or args.limit < 0:
        parser.error("threads and repetitions must be positive, and limit must be nonnegative")
    modes = list(dict.fromkeys(args.mode or ["text"]))

    corpus_id, samples, provenance = load_samples(args.corpus, args.transcript_mode)
    unknown = set(args.sample_id) - samples.keys()
    if unknown:
        parser.error("unknown sample IDs: " + ", ".join(sorted(unknown)))
    selected = [samples[sample_id] for sample_id in args.sample_id] if args.sample_id else list(samples.values())
    if args.limit:
        selected = selected[:args.limit]
    for sample in selected:
        if sha256(sample.audio) != sample.audio_sha256:
            raise ValueError(f"Audio hash mismatch for {sample.id}: {sample.audio}")

    import torch
    import transformers
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    torchaudio_version = None
    if any(mode != "text" for mode in modes):
        import torchaudio
        torchaudio_version = torchaudio.__version__

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    checkpoint = args.model_dir / "model.safetensors"
    model_hash = sha256(checkpoint)

    with args.output.open("x", encoding="utf-8", buffering=1) as output, torch.inference_mode():
        def write(**row):
            print(json.dumps(row, ensure_ascii=False), file=output)

        started = time.perf_counter()
        processor = AutoProcessor.from_pretrained(args.model_dir, local_files_only=True)
        model, loading = AutoModelForSpeechSeq2Seq.from_pretrained(
            args.model_dir, local_files_only=True, dtype=getattr(torch, args.dtype),
            attn_implementation="sdpa", use_kernels=False, output_loading_info=True,
        )
        model.eval()
        load_seconds = time.perf_counter() - started
        issues = {key: sorted(loading[key]) for key in ("missing_keys", "mismatched_keys", "unexpected_keys") if loading.get(key)}
        if issues.get("missing_keys") or issues.get("mismatched_keys"):
            raise RuntimeError(f"Official checkpoint conversion incomplete: {issues}")
        write(type="setup", corpus_id=corpus_id, backend="cpu", device=cpu_name(), runtime="Transformers",
              version=transformers.__version__, runtime_commit=transformers_commit(transformers), torch_version=torch.__version__,
              torchaudio_version=torchaudio_version, dtype=str(model.dtype), checkpoint_dtype="bfloat16",
              model_sha256=model_hash, model_bytes=checkpoint.stat().st_size, threads=args.threads,
              host=platform.uname()._asdict(), modes=modes, load_s=load_seconds, transcript_mode=args.transcript_mode,
              load_condition="fresh process, weights hashed before model load, warm OS cache",
              timing="PCM16 WAV read and conversion, processor, inference, decoding and alignment; excludes scoring and JSON writing",
              attention_implementation="sdpa", hub_kernels=False, dither=processor.feature_extractor.dither,
              loading_issues=issues,
              **provenance)
        for sample in selected:
            for mode in modes:
                for rep in range(args.repetitions + 1):
                    started = time.perf_counter()
                    pcm, duration = read_pcm(sample.audio)
                    result = predict(model, processor, pcm, sample, mode, args.transcript_mode)
                    elapsed = time.perf_counter() - started
                    text = result["text"]
                    if mode != "forced":
                        result["exact"] = text == (sample.expected if sample.expected is not None else sample.reference)
                        result["score"] = score(sample.reference, text, sample.language)
                    if mode != "text":
                        result.update(timestamp_metrics(sample, mode, result, duration))
                    write(type="sample", id=sample.id, language=sample.language, mode=mode, rep=rep, warmup=rep == 0,
                          seconds=elapsed, audio_seconds=duration, rtfx=duration / elapsed,
                          audio_sha256=sample.audio_sha256, **result)
        write(type="finish", peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == "__main__":
    main()
