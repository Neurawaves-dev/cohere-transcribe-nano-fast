"""Same-process CrispASR Q8_0 baseline for the shipped 28-clip suite.

Hash validation precedes measurement. The timed interval includes WAV reading,
PCM conversion, inference and extraction of the UTF-8 transcript.
"""
import argparse
import hashlib
import json
import os
import platform
import resource
import re
import statistics
import sys
import time
import unicodedata
import wave

import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalize(text: str, language: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    if language == "ar":
        text = text.replace("ـ", "")
        text = text.translate(str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي"}))
    cleaned = []
    for char in text:
        category = unicodedata.category(char)
        if category.startswith("M"):
            continue
        cleaned.append(" " if category.startswith("P") or category.startswith("S") else char)
    return re.sub(r"\s+", " ", "".join(cleaned)).strip()


def edit_distance(reference: list, hypothesis: list) -> int:
    if len(reference) < len(hypothesis):
        reference, hypothesis = hypothesis, reference
    previous = list(range(len(hypothesis) + 1))
    for i, ref_item in enumerate(reference, 1):
        current = [i]
        for j, hyp_item in enumerate(hypothesis, 1):
            current.append(min(
                current[-1] + 1,
                previous[j] + 1,
                previous[j - 1] + (ref_item != hyp_item),
            ))
        previous = current
    return previous[-1]


def score(reference: str, hypothesis: str, language: str) -> dict:
    ref = normalize(reference, language)
    hyp = normalize(hypothesis, language)
    ref_words, hyp_words = ref.split(), hyp.split()
    ref_chars, hyp_chars = list(ref), list(hyp)
    word_errors = edit_distance(ref_words, hyp_words)
    char_errors = edit_distance(ref_chars, hyp_chars)
    return {
        "wer": word_errors / max(len(ref_words), 1),
        "cer": char_errors / max(len(ref_chars), 1),
        "word_errors": word_errors,
        "reference_words": len(ref_words),
        "char_errors": char_errors,
        "reference_chars": len(ref_chars),
    }


def read_pcm(path: Path) -> tuple[np.ndarray, float]:
    with wave.open(str(path), "rb") as audio:
        if (audio.getnchannels(), audio.getframerate(), audio.getsampwidth()) != (1, 16000, 2):
            raise ValueError(f"Expected mono 16 kHz PCM16 WAV: {path}")
        frames = audio.readframes(audio.getnframes())
        pcm = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
        return pcm, len(pcm) / 16000.0


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("cpu", "vulkan"), required=True)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.repetitions < 1 or args.threads < 1:
        parser.error("thread and repetition counts must be positive")
    if args.backend == "vulkan" and "GGML_VK_VISIBLE_DEVICES" not in os.environ:
        parser.error("select the verified NVIDIA Vulkan ordinal via GGML_VK_VISIBLE_DEVICES")
    import crispasr
    from importlib.metadata import version
    manifest_path = ROOT / "benchmarks/manifests/cohere-nano-local-28.json"
    manifest = json.loads(manifest_path.read_bytes())
    source = ROOT / manifest["source_samples_json"]
    if sha256(source) != manifest["source_samples_json_sha256"]:
        raise ValueError("reference transcript manifest hash mismatch")
    samples = {s["sample_id"]: s for s in json.loads(source.read_bytes())["samples"]}
    for sample in manifest["samples"]:
        if sha256(ROOT / sample["audio_path"]) != sample["audio_sha256"]:
            raise ValueError("audio hash mismatch: " + sample["sample_id"])
    model = ROOT / "models/cohere-transcribe-2-nano-crispasr-q8_0/cohere-transcribe-2-nano-q8_0.gguf"
    weights = sha256(model)
    crispasr.set_gpu_backend(args.backend)
    start = time.perf_counter()
    session = crispasr.Session(str(model), backend="cohere_v2", n_threads=args.threads,
                               use_gpu=args.backend == "vulkan")
    opened = time.perf_counter() - start
    try:
        with args.output.open("x", buffering=1) as out:
            def write(**data):
                print(json.dumps(data, ensure_ascii=False), file=out)
            write(type="setup", backend=args.backend, model_sha256=weights, version=version("crispasr"),
                  manifest_sha256=sha256(manifest_path), session_backend=session.backend,
                  load_s=opened, threads=args.threads, host=platform.uname()._asdict(),
                  device=os.environ.get("GGML_VK_VISIBLE_DEVICES"), mode="verbatim/text-only",
                  load_condition="fresh process, weights hashed before session open, warm OS cache")
            for s in manifest["samples"]:
                ref = samples[s["sample_id"]]
                for rep in range(args.repetitions + 1):
                    start = time.perf_counter()
                    pcm, duration = read_pcm(ROOT / s["audio_path"])
                    text = " ".join(x.text for x in session.transcribe(pcm, sample_rate=16000,
                                                                     language=s["language"])).strip()
                    elapsed = time.perf_counter() - start
                    write(type="sample", id=s["sample_id"], language=s["language"], rep=rep,
                          warmup=rep == 0, seconds=elapsed, audio_seconds=duration,
                          rtfx=duration/elapsed, text=text, audio_sha256=s["audio_sha256"],
                          exact=text==ref["outputs"]["verbatim"]["transcript"],
                          score=score(ref["reference"], text, s["language"]))
            write(type="finish", peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    finally:
        session.close()


if __name__ == "__main__":
    run()
