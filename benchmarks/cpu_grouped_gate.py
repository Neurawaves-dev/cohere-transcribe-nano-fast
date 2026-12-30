"""Future A/B gate for the Nano CPU grouped experiment. Never auto-run."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import cpu_paced as paced
from official_benchmark import MODEL, ROOT, load_samples, score, timestamp_metrics

# A stricter local cutoff; never relax the historical runner or edit its file.
paced.STOP_C = min(paced.STOP_C, 90.0)
MODEL_HASH = "4b59b6cec716eb988ac7e2e519293d42c5ddd6c615f58914849508f6d2bedc14"
CLIP_HASH = "f9dbd1282c3e26246abb4b1e90c617fbfb2505561081b5acc872a2d698aa2039"
REFERENCE_HASH = "ba7ddd3589db7c6be69847565aec9112514389390e5786f9d63624b88ae77b7d"
TRACE = {"NANO_CPU_GROUPED_Q8 active qkv K=1024", "NANO_CPU_GROUPED_Q8 active gate_up K=1024"}


def guard():
    if shutil.disk_usage(ROOT).free < 3 * 2**30:
        raise RuntimeError("Storage guard: need 3 GiB free")
    available = int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0])
    if available < 3 * 2**20:
        raise RuntimeError("Memory guard: need 3 GiB available")
    if paced.temp() >= paced.STOP_C:
        raise RuntimeError("Package temperature guard")


def ready():
    guard()
    paced.cool()
    if paced.temp() > 60:
        raise RuntimeError("Too warm to start (need <=60 C)")
    guard()


def checked_hash(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            digest.update(block)
            if paced.temp() >= paced.STOP_C:
                raise RuntimeError("Package temperature guard during hashing")
    return digest.hexdigest()


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--order", choices=("AB", "BA"), required=True)
    parser.add_argument("--threads", type=int, choices=(1, 2, 4, 6), default=1)
    args = parser.parse_args()
    with args.output.open("x", buffering=1) as out:
        def log(**values):
            print(json.dumps(values, ensure_ascii=False), file=out)

        try:
            ready()
            corpus, samples, source = load_samples("pinned", "verbatim")
            sample = samples[paced.SAMPLE]
            if checked_hash(sample.audio) != CLIP_HASH or sample.audio_sha256 != CLIP_HASH:
                raise RuntimeError("Wrong input")
            if checked_hash(MODEL / "model.safetensors") != MODEL_HASH:
                raise RuntimeError("Wrong checkpoint")
            binary = args.binary.resolve(strict=True)
            binary_hash = checked_hash(binary)
            ref_path = ROOT / "benchmarks/runs/native/cpu-pack-143.jsonl"
            if checked_hash(ref_path) != REFERENCE_HASH:
                raise RuntimeError("Entry 143 reference digest mismatch")
            with ref_path.open() as f:
                ref = next(r for r in map(json.loads, f) if r["type"] == "sample")
            if ref["text"] != sample.expected or len(ref["chunks"]) != 41:
                raise RuntimeError("Entry 143 reference is not the pinned output")
            payload = json.dumps(dict(audio=str(sample.audio), language=sample.language,
                                      timing="boundary", mode="verbatim"))
            log(type="setup", sample=paced.SAMPLE, binary_sha256=binary_hash, model_sha256=MODEL_HASH,
                clip_sha256=CLIP_HASH, reference_sha256=REFERENCE_HASH, corpus=corpus,
                order=args.order, threads=args.threads, thermal_stop_C=paced.STOP_C, **source)
            env = {k: v for k, v in os.environ.items()
                   if not k.startswith(("NANO_", "GOMP_", "OPENBLAS_", "OMP_"))}
            env.update(OPENBLAS_NUM_THREADS=str(args.threads), NANO_CPU_GROUPED_Q8_TRACE="1")
            for arm in args.order:
                ready()
                if checked_hash(binary) != binary_hash:
                    raise RuntimeError("Binary changed during comparison")
                env["NANO_CPU_GROUPED_Q8"] = "1" if arm == "B" else "0"
                cmd = [str(binary), "--device", "cpu", "--threads", str(args.threads),
                       "--model", str(MODEL), "--jsonl"]
                with tempfile.TemporaryFile(mode="w+") as err, subprocess.Popen(
                        cmd, env=env, text=True, stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE, stderr=err) as proc:
                    try:
                        # First call is cold; only the second call is a warm sample.
                        for rep in range(2):
                            if rep:
                                ready()
                            seconds, temperatures, result = paced.request(proc, payload)
                            if result["input"] != str(sample.audio):
                                raise RuntimeError("Unexpected input path")
                            result["input"] = str(sample.audio.relative_to(ROOT))
                            metrics = timestamp_metrics(sample, "boundary", {"words": result["chunks"]},
                                                        result["audio_seconds"])
                            same = (result["text"] == ref["text"] and result["chunks"] == ref["chunks"])
                            log(type="sample", arm=arm, cold=(rep == 0), seconds=seconds,
                                rtfx=result["audio_seconds"] / seconds, start_peak_end_C=temperatures,
                                exact_143=same, score=score(sample.reference, result["text"], sample.language),
                                **result, **metrics)
                            if (not same or result["alignment_error"] or result["device"] != "cpu"
                                    or result["threads"] != args.threads or result["audio_chunks"] != 1
                                    or result["audio_seconds"] != 25.68 or not metrics["timestamps_valid"]
                                    or not metrics["timestamps_monotonic"]):
                                raise RuntimeError("Output, timestamp or dispatch gate failed")
                        proc.stdin.close()
                        if proc.wait(timeout=5):
                            raise RuntimeError("Native process failed")
                    finally:
                        if proc.poll() is None:
                            proc.kill()
                            proc.wait()
                        err.seek(0)
                        lines = {s.strip() for s in err if s.startswith("NANO_CPU_GROUPED_Q8 active")}
                        log(type="dispatch", arm=arm, trace=sorted(lines))
                    if lines != (TRACE if arm == "B" else set()):
                        raise RuntimeError("Missing or unexpected grouped Q8 trace")
            log(type="finish")
        except Exception as e:
            log(type="abort", reason=str(e), temperature_C=paced.temp())
            raise


if __name__ == "__main__":
    run()
