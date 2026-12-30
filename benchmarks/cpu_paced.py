"""Serial, thermally paced one-clip CPU comparison. See docs/cpu-weight-packing.md."""
import argparse
import json
import os
from pathlib import Path
import selectors
import shutil
import subprocess
import time

from official_benchmark import MODEL, ROOT, load_samples, sha256, score, timestamp_metrics

SAMPLE = "en_us-1852__row_000300"
STOP_C = 95.0
THERMAL = next(p.parent/"temp" for p in Path("/sys/class/thermal").glob("thermal_zone*/type")
               if p.read_text().strip() == "x86_pkg_temp")


def temp():
    return int(THERMAL.read_text()) / 1000


def cool():
    time.sleep(3)
    until = time.monotonic() + 45
    while temp() > 72:
        if time.monotonic() > until:
            raise RuntimeError("Did not cool to 72 C within 45s")
        time.sleep(.5)


def request(proc, payload):
    start_temp = temp()
    peak_temp = start_temp
    with selectors.DefaultSelector() as poll:
        poll.register(proc.stdout, selectors.EVENT_READ)
        start = time.perf_counter()
        print(payload, file=proc.stdin, flush=True)
        while not poll.select(.1):
            now = time.perf_counter()
            t = temp()
            peak_temp = max(t, peak_temp)
            if t >= STOP_C or now - start > 20:
                raise RuntimeError(f"Temperature or timeout guard: {t} C, {now-start:.2f}s")
        line = proc.stdout.readline()
        seconds = time.perf_counter() - start
    result = json.loads(line)
    if "error" in result:
        raise RuntimeError(result["error"])
    end_temp = temp()
    if end_temp >= STOP_C:
        raise RuntimeError(f"Temperature guard at response: {end_temp} C")
    return seconds, [start_temp, max(peak_temp, end_temp), end_temp], result


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("binaries", nargs="+", type=Path)
    args = parser.parse_args()
    corpus, samples, source = load_samples("pinned", "verbatim")
    sample = samples[SAMPLE]
    if sha256(sample.audio) != sample.audio_sha256:
        raise RuntimeError("Clip hash mismatch")
    model_hash = sha256(MODEL/"model.safetensors")
    payload = json.dumps({"audio": str(sample.audio), "language": sample.language, "timing": "boundary"})
    control = None
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("NANO_", "GOMP_", "OPENBLAS_", "OMP_"))}
    env["OPENBLAS_NUM_THREADS"] = str(args.threads)
    with args.output.open("x", buffering=1) as out:
        for arm, binary in enumerate(args.binaries):
            if shutil.disk_usage(ROOT).free < 3*2**30:
                raise RuntimeError("Storage guard")
            mem = int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0])
            if mem < 3*2**20:
                raise RuntimeError("Memory guard")
            cool()
            cmd = [str(binary.resolve()), "--device", "cpu", "--threads", str(args.threads),
                   "--model", str(MODEL), "--jsonl"]
            print(json.dumps(dict(type="setup", arm=arm, binary=binary.name,
                                  binary_sha256=sha256(binary), model_sha256=model_hash,
                                  thermal_stop_C=STOP_C, corpus=corpus,
                                  audio_sha256=sample.audio_sha256, sample=SAMPLE, **source)), file=out)
            with subprocess.Popen(cmd, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  env=env) as proc:
                try:
                    for rep in range(4):
                        if rep:
                            cool()
                        seconds, temperatures, r = request(proc, payload)
                        metrics = timestamp_metrics(sample, "boundary", {"words": r["chunks"]}, r["audio_seconds"])
                        exact = r["text"] == sample.expected
                        output = r["text"], r["chunks"]
                        if control is None:
                            control = output
                        row = dict(type="sample", arm=arm, rep=rep, warmup=rep==0,
                                   seconds=seconds, rtfx=r["audio_seconds"]/seconds,
                                   start_peak_end_C=temperatures, exact=exact, same_output=output==control,
                                   score=score(sample.reference, r["text"], sample.language), **r, **metrics)
                        print(json.dumps(row, ensure_ascii=False), file=out)
                        print(f'{binary.name} rep={rep} wall={seconds:.4f} decoder={r["stages_s"]["decoder"]:.4f}'
                              f' temperatures={temperatures} exact={exact} same={output==control}', flush=True)
                        if (not exact or output != control or r["alignment_error"] or not metrics["timestamps_valid"]
                                or not metrics["timestamps_monotonic"] or r["device"] != "cpu"
                                or r["threads"] != args.threads):
                            raise RuntimeError("Quality or dispatch gate failed")
                    proc.stdin.close()
                    if proc.wait(timeout=5) != 0:
                        raise RuntimeError("Native exit failed")
                finally:
                    if proc.poll() is None:
                        proc.kill()
        print('{"type":"finish"}', file=out)


if __name__ == "__main__":
    run()
