#!/usr/bin/env python3
"""One resident Q8 process. Check the pinned full response on every timed request."""
import argparse
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import select
import statistics
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build/nano-q8"
MODEL = ROOT / "models/cohere-transcribe-2.0-nano"
AUDIO = MODEL / "tests/audio/en_us-1852__row_000300.wav"
REF = ROOT / "benchmarks/runs/native/cpu-pack-143.jsonl"
CPU = next(p.parent / "temp" for p in Path("/sys/class/thermal").glob("thermal_zone*/type")
           if p.read_text().strip() == "x86_pkg_temp")
THROTTLE = Path("/sys/devices/system/cpu/cpu0/thermal_throttle/package_throttle_count")


def monitor():
    lib = ct.CDLL("libnvidia-ml.so.1")
    dev = ct.c_void_p()

    def call(fn, *args):
        status = getattr(lib, fn)(*args)
        if status:
            raise RuntimeError(f"{fn} status {status}")

    call("nvmlInit_v2")
    call("nvmlDeviceGetHandleByIndex_v2", 0, ct.byref(dev))

    def sample():
        temp, clock, mem = ct.c_uint(), ct.c_uint(), (ct.c_uint64 * 3)()
        call("nvmlDeviceGetTemperature", dev, 0, ct.byref(temp))
        call("nvmlDeviceGetClockInfo", dev, 1, ct.byref(clock))
        call("nvmlDeviceGetMemoryInfo", dev, ct.byref(mem))
        return dict(cpu_c=int(CPU.read_text())/1000, gpu_c=temp.value, sm_mhz=clock.value,
                    free_mib=mem[1] >> 20, used_mib=mem[2] >> 20, throttle=int(THROTTLE.read_text()))
    return sample


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("label")
    ap.add_argument("--build", action="store_true", help="incrementally rebuild the Q8 binary before this screen")
    ap.add_argument("--warm", type=int, default=4)
    ap.add_argument("--output", type=Path, default=ROOT/"benchmarks/runs/native/cuda-q8-152.jsonl")
    args = ap.parse_args()
    if args.warm < 1:
        ap.error("need at least one warm request")
    ref = next(r for r in map(json.loads, REF.read_text().splitlines()) if r["type"] == "sample")
    req = dict(audio=str(AUDIO), language="en", mode="verbatim", timing="boundary")
    line = (json.dumps(req)+"\n").encode()
    binary = BUILD / "nano"
    paced = ["uclampset", "-M", "128", "taskset", "-c", "0", "nice", "-n", "10"]
    cmd = paced + [str(binary),
           "--device", "cuda", "--threads", "1", "--model", str(MODEL), "--cuda-q8",
           str(BUILD/"nano-q8.safetensors"), "--jsonl"]
    env = {k: v for k, v in os.environ.items() if not k.startswith("NANO_")}
    env["OPENBLAS_NUM_THREADS"] = "1"
    sample = monitor()
    if args.build:
        subprocess.run(paced + ["cmake", "--build", str(BUILD), "--target", "nano", "-j1"],
                       check=True)
    start = sample()
    if start["cpu_c"] >= 80 or start["gpu_c"] >= 80 or start["free_mib"] < 1000:
        raise RuntimeError(f"preflight {start}")
    log = dict(label=args.label, binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
               request=req, start=start, samples=[])
    proc = subprocess.Popen(cmd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for i in range(args.warm+1):
            checks = [sample()]
            t = time.monotonic()
            hot = None
            proc.stdin.write(line)
            proc.stdin.flush()
            while not select.select([proc.stdout], [], [], 0.04)[0]:
                v = sample()
                checks.append(v)
                now = time.monotonic()
                hot = (hot or now) if v["cpu_c"] >= 98 else None
                if (now-t > 20 or v["cpu_c"] > 100 or (hot and now-hot > .15)
                        or v["gpu_c"] > 83 or v["free_mib"] < 250):
                    raise RuntimeError(f"guard {v}")
            raw = proc.stdout.readline()
            ms = (time.monotonic()-t)*1000
            checks.append(sample())
            row = json.loads(raw)
            ok = (row.get("text") == ref["text"] and row.get("chunks") == ref["chunks"]
                  and len(row["chunks"]) == 41 and not row["alignment_error"]
                  and row["device"] == "cuda" and row["weights"] == "nano.cuda.q8_0.v1"
                  and row["audio_seconds"] == 25.68 and row["audio_chunks"] == 1
                  and row["cuda_boundary_chunks"] == 1 and row["experimental_overlap_pairs"] == 0)
            log["samples"].append(dict(warm=bool(i), ms=ms, exact=ok, telemetry=checks, result=row))
            if not ok:
                raise RuntimeError(f"request {i} failed full-output check")
        proc.stdin.close()
        if proc.wait(timeout=10):
            raise RuntimeError("Q8 process failed")
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        log["dispatch"] = proc.stderr.read().decode().splitlines()
        with args.output.open("a") as f:
            f.write(json.dumps(log, ensure_ascii=False)+"\n")
    if not any(f"handoffs={args.warm+1} " in s for s in log["dispatch"]):
        raise RuntimeError(log["dispatch"])
    warm = log["samples"][1:]
    ms = statistics.median(r["ms"] for r in warm)
    stages = {k: round(statistics.median(r["result"]["stages_s"][k] for r in warm)*1000, 2)
              for k in warm[0]["result"]["stages_s"]}
    print(args.label, "warm_ms", [round(r["ms"],2) for r in warm], "median", round(ms,2),
          "RTFx", round(25680/ms,2), "all_exact", len(warm)+1, "stages_ms", stages,
          "warm_throttles", warm[-1]["telemetry"][-1]["throttle"]-warm[0]["telemetry"][0]["throttle"])


if __name__ == "__main__":
    main()
