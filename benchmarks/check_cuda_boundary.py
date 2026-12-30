#!/usr/bin/env python3
"""Check saved CUDA boundary evidence without loading a model or running inference."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from statistics import median

LOGS = Path(__file__).resolve().parent / "runs" / "native"
MODEL = "4b59b6cec716eb988ac7e2e519293d42c5ddd6c615f58914849508f6d2bedc14"
CLIP = "f9dbd1282c3e26246abb4b1e90c617fbfb2505561081b5acc872a2d698aa2039"
REFERENCE = "ba7ddd3589db7c6be69847565aec9112514389390e5786f9d63624b88ae77b7d"
NAME = "en_us-1852__row_000300"
RAW = 2568 * (128 + 4 * 256) * 4
HIDDEN = 2568 * 256 * 4 * 4


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_trials(path):
    groups = {}
    for row in map(json.loads, path.read_text().splitlines()):
        groups.setdefault(row["trial"], []).append(row)
    return groups


def check_trial(rows, ref, arm, chain, verify=False, lt=0, bridge=False, profile=False):
    name = rows[0]["trial"]
    count = 1 if verify else 3
    expected = ["setup"] + ["sample"] * count + ["dispatch", "finish"]
    require([row.get("type") for row in rows] == expected, name + " incomplete")
    setup, *samples, dispatch, _ = rows
    for k, v in dict(model_sha256=MODEL, audio_sha256=CLIP, reference_sha256=REFERENCE,
                     device="cuda", threads=1, gpu_one_host_cpu=True, uclamp_child_max=128,
                     sample=NAME, order=arm, pause_C=None, guard_s=20).items():
        require(setup[k] == v, f"{name}: setup {k}")
    candidate = arm == "B" or verify or bridge
    switch = "verify" if verify else str(int(candidate))
    flags = [f"NANO_LT_SELECT={lt}", f"NANO_CUDA_BOUNDARY_PATCHES={switch}"]
    if chain:
        flags.append(f"NANO_CUDA_BOUNDARY_CHAIN={'0' if bridge else switch}")
    if profile:
        flags.append("NANO_PROFILE_CUDA=1")
        require(any(t.startswith("SESSPROF tokens=65 ") for t in dispatch["trace"]),
                name + " decoder continuation not observed")
    require(dispatch["flags"] == flags and dispatch["arm"] == arm, name + " flags")
    trace = dispatch["trace"]
    require(any('CUDA linear device="NVIDIA GeForce GTX 1650 Ti" sm=75 ' in t for t in trace),
            name + " wrong device")
    patch_trace = [t for t in trace if t.startswith("CUDA boundary patches")]
    chain_trace = [t for t in trace if t.startswith("CUDA boundary chain")]
    paired = chain and candidate and not bridge
    # Checking a chain executes the reference path too: four extra patch expansions.
    extra = paired and verify
    n = ((5 + 4 * extra) * count)
    raw = (RAW + HIDDEN * extra) * count
    expected_patches = [f"CUDA boundary patches calls={n} raw_h2d={raw} avoided_h2d={4 * raw}"]
    require(patch_trace == (expected_patches if candidate else []), name + " patch coverage")
    expected_chain = [f"CUDA boundary chain calls={4 * count} fallbacks=0 hidden_roundtrip={2 * HIDDEN * count}"]
    require(chain_trace == (expected_chain if paired else []), name + " chain coverage")
    for i, r in enumerate(samples):
        data, metrics = r["data"], r["timestamp_metrics"]
        require(r["rep"] == i and r["arm"] == arm and r["pauses"] == 0 and r["paused_s"] == 0,
                name + " request order or pauses")
        require(data["input"].endswith("/" + NAME + ".wav") and data["audio_chunks"] == 1
                and data["audio_seconds"] == 25.68 and data["threads"] == 1 and data["device"] == "cuda",
                name + " source or device")
        require(not data["alignment_error"] and data["text"] == ref["text"]
                and data["chunks"] == ref["chunks"] and len(data["chunks"]) == 41
                and r["exact_text"] and r["exact_chunks"] and metrics["timestamps_valid"]
                and metrics["timestamps_monotonic"], name + " parity")
        require(0 < r["seconds"] < setup["guard_s"] and abs(r["rtfx"] - 25.68 / r["seconds"]) < 1e-8
                and r["stages_s"] == data["stages_s"], name + " timing")
        if i:
            require(r["throttle_before_after"][0] == r["throttle_before_after"][1],
                    name + " throttle during warm request")
    return setup["binary_sha256"], samples[1:]


def report(trials, ref, verify_name, verify_arm, names, chain=False):
    digest, _ = check_trial(trials[verify_name], ref, verify_arm, chain, verify=True)
    by_arm = {"A": [], "B": []}
    for arm, name in zip("ABBA", names, strict=True):
        actual, warm = check_trial(trials[name], ref, arm, chain)
        require(actual == digest, name + " binary mismatch")
        by_arm[arm] += warm
    print(verify_name, digest)
    for label, get in (("wall ms", lambda x: x["seconds"] * 1000), ("RTFx", lambda x: x["rtfx"]),
                       ("alignment ms", lambda x: x["stages_s"]["alignment"] * 1000),
                       ("encoder ms", lambda x: x["stages_s"]["encoder"] * 1000),
                       ("decoder ms", lambda x: x["stages_s"]["decoder"] * 1000)):
        a, b = [[get(x) for x in by_arm[arm]] for arm in "AB"]
        print(f"{label}: median {median(a):.4f} -> {median(b):.4f} ({100 * (median(b) / median(a) - 1):+.2f}%),"
              f" min {min(a):.4f} -> {min(b):.4f}, max {max(a):.4f} -> {max(b):.4f}")
    return digest


def main():
    raw = (LOGS / "cpu-pack-143.jsonl").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == REFERENCE, "reference changed")
    ref = next(r for r in map(json.loads, raw.splitlines()) if r["type"] == "sample")
    first = read_trials(LOGS / "gpu-backends-145.jsonl")
    d = report(first, ref, "boundary-verify", "A",
               ["boundary-a1", "boundary-b1-run", "boundary-b2", "boundary-a2"])
    for arm in "BA":
        h, _ = check_trial(first["boundary-lt2-" + arm.lower()], ref, arm, False, lt=2)
        require(h == d, "selector screen binary mismatch")
    second = read_trials(LOGS / "cuda-boundary-146.jsonl")
    report(second, ref, "pair-verify-run", "B",
           ["pair-a1", "pair-b1-run", "pair-b2-final", "pair-a2-final"], chain=True)
    fixed = read_trials(LOGS / "cuda-cross-v-147.jsonl")
    h, _ = check_trial(fixed["crossv-verify"], ref, "B", True, verify=True, profile=True)
    require(h == fixed["crossv-source"][-1]["sha256"]["build/entry-144-session/crossv/nano"],
            "corrected binary digest mismatch")
    for arm in "AB":
        digest, warm = check_trial(fixed["crossv-" + arm.lower()], ref, arm, True)
        require(digest == h, "corrected screen binary mismatch")
        print(f"corrected {arm} one-order check: warm median {median(x['seconds'] for x in warm) * 1000:.3f} ms,"
              f" {median(x['rtfx'] for x in warm):.3f}x")
    print("PASS: data, timing, exact transcript + 41 word records, flags, dispatch, same binary per comparison")


if __name__ == "__main__":
    main()
