"""Check the archived Entry 148 controls and results without running CUDA."""
import collections
import hashlib
import json
import math
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "runs/native/cuda-boundary-overlap-148.jsonl"
REF = ROOT / "runs/native/cpu-pack-143.jsonl"
runs = collections.defaultdict(list)
for line in RAW.read_text().splitlines():
    record = json.loads(line)
    runs[record["run"]].append(record)
reference = next(r for r in map(json.loads, REF.read_text().splitlines()) if r["type"] == "sample")
digest = hashlib.sha256(REF.read_bytes()).hexdigest()

parity = runs["matrix-parity"]
assert {r["name"] for r in parity} == {"mel", "encoder", "ctc_state", "boundary_state", "boundary_logits"}
assert len(parity) == 5
for r in parity:
    assert r["bytes"] > 0 and r["bytes"] % 4 == 0 and r["a_sha256"] == r["b_sha256"]

times = {"A": [], "B": []}
identity = None
for label, order, requests, timed in [
    ("overlap-parity3", "AB", 2, False), ("overlap-timed-AB", "AB", 3, True),
    ("overlap-timed-BA", "BA", 3, True),
]:
    setup, *rest, finish = runs[label]
    assert setup["type"] == "setup" and finish["type"] == "finish"
    assert setup["order"] == order and setup["device"] == "cuda" and setup["threads"] == 1
    assert setup["reference_sha256"] == digest
    ids = tuple(setup[k] for k in ("binary_sha256", "audio_sha256", "model_sha256"))
    if identity is None:
        identity = ids
    assert identity == ids
    samples = [r for r in rest if r["type"] == "sample"]
    assert [(r["arm"], r["rep"]) for r in samples] == [(a, i) for a in order for i in range(requests)]
    dispatch = [r for r in rest if r["type"] == "dispatch"]
    assert [r["arm"] for r in dispatch] == list(order)
    for r in dispatch:
        assert any("GTX 1650 Ti" in s for s in r["trace"])
        assert any(f"chain calls={requests*4 if timed else (12 if r['arm']=='A' else 8)} fallbacks=0" in s for s in r["trace"])
    for r in samples:
        d = r["data"]
        assert d["text"] == reference["text"] and d["chunks"] == reference["chunks"]
        assert d["audio_seconds"] == 25.68 and d["audio_chunks"] == 1 and not d["alignment_error"]
        assert d["device"] == "cuda" and d["threads"] == 1 and len(d["chunks"]) == 41
        assert d["experimental_overlap_pairs"] == (4 if r["arm"] == "B" and r["rep"] else 0)
        assert not r["pauses"] and not r["paused_s"]
        assert math.isclose(r["rtfx"], 25.68 / r["seconds"], rel_tol=1e-12)
        if timed and r["rep"]:
            assert r["throttle_before_after"][0] == r["throttle_before_after"][1]
            times[r["arm"]].append(r["seconds"])
    if timed:
        groups = [[r["seconds"] for r in samples if r["arm"] == arm and r["rep"]] for arm in "AB"]
        print(f"{order}: {median(groups[0])*1000:.3f} -> {median(groups[1])*1000:.3f} ms")
a, b = (median(times[k]) for k in "AB")
print(f"Warm median {a*1000:.3f} -> {b*1000:.3f} ms; {25.68/a:.3f} -> {25.68/b:.3f} RTFx ({(a/b-1)*100:+.2f}%)")
print("All 16 replies exact; five recorded FP32 dump pairs match.")
