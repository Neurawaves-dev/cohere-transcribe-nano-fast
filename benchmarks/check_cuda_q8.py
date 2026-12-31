#!/usr/bin/env python3
"""Check the CUDA Q8 pack, graph reuse, and pinned full-timing output. No timing runs."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile
import wave

import numpy as np

from convert_gguf_native import DEFAULT_CONTRACT, DEFAULT_GGUF, GGUFReader, build_plan, load_contract
from pack_cuda_q8 import FORMAT

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/cohere-transcribe-2.0-nano"
AUDIO = MODEL / "tests/audio/en_us-1852__row_000300.wav"
REFERENCE = ROOT / "benchmarks/runs/native/cpu-pack-143.jsonl"
BUILD = ROOT / "build/nano-q8"
Q8_PACK_BYTES = 469319680
SM75 = False


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def verify_pack(source, pack):
    """Invert both physical layouts and compare every code and half-scale bit."""
    reader = GGUFReader(source)
    try:
        with pack.open("rb") as f:
            size, = struct.unpack("<Q", f.read(8))
            require(0 < size <= 1 << 24, "bad header size")
            header = json.loads(f.read(size))
            require(header.pop("__metadata__")["format"] == FORMAT, "bad format")
            matrices = elements = 0

            def plane(name, dtype):
                item = header.pop(name)
                begin, end = item["data_offsets"]
                require(f.tell() == 8 + size + begin, name + " offset")
                return np.frombuffer(f.read(end - begin), dtype=dtype).reshape(item["shape"])

            for item in build_plan(reader, load_contract(DEFAULT_CONTRACT)):
                key = item["name"]
                if not item["source"]:
                    continue
                if item["source_type"] != 8:
                    target = plane(key, "<f4")
                    original, _, _ = reader.read_tensor(item["source"])
                    require(np.array_equal(target.ravel(), original), key)
                    continue
                n, k = item["shape"][:2]
                q = plane(key, "u1")
                d = plane(key + ".scale", "<u2")
                if q.ndim == 3:
                    q, d = q.transpose(1, 0, 2), d.T
                reader.file.seek(reader.data_start + item["source_offset"])
                raw = np.fromfile(reader.file, dtype="u1", count=n*k//32*34).reshape(n, k//32, 34)
                require(np.array_equal(q.reshape(n, k//32, 32), raw[:, :, 2:]), key + " codes")
                require(np.array_equal(d, raw[:, :, :2].copy().view("<u2")[:, :, 0]), key + " scales")
                matrices += 1
                elements += n*k
            require(not header and not f.read(1), "extra pack data")
            require((matrices, elements) == (335, 441712640), "incomplete Nano Q8 pack")
            print(f"pack matched {matrices} matrices, {elements} codes and {elements//32} scales", flush=True)
    finally:
        reader.close()


def run_requests(binary, pack, requests, **overrides):
    env = {k: v for k, v in os.environ.items() if not k.startswith("NANO_")}
    env.update(OPENBLAS_NUM_THREADS="1", **overrides)
    if SM75:
        env["NANO_CUDA_SM75"] = "1"
    result = subprocess.run([str(binary), "--model", str(MODEL), "--cuda-q8", str(pack),
                             "--threads", "1", "--device", "cuda", "--jsonl"],
                            env=env, text=True, capture_output=True, timeout=60,
                            input="".join(json.dumps(r)+"\n" for r in requests))
    require(result.returncode == 0, result.stderr)
    rows = [json.loads(line) for line in result.stdout.splitlines()]
    require(len(rows) == len(requests), "missing reply")
    for row in rows:
        require("error" not in row, str(row.get("error")))
        require(row["device"] == "cuda" and row["weights"] == FORMAT, "unexpected dispatch")
        require(row["alignment_error"] is None, "alignment failed")
    return rows, result.stderr


def check_word_times(row, where, expected_text=None):
    words = row["chunks"]
    if expected_text is not None:
        require([word["text"] for word in words] == expected_text, where + " word list mismatch")
    previous_start = previous_end = 0.0
    duration = row["audio_seconds"]
    for word in words:
        times = word.get("timestamp")
        require(isinstance(times, list) and len(times) == 2, where + " malformed timestamp")
        start, end = times
        require(np.isfinite(start) and np.isfinite(end) and 0 <= start <= end <= duration + 1e-5,
                where + " timestamp outside audio")
        require(start >= previous_start and end >= previous_end, where + " non-monotonic timestamps")
        previous_start, previous_end = start, end


def verify_legacy_overlap(binary, pack, request, ref):
    rows, _ = run_requests(binary, pack, [request, request], NANO_CUDA_Q8_GRAPH="1",
                           NANO_CUDA_Q8_BOUNDARY="0", NANO_CUDA_BOUNDARY_OVERLAP="1")
    require([row["cuda_boundary_chunks"] for row in rows] == [0, 0],
            "legacy fallback unexpectedly used resident boundaries")
    require([row["experimental_overlap_pairs"] for row in rows] == [0, 4],
            "legacy overlap fallback did not run on the warm request")
    for row in rows:
        require(row["text"] == ref["text"] and row["chunks"] == ref["chunks"],
                "legacy overlap changed pinned output")
        check_word_times(row, "legacy overlap", [word["text"] for word in ref["chunks"]])
    print("NANO_CUDA_Q8_BOUNDARY=0 preserved exact pinned boundary output and used four overlap pairs")


def verify_short_prefixes(binary, pack):
    with tempfile.TemporaryDirectory(prefix="nano-q8-short-") as name:
        directory = Path(name)
        with wave.open(str(AUDIO), "rb") as source:
            pcm, params = source.readframes(source.getnframes()), source.getparams()
        frame_bytes = params.nchannels * params.sampwidth
        request_base = dict(mode="verbatim", language="en", timing="boundary", max_new_tokens=5)
        for frames in (33, 129):
            prefix = pcm[:frames * 1280 * frame_bytes]
            path = directory / f"{frames}.wav"
            with wave.open(str(path), "wb") as audio:
                audio.setparams(params._replace(nframes=len(prefix) // frame_bytes))
                audio.writeframes(prefix)
            request = dict(request_base, audio=str(path))
            resident, _ = run_requests(binary, pack, [request], NANO_CUDA_Q8_GRAPH="1",
                                       NANO_CUDA_Q8_BOUNDARY="1")
            fallback, _ = run_requests(binary, pack, [request, request], NANO_CUDA_Q8_GRAPH="1",
                                       NANO_CUDA_Q8_BOUNDARY="0", NANO_CUDA_BOUNDARY_OVERLAP="1")
            resident = resident[0]
            require(resident["cuda_boundary_chunks"] == 1 and resident["experimental_overlap_pairs"] == 0,
                    f"{frames}-frame resident route missing")
            require([row["cuda_boundary_chunks"] for row in fallback] == [0, 0] and
                    [row["experimental_overlap_pairs"] for row in fallback] == [0, 4],
                    f"{frames}-frame legacy overlap route missing")
            require((resident["text"], resident["chunks"]) ==
                    (fallback[1]["text"], fallback[1]["chunks"]),
                    f"{frames}-frame boundary routes differ")
            for row in [resident, *fallback]:
                check_word_times(row, f"{frames}-frame prefix")
            require((fallback[0]["text"], fallback[0]["chunks"]) ==
                    (fallback[1]["text"], fallback[1]["chunks"]),
                    f"{frames}-frame warm overlap changed output")
        print("resident and legacy boundary routes matched on 33- and 129-frame pinned prefixes")


def verify_truncated_pack(binary, pack):
    with pack.open("rb") as source:
        prefix = source.read(8)
        header_size, = struct.unpack("<Q", prefix)
        header = source.read(header_size)
    require(len(header) == header_size, "incomplete source pack header")
    logical_size = pack.stat().st_size - 1
    header_end = 8 + header_size
    require(logical_size - header_end > Q8_PACK_BYTES, "source pack too small for late truncation")
    with tempfile.TemporaryDirectory(prefix="nano-q8-truncated-") as name:
        damaged = Path(name) / "late-truncated.safetensors"
        # The sparse payload passes the pack-size gate and reaches the final schema field
        # after the large matrices have crossed the loader's staging window.
        with damaged.open("wb") as target:
            target.write(prefix)
            target.write(header)
            target.truncate(logical_size)
        require(damaged.stat().st_size == logical_size, "bad sparse fixture size")
        env = {k: v for k, v in os.environ.items() if not k.startswith("NANO_")}
        env["OPENBLAS_NUM_THREADS"] = "1"
        if SM75:
            env["NANO_CUDA_SM75"] = "1"
        result = subprocess.run([str(binary), "--model", str(MODEL), "--cuda-q8", str(damaged),
                                 "--threads", "1", "--device", "cuda", "--jsonl"],
                                env=env, text=True, capture_output=True, timeout=60,
                                stdin=subprocess.DEVNULL)
        require(result.returncode != 0, "late-truncated CUDA Q8 pack was accepted")
        require(not result.stdout.strip(), "model output was published for truncated CUDA Q8 pack")
        require("CUDA Q8_0 matrices=" not in result.stderr,
                "CUDA Q8 publication trace emitted for truncated pack")
        require("Invalid CUDA Q8 field" in result.stderr, result.stderr)
    print("late-truncated CUDA Q8 pack rejected before model output")


def verify_runtime(binary, pack):
    ref = next(r for r in map(json.loads, REFERENCE.read_text().splitlines()) if r["type"] == "sample")
    request = dict(audio=str(AUDIO), mode="verbatim", language="en", timing="boundary")
    # Exercise capped prefixes, CTC-only alignment, text-only dispatch, and supplied-text alignment.
    requests = [request, dict(request, max_new_tokens=1, timing="none"),
                dict(request, max_new_tokens=5, timing="none"), request,
                dict(request, timing="ctc"), dict(request, timing="none"),
                dict(request, align=ref["text"]),
                dict(request, timing="ctc", align=ref["text"])]
    outputs = []
    ref_word_text = [word["text"] for word in ref["chunks"]]
    for graph in ("1", "0"):
        rows, trace = run_requests(binary, pack, requests, NANO_CUDA_Q8_GRAPH=graph,
                                   NANO_CUDA_Q8_BOUNDARY="1")
        for i, row in enumerate(rows):
            if i in (0, 3, 6):
                require(row["text"] == ref["text"] and row["chunks"] == ref["chunks"],
                        "pinned boundary output mismatch")
                require(len(row["chunks"]) == 41, "incomplete word list")
                check_word_times(row, "pinned boundary", ref_word_text)
            elif i in (4, 7):
                require(row["text"] == ref["text"] and len(row["chunks"]) == 41,
                        "CTC output incomplete")
                check_word_times(row, "CTC", ref_word_text)
            elif i == 5:
                require(row["text"] == ref["text"] and not row["chunks"], "text-only output mismatch")
            else:
                require(not row["chunks"] and ref["text"].startswith(row["text"]), "invalid prefix")
        require([rows[i]["cuda_boundary_chunks"] for i in (0, 3, 6)] == [1, 1, 1],
                "resident boundary path missing")
        require([rows[i]["experimental_overlap_pairs"] for i in (0, 3, 6)] == [0, 0, 0],
                "resident boundary path used legacy overlap")
        require(all(rows[i]["cuda_boundary_chunks"] == 0 and rows[i]["experimental_overlap_pairs"] == 0
                    for i in (1, 2, 4, 5, 7)), "unexpected boundary dispatch")
        require((rows[4]["text"], rows[4]["chunks"]) == (rows[7]["text"], rows[7]["chunks"]),
                "decoded and supplied CTC alignment differ")
        require(len(rows[1]["text"]) < len(rows[2]["text"]) < len(ref["text"]), "generation limit ignored")
        require("CUDA Q8_0 matrices=335 weight_bytes=469319680 " in trace, "missing packed weights")
        stats = re.search(r"captures=(\d+) replays=(\d+) token_reads=(\d+) handoffs=(\d+)", trace)
        require(stats, "missing Q8 decoder trace")
        captures, replays, reads, handoffs = map(int, stats.groups())
        if SM75:
            require("CUDA SM75 requested=all " in trace and "prompt_groups=6 " in trace, trace)
        require(handoffs == 6 and reads > 0, "encoder handoff or token reads missing")
        require((captures == 2 and replays > 100) if graph == "1" else (captures == replays == 0),
                "incorrect graph dispatch or cache reuse")
        outputs.append([(r["text"], r["chunks"]) for r in rows])
        print(f"graph={graph} {stats.group(0)}", flush=True)
    require(outputs[0] == outputs[1], "eager and graph results differ")
    verify_legacy_overlap(binary, pack, request, ref)
    verify_short_prefixes(binary, pack)
    print("graph/eager, resident/legacy, CTC, text-only and forced boundary checks passed")


def verify_shapes(binary, pack):
    """Synthetic control-flow test. Force all four self-attention buckets with EOS disabled."""
    with tempfile.TemporaryDirectory(prefix="nano-q8-shapes-") as name:
        directory = Path(name)
        for filename in ("config.json", "processor_config.json", "tokenizer.json"):
            (directory / filename).symlink_to(MODEL / filename)
        config = json.loads((MODEL / "generation_config.json").read_text())
        config["eos_token_id"] = -1  # test-only sentinel, never a possible argmax
        (directory / "generation_config.json").write_text(json.dumps(config))
        with wave.open(str(AUDIO), "rb") as source:
            pcm, params = source.readframes(source.getnframes()), source.getparams()
        requests = []
        # Same graph bucket with different exact frame counts, 32-row tails,
        # different cross buckets, then a return to an earlier cached shape.
        for frames in (32, 33, 129, 321, 33):
            path = directory / f"{frames}.wav"
            with wave.open(str(path), "wb") as audio:
                audio.setparams(params)
                audio.writeframes(pcm[:frames * 1280 * 2])
            requests.append(dict(audio=str(path), timing="none", mode="verbatim", language="en",
                                 max_new_tokens=506 if frames == 321 else 7))
        outputs = []
        for graph in ("1", "0"):
            env = {k: v for k, v in os.environ.items() if not k.startswith("NANO_")}
            env.update(OPENBLAS_NUM_THREADS="1", NANO_CUDA_Q8_GRAPH=graph)
            if SM75:
                env["NANO_CUDA_SM75"] = "1"
            result = subprocess.run([str(binary), "--model", str(directory), "--cuda-q8", str(pack),
                                     "--threads", "1", "--device", "cuda", "--jsonl"],
                                    env=env, text=True, capture_output=True, timeout=60,
                                    input="".join(json.dumps(r)+"\n" for r in requests))
            require(result.returncode == 0, result.stderr)
            rows = [json.loads(line) for line in result.stdout.splitlines()]
            require(len(rows) == len(requests) and all("text" in r for r in rows), result.stdout[:300])
            texts = [r["text"] for r in rows]
            require(texts[1] == texts[-1], "stale cache after context switch")
            if graph == "1":
                # Two graphs each for cross buckets 1 and 2, five for bucket 3.
                # One prefill replay replaces five single-position replays per request.
                expected = 539 if SM75 else 559
                require(f"captures=9 replays={expected} " in result.stderr, result.stderr)
                if SM75:
                    require("prompt_groups=5 " in result.stderr, result.stderr)
                    print("SM75 grouped prefill, 9 captures and 539 replays")
            if SM75:
                # Match the stock control even at the synthetic 512-position limit.
                del env["NANO_CUDA_SM75"]
                control = subprocess.run(result.args, env=env, text=True, capture_output=True, timeout=60,
                                         input="".join(json.dumps(r)+"\n" for r in requests))
                require(control.returncode == 0, control.stderr)
                require([json.loads(r)["text"] for r in control.stdout.splitlines()] == texts,
                        "SM75 output changed at a shape boundary")
            outputs.append(texts)
        require(outputs[0] == outputs[1], "graph mismatch at a shape boundary")
        print("shape stress passed, including the 512-position context and graph reuse after shape changes")
    verify_truncated_pack(binary, pack)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=BUILD / "nano")
    parser.add_argument("--pack", type=Path, default=BUILD / "nano-q8.safetensors")
    parser.add_argument("--gguf", type=Path, default=DEFAULT_GGUF)
    parser.add_argument("--pack-only", action="store_true")
    parser.add_argument("--shapes", action="store_true", help="also run synthetic cursor and frame-tail checks")
    parser.add_argument("--sm75", action="store_true", help="require the opt-in SM75 packed kernels")
    parser.add_argument("--asset-root", type=Path, default=ROOT, help="checkout with the public model fixtures")
    args = parser.parse_args()
    SM75 = args.sm75
    MODEL = args.asset_root / "models/cohere-transcribe-2.0-nano"
    AUDIO = MODEL / "tests/audio/en_us-1852__row_000300.wav"
    verify_pack(args.gguf, args.pack)
    if not args.pack_only:
        verify_runtime(args.binary, args.pack)
        if args.shapes:
            verify_shapes(args.binary, args.pack)
