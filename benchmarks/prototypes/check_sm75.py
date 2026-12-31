#!/usr/bin/env python3
"""Same-binary SM75 parity checks using the 28 public fixtures. No timing claims."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import wave

ROOT = Path(__file__).resolve().parents[2]
MODEL = Path("models/cohere-transcribe-2.0-nano")
PACK_SHA = "0a39d7f4e14a09cceef2f210729dce565c4c9af5a35e02314d5f33f362ddd165"


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def fixtures(asset_root):
    manifest = json.loads(
        (ROOT / "benchmarks/manifests/cohere-nano-local-28.json").read_text()
    )
    metadata = asset_root / manifest["source_samples_json"]
    require(
        digest(metadata) == manifest["source_samples_json_sha256"],
        "sample metadata changed",
    )
    samples = {s["sample_id"]: s for s in json.loads(metadata.read_text())["samples"]}
    require(len(manifest["samples"]) == 28, "expected the public 28")
    for row in manifest["samples"]:
        name = row["sample_id"]
        path = asset_root / row["audio_path"]
        require(
            digest(path) == row["audio_sha256"] == samples[name]["audio_sha256"], name
        )
        expected = samples[name]["outputs"]["verbatim"]["transcript"]
        yield (
            name,
            dict(audio=str(path), language=row["language"], mode="verbatim"),
            expected,
        )


def extra_cases(directory, english):
    with wave.open(english["audio"], "rb") as source:
        pcm = source.readframes(source.getnframes())
        params = source.getparams()
        require(params[:3] == (1, 2, 16000), "unexpected English audio format")
    for name, data in [
        ("silence", bytes(32000)),
        ("tail-65", pcm[: 65 * 2560]),
        ("tail-129", pcm[: 129 * 2560]),
        ("35s", (pcm * 2)[: 35 * 32000]),
        ("multi", pcm * 2),
    ]:
        path = directory / (name + ".wav")
        with wave.open(str(path), "wb") as target:
            target.setparams(params)
            target.writeframes(data)
        timing = "none" if name == "silence" else "boundary"
        yield name, dict(english, audio=str(path), timing=timing), None
    yield "malformed", {}, None
    yield "again", dict(english, timing="boundary"), None


def run(binary, model, pack, mode, graph, cases, output, controls=None, expected_mode=None):
    env = {k: v for k, v in os.environ.items() if not k.startswith("NANO_")}
    env.update(OPENBLAS_NUM_THREADS="1", NANO_CUDA_Q8_GRAPH=str(graph))
    if mode is not None:
        env["NANO_CUDA_SM75"] = mode
    if controls:
        env.update(controls)
    requests = "".join(
        json.dumps(dict(req, progress_id=name)) + "\n" for name, req, _ in cases
    )
    proc = subprocess.run(
        [
            binary,
            "--device",
            "cuda",
            "--threads",
            "1",
            "--model",
            model,
            "--cuda-q8",
            pack,
            "--jsonl",
            "--progress",
        ],
        text=True,
        input=requests,
        capture_output=True,
        env=env,
        timeout=150,
        check=True,
    )
    rows = [json.loads(line) for line in proc.stdout.splitlines()]
    require(len(cases) == len(rows), "lost request")
    events = {}
    start = []
    for line in proc.stderr.splitlines():
        if line.startswith("NANO_PROGRESS "):
            event = json.loads(line.removeprefix("NANO_PROGRESS "))
            require(
                event["protocol"] == "nano-progress-v1", "unexpected progress protocol"
            )
            if "request_id" in event:
                events.setdefault(event["request_id"], []).append(event)
            else:
                start.append(event["phase"])
    require(start[:2] == ["load", "ready"], "missing startup progress")
    trace = next(
        (line for line in proc.stderr.splitlines() if line.startswith("CUDA SM75 ")), ""
    )
    requested_mode = mode
    if expected_mode is not None:
        mode = expected_mode
        selection = next((line for line in proc.stderr.splitlines()
                          if line.startswith("CUDA selected device=")), "")
        require(selection and "sm=75 " in selection, "expected selected SM75 device")
        require('requested=auto mode=all reason="qualified device default"' in selection,
                "auto dispatch did not select the qualified bundle")
        print(json.dumps(dict(type="selection", dispatch=selection)), file=output)
    if mode in ("1", "norm", "r4", "warp", "self", "gelu", "proj", "prompt"):
        require(trace, "missing dispatch evidence")
        if mode in ("1", "norm"):
            require(re.search(r"norm_submissions=[1-9]", trace), trace)
        if mode in ("1", "r4"):
            require(re.search(r"r4_calls_by_frames=[1-9]", trace), trace)
        if mode in ("1", "warp"):
            field = "warp_no_lt" if controls else "warp_calls"
            require(re.search(field + r"=[1-9]", trace), trace)
        for selector, field in {
            "self": "self_submissions",
            "gelu": "gelu_calls",
            "proj": "proj_submissions",
            "prompt": "prompt_groups",
        }.items():
            if mode in ("1", selector):
                require(re.search(field + r"=[1-9]", trace), trace)
        if mode == "1" and any(name == "35s" for name, _, _ in cases):
            require(re.search(r"warp_long=[1-9]", trace), trace)
            require(re.search(r"r4_short_tails=[1-9]", trace), trace)
    else:
        require(not trace, "unexpected experimental dispatch")
    label = {
        "mode": requested_mode,
        "expected_mode": expected_mode,
        "graph": graph,
        "controls": controls,
        "binary_sha256": digest(binary),
    }
    print(json.dumps(dict(type="process", dispatch=trace, **label)), file=output)
    results = {}
    for (name, req, expected), row in zip(cases, rows, strict=True):
        if name == "malformed":
            require(list(row) == ["error"], "malformed request accepted")
            results[name] = "rejected"
            continue
        require(
            row.get("device") == "cuda"
            and row.get("weights") == "nano.cuda.q8_0.v1"
            and row.get("threads") == 1
            and row.get("alignment_error") is None,
            (name, row.get("error")),
        )
        phases = [e["phase"] for e in events[name]]
        require("audio_ready" in phases and phases[-1] == "output", (name, phases))
        chunks = [e for e in events[name] if e["phase"] == "chunk_ready"]
        require(
            len(chunks) == row["audio_chunks"] == (2 if name == "multi" else 1), name
        )
        if "align" not in req:
            require(phases.count("decoder") == len(chunks), name)
            require(all("text" in event for event in chunks), name)
            if len(chunks) == 1:
                require(chunks[0]["text"] == row["text"], name)
            else:
                require(
                    " ".join(c["text"] for c in chunks if c["text"]) == row["text"],
                    name,
                )
        else:
            require("decoder" not in phases and req["align"] == row["text"], name)
        require(
            bool(row["chunks"])
            == (req["timing"] != "none" and bool(row["text"].strip())),
            name,
        )
        for word in row["chunks"]:
            left, right = word["timestamp"]
            require(0 <= left <= right <= row["audio_seconds"] + 1e-5, name)
        observed = {
            key: row[key]
            for key in (
                "text",
                "chunks",
                "audio_chunks",
                "audio_seconds",
                "alignment_error",
                "cuda_boundary_chunks",
            )
        }
        observed["progress_text"] = [event.get("text") for event in chunks]
        results[name] = observed
        print(
            json.dumps(
                dict(
                    type="sample",
                    case=name,
                    phases=phases,
                    observed=observed,
                    official_text=None if expected is None else expected == row["text"],
                ),
                ensure_ascii=False,
            ),
            file=output,
        )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--compiled-off", type=Path)
    parser.add_argument("--auto-gate", action="store_true",
                        help="Test the qualified automatic default vs explicit stock (28 boundary clips and focused other modes)")
    parser.add_argument("--asset-root", type=Path, required=True)
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.auto_gate and args.compiled_off is None:
        parser.error("--compiled-off is required except for --auto-gate")
    require(digest(args.pack) == PACK_SHA, "unexpected packed model")
    samples = list(fixtures(args.asset_root))
    model = args.asset_root / MODEL
    english = next(req for name, req, _ in samples if name == "en_us-1852__row_000300")
    with tempfile.TemporaryDirectory() as tmp, args.output.open("x") as output:
        cases = []
        for mode in ("none", "boundary", "ctc", "forced"):
            for name, req, expected in samples:
                opts = (
                    dict(timing=mode)
                    if mode != "forced"
                    else dict(timing="boundary", align=expected)
                )
                cases.append((mode + "/" + name, dict(req, **opts), expected))
        extras = list(extra_cases(Path(tmp), english))
        cases.extend(extras)
        if args.auto_gate:
            # Exercise the entire pinned multilingual boundary corpus, a representative
            # text/CTC/forced request and resident/shape/error cases without rerunning
            # the expensive historical per-selector qualification matrix.
            cases = [case for case in cases if case[0].startswith("boundary/") or
                     case[0].endswith("/en_us-1852__row_000300")] + extras
            stock = run(args.binary, model, args.pack, "0", 1, cases, output)
            auto = run(args.binary, model, args.pack, None, 1, cases, output,
                       expected_mode="1")
            require(stock == auto, "qualified automatic mode differs from explicit stock")
            count = sum(stock["boundary/" + name]["text"] == ref for name, _, ref in samples)
            print(json.dumps(dict(type="pass", gate="qualified_auto", cases=len(cases),
                                  boundary_matches=len(samples), official_boundary_text=count,
                                  pack_sha256=PACK_SHA)), file=output)
            print(f"PASS qualified auto vs stock: {len(cases)}/{len(cases)} cases; "
                  f"{len(samples)}/{len(samples)} boundary exact stock; {count}/{len(samples)} official texts")
            return
        stock = run(args.binary, model, args.pack, "0", 1, cases, output)
        require(
            stock["again"] == stock["boundary/en_us-1852__row_000300"],
            "stale stock state",
        )

        def verify(selector, graph, subset, binary=args.binary, controls=None, expected_mode=None):
            actual = run(
                binary, model, args.pack, selector, graph, subset, output, controls, expected_mode
            )
            mismatches = [name for name in actual if stock[name] != actual[name]]
            print(
                f"mode={selector} graph={graph} n={len(subset)} mismatch={mismatches}",
                flush=True,
            )
            require(not mismatches, "stock output changed")

        verify("1", 1, cases)
        focused = [
            case
            for case in cases
            if case[0].endswith(("en_us-1852__row_000300", "ar_eg-1672__row_000408"))
        ]
        verify("1", 0, focused + extras)
        verify(None, 1, focused, args.compiled_off)
        verify(None, 1, focused, expected_mode="1")
        for mode in ("r4", "warp", "norm", "self", "gelu", "proj", "prompt"):
            verify(mode, 1, focused)
        verify(
            "warp",
            1,
            [c for c in focused if c[0].startswith("boundary/")],
            controls={"NANO_CUDA_ATTN_LT": "0"},
        )
        counts = {
            mode: sum(
                stock[mode + "/" + name]["text"] == ref for name, _, ref in samples
            )
            for mode in ("none", "boundary", "ctc")
        }
        print(
            json.dumps(
                dict(
                    type="pass",
                    pack_sha256=PACK_SHA,
                    official_text=counts,
                    exact_per_mode=28,
                    extra_cases=len(extras),
                )
            ),
            file=output,
        )
        print("PASS same-binary exact parity. Official decoded texts", counts)


if __name__ == "__main__":
    main()
