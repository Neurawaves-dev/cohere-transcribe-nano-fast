#!/usr/bin/env python3
"""Serialized, balanced batch-one CUDA A/B experiment runner (no kernel code)."""
from __future__ import annotations

import argparse
import contextlib
import csv
import dataclasses
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import select
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time
import wave

from native_benchmark import public_path, validate_device
from official_benchmark import MODEL, ROOT, load_samples, sha256

SCHEMA = "nano.cuda.ab.v1"
ARMS = ("baseline", "candidate")
METADATA = (
    "config.json", "processor_config.json", "generation_config.json",
    "tokenizer.json", "tokenizer_config.json",
    "alignment_tokenizer/tokenizer.json", "alignment_tokenizer/tokenizer_config.json",
)
SOURCE_EXTENSIONS = {".c", ".cc", ".cpp", ".cu", ".h", ".hpp", ".cuh", ".cmake",
                     ".py", ".comp", ".jsonl", ".in", ".ptx"}
MAX_LINE = 32 * 1024 * 1024
ENV_PREFIXES = ("NANO_", "OPENBLAS_", "OMP_", "GOMP_", "MKL_", "CUDA_", "CUBLAS_", "NVIDIA_")


class GateError(RuntimeError):
    pass


def require(condition, message):
    if not condition:
        raise GateError(message)


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def number(value, *, positive=False):
    require(type(value) in (int, float) and math.isfinite(value)
            and (value > 0 if positive else value >= 0), "invalid timing or numeric metric")
    return float(value)


def source_identity(path):
    """Hash only explicitly selected source files (not an entire home/build tree)."""
    path = path.resolve()
    if path.is_file():
        files = [(path.name, sha256(path))]
    else:
        require(path.is_dir(), "source path must be a file or dedicated source directory")
        require(not (path / ".git").exists() and not (path / "models").exists(),
                "select a source subtree such as native/nano, not a repository root")
        files = []
        for root, dirs, names in os.walk(path, followlinks=False):
            dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d not in
                             {"build", "outputs", "models", "__pycache__", "node_modules"}
                             and not (Path(root) / d).is_symlink())
            for name in sorted(names):
                item = Path(root) / name
                if (item.suffix in SOURCE_EXTENSIONS or name in {"CMakeLists.txt", "Makefile"}) and item.is_file():
                    require(not item.is_symlink(), "source symlinks are not supported")
                    files.append((item.relative_to(path).as_posix(), sha256(item)))
        require(bool(files), "source directory contains no recognized source files")
    git = subprocess.run(["git", "-C", str(path if path.is_dir() else path.parent),
                          "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5)
    return {"path": public_path(path), "tree_sha256": digest(sorted(files)), "files": len(files),
            "git_head": git.stdout.strip() if git.returncode == 0 else None}


def executable_identity(argv, *, hash_arguments=True):
    executable = shutil.which(argv[0])
    if executable is None:
        raise GateError("arm executable not found")
    actual = [str(Path(executable).resolve()), *argv[1:]]
    file_digests = {}
    recorded = []
    for i, arg in enumerate(actual):
        path = Path(arg)
        if path.is_file():
            if i == 0 or hash_arguments:
                file_digests[str(i)] = sha256(path)
            recorded.append(public_path(path))
        elif path.is_absolute():
            recorded.append(public_path(path))
        else:
            recorded.append(arg)
    return actual, {"argv": recorded, "file_sha256": file_digests,
                    "binary_sha256": file_digests["0"]}


def environment(args):
    env = {k: v for k, v in os.environ.items() if not k.startswith(ENV_PREFIXES)}
    # Preserve explicit GPU selection (otherwise select the usual runtime device).
    for key in ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER"):
        if key in os.environ:
            env[key] = os.environ[key]
    env.update(OPENBLAS_NUM_THREADS=str(args.threads), OMP_NUM_THREADS=str(args.threads),
               MKL_NUM_THREADS=str(args.threads))
    for assignment in args.env:
        name, separator, value = assignment.partition("=")
        require(separator and name.startswith(ENV_PREFIXES) and re.fullmatch(r"[A-Z0-9_]+", name),
                "--env must be a dispatch-related NAME=VALUE")
        require(name not in {"OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"},
                "set host thread count with --threads")
        env[name] = value
    inherited = {k: v for k, v in env.items() if k.startswith(ENV_PREFIXES)}
    # Exact digest remains comparable without emitting path-like values.
    display = {k: v if re.fullmatch(r"[A-Za-z0-9_.+,-]+", v) else "<redacted>"
               for k, v in inherited.items()}
    loader = {k: env[k] for k in ("LD_LIBRARY_PATH", "LD_PRELOAD", "PATH") if k in env}
    return env, {"dispatch": display, "dispatch_sha256": digest(inherited),
                 "loader_environment_sha256": digest(loader)}


def read_line(fd, deadline, buffer):
    while True:
        point = buffer.find(b"\n")
        if point >= 0:
            line = bytes(buffer[:point])
            del buffer[:point + 1]
            require(not buffer, "extra/unsolicited stdout; expected one JSON response per request")
            return line
        remaining = deadline - time.monotonic()
        require(remaining > 0 and bool(select.select([fd], [], [], remaining)[0]), "request timed out")
        data = os.read(fd, 65536)
        require(bool(data), "engine exited or closed stdout before its reply")
        buffer.extend(data)
        require(len(buffer) <= MAX_LINE, "JSON response exceeds the configured bound")


class Resident:
    """One owned process; wall timing includes pipe roundtrip, not telemetry."""
    def __init__(self, argv, env, timeout):
        self.timeout = timeout
        self.stderr = tempfile.TemporaryFile()
        start = time.perf_counter()
        try:
            self.proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         stderr=self.stderr, env=env, start_new_session=True)
        except BaseException:
            self.stderr.close()
            raise
        self.spawn_s = time.perf_counter() - start
        self.buffer = bytearray()
        self.completed = False
        os.set_blocking(self.proc.stdin.fileno(), False)

    def request(self, payload):
        message = canonical(payload).encode() + b"\n"
        require(len(message) <= MAX_LINE, "request too large")
        require(self.proc.poll() is None, "engine has already exited")
        require(not select.select([self.proc.stdout.fileno()], [], [], 0)[0],
                "unsolicited stdout or unexpected EOF before request")
        start = time.perf_counter()
        deadline = time.monotonic() + self.timeout
        fd = self.proc.stdin.fileno()
        view = memoryview(message)
        while view:
            remaining = deadline - time.monotonic()
            require(remaining > 0 and bool(select.select([], [fd], [], remaining)[1]), "request write timed out")
            try:
                view = view[os.write(fd, view):]
            except BlockingIOError:
                continue
        raw = read_line(self.proc.stdout.fileno(), deadline, self.buffer)
        elapsed = time.perf_counter() - start
        try:
            row = json.loads(raw)
        except (ValueError, UnicodeError) as exc:
            raise GateError("invalid JSON response") from exc
        require(isinstance(row, dict), "JSON response must be an object")
        # Reject NaN/Inf on all fields before adding them to evidence.
        canonical(row)
        return row, elapsed

    def finish(self):
        self.proc.stdin.close()
        require(self.proc.wait(timeout=self.timeout) == 0, "engine failed during shutdown")
        fd = self.proc.stdout.fileno()
        require(bool(select.select([fd], [], [], self.timeout)[0]), "stdout remained open after engine exit")
        require(not self.buffer and not os.read(fd, 1), "extra stdout after last reply")
        self.completed = True

    def close(self):
        if not self.completed:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(self.proc.pid, signal.SIGTERM)
            try:
                self.proc.wait(timeout=1)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(self.proc.pid, signal.SIGKILL)
                self.proc.wait()
            # An adapter may have launched children in its own process group.
            # Clean up only that owned group on an incomplete request stream.
            with contextlib.suppress(ProcessLookupError):
                os.killpg(self.proc.pid, signal.SIGKILL)
        self.proc.stdin.close()
        self.proc.stdout.close()
        self.stderr.seek(0, os.SEEK_END)
        n = self.stderr.tell()
        self.stderr.seek(max(0, n - 8192))
        diagnostic = self.stderr.read().decode("utf-8", "replace")
        self.stderr.close()
        return diagnostic


@dataclasses.dataclass(frozen=True)
class Case:
    id: str
    request: dict
    description: dict
    expected_text: str | None = None
    expected_chunks: list | None = None
    path: Path | None = None


def engine_cases(args):
    corpus, samples, provenance = load_samples("pinned", args.transcript_mode)
    ids = args.sample_id or list(samples)
    require(len(set(ids)) == len(ids), "duplicate sample ID")
    cases = []
    for name in ids:
        require(name in samples, f"unknown pinned sample ID {name}")
        sample = samples[name]
        path = (args.asset_root / sample.audio.relative_to(ROOT)).resolve()
        require(sha256(path) == sample.audio_sha256, f"audio hash mismatch: {name}")
        with wave.open(str(path), "rb") as audio:
            require(audio.getframerate() == 16000 and audio.getnchannels() == 1,
                    "the pinned engine corpus must be 16 kHz mono WAV")
            frames = audio.getnframes()
        expected = None
        if args.timing != "none":
            words = sample.ctc_words if args.timing == "ctc" else sample.boundary_words
            if words is not None:
                expected = [{"text": w["text"], "timestamp": [w["start"], w["end"]]} for w in words]
        request = dict(audio=str(path), language=sample.language, mode=args.transcript_mode,
                       timing=args.timing, max_new_tokens=args.max_new_tokens)
        cases.append(Case(name, request, dict(audio_sha256=sample.audio_sha256, frames=frames,
                                             audio_s=frames / 16000, sample_rate=16000,
                                             language=sample.language, mode=args.transcript_mode,
                                             timing=args.timing, max_new_tokens=args.max_new_tokens),
                          sample.expected, expected, path))
    return cases, {"corpus": corpus, **provenance}


def operator_cases(path):
    cases = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        req = json.loads(line)
        require(isinstance(req, dict) and isinstance(req.get("id"), str) and bool(req["id"])
                and isinstance(req.get("shape"), (list, dict)) and bool(req["shape"])
                and isinstance(req.get("dtype"), str) and type(req.get("seed")) is int
                and type(req.get("iterations")) is int and req["iterations"] > 0,
                "operator case requires id, shape, dtype, seed and positive iterations")
        optional = req.get("expected_output_sha256")
        require(optional is None or (isinstance(optional, str) and re.fullmatch(r"[a-f0-9]{64}", optional)),
                "invalid expected output digest")
        # The expected result is kept in the harness rather than being sent to the adapter.
        sent = {k: v for k, v in req.items() if k != "expected_output_sha256"}
        cases.append(Case(req["id"], sent, {"request_sha256": digest(sent), **sent}, optional))
    require(bool(cases) and len({c.id for c in cases}) == len(cases), "empty or duplicate operator cases")
    return cases


def engine_quality(row, case, args):
    validate_device(row, {"device": "cuda", "weight_format": "nano.cuda.q8_0.v1"})
    require(row.get("threads") == args.threads, "reported thread count differs")
    require(isinstance(row.get("text"), str) and isinstance(row.get("chunks"), list), "missing text or chunks")
    require("alignment_error" in row and row["alignment_error"] is None, "alignment failed")
    actual = number(row.get("audio_seconds"), positive=True)
    require(abs(actual - case.description["audio_s"]) <= 1e-6, "audio duration differs from input")
    require(type(row.get("audio_chunks")) is int and row["audio_chunks"] > 0, "invalid audio chunk count")
    number(row.get("inference_s"), positive=True)
    number(row.get("load_s"))
    if args.timing == "none":
        require(row["chunks"] == [], "text-only output unexpectedly contains intervals")
    else:
        require(not row["text"].strip() or bool(row["chunks"]), "missing timed intervals")
        prev = (0.0, 0.0)
        for word in row["chunks"]:
            require(isinstance(word, dict) and isinstance(word.get("text"), str)
                    and isinstance(word.get("timestamp"), list) and len(word["timestamp"]) == 2,
                    "malformed interval")
            a, b = map(number, word["timestamp"])
            require(prev[0] <= a <= b <= actual + 1e-5 and prev[1] <= b, "invalid or nonmonotonic interval")
            prev = (a, b)
    stages = row.get("stages_s")
    require(isinstance(stages, dict) and bool(stages), "missing native stage timings")
    for v in stages.values():
        number(v)
    observed = (row["text"], row["chunks"], row["alignment_error"], row["audio_chunks"])
    flags = {"official_text_exact": row["text"] == case.expected_text if case.expected_text is not None else None,
             "official_intervals_exact": row["chunks"] == case.expected_chunks if case.expected_chunks is not None else None}
    return observed, flags


def operator_quality(row, case):
    require(row.get("device") == "cuda" and row.get("id") == case.id, "wrong operator device or case")
    require(row.get("valid") is True and row.get("iterations") == case.request["iterations"],
            "operator adapter validity/iteration gate failed")
    number(row.get("cuda_event_ms"), positive=True)
    for key in ("input_sha256", "output_sha256"):
        require(isinstance(row.get(key), str) and bool(re.fullmatch(r"[a-f0-9]{64}", row[key])),
                f"missing or malformed {key}")
    expected = row["output_sha256"] == case.expected_text if case.expected_text is not None else None
    require(expected is not False, "operator expected-output digest differs")
    return (row["input_sha256"], row["output_sha256"]), {"declared_reference_exact": expected}


def telemetry(mode):
    if mode == "off":
        return None
    fields = ("index,name,driver_version,temperature.gpu,power.draw,power.limit,"
              "clocks.sm,clocks.mem,memory.used,memory.free,pstate")
    completed = subprocess.run(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=10)
    require(completed.returncode == 0, "requested nvidia-smi telemetry unavailable")
    gpus = [dict(zip(fields.split(","), [cell.strip() for cell in row]))
            for row in csv.reader(completed.stdout.splitlines())]
    require(bool(gpus), "no GPU telemetry")
    package = None
    for zone in Path("/sys/class/thermal").glob("thermal_zone*/type"):
        with contextlib.suppress(OSError, ValueError):
            if zone.read_text().strip() == "x86_pkg_temp":
                package = int((zone.parent / "temp").read_text()) / 1000
                break
    count = None
    with contextlib.suppress(OSError, ValueError):
        count = int(Path("/sys/devices/system/cpu/cpu0/thermal_throttle/package_throttle_count").read_text())
    return {"gpus": gpus, "cpu_package_c": package, "cpu_package_throttle_count": count,
            "scope": "block-boundary snapshots only; units from nvidia-smi query"}


def medians(rows, kind):
    values = {"wall_s": statistics.median(r["wall_s"] for r in rows)}
    if kind == "engine":
        values["engine_s"] = statistics.median(r["result"]["inference_s"] for r in rows)
        stage_keys = set.intersection(*(set(r["result"]["stages_s"]) for r in rows))
        values["stage_medians_s"] = {k: statistics.median(r["result"]["stages_s"][k] for r in rows)
                                      for k in sorted(stage_keys)}
    else:
        values["cuda_event_ms_per_iteration"] = statistics.median(r["result"]["cuda_event_ms"] for r in rows)
    return values


def percentage(baseline, candidate):
    return 100 * (candidate / baseline - 1)


def summary(cases, records, args):
    cold = {arm: [r["cold_wall_s"] for r in records if r["arm"] == arm and r["phase"] == "cold"] for arm in ARMS}
    warm = [r for r in records if r["phase"] == "warm"]
    per_case = []
    metric = "engine_s" if args.kind == "engine" else "cuda_event_ms_per_iteration"
    for case in cases:
        runs = {arm: [r for r in warm if r["arm"] == arm and r["case"] == case.id] for arm in ARMS}
        counts = {arm: len(rows) for arm, rows in runs.items()}
        require(all(n == args.blocks * args.repeats for n in counts.values()), "incomplete measured run")
        arm_metrics = {arm: medians(rows, args.kind) for arm, rows in runs.items()}
        blocks = []
        for block in range(args.blocks):
            paired = {arm: medians([r for r in rows if r["block"] == block], args.kind)
                      for arm, rows in runs.items()}
            blocks.append({"block": block,
                           "wall_latency_change_pct": percentage(paired["baseline"]["wall_s"], paired["candidate"]["wall_s"]),
                           "primary_latency_change_pct": percentage(paired["baseline"][metric], paired["candidate"][metric])})
        row = {"case": case.id, "measured": counts, "medians": arm_metrics, "paired_blocks": blocks,
               "wall_latency_change_pct": percentage(arm_metrics["baseline"]["wall_s"], arm_metrics["candidate"]["wall_s"]),
               "primary_latency_change_pct": percentage(arm_metrics["baseline"][metric], arm_metrics["candidate"][metric])}
        if args.kind == "engine":
            audio_seconds = case.description["audio_s"]
            row["audio_s"] = audio_seconds
            for arm in ARMS:
                row["medians"][arm]["wall_rtfx"] = audio_seconds / arm_metrics[arm]["wall_s"]
                row["medians"][arm]["engine_rtfx"] = audio_seconds / arm_metrics[arm]["engine_s"]
            row["official_reference"] = {
                arm: {key: (all(r["quality"][key] is True for r in rows)
                            if all(r["quality"][key] is not None for r in rows) else None)
                      for key in ("official_text_exact", "official_intervals_exact")}
                for arm, rows in runs.items()}
        per_case.append(row)
    result = {"kind": args.kind, "status": "pass", "stock_gate": "exact", "cold_process_wall_s": cold,
              "primary_metric": metric, "latency_change_note": "negative means lower candidate latency",
              "per_case": per_case}
    if args.kind == "engine":
        audio = sum(r["audio_s"] for r in per_case)
        total = {arm: {clock: sum(r["medians"][arm][clock] for r in per_case)
                       for clock in ("wall_s", "engine_s")} for arm in ARMS}
        result["aggregate"] = {
            arm: {clock.replace("_s", "_rtfx"): audio / seconds for clock, seconds in clocks.items()}
            for arm, clocks in total.items()}
        result["aggregate_latency_change_pct"] = {
            clock: percentage(total["baseline"][clock], total["candidate"][clock]) for clock in ("wall_s", "engine_s")}
        result["aggregate_rtfx_change_pct"] = {
            clock: percentage(result["aggregate"]["baseline"][clock], result["aggregate"]["candidate"][clock])
            for clock in ("wall_rtfx", "engine_rtfx")}
        reference_keys = ("official_text_exact", "official_intervals_exact")
        result["official_evaluated_cases"] = {
            arm: {key: sum(r["official_reference"][arm][key] is not None for r in per_case)
                  for key in reference_keys} for arm in ARMS}
        result["official_exact_cases"] = {
            arm: {key: (sum(r["official_reference"][arm][key] is True for r in per_case)
                        if result["official_evaluated_cases"][arm][key] else None)
                  for key in reference_keys} for arm in ARMS}
    return result


def json_command(value):
    try:
        command = json.loads(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("command must be a JSON argv array") from exc
    if not isinstance(command, list) or not command or not all(isinstance(s, str) and bool(s) for s in command):
        raise argparse.ArgumentTypeError("command must be a non-empty JSON array of strings")
    return command


def inputs(args):
    if args.kind == "engine":
        cases, identity = engine_cases(args)
        model, pack = args.model.resolve(), args.pack.resolve()
        identity.update(pack_sha256=sha256(pack), metadata_sha256={name: sha256(model / name) for name in METADATA})
        if args.source_gguf:
            identity["reported_source_gguf_sha256"] = sha256(args.source_gguf)
        common = ["--model", str(model), "--cuda-q8", str(pack), "--device", "cuda",
                  "--threads", str(args.threads), "--jsonl"]
        commands = [[str(getattr(args, arm).resolve()), *common] for arm in ARMS]
    else:
        cases = operator_cases(args.cases)
        identity = {"cases_sha256": sha256(args.cases)}
        commands = [getattr(args, arm + "_command") for arm in ARMS]
    arms = {}
    executable = {}
    for arm, command in zip(ARMS, commands):
        argv, evidence = executable_identity(command, hash_arguments=args.kind == "operator")
        src = source_identity(getattr(args, arm + "_source"))
        build = getattr(args, arm + "_build_info")
        arms[arm] = {**evidence, "source": src, "build_info_sha256": sha256(build) if build else None}
        executable[arm] = argv
    return cases, identity, arms, executable



def sm75_dispatch_evidence(diagnostic, expected_mode):
    """Parse actual successful native dispatch/capture diagnostics, not just a selector."""
    lines = diagnostic.splitlines()
    select = next((row for row in lines if row.startswith("CUDA selected device=")), "")
    match = re.match(r'^CUDA selected device="([^"]+)" visible_ordinal=(\d+) sm=(\d+) ', select)
    require(match is not None and f"requested={expected_mode} mode={expected_mode} " in select,
            f"missing effective {expected_mode} CUDA dispatch evidence")
    result = {"device": {"name": match[1], "ordinal": int(match[2]), "sm": int(match[3])},
              "mode": expected_mode}
    linear = next((row for row in lines if row.startswith("CUDA linear device=")), "")
    cpu_fallback = re.search(r"\bcpu_fallback=(\d+)\b", linear)
    require(cpu_fallback is not None, "missing CPU fallback count")
    result["cpu_fallback_calls"] = int(cpu_fallback[1])
    resident = next((row for row in lines if row.startswith("CUDA resident boundary calls=")), "")
    if resident:
        boundary = re.search(r"calls=(\d+) fallbacks=(\d+)", resident)
        require(boundary is not None, "malformed resident boundary counters")
        result["resident_boundary"] = {"calls": int(boundary[1]), "guard_fallbacks": int(boundary[2])}
    patches = next((row for row in lines if row.startswith("CUDA boundary patches calls=")), "")
    if patches:
        calls = re.search(r"calls=(\d+)", patches)
        require(calls is not None, "malformed boundary patch counter")
        result["legacy_boundary_patch_calls"] = int(calls[1])
    optimized = next((row for row in lines if row.startswith("CUDA SM75 requested=all ")), "")
    require(bool(optimized) == (expected_mode == "all"), "unexpected optimized dispatch evidence")
    if not optimized:
        return result
    counters = {}
    for key in ("warp_calls", "norm_submissions", "self_submissions", "gelu_calls",
                "prompt_groups", "proj_submissions", "warp_long", "warp_disabled",
                "warp_no_lt", "r4_outside_1_512", "r4_short_tails"):
        field = re.search(r"\b" + key + r"=(\d+)(?=\s|$)", optimized)
        require(field is not None, f"missing/malformed optimized dispatch counter: {key}")
        counters[key] = int(field[1])
    histogram = re.search(r"\br4_calls_by_frames=([^\s]*)", optimized)
    require(histogram is not None, "missing R4 dispatch histogram")
    r4 = {}
    if histogram[1]:
        require(re.fullmatch(r"(?:[1-9]\d*:[1-9]\d*,)*[1-9]\d*:[1-9]\d*,?", histogram[1]),
                "malformed R4 dispatch histogram")
        for entry in histogram[1].rstrip(",").split(","):
            frames, count = map(int, entry.split(":"))
            require(1 <= frames <= 512 and frames not in r4, "invalid/duplicate R4 shape")
            r4[frames] = count
    positive = {key: counters[key] for key in ("warp_calls", "norm_submissions", "self_submissions",
                                               "gelu_calls", "prompt_groups", "proj_submissions")}
    positive["r4_calls"] = sum(r4.values())
    # Warp-long/disabled/no-Lt and R4-outside are expected shape/feature fallbacks.
    # R4 short tails are still optimized tiles; none of these alone proves a launch.
    require(any(positive.values()), "optimized selector reported zero applicable kernel submissions")
    result.update(optimized=positive, r4_calls_by_frames=r4,
                  shape_fallbacks={key: counters[key] for key in ("warp_long", "warp_disabled",
                                                                 "warp_no_lt", "r4_outside_1_512")},
                  optimized_short_tails=counters["r4_short_tails"])
    return result


def run_experiment(args):
    env, env_evidence = environment(args)
    cases, identity, arms, commands = inputs(args)
    arm_modes = {arm: getattr(args, arm + "_sm75", None) for arm in ARMS}
    arm_env = {arm: dict(env) for arm in ARMS}
    if any(mode is not None for mode in arm_modes.values()):
        require(all(mode is not None for mode in arm_modes.values()),
                "declare both --baseline-sm75 and --candidate-sm75")
        require("NANO_CUDA_SM75" not in env, "do not mix shared and per-arm SM75 controls")
        for arm, mode in arm_modes.items():
            arm_env[arm]["NANO_CUDA_SM75"] = mode
        env_evidence["arm_sm75"] = arm_modes
        env_evidence["arm_dispatch_sha256"] = {
            arm: digest({k: v for k, v in arm_env[arm].items() if k.startswith(ENV_PREFIXES)})
            for arm in ARMS}
    plan = [ARMS if b % 2 == 0 else ARMS[::-1] for b in range(args.blocks)]
    controls = dict(schema=SCHEMA, kind=args.kind, blocks=args.blocks, plan=plan, warmup_per_case=args.warmup,
                    warm_repeats=args.repeats, threads=args.threads, timeout_s=args.timeout,
                    settle_s=args.settle, telemetry_mode=args.telemetry, gate=getattr(args, "gate", "stock"),
                    environment=env_evidence, identity=identity, arms=arms,
                    cases=[{"id": case.id, **case.description} for case in cases],
                    platform=platform.platform(), python=platform.python_version(),
                    host_libc=dict(zip(("name", "version"), platform.libc_ver())))
    records = []
    stock = {}
    dispatch_records = []
    dispatch_by_block = {}
    actual_device = None
    boundary_coverage = {}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", buffering=1) as output:
        def write(**event):
            output.write(canonical(event) + "\n")
        write(type="setup", utc=dt.datetime.now(dt.timezone.utc).isoformat(), configuration_sha256=digest(controls), **controls)
        try:
            for block, order in enumerate(plan):
                for arm in order:
                    write(type="block_start", block=block, arm=arm, telemetry=telemetry(args.telemetry))
                    process = Resident(commands[arm], arm_env[arm], args.timeout)
                    try:
                        work = [(cases[0], "cold", 0)]
                        for case in cases:
                            work.extend((case, "warmup", i) for i in range(args.warmup))
                            work.extend((case, "warm", i) for i in range(args.repeats))
                        for case, phase, repeat in work:
                            row, seconds = process.request(case.request)
                            logged = dict(row)
                            if args.kind == "engine":
                                logged["input"] = public_path(case.path)
                            record = dict(block=block, arm=arm, case=case.id, phase=phase, repeat=repeat,
                                          wall_s=seconds, result=logged)
                            if phase == "cold":
                                record.update(cold_wall_s=process.spawn_s + seconds, spawn_s=process.spawn_s)
                            try:
                                require("error" not in row, "backend returned an error: " + str(row.get("error")))
                                if args.kind == "engine":
                                    observed, quality = engine_quality(row, case, args)
                                    # A candidate must not silently retreat from the stock
                                    # device-resident boundary route for this same request.
                                    if arm_modes[arm] is not None:
                                        boundary = row.get("cuda_boundary_chunks")
                                        if boundary is not None:
                                            require(type(boundary) is int and 0 <= boundary <= row["audio_chunks"],
                                                    "invalid resident boundary chunk count")
                                        # Compare like phase/repeat at the same block, in either A/B
                                        # order. Cold residency may differ legitimately from warm.
                                        key = (block, case.id, phase, repeat)
                                        boundary_coverage[key, arm] = boundary
                                        if all((key, a) in boundary_coverage for a in ARMS):
                                            known = boundary_coverage[key, "baseline"]
                                            candidate = boundary_coverage[key, "candidate"]
                                            require(known is None or (candidate is not None and candidate >= known),
                                                    f"candidate lost stock resident boundary coverage ({case.id})")
                                        quality["resident_boundary_chunks"] = boundary
                                else:
                                    observed, quality = operator_quality(row, case)
                                record["quality"] = quality
                                if arm == "baseline" and case.id not in stock:
                                    stock[case.id] = observed
                                require(case.id in stock and observed == stock[case.id],
                                        f"strict stock output gate failed ({case.id}, {arm})")
                                if args.kind == "engine" and args.gate == "official":
                                    require(quality["official_text_exact"] is True and
                                            (args.timing == "none" or quality["official_intervals_exact"] is True),
                                            f"strict official output gate failed ({case.id}, {arm})")
                                record["stock_exact"] = True
                            except Exception as exc:
                                record["gate_failure"] = str(exc)
                                write(type="sample", **record)
                                raise
                            write(type="sample", **record)
                            records.append(record)
                        process.finish()
                    finally:
                        # Stderr is stored locally for diagnosis, never fed to timing.
                        diagnostic = process.close()
                        write(type="process_exit", block=block, arm=arm,
                              returncode=process.proc.returncode, stderr_tail=diagnostic)
                    if arm_modes[arm] is not None:
                        expected_mode = "all" if arm_modes[arm] == "1" else "stock"
                        evidence = sm75_dispatch_evidence(diagnostic, expected_mode)
                        if actual_device is None:
                            actual_device = evidence["device"]
                        require(evidence["device"] == actual_device, "effective CUDA device changed between arms")
                        result = {"block": block, "arm": arm, **evidence}
                        dispatch_records.append(result)
                        dispatch_by_block[block, arm] = evidence
                        write(type="dispatch", **result)
                        if all((block, x) in dispatch_by_block for x in ARMS):
                            stock_cpu = dispatch_by_block[block, "baseline"]["cpu_fallback_calls"]
                            candidate_cpu = dispatch_by_block[block, "candidate"]["cpu_fallback_calls"]
                            require(candidate_cpu <= stock_cpu,
                                    f"unexpected increase in CPU fallback calls (block {block}: {stock_cpu} -> {candidate_cpu})")
                    write(type="block_end", block=block, arm=arm, telemetry=telemetry(args.telemetry))
                    if args.settle:
                        time.sleep(args.settle)
            # No timing is promoted if a binary/source/asset was changed while running.
            _, final_identity, final_arms, _ = inputs(args)
            require(identity == final_identity and arms == final_arms, "control or build artifact changed during experiment")
            result = summary(cases, records, args)
            result["configuration_sha256"] = digest(controls)
            if dispatch_records:
                result["dispatch_evidence"] = dispatch_records
            write(type="summary", **result)
            write(type="finish", status="pass")
            return result
        except BaseException as exc:
            write(type="finish", status="fail", error=f"{type(exc).__name__}: {exc}")
            raise


def parser():
    parent = argparse.ArgumentParser(add_help=False)
    parent.add_argument("--baseline-source", type=Path, required=True, help="source file or dedicated source subtree")
    parent.add_argument("--candidate-source", type=Path, required=True)
    parent.add_argument("--baseline-build-info", type=Path, help="optional build manifest/cache digest")
    parent.add_argument("--candidate-build-info", type=Path)
    parent.add_argument("--blocks", type=int, default=2, help="even number of paired blocks; A/B then B/A")
    parent.add_argument("--warmup", type=int, default=1, help="per-case warmups after one cold request per process")
    parent.add_argument("--repeats", type=int, default=3, help="measured repeats per arm, per case, per block")
    parent.add_argument("--threads", type=int, default=1)
    parent.add_argument("--env", action="append", default=[], metavar="NAME=VALUE", help="shared dispatch overrides")
    parent.add_argument("--timeout", type=float, default=60.0, help="seconds per request/shutdown")
    parent.add_argument("--settle", type=float, default=0.0, help="optional pause between single-resident arm runs")
    parent.add_argument("--telemetry", choices=("off", "nvidia-smi"), default="off")
    parent.add_argument("--output", type=Path, required=True, help="new local JSONL file; never overwritten")
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(dest="kind", required=True)
    engine = modes.add_parser("engine", parents=[parent], help="native packed CUDA JSONL")
    engine.add_argument("--baseline", type=Path, required=True)
    engine.add_argument("--candidate", type=Path, required=True)
    engine.add_argument("--baseline-sm75", choices=("0", "1"),
                        help="explicit SM75 policy for baseline; requires --candidate-sm75")
    engine.add_argument("--candidate-sm75", choices=("0", "1"),
                        help="explicit SM75 policy for candidate; requires --baseline-sm75")
    engine.add_argument("--asset-root", type=Path, default=ROOT, help="checkout with the staged public WAV files")
    engine.add_argument("--model", type=Path, default=MODEL)
    engine.add_argument("--pack", type=Path, required=True, help="identical pack for both arms")
    engine.add_argument("--source-gguf", type=Path, help="optional caller-reported origin (not an inversion check)")
    engine.add_argument("--sample-id", action="append", default=[], help="repeat for multiple clips; omit for full 28")
    engine.add_argument("--timing", choices=("none", "boundary", "ctc"), default="boundary")
    engine.add_argument("--transcript-mode", choices=("verbatim", "clean"), default="verbatim")
    engine.add_argument("--max-new-tokens", type=int, default=506)
    engine.add_argument("--gate", choices=("stock", "official"), default="stock",
                        help="always require stock equality; official adds exact pinned text and all intervals")
    op = modes.add_parser("operator", parents=[parent], help="persistent CUDA-event JSONL adapter")
    op.add_argument("--cases", type=Path, required=True, help="JSONL operator shapes and deterministic seeds")
    op.add_argument("--baseline-command", type=json_command, required=True)
    op.add_argument("--candidate-command", type=json_command, required=True)
    return cli


def main(argv=None):
    cli = parser()
    args = cli.parse_args(argv)
    if args.blocks < 2 or args.blocks % 2 or min(args.warmup, args.repeats, args.threads) < 1:
        cli.error("use even --blocks >= 2 and positive warmup/repeats/threads")
    if not math.isfinite(args.timeout) or args.timeout <= 0 or not math.isfinite(args.settle) or args.settle < 0:
        cli.error("timeout must be positive and settle nonnegative")
    if args.kind == "engine" and not 0 < args.max_new_tokens <= 4096:
        cli.error("max-new-tokens must be between 1 and 4096")
    try:
        result = run_experiment(args)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"cuda_ab: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
