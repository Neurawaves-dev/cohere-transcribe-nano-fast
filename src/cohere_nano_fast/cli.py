from __future__ import annotations

import argparse
import json
import platform
import statistics
import time

from .runtime import MODEL_ID, NanoRuntime, RunResult


def _hardware() -> dict:
    data = {"cpu": platform.processor() or platform.machine(), "python": platform.python_version()}
    try:
        import torch
        data.update(torch=torch.__version__, cuda_available=torch.cuda.is_available())
        if torch.cuda.is_available():
            data["gpu"] = torch.cuda.get_device_name(0)
            data["compute_capability"] = torch.cuda.get_device_capability(0)
    except ImportError:
        data["torch"] = "not installed"
    return data


def summarize_requests(samples: list[tuple[RunResult, float]], setup_s: float) -> dict:
    """Separate the first request from subsequently warmed requests.

    Engine clocks begin after preprocessing/device transfer in NanoRuntime;
    the request wall clock includes those steps. Setup is separate from both.
    """
    first, first_wall = samples[0]
    warm = samples[1:]
    summary = {
        "runs": len(samples),
        "audio_seconds": first.audio_seconds,
        "setup_s": setup_s,
        "first_request_inference_s": first.seconds,
        "first_request_wall_s": first_wall,
        "setup_plus_first_request_wall_s": setup_s + first_wall,
        "first_request_inference_rtfx": first.rtfx,
        "first_request_wall_rtfx": first.audio_seconds / max(first_wall, 1e-9),
        "warm_runs": len(warm),
        "median_inference_seconds": None,
        "median_rtfx": None,
        "steady_state_rtfx": None,
        "warm_median_wall_s": None,
        "warm_median_wall_rtfx": None,
        "warm_aggregate_wall_rtfx": None,
        "timing_scope": {
            "inference": "after request preprocessing and device transfer; includes requested alignment",
            "wall": "entire transcribe call; excludes model setup",
            "steady_state": "subsequent requests only; null if none",
        },
    }
    if warm:
        inference = [result.seconds for result, _ in warm]
        wall = [elapsed for _, elapsed in warm]
        audio = sum(result.audio_seconds for result, _ in warm)
        summary.update(
            median_inference_seconds=statistics.median(inference),
            median_rtfx=statistics.median(result.rtfx for result, _ in warm),
            steady_state_rtfx=audio / max(sum(inference), 1e-9),
            warm_median_wall_s=statistics.median(wall),
            warm_median_wall_rtfx=statistics.median(
                result.audio_seconds / max(elapsed, 1e-9) for result, elapsed in warm
            ),
            warm_aggregate_wall_rtfx=audio / max(sum(wall), 1e-9),
        )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(prog="cohere-nano-fast")
    parser.add_argument("audio", nargs="?")
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "cuda:0"), default="auto")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--int8", action="store_true", help="dynamic INT8 Linear layers on CPU")
    parser.add_argument("--compile", action="store_true", help="torch.compile CUDA path")
    parser.add_argument("--language", default=None)
    parser.add_argument("--mode", choices=("verbatim", "clean"), default="verbatim")
    parser.add_argument("--timestamps", action="store_true")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--benchmark", type=int, default=0, metavar="N",
                        help="run N total requests; report the first separately from subsequent requests")
    parser.add_argument("--hardware", action="store_true")
    args = parser.parse_args()

    if args.hardware:
        print(json.dumps(_hardware(), indent=2, default=str))
        if not args.audio:
            return
    if not args.audio:
        parser.error("audio path is required unless --hardware is used alone")
    if args.benchmark < 0:
        parser.error("--benchmark must not be negative")

    start = time.perf_counter()
    runtime = NanoRuntime(
        model_id=args.model,
        device=args.device,
        cpu_threads=args.threads,
        quantize_cpu=args.int8,
        compile_model=args.compile,
        local_files_only=args.local_files_only,
    )
    setup_s = time.perf_counter() - start
    repeats = max(1, args.benchmark)
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        result = runtime.transcribe(
            args.audio, language=args.language, transcript_mode=args.mode,
            timestamps=args.timestamps,
        )
        samples.append((result, time.perf_counter() - start))
    result = samples[-1][0]
    print(result.text)
    print(json.dumps({
        "device": result.device,
        "precision": result.precision,
        "dynamic_int8": result.quantized,
        **summarize_requests(samples, setup_s),
        "compile_requested": args.compile,
    }, indent=2))


if __name__ == "__main__":
    main()
