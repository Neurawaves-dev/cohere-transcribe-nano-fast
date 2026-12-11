from __future__ import annotations

import argparse
import json
import platform
import time

from .runtime import MODEL_ID, NanoRuntime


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
    parser.add_argument("--benchmark", type=int, default=0, metavar="N", help="repeat input N times and report steady-state RTFx")
    parser.add_argument("--hardware", action="store_true")
    args = parser.parse_args()

    if args.hardware:
        print(json.dumps(_hardware(), indent=2, default=str))
        if not args.audio:
            return
    if not args.audio:
        parser.error("audio path is required unless --hardware is used alone")

    runtime = NanoRuntime(
        model_id=args.model,
        device=args.device,
        cpu_threads=args.threads,
        quantize_cpu=args.int8,
        compile_model=args.compile,
        local_files_only=args.local_files_only,
    )
    repeats = max(1, args.benchmark)
    durations, total_audio = [], 0.0
    result = None
    for _ in range(repeats):
        result = runtime.transcribe(
            args.audio, language=args.language, transcript_mode=args.mode,
            timestamps=args.timestamps,
        )
        durations.append(result.seconds)
        total_audio += result.audio_seconds
    assert result is not None
    median = sorted(durations)[len(durations) // 2]
    print(result.text)
    print(json.dumps({
        "device": result.device,
        "precision": result.precision,
        "dynamic_int8": result.quantized,
        "runs": repeats,
        "median_inference_seconds": median,
        "audio_seconds": result.audio_seconds,
        "median_rtfx": result.audio_seconds / max(median, 1e-9),
        "steady_state_rtfx": total_audio / max(sum(durations), 1e-9),
        "compile_requested": args.compile,
    }, indent=2))


if __name__ == "__main__":
    main()
