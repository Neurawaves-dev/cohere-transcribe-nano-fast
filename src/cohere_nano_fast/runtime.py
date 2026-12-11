"""Device-aware runtime for the Cohere Transcribe 2 Nano encoder-decoder."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MODEL_ID = "CohereLabs/cohere-transcribe-2.0-nano"


@dataclass
class RunResult:
    text: str
    seconds: float
    audio_seconds: float
    device: str
    precision: str
    quantized: bool

    @property
    def rtfx(self) -> float:
        return self.audio_seconds / max(self.seconds, 1e-9)


class NanoRuntime:
    """Single-process runtime with explicit CPU quantization and GPU precision.

    The CPU path uses PyTorch dynamic INT8 for Linear modules while leaving the
    FastConformer convolutional stack in floating point. This is deliberately
    an opt-in runtime transformation: some Intel CPUs benefit, others do not.
    The GPU path keeps tensors device-resident after feature extraction and
    uses the fastest native FP16/BF16 mode supported by the active GPU.
    """

    def __init__(
        self,
        model_id: str = MODEL_ID,
        device: str = "auto",
        cpu_threads: int = 6,
        quantize_cpu: bool = False,
        compile_model: bool = False,
        local_files_only: bool = False,
    ) -> None:
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        self.torch = torch
        self.model_id = model_id
        self.device = self._resolve_device(device)
        self.quantized = False
        self.compiled = False

        if self.device == "cpu":
            # Avoid oversubscribing the six physical cores on the target laptop.
            threads = max(1, int(cpu_threads))
            torch.set_num_threads(threads)
            torch.backends.mkldnn.enabled = True
            try:
                torch.set_num_interop_threads(1)
            except RuntimeError:
                pass  # Another library already initialized the inter-op pool.
            os.environ.setdefault("OMP_NUM_THREADS", str(threads))
            os.environ.setdefault("MKL_NUM_THREADS", str(threads))
            dtype = torch.float32
        else:
            index = torch.device(self.device).index
            capability = torch.cuda.get_device_capability(index)
            # Ampere+ benefits from BF16; GTX 1650 Ti (Turing) uses FP16.
            dtype = torch.bfloat16 if capability[0] >= 8 and torch.cuda.is_bf16_supported() else torch.float16

        self.precision = str(dtype).removeprefix("torch.")
        self.processor = AutoProcessor.from_pretrained(
            model_id, local_files_only=local_files_only
        )
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
            model_id,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
            local_files_only=local_files_only,
        ).to(self.device)
        self.model.eval()

        if self.device == "cpu" and quantize_cpu:
            self._quantize_linear_layers()
        elif self.device.startswith("cuda") and compile_model:
            # Compilation is opt-in because this model's audio lengths vary;
            # compile is most useful after the caller uses duration buckets.
            self.model = torch.compile(self.model, mode="reduce-overhead", dynamic=True)
            self.compiled = True

    @staticmethod
    def _resolve_device(device: str) -> str:
        import torch

        if device != "auto":
            if device.startswith("cuda") and not torch.cuda.is_available():
                raise RuntimeError("CUDA was requested but PyTorch cannot access a CUDA device")
            return device
        return "cuda:0" if torch.cuda.is_available() else "cpu"

    def _quantize_linear_layers(self) -> None:
        """Dynamically quantize eligible Linear layers to signed INT8 on CPU."""
        torch = self.torch
        quantized = torch.ao.quantization.quantize_dynamic(
            self.model, {torch.nn.Linear}, dtype=torch.qint8, inplace=True
        )
        # Quantized modules are CPU-only. Ensure conversion did not produce an
        # empty transform (which can happen for a changed upstream architecture).
        count = sum(
            1 for module in quantized.modules()
            if "quantized.dynamic" in type(module).__module__
        )
        if count == 0:
            raise RuntimeError("No Linear layers were converted to dynamic INT8")
        self.model = quantized.eval()
        self.quantized = True

    def transcribe(
        self,
        audio: str | Path | Any,
        *,
        language: str | None = None,
        transcript_mode: str = "verbatim",
        timestamps: bool = False,
    ) -> RunResult:
        torch = self.torch
        request = self.processor.apply_transcription_request(
            str(audio) if isinstance(audio, Path) else audio,
            language=language,
            transcript_mode=transcript_mode,
        )
        audio_seconds = self._audio_duration(request, audio)
        request = request.to(self.device)

        if self.device.startswith("cuda"):
            # Keep features in the model's compute type and use the fused SDPA
            # backend when PyTorch selects it for the device and shape.
            request["input_features"] = request["input_features"].to(dtype=self.model.dtype)
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        start = time.perf_counter()
        with torch.inference_mode():
            if timestamps:
                output = self.model.generate(**request, return_alignment_logits=True)
                decoded = self.processor.decode(
                    output.sequences, skip_special_tokens=True,
                    audio_chunk_index=request.get("audio_chunk_index"),
                )[0]
                alignment = self.processor.align_word_timestamps(
                    [decoded], output.alignment_logits, request["attention_mask"],
                    language=language, audio_chunk_index=request.get("audio_chunk_index"),
                )
                text = decoded
                text += "\n" + "\n".join(
                    f"{item['timestamp'][0]:.3f}\t{item['timestamp'][1]:.3f}\t{item['text']}"
                    for item in alignment[0].get("chunks", [])
                )
            else:
                output = self.model.generate(**request)
                text = self.processor.decode(
                    output, skip_special_tokens=True,
                    audio_chunk_index=request.get("audio_chunk_index"),
                )[0]
        if self.device.startswith("cuda"):
            # CUDA execution is asynchronous; synchronize before stopping the
            # timer so this is elapsed inference time, not kernel enqueue time.
            torch.cuda.synchronize(self.device)
        elapsed = time.perf_counter() - start
        return RunResult(
            text=text,
            seconds=elapsed,
            audio_seconds=audio_seconds,
            device=self.device,
            precision=self.precision,
            quantized=self.quantized,
        )

    @staticmethod
    def _audio_duration(request: dict[str, Any], audio: str | Path | Any) -> float:
        # 16 kHz log-Mel features. Processor implementations may expose the
        # original duration in the chunk map; fallback is a conservative
        # encoder-frame estimate for RTFx reporting.
        if isinstance(audio, (str, Path)):
            try:
                import soundfile as sf
                info = sf.info(str(audio))
                return float(info.frames) / float(info.samplerate)
            except (ImportError, RuntimeError, OSError):
                pass
        chunks = request.get("audio_chunk_index")
        if chunks is not None:
            try:
                return max(float(item[1]) for item in chunks)
            except (TypeError, ValueError, IndexError):
                pass
        frames = request["input_features"].shape[-1]
        return float(frames * 160 / 16000)
