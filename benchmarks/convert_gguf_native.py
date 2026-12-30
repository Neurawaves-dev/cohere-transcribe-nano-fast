#!/usr/bin/env python3
"""Convert the supplied Q8_0 Cohere Transcribe 2 Nano GGUF to the native
Safetensors contract in ``native/nano/tensors.jsonl``.

The conversion is deterministic and streamed one tensor at a time. Q8_0 and
F16 values are dequantized in FP32 and rounded to BF16 with round-to-nearest
even; F32 values use the same BF16 rounding. The 24 I64 batch-norm counters
required by the native header contract are written as zeros.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GGUF = (
    ROOT
    / "models/cohere-transcribe-2-nano-crispasr-q8_0/cohere-transcribe-2-nano-q8_0.gguf"
)
DEFAULT_CONTRACT = ROOT / "native/nano/tensors.jsonl"
DEFAULT_OUTPUT = ROOT / "models/cohere-transcribe-2.0-nano/model.safetensors"

GGUF_TYPES = {
    0: ("F32", 1),
    1: ("F16", 1),
    2: ("Q4_0", 1),
    3: ("Q4_1", 1),
    6: ("Q5_0", 1),
    7: ("Q5_1", 1),
    8: ("Q8_0", 1),
    9: ("Q8_1", 1),
    10: ("Q2_K", 1),
    11: ("Q3_K", 1),
    12: ("Q4_K", 1),
    13: ("Q5_K", 1),
    14: ("Q6_K", 1),
    15: ("Q8_K", 1),
    16: ("IQ2_XXS", 1),
    17: ("IQ2_XS", 1),
    18: ("IQ3_XXS", 1),
    19: ("IQ1_S", 1),
    20: ("IQ4_NL", 1),
    21: ("IQ3_S", 1),
    22: ("IQ2_S", 1),
    23: ("IQ4_XS", 1),
    24: ("I8", 1),
    25: ("I16", 1),
    26: ("I32", 1),
    27: ("I64", 1),
    28: ("F64", 1),
    29: ("IQ1_M", 1),
    30: ("BF16", 1),
}

FIXED_NAMES = {
    "fe.mel_fb": "preprocessor.featurizer.fb",
    "fe.window": "preprocessor.featurizer.window",
    "enc.pre.out.weight": "encoder.pre_encode.out.weight",
    "enc.pre.out.bias": "encoder.pre_encode.out.bias",
    "enc.out_norm.weight": "encoder.final_norm.weight",
    "enc.bridge.weight": "transf_decoder._decoder.encoder_bridge.weight",
    "dec.emb.weight": "transf_decoder._decoder.embedding.token_embedding.weight",
    "dec.out_norm.weight": "transf_decoder._decoder.final_norm.weight",
    "ctc.weight": "aux_ctc.heads.8.net.1.weight",
    "ctc.bias": "aux_ctc.heads.8.net.1.bias",
    "wb.enc_proj.weight": "aux_ctc.boundary_head.enc_proj.weight",
    "wb.enc_proj.bias": "aux_ctc.boundary_head.enc_proj.bias",
    "wb.mel_proj.weight": "aux_ctc.boundary_head.mel_proj.weight",
    "wb.mel_proj.bias": "aux_ctc.boundary_head.mel_proj.bias",
    "wb.sub": "aux_ctc.boundary_head.sub",
    "wb.out.weight": "aux_ctc.boundary_head.out.weight",
    "wb.out.bias": "aux_ctc.boundary_head.out.bias",
}

ENCODER_SUFFIXES = {
    "ff1.norm.weight": "norm_feed_forward1.weight",
    "ff1.gate.weight": "feed_forward1.gate_proj.weight",
    "ff1.gate.bias": "feed_forward1.gate_proj.bias",
    "ff1.up.weight": "feed_forward1.up_proj.weight",
    "ff1.up.bias": "feed_forward1.up_proj.bias",
    "ff1.down.weight": "feed_forward1.down_proj.weight",
    "ff1.down.bias": "feed_forward1.down_proj.bias",
    "ff2.norm.weight": "norm_feed_forward2.weight",
    "ff2.gate.weight": "feed_forward2.gate_proj.weight",
    "ff2.gate.bias": "feed_forward2.gate_proj.bias",
    "ff2.up.weight": "feed_forward2.up_proj.weight",
    "ff2.up.bias": "feed_forward2.up_proj.bias",
    "ff2.down.weight": "feed_forward2.down_proj.weight",
    "ff2.down.bias": "feed_forward2.down_proj.bias",
    "attn.norm.weight": "norm_self_att.weight",
    "attn.q.weight": "self_attn.linear_q.weight",
    "attn.k.weight": "self_attn.linear_k.weight",
    "attn.v.weight": "self_attn.linear_v.weight",
    "attn.q_norm.weight": "self_attn.q_norm.weight",
    "attn.k_norm.weight": "self_attn.k_norm.weight",
    "attn.out.weight": "self_attn.linear_out.weight",
    "attn.out.bias": "self_attn.linear_out.bias",
    "conv.norm.weight": "norm_conv.weight",
    "conv.pw1.weight": "conv.pointwise_conv1.weight",
    "conv.pw1.bias": "conv.pointwise_conv1.bias",
    "conv.dw.weight": "conv.depthwise_conv.weight",
    "conv.dw.bias": "conv.depthwise_conv.bias",
    "conv.bn.weight": "conv.batch_norm.weight",
    "conv.bn.bias": "conv.batch_norm.bias",
    "conv.bn.mean": "conv.batch_norm.running_mean",
    "conv.bn.var": "conv.batch_norm.running_var",
    "conv.pw2.weight": "conv.pointwise_conv2.weight",
    "conv.pw2.bias": "conv.pointwise_conv2.bias",
}

DECODER_SUFFIXES = {
    "attn_norm.weight": "self_norm.weight",
    "attn_q.weight": "self_attention.q_proj.weight",
    "attn_k.weight": "self_attention.k_proj.weight",
    "attn_v.weight": "self_attention.v_proj.weight",
    "attn_o.weight": "self_attention.o_proj.weight",
    "attn_q_norm.weight": "self_attention.q_norm.weight",
    "attn_k_norm.weight": "self_attention.k_norm.weight",
    "cross_norm.weight": "cross_norm.weight",
    "cross_q.weight": "cross_attention.q_proj.weight",
    "cross_k.weight": "cross_attention.k_proj.weight",
    "cross_v.weight": "cross_attention.v_proj.weight",
    "cross_o.weight": "cross_attention.o_proj.weight",
    "cross_q_norm.weight": "cross_attention.q_norm.weight",
    "cross_k_norm.weight": "cross_attention.k_norm.weight",
    "ffn_norm.weight": "ffn_norm.weight",
    "ffn_gate.weight": "ffn.gate_proj.weight",
    "ffn_up.weight": "ffn.up_proj.weight",
    "ffn_down.weight": "ffn.down_proj.weight",
}

BOUNDARY_SUFFIXES = ("conv.weight", "conv.bias", "pw.weight", "pw.bias", "norm.weight", "norm.bias")


def map_name(name: str) -> str:
    if name in FIXED_NAMES:
        return FIXED_NAMES[name]
    match = re.fullmatch(r"enc\.pre\.conv\.(\d+)\.(weight|bias)", name)
    if match:
        return f"encoder.pre_encode.conv.{match.group(1)}.{match.group(2)}"
    match = re.fullmatch(r"enc\.blk\.(\d+)\.(.+)", name)
    if match:
        index, suffix = match.groups()
        return f"encoder.layers.{index}.{ENCODER_SUFFIXES[suffix]}"
    match = re.fullmatch(r"dec\.blk\.(\d+)\.(.+)", name)
    if match:
        index, suffix = match.groups()
        return f"transf_decoder._decoder.layers.{index}.{DECODER_SUFFIXES[suffix]}"
    match = re.fullmatch(r"wb\.blk\.(\d+)\.(.+)", name)
    if match:
        index, suffix = match.groups()
        if suffix not in BOUNDARY_SUFFIXES:
            raise KeyError(name)
        return f"aux_ctc.boundary_head.blocks.{index}.{suffix}"
    raise KeyError(f"unmapped GGUF tensor name: {name}")


class GGUFReader:
    def __init__(self, path: Path):
        self.path = path
        self.file = path.open("rb")
        self.metadata = {}
        magic = self.file.read(4)
        if magic != b"GGUF":
            raise ValueError(f"not a GGUF file: {path}")
        self.version = struct.unpack("<I", self.file.read(4))[0]
        if self.version != 3:
            raise ValueError(f"unsupported GGUF version {self.version}")
        tensor_count, kv_count = struct.unpack("<QQ", self.file.read(16))
        for _ in range(kv_count):
            key = self.read_string()
            value_type = struct.unpack("<I", self.file.read(4))[0]
            self.metadata[key] = self.read_value(value_type)
        self.tensors = {}
        for _ in range(tensor_count):
            name = self.read_string()
            rank = struct.unpack("<I", self.file.read(4))[0]
            dims = tuple(struct.unpack("<Q", self.file.read(8))[0] for _ in range(rank))
            ggml_type = struct.unpack("<I", self.file.read(4))[0]
            offset = struct.unpack("<Q", self.file.read(8))[0]
            if name in self.tensors:
                raise ValueError(f"duplicate GGUF tensor: {name}")
            self.tensors[name] = (dims, ggml_type, offset)
        alignment = int(self.metadata.get("general.alignment", 32))
        if alignment <= 0 or alignment & (alignment - 1):
            raise ValueError(f"invalid GGUF alignment {alignment}")
        position = self.file.tell()
        self.data_start = (position + alignment - 1) // alignment * alignment
        self.file.seek(self.data_start)

    def close(self) -> None:
        self.file.close()

    def read_string(self) -> str:
        length = struct.unpack("<Q", self.file.read(8))[0]
        return self.file.read(length).decode("utf-8")

    def read_value(self, value_type: int):
        if value_type == 8:
            return self.read_string()
        if value_type == 9:
            element_type = struct.unpack("<I", self.file.read(4))[0]
            length = struct.unpack("<Q", self.file.read(8))[0]
            return [self.read_value(element_type) for _ in range(length)]
        formats = {
            0: "<B",
            1: "<b",
            2: "<H",
            3: "<h",
            4: "<I",
            5: "<i",
            6: "<f",
            7: "<?",
            10: "<Q",
            11: "<q",
            12: "<d",
        }
        try:
            fmt = formats[value_type]
        except KeyError as exc:
            raise ValueError(f"unsupported GGUF metadata type {value_type}") from exc
        return struct.unpack(fmt, self.file.read(struct.calcsize(fmt)))[0]

    def tensor_nbytes(self, dims: tuple[int, ...], ggml_type: int) -> int:
        if any(dim <= 0 for dim in dims):
            raise ValueError(f"invalid tensor dimensions {dims}")
        elements = 1
        for dim in dims:
            elements *= dim
        if ggml_type == 0:
            return elements * 4
        if ggml_type == 1:
            return elements * 2
        if ggml_type == 8:
            if dims[0] % 32:
                raise ValueError(f"Q8_0 innermost dimension {dims[0]} is not a multiple of 32")
            return elements // 32 * 34
        raise ValueError(f"unsupported GGUF tensor type {ggml_type} ({GGUF_TYPES.get(ggml_type)})")

    def read_tensor(self, name: str) -> tuple[np.ndarray, tuple[int, ...], int]:
        dsize = {0: "<f4", 1: "<f2", 8: None}
        dims, ggml_type, offset = self.tensors[name]
        if ggml_type not in dsize:
            raise ValueError(f"unsupported tensor type {GGUF_TYPES.get(ggml_type)} for {name}")
        nbytes = self.tensor_nbytes(dims, ggml_type)
        position = self.data_start + offset
        self.file.seek(position)
        raw = self.file.read(nbytes)
        if len(raw) != nbytes:
            raise ValueError(f"truncated tensor data for {name}")
        elements = 1
        for dim in dims:
            elements *= dim
        if ggml_type == 8:
            blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 34)
            scale = blocks[:, :2].copy().view("<f2").astype(np.float32)
            quant = blocks[:, 2:].copy().view(np.int8).astype(np.float32)
            values = (quant * scale).reshape(-1)
        else:
            values = np.frombuffer(raw, dtype=dsize[ggml_type]).astype(np.float32, copy=False)
        return values, dims, ggml_type


def round_f32_to_bf16(values: np.ndarray) -> np.ndarray:
    bits = values.astype(np.float32, copy=False).view(np.uint32)
    finite = np.isfinite(values)
    if not finite.all():
        raise ValueError("non-finite value encountered while converting to BF16")
    rounded = bits + np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))
    return (rounded >> np.uint32(16)).astype(np.uint16)


def expected_shape(native_shape: tuple[int, ...], gguf_dims: tuple[int, ...]) -> bool:
    reversed_dims = tuple(reversed(gguf_dims))
    return native_shape in (
        reversed_dims,
        reversed_dims + (1,),
        (1,) + reversed_dims,
    )


def load_contract(path: Path) -> list[dict]:
    entries = []
    seen = set()
    for line_number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        family = json.loads(line)
        for index in range(family["copies"]):
            name = family["name"].replace("{i}", str(index))
            if name in seen:
                raise ValueError(f"duplicate contract name {name} on line {line_number}")
            seen.add(name)
            entries.append(
                {
                    "name": name,
                    "dtype": family["dtype"],
                    "shape": family["shape"],
                    "family": family["name"],
                    "index": index,
                }
            )
    return entries


def build_plan(reader: GGUFReader, contract: list[dict]) -> list[dict]:
    source_by_native = {}
    for name, (dims, ggml_type, offset) in reader.tensors.items():
        native = map_name(name)
        if native in source_by_native:
            raise ValueError(f"two GGUF tensors map to {native}: {source_by_native[native]} and {name}")
        source_by_native[native] = name
    plan = []
    used_sources = set()
    for entry in contract:
        name = entry["name"]
        dtype = entry["dtype"]
        shape = entry["shape"]
        if dtype == "I64":
            if name in source_by_native:
                raise ValueError(f"GGUF unexpectedly supplies I64 contract tensor {name}")
            plan.append(
                {
                    "name": name,
                    "dtype": "I64",
                    "shape": shape,
                    "nbytes": 8,
                    "source": None,
                }
            )
            continue
        if dtype != "BF16":
            raise ValueError(f"unsupported contract dtype {dtype} for {name}")
        if name not in source_by_native:
            raise ValueError(f"GGUF is missing contract tensor {name}")
        source = source_by_native[name]
        dims, ggml_type, offset = reader.tensors[source]
        used_sources.add(source)
        if not expected_shape(tuple(shape), dims):
            raise ValueError(
                f"shape mismatch for {name}: contract {shape}, GGUF dims {dims}"
            )
        source_elements = 1
        for dim in dims:
            source_elements *= dim
        native_elements = 1
        for dim in shape:
            native_elements *= dim
        if source_elements != native_elements:
            raise ValueError(f"element count mismatch for {name}")
        plan.append(
            {
                "name": name,
                "dtype": "BF16",
                "shape": shape,
                "nbytes": native_elements * 2,
                "source": source,
                "source_dims": dims,
                "source_type": ggml_type,
                "source_offset": offset,
                "elements": native_elements,
            }
        )
    unused = set(reader.tensors) - used_sources
    if unused:
        raise ValueError(f"GGUF tensors not present in the contract: {sorted(unused)}")
    return plan


def write_safetensors(reader: GGUFReader, plan: list[dict], output: Path) -> dict:
    if output.is_symlink():
        output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with reader.path.open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    header = {
        "__metadata__": {
            "format": "pt",
            "converter": "benchmarks/convert_gguf_native.py",
            "source_gguf": reader.path.name,
            "source_sha256": digest.hexdigest(),
        }
    }
    offset = 0
    for item in plan:
        header[item["name"]] = {
            "dtype": item["dtype"],
            "shape": item["shape"],
            "data_offsets": [offset, offset + item["nbytes"]],
        }
        offset += item["nbytes"]
    header_bytes = json.dumps(header, separators=(",", ":"), sort_keys=False).encode("utf-8")
    temporary = output.with_name(output.name + ".tmp")
    stats = {"elements": 0, "tensors": 0, "bytes": offset, "q8": 0, "f16": 0, "f32": 0, "i64": 0}
    try:
        with temporary.open("wb") as out:
            out.write(struct.pack("<Q", len(header_bytes)))
            out.write(header_bytes)
            for item in plan:
                if item["dtype"] == "I64":
                    out.write(b"\x00" * 8)
                    stats["i64"] += 1
                    stats["tensors"] += 1
                    continue
                values, dims, ggml_type = reader.read_tensor(item["source"])
                if values.size != item["elements"]:
                    raise ValueError(f"element count changed for {item['name']}")
                out.write(round_f32_to_bf16(values).tobytes())
                stats["elements"] += int(values.size)
                stats["tensors"] += 1
                if ggml_type == 8:
                    stats["q8"] += 1
                elif ggml_type == 1:
                    stats["f16"] += 1
                elif ggml_type == 0:
                    stats["f32"] += 1
            if out.tell() != 8 + len(header_bytes) + offset:
                raise ValueError("unexpected output size")
        temporary.replace(output)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf", type=Path, default=DEFAULT_GGUF)
    parser.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    reader = GGUFReader(args.gguf)
    try:
        contract = load_contract(args.contract)
        plan = build_plan(reader, contract)
        summary = {
            "gguf": str(args.gguf),
            "contract": str(args.contract),
            "output": str(args.output.resolve() if args.output.is_symlink() else args.output),
            "planned_tensors": len(plan),
            "planned_bf16_tensors": sum(item["dtype"] == "BF16" for item in plan),
            "planned_i64_tensors": sum(item["dtype"] == "I64" for item in plan),
            "payload_bytes": sum(item["nbytes"] for item in plan),
            "gguf_metadata_keys": len(reader.metadata),
        }
        if args.dry_run:
            print(json.dumps(summary, indent=2))
            return 0
        stats = write_safetensors(reader, plan, args.output)
        summary.update(stats)
        print(json.dumps(summary, indent=2))
        return 0
    finally:
        reader.close()


if __name__ == "__main__":
    sys.exit(main())
