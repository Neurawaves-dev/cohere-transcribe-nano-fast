#!/usr/bin/env python3
"""Pack the native Nano CUDA matrices once, preserving every GGUF Q8_0 block."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import struct
import tempfile

import numpy as np

from convert_gguf_native import DEFAULT_CONTRACT, DEFAULT_GGUF, GGUFReader, build_plan, load_contract

FORMAT = "nano.cuda.q8_0.v1"


def column_tiles(name: str) -> bool:
    return (name.startswith("encoder.") or name.endswith(".encoder_bridge.weight")
            or name.endswith((".cross_attention.k_proj.weight", ".cross_attention.v_proj.weight")))


def validate_output(source: Path, output: Path, force: bool) -> None:
    if output.resolve() == source.resolve() or output.is_symlink():
        raise ValueError("choose a separate, non-symlink output")
    if output.exists():
        if not output.is_file() or source.exists() and output.samefile(source):
            raise ValueError("choose a separate, regular output file")
        if not force:
            raise FileExistsError(f"output already exists: {output} (choose a new path or use --force)")


def publish_pack(temporary: Path, source: Path, output: Path, force: bool) -> None:
    validate_output(source, output, force)
    if force:
        temporary.replace(output)
    else:
        # Create the final name atomically without overwriting a destination
        # created while packing. The temporary file is on the same filesystem.
        os.link(temporary, output)


def pack(source: Path, output: Path, *, force: bool = False) -> dict:
    validate_output(source, output, force)
    reader = GGUFReader(source)
    tmp = None
    try:
        plan = build_plan(reader, load_contract(DEFAULT_CONTRACT))
        header = {"__metadata__": {"format": FORMAT, "source": source.name}}
        offset = 0
        matrices = 0

        def field(name, dtype, shape):
            nonlocal offset
            end = offset + int(np.prod(shape)) * {"I8": 1, "F16": 2, "F32": 4}[dtype]
            header[name] = dict(dtype=dtype, shape=shape, data_offsets=[offset, end])
            offset = end

        for item in plan:
            if item["source"] is None:  # Unused batch-normalization counters
                continue
            name, shape = item["name"], item["shape"]
            if item["source_type"] == 8:
                n, k = shape[:2]
                if n * k != item["elements"] or n % 64 or k % 32:
                    raise ValueError(f"unsupported Q8 matrix {name} {shape}")
                cols = column_tiles(name)
                field(name, "I8", [k // 4, n, 4] if cols else [n, k])
                field(name + ".scale", "F16", [k // 32, n] if cols else [n, k // 32])
                matrices += 1
            else:
                field(name, "F32", shape)
        if matrices != 335:
            raise ValueError(f"expected 335 Q8 matrices, got {matrices}")
        blob = json.dumps(header, separators=(",", ":")).encode()
        blob += b" " * (-len(blob) % 8)
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as out:
            tmp = Path(out.name)
            out.write(struct.pack("<Q", len(blob)))
            out.write(blob)
            for item in plan:
                if item["source"] is None:
                    continue
                name = item["name"]
                if item["source_type"] == 8:
                    n, k = item["shape"][:2]
                    reader.file.seek(reader.data_start + item["source_offset"])
                    blocks = np.fromfile(reader.file, dtype="u1", count=n * k // 32 * 34).reshape(n, k // 32, 34)
                    scales = blocks[:, :, :2].copy().view("<f2").reshape(n, k // 32)
                    if not np.isfinite(scales).all():
                        raise ValueError(f"non-finite Q8 scale in {name}")
                    codes = blocks[:, :, 2:].reshape(n, k // 4, 4)
                    if column_tiles(name):
                        codes, scales = codes.transpose(1, 0, 2), scales.T
                    out.write(codes.tobytes())
                    out.write(scales.tobytes())
                else:
                    values, _, _ = reader.read_tensor(item["source"])
                    if not np.isfinite(values).all():
                        raise ValueError(f"non-finite values in {name}")
                    out.write(values.astype("<f4", copy=False).tobytes())
            if out.tell() != 8 + len(blob) + offset:
                raise ValueError("packed payload length mismatch")
        publish_pack(tmp, source, output, force)
        return dict(output=str(output), matrices=matrices, bytes=output.stat().st_size)
    finally:
        reader.close()
        if tmp is not None:
            tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf", type=Path, default=DEFAULT_GGUF)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--force", action="store_true", help="replace an existing regular output file")
    args = parser.parse_args()
    try:
        print(json.dumps(pack(args.gguf, args.output, force=args.force)))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
