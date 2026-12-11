"""Emit Nano's executable shape contract from the exact local Safetensors header."""
import argparse
import collections
import json
import math
import re
import struct
from pathlib import Path


def inventory(checkpoint):
    with checkpoint.open("rb") as f:
        size, = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(size))
    header.pop("__metadata__", None)
    families = {}
    counts = collections.Counter()
    for name, info in sorted(header.items()):
        family = re.sub(r"(?<=layers\.)\d+|(?<=blocks\.)\d+", "{i}", name)
        schema = info["dtype"], info["shape"]
        if family in families and families[family] != schema:
            raise ValueError(f"non-uniform shape or dtype in {family}")
        families[family] = schema
        counts[family] += 1
    return [dict(name=k, dtype=dtype, shape=shape, copies=counts[k],
                 elements=counts[k] * math.prod(shape))
            for k, (dtype, shape) in families.items()]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    for row in inventory(args.checkpoint):
        print(json.dumps(row, separators=(",", ":")))
