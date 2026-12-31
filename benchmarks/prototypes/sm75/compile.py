"""Build the focused decoder and boundary tests against the current native source."""

import argparse
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
NATIVE = HERE.parents[2] / "native/nano"


def kernel(s, signature):
    # These reference functions have their only unindented closing brace at the end.
    pos = s.index(signature)
    return s[pos : s.index("\n}", pos) + 2] + "\n"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=Path("build/sm75-ops"))
    cli.add_argument("--ccbin", default="g++-15")
    cli.add_argument("targets", nargs="*", default=["fuse", "gelu", "prompt-test"])
    args = cli.parse_args()
    headers = args.out / "include"
    headers.mkdir(exist_ok=True, parents=True)
    cuda = (NATIVE / "cuda.cu").read_text()
    refs = "".join(
        kernel(cuda, k)
        for k in [
            "__global__ void boundary_gelu_checked",
            "__device__ __forceinline__ float nano_exp_scalar",
            "__device__ __forceinline__ float block_reduce_sum_8",
            "__device__ __forceinline__ float block_reduce_max_8",
            "template<int QMODE, bool Dynamic = false>\n__global__ void attn_fused2_kernel",
            "__device__ __forceinline__ float block_reduce_sum_par",
            "__global__ void decoder_cache_write",
        ]
    )
    (headers / "sm75_refs.cuh").write_text(refs)
    for t in args.targets:
        if t not in ("fuse", "gelu", "prompt-test"):
            cli.error("expected fuse, gelu or prompt-test")
        subprocess.run(
            [
                "nvcc",
                "-std=c++17",
                "-O3",
                "-arch=sm_75",
                "-ccbin",
                args.ccbin,
                "-lineinfo",
                "-Xptxas=-v",
                "-I" + str(headers),
                "-I" + str(HERE.parent),
                "-I" + str(NATIVE),
                str(HERE / (t + ".cu")),
                "-o",
                str(args.out / t),
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
