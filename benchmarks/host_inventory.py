"""Record local benchmark context without modifying affinity, power or clocks."""
import hashlib
import json
import os
import platform
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def command(*args):
    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=12)
    except (OSError, subprocess.TimeoutExpired) as err:
        return str(err)
    return (result.stdout or result.stderr).strip()


def snapshot():
    model_dir = ROOT / "models/cohere-transcribe-2.0-nano"
    assets = [*sorted(model_dir.glob("*.json")), model_dir / "model.safetensors",
              model_dir / "fp8_scales.safetensors", model_dir / "alignment_tokenizer/tokenizer.json",
              model_dir / "tests/samples.json",
              ROOT / "benchmarks/manifests/cohere-nano-local-28.json",
              *ROOT.glob("models/*/*.gguf"), ROOT / "third_party/crispasr-0.8.57-vulkan/app/crispasr"]
    def file_info(path):
        with path.open("rb") as f:
            return {"bytes":path.stat().st_size,"sha256":hashlib.file_digest(f,"sha256").hexdigest()}
    cpu = Path("/proc/cpuinfo").read_text().split("\n\n")[0]
    flags = next(line.split(":")[1].split() for line in cpu.splitlines() if line.startswith("flags"))
    return {
        "date":datetime.now().astimezone().isoformat(), "kernel":platform.release(),
        "git":command("git","-C",str(ROOT),"rev-parse","HEAD"),
        "reference_git":command("git","-C",str(ROOT/"third_party/transformers-reference"),"rev-parse","HEAD"),
        "local_tools_git":command("git","-C",str(ROOT.parent/"cohere-transcribe-2-optimization/CrispASR"),"rev-parse","HEAD"),
        "cpu":command("lscpu"), "affinity":sorted(os.sched_getaffinity(0)),
        "flags":dict((k,k in flags) for k in ["avx2","fma","avx_vnni","avx512f","f16c"]),
        "thread_governors":sorted({p.read_text().strip() for p in Path("/sys/devices/system/cpu").glob("cpu*/cpufreq/scaling_governor")}),
        "thermals_mC":{(p/"type").read_text().strip():(p/"temp").read_text().strip()
                       for p in Path("/sys/class/thermal").glob("thermal_zone*") if os.access(p/"temp",os.R_OK)},
        "ac_online":command("cat","/sys/class/power_supply/ACAD/online"),
        "free_bytes":shutil.disk_usage(ROOT).free, "memory":command("free","-b"),
        "gpu":command("nvidia-smi","--query-gpu=name,uuid,driver_version,memory.total,temperature.gpu","--format=csv"),
        "compilers":{c:command(c,"--version").splitlines()[0] for c in ["g++","clang++","rustc","cmake"]},
        "nvcc":command("/opt/cuda/bin/nvcc","--version"),
        "libraries":dict((p,command("pkg-config","--modversion",p)) for p in ["openblas","sndfile","fftw3f","samplerate","icu-uc","vulkan"]),
        "assets":{str(p.relative_to(ROOT)):file_info(p) for p in assets}
    }


if __name__ == "__main__":
    print(json.dumps(snapshot(),indent=2))
