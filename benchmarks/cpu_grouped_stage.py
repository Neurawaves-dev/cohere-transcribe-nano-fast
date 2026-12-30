"""One explicit, monitored build/test stage after laptop cooling is fixed."""
import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
BUILD = "build/nano-cpu-grouped-144"
TEST = BUILD + "/nano_grouped_q8_test"
STAGES = {
    "configure": ["cmake", "-S", "native/nano", "-B", BUILD, "-G", "Ninja",
                  "-DCMAKE_BUILD_TYPE=Release", "-DNANO_Q8=ON", "-DNANO_PANEL_GEMM=ON",
                  "-DNANO_CPU_GROUPED_Q8=ON", "-DNANO_CUDA=OFF", "-DNANO_VULKAN=OFF"],
    "build-test": ["cmake", "--build", BUILD, "--target", "nano_grouped_q8_test", "-j1"],
    "check-off": [TEST],
    "check-on": [TEST],
    "build-nano": ["cmake", "--build", BUILD, "--target", "nano", "-j1"],
}


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    args = parser.parse_args()
    sensor = next(p.parent / "temp" for p in Path("/sys/class/thermal").glob("thermal_zone*/type")
                  if p.read_text().strip() == "x86_pkg_temp")

    def temp():
        return int(sensor.read_text()) / 1000

    def check_resources():
        if shutil.disk_usage(ROOT).free < 3 * 2**30:
            raise RuntimeError("Storage guard: need 3 GiB free")
        if int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0]) < 3 * 2**20:
            raise RuntimeError("Memory guard: need 3 GiB available")

    check_resources()
    peak = temp()
    if not 0 < peak <= 60:
        raise RuntimeError(f"Need valid package reading <=60 C; got {peak} C")
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("NANO_", "GOMP_", "OPENBLAS_", "OMP_"))}
    env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               NANO_CPU_GROUPED_Q8="1" if args.stage == "check-on" else "0",
               NANO_CPU_GROUPED_Q8_TRACE="1")
    cmd = ["nice", "-n", "12", *STAGES[args.stage]]
    print(json.dumps(dict(stage=args.stage, cmd=cmd, start_C=peak)), flush=True)
    start = time.monotonic()
    with subprocess.Popen(cmd, cwd=ROOT, env=env, start_new_session=True) as proc:
        try:
            while proc.poll() is None:
                current = temp()
                peak = max(peak, current)
                if current <= 0 or peak >= 90 or time.monotonic() - start > 85:
                    raise RuntimeError("Thermal, sensor or timeout stop. Do not retry without review.")
                check_resources()
                time.sleep(.05)
            peak = max(peak, temp())
            if proc.returncode or peak >= 90:
                raise RuntimeError("Nonzero exit or thermal stop")
        finally:
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
            print(json.dumps(dict(stage=args.stage, peak_C=peak, elapsed_s=time.monotonic()-start,
                                  exit_code=proc.returncode)), flush=True)


if __name__ == "__main__":
    run()
