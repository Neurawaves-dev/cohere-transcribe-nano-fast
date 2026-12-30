"""Measure one resident native Nano process, or interleave two builds on identical requests."""
import argparse
import contextlib
import json
import os
import re
import subprocess
import time
from pathlib import Path

from official_benchmark import MODEL, ROOT, load_samples, score, sha256, timestamp_metrics


def public_path(path):
    """Keep checkout-relative paths and conceal paths outside the checkout."""
    path = Path(os.path.abspath(path))
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return "<external path>"


def arm_configuration(binary, model, device, pack, source_gguf, threads):
    if pack is not None and device != "cuda":
        raise ValueError("--cuda-q8 requires --device cuda (in its own arm)")
    if source_gguf is not None and pack is None:
        raise ValueError("a source GGUF may only be recorded with a packed arm")
    binary, model = binary.absolute(), model.absolute()
    weights = pack.absolute() if pack is not None else model / "model.safetensors"
    weight_hash = sha256(weights)
    cmd = [str(binary), "--model", str(model), "--threads", str(threads), "--device", device]
    logged = [public_path(binary), "--model", public_path(model), "--threads", str(threads), "--device", device]
    if pack is not None:
        cmd += ["--cuda-q8", str(weights)]
        logged += ["--cuda-q8", public_path(weights)]
    files = ("config.json", "processor_config.json", "generation_config.json", "tokenizer.json",
             "tokenizer_config.json", "alignment_tokenizer/tokenizer.json",
             "alignment_tokenizer/tokenizer_config.json")
    evidence = dict(
        binary_sha256=sha256(binary), command=logged + ["--jsonl"], device=device, threads=threads,
        weight_format="nano.cuda.q8_0.v1" if pack is not None else "checkpoint",
        weight_sha256=weight_hash,
        model_sha256=weight_hash if pack is None else None,
        metadata_sha256={name: sha256(model / name) for name in files},
        load_condition="fresh process, runtime assets hashed before launch",
    )
    if source_gguf is not None:
        # The caller supplies this source identity; this is not a pack-inversion check.
        evidence["reported_source_gguf_sha256"] = sha256(source_gguf)
    return cmd + ["--jsonl"], evidence


def validate_device(row, setup):
    effective = row.get("effective_device", row.get("device"))
    if effective != setup["device"]:
        raise RuntimeError(f"requested {setup['device']}, got effective device {effective}")
    if setup["weight_format"] == "nano.cuda.q8_0.v1" and row.get("weights") != setup["weight_format"]:
        raise RuntimeError("packed CUDA arm did not report packed weights")


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=ROOT/"build/nano/nano")
    parser.add_argument("--compare", type=Path)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--compare-model", type=Path)
    parser.add_argument("--cuda-q8", type=Path, metavar="PACK")
    parser.add_argument("--compare-cuda-q8", type=Path, metavar="PACK")
    parser.add_argument("--source-gguf", type=Path, help="optional, caller-reported GGUF source identity")
    parser.add_argument("--compare-source-gguf", type=Path)
    parser.add_argument("--corpus", choices=("pinned","synthetic"), default="pinned")
    parser.add_argument("--mode", choices=("text","boundary","ctc","forced"), action="append")
    parser.add_argument("--sample-id", action="append")
    parser.add_argument("--device", choices=("cpu","cuda","vulkan"), default="cpu")
    parser.add_argument("--compare-device", choices=("cpu","cuda","vulkan"), default=None,
                        help="device for the --compare arm (defaults to --device)")
    parser.add_argument("--threads",type=int,default=6)
    parser.add_argument("--repetitions",type=int,default=3)
    parser.add_argument("--output",type=Path,default=ROOT/"outputs/native-benchmark.jsonl",
                        help="new local JSONL file (existing files are never overwritten)")
    args=parser.parse_args()
    if args.threads<1 or args.repetitions<1:
        parser.error("threads and repetitions must be positive")
    if args.compare is None and any(value is not None for value in (
            args.compare_model, args.compare_device, args.compare_cuda_q8, args.compare_source_gguf)):
        parser.error("comparison options require --compare")
    try:
        arms = [arm_configuration(args.binary, args.model, args.device, args.cuda_q8,
                                  args.source_gguf, args.threads)]
        if args.compare is not None:
            arms.append(arm_configuration(args.compare, args.compare_model or args.model,
                                         args.compare_device or args.device, args.compare_cuda_q8,
                                         args.compare_source_gguf, args.threads))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    corpus,samples,source=load_samples(args.corpus,"verbatim")
    selected=[samples[s] for s in args.sample_id] if args.sample_id else samples.values()
    for sample in selected:
        if sha256(sample.audio)!=sample.audio_sha256:
            raise ValueError(f"audio hash mismatch for {sample.id}")
    temperature=next((p.parent/"temp" for p in Path("/sys/class/thermal").glob("thermal_zone*/type")
                      if p.read_text().strip()=="x86_pkg_temp"),None)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x",encoding="utf-8",buffering=1) as out, contextlib.ExitStack() as stack:
        def write(**row): print(json.dumps(row,ensure_ascii=False),file=out)
        def request(proc,data):
            print(json.dumps(data),file=proc.stdin,flush=True)
            line=proc.stdout.readline()
            if not line: raise RuntimeError(f"Native process exited: {proc.poll()}")
            row=json.loads(line)
            if "error" in row: raise ValueError(row["error"])
            return row
        proc_list=[]
        for index,(cmd, setup) in enumerate(arms):
            proc=stack.enter_context(subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True))
            stack.callback(proc.kill)
            proc_list.append(proc)
            write(type="setup",arm=index,corpus=corpus,
                  dispatch_env={k:(v if re.fullmatch(r"[A-Za-z0-9_.+-]+",v) else "<redacted>")
                                for k,v in os.environ.items() if k.startswith(("NANO_","OPENBLAS_"))},
                  **setup,**source)
        for sample in selected:
            for mode in args.mode or ["text"]:
                data={"audio":str(sample.audio),"language":sample.language,
                      "timing":{"text":"none","forced":"boundary"}.get(mode,mode)}
                if mode=="forced": data["align"]=sample.reference
                for rep in range(args.repetitions+1):
                    order=list(enumerate(proc_list))
                    if rep%2==0: order.reverse()
                    observed={}
                    for arm,proc in order:
                        start=time.perf_counter()
                        row=request(proc,data)
                        seconds=time.perf_counter()-start
                        validate_device(row, arms[arm][1])
                        text=row["text"]
                        observed[arm]=(text, row["chunks"], row.get("alignment_error"))
                        metrics={}
                        if mode!="text":
                            metrics=timestamp_metrics(sample,mode,{"words":row["chunks"]},row["audio_seconds"])
                        row["input"] = public_path(sample.audio)
                        write(type="sample",arm=arm,id=sample.id,mode=mode,language=sample.language,rep=rep,
                              warmup=rep==0,seconds=seconds,rtfx=row["audio_seconds"]/seconds,
                              exact=text==sample.expected if sample.expected is not None and mode!="forced" else None,
                              score=score(sample.reference,text,sample.language) if mode!="forced" else None,
                              cpu_pkg_mC=int(temperature.read_text()) if temperature else None,
                              audio_sha256=sample.audio_sha256,**row,**metrics)
                    if len(observed)==2:
                        write(type="comparison",id=sample.id,mode=mode,rep=rep,warmup=rep==0,
                              text_equal=observed[0][0]==observed[1][0],
                              timestamps_equal=observed[0][1]==observed[1][1],
                              alignment_errors_equal=observed[0][2]==observed[1][2])
        for proc in proc_list:
            proc.stdin.close()
            if proc.wait()!=0: raise RuntimeError("Native runtime failed during shutdown")
        write(type="finish")


if __name__=="__main__":
    run()
