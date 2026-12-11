"""Measure one resident native Nano process, or interleave two builds on identical requests."""
import argparse
import contextlib
import json
import os
import subprocess
import time
from pathlib import Path

from official_benchmark import MODEL, ROOT, load_samples, score, sha256, timestamp_metrics


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=ROOT/"build/nano/nano")
    parser.add_argument("--compare", type=Path)
    parser.add_argument("--corpus", choices=("pinned","synthetic"), default="pinned")
    parser.add_argument("--mode", choices=("text","boundary","ctc","forced"), action="append")
    parser.add_argument("--sample-id", action="append")
    parser.add_argument("--device", choices=("cpu","cuda","vulkan"), default="cpu")
    parser.add_argument("--compare-device", choices=("cpu","cuda","vulkan"), default=None,
                        help="device for the --compare arm (defaults to --device)")
    parser.add_argument("--threads",type=int,default=6)
    parser.add_argument("--repetitions",type=int,default=3)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if args.threads<1 or args.repetitions<1:
        parser.error("threads and repetitions must be positive")
    corpus,samples,source=load_samples(args.corpus,"verbatim")
    selected=[samples[s] for s in args.sample_id] if args.sample_id else samples.values()
    for sample in selected:
        if sha256(sample.audio)!=sample.audio_sha256:
            raise ValueError(f"audio hash mismatch for {sample.id}")
    paths=[args.binary] + ([args.compare] if args.compare else [])
    weights=sha256(MODEL/"model.safetensors")
    temperature=next((p.parent/"temp" for p in Path("/sys/class/thermal").glob("thermal_zone*/type")
                      if p.read_text().strip()=="x86_pkg_temp"),None)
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
        arm_devices=[args.device, args.compare_device or args.device]
        for index,path in enumerate(paths):
            cmd=[str(path.resolve()),"--model",str(MODEL),"--threads",str(args.threads),"--device",arm_devices[index],"--jsonl"]
            proc=stack.enter_context(subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True))
            stack.callback(proc.kill)
            proc_list.append(proc)
            write(type="setup",arm=index,binary_sha256=sha256(path),command=cmd,corpus=corpus,
                  model_sha256=weights,device=arm_devices[index],threads=args.threads,
                  dispatch_env={k:v for k,v in os.environ.items() if k.startswith(("NANO_","OPENBLAS_"))},
                  load_condition="fresh process, checkpoint hashed before launch",**source)
        for sample in selected:
            for mode in args.mode or ["text"]:
                data={"audio":str(sample.audio),"language":sample.language,
                      "timing":{"text":"none","forced":"boundary"}.get(mode,mode)}
                if mode=="forced": data["align"]=sample.reference
                for rep in range(args.repetitions+1):
                    order=list(enumerate(proc_list))
                    if rep%2==0: order.reverse()
                    for arm,proc in order:
                        start=time.perf_counter()
                        row=request(proc,data)
                        seconds=time.perf_counter()-start
                        text=row["text"]
                        metrics={}
                        if mode!="text":
                            metrics=timestamp_metrics(sample,mode,{"words":row["chunks"]},row["audio_seconds"])
                        write(type="sample",arm=arm,id=sample.id,mode=mode,language=sample.language,rep=rep,
                              warmup=rep==0,seconds=seconds,rtfx=row["audio_seconds"]/seconds,
                              exact=text==sample.expected if sample.expected is not None and mode!="forced" else None,
                              score=score(sample.reference,text,sample.language) if mode!="forced" else None,
                              cpu_pkg_mC=int(temperature.read_text()) if temperature else None,
                              audio_sha256=sample.audio_sha256,**row,**metrics)
        for proc in proc_list:
            proc.stdin.close()
            if proc.wait()!=0: raise RuntimeError("Native runtime failed during shutdown")
        write(type="finish")


if __name__=="__main__":
    run()
