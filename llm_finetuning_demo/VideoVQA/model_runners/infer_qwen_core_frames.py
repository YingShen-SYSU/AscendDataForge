#!/usr/bin/env python3
"""Sharded Qwen2.5-VL core-frame generation with auditable JSONL outputs."""
import argparse, json, os, shutil, subprocess, sys, time
from pathlib import Path

from qwen_core_frames_common import load_evidence_predictions, patch_peft_dispatch, prompt_text, read_rows, resolve_images, row_id

def parse_args():
    p=argparse.ArgumentParser(); p.add_argument("--annotations",type=Path,required=True); p.add_argument("--image-root",type=Path,required=True)
    p.add_argument("--model-path",type=Path,required=True); p.add_argument("--adapter",type=Path); p.add_argument("--mode",choices=("evidence","direct_answer","answer"),required=True)
    p.add_argument("--evidence-predictions",type=Path); p.add_argument("--output",type=Path,required=True); p.add_argument("--gpus",required=True)
    p.add_argument("--max-new-tokens",type=int,default=256); p.add_argument("--min-pixels",type=int,default=100352); p.add_argument("--max-pixels",type=int,default=151200)
    p.add_argument("--worker",action="store_true"); p.add_argument("--start",type=int); p.add_argument("--end",type=int); p.add_argument("--shard-index",type=int); p.add_argument("--dry-run",action="store_true")
    return p.parse_args()

def worker(a):
    import torch
    from peft import PeftModel
    from qwen_vl_utils import process_vision_info
    from transformers import AutoModelForImageTextToText,AutoProcessor
    rows=read_rows(a.annotations); evidence=load_evidence_predictions(a.evidence_predictions,rows)
    if a.mode=="answer" and evidence is None: raise ValueError("answer inference requires evidence predictions")
    processor=AutoProcessor.from_pretrained(str(a.model_path),trust_remote_code=True,local_files_only=True)
    model=AutoModelForImageTextToText.from_pretrained(str(a.model_path),dtype=torch.bfloat16,device_map={"":0},attn_implementation="sdpa",trust_remote_code=True,local_files_only=True,low_cpu_mem_usage=True)
    if a.adapter:
        patch_peft_dispatch(); model=PeftModel.from_pretrained(model,str(a.adapter),is_trainable=False)
    model.eval(); a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open("x",encoding="utf-8") as handle, torch.inference_mode():
        for index in range(a.start,a.end):
            row=rows[index]; paths=resolve_images(row,a.image_root); generated=evidence[row_id(row)] if evidence else None; user_text=prompt_text(row,a.mode,generated)
            content=[{"type":"image","image":str(path),"min_pixels":a.min_pixels,"max_pixels":a.max_pixels} for path in paths]+[{"type":"text","text":user_text}]
            messages=[{"role":"user","content":content}]; rendered=processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
            image_inputs,video_inputs=process_vision_info(messages); inputs=processor(text=[rendered],images=image_inputs,videos=video_inputs,padding=True,return_tensors="pt").to(next(model.parameters()).device)
            generated_ids=model.generate(**inputs,max_new_tokens=a.max_new_tokens,do_sample=False,use_cache=True)
            continuation=generated_ids[:,inputs.input_ids.shape[-1]:]; prediction=processor.batch_decode(continuation,skip_special_tokens=True,clean_up_tokenization_spaces=False)[0].strip()
            if not prediction: raise ValueError(f"empty prediction at index={index}")
            record={"id":row_id(row),"index":index,"video_path":row.get("video_path"),"frame_paths":[str(path) for path in paths],"question":row["question"],"prompt":{"mode":a.mode,"user_text":user_text,"chat_user_content":"\n".join(["<image>"]*len(paths)+[user_text])},"prediction":prediction,"model_output":prediction,"reference_answer":row.get("answer"),"reference_evidence":row.get("evidence"),"official_options":row.get("options") or row.get("official_options") or [],"generated_evidence":generated,"model":{"base_model":str(a.model_path),"adapter":str(a.adapter) if a.adapter else None},"generation":{"do_sample":False,"max_new_tokens":a.max_new_tokens}}
            handle.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+"\n"); handle.flush(); print(json.dumps({"index":index,"mode":a.mode,"chars":len(prediction)},sort_keys=True),flush=True)
    return 0

def orchestrate(a):
    rows=read_rows(a.annotations); gpus=[int(value) for value in a.gpus.split(",") if value.strip()]
    if not gpus or any(value<0 for value in gpus): raise ValueError("gpus must be comma-separated non-negative integers")
    if a.mode=="answer": load_evidence_predictions(a.evidence_predictions,rows)
    for row in rows: resolve_images(row,a.image_root)
    contract={"status":"dry_run_passed" if a.dry_run else "starting","rows":len(rows),"mode":a.mode,"gpus":gpus,"adapter":str(a.adapter) if a.adapter else None,"output":str(a.output)}
    if a.dry_run: print(json.dumps(contract,sort_keys=True)); return 0
    if a.output.exists(): raise FileExistsError(a.output)
    parts=Path(str(a.output)+".parts")
    if parts.exists(): raise FileExistsError(parts)
    parts.mkdir(parents=True); processes=[]; chunk=(len(rows)+len(gpus)-1)//len(gpus); script=Path(__file__).resolve()
    for shard,gpu in enumerate(gpus):
        start=shard*chunk; end=min(len(rows),start+chunk)
        if start>=end: continue
        part=parts/f"part-{shard:03d}.jsonl"; log=(parts/f"part-{shard:03d}.log").open("x",encoding="utf-8")
        command=[sys.executable,str(script),"--worker","--annotations",str(a.annotations),"--image-root",str(a.image_root),"--model-path",str(a.model_path),"--mode",a.mode,"--output",str(part),"--gpus",str(gpu),"--start",str(start),"--end",str(end),"--shard-index",str(shard),"--max-new-tokens",str(a.max_new_tokens),"--min-pixels",str(a.min_pixels),"--max-pixels",str(a.max_pixels)]
        if a.adapter: command += ["--adapter",str(a.adapter)]
        if a.evidence_predictions: command += ["--evidence-predictions",str(a.evidence_predictions)]
        env=os.environ.copy(); env["CUDA_VISIBLE_DEVICES"]=str(gpu); processes.append((shard,subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT),log,part))
    failures=[]
    for shard,process,log,part in processes:
        code=process.wait(); log.close()
        if code!=0: failures.append({"shard":shard,"exit_code":code,"log":str(parts/f"part-{shard:03d}.log")})
    if failures:
        (parts/"FAILED.json").write_text(json.dumps(failures,indent=2)+"\n",encoding="utf-8"); raise RuntimeError(f"inference shards failed: {failures}")
    merged=[]
    for _,_,_,part in processes: merged.extend(read_rows(part))
    merged.sort(key=lambda item:int(item["index"])); expected=[row_id(row) for row in rows]; observed=[str(item["id"]) for item in merged]
    if observed!=expected: raise ValueError("merged inference IDs/order mismatch")
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open("x",encoding="utf-8") as handle:
        for record in merged: handle.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+"\n")
    summary={"status":"passed","rows":len(merged),"mode":a.mode,"gpus":gpus,"output":str(a.output),"adapter":str(a.adapter) if a.adapter else None,"completed_at":time.time()}
    (Path(str(a.output)+".summary.json")).write_text(json.dumps(summary,indent=2,sort_keys=True)+"\n",encoding="utf-8"); shutil.rmtree(parts); print(json.dumps(summary,sort_keys=True)); return 0

def main():
    a=parse_args()
    if a.worker:
        if a.start is None or a.end is None: raise ValueError("worker requires start/end")
        return worker(a)
    return orchestrate(a)

if __name__=="__main__": raise SystemExit(main())
