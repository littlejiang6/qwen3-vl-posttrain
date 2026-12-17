"""Run the frozen five-arm evaluation bundle. Only 'run' loads model weights on a GPU."""
import argparse
from collections import defaultdict
import gc
import hashlib
import json
from pathlib import Path
import sqlite3
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.bootstrap_ci import bootstrap_ci
from evaluation.evaluate_counterfactual import counterfactual_records
from evaluation.inference_engine import (QwenVLInferenceEngine, build_messages, build_prompt,
    configure_image_processor, generation_kwargs, processor_pixel_bounds, visual_input_metrics)
from evaluation.record_baseline import read_jsonl, sha256_file
from evaluation.run_inference import load_manifest, write_json_atomic
from evaluation.stage4_protocol import CONDITIONS, load_protocol, write_rows
from evaluation.stage4_report import evaluate_rows, summarize
from training.stage7 import BASE, REVISION, verify_b1

ARMS = ("B0", "B1", "B3", "B3-triple", "B4", "M1", "M2")
PAIRS = tuple(zip(ARMS, ARMS[1:]))


def read(path):
    return json.loads(path.read_bytes())


def require(ok, message):
    if not ok:
        raise ValueError(str(message))


def copy_final_adapter(kit, arm, formal):
    report = read(formal/"finished.json")
    latest = read(formal/"latest.json")
    cp = formal.joinpath(*Path(latest["path"]).parts[-3:])
    state = read(cp/"formal.json")
    require((report["arm"],state["arm"],report["steps"],latest["step"],report["final_adapter"]) ==
            (arm,arm,state["step"],state["step"],latest["path"]+"/actor/lora_adapter"),cp)
    require(not report["protocol"]["pilot"] and report["measured_training_tokens"]==state["spent_tokens"], formal)
    if arm=="B3":
        require(state["step"]==500 and report["completions"]==8000 and set(report["validation"])=={"0","100","250","500"},formal)
    target = kit/"adapters"/arm
    target.mkdir(parents=True,exist_ok=True)
    files = {}
    for name in ("fingerprints.json","actor/lora_adapter/adapter_config.json","actor/lora_adapter/adapter_model.safetensors"):
        dst=target/Path(name).name
        shutil.copyfile(cp/name,dst)
        files[dst.name]=sha256_file(dst)
        require(files[dst.name] == state["hashes"][name],dst)
    return dict(base="merged_round2",checkpoint=latest["path"],step=latest["step"],
                training_response_tokens=report["measured_training_tokens"],files=files)


def frozen(root, action="check"):
    path = root/"selection.json"
    if not path.exists():
        pending = read(root/"selection.pending.json")
        formal = Path(pending["models"]["B3"]["awaiting_formal_run"])
        if (formal/"finished.json").is_file():
            pending["models"]["B3"] = copy_final_adapter(root,"B3",formal)
            write_json_atomic(path,pending)
        elif action!="check":
            raise ValueError(f"Waiting for the formal 500-step B3 completion at {formal}")
    spec = read(path) if path.exists() else pending
    protocol_file = root/"protocol/protocol.json"
    require(sha256_file(protocol_file) == spec["protocol_sha256"], "Protocol identity changed")
    require(set(spec["models"]) == set(ARMS), "Seven model selections required")
    for name, digest in spec["code"].items():
        require(sha256_file(root/name) == digest, f"Code changed: {name}")
    protocol, gold = load_protocol(protocol_file)
    cfg = protocol["inference_config"]
    require((cfg["model"]["name_or_path"],cfg["model"]["revision"]) == (BASE,REVISION), "Base revision")
    generation_kwargs(cfg)
    inputs = {c:load_manifest(root/"protocol"/(c+".jsonl"),None,text_only=c=="text_only") for c in CONDITIONS}
    for condition, samples in inputs.items():
        require([s.sample_id for s in samples] == [r["sample_id"] for r in gold], condition)
    return spec, protocol, gold, inputs


def resources(root, spec, cfg, b1):
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from peft import PeftConfig
    from transformers import AutoConfig, AutoProcessor, Qwen3VLForConditionalGeneration
    from accelerate import init_empty_weights
    from training.verl_speed_sync import canonical
    base = Path(snapshot_download(repo_id=BASE,revision=REVISION,local_files_only=True))
    require(base.name == REVISION, "B0 cached revision")
    require(sha256_file(b1/"stage7_b1.json") == spec["b1_report_sha256"], "B1 report changed")
    b1_report = verify_b1(b1)
    require(all(b1_report[k] == cfg[k] for k in ("processor","prompt")), "B1 input protocol changed")
    base_index = read(base/"model.safetensors.index.json")
    for name in set(base_index["weight_map"].values()):
        blob = (base/name).resolve()
        require(blob.is_file() and len(blob.name)==64 and sha256_file(blob)==blob.name, f"B0 blob {name}")
    with init_empty_weights():
        empty = Qwen3VLForConditionalGeneration(AutoConfig.from_pretrained(b1,local_files_only=True))
    modules = dict(empty.named_modules())
    import re
    for arm in ARMS[2:]:
        if "awaiting_formal_run" in spec["models"][arm]: continue
        artifact = root/"adapters"/arm
        for name,digest in spec["models"][arm]["files"].items():
            require(sha256_file(artifact/name) == digest, f"{arm} {name}")
        peft = PeftConfig.from_pretrained(str(artifact))
        require(Path(peft.base_model_name_or_path).as_posix() == spec["training_b1"], arm)
        target = {m for m in modules if re.fullmatch(peft.target_modules,m)}
        require(target == set(b1_report["lora_targets"]), f"{arm} target modules")
        fingerprints = read(artifact/"fingerprints.json")
        expected = {canonical(f"{m}.lora_{side}.weight") for m in target for side in ("A","B")}
        with safe_open(artifact/"adapter_model.safetensors",framework="numpy") as tensors:
            require({canonical(key) for key in tensors.keys()} == set(fingerprints) == expected, arm)
            for key in tensors.keys():
                t = tensors.get_tensor(key)
                require(dict(dtype="torch."+str(t.dtype),shape=list(t.shape),sha256=hashlib.sha256(t.tobytes()).hexdigest()) == fingerprints[canonical(key)], key)
    processors = []
    for model in (base,b1):
        proc = AutoProcessor.from_pretrained(model,local_files_only=True)
        configure_image_processor(proc,processor_pixel_bounds(cfg))
        processors.append(proc)
    require(processors[0].chat_template == processors[1].chat_template, "Chat templates differ")
    return base,processors


def cpu_check(inputs, cfg, gold, settings, processors):
    import torch
    for condition, samples in inputs.items():
        sample = samples[0]
        prompt = build_prompt(sample.question,cfg["prompt"]["template"])
        messages = build_messages(sample.image_path,prompt,cfg["prompt"]["system"])
        encoded = [p.apply_chat_template(messages,add_generation_prompt=True,tokenize=True,
                    return_dict=True,return_tensors="pt") for p in processors]
        require(set(encoded[0]) == set(encoded[1]) and all(torch.equal(encoded[0][k],encoded[1][k]) for k in encoded[0]), condition)
        visual_input_metrics(encoded[0],processors[0],expect_image=condition!="text_only")
    group = gold[0]["counterfactual_group"]
    probe = [r for r in gold if r["counterfactual_group"] == group]
    records = evaluate_rows(probe,[dict(sample_id=r["sample_id"],status="ok",response=
        "<evidence>"+",".join(r["evidence_object_ids"])+"</evidence><analysis>check</analysis><answer>"+str(r["answer"])+"</answer>") for r in probe],settings)
    require(all(r["exact_match"] and r["evidence_f1"] == 1 for r in records) and
            counterfactual_records(records)[0]["triplet_accuracy"], "CPU scoring replay failed")


def engine_for(arm, root, base, b1, cfg, processor):
    import torch
    from peft import PeftModel
    from transformers import Qwen3VLForConditionalGeneration
    engine = QwenVLInferenceEngine(cfg)
    engine.model = Qwen3VLForConditionalGeneration.from_pretrained(base if arm=="B0" else b1,
        dtype=torch.bfloat16,attn_implementation=cfg["model"]["attn_implementation"],device_map={"":"cuda:0"},local_files_only=True)
    if arm not in ("B0","B1"):
        engine.model = PeftModel.from_pretrained(engine.model, str(root/"adapters"/arm), is_trainable=False)
    engine.model.eval()
    engine.processor, engine.input_device, engine.torch = processor,torch.device("cuda:0"),torch
    engine.resolved_model_revision = REVISION
    return engine


def binding(root, arm, condition):
    return dict(selection=sha256_file(root/"selection.json"),arm=arm,condition=condition)


def infer(root, arms, inputs, base, b1, cfg, processors):
    import torch
    require(torch.cuda.is_available(), "The manual run requires a GPU")
    torch.manual_seed(cfg["runtime"]["seed"])
    for arm in arms:
        engine = None
        for condition, samples in inputs.items():
            folder = root/"predictions"/arm/condition
            folder.mkdir(parents=True,exist_ok=True)
            identity = binding(root,arm,condition)
            db = sqlite3.connect(folder/"progress.sqlite")
            try:
                db.execute("CREATE TABLE IF NOT EXISTS run (id INTEGER PRIMARY KEY CHECK(id=1), binding TEXT NOT NULL)")
                db.execute("CREATE TABLE IF NOT EXISTS predictions (id TEXT PRIMARY KEY, row TEXT NOT NULL)")
                db.execute("INSERT OR IGNORE INTO run VALUES (1,?)",(json.dumps(identity,sort_keys=True),))
                require(json.loads(db.execute("SELECT binding FROM run").fetchone()[0]) == identity, folder)
                db.commit()
                done = {row[0] for row in db.execute("SELECT id FROM predictions")}
                require(done <= {s.sample_id for s in samples}, folder)
                for i,sample in enumerate(samples,1):
                    if sample.sample_id in done: continue
                    if engine is None:
                        engine = engine_for(arm,root,base,b1,cfg,processors[int(arm!="B0")])
                    engine.config["runtime"]["input_mode"] = "text_only" if condition=="text_only" else "image"
                    row = engine.infer(sample)
                    row["binding"] = identity
                    db.execute("INSERT INTO predictions VALUES (?,?)",(sample.sample_id,json.dumps(row,ensure_ascii=False)))
                    db.commit()
                    if i%100==0: print(arm,condition,i,len(samples),flush=True)
                saved = {sid:json.loads(raw) for sid,raw in db.execute("SELECT id,row FROM predictions")}
                temp = folder/"predictions.tmp"
                write_rows(temp,[saved[s.sample_id] for s in samples])
                temp.replace(folder/"predictions.jsonl")
            finally:
                db.close()
        del engine
        gc.collect()
        torch.cuda.empty_cache()


def units(records):
    groups = defaultdict(list)
    for r in sorted(records,key=lambda r:r["sample_id"]):
        groups[r["counterfactual_group"]].append(r)
    result = {}
    for gid,g in groups.items():
        original = next(r for r in g if r["variant"]=="original")
        variants = [r for r in g if r["variant"]!="original"]
        result[gid] = dict(original_accuracy=float(original["exact_match"]),
            all_accuracy=sum(r["exact_match"] for r in g)/3, evidence_f1=sum(r["evidence_f1"] for r in g)/3,
            pair_accuracy=sum(original["exact_match"] and v["exact_match"] for v in variants)/2,
            triplet_accuracy=float(all(r["exact_match"] for r in g)),
            format_valid=sum(r["format_valid"] for r in g)/3,
            truncated=sum("truncation" in r["observed_errors"] for r in g)/3)
    return result


def score(root, protocol, gold, conditions):
    out = root/"scores"
    out.mkdir(exist_ok=True)
    settings = protocol["settings"]
    for condition in conditions:
        values = {}
        for arm in ARMS:
            path = root/"predictions"/arm/condition/"predictions.jsonl"
            predictions = read_jsonl(path,arm)
            expected = binding(root,arm,condition)
            require(len(predictions)==len(gold) and all(p.get("binding")==expected and p["status"]=="ok" for p in predictions), path)
            records = evaluate_rows(gold,predictions,settings)
            require(all(r["status"]=="ok" for r in records), path)
            by_group = units(records)
            values[arm] = by_group
            metrics = summarize(records,settings)
            metrics["by_group_mean"] = {key:sum(g[key] for g in by_group.values())/len(by_group) for key in next(iter(by_group.values()))}
            write_json_atomic(out/f"{arm}-{condition}.json", dict(binding=expected,predictions_sha256=sha256_file(path),metrics=metrics))
        comparisons = {}
        for left,right in PAIRS:
            require(values[left].keys()==values[right].keys(), (left,right))
            comparisons[f"{right} minus {left}"] = {k:bootstrap_ci([[values[right][g][k]-values[left][g][k]] for g in sorted(values[left])],
                samples=settings["bootstrap_samples"],seed=settings["seed"]) for k in next(iter(values[left].values()))}
        write_json_atomic(out/f"paired-{condition}.json",comparisons)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("check","run","score"))
    p.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument("--b1",type=Path,default=Path("/root/autodl-tmp/stage7/b1"))
    p.add_argument("--arm",choices=ARMS)
    p.add_argument("--condition",choices=CONDITIONS)
    args = p.parse_args()
    root = args.root.resolve()
    spec,protocol,gold,inputs = frozen(root,args.action)
    if args.condition: inputs = {args.condition:inputs[args.condition]}
    if args.action=="score":
        require(args.arm is None, "Paired scoring requires all arms")
        return score(root,protocol,gold,inputs)
    cfg = protocol["inference_config"]
    base,processors = resources(root,spec,cfg,args.b1)
    cpu_check(inputs,cfg,gold,protocol["settings"],processors)
    ready = [arm for arm in ARMS if "awaiting_formal_run" not in spec["models"][arm]]
    receipt = dict(ready_models=ready,records=len(gold),groups=len(set(r["counterfactual_group"] for r in gold)),
                   conditions=list(inputs),protocol_sha256=spec["protocol_sha256"],cuda_inference_started=False)
    write_json_atomic(root/"cpu_preflight.json",receipt)
    print("CPU checks passed",json.dumps(receipt),flush=True)
    if args.action=="run":
        infer(root,[args.arm] if args.arm else ARMS,inputs,base,args.b1,cfg,processors)


if __name__=="__main__":
    main()
