"""Build reference_lr1e-6.json from the formal B3-triple run (local backup): step-100 validation,
first 100 training prompt sets, training metric means and the step-100 LoRA delta. Run locally."""
import json, struct, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ATT = next((ROOT/"artifacts/stage78_20261122/B3-triple/snapshot/b3-triple-8ONnSu/B3-triple").glob("attempt_*"))
STEPS = 100

def load(p):
    b = Path(p).read_bytes(); n = struct.unpack("<Q", b[:8])[0]; h = json.loads(b[8:8+n]); out = {}
    for k, v in h.items():
        if k == "__metadata__": continue
        s, e = v["data_offsets"]
        raw = np.frombuffer(b[8+n+s:8+n+e], dtype=np.uint16 if v["dtype"] == "BF16" else np.float32)
        if v["dtype"] == "BF16": raw = (raw.astype(np.uint32) << 16).view(np.float32)
        out[k] = raw.reshape(v["shape"]).astype(np.float64)
    return out

def delta_w(adapter):
    cfg = json.loads((adapter/"adapter_config.json").read_text()); scale = cfg["lora_alpha"]/cfg["r"]
    t = load(adapter/"adapter_model.safetensors"); out = []
    for k, a in t.items():
        if "lora_A" not in k: continue
        d = scale*(t[k.replace("lora_A", "lora_B")] @ a)   # initial B is zero
        out.append((np.linalg.norm(d), np.sqrt(np.mean(d**2))))
    return dict(mean_fro=float(np.mean([x for x, _ in out])), max_fro=float(max(x for x, _ in out)),
                mean_rms=float(np.mean([y for _, y in out])), modules=len(out))

val = {}
for line in (ATT/"validation/100.jsonl").read_text(encoding="utf-8").splitlines():
    r = json.loads(line)
    val[r["sample_id"]] = dict(acc=float(r["acc"]), variant=r["variant"], counterfactual_group=r["counterfactual_group"], output=r["output"])
assert len(val) == 600
metrics = {}
for line in (ATT/"metrics.jsonl").read_text(encoding="utf-8").splitlines():
    r = json.loads(line); metrics.setdefault(r["step"], {}).update(r["data"])
for n in range(1, STEPS+1):
    metrics[n].update(json.loads((ATT/"stats"/f"{n}.json").read_text())["metrics"])
def mean(k, lo, hi):
    v = [metrics[n][k] for n in range(lo, hi+1) if k in metrics[n]]; return sum(v)/len(v) if v else None
keys = ("actor/kl_loss", "actor/entropy", "actor/grad_norm", "actor/pg_clipfrac", "critic/rewards/mean",
        "quality/train_answer_accuracy", "response_length/mean")
train = {k: {"1-20": mean(k, 1, 20), "41-60": mean(k, 41, 60), "81-100": mean(k, 81, STEPS)} for k in keys}
vs = json.loads((ATT/"val_stats/100.json").read_text())
ref = dict(source=str(ATT.relative_to(ROOT)), lr=1e-6, step=STEPS,
           validation_summary=dict(vs, all_correct=sum(v["acc"] for v in val.values()),
                                   original_correct=sum(v["acc"] for v in val.values() if v["variant"] == "original")),
           train_summary=train,
           train_sample_ids=[json.loads((ATT/"stats"/f"{n}.json").read_text())["sample_ids"] for n in range(1, STEPS+1)],
           delta_w=delta_w(ATT/f"checkpoints/global_step_{STEPS}/actor/lora_adapter"), validation=val)
out = Path(__file__).with_name("reference_lr1e-6.json")
out.write_text(json.dumps(ref, ensure_ascii=False) + "\n", encoding="utf-8")
print(json.dumps({k: ref[k] for k in ("validation_summary", "delta_w")}, indent=1)[:1500])
print({k: v["81-100"] for k, v in train.items()})
