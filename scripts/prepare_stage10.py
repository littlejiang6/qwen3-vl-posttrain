"""Package the frozen test population, project scorer and final LoRAs for one evaluation host."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evaluation.record_baseline import sha256_file, read_jsonl
from evaluation.stage4_protocol import TEST_SPLITS, prepare_protocol
from training.stage7 import BASE, REVISION
from scripts.stage10 import copy_final_adapter


def prepare_inputs(kit, dataset):
    for src in [*(ROOT/"evaluation").glob("*.py"), ROOT/"training/__init__.py", ROOT/"training/stage7.py",
                ROOT/"training/verl_speed_sync.py", ROOT/"scripts/stage10.py"]:
        dst = kit/src.relative_to(ROOT)
        dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(src,dst)
    data = kit/"data"
    (data/"splits").mkdir(parents=True,exist_ok=True)
    for split in ("train","validation",*TEST_SPLITS):
        src = dataset/"splits"/(split+".jsonl")
        shutil.copyfile(src,data/"splits"/src.name)
        if split in TEST_SPLITS:
            for row in read_jsonl(src,split):
                rel = (src.parent/row["image_path"]).resolve().relative_to(dataset.resolve())
                dst = data/rel
                dst.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(dataset/rel,dst)
    prepare_protocol(data,kit/"protocol",revision=REVISION,model=BASE)


def seal(archive, kit, output, pending_b3=False):
    shutil.copyfile(ROOT/"scripts/stage10.py",kit/"scripts/stage10.py")
    models = dict(B0=dict(base=BASE,revision=REVISION),B1=dict(base="merged_round2"))
    b1 = None
    for arm in ("B3","B3-triple","B4","M1","M2"):
        src = archive/arm/"snapshot"
        inv = json.loads((archive/arm/"inventory.json").read_bytes())
        formal = src/Path(inv["root"].split("/stage7/")[1])
        if arm=="B3" and pending_b3:
            models[arm] = dict(awaiting_formal_run=inv["root"],required_step=500)
            continue
        digest = sha256_file(src/"b1/stage7_b1.json")
        if b1 is not None and b1 != digest: raise ValueError("Different B1 bases")
        b1 = digest
        models[arm] = copy_final_adapter(kit,arm,formal)
    code = {p.relative_to(kit).as_posix():sha256_file(p) for p in kit.rglob("*.py")}
    selection = dict(protocol_sha256=sha256_file(kit/"protocol/protocol.json"),b1_report_sha256=b1,
                     training_b1="/root/autodl-tmp/stage7/b1",models=models,code=code)
    filename = "selection.pending.json" if pending_b3 else "selection.json"
    (kit/filename).write_bytes((json.dumps(selection,ensure_ascii=False,indent=2)+"\n").encode("utf-8"))
    temporary = output.with_suffix(".gz.part")
    with tarfile.open(temporary,"w:gz",compresslevel=1) as tar:
        for p in sorted(kit.rglob("*")):
            if p.name in ("selection.pending.json","selection.json") and p.name != filename: continue
            if p.is_file() and "__pycache__" not in p.parts:
                tar.add(p,arcname=p.relative_to(kit).as_posix(),recursive=False)
    temporary.replace(output)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("inputs","seal"))
    parser.add_argument("archive",type=Path)
    parser.add_argument("--pending-b3",action="store_true")
    opts = parser.parse_args()
    kit = opts.archive/"stage10_kit"
    if opts.action=="inputs":
        prepare_inputs(kit,ROOT/"datasets/generated/stage3_train7200_v002")
    else:
        seal(opts.archive,kit,opts.archive/"stage10.tar.gz",opts.pending_b3)
