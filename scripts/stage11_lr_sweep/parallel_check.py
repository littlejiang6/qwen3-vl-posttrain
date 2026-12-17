"""CPU checks for complete triples, offline reference scores and the actual verl manager."""
from hashlib import sha256
import json
import random

from group_reward import check, offline_batch, VARIANTS
from rewards.scoring import score_rollouts


def check_manifest(samples, split):
    check(len(samples) % 3 == 0, "Incomplete parquet")
    ids, groups = set(), set()
    for off in range(0, len(samples), 3):
        triple = samples[off:off+3]
        by_variant = {r["variant"]:r for r in triple}
        check(set(by_variant) == VARIANTS and len({r["counterfactual_group"] for r in triple}) == 1,
              "Parquet batch splits a counterfactual group")
        base = by_variant["original"]
        gid = base["counterfactual_group"]
        check(gid not in groups and all(r["split"] == split and r["question"] == base["question"] for r in triple),
              "Group identity or split differs")
        check(all(by_variant[k]["parent_sample_id"] == base["sample_id"] for k in ("relevant","irrelevant")), "Wrong parent")
        check(all(r["sample_id"] not in ids for r in triple) and len({r["sample_id"] for r in triple}) == 3, "Duplicate row")
        ids.update(r["sample_id"] for r in triple)
        groups.add(gid)
    return ids, groups


def fixture(triple):
    records = []
    for gold in triple:
        sid = gold["sample_id"]
        for i in range(4):
            evidence = ",".join(gold["evidence_object_ids"]) if i != 1 else "unknown"
            answer = gold["answer"] if i < 2 or (i == 2 and gold["variant"] == "original") else "wrong!"
            text = f"<evidence>{evidence}</evidence>\n<analysis>test</analysis>\n<answer>{answer}</answer>"
            records.append(dict(gts=json.dumps(gold), output=text, body_tokens=len(text), truncated=False,
                                sample_id=sid, completion_uid=f"{sid}_{i}", group_uid=sid,
                                sampling_batch="test", rollout_index=i))
    random.Random(41).shuffle(records)
    return records


def check_scores(triple):
    records = fixture(triple)
    completions = [dict(sample_id=r["sample_id"], rollout_index=r["rollout_index"], token_length=r["body_tokens"],
                        truncated=False, response=r["output"]) for r in records]
    for method in ("B3","B4","M1","M2"):
        expected = score_rollouts(triple, completions, method=method)
        observed = offline_batch(records, method, 4)
        check([r["total_reward"] for r in expected] == [r["score"] for r in observed], "Reward differs after shuffling")
        reversed_scores = offline_batch(records[::-1], method, 4)
        check(reversed_scores[::-1] == observed, "Reward changed with return order")
    check(len({r["counterfactual_reward"] for r in observed}) > 1, "Counterfactual fixture lacks signal")
    for bad in (records[:-1], records + records[:1], [dict(records[0],sampling_batch="bad"), *records[1:]],
                [dict(records[0],rollout_index=-1), *records[1:]]):
        try:
            offline_batch(bad,"M2",4)
        except ValueError:
            continue
        raise ValueError("Invalid pairing accepted")
    return records


def check_manager(triple):
    import numpy as np
    import torch
    from training.stage7 import token_digest
    from verl import DataProto
    from group_reward import GroupRewardManager
    records = check_scores(triple)
    count = len(records)
    class Tokenizer:
        def decode(self, ids, **kwargs):
            return records[ids[0]-10]["output"]

        def encode(self, text, **kwargs):
            return list(range(len(text)))

    prompt = [4,5]
    pixels = torch.zeros(1,1)
    pixel_digest = sha256(pixels.numpy().tobytes()).hexdigest()
    responses, masks = [], []
    items = []
    for i, r in enumerate(records):
        n = 2 + i % 2
        responses.append([i+10] + [90]*(n-2) + [99] + [0]*(4-n))
        masks.append([1,1]+[1]*n+[0]*(4-n))
        items.append(dict(extra_info=dict(sample_id=r["sample_id"], prompt_sha256=token_digest(prompt),
                                         pixels_sha256=pixel_digest, visual_tokens=1),
                          uid=r["group_uid"], completion_id=r["completion_uid"], generated_sample_id=r["sample_id"],
                          generated_uid=r["group_uid"], generated_slot=r["rollout_index"], generated_batch=r["sampling_batch"],
                          reward_model={"ground_truth":r["gts"]}, multi_modal_inputs={"pixel_values":pixels}))
    data = DataProto.from_dict(tensors={"responses":torch.tensor(responses), "prompts":torch.tensor([prompt]*count),
                                        "attention_mask":torch.tensor(masks)},
                               non_tensors={k:np.asarray([r[k] for r in items],dtype=object) for k in items[0]})
    for method in ("B3","B4","M1","M2"):
        out = GroupRewardManager(Tokenizer(),0,None,None,method,[99])(data,return_dict=True)
        if method == "B3":
            extra = out["reward_extra_info"]
            check(extra["score"] == extra["answer_reward"] and set(extra["score"]) == {0.0,1.0},
                  "Grouped B3 must use only the binary answer score")
        expect = torch.zeros_like(out["reward_tensor"])
        expected = offline_batch(records, method, 4)
        for i,r in enumerate(expected):
            expect[i,1+i%2] = r["score"]
        check(torch.equal(expect,out["reward_tensor"]), "Score assigned to incorrect completion/token")


def parquet_golds(table):
    return [json.loads(r["ground_truth"]) for r in table.column("reward_model").to_pylist()]


def check_dispatch():
    import asyncio
    import os
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, patch
    import numpy as np
    import torch
    from verl import DataProto
    from group_agent import GroupAgentManager, GroupSingleTurn, AgentLoopManager, Stage7SingleTurn

    def echo(manager, batch):
        meta = batch.non_tensor_batch
        slots = meta["request_slot"].tolist()
        expected = [i for i in range(4) for _ in range(3)] if len(slots)==12 else [0]*3
        check(slots == expected, "Slots depend on contiguous completion layout")
        return DataProto.from_dict(tensors={"response_mask":torch.ones(len(slots),2,dtype=torch.long)},
                                   non_tensors=dict(generated_uid=meta["uid"], generated_slot=meta["request_slot"],
                                                    generated_batch=meta["request_batch"]))

    with TemporaryDirectory() as temp, patch.dict(os.environ,STAGE7_SPEED_RUN=temp), patch.object(AgentLoopManager,"generate_sequences",echo):
        for copies in (1,4):
            uids = ["a","b","c"]*copies
            batch = DataProto.from_dict(tensors={"dummy":torch.zeros(len(uids),1)},non_tensors={"uid":np.array(uids,dtype=object)},
                                        meta_info={"validate":copies==1})
            GroupAgentManager.generate_sequences(object.__new__(GroupAgentManager), batch)
        log = [json.loads(p.read_text()) for p in (Path(temp)/"generation_budget").glob("*.json")]
        check(log == [dict(requests=12,tokens=24)], "Dispatch cost differs or includes validation")
    fake = AsyncMock(return_value=SimpleNamespace(extra_fields={}))
    with patch.object(Stage7SingleTurn,"run",fake):
        result = asyncio.run(GroupSingleTurn.run(object.__new__(GroupSingleTurn),{},2,"dispatch",uid="b"))
        check(result.extra_fields == {"generated_slot":2,"generated_batch":"dispatch"}, "Agent dropped sampling identity")
