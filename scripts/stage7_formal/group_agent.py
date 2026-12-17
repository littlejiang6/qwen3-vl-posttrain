from collections import Counter
import os
from pathlib import Path
from uuid import uuid4

import numpy as np
from training.verl_agent import Stage7SingleTurn
from verl.experimental.agent_loop.agent_loop import AgentLoopManager

from group_reward import check
from formal_hook import write


class GroupAgentManager(AgentLoopManager):
    def generate_sequences(self, prompts):
        # This boundary precedes worker sharding, async generation and token-balance reordering.
        copies = 1 if prompts.meta_info.get("validate") else 4
        uids = list(prompts.non_tensor_batch["uid"])
        counts = Counter()
        slots = []
        for uid in uids:
            slots.append(counts[uid])
            counts[uid] += 1
        check(all(n == copies for n in counts.values()), "Incorrect number of generation requests per prompt")
        batch = uuid4().hex
        ledger = Path(os.environ["STAGE7_SPEED_RUN"])/"generation_budget"
        if copies > 1:
            write(ledger/f"{batch}.json", dict(requests=len(slots), tokens=None))
        prompts.non_tensor_batch["request_slot"] = np.asarray(slots, dtype=object)
        prompts.non_tensor_batch["request_batch"] = np.asarray([batch]*len(slots), dtype=object)
        result = super().generate_sequences(prompts)
        if copies > 1:
            write(ledger/f"{batch}.json", dict(requests=len(slots), tokens=int(result.batch["response_mask"].sum())))
        # AgentLoopManager returns input order here. Verify before native PPO can rebalance it.
        out = result.non_tensor_batch
        check(list(out["generated_uid"]) == uids and list(out["generated_slot"]) == slots
              and all(b == batch for b in out["generated_batch"]), "Lost sampled identity during generation")
        return result


class GroupSingleTurn(Stage7SingleTurn):
    async def run(self, sampling_params, request_slot, request_batch, **kwargs):
        result = await super().run(sampling_params, **kwargs)
        result.extra_fields.update(generated_slot=int(request_slot), generated_batch=request_batch)
        return result
