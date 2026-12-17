"""CPU-only accounting and group selection for the bounded stage-seven pilots."""
from collections import defaultdict
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def select_groups(uids, samples, completions, scores, group_size=4, enabled=True):
    """Reject malformed identities; retain complete, nonconstant reward groups."""
    if not (len(uids) == len(samples) == len(completions) == len(scores)):
        raise ValueError("Candidate columns have different lengths")
    if len(set(completions)) != len(completions):
        raise ValueError("Duplicate completion identity")
    grouped = defaultdict(list)
    for i, uid in enumerate(uids):
        if not math.isfinite(float(scores[i])):
            raise ValueError("Non-finite reward")
        grouped[str(uid)].append(i)
    decisions, indices = [], []
    for uid, rows in grouped.items():
        if len(rows) != group_size or len({samples[i] for i in rows}) != 1:
            raise ValueError("Incomplete or cross-sample GRPO group")
        values = [float(scores[i]) for i in rows]
        informative = max(values) != min(values)
        keep = informative or not enabled
        decisions.append(dict(uid=uid, sample_id=samples[rows[0]], informative=informative,
                              kept=keep, reason="retained" if keep else "constant_task_reward"))
        if keep:
            indices.extend(rows)
    return sorted(indices), decisions


@dataclass
class Budget:
    max_tokens: int = 12000
    max_updates: int = 10
    max_seconds: float = 21600
    max_batches: int = 10
    generated_tokens: int = 0
    validation_tokens: int = 0
    candidate_batches: int = 0
    candidate_groups: int = 0
    informative_groups: int = 0
    used_groups: int = 0
    updates: int = 0
    elapsed_seconds: float = 0

    def __post_init__(self):
        if any(x <= 0 for x in (self.max_tokens, self.max_updates, self.max_seconds, self.max_batches)):
            raise ValueError("All budget limits must be positive")
        if not math.isfinite(self.max_seconds):
            raise ValueError("Time limit must be finite")

    def stop_reason(self, pending_batches=0):
        if self.generated_tokens >= self.max_tokens:
            return "token_budget"
        if self.elapsed_seconds >= self.max_seconds:
            return "time_budget"
        if self.updates >= self.max_updates:
            return "update_budget"
        if pending_batches >= self.max_batches:
            return "sampling_limit"
        return None

    def account(self, tokens, decisions):
        if tokens < 0:
            raise ValueError("Negative generated token count")
        self.generated_tokens += int(tokens)
        self.candidate_batches += 1
        self.candidate_groups += len(decisions)
        self.informative_groups += sum(x["informative"] for x in decisions)

    def to_dict(self):
        return asdict(self)
