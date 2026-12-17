"""CPU audit of all generated candidates, selections, budget and online sync."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.audit_stage7 import audit_step, checkpoint_scope, rows
from training.pilot_state import atomic_json, select_groups
from training.train_pilot import PROFILES
from training.verl_pilot_sync import audit_events
from rewards.dapo_scoring import dapo_score
from training.verl_reward import score_response
import math


def audit_dapo_records(records, method, g):
    # Reuse legacy identity and component checks with a synthetic answer-only
    # score in memory; original saved records and reward totals are untouched.
    original = []
    for row in records:
        replay = score_response(json.loads(row['gts']), row['output'].strip(),
                                row['body_tokens'], row['truncated'], 'B3')
        expected = dapo_score(replay['answer_reward'], replay['format_reward'], row['response_tokens'], method)
        if any(not math.isclose(row[k], v, abs_tol=1e-6) for k,v in expected.items()):
            raise ValueError('DAPO reward replay failed')
        original.append(dict(row, score=replay['score']))
    stats = audit_step(original, 'B3', g)
    grouped = {}
    for row in records:
        grouped.setdefault(row['group_uid'], []).append(row['score'])
    mixed = sum(max(v) != min(v) for v in grouped.values())
    stats.update(mixed_reward_rate=mixed/len(grouped), zero_std_rate=1-mixed/len(grouped),
                 reward=sum(x['score'] for x in records)/len(records))
    return stats


def audit(run):
    done=json.loads((run/'finished.json').read_text())
    budget=json.loads((run/'budget.json').read_text())
    events=rows(run/'journal.jsonl')
    candidates=[x for x in events if x['event']=='candidate']
    tokens=0
    informative=0
    all_ids=set()
    retained_ids=set()
    groups=set()
    by_candidate=[]
    if run.name not in PROFILES:
        raise ValueError('Not a current DAPO pilot')
    method=run.name.split('-')[0]
    ds=True
    for event in candidates:
        folder=run/'candidates'/f"batch_{event['batch']:05d}"
        files=list(folder.glob('*.jsonl'))
        if len(files)!=1:
            raise ValueError('Missing candidate output')
        records=rows(files[0])
        stats=audit_dapo_records(records,method,4)
        selection=json.loads((folder/'selection.json').read_text())
        keep,decisions=select_groups([x['group_uid'] for x in records],[x['sample_id'] for x in records],
                                     [x['completion_uid'] for x in records],[x['score'] for x in records],enabled=ds)
        if selection['keep_indices']!=keep or selection['decisions']!=decisions or event['decisions']!=decisions:
            raise ValueError('Selection differs from replayed task rewards')
        ids={x['completion_uid'] for x in records}
        uids={x['group_uid'] for x in records}
        if ids & all_ids or uids & groups:
            raise ValueError('Cross-batch identity collision')
        all_ids.update(ids);groups.update(uids)
        retained_ids.update(records[i]['completion_uid'] for i in keep)
        tokens+=stats['response_tokens']
        informative+=sum(x['informative'] for x in decisions)
        by_candidate.append(stats)
    if tokens!=budget['generated_tokens'] or len(candidates)!=budget['candidate_batches']:
        raise ValueError('Generated budget omits or duplicates candidate costs')
    if informative!=budget['informative_groups'] or len(groups)!=budget['candidate_groups']:
        raise ValueError('Group accounting differs')
    used=set();updates=[]
    for event in (x for x in events if x['event']=='update'):
        ids=set(event['used_completion_ids'])
        if len(ids)!=16 or not ids<=retained_ids or ids & used:
            raise ValueError('Invalid, discarded or repeated optimizer trajectory')
        used.update(ids)
        records=rows(run/'rollouts'/f"{event['budget']['updates']}.jsonl")
        if {x['completion_uid'] for x in records} != ids:
            raise ValueError('Optimizer journal and rollout identities differ')
        updates.append(audit_dapo_records(records,method,4))
    if len(updates)!=budget['updates'] or len(used)//4!=budget['used_groups']:
        raise ValueError('Optimizer accounting differs')
    validation=[]
    for event in (x for x in events if x['event']=='validation'):
        folder=Path(event['path']);files=list(folder.glob('*.jsonl'))
        if len(files)!=1:
            raise ValueError('Missing validation output')
        stats=audit_dapo_records(rows(files[0]),method,1)
        validation.append(dict(step=event['budget']['updates'],tokens=event['budget']['generated_tokens'],**stats))
    if sum(x['response_tokens'] for x in validation)!=budget['validation_tokens']:
        raise ValueError('Validation token accounting differs')
    sync=[x for f in (run/'sync_events').glob('events_*.jsonl') for x in rows(f)]
    sync_report=audit_events(sync,budget['updates'])
    checkpoint=run/'checkpoints'/f"global_step_{budget['updates']}"
    state=json.loads((checkpoint/'pilot_state.json').read_text())
    if state['budget']!=budget:
        raise ValueError('Checkpoint and budget are not committed together')
    scope=checkpoint_scope(checkpoint)
    used_informative=sum(round(x['mixed_reward_rate']*x['groups']) for x in updates)
    return dict(profile=run.name,passed=True,reason=done['reason'],budget=budget,
                engineering_minimum_met=budget['updates']>=2 and scope['parameter_update_observed'],
                update=scope,sync=sync_report,by_candidate=by_candidate,
                validation=validation,used_groups=len(used)//4,
                unused_generated_completions=len(all_ids-used),
                informative_groups_per_gpu_hour=informative/max(budget['elapsed_seconds']/3600,1e-9),
                used_informative_groups_per_gpu_hour=used_informative/max(budget['elapsed_seconds']/3600,1e-9),
                note='Engineering pilot only; compare matched token checkpoints and report all GPU costs.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('profile',choices=PROFILES)
    p.add_argument('--work',type=Path,default=Path('/root/autodl-tmp/stage7'))
    a=p.parse_args();run=a.work/'runs'/a.profile
    result=audit(run)
    atomic_json(run/'pilot_audit.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('by_candidate','validation')},indent=2))


if __name__=='__main__':
    main()
