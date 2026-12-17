"""Budget/identity/sync failure cases for the independent pilot entry points."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from training.pilot_state import Budget, atomic_json, select_groups
from training.train_pilot import command
from training.verl_pilot_sync import audit_events


class PilotTests(unittest.TestCase):
    def test_filter_preserves_interleaved_whole_groups(self):
        uid = ['a', 'b', 'c'] * 4
        scores = [1, 0, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1]
        keep, decisions = select_groups(uid, uid, list(range(12)), scores)
        self.assertEqual(keep, [2, 5, 8, 11])
        self.assertEqual([x['informative'] for x in decisions], [False, False, True])
        full, _ = select_groups(uid, uid, list(range(12)), scores, enabled=False)
        self.assertEqual(full, list(range(12)))

    def test_malformed_groups_and_nonfinite_scores_fail(self):
        for samples, ids, scores in [(['a']*3+['b'], list(range(4)), [0]*4),
                                    (['a']*4, [0]*4, [0]*4),
                                    (['a']*4, list(range(4)), [0, 1, 0, float('nan')])]:
            with self.assertRaises(ValueError):
                select_groups(['u']*4, samples, ids, scores)
        with self.assertRaises(ValueError):
            select_groups(['u']*3, ['a']*3, list(range(3)), [0]*3)

    def test_discarded_tokens_count_and_state_roundtrip(self):
        b = Budget(max_tokens=100)
        _, decisions = select_groups(['u']*4, ['a']*4, list(range(4)), [0]*4)
        b.account(110, decisions)
        self.assertEqual(b.stop_reason(), 'token_budget')
        self.assertEqual(b.informative_groups, 0)
        with TemporaryDirectory() as d:
            p = Path(d)/'state.json'
            atomic_json(p, b.to_dict())
            restored = Budget(**json.loads(p.read_text()))
        self.assertEqual(restored.to_dict(), b.to_dict())

    def test_all_limits_are_bounded(self):
        self.assertEqual(Budget().stop_reason(10), 'sampling_limit')
        self.assertEqual(Budget(updates=10).stop_reason(), 'update_budget')
        self.assertEqual(Budget(elapsed_seconds=21600).stop_reason(), 'time_budget')
        with self.assertRaises(ValueError):
            Budget(max_batches=0)

    def test_pilot_arms_only_change_filter_and_output_names(self):
        base=command('B3-pilot', Path('/work'))
        ds=command('B3-DS-pilot', Path('/work'))
        normalized=[x.replace('B3-DS-pilot','B3-pilot').replace('pilot.dynamic_sampling=true',
                                                                         'pilot.dynamic_sampling=false') for x in ds]
        self.assertEqual(base, normalized)
        self.assertIn('trainer.resume_mode="disable"',base)
        self.assertIn('data.train_files='+json.dumps(str(Path('/work')/'data/smoke_train.parquet')),base)

    @staticmethod
    def events():
        rows=[dict(event='actor_update', generation=1),dict(event='transfer',generation=1),
              dict(event='tensor_load',generation=1,exact_match=True,tensors=288),
              dict(event='update_complete',generation=1)]
        rows += [dict(event='generation_request',generation=1,adapter_id=123,request_id=str(i)) for i in range(24)]
        return [dict(x,monotonic_ns=i) for i,x in enumerate(rows)]

    def test_sync_requires_exact_current_weights_before_each_request(self):
        rows=self.events()
        self.assertTrue(audit_events(rows,1)['passed'])
        for index in (0,1,2,3,27):
            with self.assertRaises(ValueError):
                audit_events(rows[:index]+rows[index+1:],1)
        rows[10]['generation']=0
        with self.assertRaises(ValueError):
            audit_events(rows,1)


if __name__ == '__main__':
    unittest.main()
