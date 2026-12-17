"""Exercise the adapted upstream control loop using CPU DataProto and fake workers."""
import importlib.util
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec('verl') is not None, 'pinned Linux verl environment required')
class PilotIntegrationTests(unittest.TestCase):
    def test_checkpoint_restores_pending_groups_rng_and_budget(self):
        import random
        import torch
        import numpy as np
        from omegaconf import OmegaConf
        from verl import DataProto
        from training.verl_pilot_lifecycle import PilotLifecycle
        from training.pilot_state import Budget
        with TemporaryDirectory() as temp:
            folder=Path(temp)/'checkpoints/global_step_1'
            class Base:
                def _save_checkpoint(self):
                    p=folder/'actor/lora_adapter';p.mkdir(parents=True,exist_ok=True)
                    (p/'adapter_config.json').write_text(json.dumps({'target_modules':list('regex')}))
            class Subject(PilotLifecycle,Base): pass
            item=Subject()
            item.config=OmegaConf.create(dict(trainer=dict(default_local_dir=str(Path(temp)/'checkpoints')),
                                              actor_rollout_ref=dict(model=dict(target_modules='regex'))))
            item.global_steps=1;item.pilot_run=Path(temp);item.budget=Budget(updates=1,generated_tokens=32)
            item.prior_seconds=0;item.pilot_start=time.monotonic()
            item.pending=DataProto.from_dict(tensors={'responses':torch.tensor([[1,2]])},
                                            non_tensors={'uid':np.array(['pending'],dtype=object)})
            item.pending_batches=2;item.extra_keys=['sample_id'];item.validated_midpoint=False
            item._save_checkpoint()
            expected=(random.random(),float(np.random.rand()),torch.rand(1))
            restored=Subject();restored.config=OmegaConf.create(dict(trainer=dict(resume_mode='resume_path',
                                                                                  resume_from_path=str(folder))))
            restored.pilot_run=Path(temp);restored.global_steps=1
            restored._pilot_restore()
            self.assertEqual(restored.pending_batches,2)
            self.assertEqual(restored.budget.generated_tokens,32)
            self.assertEqual(restored.pending.non_tensor_batch['uid'].tolist(),['pending'])
            self.assertEqual((random.random(),float(np.random.rand())),expected[:2])
            self.assertTrue(torch.equal(torch.rand(1),expected[2]))
            self.assertEqual(json.loads((folder/'actor/lora_adapter/adapter_config.json').read_text())['target_modules'],'regex')
            ledger=json.loads((Path(temp)/'budget.json').read_text());ledger['generated_tokens']+=1
            (Path(temp)/'budget.json').write_text(json.dumps(ledger))
            with self.assertRaisesRegex(ValueError,'Uncommitted'):
                restored._pilot_restore()

    def exercise(self, ds, all_same=False, token_limit=1000, batches=10):
        import numpy as np
        import torch
        from omegaconf import OmegaConf
        from verl import DataProto
        from training.verl_pilot_trainer import PilotTrainer
        from training import verl_pilot_trainer as module

        with TemporaryDirectory() as temp:
            root=Path(temp)
            config=OmegaConf.create(dict(
                pilot=dict(run_dir=temp,dynamic_sampling=ds,max_tokens=token_limit,max_updates=2,
                           max_seconds=100,max_batches=batches,validation_tokens=500),
                algorithm=dict(adv_estimator='grpo',use_kl_in_reward=False,rollout_correction=None,
                               norm_adv_by_std_in_grpo=True,gamma=1.0,lam=1.0),
                trainer=dict(project_name='test',experiment_name='cpu',logger=[],resume_mode='disable',
                             val_before_train=True,val_only=False,total_epochs=1,balance_batch=False,
                             critic_warmup=0,test_freq=1,save_freq=1,n_gpus_per_node=1,
                             rollout_data_dir=str(root/'rollouts'),default_local_dir=str(root/'checkpoints')),
                actor_rollout_ref=dict(actor=dict(loss_agg_mode='token-mean'),rollout=dict(n=4,skip_rollout=False)),
                data=dict(train_batch_size=4),global_profiler=dict(steps=None,profile_continuous_steps=False)))

            class Trainer(PilotTrainer):
                def _load_checkpoint(self): pass
                def _start_profiling(self,*args): pass
                def _stop_profiling(self,*args): pass
                def _get_gen_batch(self,batch): return batch
                def _validate(self):
                    self.last_validation=(self.global_steps,self.budget.generated_tokens)
                    return {'test':1}
                def _save_checkpoint(self):
                    # No GPU model exists in this test; record state-machine position.
                    self.saved=self.global_steps
                def _log_rollout_data(self,batch,extra,timing,directory):
                    Path(directory).mkdir(parents=True,exist_ok=True)
                    assert len(extra['sample_id'])==len(batch)
                    assert extra['completion_uid']==batch.non_tensor_batch['completion_uid'].tolist()
                def compute_kl_related_metrics(self,batch,metrics,timing):
                    if ds:
                        for uid in set(batch.non_tensor_batch['uid']):
                            vals=batch.batch['token_level_scores'][batch.non_tensor_batch['uid']==uid].sum(-1)
                            assert vals.max()!=vals.min(), 'Filtered groups reached costly logprob computation'
                    return batch

            trainer=object.__new__(Trainer)
            trainer.config=config
            trainer.use_critic=trainer.use_rm=trainer.use_reference_policy=False
            trainer.total_training_steps=2
            trainer.reward_fn=object()
            trainer.val_reward_fn=object()
            trainer.resource_pool_manager=SimpleNamespace(get_n_gpus=lambda:1)
            def sample():
                return dict(prompts=torch.ones(4,2,dtype=torch.long),
                            sample_id=np.array(['a','b','c','d'],dtype=object))
            trainer.train_dataloader=[sample() for _ in range(20)]
            rollout_count=[0]
            def generate(batch):
                rollout_count[0]+=1
                n=len(batch)
                # The UID must already exist during generation and survive reward evaluation.
                assert 'uid' in batch.non_tensor_batch
                return DataProto.from_dict(tensors=dict(responses=torch.ones(n,2,dtype=torch.long),
                    attention_mask=torch.ones(n,4,dtype=torch.long)),non_tensors=dict(
                        generated_uid=batch.non_tensor_batch['uid'].copy(),
                        completion_uid=np.array([f'{rollout_count[0]}:{i}' for i in range(n)],dtype=object)),
                    meta_info={'timing':{}})
            trainer.async_rollout_manager=SimpleNamespace(generate_sequences=generate)
            used=[]
            def update(batch):
                used.append(batch.non_tensor_batch['uid'].tolist())
                return DataProto(meta_info={'metrics':{}})
            trainer.actor_rollout_wg=SimpleNamespace(update_actor=update)
            def reward(batch,fn):
                assert (batch.non_tensor_batch['uid']==batch.non_tensor_batch['generated_uid']).all()
                # One informative group out of four; DS needs four candidate batches.
                scores=torch.zeros(len(batch),2)
                if not all_same: scores[0,1]=1
                extra=dict(sample_id=batch.non_tensor_batch['sample_id'].tolist(),
                           completion_uid=batch.non_tensor_batch['completion_uid'].tolist(),
                           response_tokens=[2]*len(batch),score=scores.sum(-1).tolist())
                return scores,extra
            with patch.dict(os.environ,{'STAGE7_PILOT_STARTED':str(time.monotonic())}), \
                    patch.object(module,'compute_reward',reward), \
                    patch.object(module,'compute_advantage',lambda batch,**kw:batch), \
                    patch.object(module,'compute_data_metrics',lambda **kw:{}), \
                    patch.object(module,'compute_timing_metrics',lambda **kw:{}), \
                    patch.object(module,'compute_throughout_metrics',lambda **kw:{}):
                trainer.fit()
            result=json.loads((root/'finished.json').read_text())
            return result,rollout_count[0],len(used)

    def test_both_arms_and_filtered_logprob_boundary(self):
        plain,plain_gen,plain_updates=self.exercise(False)
        ds,ds_gen,ds_updates=self.exercise(True)
        self.assertEqual((plain_gen,plain_updates),(2,2))
        self.assertEqual((ds_gen,ds_updates),(8,2))
        self.assertEqual(ds['budget']['generated_tokens'],256)
        self.assertEqual(plain['budget']['generated_tokens'],64)

    def test_all_zero_rewards_stop_without_optimizer_update(self):
        result,generated,updates=self.exercise(True,all_same=True,batches=3)
        self.assertEqual((generated,updates),(3,0))
        self.assertEqual(result['reason'],'sampling_limit')
        self.assertEqual(result['budget']['generated_tokens'],96)

    def test_token_limit_preserves_partial_batch_and_counts_discarded_tokens(self):
        result,generated,updates=self.exercise(True,token_limit=40)
        self.assertEqual((generated,updates),(2,0))
        self.assertEqual(result['reason'],'token_budget')
        self.assertEqual(result['pending_groups'],2)
        self.assertEqual(result['budget']['generated_tokens'],64)


if __name__=='__main__':
    unittest.main()
