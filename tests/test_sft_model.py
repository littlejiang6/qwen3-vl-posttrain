"""Tiny random Qwen3-VL interface tests; no pretrained weights or downloads."""

import copy
import importlib.util
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from training.sft_data import SFTCollator, SFTEncoder, audit_lengths
from training.sft_runtime import check_adapter_reload, gradient_audit, load_sft_config, lora_targets, parameter_scope, trainable_digest


ROOT = Path(__file__).resolve().parents[1]
HAS_MODEL_DEPS = all(importlib.util.find_spec(package) is not None for package in ("torch", "transformers", "tokenizers"))
HAS_PEFT = importlib.util.find_spec("peft") is not None


def tiny_processor():
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen3VLProcessor, Qwen3VLVideoProcessor, Qwen2VLImageProcessor
    vocab = ["[UNK]", "[PAD]", "<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>", "system", "user", "assistant", "a", "b", "c"]
    backend = Tokenizer(models.WordLevel({token: i for i, token in enumerate(vocab)}, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]", pad_token="[PAD]", eos_token="<|im_end|>",
                                       additional_special_tokens=vocab[2:8])
    # Deliberately share PAD/EOS to exercise attention-based padding masks.
    tokenizer.pad_token = tokenizer.eos_token
    template = "{% for message in messages %}{{ '<|im_start|>' + message['role'] + '\n' }}{% for item in message['content'] %}{% if item['type'] == 'image' %}{{ '<|vision_start|><|image_pad|><|vision_end|>' }}{% elif item['type'] == 'text' %}{{ item['text'] }}{% endif %}{% endfor %}{{ '<|im_end|>\n' }}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
    return Qwen3VLProcessor(image_processor=Qwen2VLImageProcessor(patch_size=16, temporal_patch_size=2, merge_size=2,
                               size={"shortest_edge": 4096, "longest_edge": 4096}), tokenizer=tokenizer,
                           video_processor=Qwen3VLVideoProcessor(), chat_template=template)


def tiny_model():
    from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration
    config = Qwen3VLConfig(text_config={"vocab_size": 32, "hidden_size": 32, "intermediate_size": 64,
        "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8,
        "max_position_embeddings": 4096, "rope_parameters": {"rope_type": "default", "mrope_section": [1, 1, 2]},
        "pad_token_id": 3}, vision_config={"depth": 2, "hidden_size": 32, "intermediate_size": 64, "num_heads": 4,
        "patch_size": 16, "spatial_merge_size": 2, "temporal_patch_size": 2, "out_hidden_size": 32,
        "num_position_embeddings": 64, "deepstack_visual_indexes": [0, 1]}, image_token_id=6, video_token_id=7,
        vision_start_token_id=4, vision_end_token_id=5, eos_token_id=3, pad_token_id=3)
    return Qwen3VLForConditionalGeneration(config)


@unittest.skipUnless(HAS_MODEL_DEPS, "Install inference dependencies for tiny processor/model checks")
class SFTModelTests(unittest.TestCase):
    def setUp(self):
        import torch
        from PIL import Image
        torch.set_num_threads(1)
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        image = self.root / "image.png"
        Image.new("RGB", (64, 64), "red").save(image)
        self.processor = tiny_processor()
        self.config = load_sft_config(ROOT / "configs/sft/lora_smoke.yaml")
        self.config["model"]["dtype"] = "float32"
        self.config["training"].update(max_steps=2, effective_batch_size=2, micro_batch_size=1)
        self.row = {"sample_id": "tiny", "image_path": str(image), "question": "a b", "target": "a b c"}
        self.encoder = SFTEncoder(self.processor, self.config)

    def tearDown(self):
        self.temp.cleanup()

    def test_real_processor_batch_masks_prompt_padding_visual_tokens_but_keeps_eos(self):
        inputs, metrics = self.encoder.encode(self.row)
        start = metrics["prompt_tokens"]
        self.assertTrue((inputs["labels"][0, :start] == -100).all())
        self.assertTrue((inputs["labels"][inputs["input_ids"] == 6] == -100).all())
        self.assertEqual(int(inputs["labels"][0, -1]), self.processor.tokenizer.eos_token_id)
        long = dict(self.row, target="a b c " * 9)
        batch = SFTCollator(self.encoder)([self.row, long])
        self.assertEqual(batch["image_grid_thw"].shape, (2, 3))
        self.assertEqual(batch["pixel_values"].shape[0], inputs["pixel_values"].shape[0] * 2)
        self.assertTrue((batch["labels"][batch["attention_mask"] == 0] == -100).all())
        self.assertEqual(int(batch["labels"][0, inputs["input_ids"].shape[1] - 1]), self.processor.tokenizer.eos_token_id)

    def test_prefix_drift_is_rejected(self):
        original = self.processor.apply_chat_template

        def drift(messages, **kwargs):
            output = original(messages, **kwargs)
            if not kwargs["add_generation_prompt"]:
                output["input_ids"][0, 0] = 0
            return output

        with patch.object(self.processor, "apply_chat_template", side_effect=drift):
            with self.assertRaisesRegex(ValueError, "token prefix"):
                self.encoder.encode(self.row)

    def test_actual_token_lengths_error_or_filter_without_truncation(self):
        long = dict(self.row, sample_id="long", target="a " * 100)
        self.config["training"]["target_max_tokens"] = 20
        data = {"train": [self.row, long], "validation": [self.row]}
        with self.assertRaisesRegex(ValueError, "no sample was truncated"):
            audit_lengths(data, self.encoder, self.root)
        self.config["training"]["overlength_policy"] = "filter"
        kept = audit_lengths(data, self.encoder, self.root)
        self.assertEqual([r["sample_id"] for r in kept["train"]], ["tiny"])
        report = json.loads((self.root / "length_audit.json").read_text(encoding="utf-8"))
        self.assertEqual(report["splits"]["train"]["rejected"], 1)

    @unittest.skipUnless(HAS_PEFT, "Install requirements-sft.txt for LoRA save/reload/resume checks")
    def test_qwen3_lora_backward_parameter_update_save_reload_and_trainer_resume(self):
        import torch
        from peft import LoraConfig, PeftModel, TaskType, get_peft_model
        from training.sft_trainer import make_trainer
        torch.manual_seed(42)
        model = tiny_model()
        targets = lora_targets(model, ["q_proj", "k_proj", "v_proj", "o_proj"])
        self.assertEqual(len(targets), 8)
        self.assertTrue(all("visual" not in target for target in targets))
        model.requires_grad_(False)
        model = get_peft_model(model, LoraConfig(task_type=TaskType.CAUSAL_LM, target_modules=targets, r=2,
                                               lora_alpha=4, lora_dropout=0, revision="a" * 40))
        scope = parameter_scope(model)
        self.assertGreater(scope["numel_by_group"]["deepstack_mergers"], 0)
        model.config.use_cache = False
        model.config.text_config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        collator = SFTCollator(self.encoder)
        batch = collator([self.row])
        model(**batch).loss.backward()
        audit = gradient_audit(model)
        self.assertTrue(audit["frozen_parameters_have_no_grad"])
        self.assertGreater(audit["nonzero_lora_gradients"], 0)
        model.zero_grad(set_to_none=True)
        before = trainable_digest(model)
        data = {"train": [self.row, dict(self.row, target="c b a"), self.row, self.row], "validation": [self.row]}
        trainer = make_trainer(model, self.processor, data, collator, self.config, self.root,
            save_provenance=lambda path: None, started=time.perf_counter(), use_cpu=True)
        initial_loss = trainer.evaluate()["eval_loss"]
        trainer.train()
        log_rows = [json.loads(line) for line in (self.root / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
        steps = [row for row in log_rows if row["event"] == "optimizer_step"]
        self.assertEqual([row["step"] for row in steps], [1, 2])
        self.assertEqual([row["step_samples"] for row in steps], [2, 2])
        self.assertTrue(all(row["total_tokens_mean"] > row["supervised_tokens_mean"] > 0 for row in steps))
        self.assertTrue(all(row["visual_tokens_mean"] == 4 for row in steps))
        self.assertTrue(all(row["optimizer_step_seconds"] > 0 for row in steps))
        self.assertTrue(any("learning_rate" in row and "grad_norm" in row for row in log_rows))
        self.assertTrue(all("optimizer_step_seconds" not in row for row in log_rows if "eval_loss" in row))
        self.assertTrue(torch.isfinite(torch.tensor(initial_loss)))
        self.assertNotEqual(trainable_digest(model), before)
        final_digest = trainable_digest(model)
        for filename in ("optimizer.pt", "scheduler.pt", "rng_state.pth", "trainer_state.json", "adapter_model.safetensors"):
            self.assertTrue((self.root / "checkpoint-1" / filename).is_file())
        model.eval()
        with torch.no_grad():
            expected = model(**batch).logits
        final = self.root / "final"
        model.save_pretrained(final)
        model, reload_report = check_adapter_reload(model, final, batch)
        self.assertTrue(reload_report["passed"])
        self.assertTrue(reload_report["adapter_weights_match"])
        with torch.no_grad():
            torch.testing.assert_close(expected, model(**batch).logits, rtol=0, atol=0)
        model = PeftModel.from_pretrained(model.unload(), str(self.root / "checkpoint-1"), is_trainable=True)
        resumed = make_trainer(model, self.processor, data, collator, self.config, self.root,
            save_provenance=lambda path: None, started=time.perf_counter(), use_cpu=True)
        resumed.train(resume_from_checkpoint=str(self.root / "checkpoint-1"))
        self.assertEqual(resumed.state.global_step, 2)
        self.assertEqual(trainable_digest(model), final_digest)

    @unittest.skipUnless(HAS_PEFT, "Install requirements-sft.txt for BF16 adapter reload checks")
    def test_bf16_reload_removes_accelerate_autocast_without_relaxing_tolerance(self):
        import torch
        from types import MethodType
        from accelerate.utils import convert_outputs_to_fp32
        from peft import LoraConfig, TaskType, get_peft_model

        torch.manual_seed(42)
        base = tiny_model().to(dtype=torch.bfloat16)
        # Give the tiny model logits comparable in magnitude to a pretrained LM.
        with torch.no_grad():
            base.get_output_embeddings().weight.mul_(64)
        base.requires_grad_(False)
        model = get_peft_model(base, LoraConfig(task_type=TaskType.CAUSAL_LM,
            target_modules=lora_targets(base, ["q_proj", "k_proj", "v_proj", "o_proj"]),
            r=2, lora_alpha=4, lora_dropout=0.05))
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if ".lora_B." in name:
                    parameter.normal_(std=0.1)
        self.assertTrue(all(parameter.dtype == torch.float32 for parameter in model.parameters() if parameter.requires_grad))
        # Use Accelerate's real wrapper, without changing global Accelerator state.
        model._original_forward = model.forward
        autocast_forward = torch.autocast("cpu", dtype=torch.bfloat16)(model.forward.__func__)
        model.forward = MethodType(convert_outputs_to_fp32(autocast_forward), model)
        model.eval()
        batch = SFTCollator(self.encoder)([self.row])
        inputs = {key: value for key, value in batch.items() if key != "labels"}
        with torch.no_grad():
            wrapped = model(**inputs, use_cache=False, logits_to_keep=1).logits[:, -1].float()
        final = self.root / "bf16_adapter"
        model.save_pretrained(final)
        reloaded, report = check_adapter_reload(model, final, batch)
        with torch.no_grad():
            plain = reloaded(**inputs, use_cache=False, logits_to_keep=1).logits[:, -1].float()
        self.assertFalse(torch.allclose(wrapped, plain, rtol=1e-3, atol=1e-3))
        self.assertTrue(report["passed"])
        self.assertTrue(report["adapter_weights_match"])
        self.assertEqual(report["max_abs_logit_error"], 0.0)
        self.assertEqual((report["rtol"], report["atol"]), (1e-3, 1e-3))

    @unittest.skipUnless(HAS_PEFT, "Install requirements-sft.txt for adapter integrity checks")
    def test_reload_rejects_changed_adapter_weights_even_when_logits_match(self):
        import torch
        from peft import LoraConfig, PeftModel, TaskType, get_peft_model

        base = tiny_model()
        base.requires_grad_(False)
        model = get_peft_model(base, LoraConfig(task_type=TaskType.CAUSAL_LM,
            target_modules=lora_targets(base, ["q_proj", "k_proj", "v_proj", "o_proj"]),
            r=2, lora_alpha=4, lora_dropout=0))
        final = self.root / "corrupt_adapter"
        model.save_pretrained(final)
        original_load = PeftModel.from_pretrained

        def corrupt(*args, **kwargs):
            loaded = original_load(*args, **kwargs)
            with torch.no_grad():
                for name, parameter in loaded.named_parameters():
                    if ".lora_A." in name:
                        parameter.add_(1)
                        break
            return loaded

        with patch.object(PeftModel, "from_pretrained", side_effect=corrupt):
            _, report = check_adapter_reload(model, final, SFTCollator(self.encoder)([self.row]))
        # B is zero at initialization, so corrupting A leaves the output unchanged.
        self.assertTrue(report["logits_match"])
        self.assertFalse(report["adapter_weights_match"])
        self.assertFalse(report["passed"])


if __name__ == "__main__":
    unittest.main()
