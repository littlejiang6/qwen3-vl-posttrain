"""Shared identities and file formats for the round-two GRPO experiments."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from evaluation.record_baseline import sha256_file

ROOT = Path(__file__).resolve().parents[1]
BASE = "Qwen/Qwen3-VL-4B-Instruct"
REVISION = "ebb281ec70b05090aa6165b016eac8ec08e71b17"
SOURCE = Path(os.environ.get("STAGE7_SOURCE", ROOT)).resolve()
ADAPTER = SOURCE / "outputs/qwen3vl4b_sft_round2_lora_v001/final_adapter"
ROUND2_SHA = "88b13925da21bd030024aa0554fc784dd2deb087825c5a5762c787b1540098b1"
DATASET = SOURCE / "datasets/generated/stage3_train7200_v002"
PROMPT_LIMIT = 1024
RESPONSE_LIMIT = 256
B1_PROTOCOL = "fp32-merge-bf16-reload-v1"
FP32_MERGE_ATOL = 0.001


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def token_digest(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


#把训练好的 LoRA 更新合并到基础模型的权重里，返回一个可以独立使用的模型。
# 这段代码特别处理了合并时的数值精度：先把需要合并的基础层临时转成 FP32，合并完再转回各层原来的数据类型。
def merge_for_export(model):
    """Accumulate LoRA deltas in FP32, then round each base layer once."""
    import torch
    from peft.tuners.lora.layer import LoraLayer

    layers = {}
    for module in model.modules():
        if isinstance(module, LoraLayer):
            layer = module.get_base_layer()
            if not isinstance(layer, torch.nn.Linear):
                raise TypeError("Stage-seven export expects unquantized linear LoRA layers")
            layers[id(layer)] = (layer, layer.weight.dtype)
    if not layers:
        raise ValueError("No LoRA layers found for B1 export")
    try:
        for layer, _ in layers.values():
            layer.to(dtype=torch.float32)
        merged = model.merge_and_unload(safe_merge=True)
    finally:
        # Restore only the promoted layers; leave other weights and buffers alone.
        for layer, dtype in layers.values():
            layer.to(dtype=dtype)
    return merged


#作用是先在临时目录里写文件，等所有文件都写成功，再把整个目录改名为最终的输出目录。这样，如果中途报错，最终路径上就不会留下只写了一半的数据集。
@contextmanager
def new_directory(destination):
    destination = Path(destination).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(f"Output already exists: {destination}")
    with TemporaryDirectory(dir=destination.parent) as temporary:
        stage = Path(temporary) / "build"
        stage.mkdir()
        yield stage     #yield stage 理解成一句话：“这个临时路径先给你写文件，等你的 with 块正常结束，我再把它移到最终位置。”
        stage.rename(destination)



#`verify_b1(path)` 用来确认：**这个目录里的 B1 模型来自预期的基础模型和第二轮 LoRA，合并与重载验证已通过，而且导出文件没有变化。**
#它做三件事：
#1. **核对模型来源。** 读取 `stage7_b1.json`，检查基础模型名称、版本和 LoRA 适配器的 SHA-256 是否符合预期。
#2. **核对验证报告。** 检查验证方法和误差阈值，并确认报告记录了四类任务的通过结果。FP32 合并前后的输出分数允许有微小误差，但得分最高的 token 要一致；BF16 模型保存前后，权重摘要和重载测试的输出都要完全一致。
#3. **核对磁盘文件。** 现场重新计算目录下除报告本身以外各个顶层文件的 SHA-256，再与报告里的文件清单逐项比较。文件被修改、增加或删除都会导致检查失败。
#这个函数**不重新运行模型推理**。它读取已有的推理验证结果，并重新核验当前文件。全部通过就返回报告，检查失败就抛出异常。

def verify_b1(path):
    report = read_json(path / "stage7_b1.json")
    if (report["base"], report["revision"], report["adapter_sha256"]) != (BASE, REVISION, ROUND2_SHA):
        raise ValueError("Expected the verified stage-five round-two model")
    if report.get("verification_protocol") != B1_PROTOCOL or report.get("verification_tolerances") != {
        "fp32_merge": FP32_MERGE_ATOL, "bf16_reload": 0.0
    }:
        raise ValueError("B1 requires the approved layered verification protocol")
    state = report.get("model_state_sha256", {})
    if not (report.get("rounded_weights_identical") is True
            and isinstance(state.get("fp32_rounded"), str) and len(state["fp32_rounded"]) == 64
            and state["fp32_rounded"] == state.get("bf16_before_save") == state.get("bf16_after_reload")):
        raise ValueError("B1 weights must match the rounded FP32 merge and disk reload")
    checks = report.get("checks", [])
    if len(checks) != 4 or len({item.get("task_family") for item in checks}) != 4:
        raise ValueError("B1 verification requires four task families")
    for item in checks:
        delta = item.get("fp32_merge_max_logit_error")
        before = item.get("before", [])
        if not (
            item.get("passed") is True
            and item.get("prompt_identical") is True
            and item.get("pixels_identical") is True
            and type(delta) in (int, float) and 0 <= delta <= FP32_MERGE_ATOL
            and item.get("fp32_top1_agreement") == 1.0
            and item.get("bf16_reload_max_logit_error") == 0.0
            and item.get("bf16_reload_exact") is True
            and 1 <= len(before) <= 16
            and item.get("fp32_positions") == len(before)
            and before == item.get("merged") == item.get("after")
        ):
            raise ValueError("Incomplete B1 layered merge/reload verification")
    actual = {p.name: sha256_file(p) for p in path.iterdir() if p.is_file() and p.name != "stage7_b1.json"}
    if actual != report["files"]:
        raise ValueError("Exported B1 files have changed")
    return report
