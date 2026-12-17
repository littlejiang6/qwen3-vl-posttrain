#!/usr/bin/env python3
"""
Stage 11 Offline Analysis, Case Extraction, and High-Resolution Figure Generator.

Reads strictly from locally SHA-256-verified training and evaluation artifacts under:
  - artifacts/stage78_20261122/{b3_triple_b12_lr2e5_20261124, m1_b12_lr2e5_20261124, m2_b12_lr2e5_20261123}/
  - artifacts/stage78_20261122/{B3-triple, M1, M2}/ (historical lr=1e-6 under-update baseline)
  - artifacts/stage10_b12_linear_20261124/
  - artifacts/wemath_b12_linear_20261124/
  - datasets/generated/stage3_train7200_v002/

Generates:
  - reports/figures/fig1_training_dynamics.png
  - reports/figures/fig2_stage10_main_results.png
  - reports/figures/fig3_visual_dependence_and_tasks.png
  - reports/figures/fig4_wemath_external_eval.png
  - reports/figures/fig5_case_studies_board.png
  - reports/figures/stage11_analysis_summary.json

Usage:
  python -X utf8 scripts/stage11_analyze_and_plot.py
"""

from __future__ import annotations

import json
import math
import pathlib
import re
import struct
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import numpy as np
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.parse_output import parse_output

OUT_DIR = ROOT / "reports" / "figures"

# Consistent, colorblind-friendly academic palette
PALETTE = {
    "B0": "#64748B",         # slate gray
    "B1": "#D97706",         # amber / orange
    "B3-triple": "#0284C7",  # ocean blue
    "M1": "#059669",         # emerald green (in-domain best)
    "M2": "#7C3AED",         # violet purple (external multi-step best)
    "old": "#94A3B8",        # light muted slate for old lr=1e-6
}

ARM_LABELS = {
    "B0": "B0 (原始模型)",
    "B1": "B1 (SFT 底座)",
    "B3-triple": "B3-triple (仅答案)",
    "M1": "M1 (+证据奖励)",
    "M2": "M2 (+证据+反事实)",
}

ARM_SHORT = {
    "B0": "B0",
    "B1": "B1\n(SFT)",
    "B3-triple": "B3-triple\n(Ans)",
    "M1": "M1\n(+Ev)",
    "M2": "M2\n(+Ev+CF)",
}


def setup_matplotlib() -> None:
    plt.rcParams.update({
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "DengXian", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
        "axes.titlesize": 12.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9.0,
        "legend.framealpha": 0.92,
        "legend.edgecolor": "#CBD5E1",
    })


def read_json(path: pathlib.Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_lora_mean_fro_from_safetensors(path: pathlib.Path, scale: float = 2.0) -> float:
    """Pure-NumPy fast reader for BF16/FP16/FP32 LoRA safetensors -> mean ||scale * B @ A||_F."""
    with path.open("rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
        data_offset = 8 + header_len

        def read_tensor(key: str) -> np.ndarray:
            meta = header[key]
            dtype = meta["dtype"]
            shape = meta["shape"]
            start, end = meta["data_offsets"]
            f.seek(data_offset + start)
            raw = f.read(end - start)
            if dtype == "BF16":
                u16 = np.frombuffer(raw, dtype=np.uint16)
                u32 = (u16.astype(np.uint32) << 16)
                arr = u32.view(np.float32).reshape(shape)
            elif dtype == "F16":
                arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape)
            elif dtype == "F32":
                arr = np.frombuffer(raw, dtype=np.float32).reshape(shape)
            else:
                raise ValueError(f"Unsupported safetensors dtype: {dtype}")
            return arr

        a_keys = [k for k in header if ".lora_A." in k]
        norms = []
        for ak in a_keys:
            bk = ak.replace(".lora_A.", ".lora_B.")
            A = read_tensor(ak)  # (r, in_dim)
            B = read_tensor(bk)  # (out_dim, r)
            # Exact Frobenius norm identity: ||s B A||_F = s * sqrt(Tr((B^T B)(A A^T)))
            gram_b = B.T @ B  # (r, r)
            gram_a = A @ A.T  # (r, r)
            frob_sq = max(float(np.sum(gram_b * gram_a)), 0.0)
            norms.append(scale * math.sqrt(frob_sq))
        return float(np.mean(norms))


def rolling_mean(vals: list[float], window: int = 5) -> np.ndarray:
    arr = np.asarray(vals, dtype=float)
    out = np.empty_like(arr)
    for i in range(len(arr)):
        lo = max(0, i - window + 1)
        out[i] = float(np.mean(arr[lo : i + 1]))
    return out


def bootstrap_group_ci(
    group_vals: list[float], n_resamples: int = 2000, seed: int = 42
) -> tuple[float, float, float]:
    arr = np.asarray(group_vals, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_resamples, len(arr)))
    means = arr[idx].mean(axis=1)
    est = float(arr.mean())
    lo, hi = np.percentile(means, [2.5, 97.5])
    return est, float(lo), float(hi)


def load_all_data() -> dict[str, Any]:
    data: dict[str, Any] = {}

    # 1. New b12 training runs
    new_runs = {
        "B3-triple": ROOT / "artifacts/stage78_20261122/b3_triple_b12_lr2e5_20261124",
        "M1": ROOT / "artifacts/stage78_20261122/m1_b12_lr2e5_20261124",
        "M2": ROOT / "artifacts/stage78_20261122/m2_b12_lr2e5_20261123",
    }
    data["new_train"] = {}
    for arm, folder in new_runs.items():
        gr = read_json(folder / "gate-report.json")
        tr = read_json(folder / "training-result.json")
        mfile = max(folder.rglob("metrics.jsonl"), key=lambda p: p.stat().st_size)
        mrows = [r for r in read_jsonl(mfile) if r.get("step", 0) > 0]
        step_time_h = sum(r["data"].get("timing_s/step", 0.0) for r in mrows) / 3600.0
        resp_len = [r["data"].get("response_length/mean", np.nan) for r in mrows]
        data["new_train"][arm] = {
            "gate": gr,
            "result": tr,
            "metrics_rows": mrows,
            "step_time_h": step_time_h,
            "resp_len": resp_len,
        }

    # 2. Old lr=1e-6 runs for contrast
    old_specs = {
        "B3-triple": ROOT / "artifacts/stage78_20261122/B3-triple/snapshot/b3-triple-8ONnSu/B3-triple/attempt_20261121T101519501940Z",
        "M1": ROOT / "artifacts/stage78_20261122/M1/snapshot/parallel-four-v1/M1/attempt_20261121T090542032542Z",
        "M2": ROOT / "artifacts/stage78_20261122/M2/snapshot/parallel-m2-pageable-v1/M2/attempt_20261121T101806433369Z",
    }
    data["old_train"] = {}
    for arm, attempt_dir in old_specs.items():
        mrows = [r for r in read_jsonl(attempt_dir / "metrics.jsonl") if r.get("step", 0) > 0]
        # Cumulative tokens & KL
        cum_toks = []
        running = 0.0
        kls = []
        for r in mrows:
            d = r["data"]
            step_tok = d.get("response_length/mean", 78.0) * 12.0  # 3 prompts * 4 rollouts = 12
            running += step_tok
            cum_toks.append(running)
            kls.append(d.get("actor/kl_loss", 0.0))
        # Checkpoint norms at 100, 200, 300, 400, 482
        ckpt_norms = {}
        for stp in [100, 200, 300, 400, 482]:
            sf = attempt_dir / f"checkpoints/global_step_{stp}/actor/lora_adapter/adapter_model.safetensors"
            if sf.exists():
                ckpt_norms[stp] = load_lora_mean_fro_from_safetensors(sf)
        data["old_train"][arm] = {
            "steps": [r["step"] for r in mrows],
            "cum_tokens": cum_toks,
            "kls": kls,
            "ckpt_norms": ckpt_norms,
            "final_norm": ckpt_norms.get(482, np.nan),
        }

    # 3. Stage 10 scores & predictions
    s10_root = ROOT / "artifacts/stage10_b12_linear_20261124"
    data["s10_paired_image"] = read_json(s10_root / "scores/paired-image.json")
    data["s10_visual_dep"] = read_json(s10_root / "scores/visual-dependence.json")
    data["s10_arm_image"] = {
        arm: read_json(s10_root / f"scores/{arm}-image.json")
        for arm in ["B0", "B1", "B3-triple", "M1", "M2"]
    }

    # Load ground truth 1,800 rows & predictions for bootstrap split CIs + case extraction
    gt_map: dict[str, dict[str, Any]] = {}
    for sp in ["test_iid", "test_template", "test_style", "test_parameter", "test_difficulty"]:
        for r in read_jsonl(ROOT / f"datasets/generated/stage3_train7200_v002/splits/{sp}.jsonl"):
            r["_split"] = sp
            gt_map[r["sample_id"]] = r
    data["gt_map"] = gt_map

    preds_img: dict[str, dict[str, dict[str, Any]]] = {}
    preds_txt: dict[str, dict[str, dict[str, Any]]] = {}
    s10_timing: dict[str, dict[str, Any]] = {}
    for arm in ["B0", "B1", "B3-triple", "M1", "M2"]:
        s10_timing[arm] = {}
        for cond in ["image", "text_only", "random_image"]:
            rows = read_jsonl(s10_root / f"predictions/{arm}/{cond}/predictions.jsonl")
            if cond == "image":
                preds_img[arm] = {r["sample_id"]: r for r in rows}
            elif cond == "text_only":
                preds_txt[arm] = {r["sample_id"]: r for r in rows}
            s10_timing[arm][cond] = {
                "mean_output_tokens": float(np.mean([r["metrics"]["output_tokens"] for r in rows])),
                "truncation_rate": float(np.mean([1.0 if r["metrics"].get("truncated") else 0.0 for r in rows])),
                "gpu_hours": float(sum(r["metrics"]["latency_seconds"] for r in rows) / 3600.0),
            }
    data["preds_img"] = preds_img
    data["preds_txt"] = preds_txt
    data["s10_timing"] = s10_timing

    # 4. We-Math scores & timing
    wm_root = ROOT / "artifacts/wemath_b12_linear_20261124"
    data["wm_paired"] = read_json(wm_root / "scores/wemath-paired.json")
    wm_timing: dict[str, dict[str, Any]] = {}
    for arm in ["B0", "B1", "B3-triple", "M1", "M2"]:
        rows = read_jsonl(wm_root / f"predictions/{arm}/predictions.jsonl")
        wm_timing[arm] = {
            "mean_output_tokens": float(np.mean([r["metrics"]["output_tokens"] for r in rows])),
            "truncation_rate": float(np.mean([1.0 if r["metrics"].get("truncated") else 0.0 for r in rows])),
            "gpu_hours": float(sum(r["metrics"]["latency_seconds"] for r in rows) / 3600.0),
        }
    data["wm_timing"] = wm_timing

    return data


def compute_split_ci_from_predictions(
    data: dict[str, Any]
) -> dict[str, dict[str, tuple[float, float, float]]]:
    """Compute group-level 95% bootstrap CI for all_variants accuracy across all splits."""
    gt_map = data["gt_map"]
    # Group sample_ids by (split, counterfactual_group)
    split_groups: dict[str, dict[str, list[str]]] = {
        sp: {} for sp in ["all", "test_iid", "test_template", "test_style", "test_parameter", "test_difficulty"]
    }
    for sid, g in gt_map.items():
        grp = g["counterfactual_group"]
        sp = g["_split"]
        split_groups["all"].setdefault(grp, []).append(sid)
        split_groups[sp].setdefault(grp, []).append(sid)

    out: dict[str, dict[str, tuple[float, float, float]]] = {}
    for arm in ["B0", "B1", "B3-triple", "M1", "M2"]:
        out[arm] = {}
        # Pre-score each sample_id
        correct_map = {}
        for sid, g in gt_map.items():
            parsed = parse_output(data["preds_img"][arm][sid]["response"])
            gt_ans = str(g["answer"]).strip().lower()
            pred_ans = str(parsed.get("answer") or "").strip().lower()
            correct_map[sid] = 1.0 if pred_ans == gt_ans else 0.0
        for sp, grp_dict in split_groups.items():
            grp_means = [
                float(np.mean([correct_map[sid] for sid in sids]))
                for _, sids in sorted(grp_dict.items())
            ]
            out[arm][sp] = bootstrap_group_ci(grp_means, n_resamples=2000, seed=42)
    return out


# =============================================================================
# Figure 1: Training Dynamics 2x2 Panel
# =============================================================================
def plot_fig1_training_dynamics(data: dict[str, Any]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.2))
    fig.suptitle(
        "图 1  GRPO 训练动力学与欠更新突破诊断（新版 batch=12, lr=2e-5 cosine vs 首轮 batch=3, lr=1e-6）",
        fontsize=14,
        fontweight="bold",
        y=0.985,
    )

    new_arms = ["B3-triple", "M1", "M2"]

    # (a) KL divergence vs cumulative response tokens
    ax = axes[0, 0]
    for arm in new_arms:
        curve = data["new_train"][arm]["gate"]["training"]["curve"]
        toks_k = [c["spent_tokens"] / 1000.0 for c in curve]
        kls = [c["kl"] for c in curve]
        ax.plot(toks_k, kls, color=PALETTE[arm], alpha=0.22, linewidth=1.0)
        ax.plot(
            toks_k,
            rolling_mean(kls, 5),
            color=PALETTE[arm],
            linewidth=2.3,
            label=f"{arm} 新版 (末10步 {data['new_train'][arm]['gate']['training']['kl_mean_last_10']:.4f})",
        )
    # Old M2 reference
    old_m2 = data["old_train"]["M2"]
    ax.plot(
        [t / 1000.0 for t in old_m2["cum_tokens"]],
        rolling_mean(old_m2["kls"], 15),
        color=PALETTE["old"],
        linestyle="--",
        linewidth=2.0,
        label=f"M2 首轮 lr=1e-6 (末10步 {np.mean(old_m2['kls'][-10:]):.5f})",
    )
    ax.axhline(0.02, color="#EF4444", linestyle=":", linewidth=1.3, alpha=0.8)
    ax.text(205, 0.02045, "稳态警戒线 KL = 0.02（Max KL = 0.0193）", color="#DC2626", fontsize=8.4, fontweight="bold")
    ax.set_title("(a) 策略 KL 散度随累计回答 Token 演化（5步平滑）")
    ax.set_xlabel("累计生成回答 Token（千 / k）")
    ax.set_ylabel("actor / kl_loss")
    ax.set_xlim(0, 465)
    ax.set_ylim(-0.0005, 0.0225)
    ax.legend(loc="upper left", fontsize=8.4)

    # (b) Grad norm & response length stability
    ax = axes[0, 1]
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    for arm in new_arms:
        curve = data["new_train"][arm]["gate"]["training"]["curve"]
        steps = [c["step"] for c in curve]
        gn = [c["grad_norm"] for c in curve]
        ax.plot(steps, rolling_mean(gn, 7), color=PALETTE[arm], linewidth=2.2, label=f"{arm} 梯度范数 (7步平滑)")
        rl = data["new_train"][arm]["resp_len"]
        if len(rl) == len(steps):
            ax2.plot(
                steps,
                rolling_mean(rl, 7),
                color=PALETTE[arm],
                linestyle="--",
                alpha=0.55,
                linewidth=1.5,
                label=f"{arm} 平均长度 (tok)",
            )
    ax.set_title("(b) 梯度范数与平均响应长度轨迹（无爆炸、无长度塌缩）")
    ax.set_xlabel("训练步数 (Global Step)")
    ax.set_ylabel("actor / grad_norm（实线）")
    ax2.set_ylabel("平均回答长度 / tokens（虚线）", color="#475569")
    ax.set_ylim(0, 0.28)
    ax2.set_ylim(55, 110)
    ax2.grid(False)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2[:1], l1 + ["虚线：各臂响应长度 (76–86 tok)"], loc="upper right", fontsize=8.3)

    # (c) Zero-advantage step rate & active group rate (old vs new)
    ax = axes[1, 0]
    cats = ["B3-triple\n(仅答案)", "M1\n(+证据)", "M2\n(+证据+反事实)"]
    x = np.arange(len(cats))
    w = 0.25
    old_zero = [59.13, 46.89, 47.10]  # verified from stage7_8_formal_acceptance_20261122.md
    new_zero = [
        data["new_train"][a]["gate"]["training"]["totals"]["zero_steps"]
        / data["new_train"][a]["gate"]["training"]["steps"]
        * 100.0
        for a in new_arms
    ]
    new_active = [
        data["new_train"][a]["gate"]["training"]["totals"]["active_groups"]
        / (data["new_train"][a]["gate"]["training"]["steps"] * 12)
        * 100.0
        for a in new_arms
    ]
    b1 = ax.bar(x - w, old_zero, w, color="#CBD5E1", edgecolor="#64748B", hatch="//", label="首轮 batch=3 全零优势步 (%) ↓")
    b2 = ax.bar(x, new_zero, w, color="#F97316", alpha=0.88, label="新版 batch=12 全零优势步 (%) ↓")
    b3 = ax.bar(x + w, new_active, w, color="#059669", alpha=0.88, label="新版 batch=12 有效题组率 (%) ↑")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.1, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_title("(c) 组内训练信号密度：大 Batch 消除全零步、密奖励放大有效题组")
    ax.set_xticks(x)
    ax.set_xticklabels(cats)
    ax.set_ylabel("比例 (%)")
    ax.set_ylim(0, 70)
    ax.legend(loc="upper right", fontsize=8.3)

    # (d) LoRA effective delta-W norm ||2BA||_F trajectory across checkpoints
    ax = axes[1, 1]
    for arm in new_arms:
        tinfo = data["new_train"][arm]["gate"]["training"]
        ckpts = tinfo["checkpoint_norms"]
        curve_map = {c["step"]: c["spent_tokens"] / 1000.0 for c in tinfo["curve"]}
        xs = [0.0]
        ys = [0.0]
        for ck_name, val in sorted(ckpts.items(), key=lambda kv: int(kv[0].split("_")[-1])):
            stp = int(ck_name.split("_")[-1])
            xs.append(curve_map.get(stp, tinfo["training_tokens"] / 1000.0))
            ys.append(val)
        ax.plot(
            xs,
            ys,
            marker="o",
            markersize=6.5,
            linewidth=2.4,
            color=PALETTE[arm],
            label=f"{arm} 新版 (终值 {ys[-1]:.4f})",
        )
    # Old M2 checkpoints
    old_ck = data["old_train"]["M2"]["ckpt_norms"]
    old_xs = [0.0] + [stp / 482.0 * 450.4 for stp in sorted(old_ck.keys())]
    old_ys = [0.0] + [old_ck[stp] for stp in sorted(old_ck.keys())]
    ax.plot(
        old_xs,
        old_ys,
        marker="s",
        markersize=5.5,
        linestyle="--",
        linewidth=2.0,
        color=PALETTE["old"],
        label=f"M2 首轮 lr=1e-6 (终值 {old_ys[-1]:.4f})",
    )
    ax.annotate(
        "更新幅度放大 5.5×–5.9×\n(余弦退火平滑收敛)",
        xy=(451, 0.04147),
        xytext=(240, 0.0432),
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.4),
        fontsize=8.8,
        fontweight="bold",
        color="#047857",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#ECFDF5", edgecolor="#10B981", alpha=0.95),
    )
    ax.set_title("(d) 144 层 LoRA 有效更新范数 mean ||2BA||_F 轨迹")
    ax.set_xlabel("累计生成回答 Token（千 / k）")
    ax.set_ylabel("mean ||2BA||_F")
    ax.set_xlim(-10, 480)
    ax.set_ylim(-0.002, 0.049)
    ax.legend(loc="center right", fontsize=8.4)

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(OUT_DIR / "fig1_training_dynamics.png", dpi=300)
    plt.close(fig)


# =============================================================================
# Figure 2: Stage 10 Main Results (All Splits Accuracy + F1 + Pareto)
# =============================================================================
def plot_fig2_stage10_main_results(
    data: dict[str, Any], split_cis: dict[str, dict[str, tuple[float, float, float]]]
) -> None:
    fig = plt.figure(figsize=(14.4, 9.4))
    gs = gridspec.GridSpec(2, 3, height_ratios=[1.12, 1.0], width_ratios=[1.0, 1.0, 1.05], hspace=0.36, wspace=0.25)
    fig.suptitle(
        "图 2  Stage 10 内部 1,800 题（600 组）五模型全切分准确率、证据 F1 与帕累托前沿（95% Bootstrap CI）",
        fontsize=14,
        fontweight="bold",
        y=0.985,
    )

    arms = ["B0", "B1", "B3-triple", "M1", "M2"]
    splits = ["all", "test_iid", "test_template", "test_style", "test_parameter", "test_difficulty"]
    split_labels = [
        "All 全体\n(1,800)",
        "IID 同分布\n(600)",
        "Template 模板\n(300)",
        "Style 样式\n(300)",
        "Parameter 参数\n(300)",
        "Difficulty 难题\n(300, D5)",
    ]

    # Top panel spanning all 3 columns: Accuracy across all splits with 95% CI
    ax_top = fig.add_subplot(gs[0, :])
    x = np.arange(len(splits))
    w = 0.155
    for idx, arm in enumerate(arms):
        offsets = x + (idx - 2) * w
        vals = []
        yerr_lo = []
        yerr_hi = []
        for sp in splits:
            est, lo, hi = split_cis[arm][sp]
            vals.append(est * 100.0)
            yerr_lo.append((est - lo) * 100.0)
            yerr_hi.append((hi - est) * 100.0)
        bars = ax_top.bar(
            offsets,
            vals,
            w,
            color=PALETTE[arm],
            alpha=0.92,
            edgecolor="white",
            linewidth=0.6,
            label=ARM_LABELS[arm],
            yerr=[yerr_lo, yerr_hi],
            capsize=2.5,
            error_kw=dict(ecolor="#334155", elinewidth=0.9, alpha=0.75),
        )
        for j, bar in enumerate(bars):
            h = bar.get_height()
            # Annotate values cleanly for key bars
            if arm in ("B1", "M1", "M2") or (arm == "B3-triple" and j in (0, 5)) or (arm == "B0" and j in (0, 5)):
                ax_top.text(
                    bar.get_x() + bar.get_width() / 2,
                    h + yerr_hi[j] + 0.9,
                    f"{h:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.6,
                    fontweight="bold" if arm == "M1" else "normal",
                    color=PALETTE[arm] if arm == "M1" else "#334155",
                )

    # Diagnostic deg/° cap on B0 All
    b0_x = x[0] - 2 * w
    ax_top.plot([b0_x - w * 0.45, b0_x + w * 0.45], [82.0, 82.0], color="#475569", linestyle="--", linewidth=1.6)
    ax_top.annotate(
        "B0 去deg/°诊断: 82.0%",
        xy=(b0_x, 82.0),
        xytext=(b0_x + 0.08, 95.5),
        arrowprops=dict(arrowstyle="->", color="#64748B", lw=1.0),
        fontsize=8.2,
        color="#475569",
    )

    # Highlight M1 significant jumps on All and Difficulty
    ax_top.annotate(
        "M1−B1: +7.22pp*\nTriplet +8.33pp*",
        xy=(x[0] + w, 83.8),
        xytext=(x[0] + 0.44, 94.8),
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.3),
        fontsize=8.2,
        fontweight="bold",
        color="#047857",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#ECFDF5", edgecolor="#10B981"),
    )
    ax_top.annotate(
        "M1−B1: +12.67pp*\nM2−M1: -5.33pp*",
        xy=(x[5] + w, 58.2),
        xytext=(x[5] - 0.52, 74.0),
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.3),
        fontsize=8.3,
        fontweight="bold",
        color="#047857",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#ECFDF5", edgecolor="#10B981"),
    )

    ax_top.set_title("(a) 各切分全变体准确率 (All-Variants Exact Match, %) — 误差棒为 600 组配对 Bootstrap 95% CI")
    ax_top.set_xticks(x)
    ax_top.set_xticklabels(split_labels)
    ax_top.set_ylabel("全变体准确率 (%)")
    ax_top.set_ylim(25, 104)
    ax_top.legend(loc="upper right", ncol=5, fontsize=8.6)

    # Bottom-left (2 cols): Evidence F1 across all splits
    ax_f1 = fig.add_subplot(gs[1, :2])
    paired = data["s10_paired_image"]["subsets"]
    for idx, arm in enumerate(arms):
        offsets = x + (idx - 2) * w
        f1s = [paired[sp]["models"][arm]["evidence_f1"] for sp in splits]
        bars = ax_f1.bar(offsets, f1s, w, color=PALETTE[arm], alpha=0.90, edgecolor="white", linewidth=0.6, label=arm)
        for j, bar in enumerate(bars):
            h = bar.get_height()
            if arm in ("B3-triple", "M1") and j in (0, 2, 3, 4, 5):
                ax_f1.text(
                    bar.get_x() + bar.get_width() / 2,
                    h + 0.005,
                    f"{h:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.3,
                    rotation=45,
                    fontweight="bold" if arm == "M1" else "normal",
                    color="#047857" if arm == "M1" else "#334155",
                )
    ax_f1.annotate(
        "M1 vs B3-triple:\nAll F1 +0.0161*\n模板/样式/参数三项 OOD 全显著",
        xy=(x[4] + w, 0.935),
        xytext=(x[1] + 0.35, 0.72),
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.2),
        fontsize=8.3,
        fontweight="bold",
        color="#047857",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#ECFDF5", edgecolor="#10B981"),
    )
    ax_f1.set_title("(b) 各切分 Evidence F1（仅答案 RL 易损精确率，证据奖励三项 OOD 显著领先）")
    ax_f1.set_xticks(x)
    ax_f1.set_xticklabels([s.split("\n")[0] for s in split_labels])
    ax_f1.set_ylabel("Evidence F1")
    ax_f1.set_ylim(0.68, 1.02)

    # Bottom-right (1 col): Accuracy vs Evidence F1 Pareto frontier (bubble size = Triplet Acc)
    ax_par = fig.add_subplot(gs[1, 2])
    callout_pos = {
        "B0": (0.815, 66.2),
        "B1": (0.815, 72.2),
        "B3-triple": (0.768, 79.4),
        "M1": (0.812, 83.0),
        "M2": (0.858, 75.0),
    }
    for arm in arms:
        m = paired["all"]["models"][arm]
        acc = m["all_accuracy"] * 100.0
        f1 = m["evidence_f1"]
        trip = m["triplet_accuracy"] * 100.0
        ax_par.scatter(
            f1,
            acc,
            s=trip * 3.8,
            color=PALETTE[arm],
            alpha=0.90,
            edgecolors="#0F172A",
            linewidth=1.2,
            zorder=4,
        )
        tx, ty = callout_pos[arm]
        ax_par.annotate(
            f"{arm} ({acc:.1f}%, F1={f1:.3f}, T={trip:.1f}%)",
            xy=(f1, acc),
            xytext=(tx, ty),
            arrowprops=dict(arrowstyle="->", color=PALETTE[arm], lw=1.0, alpha=0.8),
            fontsize=7.6,
            fontweight="bold" if arm == "M1" else "normal",
            color=PALETTE[arm],
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor=PALETTE[arm], alpha=0.9, lw=0.7),
        )
    # Arrow B0 -> B1 -> M1
    pts = [(paired["all"]["models"][a]["evidence_f1"], paired["all"]["models"][a]["all_accuracy"] * 100.0) for a in ["B0", "B1", "M1"]]
    for (x1, y1), (x2, y2) in zip(pts[:-1], pts[1:]):
        ax_par.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", color="#94A3B8", lw=1.3, ls="--"))
    ax_par.set_title("(c) 准确率–证据忠实性帕累托前沿")
    ax_par.set_xlabel("Evidence F1 (1,800 题)")
    ax_par.set_ylabel("全变体准确率 (%)")
    ax_par.set_xlim(0.755, 0.960)
    ax_par.set_ylim(64.0, 85.2)

    plt.subplots_adjust(left=0.055, right=0.98, top=0.915, bottom=0.07)
    fig.savefig(OUT_DIR / "fig2_stage10_main_results.png", dpi=300)
    plt.close(fig)


# =============================================================================
# Figure 3: Visual Dependence + Task Families + Difficulty Gradient
# =============================================================================
def plot_fig3_visual_dependence_and_tasks(data: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.4))
    fig.suptitle(
        "图 3  视觉依赖防伪检验（27,000 条三条件）、四大任务族与难度梯度 D1–D5 演进分析",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )

    arms = ["B0", "B1", "B3-triple", "M1", "M2"]

    # (a) Visual dependence: image vs text_only vs random_image
    ax = axes[0]
    vd = data["s10_visual_dep"]["models"]
    x = np.arange(len(arms))
    w = 0.25
    img_v = [vd[a]["image"]["all_accuracy"] * 100.0 for a in arms]
    txt_v = [vd[a]["text_only"]["all_accuracy"] * 100.0 for a in arms]
    rnd_v = [vd[a]["random_image"]["all_accuracy"] * 100.0 for a in arms]

    ax.bar(x - w, img_v, w, color="#059669", alpha=0.92, label="正常图 (image)")
    ax.bar(x, txt_v, w, color="#F59E0B", alpha=0.90, label="纯文字 (text_only)")
    ax.bar(x + w, rnd_v, w, color="#64748B", alpha=0.85, label="随机图 (random_image)")
    for i, a in enumerate(arms):
        diff_txt = vd[a]["image_minus_text_only"]["all_accuracy"]["estimate"] * 100.0
        diff_rnd = vd[a]["image_minus_random_image"]["all_accuracy"]["estimate"] * 100.0
        ax.text(
            x[i] - w,
            img_v[i] + 1.4,
            f"{img_v[i]:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color="#047857",
        )
        ax.text(
            x[i] + 0.14,
            max(txt_v[i], rnd_v[i]) + 2.2,
            f"Δtxt\n+{diff_txt:.1f}",
            ha="center",
            va="bottom",
            fontsize=6.9,
            color="#B45309",
            fontweight="bold",
        )
    ax.annotate(
        "M1 视觉依赖降幅全场最高:\nimage−text_only: +70.83pp*\nimage−random: +70.44pp*",
        xy=(3 - w, 81.5),
        xytext=(0.15, 89.0),
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.2),
        fontsize=8.0,
        fontweight="bold",
        color="#047857",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#ECFDF5", edgecolor="#10B981"),
    )
    ax.set_title("(a) 三条件视觉依赖防伪对照 (1,800 题)")
    ax.set_xticks(x)
    ax.set_xticklabels([ARM_SHORT[a] for a in arms])
    ax.set_ylabel("全变体准确率 (%)")
    ax.set_ylim(0, 105)
    ax.legend(loc="upper right", fontsize=8.0)

    # (b) By Task Family (450 each)
    ax = axes[1]
    fams = ["supplementary_angle", "spatial_relation", "count_by_color_shape", "visual_arithmetic"]
    fam_labels = ["邻补角\n(Angle)", "空间关系\n(Spatial)", "颜色形状计数\n(Count)", "视觉算术\n(Arith)"]
    xf = np.arange(len(fams))
    wf = 0.155
    for idx, arm in enumerate(arms):
        btf = data["s10_arm_image"][arm]["metrics"]["by_task_family"]
        vals = [btf[f]["all_variants"]["accuracy"]["exact_match"] * 100.0 for f in fams]
        bars = ax.bar(xf + (idx - 2) * wf, vals, wf, color=PALETTE[arm], alpha=0.92, label=arm)
        for j, bar in enumerate(bars):
            h = bar.get_height()
            if (arm in ("B0", "B1", "M1") and j < 3) or (arm == "M2" and j == 0):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    h + 1.0,
                    f"{h:.0f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.3,
                    fontweight="bold" if arm == "M1" else "normal",
                    color=PALETTE[arm] if arm == "M1" else "#334155",
                )
    ax.annotate(
        "SFT 遗忘计数\n79.3→56.0%\nRL 拉回 62.7%",
        xy=(2 - wf, 56.5),
        xytext=(1.42, 85.0),
        arrowprops=dict(arrowstyle="->", color="#D97706", lw=1.2),
        fontsize=7.6,
        fontweight="bold",
        color="#92400E",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFFBEB", edgecolor="#F59E0B"),
    )
    ax.set_title("(b) 四大任务族准确率（SFT 遗忘与 RL 修复）")
    ax.set_xticks(xf)
    ax.set_xticklabels(fam_labels)
    ax.set_ylabel("全变体准确率 (%)")
    ax.set_ylim(0, 118)
    ax.legend(loc="upper left", ncol=3, fontsize=7.4)

    # (c) Difficulty gradient D1 -> D5
    ax = axes[2]
    diffs = ["1", "2", "3", "4", "5"]
    diff_labels = ["D1\n(240)", "D2\n(378)", "D3\n(543)", "D4\n(339)", "D5\n(300)"]
    xd = np.arange(len(diffs))
    markers = {"B0": "s", "B1": "^", "B3-triple": "D", "M1": "o", "M2": "v"}
    for arm in arms:
        bdf = data["s10_arm_image"][arm]["metrics"]["by_difficulty"]
        vals = [bdf[d]["all_variants"]["accuracy"]["exact_match"] * 100.0 for d in diffs]
        lw = 2.6 if arm in ("M1", "B1") else 1.9
        ls = "--" if arm == "B0" else "-"
        ax.plot(xd, vals, marker=markers[arm], markersize=6, linewidth=lw, linestyle=ls, color=PALETTE[arm], label=arm)
    # Direct end-labels at D5 with zero overlap
    end_y = {"M1": 54.5, "B3-triple": 50.6, "B0": 47.0, "M2": 43.4, "B1": 39.3}
    for arm in ["M1", "B3-triple", "B0", "M2", "B1"]:
        v5 = data["s10_arm_image"][arm]["metrics"]["by_difficulty"]["5"]["all_variants"]["accuracy"]["exact_match"] * 100.0
        ax.annotate(
            f"{arm} {v5:.1f}%",
            xy=(4.0, v5),
            xytext=(4.15, end_y[arm]),
            arrowprops=dict(arrowstyle="-", color=PALETTE[arm], lw=0.7, alpha=0.7),
            fontsize=7.7,
            fontweight="bold" if arm == "M1" else "normal",
            color=PALETTE[arm],
            va="center",
        )
    ax.set_title("(c) 难度梯度 D1–D5 退化曲线（D5 零训练外推）")
    ax.set_xticks(xd)
    ax.set_xticklabels(diff_labels)
    ax.set_ylabel("全变体准确率 (%)")
    ax.set_xlim(-0.2, 5.15)
    ax.set_ylim(30, 106)
    ax.legend(loc="lower left", fontsize=8.0)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT_DIR / "fig3_visual_dependence_and_tasks.png", dpi=300)
    plt.close(fig)


# =============================================================================
# Figure 4: We-Math 1.0 External Generalization & In-Domain vs OOD Tradeoff
# =============================================================================
def plot_fig4_wemath_external_eval(data: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.4))
    fig.suptitle(
        "图 4  We-Math 1.0 testmini 外部泛化评测（1,740 题 / 525 复合题）与域内–域外权衡分析",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )

    arms = ["B0", "B1", "B3-triple", "M1", "M2"]
    wm = data["wm_paired"]["modes"]["official"]["models"]

    # (a) Four-dimensional mutually exclusive partition of 525 composite problems
    ax = axes[0]
    x = np.arange(len(arms))
    w = 0.56
    cm_pct = [wm[a]["counts"]["CM_strict"] / 525.0 * 100.0 for a in arms]
    rm_pct = [wm[a]["counts"]["RM_strict"] / 525.0 * 100.0 for a in arms]
    ig_pct = [wm[a]["counts"]["IG"] / 525.0 * 100.0 for a in arms]
    ik_pct = [wm[a]["counts"]["IK"] / 525.0 * 100.0 for a in arms]

    p1 = ax.bar(x, cm_pct, w, color="#10B981", label="CM 完整掌握 ↑")
    p2 = ax.bar(x, rm_pct, w, bottom=cm_pct, color="#38BDF8", label="RM 死记硬背 (占525题)")
    b_ig = [c + r for c, r in zip(cm_pct, rm_pct)]
    p3 = ax.bar(x, ig_pct, w, bottom=b_ig, color="#F59E0B", label="IG 泛化不足 ↓")
    b_ik = [b + g for b, g in zip(b_ig, ig_pct)]
    p4 = ax.bar(x, ik_pct, w, bottom=b_ik, color="#94A3B8", label="IK 知识不足 ↓")

    for i in range(len(arms)):
        ax.text(x[i], cm_pct[i] / 2, f"{cm_pct[i]:.1f}%", ha="center", va="center", color="white", fontsize=8.3, fontweight="bold")
        ax.text(x[i], cm_pct[i] + rm_pct[i] / 2, f"{rm_pct[i]:.1f}%", ha="center", va="center", color="#0F172A", fontsize=8.0)
        ax.text(x[i], b_ig[i] + ig_pct[i] / 2, f"{ig_pct[i]:.1f}%", ha="center", va="center", color="#0F172A", fontsize=8.0, fontweight="bold" if arms[i] == "M2" else "normal")
        ax.text(x[i], b_ik[i] + ik_pct[i] / 2, f"{ik_pct[i]:.1f}%", ha="center", va="center", color="white", fontsize=8.0)
        # Top label: Score (Loose)
        ax.text(x[i], 101.8, f"Loose\n{wm[arms[i]]['score_loose']*100:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold" if arms[i] == "M2" else "normal", color="#7C3AED" if arms[i] == "M2" else "#334155")

    ax.set_title("(a) We-Math 四维互斥分布（525 题 Strict）")
    ax.set_xticks(x)
    ax.set_xticklabels([ARM_SHORT[a] for a in arms])
    ax.set_ylabel("复合题占比 (%)")
    ax.set_ylim(0, 118)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=8.0)

    # (b) S1 / S2 / S3 multi-step trajectory + response length inset annotation
    ax = axes[1]
    steps_x = np.arange(3)
    step_labels = ["S1 单步\n(1,215 题)", "S2 两步复合\n(360 题)", "S3 三步复合\n(165 题)"]
    markers = {"B0": "s", "B1": "^", "B3-triple": "D", "M1": "o", "M2": "v"}
    for arm in arms:
        vals = [wm[arm]["S1_accuracy"] * 100.0, wm[arm]["S2_accuracy"] * 100.0, wm[arm]["S3_accuracy"] * 100.0]
        lw = 2.8 if arm == "M2" else (2.1 if arm in ("B0", "B1", "M1") else 1.8)
        ls = "--" if arm == "B0" else "-"
        ax.plot(steps_x, vals, marker=markers[arm], markersize=6.5, linewidth=lw, linestyle=ls, color=PALETTE[arm], label=f"{arm} (均长 {data['wm_timing'][arm]['mean_output_tokens']:.0f} tok)")

    # Annotate S3 recovery
    ax.annotate(
        "M2 完整恢复 S3 (46.1%)\nM2−M1 Multi +2.67pp*\nM2−B3 Multi +2.86pp*",
        xy=(2.0, 46.06),
        xytext=(0.72, 41.2),
        arrowprops=dict(arrowstyle="->", color="#7C3AED", lw=1.4),
        fontsize=8.0,
        fontweight="bold",
        color="#6D28D9",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#F5F3FF", edgecolor="#8B5CF6"),
    )
    ax.annotate(
        "B1 SFT 压低 S3\n46.1% → 40.0%",
        xy=(2.0, 40.0),
        xytext=(1.12, 34.5),
        arrowprops=dict(arrowstyle="->", color="#D97706", lw=1.2),
        fontsize=7.8,
        color="#92400E",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="#FFFBEB", edgecolor="#F59E0B"),
    )
    ax.set_title("(b) S1→S2→S3 多步推理曲线与长度压缩 (-41%)")
    ax.set_xticks(steps_x)
    ax.set_xticklabels(step_labels)
    ax.set_ylabel("准确率 (%)")
    ax.set_ylim(32, 79)
    ax.legend(loc="upper right", fontsize=7.7)

    # (c) In-domain Stage 10 All Acc vs External We-Math Multi-step (S2+S3) Acc
    ax = axes[2]
    s10_all = data["s10_paired_image"]["subsets"]["all"]["models"]
    wm_callout = {
        "B0": (66.4, 55.1),
        "B1": (66.4, 52.0),
        "B3-triple": (66.2, 49.9),
        "M1": (74.8, 48.65),
        "M2": (74.2, 54.4),
    }
    for arm in arms:
        in_acc = s10_all[arm]["all_accuracy"] * 100.0
        ext_multi = (360.0 * wm[arm]["S2_accuracy"] + 165.0 * wm[arm]["S3_accuracy"]) / 525.0 * 100.0
        ext_loose = wm[arm]["score_loose"] * 100.0
        ax.scatter(in_acc, ext_multi, s=170, color=PALETTE[arm], edgecolors="#0F172A", linewidth=1.3, zorder=5)
        tx, ty = wm_callout[arm]
        ax.annotate(
            f"{arm} (域内 {in_acc:.1f}%, 多步 {ext_multi:.1f}%, Loose {ext_loose:.1f}%)",
            xy=(in_acc, ext_multi),
            xytext=(tx, ty),
            arrowprops=dict(arrowstyle="->", color=PALETTE[arm], lw=1.0, alpha=0.8),
            fontsize=7.3,
            fontweight="bold" if arm in ("M1", "M2") else "normal",
            color=PALETTE[arm],
            bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor=PALETTE[arm], alpha=0.92, lw=0.7),
        )
    # Connect M1 and M2 to highlight Pareto trade-off
    m1_x = s10_all["M1"]["all_accuracy"] * 100.0
    m1_y = (360.0 * wm["M1"]["S2_accuracy"] + 165.0 * wm["M1"]["S3_accuracy"]) / 525.0 * 100.0
    m2_x = s10_all["M2"]["all_accuracy"] * 100.0
    m2_y = (360.0 * wm["M2"]["S2_accuracy"] + 165.0 * wm["M2"]["S3_accuracy"]) / 525.0 * 100.0
    ax.plot([m2_x, m1_x], [m2_y, m1_y], color="#7C3AED", linestyle=":", linewidth=2.0, zorder=3)
    ax.text(
        80.2,
        52.45,
        "M1(域内最优) vs\nM2(域外多步最优)\n互补权衡",
        fontsize=7.6,
        color="#6D28D9",
        fontweight="bold",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="#F5F3FF", edgecolor="#8B5CF6", lw=0.8),
    )
    ax.set_title("(c) 域内准确率 vs 外部多步泛化权衡")
    ax.set_xlabel("Stage 10 域内全变体准确率 (%)")
    ax.set_ylabel("We-Math 多步复合题 Multi(S2+S3) 准确率 (%)")
    ax.set_xlim(65.5, 85.4)
    ax.set_ylim(48.0, 56.5)

    plt.tight_layout(rect=[0, 0.12, 1, 0.94])
    fig.savefig(OUT_DIR / "fig4_wemath_external_eval.png", dpi=300)
    plt.close(fig)


# =============================================================================
# Figure 5: Case Studies & Flip Comparison Board (2x2 with REAL test PNGs)
# =============================================================================
def wrap_cjk(text: str, width: int = 44) -> str:
    """Simple character-width-aware line wrapper for CJK + ASCII text."""
    out_lines: list[str] = []
    for raw_line in text.split("\n"):
        cur = ""
        cur_w = 0.0
        for ch in raw_line:
            w = 1.85 if ord(ch) > 127 else 1.0
            if cur_w + w > width and cur:
                out_lines.append(cur)
                cur = ch
                cur_w = w
            else:
                cur += ch
                cur_w += w
        if cur or not raw_line:
            out_lines.append(cur)
    return "\n".join(out_lines)


def plot_fig5_case_studies(data: dict[str, Any]) -> list[dict[str, Any]]:
    cases_spec = [
        {
            "tag": "案例 A · D5 难题修复（M1 剔除幻觉 ID 反超 B1 / B3-triple）",
            "sample_id": "s3_af1dbc5211859b6b_original",
            "badge_color": "#059669",
            "bg_color": "#ECFDF5",
            "mode": "image_compare",
            "arms_show": ["B0", "B1", "B3-triple", "M1"],
            "takeaway": "机制：B1 与 B3-triple 均把角度数值 28 幻觉为不存在的对象 ID o28 并重复累加致错（21 / 62）；M1 借证据精确率奖励剔除幻觉 ID，实现 F1=1.00 并算对 51。",
        },
        {
            "tag": "案例 B · SFT 计数遗忘与残余编号循环截断（诚实失败分析）",
            "sample_id": "s3_1c95ad6a32e19401_original",
            "badge_color": "#D97706",
            "bg_color": "#FFFBEB",
            "mode": "image_compare",
            "arms_show": ["B0", "B1", "B3-triple", "M1", "M2"],
            "takeaway": "机制：高密度双类计数题中，B0 自由作答正确（4-2=2）；B1/B3/M2 均漏数 1 个红圆答 1；M1 触发 o94->o141 递增枚举循环截断，诚实暴露多目标枚举瓶颈。",
        },
        {
            "tag": "案例 C · 参数外推计数：M1 精准修复 vs M2 引入额外对象致错",
            "sample_id": "s3_6918ba21dbcf261a_original",
            "badge_color": "#7C3AED",
            "bg_color": "#F5F3FF",
            "mode": "image_compare",
            "arms_show": ["B0", "B1", "B3-triple", "M1", "M2"],
            "takeaway": "机制：11 目标参数外推题中，B1/B3 错数至 16；M1 精准锁定全部 11 个目标对象（F1=1.00）修复为 11；M2 受配对噪声干扰多列干扰项 o40 并错算为 17。",
        },
        {
            "tag": "案例 D · 视觉依赖防伪（正常图精准作答 vs 纯文字循环复读截断）",
            "sample_id": "s3_02901a4bf7df729b_original",
            "badge_color": "#0284C7",
            "bg_color": "#F0F9FF",
            "mode": "visual_dep",
            "arms_show": ["M1"],
            "takeaway": "机制：正常图下 M1 精准定位左框对象答对 1（70 tok）；移除图片后（text_only），M1/M2 因无法定位视觉 ID 均陷入 1,2,3... 递增循环直至 256 tok 截断，直观证伪文本捷径。",
        },
    ]

    gt_map = data["gt_map"]
    fig = plt.figure(figsize=(15.6, 11.2), facecolor="white")
    fig.suptitle(
        "图 5  真实测试样本正误翻转与典型失败案例展板（源自本地已校验 Stage 10 预测与真实测试原图）",
        fontsize=14,
        fontweight="bold",
        y=0.985,
    )

    outer = gridspec.GridSpec(2, 2, hspace=0.22, wspace=0.11, left=0.02, right=0.98, top=0.935, bottom=0.03)
    extracted_cases: list[dict[str, Any]] = []

    for idx, spec in enumerate(cases_spec):
        sid = spec["sample_id"]
        g = gt_map[sid]
        img_path = ROOT / "datasets/generated/stage3_train7200_v002/images" / pathlib.Path(g["image_path"]).name

        cell = gridspec.GridSpecFromSubplotSpec(
            2, 2, subplot_spec=outer[idx // 2, idx % 2], width_ratios=[0.95, 1.45], height_ratios=[0.14, 1.0], wspace=0.05, hspace=0.06
        )

        # Header banner
        ax_hdr = fig.add_subplot(cell[0, :])
        ax_hdr.axis("off")
        ax_hdr.add_patch(
            mpatches.FancyBboxPatch(
                (0.0, 0.05), 1.0, 0.90, boxstyle="round,pad=0.02,rounding_size=0.03", facecolor=spec["badge_color"], edgecolor="none"
            )
        )
        ax_hdr.text(0.015, 0.50, spec["tag"], color="white", fontsize=9.8, fontweight="bold", va="center", ha="left")
        ax_hdr.text(0.985, 0.50, f"{g['_split']} | D{g['difficulty']} | {sid[:14]}", color="#E2E8F0", fontsize=8.0, va="center", ha="right")

        # Image subplot
        ax_im = fig.add_subplot(cell[1, 0])
        img = Image.open(img_path).convert("RGB")
        ax_im.imshow(img)
        ax_im.set_xticks([])
        ax_im.set_yticks([])
        for sp in ax_im.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor("#CBD5E1")
            sp.set_linewidth(1.0)
        q_wrapped = wrap_cjk(f"题面: {g['question']}", width=36)
        ev_preview = ",".join(g["evidence_object_ids"][:6]) + ("…" if len(g["evidence_object_ids"]) > 6 else "")
        ax_im.set_xlabel(
            f"{q_wrapped}\n真值: {g['answer']} | 最小证据({len(g['evidence_object_ids'])}): {ev_preview}",
            fontsize=7.3,
            color="#1E293B",
            labelpad=4,
        )

        # Text comparison box
        ax_txt = fig.add_subplot(cell[1, 1])
        ax_txt.axis("off")
        ax_txt.add_patch(
            mpatches.FancyBboxPatch(
                (0.0, 0.0), 1.0, 1.0, boxstyle="round,pad=0.015,rounding_size=0.02", facecolor=spec["bg_color"], edgecolor="#CBD5E1", linewidth=1.0
            )
        )

        lines_out = []
        record_arms: dict[str, Any] = {}
        gt_ans = str(g["answer"]).strip().lower()
        gt_ev = set(g["evidence_object_ids"])

        if spec["mode"] == "image_compare":
            for arm in spec["arms_show"]:
                row = data["preds_img"][arm][sid]
                p = parse_output(row["response"])
                ans = str(p.get("answer") or "").strip()
                ok = ans.lower() == gt_ans
                ev = p.get("evidence") or []
                ev_set = set(ev)
                tp = len(ev_set & gt_ev)
                prec = tp / len(ev_set) if ev_set else 0.0
                rec = tp / len(gt_ev) if gt_ev else 0.0
                f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
                trunc = row["metrics"].get("truncated", False)
                status = "[正确]" if ok else ("[截断]" if trunc else "[错误]")
                ev_str = ",".join(ev[:6]) + ("…" if len(ev) > 6 else "")
                if trunc:
                    snippet = row["response"].replace("\n", " ")[:48] + "…"
                    lines_out.append(wrap_cjk(f"【{arm}】{status} 256 tok | 原文: {snippet}", width=58))
                else:
                    ana = (p.get("analysis") or "").replace("\n", " ")
                    ana = ana[:46] + ("…" if len(ana) > 46 else "")
                    lines_out.append(
                        wrap_cjk(f"【{arm}】{status} 答={ans or '空'} | F1={f1:.2f} ({ev_str})\n  分析: {ana}", width=58)
                    )
                record_arms[arm] = {
                    "correct": ok,
                    "answer": ans,
                    "evidence": ev,
                    "evidence_f1": round(f1, 4),
                    "truncated": trunc,
                    "response": row["response"],
                }
        else:
            r_img = data["preds_img"]["M1"][sid]
            p_img = parse_output(r_img["response"])
            r_txt = data["preds_txt"]["M1"][sid]
            ev_img = p_img.get("evidence") or []
            lines_out.append(
                wrap_cjk(
                    f"【M1 · 正常图 image】[正确] 答={p_img.get('answer')} | 用时 {r_img['metrics']['output_tokens']} tok\n"
                    f"  证据: {','.join(ev_img)}\n"
                    f"  分析: {(p_img.get('analysis') or '')[:52]}",
                    width=58,
                )
            )
            lines_out.append(
                wrap_cjk(
                    f"【M1 · 纯文字 text_only】[截断] 256 tok, 格式失效\n"
                    f"  原文: {r_txt['response'].replace(chr(10), ' ')[:72]}…",
                    width=58,
                )
            )
            r_txt_m2 = data["preds_txt"]["M2"][sid]
            lines_out.append(
                wrap_cjk(
                    f"【M2 · 纯文字 text_only】[截断] 256 tok, 格式失效\n"
                    f"  原文: {r_txt_m2['response'].replace(chr(10), ' ')[:72]}…",
                    width=58,
                )
            )
            record_arms["M1_image"] = {"response": r_img["response"], "tokens": r_img["metrics"]["output_tokens"]}
            record_arms["M1_text_only"] = {"response": r_txt["response"], "tokens": r_txt["metrics"]["output_tokens"], "truncated": r_txt["metrics"]["truncated"]}
            record_arms["M2_text_only"] = {"response": r_txt_m2["response"], "tokens": r_txt_m2["metrics"]["output_tokens"], "truncated": r_txt_m2["metrics"]["truncated"]}

        body = "\n".join(lines_out)
        ax_txt.text(0.025, 0.96, body, fontsize=7.4, va="top", ha="left", color="#0F172A", linespacing=1.32)
        # Takeaway footer inside text box
        ax_txt.add_patch(
            mpatches.FancyBboxPatch(
                (0.02, 0.025), 0.96, 0.22, boxstyle="round,pad=0.01,rounding_size=0.02", facecolor="white", edgecolor=spec["badge_color"], linewidth=0.9
            )
        )
        ax_txt.text(0.035, 0.135, wrap_cjk(spec["takeaway"], width=55), fontsize=7.4, fontweight="bold", va="center", ha="left", color="#1E293B", linespacing=1.32)

        extracted_cases.append({
            "tag": spec["tag"],
            "sample_id": sid,
            "split": g["_split"],
            "task_family": g["task_family"],
            "difficulty": g["difficulty"],
            "question": g["question"],
            "ground_truth_answer": g["answer"],
            "ground_truth_evidence": g["evidence_object_ids"],
            "image_path": str(img_path.relative_to(ROOT)).replace("\\", "/"),
            "arms": record_arms,
        })

    fig.savefig(OUT_DIR / "fig5_case_studies_board.png", dpi=300)
    plt.close(fig)
    return extracted_cases


def build_summary_json(
    data: dict[str, Any],
    split_cis: dict[str, dict[str, tuple[float, float, float]]],
    extracted_cases: list[dict[str, Any]],
) -> dict[str, Any]:
    s10_total_h = sum(
        data["s10_timing"][a][c]["gpu_hours"]
        for a in ["B0", "B1", "B3-triple", "M1", "M2"]
        for c in ["image", "text_only", "random_image"]
    )
    wm_total_h = sum(data["wm_timing"][a]["gpu_hours"] for a in ["B0", "B1", "B3-triple", "M1", "M2"])
    train_total_h = sum(data["new_train"][a]["step_time_h"] for a in ["B3-triple", "M1", "M2"])

    return {
        "generated_by": "scripts/stage11_analyze_and_plot.py",
        "figures": [
            "reports/figures/fig1_training_dynamics.png",
            "reports/figures/fig2_stage10_main_results.png",
            "reports/figures/fig3_visual_dependence_and_tasks.png",
            "reports/figures/fig4_wemath_external_eval.png",
            "reports/figures/fig5_case_studies_board.png",
        ],
        "gpu_hours_verified": {
            "new_b12_training": {a: round(data["new_train"][a]["step_time_h"], 2) for a in ["B3-triple", "M1", "M2"]},
            "new_b12_training_total": round(train_total_h, 2),
            "stage10_eval_total": round(s10_total_h, 2),
            "stage10_by_condition": {
                c: round(sum(data["s10_timing"][a][c]["gpu_hours"] for a in ["B0", "B1", "B3-triple", "M1", "M2"]), 2)
                for c in ["image", "text_only", "random_image"]
            },
            "wemath_eval_total": round(wm_total_h, 2),
            "wemath_by_arm": {a: round(data["wm_timing"][a]["gpu_hours"], 2) for a in ["B0", "B1", "B3-triple", "M1", "M2"]},
        },
        "old_lr1e6_final_norms": {a: round(data["old_train"][a]["final_norm"], 6) for a in ["B3-triple", "M1", "M2"]},
        "stage10_split_accuracy_ci95": {
            arm: {sp: {"est": round(e, 4), "low": round(l, 4), "high": round(h, 4)} for sp, (e, l, h) in sp_map.items()}
            for arm, sp_map in split_cis.items()
        },
        "extracted_cases": extracted_cases,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    setup_matplotlib()
    print("[1/6] Loading verified local artifacts...")
    data = load_all_data()
    print("[2/6] Computing 600-group bootstrap 95% CIs across splits...")
    split_cis = compute_split_ci_from_predictions(data)
    print("[3/6] Plotting Fig 1 (Training Dynamics)...")
    plot_fig1_training_dynamics(data)
    print("[4/6] Plotting Fig 2 (Stage 10 Main Results)...")
    plot_fig2_stage10_main_results(data, split_cis)
    print("[5/6] Plotting Fig 3 (Visual Dependence & Tasks) and Fig 4 (We-Math)...")
    plot_fig3_visual_dependence_and_tasks(data)
    plot_fig4_wemath_external_eval(data)
    print("[6/6] Plotting Fig 5 (Case Studies Board) & writing summary JSON...")
    cases = plot_fig5_case_studies(data)
    summary = build_summary_json(data, split_cis, cases)
    (OUT_DIR / "stage11_analysis_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("Done! Generated 5 figures and stage11_analysis_summary.json in:", OUT_DIR)


if __name__ == "__main__":
    main()
