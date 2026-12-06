#!/usr/bin/env python3
"""
Step 6: Publication-Quality Vector Figure Generator (`matplotlib` -> PDF).
Generates Figures 3, 4, and 5 in both English (`figures/*.pdf`) and Chinese
(`figures/*_cn.pdf`) strictly from real experimental JSON outputs—zero AI image
generation, 100% deterministic scientific plotting.
"""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TABLE_DIR = PROJECT_ROOT / "04_Experimental_Outputs" / "summary_tables"
FIG_DIR = PROJECT_ROOT / "05_Manuscript_MDPI_Applied_Sciences" / "figures"

# Colorblind-safe academic palette (Okabe-Ito inspired)
PALETTE = {
    "CARE_RAG": "#0055A4",
    "B5_Cross": "#D55E00",
    "B9_Window": "#7E57C2",
    "B10_Graph": "#26A69A",
    "Classic_MMR": "#009E73",
    "FixedSent": "#CC79A7",
    "LLMLingua2": "#E69F00",
    "FullTopK": "#565656",
}


def configure_fonts(lang: str = "en") -> None:
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42
    plt.rcParams["axes.linewidth"] = 0.9
    plt.rcParams["grid.alpha"] = 0.28
    plt.rcParams["grid.linestyle"] = "--"
    if lang == "cn":
        plt.rcParams["font.sans-serif"] = [
            "PingFang SC",
            "Hiragino Sans GB",
            "Heiti TC",
            "STHeiti",
            "Arial Unicode MS",
            "DejaVu Sans",
        ]
        plt.rcParams["axes.unicode_minus"] = False
    else:
        plt.rcParams["font.family"] = "sans-serif"
        plt.rcParams["font.sans-serif"] = ["Helvetica", "Arial", "DejaVu Sans"]


def plot_figure3_pareto(lang: str = "en") -> None:
    configure_fonts(lang)
    pareto = json.loads((TABLE_DIR / "figure3_pareto_curves.json").read_text(encoding="utf-8"))
    t1 = json.loads((TABLE_DIR / "table1_main_comparison.json").read_text(encoding="utf-8"))

    ds_info = [
        ("hotpotqa", "HotpotQA (2-Hop)", "HotpotQA（双跳推理）"),
        ("2wikimultihopqa", "2WikiMultiHopQA", "2WikiMultiHopQA（结构多跳）"),
        ("musique", "MuSiQue (2-4 Hop)", "MuSiQue（2–4跳连通推理）"),
        ("triviaqa", "TriviaQA (Single-Hop)", "TriviaQA（单跳百科事实）"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.3), dpi=300)
    axes = axes.flatten()
    budgets = ["130", "220", "340", "480", "680"]

    for ax, (ds_key, title_en, title_cn) in zip(axes, ds_info):
        for m_key, color, marker, lbl_en, lbl_cn in [
            ("CARE_RAG", PALETTE["CARE_RAG"], "o", "CARE-RAG (Ours)", "CARE-RAG（本文方法）"),
            ("Classic_MMR", PALETTE["Classic_MMR"], "s", "Classic MMR", "经典 MMR 句选择"),
            ("FixedSent_TopK", PALETTE["FixedSent"], "^", "Unanchored Sent Top-k", "无锚定静态句筛选"),
        ]:
            xs = [pareto[m_key][b][ds_key]["tokens"] for b in budgets]
            ys = [pareto[m_key][b][ds_key]["f1"] for b in budgets]
            ax.plot(
                xs,
                ys,
                marker=marker,
                color=color,
                linewidth=2.1,
                markersize=6.0,
                label=lbl_en if lang == "en" else lbl_cn,
            )

        ref_points = [
            ("B2_FullTopK", PALETTE["FullTopK"], "D", "Full Top-K RAG", "全量拼接 Top-K"),
            ("B5_Cross_Chunk4", PALETTE["B5_Cross"], "P", "BGE-Rerank Chunk-4", "BGE 段落重排 Top-4"),
            ("B7_LLMLingua2", PALETTE["LLMLingua2"], "X", "LLMLingua-2", "LLMLingua-2 词元压缩"),
            ("B9_WindowPruner", PALETTE["B9_Window"], "*", "Window Pruner (B9)", "滑动窗口剪枝 (B9)"),
            ("B10_EntityGraphTopK", PALETTE["B10_Graph"], "v", "Entity-Graph Top-k (B10)", "局部实体图选择 (B10)"),
        ]
        for t1_key, color, mk, lbl_en, lbl_cn in ref_points:
            if t1_key not in t1:
                continue
            d_pt = t1[t1_key]["datasets"][ds_key]
            ax.scatter(
                [d_pt["avg_context_tokens"]],
                [d_pt["f1"]],
                color=color,
                marker=mk,
                s=72 if mk != "*" else 95,
                zorder=5,
                label=lbl_en if lang == "en" else lbl_cn,
            )

        ax.set_title(title_en if lang == "en" else title_cn, fontsize=11, fontweight="bold")
        ax.set_xlabel(
            "Average Context Length (Tokens)" if lang == "en" else "平均输入上下文词元数 (Tokens)",
            fontsize=9.5,
        )
        ax.set_ylabel("Answer Token F1 (%)" if lang == "en" else "问答准确率 F1 (%)", fontsize=9.5)
        ax.grid(True)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=4,
        frameon=True,
        fontsize=8.6,
        bbox_to_anchor=(0.5, 1.02),
    )
    plt.tight_layout(rect=[0, 0, 1, 0.91])
    suffix = "_cn" if lang == "cn" else ""
    fig.savefig(FIG_DIR / f"fig3_pareto_frontier{suffix}.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_figure4_noise_and_hops(lang: str = "en") -> None:
    configure_fonts(lang)
    stress = json.loads((TABLE_DIR / "table4_noise_stress_test.json").read_text(encoding="utf-8"))
    hops = json.loads((TABLE_DIR / "hop_depth_breakdown.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.15), dpi=300)

    pools = ["6", "10", "15", "20"]
    x_num = [int(p) for p in pools]
    for m_key, col, mk, l_en, l_cn in [
        ("CARE_RAG", PALETTE["CARE_RAG"], "o", "CARE-RAG (Ours)", "CARE-RAG（本文方法）"),
        ("Cross_Chunk_Top4", PALETTE["B5_Cross"], "s", "BGE-Rerank Chunk-4", "BGE 段落重排 Top-4"),
        ("Full_Pool_RAG", PALETTE["FullTopK"], "D", "Uncompressed Full Pool", "未压缩全量拼接"),
    ]:
        ys = [stress[p][m_key]["f1"] for p in pools]
        ax1.plot(
            x_num,
            ys,
            marker=mk,
            color=col,
            linewidth=2.2,
            markersize=6.5,
            label=l_en if lang == "en" else l_cn,
        )

    ax1.set_xticks(x_num)
    ax1.set_xlabel(
        "Retrieved Candidate Passages K (Increasing Distractors)"
        if lang == "en"
        else "候选段落池规模 K（干扰噪声递增）",
        fontsize=9.5,
    )
    ax1.set_ylabel("MuSiQue Multi-Hop F1 (%)" if lang == "en" else "MuSiQue 多跳 F1 (%)", fontsize=9.5)
    ax1.set_title(
        "(a) Robustness Under Distractor Scaling"
        if lang == "en"
        else "(a) 干扰段落扩容下的抗噪鲁棒性曲线",
        fontsize=10.5,
        fontweight="bold",
    )
    ax1.legend(fontsize=8.6, frameon=True)
    ax1.grid(True)

    hop_keys = ["1_hop", "2_hop", "3_hop", "4_hop"]
    hop_labels = (
        ["1-Hop", "2-Hop", "3-Hop", "4-Hop"]
        if lang == "en"
        else ["单跳 (1-Hop)", "双跳 (2-Hop)", "三跳 (3-Hop)", "四跳 (4-Hop)"]
    )
    bar_methods = [
        ("B2_FullTopK", PALETTE["FullTopK"], "Full Top-K", "全量 Top-K"),
        ("B5_Cross_Chunk4", PALETTE["B5_Cross"], "Cross Chunk-4", "段落重排 Top-4"),
        ("B9_WindowPruner", PALETTE["B9_Window"], "Window Pruner", "窗口剪枝 (B9)"),
        ("B10_EntityGraphTopK", PALETTE["B10_Graph"], "Entity-Graph", "实体图 (B10)"),
        ("CARE_RAG", PALETTE["CARE_RAG"], "CARE-RAG", "CARE-RAG"),
    ]

    x = np.arange(len(hop_keys))
    width = 0.155
    for idx_m, (mk_name, col, l_en, l_cn) in enumerate(bar_methods):
        if mk_name not in hops:
            continue
        vals = [hops[mk_name][hk]["mean_f1"] for hk in hop_keys]
        offset = (idx_m - 2.0) * width
        ax2.bar(
            x + offset,
            vals,
            width=width,
            color=col,
            edgecolor="white",
            linewidth=0.5,
            label=l_en if lang == "en" else l_cn,
        )

    ax2.set_xticks(x)
    ax2.set_xticklabels(hop_labels, fontsize=9.2)
    ax2.set_ylabel("Mean Answer F1 (%)" if lang == "en" else "平均问答准确率 F1 (%)", fontsize=9.5)
    ax2.set_title(
        "(b) Accuracy Breakdown by Reasoning Hop Depth"
        if lang == "en"
        else "(b) 不同推理跳数下的准确率分层对比",
        fontsize=10.5,
        fontweight="bold",
    )
    ax2.legend(fontsize=8.0, frameon=True)
    ax2.grid(True, axis="y")

    plt.tight_layout()
    suffix = "_cn" if lang == "cn" else ""
    fig.savefig(FIG_DIR / f"fig4_noise_and_hops{suffix}.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_figure5_sensitivity_and_cross_slm(lang: str = "en") -> None:
    configure_fonts(lang)
    sens = json.loads((TABLE_DIR / "figure5_sensitivity_grid.json").read_text(encoding="utf-8"))
    t3 = json.loads((TABLE_DIR / "table3_cross_slm_generalization.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.9, 4.2), dpi=300)

    w_vals = sens["w_cross_values"]
    l_vals = sens["lambda_red_values"]
    mat = np.array([[cell["f1"] for cell in row] for row in sens["grid"]])

    im = ax1.imshow(mat, cmap="YlGnBu", aspect="auto", origin="lower")
    ax1.set_xticks(range(len(l_vals)))
    ax1.set_xticklabels([f"{v:.2f}" for v in l_vals], fontsize=8.8)
    ax1.set_yticks(range(len(w_vals)))
    ax1.set_yticklabels([f"{v:.2f}" for v in w_vals], fontsize=8.8)
    ax1.set_xlabel(
        r"Submodular Redundancy Weight $\lambda_{\mathrm{red}}$"
        if lang == "en"
        else r"子模冗余惩罚权重 $\lambda_{\mathrm{red}}$",
        fontsize=9.5,
    )
    ax1.set_ylabel(
        r"Cross-Encoder Calibration Weight $\omega_1$"
        if lang == "en"
        else r"交叉编码校准权重 $\omega_1$",
        fontsize=9.5,
    )
    ax1.set_title(
        r"(a) Sensitivity over $(\omega_1, \lambda_{\mathrm{red}})$"
        if lang == "en"
        else r"(a) 超参数 $(\omega_1, \lambda_{\mathrm{red}})$ 敏感性热力图",
        fontsize=10.5,
        fontweight="bold",
    )

    mid_val = 0.5 * (np.max(mat) + np.min(mat))
    for i in range(len(w_vals)):
        for j in range(len(l_vals)):
            txt_col = "white" if mat[i, j] > mid_val else "#1a1a1a"
            ax1.text(j, i, f"{mat[i, j]:.1f}", ha="center", va="center", color=txt_col, fontsize=8.5, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
    cbar.set_label("Multi-Hop F1 (%)", fontsize=8.8)

    slm_keys = [
        ("Qwen2.5-1.5B-Instruct-4bit", "Qwen2.5-1.5B"),
        ("Qwen2.5-3B-Instruct-4bit", "Qwen2.5-3B"),
        ("Llama-3.2-3B-Instruct-4bit", "Llama-3.2-3B"),
        ("Qwen2.5-7B-Instruct-4bit", "Qwen2.5-7B"),
    ]
    x = np.arange(len(slm_keys))
    w = 0.20
    slm_methods = [
        ("Full_TopK", PALETTE["FullTopK"], "Full Top-K", "全量 Top-K"),
        ("Cross_Chunk_Top4", PALETTE["B5_Cross"], "Cross Chunk-4", "段落 Top-4"),
        ("Window_Pruner", PALETTE["B9_Window"], "Window Pruner", "窗口剪枝 (B9)"),
        ("CARE_RAG", PALETTE["CARE_RAG"], "CARE-RAG (Ours)", "CARE-RAG（本文）"),
    ]
    for idx_m, (m_k, col, l_en, l_cn) in enumerate(slm_methods):
        vals = [t3[sk][m_k]["macro_f1"] for sk, _ in slm_keys]
        ax2.bar(x + (idx_m - 1.5) * w, vals, width=w, color=col, label=l_en if lang == "en" else l_cn)

    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in slm_keys], fontsize=8.8, rotation=10)
    ax2.set_ylabel("Macro-Average F1 (%)" if lang == "en" else "四基准宏平均 F1 (%)", fontsize=9.5)
    ax2.set_title(
        "(b) Cross-SLM Plug-and-Play Generalization"
        if lang == "en"
        else "(b) 四种端侧小语言模型即插即用泛化性能",
        fontsize=10.5,
        fontweight="bold",
    )
    ax2.legend(fontsize=8.1, frameon=True)
    ax2.grid(True, axis="y")

    plt.tight_layout()
    suffix = "_cn" if lang == "cn" else ""
    fig.savefig(FIG_DIR / f"fig5_sensitivity_and_slm{suffix}.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for lang in ("en", "cn"):
        plot_figure3_pareto(lang)
        plot_figure4_noise_and_hops(lang)
        plot_figure5_sensitivity_and_cross_slm(lang)
    print(f"Successfully exported all vector PDF figures (EN + CN) to {FIG_DIR}")


if __name__ == "__main__":
    main()
