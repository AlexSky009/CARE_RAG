#!/usr/bin/env python3
"""
Step 7: Zero-Transcription-Error LaTeX Table & Authentic TikZ Case-Study Generator.

Reads raw JSON/JSONL outputs from `04_Experimental_Outputs/` and programmatically
emits:
  - English & Chinese MDPI `booktabs` tables (`tables_en/table1..table6.tex`, `tables_cn/table1..table6.tex`)
  - Authentic TikZ qualitative case-study diagram (`figures/fig6_case_study.tex` & `_cn.tex`)
    grounded in an actual held-out multi-hop query from `Test-1600`.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TABLE_DIR = PROJECT_ROOT / "04_Experimental_Outputs" / "summary_tables"
PRED_DIR = PROJECT_ROOT / "04_Experimental_Outputs" / "raw_predictions"
MS_DIR = PROJECT_ROOT / "05_Manuscript_MDPI_Applied_Sciences"


def tex_esc(s: str) -> str:
    s = (s or "").replace("\\", r"\textbackslash{}")
    for ch, rep in [
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("{", r"\{"),
        ("}", r"\}"),
        ("~", r"\textasciitilde{}"),
        ("^", r"\textasciicircum{}"),
    ]:
        s = s.replace(ch, rep)
    return re.sub(r"\s+", " ", s).strip()


def render_table1(t1: Dict, lang: str = "en") -> str:
    labels_en = [
        ("B1_NoRAG", "B1: Direct SLM (No-RAG)"),
        ("B2_FullTopK", "B2: Full Top-$K$ Naive RAG"),
        ("B3_BM25_Chunk4", "B3: BM25 Chunk Top-4"),
        ("B4_Dense_Chunk4", "B4: Dense Bi-Encoder Top-4"),
        ("B5_Cross_Chunk4", "B5: Cross-Encoder Chunk Top-4"),
        ("B6_FixedSent", r"B6: Unanchored Sent.\ Top-$k$"),
        ("B7_LLMLingua2", "B7: LLMLingua-2 Token Comp."),
        ("B8_ClassicMMR", "B8: Classic MMR Selection"),
        ("B9_WindowPruner", "B9: Window Contextual Pruner"),
        ("B10_EntityGraphTopK", r"B10: Entity-Graph Top-$k$"),
        ("CARE_RAG", r"\textbf{CARE-RAG (Ours)}"),
    ]
    labels_cn = [
        ("B1_NoRAG", "B1：无检索闭卷直答 (No-RAG)"),
        ("B2_FullTopK", "B2：未压缩全量拼接 Top-$K$"),
        ("B3_BM25_Chunk4", "B3：BM25 段落重排 Top-4"),
        ("B4_Dense_Chunk4", "B4：稠密双塔段落 Top-4"),
        ("B5_Cross_Chunk4", "B5：交叉编码段落重排 Top-4"),
        ("B6_FixedSent", "B6：无锚定静态比例句抽取"),
        ("B7_LLMLingua2", "B7：LLMLingua-2 词元压缩"),
        ("B8_ClassicMMR", "B8：经典 MMR 句级去重选择"),
        ("B9_WindowPruner", "B9：滑动窗口上下文剪枝 (2025)"),
        ("B10_EntityGraphTopK", "B10：局部实体图拓扑选择 (2026)"),
        ("CARE_RAG", r"\textbf{CARE-RAG（本文完整方法）}"),
    ]
    rows_meta = labels_en if lang == "en" else labels_cn

    full_tok = t1["B2_FullTopK"]["macro_context_tokens"]
    full_lat = t1["B2_FullTopK"]["macro_latency_ms"]

    lines = []
    for key, disp in rows_meta:
        m = t1[key]
        d = m["datasets"]
        hp_str = f"{d['hotpotqa']['em']:.1f} / {d['hotpotqa']['f1']:.1f}"
        wk_str = f"{d['2wikimultihopqa']['em']:.1f} / {d['2wikimultihopqa']['f1']:.1f}"
        mu_str = f"{d['musique']['em']:.1f} / {d['musique']['f1']:.1f}"
        tr_str = f"{d['triviaqa']['em']:.1f} / {d['triviaqa']['f1']:.1f}"
        mac_str = f"{m['macro_em']:.2f} / {m['macro_f1']:.2f}"
        tok_v = m["macro_context_tokens"]
        red_pct = 100.0 * (1.0 - tok_v / max(full_tok, 1.0)) if key != "B1_NoRAG" else 100.0
        tok_str = f"{tok_v:.0f}" if key == "B1_NoRAG" else f"{tok_v:.0f} ($-{red_pct:.0f}\\%$)"
        lat_v = m["macro_latency_ms"]
        sp_v = full_lat / max(lat_v, 1.0)
        lat_str = f"{lat_v:.0f} ({sp_v:.2f}$\\times$)"

        if key == "CARE_RAG":
            hp_str = f"\\textbf{{{hp_str}}}"
            wk_str = f"\\textbf{{{wk_str}}}"
            mu_str = f"\\textbf{{{mu_str}}}"
            tr_str = f"\\textbf{{{tr_str}}}"
            mac_str = f"\\textbf{{{mac_str}}}"
            tok_str = f"\\textbf{{{tok_v:.0f}}} ($-{red_pct:.0f}\\%$)"
            lat_str = f"\\textbf{{{lat_v:.0f}}} ({sp_v:.2f}$\\times$)"
            lines.append(r"\midrule")
        else:
            p_val = m["bootstrap_vs_care_f1"]["p_two_sided"]
            if p_val < 0.01:
                mac_str += r"\textsuperscript{$\dagger$}"
            elif p_val < 0.05:
                mac_str += r"\textsuperscript{$\ast$}"

        lines.append(
            f"{disp} & {hp_str} & {wk_str} & {mu_str} & {tr_str} & {mac_str} & {tok_str} & {lat_str} \\\\"
        )

    cap = (
        r"Main end-to-end QA comparison across four benchmarks ($N = 1{,}600$ held-out test queries; backbone: \texttt{Qwen2.5-3B-Instruct-4bit} on Apple M6 32~GB). Metrics report Exact Match / Token F1 (\%).\label{tab:main_results}"
        if lang == "en"
        else r"四大公开基准上的主实验端到端对比结果（共 $N = 1{,}600$ 条独立测试样本；主干模型：\texttt{Qwen2.5-3B-Instruct-4bit}，Apple M6 32~GB）。表中报告 EM / F1（\%）。\label{tab:main_results_cn}"
    )
    hdr = (
        r"\textbf{Method} & \textbf{HotpotQA} & \textbf{2Wiki} & \textbf{MuSiQue} & \textbf{TriviaQA} & \textbf{Macro EM / F1} & \textbf{Ctx.\ Tokens} & \textbf{Latency (ms)}"
        if lang == "en"
        else r"\textbf{对比方法} & \textbf{HotpotQA} & \textbf{2Wiki} & \textbf{MuSiQue} & \textbf{TriviaQA} & \textbf{宏平均 EM / F1} & \textbf{上下文词元} & \textbf{总延迟 (ms)}"
    )
    foot = (
        r"\textsuperscript{$\dagger$} Statistically significant improvement of CARE-RAG over the baseline at $p < 0.01$ (\textsuperscript{$\ast$} $p < 0.05$, $10{,}000$-resample paired bootstrap test). Latency speedup is relative to B2 Full Top-$K$ RAG."
        if lang == "en"
        else r"\textsuperscript{$\dagger$} 表示 CARE-RAG 相对该基线取得统计学极显著提升（$p < 0.01$；\textsuperscript{$\ast$} $p < 0.05$，$10{,}000$ 次配对自助法检验）；括号内加速比以 B2 全量拼接为基准。"
    )

    body = "\n".join(lines)
    return f"""\\begin{{table}}[H]
\\caption{{{cap}}}
\\begin{{adjustwidth}}{{-\\extralength}}{{0cm}}
\\scriptsize
\\begin{{tabularx}}{{\\fulllength}}{{lCCCCCCC}}
\\toprule
{hdr} \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabularx}}
\\end{{adjustwidth}}
\\tablefooter{{{foot}}}
\\end{{table}}
"""


def render_table2(t1: Dict, t2: Dict, lang: str = "en") -> str:
    care = t1["CARE_RAG"]
    variants = [
        (
            "A1_wo_BridgePropagation",
            r"w/o Bipartite Bridge Prop.\ ($\eta_{\mathrm{bridge}}=0$)",
            r"去除二分图实体桥传播（$\eta_{\mathrm{bridge}}=0$）",
        ),
        (
            "A2_wo_QuantileCalibration",
            r"w/o Rank-Quantile Calibration (Raw Sum)",
            r"去除经验分位数尺度校准（未校准加和）",
        ),
        (
            "A3_wo_LexicalSparse",
            r"w/o Lexical BM25 Signal ($\omega_3=0$)",
            r"去除稀疏词项与稀有实体覆盖（$\omega_3=0$）",
        ),
        (
            "A4_wo_SubmodularPenalty",
            r"w/o Submodular Coverage, Penalty \& Amortized Cost",
            r"去除子模覆盖、冗余惩罚与簇首分摊成本",
        ),
        (
            "A5_wo_EntropyDynamicBudget",
            r"w/o Shannon-Entropy Dynamic Budget (Fixed 340)",
            r"去除香农熵动态预算（改为固定 340 词元）",
        ),
        (
            "A6_wo_CoherentUSchedule",
            r"w/o Coherent U-Scheduling (Score Desc.)",
            r"去除篇章保序 U 型重排（纯得分降序）",
        ),
        (
            "A7_wo_DiscourseAnchoring",
            r"w/o Title \& Coreference Anchoring",
            r"去除文档标题挂载与句首指代修复",
        ),
    ]

    rows_str = [
        f"\\textbf{{{'Full CARE-RAG (Complete)' if lang == 'en' else 'CARE-RAG 完整模型'}}} & "
        f"\\textbf{{{care['datasets']['hotpotqa']['f1']:.2f}}} & "
        f"\\textbf{{{care['datasets']['2wikimultihopqa']['f1']:.2f}}} & "
        f"\\textbf{{{care['datasets']['musique']['f1']:.2f}}} & "
        f"\\textbf{{{care['datasets']['triviaqa']['f1']:.2f}}} & "
        f"\\textbf{{{care['macro_f1']:.2f}}} & "
        f"\\textbf{{---}} & "
        f"\\textbf{{{care['macro_context_tokens']:.1f}}} \\\\",
        r"\midrule",
    ]

    for k, name_en, name_cn in variants:
        v = t2[k]
        d = v["datasets"]
        delta = v["macro_f1"] - care["macro_f1"]
        nm = name_en if lang == "en" else name_cn
        rows_str.append(
            f"{nm} & {d['hotpotqa']['f1']:.2f} & {d['2wikimultihopqa']['f1']:.2f} & "
            f"{d['musique']['f1']:.2f} & {d['triviaqa']['f1']:.2f} & "
            f"{v['macro_f1']:.2f} & ${delta:+.2f}$ & {v['macro_context_tokens']:.1f} \\\\"
        )

    cap = (
        r"Module-by-module ablation study across all four benchmarks on \texttt{Qwen2.5-3B-Instruct-4bit} (Token F1, \%).\label{tab:ablation}"
        if lang == "en"
        else r"在四大评测基准上的核心模块逐项消融实验结果（主干模型：\texttt{Qwen2.5-3B-Instruct-4bit}，指标为 F1 \%）。\label{tab:ablation_cn}"
    )
    hdr = (
        r"\textbf{Ablation Variant} & \textbf{HotpotQA} & \textbf{2Wiki} & \textbf{MuSiQue} & \textbf{TriviaQA} & \textbf{Macro F1} & \textbf{$\Delta$ F1} & \textbf{Avg.\ Tokens}"
        if lang == "en"
        else r"\textbf{消融实验变体} & \textbf{HotpotQA} & \textbf{2Wiki} & \textbf{MuSiQue} & \textbf{TriviaQA} & \textbf{宏平均 F1} & \textbf{$\Delta$ F1} & \textbf{平均词元}"
    )
    body = "\n".join(rows_str)
    return f"""\\begin{{table}}[H]
\\caption{{{cap}}}
\\begin{{adjustwidth}}{{-\\extralength}}{{0cm}}
\\scriptsize
\\begin{{tabularx}}{{\\fulllength}}{{lCCCCCCC}}
\\toprule
{hdr} \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabularx}}
\\end{{adjustwidth}}
\\end{{table}}
"""


def render_table3(t3: Dict, lang: str = "en") -> str:
    models = [
        ("Qwen2.5-1.5B-Instruct-4bit", "Qwen2.5-1.5B (4-bit)"),
        ("Qwen2.5-3B-Instruct-4bit", "Qwen2.5-3B (4-bit)"),
        ("Llama-3.2-3B-Instruct-4bit", "Llama-3.2-3B (4-bit)"),
        ("Qwen2.5-7B-Instruct-4bit", "Qwen2.5-7B (4-bit)"),
    ]
    m_labels_en = [
        ("Full_TopK", "Full Top-$K$ RAG"),
        ("Cross_Chunk_Top4", "BGE-Rerank Chunk-4"),
        ("Window_Pruner", "Window Pruner (B9)"),
        ("CARE_RAG", r"\textbf{CARE-RAG (Ours)}"),
    ]
    m_labels_cn = [
        ("Full_TopK", "未压缩全量拼接 Top-$K$"),
        ("Cross_Chunk_Top4", "交叉编码段落 Top-4"),
        ("Window_Pruner", "滑动窗口剪枝 (B9)"),
        ("CARE_RAG", r"\textbf{CARE-RAG（本文方法）}"),
    ]
    m_labels = m_labels_en if lang == "en" else m_labels_cn

    lines = []
    for idx_s, (s_key, s_disp) in enumerate(models):
        if idx_s > 0:
            lines.append(r"\midrule")
        for idx_m, (m_key, m_disp) in enumerate(m_labels):
            lead = f"\\multirow[m]{{4}}{{*}}{{\\textbf{{{s_disp}}}}}" if idx_m == 0 else ""
            r = t3[s_key][m_key]
            d = r["datasets"]
            mac = f"{r['macro_em']:.2f} / {r['macro_f1']:.2f}"
            lat_s = f"{r['macro_latency_ms']:.0f}"
            if m_key == "CARE_RAG":
                mac = f"\\textbf{{{mac}}}"
                lat_s = f"\\textbf{{{lat_s}}}"
            lines.append(
                f"{lead} & {m_disp} & {d['hotpotqa']['f1']:.1f} & {d['2wikimultihopqa']['f1']:.1f} & "
                f"{d['musique']['f1']:.1f} & {d['triviaqa']['f1']:.1f} & {mac} & {lat_s} \\\\"
            )

    cap = (
        r"Plug-and-play generalization of CARE-RAG across four quantized Small Language Models on Apple M6 (32~GB unified memory).\label{tab:cross_slm}"
        if lang == "en"
        else r"CARE-RAG 在四款不同架构与参数规模端侧 4-bit 量化小语言模型上的即插即用泛化实验结果（Apple M6 32~GB）。\label{tab:cross_slm_cn}"
    )
    hdr = (
        r"\textbf{Edge SLM} & \textbf{Context Method} & \textbf{HotpotQA} & \textbf{2Wiki} & \textbf{MuSiQue} & \textbf{TriviaQA} & \textbf{Macro EM / F1} & \textbf{Latency (ms)}"
        if lang == "en"
        else r"\textbf{端侧小模型} & \textbf{上下文方法} & \textbf{HotpotQA} & \textbf{2Wiki} & \textbf{MuSiQue} & \textbf{TriviaQA} & \textbf{宏平均 EM / F1} & \textbf{延迟 (ms)}"
    )
    body = "\n".join(lines)
    return f"""\\begin{{table}}[H]
\\caption{{{cap}}}
\\begin{{adjustwidth}}{{-\\extralength}}{{0cm}}
\\scriptsize
\\begin{{tabularx}}{{\\fulllength}}{{llCCCCCC}}
\\toprule
{hdr} \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabularx}}
\\end{{adjustwidth}}
\\end{{table}}
"""


def render_table4_and_5(t4: Dict, t5: Dict, lang: str = "en") -> tuple[str, str]:
    lines4 = []
    for k_pool in ["6", "10", "15", "20"]:
        r_full = t4[k_pool]["Full_Pool_RAG"]
        r_c4 = t4[k_pool]["Cross_Chunk_Top4"]
        r_care = t4[k_pool]["CARE_RAG"]
        lines4.append(
            f"$K = {k_pool}$ & "
            f"{r_full['f1']:.2f} ({r_full['avg_context_tokens']:.0f}) & "
            f"{r_c4['f1']:.2f} ({r_c4['avg_context_tokens']:.0f}) & "
            f"\\textbf{{{r_care['f1']:.2f}}} (\\textbf{{{r_care['avg_context_tokens']:.0f}}}) & "
            f"${r_care['f1'] - r_full['f1']:+.2f}$ \\\\"
        )
    cap4 = (
        r"Controlled distractor-scaling robustness on 2--4 hop \textit{MuSiQue} ($N=200$), reporting Token F1 (\%) and average context tokens in parentheses as candidate pool size $K$ increases from $6$ to $20$.\label{tab:noise_stress}"
        if lang == "en"
        else r"在 2--4 跳 \textit{MuSiQue} 压力测试集（$N=200$）上随候选段落规模 $K$ 从 $6$ 增至 $20$ 的抗噪鲁棒性结果（括号内为平均词元数）。\label{tab:noise_stress_cn}"
    )
    hdr4 = (
        r"\textbf{Pool Size} & \textbf{Uncompressed Full Pool} & \textbf{BGE-Rerank Chunk-4} & \textbf{CARE-RAG (Ours)} & \textbf{Gain vs.\ Full}"
        if lang == "en"
        else r"\textbf{候选池规模} & \textbf{未压缩全量拼接} & \textbf{交叉编码段落 Top-4} & \textbf{CARE-RAG（本文）} & \textbf{相对全量增益}"
    )
    tab4_str = f"""\\begin{{table}}[H]
\\caption{{{cap4}}}
\\begin{{adjustwidth}}{{-\\extralength}}{{0cm}}
\\footnotesize
\\begin{{tabularx}}{{\\fulllength}}{{lCCCC}}
\\toprule
{hdr4} \\\\
\\midrule
{chr(10).join(lines4)}
\\bottomrule
\\end{{tabularx}}
\\end{{adjustwidth}}
\\end{{table}}
"""

    lines5 = []
    for s_key, disp in [
        ("Qwen2.5-1.5B-Instruct-4bit", "Qwen2.5-1.5B"),
        ("Qwen2.5-3B-Instruct-4bit", "Qwen2.5-3B"),
        ("Llama-3.2-3B-Instruct-4bit", "Llama-3.2-3B"),
        ("Qwen2.5-7B-Instruct-4bit", "Qwen2.5-7B"),
    ]:
        h = t5[s_key]
        lines5.append(
            f"{disp} & {h['total_refinement_overhead_ms']:.1f} & "
            f"{h['slm_generation_care_ms']:.1f} & {h['end_to_end_full_ms']:.1f} & "
            f"{h['end_to_end_cross4_ms']:.1f} & "
            f"\\textbf{{{h['end_to_end_care_ms']:.1f}}} ({h['speedup_vs_full']:.2f}$\\times$) & "
            f"{h['mlx_peak_memory_full_gb']:.2f} $\\to$ \\textbf{{{h['mlx_peak_memory_care_gb']:.2f}}} \\\\"
        )

    cap5 = (
        r"Stage-wise wall-clock latency (ms/query) and peak MLX unified memory footprint (GB) on an Apple M6 (32~GB) edge workstation.\label{tab:hardware}"
        if lang == "en"
        else r"在 Apple M6（32~GB 统一内存）端侧实验台上的分阶段延迟拆解（ms/query）与峰值内存占用（GB）。\label{tab:hardware_cn}"
    )
    hdr5 = (
        r"\textbf{Quantized SLM} & \textbf{Refinement} & \textbf{SLM Gen.} & \textbf{Full Top-$K$} & \textbf{Chunk-4 (B5)} & \textbf{CARE-RAG E2E} & \textbf{Peak Mem.\ (GB)}"
        if lang == "en"
        else r"\textbf{端侧量化模型} & \textbf{精炼开销} & \textbf{SLM 解码} & \textbf{全量拼接} & \textbf{段落 Top-4} & \textbf{CARE-RAG 总延迟} & \textbf{峰值内存 (GB)}"
    )
    tab5_str = f"""\\begin{{table}}[H]
\\caption{{{cap5}}}
\\begin{{adjustwidth}}{{-\\extralength}}{{0cm}}
\\scriptsize
\\begin{{tabularx}}{{\\fulllength}}{{lCCCCCC}}
\\toprule
{hdr5} \\\\
\\midrule
{chr(10).join(lines5)}
\\bottomrule
\\end{{tabularx}}
\\end{{adjustwidth}}
\\end{{table}}
"""
    return tab4_str, tab5_str


def render_table6_grounding(t6: Dict, lang: str = "en") -> str:
    g = t6["mechanistic_grounding"]
    rows_meta = (
        [
            ("B2_FullTopK", "B2: Full Top-$K$ Concatenation"),
            ("B5_Cross_Chunk4", "B5: Cross-Encoder Chunk Top-4"),
            ("B6_FixedSent", r"B6: Unanchored Sent.\ Top-$k$"),
            ("B7_LLMLingua2", "B7: LLMLingua-2 Token Pruning"),
            ("B8_ClassicMMR", "B8: Classic MMR Selection"),
            ("B9_WindowPruner", "B9: Window Contextual Pruner"),
            ("B10_EntityGraphTopK", r"B10: Entity-Graph Top-$k$"),
            ("CARE_RAG", r"\textbf{CARE-RAG (Ours)}"),
        ]
        if lang == "en"
        else [
            ("B2_FullTopK", "B2：未压缩全量拼接 Top-$K$"),
            ("B5_Cross_Chunk4", "B5：交叉编码段落重排 Top-4"),
            ("B6_FixedSent", "B6：无锚定静态比例句抽取"),
            ("B7_LLMLingua2", "B7：LLMLingua-2 词元压缩"),
            ("B8_ClassicMMR", "B8：经典 MMR 句级去重选择"),
            ("B9_WindowPruner", "B9：滑动窗口上下文剪枝"),
            ("B10_EntityGraphTopK", "B10：局部实体图拓扑选择"),
            ("CARE_RAG", r"\textbf{CARE-RAG（本文完整方法）}"),
        ]
    )

    lines = []
    for k, disp in rows_meta:
        m = g[k]
        c1 = f"{m['multihop_all_hop_recall']:.1f}\\%"
        c2 = f"{m['macro_answer_in_context']:.1f}\\%"
        c3 = f"{m['macro_support_word_snr']:.1f}\\%"
        c4 = f"{m['macro_f1_per_100_tokens']:.2f}"
        c5 = f"{m['macro_context_tokens']:.0f}"
        if k == "CARE_RAG":
            lines.append(r"\midrule")
            c1 = f"\\textbf{{{c1}}}"
            c2 = f"\\textbf{{{c2}}}"
            c3 = f"\\textbf{{{c3}}}"
            c4 = f"\\textbf{{{c4}}}"
            c5 = f"\\textbf{{{c5}}}"
        lines.append(f"{disp} & {c1} & {c2} & {c3} & {c4} & {c5} \\\\")

    cap = (
        r"Mechanistic evidence-grounding diagnostics across $N=1{,}600$ test queries, reporting Multi-Hop All-Supporting-Passage Recall, Answer-in-Context Recall, Supporting-Token Signal-to-Noise Density (SNR), and Token Efficiency (F1 per $100$ context tokens).\label{tab:grounding}"
        if lang == "en"
        else r"在 $N=1{,}600$ 测试集上的机制级证据支撑与信噪比诊断结果（报告多跳全支撑段落覆盖率、答案包含率、有效证据词元信噪比 SNR 及每百词元 F1 产出率）。\label{tab:grounding_cn}"
    )
    hdr = (
        r"\textbf{Method} & \textbf{Multi-Hop All-Support} & \textbf{Answer Recall} & \textbf{Evidence SNR} & \textbf{F1 / 100 Tok.} & \textbf{Avg.\ Tok.}"
        if lang == "en"
        else r"\textbf{对比方法} & \textbf{多跳全支撑覆盖率} & \textbf{答案词元召回} & \textbf{有效证据信噪比} & \textbf{F1 / 百词元} & \textbf{平均词元}"
    )
    body = "\n".join(lines)
    return f"""\\begin{{table}}[H]
\\caption{{{cap}}}
\\begin{{adjustwidth}}{{-\\extralength}}{{0cm}}
\\scriptsize
\\begin{{tabularx}}{{\\fulllength}}{{lCCCCC}}
\\toprule
{hdr} \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabularx}}
\\end{{adjustwidth}}
\\end{{table}}
"""


def build_authentic_case_study_tikz() -> None:
    """Mines an authentic held-out test query where CARE-RAG succeeds and B2/B7 fail."""
    chosen = None
    for ds in ["musique", "hotpotqa", "2wikimultihopqa"]:
        care_rows = {
            r["id"]: r
            for r in (
                json.loads(l)
                for l in open(PRED_DIR / f"main_CARE_RAG_{ds}.jsonl", encoding="utf-8")
                if l.strip()
            )
        }
        b2_rows = {
            r["id"]: r
            for r in (
                json.loads(l)
                for l in open(PRED_DIR / f"main_B2_FullTopK_{ds}.jsonl", encoding="utf-8")
                if l.strip()
            )
        }
        b7_rows = {
            r["id"]: r
            for r in (
                json.loads(l)
                for l in open(PRED_DIR / f"main_B7_LLMLingua2_{ds}.jsonl", encoding="utf-8")
                if l.strip()
            )
        }
        matches = []
        for qid, cr in care_rows.items():
            if (
                cr["em"] == 100.0
                and b2_rows[qid]["f1"] == 0.0
                and b7_rows[qid]["f1"] == 0.0
                and 35 <= len(cr["question"]) <= 135
                and len(cr["prediction"]) <= 35
            ):
                matches.append((cr.get("hop_count", 1), ds, cr, b2_rows[qid], b7_rows[qid]))
        if matches:
            matches.sort(key=lambda x: (-x[0], x[2]["context_tokens"]))
            _, ds_sel, cr_sel, b2_sel, b7_sel = matches[0]
            chosen = (ds_sel, cr_sel, b2_sel, b7_sel)
            break

    assert chosen is not None, "Could not find clean contrasting case study!"
    ds, cr, b2r, b7r = chosen

    q_txt = tex_esc(cr["question"])
    gold_txt = tex_esc(cr["gold_answers"][0])
    b2_pred = tex_esc(b2r["prediction"][:45])
    b7_pred = tex_esc(b7r["prediction"][:45])
    care_pred = tex_esc(cr["prediction"][:45])

    for lang in ("en", "cn"):
        sfx = "_cn" if lang == "cn" else ""
        hdr_q = "Held-Out Multi-Hop Query" if lang == "en" else "真实测试集多跳问题"
        hdr_gold = "Gold Answer" if lang == "en" else "标准答案"
        lbl_b2 = "B2: Full Top-K Concatenation" if lang == "en" else "B2：未压缩全量拼接"
        lbl_b7 = "B7: LLMLingua-2 Token Pruning" if lang == "en" else "B7：LLMLingua-2 词元裁剪"
        lbl_care = "CARE-RAG (Ours)" if lang == "en" else "CARE-RAG（本文方法）"

        tikz_code = f"""\\begin{{tikzpicture}}[
    font=\\footnotesize,
    box/.style={{draw=black!55, rounded corners=4pt, line width=0.65pt, inner sep=6pt, text width=14.6cm}},
    colbox/.style={{draw=black!55, rounded corners=4pt, line width=0.65pt, inner sep=5pt, text width=4.55cm, minimum height=3.2cm}}
]
\\node[box, fill=gray!6] (qbox) at (0, 2.55) {{
    \\textbf{{{hdr_q}}} (\\texttt{{{tex_esc(cr['id'])}}}): \\textit{{{q_txt}}}\\\\
    \\textbf{{{hdr_gold}}}: \\textcolor{{teal!65!black}}{{\\textbf{{{gold_txt}}}}} \\quad | \\quad
    Full Context: \\textbf{{{cr['full_context_tokens']}}} tokens $\\rightarrow$ CARE-RAG: \\textbf{{{cr['context_tokens']}}} tokens
}};

\\node[colbox, fill=red!5, draw=red!60!black] (m_b2) at (-5.05, 0) {{
    \\textbf{{\\textcolor{{red!60!black}}{{{lbl_b2}}}}}\\\\[3pt]
    Context: {b2r['context_tokens']} tokens\\\\
    Latency: {b2r['end_to_end_ms']:.0f} ms\\\\[4pt]
    SLM Output: \\texttt{{{b2_pred}}}\\\\
    \\textbf{{\\textcolor{{red!65!black}}{{EM = 0.0\\% (Distracted)}}}}
}};

\\node[colbox, fill=orange!6, draw=orange!65!black] (m_b7) at (0, 0) {{
    \\textbf{{\\textcolor{{orange!60!black}}{{{lbl_b7}}}}}\\\\[3pt]
    Context: {b7r['context_tokens']} tokens\\\\
    Latency: {b7r['end_to_end_ms']:.0f} ms\\\\[4pt]
    SLM Output: \\texttt{{{b7_pred}}}\\\\
    \\textbf{{\\textcolor{{orange!65!black}}{{EM = 0.0\\% (Fragmented)}}}}
}};

\\node[colbox, fill=blue!5, draw=blue!65!black, line width=0.9pt] (m_care) at (5.05, 0) {{
    \\textbf{{\\textcolor{{blue!65!black}}{{{lbl_care}}}}}\\\\[3pt]
    Context: \\textbf{{{cr['context_tokens']} tokens}}\\\\
    Latency: \\textbf{{{cr['end_to_end_ms']:.0f} ms}}\\\\[4pt]
    SLM Output: \\texttt{{{care_pred}}}\\\\
    \\textbf{{\\textcolor{{teal!65!black}}{{EM = 100.0\\% (Exact Match)}}}}
}};
\\end{{tikzpicture}}
"""
        (MS_DIR / "figures" / f"fig6_case_study{sfx}.tex").write_text(tikz_code, encoding="utf-8")


def main():
    t1 = json.loads((TABLE_DIR / "table1_main_comparison.json").read_text(encoding="utf-8"))
    t2 = json.loads((TABLE_DIR / "table2_ablation_study.json").read_text(encoding="utf-8"))
    t3 = json.loads((TABLE_DIR / "table3_cross_slm_generalization.json").read_text(encoding="utf-8"))
    t4 = json.loads((TABLE_DIR / "table4_noise_stress_test.json").read_text(encoding="utf-8"))
    t5 = json.loads((TABLE_DIR / "table5_apple_m6_hardware_profiling.json").read_text(encoding="utf-8"))
    t6 = json.loads((TABLE_DIR / "table6_mechanistic_grounding_and_optimality.json").read_text(encoding="utf-8"))

    for lang, sub in [("en", "tables_en"), ("cn", "tables_cn")]:
        out_d = MS_DIR / sub
        out_d.mkdir(parents=True, exist_ok=True)
        (out_d / "table1.tex").write_text(render_table1(t1, lang), encoding="utf-8")
        (out_d / "table2.tex").write_text(render_table2(t1, t2, lang), encoding="utf-8")
        (out_d / "table3.tex").write_text(render_table3(t3, lang), encoding="utf-8")
        t4_s, t5_s = render_table4_and_5(t4, t5, lang)
        (out_d / "table4.tex").write_text(t4_s, encoding="utf-8")
        (out_d / "table5.tex").write_text(t5_s, encoding="utf-8")
        (out_d / "table6.tex").write_text(render_table6_grounding(t6, lang), encoding="utf-8")

    build_authentic_case_study_tikz()
    print("Generated all English & Chinese LaTeX tables (Tables 1-6) and authentic TikZ case study!")


if __name__ == "__main__":
    main()
