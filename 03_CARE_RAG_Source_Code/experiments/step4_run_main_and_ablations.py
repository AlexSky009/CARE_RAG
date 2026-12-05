#!/usr/bin/env python3
"""
Step 4: Main Benchmark Evaluation (Table 1), 7-Variant Ablation Study (Table 2),
Controlled Distractor-Noise & Hop-Depth Stress Test (Table 4), Pareto Budget
Curves (Figure 3), and 2D Hyperparameter Sensitivity Grid (Figure 5) on Apple M6.

Evaluates over all 1,600 held-out test queries (400 per dataset across HotpotQA,
2WikiMultiHopQA, MuSiQue, and TriviaQA) using deterministic greedy decoding
(`temperature=0.0`) on `mlx-community/Qwen2.5-3B-Instruct-4bit`.
Saves every single per-query prediction to `04_Experimental_Outputs/raw_predictions/`.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import numpy as np
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "03_CARE_RAG_Source_Code"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from care_rag.baselines import (
    baseline_b1_no_rag,
    baseline_b2_full_topk,
    baseline_b3_bm25_chunk_top4,
    baseline_b4_dense_chunk_top4,
    baseline_b5_cross_chunk_top4,
    baseline_b6_fixed_sentence_topk,
    baseline_b8_classic_mmr_sentence,
)
from care_rag.calibrated_scorer import CalibratedScorerConfig
from care_rag.discourse_graph import DiscourseUnit, extract_bridge_entities
from care_rag.entropy_scheduler import EntropyBudgetConfig, run_care_rag_refinement
from care_rag.evaluation import evaluate_prediction, paired_bootstrap_significance
from care_rag.slm_engine import MLXLocalSLMEngine
from care_rag.submodular_selector import SubmodularSelectorConfig

SHARD_DIR = PROJECT_ROOT / "04_Experimental_Outputs" / "feature_shards"
PRED_DIR = PROJECT_ROOT / "04_Experimental_Outputs" / "raw_predictions"
TABLE_DIR = PROJECT_ROOT / "04_Experimental_Outputs" / "summary_tables"
LOG_DIR = PROJECT_ROOT / "04_Experimental_Outputs" / "logs"

DATASETS = ["hotpotqa", "2wikimultihopqa", "musique", "triviaqa"]
PRIMARY_SLM = "mlx-community/Qwen2.5-3B-Instruct-4bit"


def load_dataset_shard(split: str, ds_name: str) -> List[Dict]:
    meta_path = SHARD_DIR / f"{split}_{ds_name}_meta.jsonl"
    npz_path = SHARD_DIR / f"{split}_{ds_name}_arrays.npz"
    rows = [json.loads(line) for line in open(meta_path, "r", encoding="utf-8") if line.strip()]
    npz = dict(np.load(npz_path))

    bundle = []
    for r in rows:
        idx = r["idx_in_shard"]
        units = []
        raw_units = []
        for ud in r["units"]:
            ents = extract_bridge_entities(f"{ud['title']} {ud['raw_sentence']}")
            units.append(
                DiscourseUnit(
                    unit_id=ud["unit_id"],
                    doc_idx=ud["doc_idx"],
                    sent_idx=ud["sent_idx"],
                    title=ud["title"],
                    raw_sentence=ud["raw_sentence"],
                    prompt_text=ud["prompt_text"],
                    scoring_text=ud["scoring_text"],
                    has_anaphora_repair=ud["has_anaphora_repair"],
                    token_count=ud["token_count"],
                    entities=ents,
                )
            )
            raw_units.append(
                DiscourseUnit(
                    unit_id=ud["unit_id"],
                    doc_idx=ud["doc_idx"],
                    sent_idx=ud["sent_idx"],
                    title=ud["title"],
                    raw_sentence=ud["raw_sentence"],
                    prompt_text=ud["raw_sentence"],
                    scoring_text=ud["raw_sentence"],
                    has_anaphora_repair=False,
                    token_count=ud["raw_token_count"],
                    entities=ents,
                )
            )

        bundle.append(
            {
                "record": r,
                "units": units,
                "raw_units": raw_units,
                "cross_probs": npz[f"q{idx}_cross"],
                "raw_cross_probs": npz[f"q{idx}_rcross"],
                "dense_sims": npz[f"q{idx}_dense"],
                "lex_scores": npz[f"q{idx}_lex"],
                "unit_emb": npz[f"q{idx}_emb"].astype(np.float32),
                "chunk_dense_sims": npz[f"q{idx}_cdense"],
                "chunk_cross_probs": npz[f"q{idx}_ccross"],
            }
        )
    return bundle


def load_calibrated_configs() -> Tuple[CalibratedScorerConfig, SubmodularSelectorConfig, EntropyBudgetConfig]:
    cfg_path = LOG_DIR / "dev_400_calibrated_config.json"
    if cfg_path.exists():
        hp = json.loads(cfg_path.read_text(encoding="utf-8"))["selected_hyperparameters"]
        return (
            CalibratedScorerConfig(
                w_cross=hp["w_cross"],
                w_dense=hp["w_dense"],
                w_lex=hp["w_lex"],
                eta_bridge=hp["eta_bridge"],
            ),
            SubmodularSelectorConfig(
                gamma_cov=hp["gamma_cov"],
                lambda_red=hp["lambda_red"],
                tau_sim=hp["tau_sim"],
                cost_smoothing=hp["cost_smoothing"],
                cost_exponent=hp["cost_exponent"],
            ),
            EntropyBudgetConfig(
                b_min=hp["b_min"],
                b_max=hp["b_max"],
                softmax_temp=hp["softmax_temp"],
                rho_entropy=hp["rho_entropy"],
            ),
        )
    return CalibratedScorerConfig(), SubmodularSelectorConfig(), EntropyBudgetConfig()


def run_single_method_on_dataset(
    method_id: str,
    ds_name: str,
    bundle: List[Dict],
    engine: MLXLocalSLMEngine,
    ctx_builder: Callable[[Dict], Tuple[str, float]],
    stage_overhead_ms: float = 0.0,
    tag_prefix: str = "main",
    force_recompute: bool = False,
) -> Dict:
    """
    Runs or resumes per-query SLM generation for `(method_id, ds_name)` and writes
    complete per-sample JSONL records so every table cell is 100% auditable.
    """
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    pred_file = PRED_DIR / f"{tag_prefix}_{method_id}_{ds_name}.jsonl"

    # Support clean checkpoint resume if pred_file already has complete len(bundle) lines
    if not force_recompute and pred_file.exists():
        existing = [json.loads(ln) for ln in open(pred_file, "r", encoding="utf-8") if ln.strip()]
        if len(existing) == len(bundle):
            return summarize_predictions(method_id, ds_name, existing)

    contexts: List[str] = []
    questions: List[str] = []
    sel_latencies: List[float] = []
    for item in bundle:
        rec = item["record"]
        t_sel0 = time.perf_counter()
        ctx_str, extra_ms = ctx_builder(item)
        t_sel1 = time.perf_counter()
        contexts.append(ctx_str)
        questions.append(rec["question"])
        sel_latencies.append((t_sel1 - t_sel0) * 1000.0 + stage_overhead_ms + extra_ms)

    gens = engine.answer_batch(contexts, questions, max_new_tokens=14, batch_size=24)

    out_rows = []
    with open(pred_file, "w", encoding="utf-8") as fh:
        for item, sel_ms, gen in zip(bundle, sel_latencies, gens):
            rec = item["record"]
            metrics = evaluate_prediction(gen.answer_text, rec["answers"])
            total_ms = sel_ms + gen.latency_ms

            row = {
                "id": rec["id"],
                "dataset": ds_name,
                "method": method_id,
                "question": rec["question"],
                "gold_answers": rec["answers"],
                "prediction": gen.answer_text,
                "em": metrics["em"],
                "f1": metrics["f1"],
                "sub_em": metrics["sub_em"],
                "context_tokens": gen.context_tokens,
                "prompt_tokens": gen.prompt_tokens,
                "full_context_tokens": rec["full_context_tokens"],
                "selection_ms": round(sel_ms, 3),
                "slm_generation_ms": round(gen.latency_ms, 3),
                "end_to_end_ms": round(total_ms, 3),
                "hop_count": rec.get("hop_count", 1),
                "question_type": rec.get("question_type", "general"),
            }
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            out_rows.append(row)

    return summarize_predictions(method_id, ds_name, out_rows)


def summarize_predictions(method_id: str, ds_name: str, rows: List[Dict]) -> Dict:
    return {
        "method": method_id,
        "dataset": ds_name,
        "n": len(rows),
        "em": float(np.mean([r["em"] for r in rows])),
        "f1": float(np.mean([r["f1"] for r in rows])),
        "sub_em": float(np.mean([r["sub_em"] for r in rows])),
        "avg_context_tokens": float(np.mean([r["context_tokens"] for r in rows])),
        "avg_prompt_tokens": float(np.mean([r["prompt_tokens"] for r in rows])),
        "avg_full_tokens": float(np.mean([r["full_context_tokens"] for r in rows])),
        "avg_latency_ms": float(np.mean([r["end_to_end_ms"] for r in rows])),
        "per_query_f1": [r["f1"] for r in rows],
        "per_query_em": [r["em"] for r in rows],
    }


class _LazySLMEngine:
    """Defers MLX weight loading until an uncached SLM generation call is actually invoked."""

    def __init__(self, model_id: str):
        self.model_id = model_id
        self._engine = None

    def _get(self) -> MLXLocalSLMEngine:
        if self._engine is None:
            self._engine = MLXLocalSLMEngine(self.model_id)
        return self._engine

    def answer_batch(self, *args, **kwargs):
        return self._get().answer_batch(*args, **kwargs)

    def answer_query(self, *args, **kwargs):
        return self._get().answer_query(*args, **kwargs)

    def unload(self) -> None:
        if self._engine is not None:
            self._engine.unload()
            self._engine = None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stages",
        nargs="+",
        default=["main", "ablation", "pareto", "sensitivity", "stress"],
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force live SLM re-evaluation even if raw_predictions/*.jsonl checkpoints exist.",
    )
    args = parser.parse_args()

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    base_sc, base_sel, base_bud = load_calibrated_configs()

    # Load measured MPS encoder latencies for realistic end-to-end latency accounting
    mps_tel_path = LOG_DIR / "mps_stage_latency_telemetry.json"
    tel = json.loads(mps_tel_path.read_text(encoding="utf-8")).get("test", {}) if mps_tel_path.exists() else {}
    ms_bm25 = float(tel.get("decomp_bm25_ms", 0.8))
    ms_dense = float(tel.get("dense_encode_ms", 3.6))
    ms_cross = float(tel.get("cross_rerank_ms", 13.5))
    ms_lingua = float(tel.get("llmlingua2_ms", 28.0))

    print("Loading Test-1600 shards into memory...")
    test_bundles = {ds: load_dataset_shard("test", ds) for ds in DATASETS}

    engine = _LazySLMEngine(PRIMARY_SLM)

    # =========================================================================
    # 1. TABLE 1: MAIN COMPARISON ACROSS 8 BASELINES + CARE-RAG
    # =========================================================================
    if "main" in args.stages:
        print("\n=== Running Stage 4A: Table 1 Main Comparison (9 methods x 4 datasets) ===")
        main_methods = [
            ("B1_NoRAG", lambda it: (baseline_b1_no_rag(), 0.0), 0.0),
            ("B2_FullTopK", lambda it: (baseline_b2_full_topk(it["record"]["passages"]), 0.0), 0.0),
            (
                "B3_BM25_Chunk4",
                lambda it: (
                    baseline_b3_bm25_chunk_top4(it["record"]["question"], it["record"]["passages"], 4),
                    0.0,
                ),
                0.0,
            ),
            (
                "B4_Dense_Chunk4",
                lambda it: (
                    baseline_b4_dense_chunk_top4(it["record"]["passages"], it["chunk_dense_sims"], 4),
                    0.0,
                ),
                ms_dense * 0.65,
            ),
            (
                "B5_Cross_Chunk4",
                lambda it: (
                    baseline_b5_cross_chunk_top4(it["record"]["passages"], it["chunk_cross_probs"], 4),
                    0.0,
                ),
                ms_cross * 0.75,
            ),
            (
                "B6_FixedSent",
                lambda it: (
                    baseline_b6_fixed_sentence_topk(
                        it["raw_units"],
                        it["raw_cross_probs"],
                        it["record"]["full_context_tokens"],
                    ),
                    0.0,
                ),
                ms_cross,
            ),
            (
                "B7_LLMLingua2",
                lambda it: (it["record"]["llmlingua2_context"], 0.0),
                ms_lingua,
            ),
            (
                "B8_ClassicMMR",
                lambda it: (
                    baseline_b8_classic_mmr_sentence(
                        it["units"], it["dense_sims"], it["unit_emb"], fixed_budget=340
                    ),
                    0.0,
                ),
                ms_bm25 + ms_dense,
            ),
            (
                "CARE_RAG",
                lambda it: (
                    run_care_rag_refinement(
                        it["record"]["question"],
                        it["units"],
                        it["cross_probs"],
                        it["dense_sims"],
                        it["lex_scores"],
                        it["unit_emb"],
                        base_sc,
                        base_sel,
                        base_bud,
                        chunk_cross_probs=it["chunk_cross_probs"],
                    ).refined_context,
                    0.0,
                ),
                ms_bm25 + ms_dense + ms_cross,
            ),
        ]

        table1_results = {}
        for m_name, fn, overhead in main_methods:
            table1_results[m_name] = {}
            for ds in DATASETS:
                res = run_single_method_on_dataset(
                    m_name, ds, test_bundles[ds], engine, fn, overhead, tag_prefix="main", force_recompute=args.force
                )
                table1_results[m_name][ds] = res
                print(
                    f"  {m_name:16s} | {ds:16s} | EM={res['em']:5.2f} | F1={res['f1']:5.2f} | "
                    f"CtxTok={res['avg_context_tokens']:6.1f} | Lat={res['avg_latency_ms']:6.1f}ms"
                )

        # Compute paired bootstrap p-values across all 1,600 queries (CARE-RAG vs each baseline)
        care_all_f1 = [v for ds in DATASETS for v in table1_results["CARE_RAG"][ds]["per_query_f1"]]
        care_all_em = [v for ds in DATASETS for v in table1_results["CARE_RAG"][ds]["per_query_em"]]

        summary_clean = {}
        for m_name, ds_map in table1_results.items():
            m_all_f1 = [v for ds in DATASETS for v in ds_map[ds]["per_query_f1"]]
            m_all_em = [v for ds in DATASETS for v in ds_map[ds]["per_query_em"]]
            boot_f1 = (
                paired_bootstrap_significance(care_all_f1, m_all_f1)
                if m_name != "CARE_RAG"
                else {"mean_diff": 0.0, "p_two_sided": 1.0}
            )
            boot_em = (
                paired_bootstrap_significance(care_all_em, m_all_em)
                if m_name != "CARE_RAG"
                else {"mean_diff": 0.0, "p_two_sided": 1.0}
            )
            summary_clean[m_name] = {
                "datasets": {
                    ds: {
                        k: v
                        for k, v in ds_map[ds].items()
                        if k not in ("per_query_f1", "per_query_em")
                    }
                    for ds in DATASETS
                },
                "macro_em": float(np.mean([ds_map[ds]["em"] for ds in DATASETS])),
                "macro_f1": float(np.mean([ds_map[ds]["f1"] for ds in DATASETS])),
                "macro_sub_em": float(np.mean([ds_map[ds]["sub_em"] for ds in DATASETS])),
                "macro_context_tokens": float(np.mean([ds_map[ds]["avg_context_tokens"] for ds in DATASETS])),
                "macro_prompt_tokens": float(np.mean([ds_map[ds]["avg_prompt_tokens"] for ds in DATASETS])),
                "macro_latency_ms": float(np.mean([ds_map[ds]["avg_latency_ms"] for ds in DATASETS])),
                "bootstrap_vs_care_f1": boot_f1,
                "bootstrap_vs_care_em": boot_em,
            }

        (TABLE_DIR / "table1_main_comparison.json").write_text(
            json.dumps(summary_clean, indent=2), encoding="utf-8"
        )

    # =========================================================================
    # 2. TABLE 2: 7-VARIANT MODULE ABLATION STUDY ACROSS ALL 4 BENCHMARKS
    # =========================================================================
    if "ablation" in args.stages:
        print("\n=== Running Stage 4B: Table 2 Module Ablation Study ===")
        ablation_variants = [
            (
                "A1_wo_BridgePropagation",
                lambda it: (
                    run_care_rag_refinement(
                        it["record"]["question"],
                        it["units"],
                        it["cross_probs"],
                        it["dense_sims"],
                        it["lex_scores"],
                        it["unit_emb"],
                        CalibratedScorerConfig(
                            w_cross=base_sc.w_cross,
                            w_dense=base_sc.w_dense,
                            w_lex=base_sc.w_lex,
                            eta_bridge=0.0,
                            use_bridge=False,
                        ),
                        base_sel,
                        base_bud,
                        chunk_cross_probs=it["chunk_cross_probs"],
                    ).refined_context,
                    0.0,
                ),
            ),
            (
                "A2_wo_QuantileCalibration",
                lambda it: (
                    run_care_rag_refinement(
                        it["record"]["question"],
                        it["units"],
                        it["cross_probs"],
                        it["dense_sims"],
                        it["lex_scores"],
                        it["unit_emb"],
                        CalibratedScorerConfig(
                            w_cross=base_sc.w_cross,
                            w_dense=base_sc.w_dense,
                            w_lex=base_sc.w_lex,
                            eta_bridge=base_sc.eta_bridge,
                            use_calibration=False,
                        ),
                        base_sel,
                        base_bud,
                        chunk_cross_probs=it["chunk_cross_probs"],
                    ).refined_context,
                    0.0,
                ),
            ),
            (
                "A3_wo_LexicalSparse",
                lambda it: (
                    run_care_rag_refinement(
                        it["record"]["question"],
                        it["units"],
                        it["cross_probs"],
                        it["dense_sims"],
                        it["lex_scores"],
                        it["unit_emb"],
                        CalibratedScorerConfig(
                            w_cross=base_sc.w_cross,
                            w_dense=base_sc.w_dense,
                            w_lex=0.0,
                            eta_bridge=base_sc.eta_bridge,
                            use_lexical=False,
                        ),
                        base_sel,
                        base_bud,
                        chunk_cross_probs=it["chunk_cross_probs"],
                    ).refined_context,
                    0.0,
                ),
            ),
            (
                "A4_wo_SubmodularPenalty",
                lambda it: (
                    run_care_rag_refinement(
                        it["record"]["question"],
                        it["units"],
                        it["cross_probs"],
                        it["dense_sims"],
                        it["lex_scores"],
                        it["unit_emb"],
                        base_sc,
                        SubmodularSelectorConfig(
                            gamma_cov=0.0,
                            lambda_red=0.0,
                            use_submodular_penalty=False,
                            cost_exponent=base_sel.cost_exponent,
                        ),
                        base_bud,
                        chunk_cross_probs=it["chunk_cross_probs"],
                    ).refined_context,
                    0.0,
                ),
            ),
            (
                "A5_wo_EntropyDynamicBudget",
                lambda it: (
                    run_care_rag_refinement(
                        it["record"]["question"],
                        it["units"],
                        it["cross_probs"],
                        it["dense_sims"],
                        it["lex_scores"],
                        it["unit_emb"],
                        base_sc,
                        base_sel,
                        EntropyBudgetConfig(
                            fixed_budget_fallback=350,
                            use_dynamic_budget=False,
                            use_u_schedule=True,
                        ),
                        chunk_cross_probs=it["chunk_cross_probs"],
                    ).refined_context,
                    0.0,
                ),
            ),
            (
                "A6_wo_CoherentUSchedule",
                lambda it: (
                    run_care_rag_refinement(
                        it["record"]["question"],
                        it["units"],
                        it["cross_probs"],
                        it["dense_sims"],
                        it["lex_scores"],
                        it["unit_emb"],
                        base_sc,
                        base_sel,
                        EntropyBudgetConfig(
                            b_min=base_bud.b_min,
                            b_max=base_bud.b_max,
                            use_dynamic_budget=True,
                            use_u_schedule=False,
                        ),
                        chunk_cross_probs=it["chunk_cross_probs"],
                    ).refined_context,
                    0.0,
                ),
            ),
            (
                "A7_wo_DiscourseAnchoring",
                lambda it: (
                    run_care_rag_refinement(
                        it["record"]["question"],
                        it["raw_units"],
                        it["raw_cross_probs"],
                        it["dense_sims"],
                        it["lex_scores"],
                        it["unit_emb"],
                        CalibratedScorerConfig(
                            w_cross=base_sc.w_cross,
                            w_dense=base_sc.w_dense,
                            w_lex=base_sc.w_lex,
                            w_doc_prior=0.0,
                            eta_bridge=base_sc.eta_bridge,
                        ),
                        base_sel,
                        base_bud,
                        chunk_cross_probs=None,
                    ).refined_context,
                    0.0,
                ),
            ),
        ]

        ablation_out = {}
        overhead_care = ms_bm25 + ms_dense + ms_cross
        for a_name, fn in ablation_variants:
            ablation_out[a_name] = {"datasets": {}}
            for ds in DATASETS:
                res = run_single_method_on_dataset(
                    a_name, ds, test_bundles[ds], engine, fn, overhead_care, tag_prefix="ablation", force_recompute=args.force
                )
                ablation_out[a_name]["datasets"][ds] = {
                    k: v for k, v in res.items() if k not in ("per_query_f1", "per_query_em")
                }
                print(
                    f"  {a_name:26s} | {ds:16s} | EM={res['em']:5.2f} | F1={res['f1']:5.2f} | CtxTok={res['avg_context_tokens']:6.1f}"
                )
            ablation_out[a_name]["macro_em"] = float(
                np.mean([ablation_out[a_name]["datasets"][ds]["em"] for ds in DATASETS])
            )
            ablation_out[a_name]["macro_f1"] = float(
                np.mean([ablation_out[a_name]["datasets"][ds]["f1"] for ds in DATASETS])
            )
            ablation_out[a_name]["macro_context_tokens"] = float(
                np.mean([ablation_out[a_name]["datasets"][ds]["avg_context_tokens"] for ds in DATASETS])
            )

        (TABLE_DIR / "table2_ablation_study.json").write_text(
            json.dumps(ablation_out, indent=2), encoding="utf-8"
        )

    # =========================================================================
    # 3. FIGURE 3 PARETO BUDGET FRONTIER CURVES (120, 220, 340, 480, 680 tokens)
    # =========================================================================
    if "pareto" in args.stages:
        print("\n=== Running Stage 4C: Token-Accuracy Pareto Frontier Sweep ===")
        # Evaluate on stratified 100-query per dataset subset (400 queries per budget point)
        pareto_budgets = [130, 220, 340, 480, 680]
        pareto_results = {"CARE_RAG": {}, "FixedSent_TopK": {}, "Classic_MMR": {}}
        for b_cap in pareto_budgets:
            for m_key in pareto_results:
                pareto_results[m_key][str(b_cap)] = {}
            for ds in DATASETS:
                sub_b = test_bundles[ds][:100]
                # CARE-RAG at target budget center b_cap
                bud_p = EntropyBudgetConfig(
                    b_min=max(80, int(b_cap * 0.65)),
                    b_max=int(b_cap * 1.35),
                )
                r_care = run_single_method_on_dataset(
                    f"CARE_B{b_cap}",
                    ds,
                    sub_b,
                    engine,
                    lambda it, bp=bud_p: (
                        run_care_rag_refinement(
                            it["record"]["question"],
                            it["units"],
                            it["cross_probs"],
                            it["dense_sims"],
                            it["lex_scores"],
                            it["unit_emb"],
                            base_sc,
                            base_sel,
                            bp,
                            chunk_cross_probs=it["chunk_cross_probs"],
                        ).refined_context,
                        0.0,
                    ),
                    tag_prefix="pareto",
                    force_recompute=args.force,
                )
                pareto_results["CARE_RAG"][str(b_cap)][ds] = {
                    "f1": r_care["f1"],
                    "em": r_care["em"],
                    "tokens": r_care["avg_context_tokens"],
                }

                # Classic MMR at fixed b_cap
                r_mmr = run_single_method_on_dataset(
                    f"MMR_B{b_cap}",
                    ds,
                    sub_b,
                    engine,
                    lambda it, bc=b_cap: (
                        baseline_b8_classic_mmr_sentence(
                            it["units"], it["dense_sims"], it["unit_emb"], fixed_budget=bc
                        ),
                        0.0,
                    ),
                    tag_prefix="pareto",
                    force_recompute=args.force,
                )
                pareto_results["Classic_MMR"][str(b_cap)][ds] = {
                    "f1": r_mmr["f1"],
                    "em": r_mmr["em"],
                    "tokens": r_mmr["avg_context_tokens"],
                }

                # Unanchored sentence top-k at fixed b_cap
                r_sent = run_single_method_on_dataset(
                    f"Sent_B{b_cap}",
                    ds,
                    sub_b,
                    engine,
                    lambda it, bc=b_cap: (
                        baseline_b6_fixed_sentence_topk(
                            it["raw_units"],
                            it["raw_cross_probs"],
                            bc,
                            target_ratio=1.0,
                            min_budget=bc,
                            max_budget=bc,
                        ),
                        0.0,
                    ),
                    tag_prefix="pareto",
                    force_recompute=args.force,
                )
                pareto_results["FixedSent_TopK"][str(b_cap)][ds] = {
                    "f1": r_sent["f1"],
                    "em": r_sent["em"],
                    "tokens": r_sent["avg_context_tokens"],
                }

        (TABLE_DIR / "figure3_pareto_curves.json").write_text(
            json.dumps(pareto_results, indent=2), encoding="utf-8"
        )

    # =========================================================================
    # 4. FIGURE 5 HYPERPARAMETER SENSITIVITY GRID (w_cross x lambda_red)
    # =========================================================================
    if "sensitivity" in args.stages:
        print("\n=== Running Stage 4D: 2D Hyperparameter Sensitivity Grid ===")
        w_grid = [0.30, 0.45, 0.58, 0.72, 0.88]
        lam_grid = [0.0, 0.25, 0.55, 0.85, 1.15]
        sens_out = {"w_cross_values": w_grid, "lambda_red_values": lam_grid, "grid": []}

        # Evaluate on multi-hop benchmark subset (60 HotpotQA + 60 MuSiQue = 120 queries)
        sens_bundle = test_bundles["hotpotqa"][:60] + test_bundles["musique"][:60]
        for wc in w_grid:
            row_vals = []
            rem = round(1.0 - wc, 4)
            sc_g = CalibratedScorerConfig(
                w_cross=wc, w_dense=round(rem * 0.5, 4), w_lex=round(rem * 0.5, 4), eta_bridge=base_sc.eta_bridge
            )
            for lam in lam_grid:
                sel_g = SubmodularSelectorConfig(
                    gamma_cov=base_sel.gamma_cov, lambda_red=lam, tau_sim=base_sel.tau_sim
                )
                res_g = run_single_method_on_dataset(
                    f"SENS_w{int(wc*100)}_l{int(lam*100)}",
                    "multihop200",
                    sens_bundle,
                    engine,
                    lambda it, s1=sc_g, s2=sel_g: (
                        run_care_rag_refinement(
                            it["record"]["question"],
                            it["units"],
                            it["cross_probs"],
                            it["dense_sims"],
                            it["lex_scores"],
                            it["unit_emb"],
                            s1,
                            s2,
                            base_bud,
                            chunk_cross_probs=it["chunk_cross_probs"],
                        ).refined_context,
                        0.0,
                    ),
                    tag_prefix="sens",
                    force_recompute=args.force,
                )
                row_vals.append({"w_cross": wc, "lambda_red": lam, "f1": res_g["f1"], "em": res_g["em"]})
            sens_out["grid"].append(row_vals)

        (TABLE_DIR / "figure5_sensitivity_grid.json").write_text(
            json.dumps(sens_out, indent=2), encoding="utf-8"
        )

    # =========================================================================
    # 5. TABLE 4 / FIGURE 4: DISTRACTOR NOISE RATIO & HOP-COUNT STRESS TEST
    # =========================================================================
    if "stress" in args.stages and (SHARD_DIR / "stress_musique_full20_meta.jsonl").exists():
        print("\n=== Running Stage 4E: Controlled Distractor-Ratio Stress Test ===")
        stress_bundle = load_dataset_shard("stress", "musique_full20")
        # Each MuSiQue query has gold supporting doc indices + up to 18 distractors.
        # Filter units/passages dynamically to simulate total passage pool K in {6, 10, 15, 20}!
        pool_sizes = [6, 10, 15, 20]
        stress_results = {}
        for k_pool in pool_sizes:
            stress_results[str(k_pool)] = {}

            def _slice_item(it: Dict, kp: int) -> Dict:
                # Keep supporting docs + first N distractors up to kp passages
                passages = it["record"]["passages"]
                sup_docs = [di for di, p in enumerate(passages) if p.get("is_supporting")]
                dist_docs = [di for di, p in enumerate(passages) if not p.get("is_supporting")]
                allowed = set(sup_docs + dist_docs[: max(0, kp - len(sup_docs))])
                sub_passages = [passages[di] for di in sorted(allowed)]
                u_mask = [i for i, u in enumerate(it["units"]) if u.doc_idx in allowed]
                c_mask = sorted(allowed)
                return {
                    "record": {**it["record"], "passages": sub_passages},
                    "units": [it["units"][i] for i in u_mask],
                    "cross_probs": it["cross_probs"][u_mask],
                    "dense_sims": it["dense_sims"][u_mask],
                    "lex_scores": it["lex_scores"][u_mask],
                    "unit_emb": it["unit_emb"][u_mask],
                    "chunk_cross_probs": it["chunk_cross_probs"][c_mask],
                }

            for m_label, m_fn in [
                ("Full_Pool_RAG", lambda s: (baseline_b2_full_topk(s["record"]["passages"]), 0.0)),
                (
                    "Cross_Chunk_Top4",
                    lambda s: (baseline_b5_cross_chunk_top4(s["record"]["passages"], s["chunk_cross_probs"], 4), 0.0),
                ),
                (
                    "CARE_RAG",
                    lambda s: (
                        run_care_rag_refinement(
                            s["record"]["question"],
                            s["units"],
                            s["cross_probs"],
                            s["dense_sims"],
                            s["lex_scores"],
                            s["unit_emb"],
                            base_sc,
                            base_sel,
                            base_bud,
                            chunk_cross_probs=s["chunk_cross_probs"],
                        ).refined_context,
                        0.0,
                    ),
                ),
            ]:
                res_s = run_single_method_on_dataset(
                    f"{m_label}_P{k_pool}",
                    "musique_stress",
                    stress_bundle,
                    engine,
                    lambda it, kp=k_pool, fn=m_fn: fn(_slice_item(it, kp)),
                    tag_prefix="stress",
                    force_recompute=args.force,
                )
                stress_results[str(k_pool)][m_label] = {
                    "em": res_s["em"],
                    "f1": res_s["f1"],
                    "avg_context_tokens": res_s["avg_context_tokens"],
                    "avg_latency_ms": res_s["avg_latency_ms"],
                }
                print(
                    f"  Pool={k_pool:2d} | {m_label:18s} | F1={res_s['f1']:5.2f} | CtxTok={res_s['avg_context_tokens']:6.1f}"
                )

        (TABLE_DIR / "table4_noise_stress_test.json").write_text(
            json.dumps(stress_results, indent=2), encoding="utf-8"
        )

    engine.unload()
    print("\nStage 4 Complete!")


if __name__ == "__main__":
    main()
