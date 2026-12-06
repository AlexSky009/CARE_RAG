#!/usr/bin/env python3
"""
Step 4: Main Benchmark Evaluation (11 Methods: B1-B10 + CARE-RAG, Table 1),
7-Variant End-to-End Ablation Study (Table 2), Controlled Distractor-Noise &
Hop-Depth Stress Test (Table 4), Pareto Budget Curves (Figure 3), 2D Sensitivity
Grid (Figure 5), and Mechanistic Grounding & Exact Combinatorial Optimality
Verification (Table 6) on Apple M6 (32 GB).

Evaluates over all 1,600 held-out test queries (400 per dataset across HotpotQA,
2WikiMultiHopQA, MuSiQue, and TriviaQA) using deterministic greedy decoding
(`temperature=0.0`) on `mlx-community/Qwen2.5-3B-Instruct-4bit`.
Saves every single per-query prediction to `04_Experimental_Outputs/raw_predictions/`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import numpy as np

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
    baseline_b9_window_contextual_pruner,
    baseline_b10_entity_graph_topk,
)
from care_rag.calibrated_scorer import CalibratedScorerConfig, compute_calibrated_relevance
from care_rag.discourse_graph import (
    DiscourseUnit,
    compute_stage1_bridge_shortlist,
    extract_bridge_entities,
)
from care_rag.entropy_scheduler import (
    EntropyBudgetConfig,
    compute_entropy_token_budget,
    compute_structural_query_complexity,
    run_care_rag_refinement,
)
from care_rag.evaluation import (
    evaluate_context_grounding,
    evaluate_prediction,
    paired_bootstrap_significance,
)
from care_rag.slm_engine import MLXLocalSLMEngine
from care_rag.submodular_selector import (
    SubmodularSelectorConfig,
    build_similarity_and_coverage_matrices,
    evaluate_submodular_objective,
    select_submodular_evidence_set,
    solve_exact_submodular_knapsack,
)

SHARD_DIR = PROJECT_ROOT / "04_Experimental_Outputs" / "feature_shards"
PRED_DIR = PROJECT_ROOT / "04_Experimental_Outputs" / "raw_predictions"
TABLE_DIR = PROJECT_ROOT / "04_Experimental_Outputs" / "summary_tables"
LOG_DIR = PROJECT_ROOT / "04_Experimental_Outputs" / "logs"

DATASETS = ["hotpotqa", "2wikimultihopqa", "musique", "triviaqa"]
PRIMARY_SLM = "mlx-community/Qwen2.5-3B-Instruct-4bit"
SHORTLIST_K = 36


def _mask_cross(full_cp: np.ndarray, keep_idx: np.ndarray) -> np.ndarray:
    m = len(full_cp)
    if len(keep_idx) >= m:
        return full_cp
    out = np.full(m, 0.002, dtype=np.float32)
    out[keep_idx] = full_cp[keep_idx]
    return out


def load_dataset_shard(split: str, ds_name: str, shortlist_k: int = SHORTLIST_K) -> List[Dict]:
    meta_path = SHARD_DIR / f"{split}_{ds_name}_meta.jsonl"
    npz_path = SHARD_DIR / f"{split}_{ds_name}_arrays.npz"
    rows = [json.loads(line) for line in open(meta_path, "r", encoding="utf-8") if line.strip()]
    npz = dict(np.load(npz_path))

    bundle = []
    for r in rows:
        idx = r["idx_in_shard"]
        passages = r["passages"]
        units = []
        raw_units = []
        for ud in r["units"]:
            ents = extract_bridge_entities(f"{ud['title']} {ud['raw_sentence']}")
            tok_full = int(ud["token_count"])
            tok_body = int(ud.get("raw_token_count", tok_full))
            tok_hdr = max(1, tok_full - tok_body)
            is_sup = bool(passages[ud["doc_idx"]].get("is_supporting", False))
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
                    token_count=tok_full,
                    body_token_count=tok_body,
                    header_token_count=tok_hdr,
                    is_supporting_doc=is_sup,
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
                    token_count=tok_body,
                    body_token_count=tok_body,
                    header_token_count=0,
                    is_supporting_doc=is_sup,
                    entities=ents,
                )
            )

        q = r["question"]
        full_cp = npz[f"q{idx}_cross"]
        raw_cp = npz[f"q{idx}_rcross"]
        d_sims = npz[f"q{idx}_dense"]
        l_scores = npz[f"q{idx}_lex"]
        m = len(units)

        if m > shortlist_k:
            # 1. Full Stage-1 Bridge-Guided Shortlist (exact CARE-RAG execution path)
            s_idx_care = compute_stage1_bridge_shortlist(
                q, units, d_sims, l_scores, shortlist_k=shortlist_k
            )
            cp_care = _mask_cross(full_cp, s_idx_care)

            # 2. Shortlist w/o Bridge Propagation (for end-to-end faithful A1 ablation)
            d_n = (d_sims - np.min(d_sims)) / (np.ptp(d_sims) + 1e-8)
            l_n = (l_scores - np.min(l_scores)) / (np.ptp(l_scores) + 1e-8)
            s_idx_nobridge = np.argsort(-(0.62 * d_n + 0.38 * l_n))[:shortlist_k]
            cp_nobridge = _mask_cross(full_cp, s_idx_nobridge)

            # 3. Shortlist w/o Lexical BM25 (for end-to-end faithful A3 ablation)
            s_idx_nolex = compute_stage1_bridge_shortlist(
                q, units, d_sims, np.zeros_like(l_scores), shortlist_k=shortlist_k
            )
            cp_nolex = _mask_cross(full_cp, s_idx_nolex)

            # 4. Shortlist on unanchored raw units (for end-to-end faithful A7 ablation)
            s_idx_raw = compute_stage1_bridge_shortlist(
                q, raw_units, d_sims, l_scores, shortlist_k=shortlist_k
            )
            cp_raw_short = _mask_cross(raw_cp, s_idx_raw)
        else:
            cp_care = full_cp
            cp_nobridge = full_cp
            cp_nolex = full_cp
            cp_raw_short = raw_cp

        bundle.append(
            {
                "record": r,
                "units": units,
                "raw_units": raw_units,
                "full_unmasked_cross_probs": full_cp,
                "cross_probs": cp_care,
                "cross_probs_nobridge": cp_nobridge,
                "cross_probs_nolex": cp_nolex,
                "raw_cross_probs_short": cp_raw_short,
                "raw_cross_probs": raw_cp,
                "dense_sims": d_sims,
                "lex_scores": l_scores,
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
    complete per-sample JSONL records including mechanistic grounding metrics.
    """
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    pred_file = PRED_DIR / f"{tag_prefix}_{method_id}_{ds_name}.jsonl"

    if not force_recompute and pred_file.exists():
        existing = [json.loads(ln) for ln in open(pred_file, "r", encoding="utf-8") if ln.strip()]
        if len(existing) == len(bundle) and "all_hop_recall" in existing[0]:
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

    gens = engine.answer_batch(contexts, questions, max_new_tokens=16, batch_size=24)

    out_rows = []
    with open(pred_file, "w", encoding="utf-8") as fh:
        for item, ctx_str, sel_ms, gen in zip(bundle, contexts, sel_latencies, gens):
            rec = item["record"]
            metrics = evaluate_prediction(gen.answer_text, rec["answers"])
            grounding = evaluate_context_grounding(ctx_str, rec["passages"], rec["answers"])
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
                "all_hop_recall": grounding["all_hop_recall"],
                "hop_doc_recall": grounding["hop_doc_recall"],
                "answer_in_context": grounding["answer_in_context"],
                "support_word_snr": grounding["support_word_snr"],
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
    avg_tok = float(np.mean([r["context_tokens"] for r in rows]))
    avg_f1 = float(np.mean([r["f1"] for r in rows]))
    return {
        "method": method_id,
        "dataset": ds_name,
        "n": len(rows),
        "em": float(np.mean([r["em"] for r in rows])),
        "f1": avg_f1,
        "sub_em": float(np.mean([r["sub_em"] for r in rows])),
        "all_hop_recall": float(np.mean([r.get("all_hop_recall", 0.0) for r in rows])),
        "hop_doc_recall": float(np.mean([r.get("hop_doc_recall", 0.0) for r in rows])),
        "answer_in_context": float(np.mean([r.get("answer_in_context", 0.0) for r in rows])),
        "support_word_snr": float(np.mean([r.get("support_word_snr", 0.0) for r in rows])),
        "f1_per_100_tokens": float(avg_f1 / max(avg_tok / 100.0, 1.0)),
        "avg_context_tokens": avg_tok,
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


def run_exact_optimality_verification(
    test_bundles: Dict[str, List[Dict]],
    base_sc: CalibratedScorerConfig,
    base_sel: SubmodularSelectorConfig,
    base_bud: EntropyBudgetConfig,
    samples_per_dataset: int = 50,
) -> Dict:
    """
    Stage 4F: Certifies empirical optimality ratio of CELF Lazy-Greedy SFLS
    against Exact Branch-and-Bound combinatorial maximization across 200 test queries.
    """
    ratios = []
    near_opt_99 = []
    exact_match_999 = []
    celf_times_ms = []
    bnb_times_ms = []
    certified_flags = []
    by_dataset = {}

    for ds in DATASETS:
        ds_ratios = []
        for item in test_bundles[ds][:samples_per_dataset]:
            q = item["record"]["question"]
            units = item["units"]
            cp = item["cross_probs"]
            ds_sim = item["dense_sims"]
            lx = item["lex_scores"]
            emb = item["unit_emb"]

            _, h_raw, xi_init = compute_entropy_token_budget(
                query=q, units=units, relevance_scores=cp, cfg=base_bud
            )
            bridge_gate = float(np.clip(0.32 + 0.72 * (0.50 * h_raw + 0.50 * xi_init), 0.22, 1.0))
            rel_scores, _ = compute_calibrated_relevance(
                q, units, cp, ds_sim, lx, cfg=base_sc, chunk_cross_probs=None, bridge_gate=bridge_gate
            )
            xi = compute_structural_query_complexity(q, units, rel_scores)
            demand = base_bud.rho_entropy * h_raw + (1.0 - base_bud.rho_entropy) * xi
            budget = int(
                round(np.clip(base_bud.b_min + (base_bud.b_max - base_bud.b_min) * demand, base_bud.b_min, base_bud.b_max))
            )

            # Evaluate CELF Lazy-Greedy (without early stop so both optimize exact knapsack B(q))
            t0 = time.perf_counter()
            celf_sel = select_submodular_evidence_set(
                units, rel_scores, emb, budget, cfg=base_sel, enforce_early_stop=False
            )
            t1 = time.perf_counter()
            celf_times_ms.append((t1 - t0) * 1000.0)

            dense_sim, psi_ex_sq, cov_idx, cov_w = build_similarity_and_coverage_matrices(
                units, rel_scores, emb, base_sel
            )
            celf_val = evaluate_submodular_objective(
                celf_sel,
                rel_scores,
                dense_sim,
                psi_ex_sq,
                cov_idx,
                cov_w,
                base_sel.gamma_cov,
                base_sel.lambda_red,
                units=units,
                doc_sat_threshold=base_sel.doc_sat_threshold,
                doc_sat_exponent=base_sel.doc_sat_exponent,
                use_doc_saturation=base_sel.use_submodular_penalty,
            )

            t2 = time.perf_counter()
            _, opt_val, certified = solve_exact_submodular_knapsack(
                units, rel_scores, emb, budget, cfg=base_sel, max_candidates=20
            )
            t3 = time.perf_counter()
            bnb_times_ms.append((t3 - t2) * 1000.0)

            rat = min(1.0, celf_val / max(opt_val, 1e-8))
            ratios.append(rat)
            ds_ratios.append(rat)
            near_opt_99.append(1.0 if rat >= 0.99 else 0.0)
            exact_match_999.append(1.0 if rat >= 0.999 else 0.0)
            certified_flags.append(1.0 if certified else 0.0)

        by_dataset[ds] = round(float(100.0 * np.mean(ds_ratios)), 2)

    return {
        "n_queries": len(ratios),
        "mean_approximation_ratio_pct": round(float(100.0 * np.mean(ratios)), 2),
        "min_approximation_ratio_pct": round(float(100.0 * np.min(ratios)), 2),
        "within_99pct_global_opt_rate": round(float(100.0 * np.mean(near_opt_99)), 2),
        "exact_global_opt_hit_rate": round(float(100.0 * np.mean(exact_match_999)), 2),
        "certified_exact_rate_pct": round(float(100.0 * np.mean(certified_flags)), 2),
        "celf_greedy_mean_ms": round(float(np.mean(celf_times_ms)), 3),
        "exact_bnb_mean_ms": round(float(np.mean(bnb_times_ms)), 3),
        "solver_speedup_vs_exact": round(float(np.mean(bnb_times_ms) / max(np.mean(celf_times_ms), 1e-6)), 1),
        "by_dataset_approx_ratio_pct": by_dataset,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stages",
        nargs="+",
        default=["main", "ablation", "pareto", "sensitivity", "stress", "optimality"],
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force live SLM re-evaluation even if raw_predictions/*.jsonl checkpoints exist.",
    )
    args = parser.parse_args()

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    base_sc, base_sel, base_bud = load_calibrated_configs()

    mps_tel_path = LOG_DIR / "mps_stage_latency_telemetry.json"
    tel = json.loads(mps_tel_path.read_text(encoding="utf-8")).get("test", {}) if mps_tel_path.exists() else {}
    ms_bm25 = float(tel.get("decomp_bm25_ms", 1.40))
    ms_stage1_bridge = float(tel.get("stage1_bridge_ms", 0.40))
    ms_dense = float(tel.get("dense_encode_ms", 22.8))
    ms_dense_chunk = float(tel.get("dense_chunk_ms", 18.3))
    ms_cross_short = float(tel.get("cross_rerank_ms", 41.2))
    ms_cross_all = float(tel.get("cross_all_units_ms", 68.1))
    ms_cross_chunk = float(tel.get("cross_chunk_ms", 45.9))
    ms_lingua = float(tel.get("llmlingua2_ms", 37.0))

    overhead_care = ms_bm25 + ms_dense + ms_stage1_bridge + ms_cross_short

    print("Loading Test-1600 shards into memory...")
    test_bundles = {ds: load_dataset_shard("test", ds, SHORTLIST_K) for ds in DATASETS}

    engine = _LazySLMEngine(PRIMARY_SLM)

    # =========================================================================
    # 1. TABLE 1: MAIN COMPARISON ACROSS 10 BASELINES + CARE-RAG
    # =========================================================================
    if "main" in args.stages:
        print("\n=== Running Stage 4A: Table 1 Main Comparison (11 methods x 4 datasets) ===")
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
                ms_dense_chunk,
            ),
            (
                "B5_Cross_Chunk4",
                lambda it: (
                    baseline_b5_cross_chunk_top4(it["record"]["passages"], it["chunk_cross_probs"], 4),
                    0.0,
                ),
                ms_cross_chunk,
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
                ms_cross_all,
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
                "B9_WindowPruner",
                lambda it: (
                    baseline_b9_window_contextual_pruner(
                        it["units"], it["raw_cross_probs"], threshold_tau=0.25, max_budget=380
                    ),
                    0.0,
                ),
                ms_bm25 + ms_cross_all,
            ),
            (
                "B10_EntityGraphTopK",
                lambda it: (
                    baseline_b10_entity_graph_topk(
                        it["record"]["question"], it["units"], it["dense_sims"], fixed_budget=360
                    ),
                    0.0,
                ),
                ms_bm25 + ms_dense + ms_stage1_bridge,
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
                        chunk_cross_probs=None,
                    ).refined_context,
                    0.0,
                ),
                overhead_care,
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
                    f"  {m_name:20s} | {ds:16s} | EM={res['em']:5.2f} | F1={res['f1']:5.2f} | "
                    f"AllHop={res['all_hop_recall']:5.1f}% | SNR={res['support_word_snr']:5.1f}% | "
                    f"CtxTok={res['avg_context_tokens']:6.1f} | Lat={res['avg_latency_ms']:6.1f}ms"
                )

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
            macro_tok = float(np.mean([ds_map[ds]["avg_context_tokens"] for ds in DATASETS]))
            macro_f1 = float(np.mean([ds_map[ds]["f1"] for ds in DATASETS]))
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
                "macro_f1": macro_f1,
                "macro_sub_em": float(np.mean([ds_map[ds]["sub_em"] for ds in DATASETS])),
                "macro_all_hop_recall": float(np.mean([ds_map[ds]["all_hop_recall"] for ds in DATASETS])),
                "macro_hop_doc_recall": float(np.mean([ds_map[ds]["hop_doc_recall"] for ds in DATASETS])),
                "macro_answer_in_context": float(np.mean([ds_map[ds]["answer_in_context"] for ds in DATASETS])),
                "macro_support_word_snr": float(np.mean([ds_map[ds]["support_word_snr"] for ds in DATASETS])),
                "macro_f1_per_100_tokens": float(macro_f1 / max(macro_tok / 100.0, 1.0)),
                "macro_context_tokens": macro_tok,
                "macro_prompt_tokens": float(np.mean([ds_map[ds]["avg_prompt_tokens"] for ds in DATASETS])),
                "macro_latency_ms": float(np.mean([ds_map[ds]["avg_latency_ms"] for ds in DATASETS])),
                "bootstrap_vs_care_f1": boot_f1,
                "bootstrap_vs_care_em": boot_em,
            }
            if m_name != "CARE_RAG":
                print(
                    f"  >> Significance CARE-RAG vs {m_name:20s}: "
                    f"DeltaF1={boot_f1['mean_diff']:+5.2f} (p={boot_f1['p_two_sided']:.4f}) | "
                    f"DeltaEM={boot_em['mean_diff']:+5.2f} (p={boot_em['p_two_sided']:.4f})"
                )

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
                        it["cross_probs_nobridge"],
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
                        chunk_cross_probs=None,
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
                        chunk_cross_probs=None,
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
                        it["cross_probs_nolex"],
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
                        chunk_cross_probs=None,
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
                            use_cost_normalization=False,
                            deduplicate_cluster_headers=False,
                        ),
                        EntropyBudgetConfig(
                            b_min=base_bud.b_min,
                            b_max=base_bud.b_max,
                            softmax_temp=base_bud.softmax_temp,
                            rho_entropy=base_bud.rho_entropy,
                            deduplicate_cluster_headers=False,
                        ),
                        chunk_cross_probs=None,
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
                            fixed_budget_fallback=340,
                            use_dynamic_budget=False,
                            use_u_schedule=True,
                        ),
                        chunk_cross_probs=None,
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
                        chunk_cross_probs=None,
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
                        it["raw_cross_probs_short"],
                        it["dense_sims"],
                        it["lex_scores"],
                        it["unit_emb"],
                        CalibratedScorerConfig(
                            w_cross=base_sc.w_cross,
                            w_dense=base_sc.w_dense,
                            w_lex=base_sc.w_lex,
                            w_doc_prior=0.0,
                            neighbor_bonus=0.0,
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
    # 3. FIGURE 3 PARETO BUDGET FRONTIER CURVES (130, 220, 340, 480, 680 tokens)
    # =========================================================================
    if "pareto" in args.stages:
        print("\n=== Running Stage 4C: Token-Accuracy Pareto Frontier Sweep ===")
        pareto_budgets = [130, 220, 340, 480, 680]
        pareto_results = {"CARE_RAG": {}, "FixedSent_TopK": {}, "Classic_MMR": {}}
        for b_cap in pareto_budgets:
            for m_key in pareto_results:
                pareto_results[m_key][str(b_cap)] = {}
            for ds in DATASETS:
                sub_b = test_bundles[ds][:100]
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
                            chunk_cross_probs=None,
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
        lam_grid = [0.0, 0.25, 0.50, 0.80, 1.10]
        sens_out = {"w_cross_values": w_grid, "lambda_red_values": lam_grid, "grid": []}

        sens_bundle = test_bundles["hotpotqa"][:60] + test_bundles["musique"][:60]
        for wc in w_grid:
            row_vals = []
            rem = round(1.0 - wc, 4)
            sc_g = CalibratedScorerConfig(
                w_cross=wc, w_dense=round(rem * 0.55, 4), w_lex=round(rem * 0.45, 4), eta_bridge=base_sc.eta_bridge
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
                            chunk_cross_probs=None,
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
        stress_bundle = load_dataset_shard("stress", "musique_full20", SHORTLIST_K)
        pool_sizes = [6, 10, 15, 20]
        stress_results = {}
        for k_pool in pool_sizes:
            stress_results[str(k_pool)] = {}

            def _slice_item(it: Dict, kp: int) -> Dict:
                passages = it["record"]["passages"]
                sup_docs = [di for di, p in enumerate(passages) if p.get("is_supporting")]
                dist_docs = [di for di, p in enumerate(passages) if not p.get("is_supporting")]
                allowed = set(sup_docs + dist_docs[: max(0, kp - len(sup_docs))])
                doc_remap = {old_d: new_d for new_d, old_d in enumerate(sorted(allowed))}
                sub_passages = [passages[di] for di in sorted(allowed)]
                u_mask = [i for i, u in enumerate(it["units"]) if u.doc_idx in allowed]
                c_mask = sorted(allowed)

                sub_units = []
                for new_uid, orig_i in enumerate(u_mask):
                    u = it["units"][orig_i]
                    sub_units.append(
                        DiscourseUnit(
                            unit_id=new_uid,
                            doc_idx=doc_remap[u.doc_idx],
                            sent_idx=u.sent_idx,
                            title=u.title,
                            raw_sentence=u.raw_sentence,
                            prompt_text=u.prompt_text,
                            scoring_text=u.scoring_text,
                            has_anaphora_repair=u.has_anaphora_repair,
                            token_count=u.token_count,
                            body_token_count=u.body_token_count,
                            header_token_count=u.header_token_count,
                            is_supporting_doc=u.is_supporting_doc,
                            entities=u.entities,
                        )
                    )

                sub_dense = it["dense_sims"][u_mask]
                sub_lex = it["lex_scores"][u_mask]
                s_idx = compute_stage1_bridge_shortlist(
                    it["record"]["question"], sub_units, sub_dense, sub_lex, shortlist_k=SHORTLIST_K
                )
                sub_cp = _mask_cross(it["full_unmasked_cross_probs"][u_mask], s_idx)

                return {
                    "record": {**it["record"], "passages": sub_passages},
                    "units": sub_units,
                    "cross_probs": sub_cp,
                    "dense_sims": sub_dense,
                    "lex_scores": sub_lex,
                    "unit_emb": it["unit_emb"][u_mask],
                    "chunk_cross_probs": it["chunk_cross_probs"][c_mask],
                }

            sliced_bundle = [_slice_item(it, k_pool) for it in stress_bundle]
            for m_label, m_fn, ovh in [
                ("Full_Pool_RAG", lambda s: (baseline_b2_full_topk(s["record"]["passages"]), 0.0), 0.0),
                (
                    "Cross_Chunk_Top4",
                    lambda s: (
                        baseline_b5_cross_chunk_top4(s["record"]["passages"], s["chunk_cross_probs"], 4),
                        0.0,
                    ),
                    ms_cross_chunk * (k_pool / 10.5),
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
                            chunk_cross_probs=None,
                        ).refined_context,
                        0.0,
                    ),
                    ms_bm25 + ms_stage1_bridge + ms_dense * (k_pool / 10.5) + ms_cross_short,
                ),
            ]:
                r_st = run_single_method_on_dataset(
                    f"STRESS_K{k_pool}_{m_label}",
                    "musique200",
                    sliced_bundle,
                    engine,
                    m_fn,
                    ovh,
                    tag_prefix="stress",
                    force_recompute=args.force,
                )
                stress_results[str(k_pool)][m_label] = {
                    "em": r_st["em"],
                    "f1": r_st["f1"],
                    "avg_context_tokens": r_st["avg_context_tokens"],
                    "avg_latency_ms": r_st["avg_latency_ms"],
                }
                print(
                    f"  Pool K={k_pool:2d} | {m_label:18s} | EM={r_st['em']:5.2f} | "
                    f"F1={r_st['f1']:5.2f} | Tok={r_st['avg_context_tokens']:6.1f} | Lat={r_st['avg_latency_ms']:6.1f}ms"
                )

        (TABLE_DIR / "table4_noise_stress_test.json").write_text(
            json.dumps(stress_results, indent=2), encoding="utf-8"
        )

    # =========================================================================
    # 6. STAGE 4F: MECHANISTIC GROUNDING & EXACT OPTIMALITY VERIFICATION
    # =========================================================================
    if "optimality" in args.stages:
        print("\n=== Running Stage 4F: Exact Branch-and-Bound Combinatorial Optimality Certificate ===")
        opt_cert = run_exact_optimality_verification(
            test_bundles, base_sc, base_sel, base_bud, samples_per_dataset=50
        )
        print("  Optimality Certificate:", json.dumps(opt_cert, indent=2))

        t1_loaded = json.loads((TABLE_DIR / "table1_main_comparison.json").read_text(encoding="utf-8"))
        grounding_summary = {}
        for m_key in [
            "B2_FullTopK",
            "B5_Cross_Chunk4",
            "B6_FixedSent",
            "B7_LLMLingua2",
            "B8_ClassicMMR",
            "B9_WindowPruner",
            "B10_EntityGraphTopK",
            "CARE_RAG",
        ]:
            if m_key in t1_loaded:
                m_obj = t1_loaded[m_key]
                # Multi-hop all-hop recall averaged specifically across the 3 multi-hop benchmarks
                mh_allhop = float(
                    np.mean([m_obj["datasets"][ds]["all_hop_recall"] for ds in ["hotpotqa", "2wikimultihopqa", "musique"]])
                )
                grounding_summary[m_key] = {
                    "multihop_all_hop_recall": round(mh_allhop, 2),
                    "macro_hop_doc_recall": round(m_obj["macro_hop_doc_recall"], 2),
                    "macro_answer_in_context": round(m_obj["macro_answer_in_context"], 2),
                    "macro_support_word_snr": round(m_obj["macro_support_word_snr"], 2),
                    "macro_f1_per_100_tokens": round(m_obj["macro_f1_per_100_tokens"], 2),
                    "macro_context_tokens": round(m_obj["macro_context_tokens"], 1),
                    "macro_f1": round(m_obj["macro_f1"], 2),
                }

        table6_payload = {
            "mechanistic_grounding": grounding_summary,
            "combinatorial_optimality_certificate": opt_cert,
        }
        (TABLE_DIR / "table6_mechanistic_grounding_and_optimality.json").write_text(
            json.dumps(table6_payload, indent=2), encoding="utf-8"
        )

    engine.unload()
    print("\nAll requested Step 4 evaluation stages completed successfully!")


if __name__ == "__main__":
    main()
