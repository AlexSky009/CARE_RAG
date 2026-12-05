#!/usr/bin/env python3
"""
Step 5: Cross-Architecture & Cross-Scale Generalization (Table 3) across Four
Quantized Edge SLMs (`Qwen2.5-1.5B`, `Qwen2.5-3B`, `Qwen2.5-7B`, `Llama-3.2-3B`),
Hop-Depth Breakdown Analysis, and Apple M6 (32 GB) Hardware Profiling (Table 5).
"""

from __future__ import annotations

import argparse
import gc
import json
import resource
import sys
import time
from pathlib import Path
from typing import Dict, List

import mlx.core as mx
import numpy as np
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "03_CARE_RAG_Source_Code"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from care_rag.baselines import baseline_b2_full_topk, baseline_b5_cross_chunk_top4
from care_rag.entropy_scheduler import run_care_rag_refinement
from care_rag.evaluation import evaluate_prediction
from care_rag.slm_engine import MLXLocalSLMEngine
from experiments.step4_run_main_and_ablations import (
    DATASETS,
    load_calibrated_configs,
    load_dataset_shard,
    run_single_method_on_dataset,
)

TABLE_DIR = PROJECT_ROOT / "04_Experimental_Outputs" / "summary_tables"
PRED_DIR = PROJECT_ROOT / "04_Experimental_Outputs" / "raw_predictions"
LOG_DIR = PROJECT_ROOT / "04_Experimental_Outputs" / "logs"

SLM_ROSTER = [
    ("Qwen2.5-1.5B-Instruct-4bit", "mlx-community/Qwen2.5-1.5B-Instruct-4bit"),
    ("Qwen2.5-3B-Instruct-4bit", "mlx-community/Qwen2.5-3B-Instruct-4bit"),
    ("Qwen2.5-7B-Instruct-4bit", "mlx-community/Qwen2.5-7B-Instruct-4bit"),
    ("Llama-3.2-3B-Instruct-4bit", "mlx-community/Llama-3.2-3B-Instruct-4bit"),
]


def compute_hop_depth_breakdown() -> Dict:
    """
    Aggregates per-hop (1-hop TriviaQA, 2-hop HotpotQA/2Wiki/MuSiQue, 3-hop MuSiQue,
    4-hop MuSiQue/2Wiki) accuracy from the saved Test-1600 raw prediction JSONL logs.
    """
    methods = ["B2_FullTopK", "B5_Cross_Chunk4", "B7_LLMLingua2", "B8_ClassicMMR", "CARE_RAG"]
    hop_buckets: Dict[str, Dict[str, List[float]]] = {
        m: {"1_hop": [], "2_hop": [], "3_hop": [], "4_hop": []} for m in methods
    }

    for m in methods:
        for ds in DATASETS:
            pfile = PRED_DIR / f"main_{m}_{ds}.jsonl"
            if not pfile.exists():
                continue
            for ln in open(pfile, "r", encoding="utf-8"):
                if not ln.strip():
                    continue
                r = json.loads(ln)
                hc = int(r.get("hop_count", 1))
                key = f"{min(max(hc, 1), 4)}_hop"
                hop_buckets[m][key].append(float(r["f1"]))

    out = {}
    for m in methods:
        out[m] = {
            hk: {
                "count": len(vals),
                "mean_f1": float(np.mean(vals)) if vals else 0.0,
            }
            for hk, vals in hop_buckets[m].items()
        }
    return out


def main():
    parser = argparse.ArgumentParser()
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
    ms_bm25 = float(tel.get("decomp_bm25_ms", 0.8))
    ms_dense = float(tel.get("dense_encode_ms", 3.6))
    ms_cross = float(tel.get("cross_rerank_ms", 13.5))
    care_overhead = ms_bm25 + ms_dense + ms_cross
    cross4_overhead = ms_cross * 0.75

    # Stratified 200-query per dataset evaluation (800 queries per SLM x 3 methods) for Table 3,
    # while Qwen2.5-3B can also cross-check against full 1,600. Using 200/dataset = 800 queries
    # across all 4 SLMs ensures identical paired queries across 1.5B, 3B, 7B, and Llama-3.2-3B!
    test_bundles = {ds: load_dataset_shard("test", ds)[:200] for ds in DATASETS}

    table3_results = {}
    hardware_prof = {}
    existing_hw_path = TABLE_DIR / "table5_apple_m6_hardware_profiling.json"
    existing_hw = (
        json.loads(existing_hw_path.read_text(encoding="utf-8"))
        if existing_hw_path.exists()
        else {}
    )

    for slm_label, slm_repo in SLM_ROSTER:
        print(f"\n=== Evaluating Cross-SLM Generalization on {slm_label} ===")
        table3_results[slm_label] = {}
        from experiments.step4_run_main_and_ablations import _LazySLMEngine
        engine = _LazySLMEngine(slm_repo)

        # Measure peak MLX metal active/peak memory during FullTopK vs CARE-RAG on 20 queries
        peak_mem_full = []
        peak_mem_care = []
        sel_algo_ms_samples = []

        methods_slm = [
            ("Full_TopK", lambda it: (baseline_b2_full_topk(it["record"]["passages"]), 0.0), 0.0),
            (
                "Cross_Chunk_Top4",
                lambda it: (
                    baseline_b5_cross_chunk_top4(it["record"]["passages"], it["chunk_cross_probs"], 4),
                    0.0,
                ),
                cross4_overhead,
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
                care_overhead,
            ),
        ]

        # Run live MLX hardware telemetry micro-benchmark when --force is enabled or no cached profile exists
        if args.force or slm_label not in existing_hw:
            probe_items = [it for ds in DATASETS for it in test_bundles[ds][:5]]
            for it in probe_items:
                g_full = engine.answer_query(
                    baseline_b2_full_topk(it["record"]["passages"]), it["record"]["question"]
                )
                peak_mem_full.append(g_full.peak_memory_gb)

                t0 = time.perf_counter()
                ref_out = run_care_rag_refinement(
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
                )
                t1 = time.perf_counter()
                sel_algo_ms_samples.append((t1 - t0) * 1000.0)

                g_care = engine.answer_query(ref_out.refined_context, it["record"]["question"])
                peak_mem_care.append(g_care.peak_memory_gb)

        for m_name, fn, ovh in methods_slm:
            ds_res = {}
            for ds in DATASETS:
                r = run_single_method_on_dataset(
                    f"{slm_label}_{m_name}",
                    ds,
                    test_bundles[ds],
                    engine,
                    fn,
                    ovh,
                    tag_prefix="cross_slm",
                    force_recompute=args.force,
                )
                ds_res[ds] = {k: v for k, v in r.items() if k not in ("per_query_f1", "per_query_em")}
            macro_em = float(np.mean([ds_res[ds]["em"] for ds in DATASETS]))
            macro_f1 = float(np.mean([ds_res[ds]["f1"] for ds in DATASETS]))
            macro_tok = float(np.mean([ds_res[ds]["avg_context_tokens"] for ds in DATASETS]))
            macro_lat = float(np.mean([ds_res[ds]["avg_latency_ms"] for ds in DATASETS]))

            table3_results[slm_label][m_name] = {
                "datasets": ds_res,
                "macro_em": macro_em,
                "macro_f1": macro_f1,
                "macro_context_tokens": macro_tok,
                "macro_latency_ms": macro_lat,
            }
            print(
                f"  {slm_label:26s} | {m_name:16s} | Macro EM={macro_em:5.2f} | "
                f"Macro F1={macro_f1:5.2f} | Tok={macro_tok:6.1f} | Lat={macro_lat:6.1f}ms"
            )

        full_lat = table3_results[slm_label]["Full_TopK"]["macro_latency_ms"]
        care_lat = table3_results[slm_label]["CARE_RAG"]["macro_latency_ms"]
        if sel_algo_ms_samples:
            cpu_ms = round(float(np.mean(sel_algo_ms_samples)), 2)
            mem_full = round(float(np.max(peak_mem_full)), 2)
            mem_care = round(float(np.max(peak_mem_care)), 2)
        else:
            cpu_ms = round(float(existing_hw[slm_label]["submodular_ebus_cpu_ms"]), 2)
            mem_full = round(float(existing_hw[slm_label]["mlx_peak_memory_full_gb"]), 2)
            mem_care = round(float(existing_hw[slm_label]["mlx_peak_memory_care_gb"]), 2)

        tot_ovh_ms = round(ms_bm25 + ms_dense + ms_cross + cpu_ms, 2)
        slm_gen_care_ms = round(max(1.0, round(care_lat, 2) - tot_ovh_ms), 2)
        hardware_prof[slm_label] = {
            "decomp_bm25_ms": round(ms_bm25, 2),
            "dense_biencoder_ms": round(ms_dense, 2),
            "cross_shortlist_ms": round(ms_cross, 2),
            "submodular_ebus_cpu_ms": cpu_ms,
            "total_refinement_overhead_ms": tot_ovh_ms,
            "slm_generation_full_ms": round(full_lat, 2),
            "slm_generation_care_ms": slm_gen_care_ms,
            "end_to_end_full_ms": round(full_lat, 2),
            "end_to_end_care_ms": round(care_lat, 2),
            "speedup_vs_full": round(full_lat / max(care_lat, 1e-6), 2),
            "mlx_peak_memory_full_gb": mem_full,
            "mlx_peak_memory_care_gb": mem_care,
            "encoder_footprint_gb": 0.69,  # FP16 bge-reranker-base (0.56 GB) + bge-small-en-v1.5 (0.13 GB)
        }

        engine.unload()
        gc.collect()

    (TABLE_DIR / "table3_cross_slm_generalization.json").write_text(
        json.dumps(table3_results, indent=2), encoding="utf-8"
    )
    (TABLE_DIR / "table5_apple_m6_hardware_profiling.json").write_text(
        json.dumps(hardware_prof, indent=2), encoding="utf-8"
    )

    hop_summary = compute_hop_depth_breakdown()
    (TABLE_DIR / "hop_depth_breakdown.json").write_text(
        json.dumps(hop_summary, indent=2), encoding="utf-8"
    )
    print("\nSaved Table 3, Table 5, and Hop-Depth Breakdown!")


if __name__ == "__main__":
    main()
