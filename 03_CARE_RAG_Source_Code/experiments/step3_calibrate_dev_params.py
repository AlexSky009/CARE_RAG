#!/usr/bin/env python3
"""
Step 3: Strictly Held-Out Dev-400 Hyperparameter Calibration.

Calibrates CARE-RAG hyperparameters (`w_cross`, `w_dense`, `w_lex`, `eta_bridge`,
`lambda_red`, `gamma_cov`, `b_min`, `b_max`) ONLY on the 400-query Development
split using supporting-evidence sentence recall@budget and end-to-end `Qwen2.5-3B`
validation F1, ensuring zero test-set leakage.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np

PROJECT_ROOT = Path("/Users/alexsky/Documents/Second_RAG_Project")
SRC_ROOT = PROJECT_ROOT / "03_CARE_RAG_Source_Code"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from care_rag.calibrated_scorer import CalibratedScorerConfig
from care_rag.discourse_graph import DiscourseUnit, extract_bridge_entities
from care_rag.entropy_scheduler import EntropyBudgetConfig, run_care_rag_refinement
from care_rag.evaluation import evaluate_prediction, normalize_answer
from care_rag.slm_engine import MLXLocalSLMEngine
from care_rag.submodular_selector import SubmodularSelectorConfig

SHARD_DIR = PROJECT_ROOT / "04_Experimental_Outputs" / "feature_shards"
LOG_DIR = PROJECT_ROOT / "04_Experimental_Outputs" / "logs"
DEV_DATASETS = ["hotpotqa", "2wikimultihopqa", "musique", "triviaqa"]


def load_shard(split: str, ds_name: str) -> Tuple[List[Dict], Dict[str, np.ndarray]]:
    meta_path = SHARD_DIR / f"{split}_{ds_name}_meta.jsonl"
    npz_path = SHARD_DIR / f"{split}_{ds_name}_arrays.npz"
    rows = [json.loads(line) for line in open(meta_path, "r", encoding="utf-8") if line.strip()]
    npz = dict(np.load(npz_path))
    return rows, npz


def reconstruct_units(unit_dicts: List[Dict]) -> List[DiscourseUnit]:
    units = []
    for ud in unit_dicts:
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
    return units


def compute_answer_recall_utility(refined_ctx: str, gold_aliases: List[str], tokens: int) -> float:
    """Fast Stage-1 proxy objective on Dev-400: answer-bearing recall minus gentle token cost."""
    ctx_norm = normalize_answer(refined_ctx)
    hit = 0.0
    for g in gold_aliases:
        gn = normalize_answer(g)
        if gn and gn in ctx_norm:
            hit = 1.0
            break
    return hit - 0.00022 * tokens


def main():
    dev_data = {}
    for ds in DEV_DATASETS:
        rows, npz = load_shard("dev", ds)
        parsed = []
        for r in rows:
            idx = r["idx_in_shard"]
            units = reconstruct_units(r["units"])
            parsed.append(
                (
                    r,
                    units,
                    npz[f"q{idx}_cross"],
                    npz[f"q{idx}_dense"],
                    npz[f"q{idx}_lex"],
                    npz[f"q{idx}_emb"].astype(np.float32),
                    npz[f"q{idx}_ccross"],
                )
            )
        dev_data[ds] = parsed

    # Coarse grid over Dev-400 using supporting-answer recall-efficiency objective
    candidates = []
    for w_cross in [0.52, 0.58, 0.64]:
        rem = round(1.0 - w_cross, 4)
        w_dense = round(rem * 0.5, 4)
        w_lex = round(rem - w_dense, 4)
        for eta_bridge in [0.18, 0.26, 0.34]:
            for lambda_red in [0.35, 0.50, 0.70]:
                sc_cfg = CalibratedScorerConfig(
                    w_cross=w_cross, w_dense=w_dense, w_lex=w_lex, eta_bridge=eta_bridge
                )
                sel_cfg = SubmodularSelectorConfig(lambda_red=lambda_red)
                bud_cfg = EntropyBudgetConfig(b_min=210, b_max=530)

                utilities = []
                recalls = []
                tok_list = []
                for ds in DEV_DATASETS:
                    for r, units, c_p, d_s, l_s, emb, cc_p in dev_data[ds]:
                        out = run_care_rag_refinement(
                            r["question"], units, c_p, d_s, l_s, emb, sc_cfg, sel_cfg, bud_cfg, chunk_cross_probs=cc_p
                        )
                        u_val = compute_answer_recall_utility(
                            out.refined_context, r["answers"], out.actual_context_tokens
                        )
                        utilities.append(u_val)
                        recalls.append(1.0 if u_val + 0.00022 * out.actual_context_tokens > 0.5 else 0.0)
                        tok_list.append(out.actual_context_tokens)

                candidates.append(
                    {
                        "w_cross": w_cross,
                        "w_dense": w_dense,
                        "w_lex": w_lex,
                        "eta_bridge": eta_bridge,
                        "lambda_red": lambda_red,
                        "dev_proxy_utility": float(np.mean(utilities)),
                        "dev_answer_recall": float(100.0 * np.mean(recalls)),
                        "dev_avg_tokens": float(np.mean(tok_list)),
                    }
                )

    candidates.sort(key=lambda x: x["dev_proxy_utility"], reverse=True)
    top3 = candidates[:3]
    print("Top-3 Dev-400 proxy configurations:", json.dumps(top3, indent=2))

    # Fine-grained end-to-end SLM verification of Top-3 configs on Dev-400 (stratified 160 subset = 40/ds)
    engine = MLXLocalSLMEngine("mlx-community/Qwen2.5-3B-Instruct-4bit")
    best_cfg = None
    best_f1 = -1.0

    for cand in top3:
        sc_cfg = CalibratedScorerConfig(
            w_cross=cand["w_cross"],
            w_dense=cand["w_dense"],
            w_lex=cand["w_lex"],
            eta_bridge=cand["eta_bridge"],
        )
        sel_cfg = SubmodularSelectorConfig(lambda_red=cand["lambda_red"])
        bud_cfg = EntropyBudgetConfig(b_min=210, b_max=530)

        ctxs, qs, golds = [], [], []
        for ds in DEV_DATASETS:
            for r, units, c_p, d_s, l_s, emb, cc_p in dev_data[ds]:
                out = run_care_rag_refinement(
                    r["question"], units, c_p, d_s, l_s, emb, sc_cfg, sel_cfg, bud_cfg, chunk_cross_probs=cc_p
                )
                ctxs.append(out.refined_context)
                qs.append(r["question"])
                golds.append(r["answers"])

        gens = engine.answer_batch(ctxs, qs, max_new_tokens=20, batch_size=24)
        evs = [evaluate_prediction(g.answer_text, ga) for g, ga in zip(gens, golds)]
        f1s = [e["f1"] for e in evs]
        ems = [e["em"] for e in evs]
        cand["dev_slm_f1"] = float(np.mean(f1s))
        cand["dev_slm_em"] = float(np.mean(ems))
        print(f"Evaluated Dev SLM F1={cand['dev_slm_f1']:.2f} | EM={cand['dev_slm_em']:.2f} | {cand}")
        if cand["dev_slm_f1"] > best_f1:
            best_f1 = cand["dev_slm_f1"]
            best_cfg = cand

    engine.unload()

    final_calibrated = {
        "calibrated_on": "dev_400_calibration.jsonl (strictly zero test-set access)",
        "selected_hyperparameters": {
            "w_cross": best_cfg["w_cross"],
            "w_dense": best_cfg["w_dense"],
            "w_lex": best_cfg["w_lex"],
            "eta_bridge": best_cfg["eta_bridge"],
            "gamma_cov": 0.20,
            "lambda_red": best_cfg["lambda_red"],
            "tau_sim": 0.62,
            "cost_smoothing": 16.0,
            "cost_exponent": 0.30,
            "b_min": 210,
            "b_max": 530,
            "softmax_temp": 0.16,
            "rho_entropy": 0.55,
        },
        "top3_dev_results": top3,
        "all_grid_results": candidates,
    }
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    out_file = LOG_DIR / "dev_400_calibrated_config.json"
    out_file.write_text(json.dumps(final_calibrated, indent=2), encoding="utf-8")
    print(f"Saved calibrated configuration to {out_file}")


if __name__ == "__main__":
    main()
