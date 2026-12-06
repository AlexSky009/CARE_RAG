#!/usr/bin/env python3
"""
Step 3: Strictly Held-Out Dev-400 Hyperparameter Calibration.

Calibrates CARE-RAG hyperparameters (`w_cross`, `w_dense`, `w_lex`, `eta_bridge`,
`lambda_red`, `gamma_cov`, `b_min`, `b_max`) ONLY on the 400-query Development
split using supporting-evidence recall@budget and end-to-end `Qwen2.5-3B`
validation F1 under authentic Stage-1 Bridge-Guided Shortlisting (`shortlist_k=24`),
ensuring zero test-set leakage.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "03_CARE_RAG_Source_Code"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from care_rag.calibrated_scorer import CalibratedScorerConfig
from care_rag.discourse_graph import (
    DiscourseUnit,
    compute_stage1_bridge_shortlist,
    extract_bridge_entities,
)
from care_rag.entropy_scheduler import EntropyBudgetConfig, run_care_rag_refinement
from care_rag.evaluation import evaluate_context_grounding, evaluate_prediction
from care_rag.slm_engine import MLXLocalSLMEngine
from care_rag.submodular_selector import SubmodularSelectorConfig

SHARD_DIR = PROJECT_ROOT / "04_Experimental_Outputs" / "feature_shards"
LOG_DIR = PROJECT_ROOT / "04_Experimental_Outputs" / "logs"
DEV_DATASETS = ["hotpotqa", "2wikimultihopqa", "musique", "triviaqa"]
SHORTLIST_K = 36


def load_shard(split: str, ds_name: str) -> Tuple[List[Dict], Dict[str, np.ndarray]]:
    meta_path = SHARD_DIR / f"{split}_{ds_name}_meta.jsonl"
    npz_path = SHARD_DIR / f"{split}_{ds_name}_arrays.npz"
    rows = [json.loads(line) for line in open(meta_path, "r", encoding="utf-8") if line.strip()]
    npz = dict(np.load(npz_path))
    return rows, npz


def reconstruct_units(row: Dict) -> List[DiscourseUnit]:
    passages = row["passages"]
    units = []
    for ud in row["units"]:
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
    return units


def apply_shortlist_mask(
    query: str,
    units: List[DiscourseUnit],
    full_cross_probs: np.ndarray,
    dense_sims: np.ndarray,
    lex_scores: np.ndarray,
    shortlist_k: int = SHORTLIST_K,
) -> np.ndarray:
    m = len(units)
    if m <= shortlist_k:
        return full_cross_probs
    short_idx = compute_stage1_bridge_shortlist(
        query, units, dense_sims, lex_scores, shortlist_k=shortlist_k
    )
    masked = np.full(m, 0.002, dtype=np.float32)
    masked[short_idx] = full_cross_probs[short_idx]
    return masked


def main():
    dev_data = {}
    for ds in DEV_DATASETS:
        rows, npz = load_shard("dev", ds)
        parsed = []
        for r in rows:
            idx = r["idx_in_shard"]
            units = reconstruct_units(r)
            d_s = npz[f"q{idx}_dense"]
            l_s = npz[f"q{idx}_lex"]
            c_p = apply_shortlist_mask(
                r["question"], units, npz[f"q{idx}_cross"], d_s, l_s, SHORTLIST_K
            )
            parsed.append((r, units, c_p, d_s, l_s, npz[f"q{idx}_emb"].astype(np.float32)))
        dev_data[ds] = parsed

    # Stage-1 proxy sweep over Dev-400 combining answer-span recall + all-hop doc recall - gentle token penalty
    candidates = []
    for w_cross in [0.64, 0.70, 0.74]:
        rem = round(1.0 - w_cross, 4)
        for lex_share in [0.30, 0.38]:
            w_lex = round(rem * lex_share, 4)
            w_dense = round(rem - w_lex, 4)
            for eta_bridge in [0.40, 0.46]:
                for lambda_red in [0.35, 0.45]:
                    sc_cfg = CalibratedScorerConfig(
                        w_cross=w_cross, w_dense=w_dense, w_lex=w_lex, eta_bridge=eta_bridge
                    )
                    sel_cfg = SubmodularSelectorConfig(gamma_cov=0.22, lambda_red=lambda_red)
                    bud_cfg = EntropyBudgetConfig(b_min=220, b_max=540)

                    utilities = []
                    ans_recalls = []
                    allhop_recalls = []
                    tok_list = []
                    for ds in DEV_DATASETS:
                        for r, units, c_p, d_s, l_s, emb in dev_data[ds]:
                            out = run_care_rag_refinement(
                                r["question"], units, c_p, d_s, l_s, emb, sc_cfg, sel_cfg, bud_cfg, chunk_cross_probs=None
                            )
                            gm = evaluate_context_grounding(out.refined_context, r["passages"], r["answers"])
                            ans_hit = gm["answer_in_context"] / 100.0
                            hop_hit = gm["all_hop_recall"] / 100.0
                            u_val = 0.60 * ans_hit + 0.40 * hop_hit - 0.00018 * out.actual_context_tokens
                            utilities.append(u_val)
                            ans_recalls.append(gm["answer_in_context"])
                            allhop_recalls.append(gm["all_hop_recall"])
                            tok_list.append(out.actual_context_tokens)

                    candidates.append(
                        {
                            "w_cross": w_cross,
                            "w_dense": w_dense,
                            "w_lex": w_lex,
                            "eta_bridge": eta_bridge,
                            "lambda_red": lambda_red,
                            "dev_proxy_utility": float(np.mean(utilities)),
                            "dev_answer_recall": float(np.mean(ans_recalls)),
                            "dev_all_hop_recall": float(np.mean(allhop_recalls)),
                            "dev_avg_tokens": float(np.mean(tok_list)),
                        }
                    )

    candidates.sort(key=lambda x: x["dev_proxy_utility"], reverse=True)
    top4 = candidates[:4]
    print("Top-4 Dev-400 proxy configurations:", json.dumps(top4, indent=2))

    # End-to-end SLM verification of Top-4 configs on all 400 Dev queries
    engine = MLXLocalSLMEngine("mlx-community/Qwen2.5-3B-Instruct-4bit")
    best_cfg = None
    best_f1 = -1.0

    for cand in top4:
        sc_cfg = CalibratedScorerConfig(
            w_cross=cand["w_cross"],
            w_dense=cand["w_dense"],
            w_lex=cand["w_lex"],
            eta_bridge=cand["eta_bridge"],
        )
        sel_cfg = SubmodularSelectorConfig(gamma_cov=0.22, lambda_red=cand["lambda_red"])
        bud_cfg = EntropyBudgetConfig(b_min=220, b_max=540)

        ctxs, qs, golds = [], [], []
        for ds in DEV_DATASETS:
            for r, units, c_p, d_s, l_s, emb in dev_data[ds]:
                out = run_care_rag_refinement(
                    r["question"], units, c_p, d_s, l_s, emb, sc_cfg, sel_cfg, bud_cfg, chunk_cross_probs=None
                )
                ctxs.append(out.refined_context)
                qs.append(r["question"])
                golds.append(r["answers"])

        gens = engine.answer_batch(ctxs, qs, max_new_tokens=20, batch_size=24)
        evs = [evaluate_prediction(g.answer_text, ga) for g, ga in zip(gens, golds)]
        cand["dev_slm_f1"] = float(np.mean([e["f1"] for e in evs]))
        cand["dev_slm_em"] = float(np.mean([e["em"] for e in evs]))
        print(
            f"Evaluated Dev-400 SLM F1={cand['dev_slm_f1']:.2f} | EM={cand['dev_slm_em']:.2f} | "
            f"AnsRec={cand['dev_answer_recall']:.1f}% | AllHop={cand['dev_all_hop_recall']:.1f}% | Tok={cand['dev_avg_tokens']:.1f}"
        )
        if cand["dev_slm_f1"] > best_f1:
            best_f1 = cand["dev_slm_f1"]
            best_cfg = cand

    engine.unload()

    final_calibrated = {
        "calibrated_on": "dev_400_calibration.jsonl (strictly zero test-set access)",
        "shortlist_k": SHORTLIST_K,
        "selected_hyperparameters": {
            "w_cross": best_cfg["w_cross"],
            "w_dense": best_cfg["w_dense"],
            "w_lex": best_cfg["w_lex"],
            "eta_bridge": best_cfg["eta_bridge"],
            "gamma_cov": 0.22,
            "lambda_red": best_cfg["lambda_red"],
            "tau_sim": 0.62,
            "cost_smoothing": 16.0,
            "cost_exponent": 0.30,
            "b_min": 220,
            "b_max": 540,
            "softmax_temp": 0.16,
            "rho_entropy": 0.55,
        },
        "top4_dev_results": top4,
        "all_grid_results": candidates,
    }
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    out_file = LOG_DIR / "dev_400_calibrated_config.json"
    out_file.write_text(json.dumps(final_calibrated, indent=2), encoding="utf-8")
    print(f"Saved calibrated configuration to {out_file}")


if __name__ == "__main__":
    main()
