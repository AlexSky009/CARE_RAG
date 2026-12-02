"""
Module 3 (SFLS): Token-Cost-Normalized Submodular Facility-Location and
Soft-Hinge Redundancy-Penalized Set Selection.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Sequence, Set
import numpy as np

from .discourse_graph import DiscourseUnit

_WORD_RE = re.compile(r"[a-z0-9]+")


@dataclass
class SubmodularSelectorConfig:
    gamma_cov: float = 0.20
    lambda_red: float = 0.55
    tau_sim: float = 0.62
    cost_smoothing: float = 16.0
    cost_exponent: float = 0.30
    early_stop_ratio: float = 0.14
    min_units: int = 2
    max_units: int = 16
    top_coverage_pool: int = 24
    use_submodular_penalty: bool = True
    use_cost_normalization: bool = True


def _raw_word_set(sentence: str) -> Set[str]:
    return {w for w in _WORD_RE.findall(sentence.lower()) if len(w) >= 3}


def select_submodular_evidence_set(
    units: Sequence[DiscourseUnit],
    relevance_scores: np.ndarray,
    unit_embeddings: np.ndarray,
    token_budget: int,
    cfg: SubmodularSelectorConfig | None = None,
    enforce_early_stop: bool = True,
) -> List[int]:
    """
    Maximizes the regularized submodular objective F_q(S) under knapsack token
    budget sum_{u in S} c(u) <= token_budget via cost-scaled greedy selection:

      F_q(S) = sum_{i in S} r_i
               + gamma_cov * sum_{k in U_cov} w_k max_{j in S} sim(u_k, u_j)
               - lambda_red * sum_{{i,j} subseteq S} max(0, sim_eff(u_i, u_j) - tau_sim)^2

    where sim_eff combines dense cosine similarity (on sentence bodies) with
    lexical Jaccard overlap to catch cross-passage clones with distinct titles.
    """
    if cfg is None:
        cfg = SubmodularSelectorConfig()

    m = len(units)
    if m == 0 or token_budget <= 0:
        return []

    rel = np.asarray(relevance_scores, dtype=np.float64)
    costs = np.array([max(1, int(u.token_count)) for u in units], dtype=np.float64)

    # L2-normalize dense embeddings and compute pairwise cosine similarity matrix
    emb = np.asarray(unit_embeddings, dtype=np.float64)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    emb_norm = emb / np.maximum(norms, 1e-8)
    dense_sim = np.clip(emb_norm @ emb_norm.T, -1.0, 1.0)

    # Combine with raw-sentence lexical Jaccard to detect verbatim cross-document duplicates
    word_sets = [_raw_word_set(u.raw_sentence) for u in units]
    eff_sim = dense_sim.copy()
    for i in range(m):
        wi = word_sets[i]
        if not wi:
            continue
        for j in range(i + 1, m):
            wj = word_sets[j]
            if not wj:
                continue
            jacc = len(wi & wj) / float(len(wi | wj))
            if jacc > 0.45:
                blended = max(eff_sim[i, j], min(1.0, 0.55 * eff_sim[i, j] + 0.65 * jacc))
                eff_sim[i, j] = blended
                eff_sim[j, i] = blended

    # Construct weighted Facility-Location target neighborhood U_cov
    k_cov = min(m, cfg.top_coverage_pool)
    cov_indices = np.argsort(-rel)[:k_cov]
    med_rel = float(np.median(rel))
    cov_weights = np.maximum(0.0, rel[cov_indices] - 0.85 * med_rel)
    if np.sum(cov_weights) > 1e-8:
        cov_weights = cov_weights / np.sum(cov_weights)
    else:
        cov_weights = np.full(k_cov, 1.0 / max(1, k_cov))

    # Track current max coverage similarity max_{j in S} sim(u_k, u_j) for k in U_cov
    current_cov_max = np.zeros(k_cov, dtype=np.float64)

    selected: List[int] = []
    remaining = set(range(m))
    used_tokens = 0.0
    first_step_gain = None

    kappa = cfg.cost_exponent if cfg.use_cost_normalization else 0.0
    gamma_cov = cfg.gamma_cov if cfg.use_submodular_penalty else 0.0
    lambda_red = cfg.lambda_red if cfg.use_submodular_penalty else 0.0

    while remaining and len(selected) < cfg.max_units:
        best_idx = -1
        best_priority = -1e18
        best_raw_gain = -1e18

        for cand in remaining:
            c_cand = costs[cand]
            # Allow first unit even if single sentence slightly exceeds tightest budget
            if selected and (used_tokens + c_cand > token_budget):
                continue

            # 1. Modular relevance gain
            gain = rel[cand]

            # 2. Monotone submodular Facility-Location marginal coverage gain
            if gamma_cov > 0.0:
                cand_sims_to_cov = np.maximum(0.0, dense_sim[cov_indices, cand])
                inc_cov = np.maximum(0.0, cand_sims_to_cov - current_cov_max)
                gain += gamma_cov * float(np.dot(cov_weights, inc_cov))

            # 3. Unit-scaled soft-hinge squared cross-sentence redundancy penalty in [0, 1]
            if lambda_red > 0.0 and selected:
                overlaps = eff_sim[cand, selected]
                scale_denom = max(1.0 - cfg.tau_sim, 1e-4)
                excess = np.maximum(0.0, overlaps - cfg.tau_sim) / scale_denom
                penalty = float(np.sum(excess ** 2)) + 0.65 * float(np.max(excess) ** 2)
                gain -= lambda_red * penalty

            denom = (c_cand + cfg.cost_smoothing) ** kappa
            priority = gain / max(denom, 1e-8)

            if priority > best_priority:
                best_priority = priority
                best_raw_gain = gain
                best_idx = cand

        if best_idx < 0:
            break

        if first_step_gain is None:
            first_step_gain = max(best_raw_gain, 1e-6)

        if (
            enforce_early_stop
            and len(selected) >= cfg.min_units
            and best_raw_gain < cfg.early_stop_ratio * first_step_gain
        ):
            break

        if best_raw_gain <= 0.0 and len(selected) >= cfg.min_units:
            break

        selected.append(best_idx)
        remaining.remove(best_idx)
        used_tokens += costs[best_idx]

        if gamma_cov > 0.0:
            current_cov_max = np.maximum(
                current_cov_max, np.maximum(0.0, dense_sim[cov_indices, best_idx])
            )

    return selected
