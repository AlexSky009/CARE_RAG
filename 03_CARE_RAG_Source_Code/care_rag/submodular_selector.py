"""
Module 3 (SFLS): Cost-Normalized Submodular Facility-Location Set Selection
with C1-Smooth Concave Document-Cluster Saturation, Cluster-Header Amortized
Knapsack Costs, CELF Lazy Evaluation, and Exact Branch-and-Bound Verification.
"""

from __future__ import annotations

import heapq
import re
from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Set, Tuple
import numpy as np

from .discourse_graph import DiscourseUnit

_WORD_RE = re.compile(r"[a-z0-9]+")


@dataclass
class SubmodularSelectorConfig:
    gamma_cov: float = 0.22
    lambda_red: float = 0.35
    tau_sim: float = 0.62
    doc_sat_threshold: float = 1.50
    doc_sat_exponent: float = 0.55
    cost_smoothing: float = 16.0
    cost_exponent: float = 0.30
    early_stop_ratio: float = 0.18
    min_units: int = 3
    max_units: int = 16
    top_coverage_pool: int = 24
    use_submodular_penalty: bool = True
    use_cost_normalization: bool = True
    deduplicate_cluster_headers: bool = True


def _raw_word_set(sentence: str) -> Set[str]:
    return {w for w in _WORD_RE.findall(sentence.lower()) if len(w) >= 3}


def concave_doc_cluster_utility(
    mass: float,
    threshold: float = 1.50,
    exponent: float = 0.55,
    enabled: bool = True,
) -> float:
    """
    C^1-smooth, strictly increasing, globally concave intra-document utility phi_doc(x):
      phi_doc(x) = x                                            for 0 <= x <= mu_d
      phi_doc(x) = mu_d + ((1 + x - mu_d)^beta_d - 1) / beta_d  for x > mu_d
    Preserves 100% linear utility on the first 1-2 sentences of each document while
    inducing submodular diminishing returns on excessive intra-document repetition.
    """
    x = max(0.0, float(mass))
    if (not enabled) or exponent >= 0.999 or x <= threshold:
        return x
    beta = max(0.05, min(0.999, float(exponent)))
    return float(threshold + (((1.0 + x - threshold) ** beta) - 1.0) / beta)


def build_similarity_and_coverage_matrices(
    units: Sequence[DiscourseUnit],
    relevance_scores: np.ndarray,
    unit_embeddings: np.ndarray,
    cfg: SubmodularSelectorConfig,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Constructs:
      - `dense_sim`: L2-normalized pairwise cosine similarity on sentence bodies
      - `psi_ex_sq`: Unit-scaled soft-hinge squared clone matrix ((max(0, sim_eff - tau)/(1 - tau))^2)
      - `cov_indices`: Top-`k_cov` target indices U_cov for Facility-Location coverage
      - `cov_weights`: Normalized salience weights w_k >= 0 summing to 1
    """
    m = len(units)
    rel = np.asarray(relevance_scores, dtype=np.float64)
    emb = np.asarray(unit_embeddings, dtype=np.float64)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    emb_norm = emb / np.maximum(norms, 1e-8)
    dense_sim = np.clip(emb_norm @ emb_norm.T, -1.0, 1.0)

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

    scale_denom = max(1.0 - cfg.tau_sim, 1e-4)
    psi_ex = np.maximum(0.0, eff_sim - cfg.tau_sim) / scale_denom
    np.fill_diagonal(psi_ex, 0.0)
    psi_ex_sq = psi_ex ** 2

    k_cov = min(m, cfg.top_coverage_pool)
    cov_indices = np.argsort(-rel)[:k_cov]
    med_rel = float(np.median(rel))
    cov_weights = np.maximum(0.0, rel[cov_indices] - 0.85 * med_rel)
    if np.sum(cov_weights) > 1e-8:
        cov_weights = cov_weights / np.sum(cov_weights)
    else:
        cov_weights = np.full(k_cov, 1.0 / max(1, k_cov))

    return dense_sim, psi_ex_sq, cov_indices, cov_weights


def evaluate_submodular_objective(
    subset: Iterable[int],
    relevance_scores: np.ndarray,
    dense_sim: np.ndarray,
    psi_ex_sq: np.ndarray,
    cov_indices: np.ndarray,
    cov_weights: np.ndarray,
    gamma_cov: float,
    lambda_red: float,
    units: Sequence[DiscourseUnit] | None = None,
    doc_sat_threshold: float = 1.50,
    doc_sat_exponent: float = 0.55,
    use_doc_saturation: bool = False,
) -> float:
    """
    Evaluates the exact permutation-invariant set function F_q(S):
      F_q(S) = sum_{d=1}^K phi_doc( sum_{i in S cap U_d} r_i )
               + gamma_cov * sum_{k in U_cov} w_k max_{j in S} <e_k, e_j>_+
               - lambda_red * sum_{{i, j} subseteq S} psi_ex(u_i, u_j)^2
    """
    sel = list(dict.fromkeys(int(i) for i in subset))
    if not sel:
        return 0.0

    rel = np.asarray(relevance_scores, dtype=np.float64)
    if use_doc_saturation and units is not None:
        doc_masses: Dict[int, float] = {}
        for idx in sel:
            d_id = units[idx].doc_idx
            doc_masses[d_id] = doc_masses.get(d_id, 0.0) + max(0.0, float(rel[idx]))
        mod_term = sum(
            concave_doc_cluster_utility(m_val, doc_sat_threshold, doc_sat_exponent, True)
            for m_val in doc_masses.values()
        )
    else:
        mod_term = float(np.sum(rel[sel]))

    cov_term = 0.0
    if gamma_cov > 0.0 and len(cov_indices) > 0:
        sub_sim = np.maximum(0.0, dense_sim[np.ix_(cov_indices, sel)])
        max_cov = np.max(sub_sim, axis=1)
        cov_term = gamma_cov * float(np.dot(cov_weights, max_cov))

    red_term = 0.0
    if lambda_red > 0.0 and len(sel) >= 2:
        pair_mat = psi_ex_sq[np.ix_(sel, sel)]
        red_term = lambda_red * float(np.sum(np.triu(pair_mat, k=1)))

    return mod_term + cov_term - red_term


def compute_exact_marginal_gain(
    cand: int,
    selected: Sequence[int],
    current_cov_max: np.ndarray,
    relevance_scores: np.ndarray,
    dense_sim: np.ndarray,
    psi_ex_sq: np.ndarray,
    cov_indices: np.ndarray,
    cov_weights: np.ndarray,
    gamma_cov: float,
    lambda_red: float,
    current_doc_mass: float = 0.0,
    doc_sat_threshold: float = 1.50,
    doc_sat_exponent: float = 0.55,
    use_doc_saturation: bool = False,
) -> float:
    """
    Computes exact marginal gain Delta F_q(cand | S) = F_q(S U {cand}) - F_q(S),
    strictly matching `evaluate_submodular_objective` to machine precision (1e-12).
    """
    r_c = max(0.0, float(relevance_scores[cand]))
    if use_doc_saturation:
        gain = concave_doc_cluster_utility(
            current_doc_mass + r_c, doc_sat_threshold, doc_sat_exponent, True
        ) - concave_doc_cluster_utility(
            current_doc_mass, doc_sat_threshold, doc_sat_exponent, True
        )
    else:
        gain = float(relevance_scores[cand])

    if gamma_cov > 0.0 and len(cov_indices) > 0:
        cand_cov = np.maximum(0.0, dense_sim[cov_indices, cand])
        inc_cov = np.maximum(0.0, cand_cov - current_cov_max)
        gain += gamma_cov * float(np.dot(cov_weights, inc_cov))
    if lambda_red > 0.0 and selected:
        gain -= lambda_red * float(np.sum(psi_ex_sq[cand, selected]))
    return gain


def compute_subset_token_cost(
    subset: Sequence[int],
    units: Sequence[DiscourseUnit],
    deduplicate_headers: bool = True,
) -> int:
    """Computes exact rendered token cost of a subset under cluster-header deduplication."""
    seen_docs: Set[int] = set()
    total = 0
    for idx in subset:
        u = units[int(idx)]
        already = u.doc_idx in seen_docs
        total += u.marginal_tokens(already, deduplicate_headers=deduplicate_headers)
        seen_docs.add(u.doc_idx)
    return total


def select_submodular_evidence_set(
    units: Sequence[DiscourseUnit],
    relevance_scores: np.ndarray,
    unit_embeddings: np.ndarray,
    token_budget: int,
    cfg: SubmodularSelectorConfig | None = None,
    enforce_early_stop: bool = True,
) -> List[int]:
    """
    Maximizes the submodular objective F_q(S) under knapsack token budget
    via CELF-accelerated cost-normalized greedy selection with cluster-header
    amortized marginal costs and concave intra-document saturation.
    """
    if cfg is None:
        cfg = SubmodularSelectorConfig()

    m = len(units)
    if m == 0 or token_budget <= 0:
        return []

    rel = np.asarray(relevance_scores, dtype=np.float64)
    dense_sim, psi_ex_sq, cov_indices, cov_weights = build_similarity_and_coverage_matrices(
        units, rel, unit_embeddings, cfg
    )
    k_cov = len(cov_indices)
    current_cov_max = np.zeros(k_cov, dtype=np.float64)

    kappa = cfg.cost_exponent if cfg.use_cost_normalization else 0.0
    gamma_cov = cfg.gamma_cov if cfg.use_submodular_penalty else 0.0
    lambda_red = cfg.lambda_red if cfg.use_submodular_penalty else 0.0
    use_doc_sat = cfg.use_submodular_penalty
    dedup_hdr = cfg.deduplicate_cluster_headers

    selected: List[int] = []
    open_docs: Set[int] = set()
    doc_masses: Dict[int, float] = {}
    used_tokens = 0
    first_step_gain = None

    heap: List[Tuple[float, int, int, bool, float]] = []
    for cand in range(m):
        c_cand = units[cand].marginal_tokens(False, deduplicate_headers=dedup_hdr)
        gain = compute_exact_marginal_gain(
            cand,
            [],
            current_cov_max,
            rel,
            dense_sim,
            psi_ex_sq,
            cov_indices,
            cov_weights,
            gamma_cov,
            lambda_red,
            current_doc_mass=0.0,
            doc_sat_threshold=cfg.doc_sat_threshold,
            doc_sat_exponent=cfg.doc_sat_exponent,
            use_doc_saturation=use_doc_sat,
        )
        denom = (float(c_cand) + cfg.cost_smoothing) ** kappa
        prio = gain / max(denom, 1e-8)
        heapq.heappush(heap, (-prio, cand, 0, False, gain))

    step = 0
    in_selected: Set[int] = set()

    while heap and len(selected) < cfg.max_units:
        best_cand = -1
        best_gain = -1e18

        while heap:
            neg_prio, cand, eval_step, was_open, cached_gain = heapq.heappop(heap)
            if cand in in_selected:
                continue

            d_id = units[cand].doc_idx
            is_open_now = d_id in open_docs
            c_cand = units[cand].marginal_tokens(is_open_now, deduplicate_headers=dedup_hdr)

            if selected and (used_tokens + c_cand > token_budget):
                continue

            if eval_step == step and was_open == is_open_now:
                best_cand = cand
                best_gain = cached_gain
                break

            new_gain = compute_exact_marginal_gain(
                cand,
                selected,
                current_cov_max,
                rel,
                dense_sim,
                psi_ex_sq,
                cov_indices,
                cov_weights,
                gamma_cov,
                lambda_red,
                current_doc_mass=doc_masses.get(d_id, 0.0),
                doc_sat_threshold=cfg.doc_sat_threshold,
                doc_sat_exponent=cfg.doc_sat_exponent,
                use_doc_saturation=use_doc_sat,
            )
            denom = (float(c_cand) + cfg.cost_smoothing) ** kappa
            new_prio = new_gain / max(denom, 1e-8)
            heapq.heappush(heap, (-new_prio, cand, step, is_open_now, new_gain))

        if best_cand < 0:
            break

        if first_step_gain is None:
            first_step_gain = max(best_gain, 1e-6)

        if (
            enforce_early_stop
            and len(selected) >= cfg.min_units
            and best_gain < cfg.early_stop_ratio * first_step_gain
        ):
            break

        if best_gain <= 0.0 and len(selected) >= cfg.min_units:
            break

        best_doc = units[best_cand].doc_idx
        is_open_now = best_doc in open_docs
        c_best = units[best_cand].marginal_tokens(is_open_now, deduplicate_headers=dedup_hdr)
        newly_opened_doc = not is_open_now

        selected.append(best_cand)
        in_selected.add(best_cand)
        open_docs.add(best_doc)
        doc_masses[best_doc] = doc_masses.get(best_doc, 0.0) + max(0.0, float(rel[best_cand]))
        used_tokens += c_best
        step += 1

        if gamma_cov > 0.0 and k_cov > 0:
            current_cov_max = np.maximum(
                current_cov_max, np.maximum(0.0, dense_sim[cov_indices, best_cand])
            )

        if newly_opened_doc and dedup_hdr and kappa > 0.0:
            for sib in range(m):
                if sib not in in_selected and units[sib].doc_idx == best_doc:
                    c_sib = units[sib].marginal_tokens(True, deduplicate_headers=True)
                    if used_tokens + c_sib <= token_budget:
                        g_sib = compute_exact_marginal_gain(
                            sib,
                            selected,
                            current_cov_max,
                            rel,
                            dense_sim,
                            psi_ex_sq,
                            cov_indices,
                            cov_weights,
                            gamma_cov,
                            lambda_red,
                            current_doc_mass=doc_masses.get(best_doc, 0.0),
                            doc_sat_threshold=cfg.doc_sat_threshold,
                            doc_sat_exponent=cfg.doc_sat_exponent,
                            use_doc_saturation=use_doc_sat,
                        )
                        p_sib = g_sib / max((float(c_sib) + cfg.cost_smoothing) ** kappa, 1e-8)
                        heapq.heappush(heap, (-p_sib, sib, step, True, g_sib))

    return selected


def solve_exact_submodular_knapsack(
    units: Sequence[DiscourseUnit],
    relevance_scores: np.ndarray,
    unit_embeddings: np.ndarray,
    token_budget: int,
    cfg: SubmodularSelectorConfig | None = None,
    max_candidates: int = 20,
    max_nodes: int = 35000,
) -> Tuple[List[int], float, bool]:
    """
    Exact Branch-and-Bound combinatorial solver for maximizing F_q(S) subject to
    exact token knapsack cost <= token_budget and |S| <= cfg.max_units over the
    top-`max_candidates` units.

    Because concave document-cluster utility, facility-location coverage, and
    negative quadratic clone penalty all satisfy diminishing marginal returns:
      F_q(S U T) <= F_q(S) + sum_{v in T} max(0, Delta F_q(v | S)),
    Dantzig's O(|R_rem| log |R_rem|) fractional knapsack bound over optimistic
    token costs c_min(v) is strictly admissible!
    """
    if cfg is None:
        cfg = SubmodularSelectorConfig()
    m = len(units)
    if m == 0 or token_budget <= 0:
        return [], 0.0, True

    rel = np.asarray(relevance_scores, dtype=np.float64)
    dense_sim, psi_ex_sq, cov_indices, cov_weights = build_similarity_and_coverage_matrices(
        units, rel, unit_embeddings, cfg
    )
    gamma_cov = cfg.gamma_cov if cfg.use_submodular_penalty else 0.0
    lambda_red = cfg.lambda_red if cfg.use_submodular_penalty else 0.0
    use_doc_sat = cfg.use_submodular_penalty
    dedup_hdr = cfg.deduplicate_cluster_headers

    cand_pool = list(np.argsort(-rel)[: min(m, max_candidates)])

    greedy_sel = select_submodular_evidence_set(
        units, rel, unit_embeddings, token_budget, cfg=cfg, enforce_early_stop=False
    )
    greedy_in_pool = [i for i in greedy_sel if i in set(cand_pool)]
    best_set: List[int] = list(greedy_in_pool)
    best_val: float = evaluate_submodular_objective(
        best_set,
        rel,
        dense_sim,
        psi_ex_sq,
        cov_indices,
        cov_weights,
        gamma_cov,
        lambda_red,
        units=units,
        doc_sat_threshold=cfg.doc_sat_threshold,
        doc_sat_exponent=cfg.doc_sat_exponent,
        use_doc_saturation=use_doc_sat,
    )

    min_costs = {
        i: units[i].marginal_tokens(True, deduplicate_headers=dedup_hdr) for i in cand_pool
    }

    nodes_visited = 0
    truncated = False

    def _fractional_upper_bound(
        cur_val: float,
        cur_sel: List[int],
        cur_doc_masses: Dict[int, float],
        cur_cov_max: np.ndarray,
        rem_start: int,
        rem_budget: int,
        rem_slots: int,
    ) -> float:
        if rem_budget <= 0 or rem_slots <= 0 or rem_start >= len(cand_pool):
            return cur_val
        ratios: List[Tuple[float, float, int]] = []
        for pos in range(rem_start, len(cand_pool)):
            u_idx = cand_pool[pos]
            c_lb = max(1, min_costs[u_idx])
            if c_lb > rem_budget and len(cur_sel) > 0:
                continue
            mg = compute_exact_marginal_gain(
                u_idx,
                cur_sel,
                cur_cov_max,
                rel,
                dense_sim,
                psi_ex_sq,
                cov_indices,
                cov_weights,
                gamma_cov,
                lambda_red,
                current_doc_mass=cur_doc_masses.get(units[u_idx].doc_idx, 0.0),
                doc_sat_threshold=cfg.doc_sat_threshold,
                doc_sat_exponent=cfg.doc_sat_exponent,
                use_doc_saturation=use_doc_sat,
            )
            if mg > 1e-9:
                ratios.append((mg / float(c_lb), mg, c_lb))
        if not ratios:
            return cur_val
        ratios.sort(key=lambda x: x[0], reverse=True)
        ub = cur_val
        b_left = float(rem_budget)
        slots_left = rem_slots
        for _, mg, c_lb in ratios:
            if slots_left <= 0 or b_left <= 0.0:
                break
            if c_lb <= b_left:
                ub += mg
                b_left -= c_lb
                slots_left -= 1
            else:
                ub += mg * (b_left / float(c_lb))
                break
        return ub

    def _dfs(
        pos: int,
        cur_sel: List[int],
        cur_docs: Set[int],
        cur_doc_masses: Dict[int, float],
        cur_val: float,
        cur_tokens: int,
        cur_cov_max: np.ndarray,
    ) -> None:
        nonlocal best_val, best_set, nodes_visited, truncated
        if truncated:
            return
        nodes_visited += 1
        if nodes_visited > max_nodes:
            truncated = True
            return

        if cur_val > best_val + 1e-9:
            best_val = cur_val
            best_set = list(cur_sel)

        if pos >= len(cand_pool) or len(cur_sel) >= cfg.max_units:
            return

        rem_budget = token_budget - cur_tokens
        ub = _fractional_upper_bound(
            cur_val,
            cur_sel,
            cur_doc_masses,
            cur_cov_max,
            pos,
            rem_budget,
            cfg.max_units - len(cur_sel),
        )
        if ub <= best_val + 1e-7:
            return

        u_idx = cand_pool[pos]
        d_id = units[u_idx].doc_idx
        was_open = d_id in cur_docs
        c_u = units[u_idx].marginal_tokens(was_open, deduplicate_headers=dedup_hdr)

        if (not cur_sel) or (cur_tokens + c_u <= token_budget):
            mg = compute_exact_marginal_gain(
                u_idx,
                cur_sel,
                cur_cov_max,
                rel,
                dense_sim,
                psi_ex_sq,
                cov_indices,
                cov_weights,
                gamma_cov,
                lambda_red,
                current_doc_mass=cur_doc_masses.get(d_id, 0.0),
                doc_sat_threshold=cfg.doc_sat_threshold,
                doc_sat_exponent=cfg.doc_sat_exponent,
                use_doc_saturation=use_doc_sat,
            )
            if mg > 0.0 or not cur_sel:
                next_cov = (
                    np.maximum(cur_cov_max, np.maximum(0.0, dense_sim[cov_indices, u_idx]))
                    if (gamma_cov > 0.0 and len(cov_indices) > 0)
                    else cur_cov_max
                )
                next_docs = set(cur_docs)
                next_docs.add(d_id)
                next_masses = dict(cur_doc_masses)
                next_masses[d_id] = next_masses.get(d_id, 0.0) + max(0.0, float(rel[u_idx]))
                cur_sel.append(u_idx)
                _dfs(pos + 1, cur_sel, next_docs, next_masses, cur_val + mg, cur_tokens + c_u, next_cov)
                cur_sel.pop()

        _dfs(pos + 1, cur_sel, cur_docs, cur_doc_masses, cur_val, cur_tokens, cur_cov_max)

    init_cov = np.zeros(len(cov_indices), dtype=np.float64)
    _dfs(0, [], set(), {}, 0.0, 0, init_cov)
    return best_set, float(best_val), (not truncated)
