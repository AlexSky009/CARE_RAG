"""
Module 4 (EBUS): Normalized Shannon-Entropy Dynamic Token Budgeting and
Intra-Passage Coherence-Preserving U-Shaped Scheduling.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple
import numpy as np

from .discourse_graph import DiscourseUnit
from .calibrated_scorer import CalibratedScorerConfig, compute_calibrated_relevance
from .submodular_selector import SubmodularSelectorConfig, select_submodular_evidence_set

_MULTIHOP_CUE_RE = re.compile(
    r"\b(?:both|same|older|younger|earlier|later|taller|shorter|larger|smaller|"
    r"longer|before|after|between|common|share|shared|also|either|neither|"
    r"grandfather|grandmother|father|mother|husband|wife|spouse|brother|sister|"
    r"son|daughter|founder|director|composer|author|creator|born|died|"
    r"headquartered|located\s+in\s+the\s+same)\b",
    flags=re.IGNORECASE,
)


@dataclass
class EntropyBudgetConfig:
    b_min: int = 210
    b_max: int = 530
    fixed_budget_fallback: int = 350
    softmax_temp: float = 0.16
    entropy_top_m: int = 24
    rho_entropy: float = 0.55
    use_dynamic_budget: bool = True
    use_u_schedule: bool = True


@dataclass
class RefinementOutput:
    refined_context: str
    selected_indices: List[int]
    ordered_indices: List[int]
    allocated_budget: int
    actual_context_tokens: int
    normalized_entropy: float
    structural_complexity: float


def compute_structural_query_complexity(
    query: str,
    units: Sequence[DiscourseUnit],
    relevance_scores: np.ndarray,
) -> float:
    """
    Estimates multi-hop structural demand xi(q) in [0, 1] by combining lexical
    relational composition cues with document-level evidence dispersion among
    the top-ranked candidate units.
    """
    q_clean = (query or "").strip()
    words = q_clean.split()

    # 1. Relational / comparative / chained possessive cues
    cue_hits = len(_MULTIHOP_CUE_RE.findall(q_clean))
    possessive_chains = len(re.findall(r"(?:'s\b|\bof\s+the\b|\bby\s+the\b)", q_clean.lower()))
    len_factor = min(1.0, max(0.0, (len(words) - 7.0) / 18.0))
    syntax_score = min(1.0, 0.28 * cue_hits + 0.22 * possessive_chains + 0.35 * len_factor)

    # 2. Top-k document dispersion: if top-6 candidates span many distinct passages,
    #    answering requires cross-document synthesis rather than single-passage lookup.
    if len(units) >= 2 and len(relevance_scores) == len(units):
        top_k = min(6, len(units))
        top_idx = np.argsort(-relevance_scores)[:top_k]
        distinct_docs = len({units[i].doc_idx for i in top_idx})
        doc_dispersion = min(1.0, max(0.0, (distinct_docs - 1.0) / 3.5))
    else:
        doc_dispersion = 0.0

    return float(np.clip(0.52 * syntax_score + 0.48 * doc_dispersion, 0.0, 1.0))


def compute_entropy_token_budget(
    query: str,
    units: Sequence[DiscourseUnit],
    relevance_scores: np.ndarray,
    cfg: EntropyBudgetConfig | None = None,
) -> Tuple[int, float, float]:
    """
    Computes dynamic token budget B(q) in [B_min, B_max] via Normalized Shannon
    Entropy H_norm(q) of temperature-scaled candidate relevance and structural
    query complexity xi(q).

    Returns (budget_tokens, h_norm, xi_complexity).
    """
    if cfg is None:
        cfg = EntropyBudgetConfig()

    if not cfg.use_dynamic_budget:
        return cfg.fixed_budget_fallback, 0.5, 0.5

    m = len(units)
    if m <= 1:
        return cfg.b_min, 0.0, 0.0

    rel = np.asarray(relevance_scores, dtype=np.float64)
    m_sub = min(m, cfg.entropy_top_m)
    top_vals = np.sort(rel)[::-1][:m_sub]

    # Temperature-scaled Gibbs distribution over candidate relevance peaks
    scaled = (top_vals - np.max(top_vals)) / max(cfg.softmax_temp, 1e-4)
    probs = np.exp(scaled)
    probs = probs / (np.sum(probs) + 1e-12)

    raw_entropy = -float(np.sum(probs * np.log(probs + 1e-12)))
    h_norm = float(np.clip(raw_entropy / max(math.log(m_sub), 1e-8), 0.0, 1.0))

    xi = compute_structural_query_complexity(query, units, rel)
    demand = cfg.rho_entropy * h_norm + (1.0 - cfg.rho_entropy) * xi

    budget = int(round(cfg.b_min + (cfg.b_max - cfg.b_min) * demand))
    budget = max(cfg.b_min, min(cfg.b_max, budget))
    return budget, h_norm, xi


def schedule_coherent_u_order(
    selected_indices: Sequence[int],
    units: Sequence[DiscourseUnit],
    relevance_scores: np.ndarray,
    use_u_schedule: bool = True,
) -> List[int]:
    """
    Document-Clustered Coherence-Preserving U-Shaped Boundary Scheduler:
    - Groups selected units by source document `doc_idx` and preserves chronological
      `sent_idx` order WITHIN each document so pronoun/temporal flow stays intact.
    - Places highest-utility document clusters alternately at Primacy (head) and
      Recency (tail) boundaries to mitigate SLM Lost-in-the-Middle attention decay.
    """
    if len(selected_indices) <= 1:
        return list(selected_indices)

    rel = np.asarray(relevance_scores, dtype=np.float64)

    if not use_u_schedule:
        # Pure descending relevance order without intra-document coherence or U-anchoring
        return sorted(selected_indices, key=lambda idx: float(rel[idx]), reverse=True)

    doc_clusters: Dict[int, List[int]] = {}
    for idx in selected_indices:
        doc_clusters.setdefault(units[idx].doc_idx, []).append(idx)

    # Sort chronologically within each document
    cluster_items: List[Tuple[float, List[int]]] = []
    for doc_id, idxs in doc_clusters.items():
        idxs_sorted = sorted(idxs, key=lambda i: units[i].sent_idx)
        peak_score = max(float(rel[i]) for i in idxs_sorted)
        cluster_items.append((peak_score, idxs_sorted))

    # Sort clusters descending by peak relevance
    cluster_items.sort(key=lambda pair: pair[0], reverse=True)

    # Place C_(1) at head, C_(2) at tail, C_(3) at second head, C_(4) at second tail...
    head_clusters: List[List[int]] = []
    tail_clusters: List[List[int]] = []
    for rank_i, (_, c_idxs) in enumerate(cluster_items):
        if rank_i % 2 == 0:
            head_clusters.append(c_idxs)
        else:
            tail_clusters.append(c_idxs)

    ordered_clusters = head_clusters + list(reversed(tail_clusters))
    flat_order = [idx for cluster in ordered_clusters for idx in cluster]
    return flat_order


def run_care_rag_refinement(
    query: str,
    units: Sequence[DiscourseUnit],
    cross_probs: np.ndarray,
    dense_sims: np.ndarray,
    lex_scores: np.ndarray,
    unit_embeddings: np.ndarray,
    scorer_cfg: CalibratedScorerConfig | None = None,
    selector_cfg: SubmodularSelectorConfig | None = None,
    budget_cfg: EntropyBudgetConfig | None = None,
    chunk_cross_probs: np.ndarray | None = None,
) -> RefinementOutput:
    """End-to-end training-free CARE-RAG context refinement pipeline."""
    if scorer_cfg is None:
        scorer_cfg = CalibratedScorerConfig()
    if selector_cfg is None:
        selector_cfg = SubmodularSelectorConfig()
    if budget_cfg is None:
        budget_cfg = EntropyBudgetConfig()

    if len(units) == 0:
        return RefinementOutput(
            refined_context="",
            selected_indices=[],
            ordered_indices=[],
            allocated_budget=0,
            actual_context_tokens=0,
            normalized_entropy=0.0,
            structural_complexity=0.0,
        )

    # First compute unflattened entropy & structural dispersion on raw entailment probabilities
    _, h_raw, xi_init = compute_entropy_token_budget(
        query=query,
        units=units,
        relevance_scores=cross_probs,
        cfg=EntropyBudgetConfig(
            b_min=budget_cfg.b_min,
            b_max=budget_cfg.b_max,
            softmax_temp=budget_cfg.softmax_temp,
            entropy_top_m=budget_cfg.entropy_top_m,
            rho_entropy=budget_cfg.rho_entropy,
            use_dynamic_budget=True,
        ),
    )
    bridge_gate = float(np.clip(0.45 + 0.65 * (0.55 * h_raw + 0.45 * xi_init), 0.35, 1.0))

    rel_scores, _ = compute_calibrated_relevance(
        query=query,
        units=units,
        cross_probs=cross_probs,
        dense_sims=dense_sims,
        lex_scores=lex_scores,
        cfg=scorer_cfg,
        chunk_cross_probs=chunk_cross_probs,
        bridge_gate=bridge_gate,
    )

    if budget_cfg.use_dynamic_budget:
        xi = compute_structural_query_complexity(query, units, rel_scores)
        demand = budget_cfg.rho_entropy * h_raw + (1.0 - budget_cfg.rho_entropy) * xi
        budget_tokens = int(
            round(
                np.clip(
                    budget_cfg.b_min + (budget_cfg.b_max - budget_cfg.b_min) * demand,
                    budget_cfg.b_min,
                    budget_cfg.b_max,
                )
            )
        )
        h_norm = h_raw
    else:
        budget_tokens = budget_cfg.fixed_budget_fallback
        h_norm, xi = 0.5, 0.5

    selected = select_submodular_evidence_set(
        units=units,
        relevance_scores=rel_scores,
        unit_embeddings=unit_embeddings,
        token_budget=budget_tokens,
        cfg=selector_cfg,
        enforce_early_stop=budget_cfg.use_dynamic_budget,
    )

    ordered = schedule_coherent_u_order(
        selected_indices=selected,
        units=units,
        relevance_scores=rel_scores,
        use_u_schedule=budget_cfg.use_u_schedule,
    )

    refined_lines = [units[i].prompt_text for i in ordered]
    refined_context = "\n".join(refined_lines)
    actual_tokens = sum(int(units[i].token_count) for i in ordered)

    return RefinementOutput(
        refined_context=refined_context,
        selected_indices=selected,
        ordered_indices=ordered,
        allocated_budget=budget_tokens,
        actual_context_tokens=actual_tokens,
        normalized_entropy=h_norm,
        structural_complexity=xi,
    )
