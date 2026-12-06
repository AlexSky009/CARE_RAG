"""
Module 4 (EBUS): Normalized Shannon-Entropy Dynamic Token Budgeting and
Cluster-Header Deduplicated, Coreference-Grounded Coherence-Preserving U-Scheduling.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple
import numpy as np

from .discourse_graph import DiscourseUnit
from .calibrated_scorer import CalibratedScorerConfig, compute_calibrated_relevance
from .submodular_selector import (
    SubmodularSelectorConfig,
    compute_subset_token_cost,
    select_submodular_evidence_set,
)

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
    b_min: int = 220
    b_max: int = 540
    fixed_budget_fallback: int = 340
    softmax_temp: float = 0.16
    entropy_top_m: int = 24
    rho_entropy: float = 0.55
    use_dynamic_budget: bool = True
    use_u_schedule: bool = True
    deduplicate_cluster_headers: bool = True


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

    cue_hits = len(_MULTIHOP_CUE_RE.findall(q_clean))
    possessive_chains = len(re.findall(r"(?:'s\b|\bof\s+the\b|\bby\s+the\b)", q_clean.lower()))
    len_factor = min(1.0, max(0.0, (len(words) - 7.0) / 18.0))
    syntax_score = min(1.0, 0.28 * cue_hits + 0.22 * possessive_chains + 0.35 * len_factor)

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
        return sorted(selected_indices, key=lambda idx: float(rel[idx]), reverse=True)

    doc_clusters: Dict[int, List[int]] = {}
    for idx in selected_indices:
        doc_clusters.setdefault(units[idx].doc_idx, []).append(idx)

    cluster_items: List[Tuple[float, List[int]]] = []
    for doc_id, idxs in doc_clusters.items():
        idxs_sorted = sorted(idxs, key=lambda i: units[i].sent_idx)
        peak_score = max(float(rel[i]) for i in idxs_sorted)
        cluster_items.append((peak_score, idxs_sorted))

    cluster_items.sort(key=lambda pair: pair[0], reverse=True)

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


def render_scheduled_units(
    ordered_indices: Sequence[int],
    units: Sequence[DiscourseUnit],
    use_u_schedule: bool = True,
    deduplicate_cluster_headers: bool = True,
) -> str:
    """
    Renders scheduled units into the refined prompt string C*:
      - Contiguous units belonging to the same document cluster share a single
        `[Title]` header (`[Title] sent_1 sent_2 ...`), eliminating redundant
        title repetition and preserving natural paragraph flow.
      - If a document's lead sentence (`sent_idx == 0`) was NOT selected and the
        cluster's first selected sentence begins with an anaphoric pronoun
        (`has_anaphora_repair == True`), injects the compact lead subject-predicate
        gloss `(Gloss)` extracted by CEBP so downstream quantized SLMs never face
        detached orphan pronouns.
    """
    if not ordered_indices:
        return ""

    first_u = units[int(ordered_indices[0])]
    has_title_prefix = first_u.prompt_text.startswith("[")
    if not (use_u_schedule and deduplicate_cluster_headers and has_title_prefix):
        return "\n".join(units[int(i)].prompt_text for i in ordered_indices)

    doc_has_lead = {units[int(i)].doc_idx for i in ordered_indices if units[int(i)].sent_idx == 0}

    lines: List[str] = []
    cur_doc = -1
    cur_title = ""
    cur_sents: List[str] = []

    for idx in ordered_indices:
        u = units[int(idx)]
        sent_txt = u.raw_sentence
        if u.doc_idx != cur_doc:
            if cur_sents:
                lines.append(f"[{cur_title}] " + " ".join(cur_sents))
            cur_doc = u.doc_idx
            cur_title = u.title
            if u.has_anaphora_repair and (u.doc_idx not in doc_has_lead):
                m_gl = re.match(r"^\[[^\]]*\|\s*([^\]]+)\]\s*(.*)$", u.scoring_text)
                if m_gl:
                    sent_txt = f"({m_gl.group(1)}) {m_gl.group(2)}"
            cur_sents = [sent_txt]
        else:
            cur_sents.append(sent_txt)

    if cur_sents:
        lines.append(f"[{cur_title}] " + " ".join(cur_sents))

    return "\n".join(lines)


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
    bridge_gate = float(np.clip(0.45 + 0.65 * (0.50 * h_raw + 0.50 * xi_init), 0.35, 1.0))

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

    dedup_active = (
        selector_cfg.deduplicate_cluster_headers
        and budget_cfg.deduplicate_cluster_headers
        and budget_cfg.use_u_schedule
        and units[0].prompt_text.startswith("[")
    )
    eff_sel_cfg = SubmodularSelectorConfig(
        gamma_cov=selector_cfg.gamma_cov,
        lambda_red=selector_cfg.lambda_red,
        tau_sim=selector_cfg.tau_sim,
        doc_sat_threshold=selector_cfg.doc_sat_threshold,
        doc_sat_exponent=selector_cfg.doc_sat_exponent,
        cost_smoothing=selector_cfg.cost_smoothing,
        cost_exponent=selector_cfg.cost_exponent,
        early_stop_ratio=selector_cfg.early_stop_ratio,
        min_units=selector_cfg.min_units,
        max_units=selector_cfg.max_units,
        top_coverage_pool=selector_cfg.top_coverage_pool,
        use_submodular_penalty=selector_cfg.use_submodular_penalty,
        use_cost_normalization=selector_cfg.use_cost_normalization,
        deduplicate_cluster_headers=dedup_active,
    )

    selected = select_submodular_evidence_set(
        units=units,
        relevance_scores=rel_scores,
        unit_embeddings=unit_embeddings,
        token_budget=budget_tokens,
        cfg=eff_sel_cfg,
        enforce_early_stop=budget_cfg.use_dynamic_budget,
    )

    ordered = schedule_coherent_u_order(
        selected_indices=selected,
        units=units,
        relevance_scores=rel_scores,
        use_u_schedule=budget_cfg.use_u_schedule,
    )

    refined_context = render_scheduled_units(
        ordered_indices=ordered,
        units=units,
        use_u_schedule=budget_cfg.use_u_schedule,
        deduplicate_cluster_headers=dedup_active,
    )
    actual_tokens = compute_subset_token_cost(
        ordered, units, deduplicate_headers=dedup_active
    )

    return RefinementOutput(
        refined_context=refined_context,
        selected_indices=selected,
        ordered_indices=ordered,
        allocated_budget=budget_tokens,
        actual_context_tokens=actual_tokens,
        normalized_entropy=h_norm,
        structural_complexity=xi,
    )
