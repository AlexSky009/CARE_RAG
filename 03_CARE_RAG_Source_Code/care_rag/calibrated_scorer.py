"""
Module 2 (QCTS): Empirical Rank-Quantile and IQR-Logistic Calibrated
Tri-Signal Evidence Scoring with Self-Contained Noisy-OR Document Priors
and Entailment-or-Bridge Grounding Moderation.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple
import numpy as np
from rank_bm25 import BM25Okapi
from scipy.stats import rankdata

from .discourse_graph import DiscourseUnit, compute_bipartite_entity_bridge_scores

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")
_LEX_STOP = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "in", "on", "at", "of", "for", "to", "from", "by", "with", "about",
    "what", "which", "who", "whom", "whose", "where", "when", "why", "how",
    "did", "do", "does", "had", "has", "have", "and", "or", "that", "this",
}


@dataclass
class CalibratedScorerConfig:
    w_cross: float = 0.74
    w_dense: float = 0.182
    w_lex: float = 0.078
    w_doc_prior: float = 0.22
    eta_bridge: float = 0.46
    neighbor_bonus: float = 0.15
    use_calibration: bool = True
    use_lexical: bool = True
    use_dense: bool = True
    use_bridge: bool = True
    damping_step2: float = 0.50


def _tokenize_lex(text: str) -> List[str]:
    toks = [t.lower() for t in _TOKEN_RE.findall(text)]
    filtered = [t for t in toks if t not in _LEX_STOP and len(t) >= 2]
    return filtered if filtered else (toks if toks else ["_empty_"])


def compute_lexical_bm25_scores(
    query: str,
    units: Sequence[DiscourseUnit],
) -> np.ndarray:
    """
    Computes length-normalized BM25 lexical salience augmented with rare query
    entity/number exact-coverage specificity.
    """
    m = len(units)
    if m == 0:
        return np.zeros(0, dtype=np.float32)

    corpus_tokens = [_tokenize_lex(u.prompt_text) for u in units]
    q_tokens = _tokenize_lex(query)
    bm25 = BM25Okapi(corpus_tokens, k1=1.2, b=0.65)
    raw_bm25 = np.asarray(bm25.get_scores(q_tokens), dtype=np.float64)

    q_rare = [
        t.lower()
        for t in _TOKEN_RE.findall(query)
        if (t[0].isupper() or t.isdigit() or len(t) >= 6) and t.lower() not in _LEX_STOP
    ]
    if q_rare:
        q_rare_set = set(q_rare)
        cov = np.zeros(m, dtype=np.float64)
        for i, u_toks in enumerate(corpus_tokens):
            u_set = set(u_toks)
            cov[i] = len(q_rare_set & u_set) / float(len(q_rare_set))
        raw_bm25 = raw_bm25 + 2.0 * cov

    return raw_bm25.astype(np.float32)


def calibrate_signal_distribution(scores: np.ndarray) -> np.ndarray:
    """
    Maps an arbitrary uncalibrated score vector s in R^M onto a commensurate (0, 1)
    scale by blending empirical rank-quantiles with IQR-standardized logistic z-scores.
    Strictly invariant to positive affine transformations (a * s + c, a > 0).
    """
    s = np.asarray(scores, dtype=np.float64)
    m = len(s)
    if m == 0:
        return np.zeros(0, dtype=np.float64)
    if m == 1 or np.ptp(s) < 1e-9:
        return np.full(m, 0.5, dtype=np.float64)

    ranks = rankdata(s, method="average")
    q_norm = (ranks - 0.5) / float(m)

    med = float(np.median(s))
    q75, q25 = np.percentile(s, [75, 25])
    robust_sigma = max((float(q75 - q25) / 1.349), 0.30 * float(np.std(s)), 1e-6)
    z = np.clip((s - med) / robust_sigma, -8.0, 8.0)
    z_prob = 1.0 / (1.0 + np.exp(-1.15 * z))

    return 0.42 * q_norm + 0.58 * z_prob


def _uncalibrated_normalize(scores: np.ndarray) -> np.ndarray:
    s = np.asarray(scores, dtype=np.float64)
    if len(s) == 0:
        return s
    return np.clip(s, 0.0, None)


def compute_noisy_or_doc_priors(
    units: Sequence[DiscourseUnit],
    unit_cross_probs: np.ndarray,
) -> np.ndarray:
    """
    Derives self-contained passage-level salience priors directly from unit-level
    cross-encoder entailment probabilities via Top-2 damped Noisy-OR pooling:
      s_doc(d) = 1 - (1 - p_{d,(1)}) * (1 - 0.35 * p_{d,(2)})
    Eliminates any separate full-passage cross-encoder pass while preserving
    global document-context inheritance.
    """
    m = len(units)
    if m == 0:
        return np.zeros(0, dtype=np.float64)

    by_doc: Dict[int, List[float]] = {}
    for i, u in enumerate(units):
        by_doc.setdefault(u.doc_idx, []).append(float(unit_cross_probs[i]))

    doc_prior_map: Dict[int, float] = {}
    for doc_id, vals in by_doc.items():
        s_vals = sorted(vals, reverse=True)
        p1 = np.clip(s_vals[0], 0.0, 1.0)
        p2 = np.clip(s_vals[1], 0.0, 1.0) if len(s_vals) >= 2 else 0.0
        doc_prior_map[doc_id] = float(1.0 - (1.0 - p1) * (1.0 - 0.35 * p2))

    return np.array([doc_prior_map[u.doc_idx] for u in units], dtype=np.float64)


def compute_calibrated_relevance(
    query: str,
    units: Sequence[DiscourseUnit],
    cross_probs: np.ndarray,
    dense_sims: np.ndarray,
    lex_scores: np.ndarray,
    cfg: CalibratedScorerConfig | None = None,
    chunk_cross_probs: np.ndarray | None = None,
    bridge_gate: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes calibrated tri-signal relevance r(q, u_i) augmented with self-contained
    passage-level Noisy-OR inheritance, entailment-or-bridge distractor gating,
    local discourse continuation, and two-step entity-bridge propagation.
    """
    if cfg is None:
        cfg = CalibratedScorerConfig()

    m = len(units)
    if m == 0:
        empty = np.zeros(0, dtype=np.float32)
        return empty, empty

    c_cross = np.clip(np.asarray(cross_probs, dtype=np.float64), 0.0, 1.0)
    if cfg.use_calibration:
        c_dense = calibrate_signal_distribution(dense_sims) if cfg.use_dense else np.zeros(m)
        c_lex = calibrate_signal_distribution(lex_scores) if cfg.use_lexical else np.zeros(m)
    else:
        c_dense = _uncalibrated_normalize(dense_sims) if cfg.use_dense else np.zeros(m)
        c_lex = _uncalibrated_normalize(lex_scores) if cfg.use_lexical else np.zeros(m)

    if cfg.w_doc_prior > 0.0:
        if chunk_cross_probs is not None and len(chunk_cross_probs) > 0:
            c_doc = np.clip(
                np.array(
                    [
                        float(chunk_cross_probs[u.doc_idx]) if u.doc_idx < len(chunk_cross_probs) else 0.0
                        for u in units
                    ],
                    dtype=np.float64,
                ),
                0.0,
                1.0,
            )
        else:
            c_doc = compute_noisy_or_doc_priors(units, c_cross)
        c_sem_cross = (1.0 - cfg.w_doc_prior) * c_cross + cfg.w_doc_prior * c_doc
    else:
        c_doc = c_cross
        c_sem_cross = c_cross

    w_c = cfg.w_cross
    w_d = cfg.w_dense if cfg.use_dense else 0.0
    w_l = cfg.w_lex if cfg.use_lexical else 0.0
    w_sum = max(w_c + w_d + w_l, 1e-8)

    anchor_rel = (w_c * c_sem_cross + w_d * c_dense + w_l * c_lex) / w_sum

    if cfg.use_bridge and cfg.eta_bridge > 0.0:
        bridge = np.asarray(
            compute_bipartite_entity_bridge_scores(
                query=query,
                units=units,
                anchor_scores=anchor_rel,
                damping_step2=cfg.damping_step2,
            ),
            dtype=np.float64,
        )
    else:
        bridge = np.zeros(m, dtype=np.float64)

    # Entailment-or-Bridge Grounding Gate:
    # Attenuates rank-inflated dense/BM25 scores on pure surface-word distractor passages
    # that exhibit NEITHER document-level cross-encoder entailment NOR multi-hop bridge support.
    if cfg.use_calibration:
        if cfg.use_bridge and cfg.eta_bridge > 0.0:
            ground_gate = np.clip(np.maximum(c_doc / 0.18, bridge / 0.14), 0.20, 1.0)
        else:
            ground_gate = np.clip(c_doc / 0.18, 0.20, 1.0)
        base_rel = (w_c * c_sem_cross + ground_gate * (w_d * c_dense + w_l * c_lex)) / w_sum
    else:
        base_rel = anchor_rel

    # Discourse-coherent local continuation around strong entailment or bridge anchors
    if cfg.use_calibration and cfg.neighbor_bonus > 0.0:
        adj_bonus = np.zeros(m, dtype=np.float64)
        doc_sent_to_idx: Dict[Tuple[int, int], int] = {
            (u.doc_idx, u.sent_idx): idx_u for idx_u, u in enumerate(units)
        }
        for i_u, u in enumerate(units):
            if c_cross[i_u] >= 0.45 or bridge[i_u] >= 0.35:
                src_strength = max(float(base_rel[i_u]), float(bridge[i_u]))
                succ = doc_sent_to_idx.get((u.doc_idx, u.sent_idx + 1))
                if succ is not None:
                    adj_bonus[succ] = max(adj_bonus[succ], cfg.neighbor_bonus * src_strength)
                pred = doc_sent_to_idx.get((u.doc_idx, u.sent_idx - 1))
                if pred is not None:
                    adj_bonus[pred] = max(adj_bonus[pred], 0.75 * cfg.neighbor_bonus * src_strength)
                lead0 = doc_sent_to_idx.get((u.doc_idx, 0))
                if lead0 is not None and lead0 != i_u:
                    adj_bonus[lead0] = max(adj_bonus[lead0], 0.85 * cfg.neighbor_bonus * src_strength)
        base_rel = base_rel + adj_bonus

    if cfg.use_bridge and cfg.eta_bridge > 0.0:
        sorted_cp = np.sort(c_cross)[::-1]
        p_top1 = float(sorted_cp[0]) if len(sorted_cp) >= 1 else 0.0
        p_top4 = float(sorted_cp[min(3, len(sorted_cp) - 1)]) if len(sorted_cp) >= 1 else 0.0
        sharpness = max(0.0, p_top1 - p_top4)
        sharp_damp = float(np.clip(1.0 - 0.45 * max(0.0, sharpness - 0.50), 0.55, 1.0))

        plausibility = 0.45 + 0.55 * calibrate_signal_distribution(
            0.60 * c_cross + 0.40 * np.asarray(dense_sims, dtype=np.float64)
        )
        eff_gate = float(bridge_gate) * sharp_damp
        final_rel = base_rel + (cfg.eta_bridge * eff_gate) * bridge * plausibility
    else:
        final_rel = base_rel

    return final_rel.astype(np.float32), base_rel.astype(np.float32)
