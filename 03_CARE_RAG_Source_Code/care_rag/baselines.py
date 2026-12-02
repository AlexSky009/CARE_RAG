"""
Unified implementation of all 8 RAG compression and reranking baselines (B1-B8)
evaluated under identical retrieval pools and token accounting.
"""

from __future__ import annotations

import re
from typing import Dict, List, Sequence, Tuple
import numpy as np
from rank_bm25 import BM25Okapi

from .discourse_graph import DiscourseUnit

_TOK_RE = re.compile(r"[A-Za-z0-9]+")


def _lex_toks(text: str) -> List[str]:
    t = [w.lower() for w in _TOK_RE.findall(text) if len(w) >= 2]
    return t if t else ["_empty_"]


def format_passage_chunk(p: Dict[str, object], idx: int) -> str:
    title = str(p.get("title") or f"Passage {idx + 1}").strip()
    if isinstance(p.get("sentences"), list) and p["sentences"]:
        body = " ".join(str(s).strip() for s in p["sentences"] if str(s).strip())
    else:
        body = str(p.get("text") or p.get("paragraph_text") or "").strip()
    body = re.sub(r"\s+", " ", body)
    return f"[{title}] {body}"


def baseline_b1_no_rag() -> str:
    """B1: Closed-book direct SLM inference without retrieved context."""
    return ""


def baseline_b2_full_topk(passages: Sequence[Dict[str, object]]) -> str:
    """B2: Uncompressed Naive Top-K RAG concatenating all retrieved passages."""
    chunks = [format_passage_chunk(p, i) for i, p in enumerate(passages)]
    return "\n".join(c for c in chunks if c.strip())


def baseline_b3_bm25_chunk_top4(
    query: str,
    passages: Sequence[Dict[str, object]],
    top_k_chunks: int = 4,
) -> str:
    """B3: Lexical BM25 passage-level reranking keeping Top-4 chunks."""
    if not passages:
        return ""
    chunks = [format_passage_chunk(p, i) for i, p in enumerate(passages)]
    bm25 = BM25Okapi([_lex_toks(c) for c in chunks])
    scores = bm25.get_scores(_lex_toks(query))
    ranked = np.argsort(-np.asarray(scores))[: min(top_k_chunks, len(chunks))]
    return "\n".join(chunks[int(i)] for i in ranked)


def baseline_b4_dense_chunk_top4(
    passages: Sequence[Dict[str, object]],
    chunk_dense_sims: np.ndarray,
    top_k_chunks: int = 4,
) -> str:
    """B4: Dense Bi-Encoder (`bge-small-en-v1.5`) passage-level Top-4 reranking."""
    if not passages:
        return ""
    chunks = [format_passage_chunk(p, i) for i, p in enumerate(passages)]
    ranked = np.argsort(-np.asarray(chunk_dense_sims))[: min(top_k_chunks, len(chunks))]
    return "\n".join(chunks[int(i)] for i in ranked)


def baseline_b5_cross_chunk_top4(
    passages: Sequence[Dict[str, object]],
    chunk_cross_probs: np.ndarray,
    top_k_chunks: int = 4,
) -> str:
    """B5: Neural Cross-Encoder (`bge-reranker-base`) passage-level Top-4 reranking."""
    if not passages:
        return ""
    chunks = [format_passage_chunk(p, i) for i, p in enumerate(passages)]
    ranked = np.argsort(-np.asarray(chunk_cross_probs))[: min(top_k_chunks, len(chunks))]
    return "\n".join(chunks[int(i)] for i in ranked)


def baseline_b6_fixed_sentence_topk(
    raw_units: Sequence[DiscourseUnit],
    raw_cross_probs: np.ndarray,
    full_context_tokens: int,
    target_ratio: float = 0.25,
    min_budget: int = 160,
    max_budget: int = 420,
) -> str:
    """
    B6: Naive static-ratio sentence extraction using unanchored raw sentences
    ranked purely by Cross-Encoder score without calibration, bridge propagation,
    or redundancy filtering.
    """
    if not raw_units:
        return ""
    budget = int(round(np.clip(full_context_tokens * target_ratio, min_budget, max_budget)))
    ranked = np.argsort(-np.asarray(raw_cross_probs))
    chosen: List[str] = []
    used = 0
    for idx in ranked:
        u = raw_units[int(idx)]
        c = max(1, int(u.token_count))
        if chosen and used + c > budget:
            continue
        chosen.append(u.raw_sentence)
        used += c
    return "\n".join(chosen)


def baseline_b8_classic_mmr_sentence(
    units: Sequence[DiscourseUnit],
    dense_sims: np.ndarray,
    unit_embeddings: np.ndarray,
    fixed_budget: int = 340,
    lambda_mmr: float = 0.65,
) -> str:
    """
    B8: Classic Maximal Marginal Relevance (MMR) sentence selection using
    uncalibrated dense cosine relevance and pairwise max cosine penalty under
    a static token budget without bridge propagation or U-scheduling.
    """
    m = len(units)
    if m == 0:
        return ""

    sims_q = np.asarray(dense_sims, dtype=np.float64)
    emb = np.asarray(unit_embeddings, dtype=np.float64)
    emb = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-8)
    pair_sim = np.clip(emb @ emb.T, -1.0, 1.0)

    selected: List[int] = []
    remaining = set(range(m))
    used_tokens = 0

    while remaining:
        best_i = -1
        best_mmr = -1e18
        for i in remaining:
            c = max(1, int(units[i].token_count))
            if selected and used_tokens + c > fixed_budget:
                continue
            red = float(np.max(pair_sim[i, selected])) if selected else 0.0
            mmr_score = lambda_mmr * float(sims_q[i]) - (1.0 - lambda_mmr) * red
            if mmr_score > best_mmr:
                best_mmr = mmr_score
                best_i = i
        if best_i < 0:
            break
        selected.append(best_i)
        remaining.remove(best_i)
        used_tokens += max(1, int(units[best_i].token_count))

    return "\n".join(units[i].prompt_text for i in selected)
