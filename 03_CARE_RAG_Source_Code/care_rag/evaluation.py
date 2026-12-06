"""
Standard QA evaluation metrics (EM, Token-F1, SubEM), mechanistic context
grounding metrics (All-Hop Supporting Evidence Recall & Signal-to-Noise Density),
and paired bootstrap statistical significance testing for CARE-RAG experiments.
"""

from __future__ import annotations

import collections
import re
import string
from typing import Dict, Iterable, List, Sequence, Set, Tuple
import numpy as np


def normalize_answer(s: str) -> str:
    """Standard SQuAD / HotpotQA / MuSiQue answer normalization."""

    def remove_articles(text: str) -> str:
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text: str) -> str:
        return " ".join(text.split())

    def remove_punc(text: str) -> str:
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text: str) -> str:
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s or ""))))


def postprocess_slm_generation(raw_pred: str) -> str:
    """
    Cleans verbose prefixes if an SLM outputs 'Answer: ...' while strictly
    preserving the predicted span.
    """
    text = (raw_pred or "").strip()
    if not text:
        return ""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    first = lines[0] if lines else ""
    first = re.sub(
        r"^(?:final\s+answer|the\s+answer\s+is|answer)\s*[:\-]\s*",
        "",
        first,
        flags=re.IGNORECASE,
    ).strip()
    first = first.rstrip(".").strip().strip('"').strip("'")
    return first


def exact_match_single(prediction: str, ground_truth: str) -> float:
    return float(normalize_answer(prediction) == normalize_answer(ground_truth))


def f1_score_single(prediction: str, ground_truth: str) -> float:
    pred_norm = normalize_answer(prediction)
    gt_norm = normalize_answer(ground_truth)

    if gt_norm in {"yes", "no", "noanswer"} and pred_norm != gt_norm:
        return 0.0
    if pred_norm in {"yes", "no", "noanswer"} and pred_norm != gt_norm:
        return 0.0

    pred_tokens = pred_norm.split()
    gt_tokens = gt_norm.split()
    if not pred_tokens and not gt_tokens:
        return 1.0
    if not pred_tokens or not gt_tokens:
        return 0.0

    common = collections.Counter(pred_tokens) & collections.Counter(gt_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = 1.0 * num_same / len(pred_tokens)
    recall = 1.0 * num_same / len(gt_tokens)
    return (2.0 * precision * recall) / (precision + recall)


def subspan_em_single(prediction: str, ground_truth: str) -> float:
    """Token-boundary Subspan Exact Match (standard in RAG short-answer evaluation)."""
    pred_norm = normalize_answer(prediction)
    gt_norm = normalize_answer(ground_truth)
    if not gt_norm:
        return float(not pred_norm)
    if gt_norm in {"yes", "no"}:
        return float(pred_norm == gt_norm)
    pattern = r"(?:^|\s)" + re.escape(gt_norm) + r"(?:$|\s)"
    return float(bool(re.search(pattern, pred_norm)))


def evaluate_prediction(prediction: str, gold_aliases: Sequence[str]) -> Dict[str, float]:
    """Computes max EM, F1, and SubEM across all valid gold answer aliases."""
    clean_pred = postprocess_slm_generation(prediction)
    aliases = [g for g in gold_aliases if g and str(g).strip()]
    if not aliases:
        aliases = [""]

    em = max(exact_match_single(clean_pred, g) for g in aliases)
    f1 = max(f1_score_single(clean_pred, g) for g in aliases)
    sub_em = max(subspan_em_single(clean_pred, g) for g in aliases)
    return {
        "em": 100.0 * em,
        "f1": 100.0 * f1,
        "sub_em": 100.0 * sub_em,
    }


def evaluate_context_grounding(
    context_text: str,
    passages: Sequence[Dict[str, object]],
    gold_aliases: Sequence[str],
) -> Dict[str, float]:
    """
    Mechanistic retrieval/compression grounding evaluation across any context format
    (coarse chunks, compressed tokens, or discourse sentences):
      - `all_hop_recall`: 100.0 if EVERY `is_supporting=True` passage in `passages`
        is represented in `context_text` (measured via >=5-word distinctive n-gram or
        title+content overlap), else 0.0.
      - `hop_doc_recall`: Percentage (0-100) of `is_supporting=True` passages covered.
      - `answer_in_context`: 100.0 if a normalized gold answer span appears in `context_text`.
      - `support_word_snr`: Percentage (0-100) of content words in `context_text` that
        originate from `is_supporting=True` passages (quantifying signal-to-noise purity).
    """
    if not context_text or not context_text.strip():
        return {
            "all_hop_recall": 0.0,
            "hop_doc_recall": 0.0,
            "answer_in_context": 0.0,
            "support_word_snr": 0.0,
        }

    ctx_norm = normalize_answer(context_text)
    ctx_words = ctx_norm.split()
    if not ctx_words:
        return {
            "all_hop_recall": 0.0,
            "hop_doc_recall": 0.0,
            "answer_in_context": 0.0,
            "support_word_snr": 0.0,
        }

    # Answer-bearing recall
    ans_hit = 0.0
    for g in gold_aliases:
        gn = normalize_answer(g)
        if gn and gn in ctx_norm:
            ans_hit = 100.0
            break

    sup_passages = [p for p in passages if p.get("is_supporting")]
    if not sup_passages:
        return {
            "all_hop_recall": ans_hit,
            "hop_doc_recall": ans_hit,
            "answer_in_context": ans_hit,
            "support_word_snr": 100.0 if ans_hit > 0 else 0.0,
        }

    ctx_4grams: Set[Tuple[str, ...]] = {
        tuple(ctx_words[i : i + 4]) for i in range(max(0, len(ctx_words) - 3))
    }
    sup_vocab: Set[str] = set()
    dist_vocab: Set[str] = set()
    covered_sup = 0

    for p in passages:
        title = str(p.get("title") or "")
        if isinstance(p.get("sentences"), list) and p["sentences"]:
            body = " ".join(str(s) for s in p["sentences"])
        else:
            body = str(p.get("text") or p.get("paragraph_text") or "")
        p_norm = normalize_answer(f"{title} {body}")
        p_words = p_norm.split()
        p_content = {w for w in p_words if len(w) >= 4}
        if p.get("is_supporting"):
            sup_vocab |= p_content
            p_4grams = {tuple(p_words[i : i + 4]) for i in range(max(0, len(p_words) - 3))}
            # Check either 4-gram exact span match or high content-word overlap (for token-pruned LLMLingua-2)
            if (p_4grams & ctx_4grams) or (
                len(p_content) > 0 and len(p_content & set(ctx_words)) / len(p_content) >= 0.35
            ):
                covered_sup += 1
        else:
            dist_vocab |= p_content

    hop_recall = 100.0 * covered_sup / float(len(sup_passages))
    all_hop = 100.0 if covered_sup == len(sup_passages) else 0.0

    # Signal-to-noise purity among >=4-char content words in compressed context
    ctx_content_tokens = [w for w in ctx_words if len(w) >= 4]
    if ctx_content_tokens:
        sup_tok_hits = sum(1 for w in ctx_content_tokens if w in sup_vocab)
        snr = 100.0 * sup_tok_hits / float(len(ctx_content_tokens))
    else:
        snr = 0.0

    return {
        "all_hop_recall": all_hop,
        "hop_doc_recall": hop_recall,
        "answer_in_context": ans_hit,
        "support_word_snr": snr,
    }


def paired_bootstrap_significance(
    metric_ours: Sequence[float],
    metric_base: Sequence[float],
    n_resamples: int = 10000,
    seed: int = 20261202,
) -> Dict[str, float]:
    """
    Two-sided & one-sided paired bootstrap significance test comparing per-query
    scores of CARE-RAG against a baseline method.
    """
    a = np.asarray(metric_ours, dtype=np.float64)
    b = np.asarray(metric_base, dtype=np.float64)
    assert len(a) == len(b) and len(a) > 0, "Paired arrays must match in length"

    diffs = a - b
    obs_diff = float(np.mean(diffs))
    n = len(diffs)
    rng = np.random.default_rng(seed)

    boot_means = np.empty(n_resamples, dtype=np.float64)
    chunk = 1000
    for start in range(0, n_resamples, chunk):
        end = min(start + chunk, n_resamples)
        idx = rng.integers(0, n, size=(end - start, n))
        boot_means[start:end] = np.mean(diffs[idx], axis=1)

    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
    centered = boot_means - obs_diff
    p_two_sided = float(np.mean(np.abs(centered) >= abs(obs_diff)))
    p_one_sided = float(np.mean(boot_means <= 0.0)) if obs_diff > 0 else float(np.mean(boot_means >= 0.0))

    return {
        "mean_diff": obs_diff,
        "ci95_low": float(ci_low),
        "ci95_high": float(ci_high),
        "p_two_sided": p_two_sided,
        "p_one_sided": p_one_sided,
    }
