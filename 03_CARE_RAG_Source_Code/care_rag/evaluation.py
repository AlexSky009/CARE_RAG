"""
Standard QA evaluation metrics (EM, Token-F1, SubEM) and paired bootstrap
statistical significance testing for CARE-RAG experiments.
"""

from __future__ import annotations

import collections
import re
import string
from typing import Dict, Iterable, List, Sequence, Tuple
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
    # Take first non-empty line
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    first = lines[0] if lines else ""
    first = re.sub(
        r"^(?:final\s+answer|the\s+answer\s+is|answer)\s*[:\-]\s*",
        "",
        first,
        flags=re.IGNORECASE,
    ).strip()
    # Strip trailing period
    first = first.rstrip(".").strip().strip('"').strip("'")
    return first


def exact_match_single(prediction: str, ground_truth: str) -> float:
    return float(normalize_answer(prediction) == normalize_answer(ground_truth))


def f1_score_single(prediction: str, ground_truth: str) -> float:
    pred_norm = normalize_answer(prediction)
    gt_norm = normalize_answer(ground_truth)

    # Special handling per HotpotQA/2Wiki official script for yes/no answers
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

    # Vectorized bootstrap in chunks to keep memory tiny
    boot_means = np.empty(n_resamples, dtype=np.float64)
    chunk = 1000
    for start in range(0, n_resamples, chunk):
        end = min(start + chunk, n_resamples)
        idx = rng.integers(0, n, size=(end - start, n))
        boot_means[start:end] = np.mean(diffs[idx], axis=1)

    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
    # Paired bootstrap p-value under null H0: mean(a - b) <= 0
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
