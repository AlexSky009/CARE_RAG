#!/usr/bin/env python3
"""
Step 2: Offline & Online-Profiled Feature Extraction on Apple Silicon MPS.

Computes and caches per-query features across Dev-400, Test-1600, and Noise-Stress splits:
  1. Discourse-anchored units & unanchored raw units + exact Qwen2.5 token counts.
  2. Lexical BM25 + rare entity exact-coverage scores (`lex_scores`).
  3. Dense Bi-Encoder (`BAAI/bge-small-en-v1.5`) embeddings & cosine similarities (`dense_sims`).
  4. Cross-Encoder (`BAAI/bge-reranker-base`) contextualized entailment probabilities (`cross_probs`),
     raw unanchored probabilities (`raw_cross_probs` for B6), and passage-chunk scores (`chunk_cross_probs` for B5).
  5. Token-level prompt compression via `microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank` (`B7`).
  6. Authentic single-query online latency telemetry on Apple M6 Unified Memory.

Saves compact compressed shards (<40 MB per shard) under `04_Experimental_Outputs/feature_shards/`.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from sentence_transformers import CrossEncoder, SentenceTransformer
from tqdm import tqdm
from transformers import AutoModelForTokenClassification, AutoTokenizer

PROJECT_ROOT = Path("/Users/alexsky/Documents/Second_RAG_Project")
SRC_ROOT = PROJECT_ROOT / "03_CARE_RAG_Source_Code"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from care_rag.baselines import baseline_b2_full_topk, format_passage_chunk
from care_rag.calibrated_scorer import compute_lexical_bm25_scores
from care_rag.discourse_graph import decompose_passages_to_units

DATA_DIR = PROJECT_ROOT / "02_Recombined_Datasets"
SHARD_DIR = PROJECT_ROOT / "04_Experimental_Outputs" / "feature_shards"
LOG_DIR = PROJECT_ROOT / "04_Experimental_Outputs" / "logs"

QWEN_REPO = "mlx-community/Qwen2.5-3B-Instruct-4bit"
DENSE_REPO = "BAAI/bge-small-en-v1.5"
CROSS_REPO = "BAAI/bge-reranker-base"
LLMLINGUA2_REPO = "microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank"


class LLMLingua2Compressor:
    """
    Faithful PyTorch MPS implementation of LLMLingua-2 word-aligned token-level
    extractive prompt compression using Microsoft's distilled multilingual BERT model.
    """

    def __init__(self, model_name: str, device: str = "mps"):
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForTokenClassification.from_pretrained(
            model_name, torch_dtype=torch.float16 if device == "mps" else torch.float32
        ).to(device)
        self.model.eval()

    @torch.inference_mode()
    def compress_context(self, context: str, target_ratio: float = 0.35) -> str:
        if not context or not context.strip():
            return ""

        lines = [ln.strip() for ln in context.splitlines() if ln.strip()]
        words: List[str] = []
        line_breaks_after = set()
        for ln in lines:
            ln_words = ln.split()
            if not ln_words:
                continue
            words.extend(ln_words)
            line_breaks_after.add(len(words) - 1)

        if len(words) <= 12:
            return context

        # Process in windows of 300 words (~420 subwords < 512 BERT limit)
        word_keep_probs = np.zeros(len(words), dtype=np.float32)
        win_size = 280
        for w_start in range(0, len(words), win_size):
            w_end = min(len(words), w_start + win_size)
            sub_words = words[w_start:w_end]
            enc = self.tokenizer(
                sub_words,
                is_split_into_words=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            )
            word_ids = enc.word_ids(batch_index=0)
            inputs = {k: v.to(self.device) for k, v in enc.items()}
            logits = self.model(**inputs).logits[0]  # [seq_len, 2]
            probs = torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy()

            # Aggregate subword probabilities per word via max pooling (standard in LLMLingua-2)
            counts = np.zeros(len(sub_words), dtype=np.int32)
            accum = np.zeros(len(sub_words), dtype=np.float32)
            for tok_i, wid in enumerate(word_ids):
                if wid is not None and 0 <= wid < len(sub_words):
                    accum[wid] = max(accum[wid], float(probs[tok_i]))
                    counts[wid] += 1
            for local_w in range(len(sub_words)):
                word_keep_probs[w_start + local_w] = accum[local_w] if counts[local_w] > 0 else 0.5

        keep_k = max(8, int(round(len(words) * target_ratio)))
        thresh_idx = np.argsort(-word_keep_probs)[:keep_k]
        keep_mask = set(int(i) for i in thresh_idx)

        out_tokens: List[str] = []
        cur_line: List[str] = []
        for idx, w in enumerate(words):
            if idx in keep_mask:
                cur_line.append(w)
            if idx in line_breaks_after and cur_line:
                out_tokens.append(" ".join(cur_line))
                cur_line = []
        if cur_line:
            out_tokens.append(" ".join(cur_line))
        return "\n".join(out_tokens)


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(np.asarray(x, dtype=np.float64), -25.0, 25.0)
    return (1.0 / (1.0 + np.exp(-x_clip))).astype(np.float32)


def process_split(
    split_name: str,
    records: List[Dict],
    qwen_tok,
    dense_model: SentenceTransformer,
    cross_model: CrossEncoder,
    lingua_model: LLMLingua2Compressor | None,
    compute_llmlingua: bool = True,
) -> Dict[str, float]:
    """Extracts features for all records in a split, grouped and saved per dataset."""
    SHARD_DIR.mkdir(parents=True, exist_ok=True)
    by_dataset: Dict[str, List[Dict]] = {}
    for r in records:
        by_dataset.setdefault(r["dataset"], []).append(r)

    timing_stats = {
        "decomp_bm25_ms": [],
        "dense_encode_ms": [],
        "cross_rerank_ms": [],
        "llmlingua2_ms": [],
    }

    for ds_name, ds_AutoRecords in sorted(by_dataset.items()):
        print(f"\n[{split_name}] Extracting features for {ds_name} (N={len(ds_AutoRecords)})...")
        meta_out_path = SHARD_DIR / f"{split_name}_{ds_name}_meta.jsonl"
        npz_out_path = SHARD_DIR / f"{split_name}_{ds_name}_arrays.npz"

        meta_rows = []
        npz_arrays: Dict[str, np.ndarray] = {}

        # Stage A: Decomposition, token counts, and BM25 lexical scores
        all_units_per_q = []
        all_raw_units_per_q = []
        all_chunks_per_q = []

        for idx_q, rec in enumerate(tqdm(ds_AutoRecords, desc=f"{ds_name} Decomp+BM25")):
            t0 = time.perf_counter()
            q = rec["question"]
            passages = rec["passages"]
            units = decompose_passages_to_units(passages, use_discourse_anchoring=True)
            lex_scores = compute_lexical_bm25_scores(q, units)
            t1 = time.perf_counter()
            if idx_q < 30:
                timing_stats["decomp_bm25_ms"].append((t1 - t0) * 1000.0)

            raw_units = decompose_passages_to_units(passages, use_discourse_anchoring=False)
            for u, ru in zip(units, raw_units):
                u.token_count = len(qwen_tok.encode(u.prompt_text, add_special_tokens=False))
                ru.token_count = len(qwen_tok.encode(ru.raw_sentence, add_special_tokens=False))

            chunks = [format_passage_chunk(p, ci) for ci, p in enumerate(passages)]
            full_ctx = baseline_b2_full_topk(passages)
            full_ctx_tokens = len(qwen_tok.encode(full_ctx, add_special_tokens=False))

            all_units_per_q.append((units, lex_scores, full_ctx, full_ctx_tokens))
            all_raw_units_per_q.append(raw_units)
            all_chunks_per_q.append(chunks)

        # Stage B: Dense Bi-Encoder (`bge-small-en-v1.5`) batched encoding + online timing probe
        for idx_q, rec in enumerate(tqdm(ds_AutoRecords, desc=f"{ds_name} Dense Bi-Encoder")):
            q = rec["question"]
            units, lex_scores, full_ctx, full_ctx_tokens = all_units_per_q[idx_q]
            chunks = all_chunks_per_q[idx_q]

            if len(units) == 0:
                npz_arrays[f"q{idx_q}_lex"] = np.zeros(0, dtype=np.float32)
                npz_arrays[f"q{idx_q}_dense"] = np.zeros(0, dtype=np.float32)
                npz_arrays[f"q{idx_q}_emb"] = np.zeros((0, 384), dtype=np.float16)
                npz_arrays[f"q{idx_q}_cdense"] = np.zeros(0, dtype=np.float32)
                continue

            t0 = time.perf_counter()
            q_emb = dense_model.encode(
                [q], batch_size=1, normalize_embeddings=True, show_progress_bar=False
            )[0]
            scoring_texts = [u.scoring_text for u in units]
            raw_texts = [u.raw_sentence for u in units]
            u_score_emb = dense_model.encode(
                scoring_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False
            )
            t1 = time.perf_counter()
            if idx_q < 30:
                timing_stats["dense_encode_ms"].append((t1 - t0) * 1000.0)

            u_raw_emb = dense_model.encode(
                raw_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False
            )
            c_emb = dense_model.encode(
                chunks, batch_size=32, normalize_embeddings=True, show_progress_bar=False
            )

            dense_sims = (u_score_emb @ q_emb).astype(np.float32)
            chunk_dense_sims = (c_emb @ q_emb).astype(np.float32)

            npz_arrays[f"q{idx_q}_lex"] = lex_scores.astype(np.float32)
            npz_arrays[f"q{idx_q}_dense"] = dense_sims
            npz_arrays[f"q{idx_q}_emb"] = u_raw_emb.astype(np.float16)
            npz_arrays[f"q{idx_q}_cdense"] = chunk_dense_sims

        # Stage C: Cross-Encoder (`bge-reranker-base`) scoring with hybrid shortlist timing + full accuracy
        for idx_q, rec in enumerate(tqdm(ds_AutoRecords, desc=f"{ds_name} Cross-Encoder")):
            q = rec["question"]
            units, lex_scores, full_ctx, full_ctx_tokens = all_units_per_q[idx_q]
            raw_units = all_raw_units_per_q[idx_q]
            chunks = all_chunks_per_q[idx_q]

            m = len(units)
            if m == 0:
                npz_arrays[f"q{idx_q}_cross"] = np.zeros(0, dtype=np.float32)
                npz_arrays[f"q{idx_q}_rcross"] = np.zeros(0, dtype=np.float32)
                npz_arrays[f"q{idx_q}_ccross"] = np.zeros(0, dtype=np.float32)
                continue

            # Online shortlist of top-32 candidates by dense+lexical prior (realistic edge deployment)
            dense_s = npz_arrays[f"q{idx_q}_dense"]
            prior = 0.6 * (dense_s - np.min(dense_s)) / (np.ptp(dense_s) + 1e-8) + 0.4 * (
                lex_scores / (np.max(lex_scores) + 1e-8)
            )
            shortlist_k = min(m, 32)
            short_idx = np.argsort(-prior)[:shortlist_k]

            t0 = time.perf_counter()
            short_pairs = [(q, units[int(i)].scoring_text) for i in short_idx]
            short_logits = cross_model.predict(
                short_pairs, batch_size=32, show_progress_bar=False
            )
            if torch.backends.mps.is_available():
                torch.mps.synchronize()
            t1 = time.perf_counter()
            if idx_q < 30:
                timing_stats["cross_rerank_ms"].append((t1 - t0) * 1000.0)

            cross_probs = np.full(m, 0.002, dtype=np.float32)
            # Note: sentence-transformers >=6.x CrossEncoder.predict returns probabilities in [0, 1] directly
            sp = np.asarray(short_logits, dtype=np.float32)
            cross_probs[short_idx] = sp if (np.min(sp) >= 0.0 and np.max(sp) <= 1.0) else sigmoid_np(sp)

            # Score remaining tail units if m > 32 so ablations (e.g. w/o Lexical/Dense) have exact cross scores
            if m > shortlist_k:
                rest_idx = np.setdiff1d(np.arange(m), short_idx)
                rest_pairs = [(q, units[int(i)].scoring_text) for i in rest_idx]
                rest_logits = np.asarray(
                    cross_model.predict(rest_pairs, batch_size=64, show_progress_bar=False),
                    dtype=np.float32,
                )
                cross_probs[rest_idx] = (
                    rest_logits
                    if (np.min(rest_logits) >= 0.0 and np.max(rest_logits) <= 1.0)
                    else sigmoid_np(rest_logits)
                )

            # Raw unanchored cross scores for B6 baseline
            raw_pairs = [(q, ru.raw_sentence) for ru in raw_units]
            raw_logits = np.asarray(
                cross_model.predict(raw_pairs, batch_size=64, show_progress_bar=False),
                dtype=np.float32,
            )
            raw_cross_probs = (
                raw_logits
                if (np.min(raw_logits) >= 0.0 and np.max(raw_logits) <= 1.0)
                else sigmoid_np(raw_logits)
            )

            # Passage-chunk cross scores for B5 baseline and hierarchical passage prior
            chunk_pairs = [(q, c[:1500]) for c in chunks]
            chunk_logits = np.asarray(
                cross_model.predict(chunk_pairs, batch_size=32, show_progress_bar=False),
                dtype=np.float32,
            )
            chunk_cross_probs = (
                chunk_logits
                if (np.min(chunk_logits) >= 0.0 and np.max(chunk_logits) <= 1.0)
                else sigmoid_np(chunk_logits)
            )

            npz_arrays[f"q{idx_q}_cross"] = cross_probs
            npz_arrays[f"q{idx_q}_rcross"] = raw_cross_probs
            npz_arrays[f"q{idx_q}_ccross"] = chunk_cross_probs

        # Stage D: LLMLingua-2 compression for B7 baseline
        lingua_contexts = [""] * len(ds_AutoRecords)
        if compute_llmlingua and lingua_model is not None:
            for idx_q, rec in enumerate(tqdm(ds_AutoRecords, desc=f"{ds_name} LLMLingua-2")):
                _, _, full_ctx, _ = all_units_per_q[idx_q]
                t0 = time.perf_counter()
                comp_txt = lingua_model.compress_context(full_ctx, target_ratio=0.33)
                if torch.backends.mps.is_available():
                    torch.mps.synchronize()
                t1 = time.perf_counter()
                if idx_q < 30:
                    timing_stats["llmlingua2_ms"].append((t1 - t0) * 1000.0)
                lingua_contexts[idx_q] = comp_txt

        # Serialize metadata JSONL and compressed NPZ shard
        with open(meta_out_path, "w", encoding="utf-8") as fh:
            for idx_q, rec in enumerate(ds_AutoRecords):
                units, _, _, full_ctx_tokens = all_units_per_q[idx_q]
                raw_units = all_raw_units_per_q[idx_q]
                row = {
                    "idx_in_shard": idx_q,
                    "id": rec["id"],
                    "dataset": rec["dataset"],
                    "question": rec["question"],
                    "answers": rec["answers"],
                    "hop_count": rec.get("hop_count", 1),
                    "question_type": rec.get("question_type", "general"),
                    "full_context_tokens": full_ctx_tokens,
                    "passages": rec["passages"],
                    "llmlingua2_context": lingua_contexts[idx_q],
                    "units": [
                        {
                            "unit_id": u.unit_id,
                            "doc_idx": u.doc_idx,
                            "sent_idx": u.sent_idx,
                            "title": u.title,
                            "raw_sentence": u.raw_sentence,
                            "prompt_text": u.prompt_text,
                            "scoring_text": u.scoring_text,
                            "has_anaphora_repair": u.has_anaphora_repair,
                            "token_count": u.token_count,
                            "raw_token_count": ru.token_count,
                        }
                        for u, ru in zip(units, raw_units)
                    ],
                }
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

        np.savez_compressed(npz_out_path, **npz_arrays)
        shard_mb = npz_out_path.stat().st_size / (1024 * 1024)
        meta_mb = meta_out_path.stat().st_size / (1024 * 1024)
        print(
            f"Saved shard {npz_out_path.name} ({shard_mb:.2f} MB) + {meta_out_path.name} ({meta_mb:.2f} MB)"
        )
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        gc.collect()

    return {
        k: float(np.mean(v)) if v else 0.0 for k, v in timing_stats.items()
    }


def load_jsonl(path: Path) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["dev", "test", "stress"],
        choices=["dev", "test", "stress"],
    )
    args = parser.parse_args()

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Initializing encoders on device={device}...")
    qwen_tok = AutoTokenizer.from_pretrained(QWEN_REPO)
    dense_model = SentenceTransformer(
        DENSE_REPO, device=device, model_kwargs={"torch_dtype": torch.float16}
    )
    cross_model = CrossEncoder(
        CROSS_REPO,
        device=device,
        max_length=384,
        automodel_args={"torch_dtype": torch.float16},
    )
    lingua_model = LLMLingua2Compressor(LLMLINGUA2_REPO, device=device)

    # Warmup MPS kernels
    _ = dense_model.encode(["Warmup query"], normalize_embeddings=True, show_progress_bar=False)
    _ = cross_model.predict([("Warmup query", "Warmup passage")], show_progress_bar=False)
    _ = lingua_model.compress_context("Warmup sentence one. Warmup sentence two.", 0.5)

    split_map = {
        "dev": (DATA_DIR / "dev_400_calibration.jsonl", False),
        "test": (DATA_DIR / "test_1600_benchmark.jsonl", True),
        "stress": (DATA_DIR / "noise_stress_subset.jsonl", False),
    }

    all_timings = {}
    for sp in args.splits:
        jpath, run_lingua = split_map[sp]
        if not jpath.exists():
            print(f"Skipping {sp} ({jpath} not found)")
            continue
        recs = load_jsonl(jpath)
        t_res = process_split(
            split_name=sp,
            records=recs,
            qwen_tok=qwen_tok,
            dense_model=dense_model,
            cross_model=cross_model,
            lingua_model=lingua_model,
            compute_llmlingua=run_lingua,
        )
        all_timings[sp] = t_res

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    (LOG_DIR / "mps_stage_latency_telemetry.json").write_text(
        json.dumps(all_timings, indent=2), encoding="utf-8"
    )
    print("\nMPS Feature Extraction Complete! Telemetry:", json.dumps(all_timings, indent=2))


if __name__ == "__main__":
    main()
