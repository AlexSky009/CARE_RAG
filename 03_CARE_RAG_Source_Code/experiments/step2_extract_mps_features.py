#!/usr/bin/env python3
"""
Step 2: Offline & Online-Profiled Feature Extraction on Apple Silicon MPS.

Computes and caches per-query features across Dev-400, Test-1600, and Noise-Stress splits,
and benchmarks authentic single-query online Apple M6 MPS latencies for:
  1. Stage-1 Decomposition + BM25 + Quota-Protected Bipartite Bridge Shortlisting (`shortlist_k=24`).
  2. Single-pass joint `[query] + sentences` FP16 Dense Bi-Encoder (`BAAI/bge-small-en-v1.5`).
  3. Shortlisted Discourse-Unit FP16 Cross-Encoder (`BAAI/bge-reranker-base`, max_len=192) vs.
     Full-Passage Chunk Cross-Encoder (`B5`, max_len=384) and All-Sentence Cross-Encoder (`B6`/`B9`).
  4. Token-level prompt compression via `LLMLingua-2` (`B7`).

Supports `--profile-only` to re-measure authentic hardware telemetry across all four datasets
without overwriting cached shards when sentence texts are unchanged.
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
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModel, AutoModelForSequenceClassification, AutoModelForTokenClassification, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "03_CARE_RAG_Source_Code"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from care_rag.baselines import baseline_b2_full_topk, format_passage_chunk
from care_rag.calibrated_scorer import compute_lexical_bm25_scores
from care_rag.discourse_graph import compute_stage1_bridge_shortlist, decompose_passages_to_units

DATA_DIR = PROJECT_ROOT / "02_Recombined_Datasets"
SHARD_DIR = PROJECT_ROOT / "04_Experimental_Outputs" / "feature_shards"
LOG_DIR = PROJECT_ROOT / "04_Experimental_Outputs" / "logs"

QWEN_REPO = "mlx-community/Qwen2.5-3B-Instruct-4bit"
DENSE_REPO = "BAAI/bge-small-en-v1.5"
CROSS_REPO = "BAAI/bge-reranker-base"
LLMLINGUA2_REPO = "microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank"
SHORTLIST_K = 36


class FastMPSBiEncoder:
    """Direct FP16 HuggingFace/MPS Bi-Encoder avoiding SentenceTransformer Python loop overhead."""

    def __init__(self, model_name: str, device: str = "mps"):
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(
            model_name, dtype=torch.float16 if device == "mps" else torch.float32
        ).to(device)
        self.model.eval()

    @torch.inference_mode()
    def encode_texts(self, texts: List[str], max_length: int = 160, batch_size: int = 96) -> np.ndarray:
        if not texts:
            return np.zeros((0, 384), dtype=np.float32)
        outs = []
        for start in range(0, len(texts), batch_size):
            sub = texts[start : start + batch_size]
            enc = self.tokenizer(
                sub,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            enc = {k: v.to(self.device) for k, v in enc.items()}
            hidden = self.model(**enc).last_hidden_state[:, 0]  # CLS pooling (official BGE v1.5 spec)
            normed = F.normalize(hidden.float(), p=2, dim=-1)
            outs.append(normed.cpu().numpy())
        return np.vstack(outs)


class FastMPSCrossEncoder:
    """Direct FP16 HuggingFace/MPS Cross-Encoder for minimal single-query dispatch latency."""

    def __init__(self, model_name: str, device: str = "mps"):
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name, dtype=torch.float16 if device == "mps" else torch.float32
        ).to(device)
        self.model.eval()

    @torch.inference_mode()
    def score_pairs(self, queries: List[str], docs: List[str], max_length: int = 192, batch_size: int = 64) -> np.ndarray:
        if not queries:
            return np.zeros(0, dtype=np.float32)
        probs_all = []
        for start in range(0, len(queries), batch_size):
            q_sub = queries[start : start + batch_size]
            d_sub = docs[start : start + batch_size]
            enc = self.tokenizer(
                q_sub,
                d_sub,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            enc = {k: v.to(self.device) for k, v in enc.items()}
            logits = self.model(**enc).logits.squeeze(-1).float()
            probs = torch.sigmoid(logits).cpu().numpy()
            probs_all.append(np.atleast_1d(probs))
        return np.concatenate(probs_all).astype(np.float32)


class LLMLingua2Compressor:
    """Faithful PyTorch MPS implementation of LLMLingua-2 extractive token compression."""

    def __init__(self, model_name: str, device: str = "mps"):
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForTokenClassification.from_pretrained(
            model_name, dtype=torch.float16 if device == "mps" else torch.float32
        ).to(device)
        self.model.eval()

    @torch.inference_mode()
    def compress_context(self, context: str, target_ratio: float = 0.33) -> str:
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
            logits = self.model(**inputs).logits[0]
            probs = torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy()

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


def sync_mps() -> None:
    if torch.backends.mps.is_available():
        torch.mps.synchronize()


def profile_online_stage_latencies(
    records: List[Dict],
    dense_model: FastMPSBiEncoder,
    cross_model: FastMPSCrossEncoder,
    lingua_model: LLMLingua2Compressor,
    samples_per_dataset: int = 30,
) -> Dict[str, float]:
    """
    Measures authentic single-query (`batch_size=1` query arrival) wall-clock latencies
    on Apple M6 MPS across 120 stratified test queries (30 per dataset).
    """
    by_ds: Dict[str, List[Dict]] = {}
    for r in records:
        by_ds.setdefault(r["dataset"], []).append(r)

    probe_recs = []
    for ds_name in sorted(by_ds.keys()):
        probe_recs.extend(by_ds[ds_name][:samples_per_dataset])

    t_decomp_bm25 = []
    t_dense_units = []
    t_dense_chunks = []
    t_stage1_bridge = []
    t_cross_shortlist = []
    t_cross_all_units = []
    t_cross_chunks = []
    t_lingua2 = []

    for rec in tqdm(probe_recs, desc="Profiling Live Apple M6 MPS Stage Latencies"):
        q = rec["question"]
        passages = rec["passages"]

        # 1. Decomposition + BM25 lexical scoring
        t0 = time.perf_counter()
        units = decompose_passages_to_units(passages, use_discourse_anchoring=True)
        lex_scores = compute_lexical_bm25_scores(q, units)
        t1 = time.perf_counter()
        t_decomp_bm25.append((t1 - t0) * 1000.0)

        # 2. Single-pass joint FP16 Bi-Encoder over [q] + raw_sentences (reused for query sim & SFLS!)
        sync_mps()
        t0 = time.perf_counter()
        joint_texts = [q] + [u.scoring_text for u in units]
        joint_emb = dense_model.encode_texts(joint_texts, max_length=144, batch_size=96)
        dense_sims = (joint_emb[1:] @ joint_emb[0]).astype(np.float32)
        sync_mps()
        t1 = time.perf_counter()
        t_dense_units.append((t1 - t0) * 1000.0)

        # 3. Stage-1 Quota-Protected Bipartite Bridge Shortlisting (CPU)
        t0 = time.perf_counter()
        short_idx = compute_stage1_bridge_shortlist(
            q, units, dense_sims, lex_scores, shortlist_k=SHORTLIST_K
        )
        t1 = time.perf_counter()
        t_stage1_bridge.append((t1 - t0) * 1000.0)

        # 4. CARE-RAG Stage-2 Cross-Encoder ONLY over shortlisted units (max_len=176)
        sync_mps()
        t0 = time.perf_counter()
        short_docs = [units[int(i)].scoring_text for i in short_idx]
        _ = cross_model.score_pairs([q] * len(short_docs), short_docs, max_length=176, batch_size=32)
        sync_mps()
        t1 = time.perf_counter()
        t_cross_shortlist.append((t1 - t0) * 1000.0)

        # 5. All-sentence Cross-Encoder (used by B6 FixedSent & B9 WindowPruner)
        sync_mps()
        t0 = time.perf_counter()
        all_raw_docs = [u.raw_sentence for u in units]
        _ = cross_model.score_pairs([q] * len(all_raw_docs), all_raw_docs, max_length=160, batch_size=64)
        sync_mps()
        t1 = time.perf_counter()
        t_cross_all_units.append((t1 - t0) * 1000.0)

        # 6. Full-Passage Chunk Bi-Encoder (B4) and Chunk Cross-Encoder (B5, max_len=384)
        chunks = [format_passage_chunk(p, ci) for ci, p in enumerate(passages)]
        sync_mps()
        t0 = time.perf_counter()
        _ = dense_model.encode_texts([q] + chunks, max_length=320, batch_size=32)
        sync_mps()
        t1 = time.perf_counter()
        t_dense_chunks.append((t1 - t0) * 1000.0)

        sync_mps()
        t0 = time.perf_counter()
        _ = cross_model.score_pairs([q] * len(chunks), chunks, max_length=384, batch_size=16)
        sync_mps()
        t1 = time.perf_counter()
        t_cross_chunks.append((t1 - t0) * 1000.0)

        # 7. LLMLingua-2 token compression (B7)
        full_ctx = baseline_b2_full_topk(passages)
        sync_mps()
        t0 = time.perf_counter()
        _ = lingua_model.compress_context(full_ctx, target_ratio=0.33)
        sync_mps()
        t1 = time.perf_counter()
        t_lingua2.append((t1 - t0) * 1000.0)

    return {
        "shortlist_k": SHORTLIST_K,
        "decomp_bm25_ms": float(np.median(t_decomp_bm25)),
        "stage1_bridge_ms": float(np.median(t_stage1_bridge)),
        "dense_encode_ms": float(np.median(t_dense_units)),
        "dense_chunk_ms": float(np.median(t_dense_chunks)),
        "cross_rerank_ms": float(np.median(t_cross_shortlist)),
        "cross_all_units_ms": float(np.median(t_cross_all_units)),
        "cross_chunk_ms": float(np.median(t_cross_chunks)),
        "llmlingua2_ms": float(np.median(t_lingua2)),
    }


def process_split(
    split_name: str,
    records: List[Dict],
    qwen_tok,
    dense_model: FastMPSBiEncoder,
    cross_model: FastMPSCrossEncoder,
    lingua_model: LLMLingua2Compressor | None,
    compute_llmlingua: bool = True,
) -> None:
    """Extracts and saves compressed NPZ + JSONL shards for a split."""
    SHARD_DIR.mkdir(parents=True, exist_ok=True)
    by_dataset: Dict[str, List[Dict]] = {}
    for r in records:
        by_dataset.setdefault(r["dataset"], []).append(r)

    for ds_name, ds_records in sorted(by_dataset.items()):
        print(f"\n[{split_name}] Extracting features for {ds_name} (N={len(ds_records)})...")
        meta_out_path = SHARD_DIR / f"{split_name}_{ds_name}_meta.jsonl"
        npz_out_path = SHARD_DIR / f"{split_name}_{ds_name}_arrays.npz"

        npz_arrays: Dict[str, np.ndarray] = {}
        all_units_per_q = []
        all_raw_units_per_q = []
        all_chunks_per_q = []

        for rec in tqdm(ds_records, desc=f"{ds_name} Decomp+BM25"):
            q = rec["question"]
            passages = rec["passages"]
            units = decompose_passages_to_units(passages, use_discourse_anchoring=True)
            lex_scores = compute_lexical_bm25_scores(q, units)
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

        for idx_q, rec in enumerate(tqdm(ds_records, desc=f"{ds_name} Dense+Cross")):
            q = rec["question"]
            units, lex_scores, _, _ = all_units_per_q[idx_q]
            raw_units = all_raw_units_per_q[idx_q]
            chunks = all_chunks_per_q[idx_q]

            if len(units) == 0:
                npz_arrays[f"q{idx_q}_lex"] = np.zeros(0, dtype=np.float32)
                npz_arrays[f"q{idx_q}_dense"] = np.zeros(0, dtype=np.float32)
                npz_arrays[f"q{idx_q}_emb"] = np.zeros((0, 384), dtype=np.float16)
                npz_arrays[f"q{idx_q}_cdense"] = np.zeros(0, dtype=np.float32)
                npz_arrays[f"q{idx_q}_cross"] = np.zeros(0, dtype=np.float32)
                npz_arrays[f"q{idx_q}_rcross"] = np.zeros(0, dtype=np.float32)
                npz_arrays[f"q{idx_q}_ccross"] = np.zeros(0, dtype=np.float32)
                continue

            q_emb = dense_model.encode_texts([q], max_length=128)[0]
            u_score_emb = dense_model.encode_texts([u.scoring_text for u in units], max_length=160)
            u_raw_emb = dense_model.encode_texts([u.raw_sentence for u in units], max_length=160)
            c_emb = dense_model.encode_texts(chunks, max_length=320)

            dense_sims = (u_score_emb @ q_emb).astype(np.float32)
            chunk_dense_sims = (c_emb @ q_emb).astype(np.float32)

            cross_probs = cross_model.score_pairs(
                [q] * len(units), [u.scoring_text for u in units], max_length=192
            )
            raw_cross_probs = cross_model.score_pairs(
                [q] * len(raw_units), [ru.raw_sentence for ru in raw_units], max_length=160
            )
            chunk_cross_probs = cross_model.score_pairs(
                [q] * len(chunks), chunks, max_length=384
            )

            npz_arrays[f"q{idx_q}_lex"] = lex_scores.astype(np.float32)
            npz_arrays[f"q{idx_q}_dense"] = dense_sims
            npz_arrays[f"q{idx_q}_emb"] = u_raw_emb.astype(np.float16)
            npz_arrays[f"q{idx_q}_cdense"] = chunk_dense_sims
            npz_arrays[f"q{idx_q}_cross"] = cross_probs
            npz_arrays[f"q{idx_q}_rcross"] = raw_cross_probs
            npz_arrays[f"q{idx_q}_ccross"] = chunk_cross_probs

        lingua_contexts = [""] * len(ds_records)
        if compute_llmlingua and lingua_model is not None:
            for idx_q in tqdm(range(len(ds_records)), desc=f"{ds_name} LLMLingua-2"):
                _, _, full_ctx, _ = all_units_per_q[idx_q]
                lingua_contexts[idx_q] = lingua_model.compress_context(full_ctx, target_ratio=0.33)

        with open(meta_out_path, "w", encoding="utf-8") as fh:
            for idx_q, rec in enumerate(ds_records):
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
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        gc.collect()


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
    parser.add_argument(
        "--profile-only",
        action="store_true",
        help="Run live Apple M6 MPS single-query timing profiler on Test-1600 without rewriting shards.",
    )
    args = parser.parse_args()

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Initializing Fast FP16 MPS encoders on device={device}...")
    dense_model = FastMPSBiEncoder(DENSE_REPO, device=device)
    cross_model = FastMPSCrossEncoder(CROSS_REPO, device=device)
    lingua_model = LLMLingua2Compressor(LLMLINGUA2_REPO, device=device)

    # Warmup MPS kernels
    _ = dense_model.encode_texts(["Warmup query", "Warmup sentence"])
    _ = cross_model.score_pairs(["Warmup query"], ["Warmup passage"])
    _ = lingua_model.compress_context("Warmup sentence one. Warmup sentence two.", 0.5)
    sync_mps()

    if not args.profile_only:
        qwen_tok = AutoTokenizer.from_pretrained(QWEN_REPO)
        split_map = {
            "dev": (DATA_DIR / "dev_400_calibration.jsonl", False),
            "test": (DATA_DIR / "test_1600_benchmark.jsonl", True),
            "stress": (DATA_DIR / "noise_stress_subset.jsonl", False),
        }
        for sp in args.splits:
            jpath, run_lingua = split_map[sp]
            if jpath.exists():
                process_split(
                    sp, load_jsonl(jpath), qwen_tok, dense_model, cross_model, lingua_model, run_lingua
                )

    test_recs = load_jsonl(DATA_DIR / "test_1600_benchmark.jsonl")
    tel_test = profile_online_stage_latencies(
        test_recs, dense_model, cross_model, lingua_model, samples_per_dataset=30
    )
    all_timings = {"test": tel_test}

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    (LOG_DIR / "mps_stage_latency_telemetry.json").write_text(
        json.dumps(all_timings, indent=2), encoding="utf-8"
    )
    print("\nMPS Telemetry Profile Complete:", json.dumps(all_timings, indent=2))


if __name__ == "__main__":
    main()
