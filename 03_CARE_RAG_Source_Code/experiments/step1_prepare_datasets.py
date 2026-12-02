#!/usr/bin/env python3
"""
Step 1: Deterministic Download & Recombination of Four Public QA Benchmarks
(`HotpotQA`, `2WikiMultiHopQA`, `MuSiQue-Ans`, `TriviaQA-RC`) for CARE-RAG.

Generates:
  - `02_Recombined_Datasets/dev_400_calibration.jsonl` (100 per dataset = 400 queries)
  - `02_Recombined_Datasets/test_1600_benchmark.jsonl` (400 per dataset = 1,600 queries)
  - `02_Recombined_Datasets/noise_stress_subset.jsonl` (200 full-20-passage 2-4 hop MuSiQue queries)
  - `02_Recombined_Datasets/dataset_split_manifest.json` (SHA-256 checksums & zero-leakage proof)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Dict, List

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from rank_bm25 import BM25Okapi

PROJECT_ROOT = Path("/Users/alexsky/Documents/Second_RAG_Project")
OUT_DIR = PROJECT_ROOT / "02_Recombined_Datasets"
MASTER_SEED = 20261202


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _tok(s: str) -> List[str]:
    t = re.findall(r"[a-z0-9]+", s.lower())
    return t if t else ["_"]


def load_hotpotqa(rng: np.random.Generator) -> List[Dict]:
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    p_file = hf_hub_download(
        "hotpotqa/hotpot_qa",
        filename="distractor/validation-00000-of-00001.parquet",
        repo_type="dataset",
    )
    rows = pq.read_table(p_file).to_pylist()
    out = []
    for r in rows:
        titles = r["context"]["title"]
        sents_list = r["context"]["sentences"]
        sup_titles = set(r["supporting_facts"]["title"])
        if len(titles) < 6 or not str(r["answer"]).strip():
            continue
        passages = []
        for t, sents in zip(titles, sents_list):
            clean_s = [str(s).strip() for s in sents if str(s).strip()]
            if clean_s:
                passages.append(
                    {
                        "title": str(t).strip(),
                        "sentences": clean_s,
                        "text": " ".join(clean_s),
                        "is_supporting": str(t) in sup_titles,
                    }
                )
        if len(passages) >= 6:
            out.append(
                {
                    "id": f"hotpot_{r['id']}",
                    "dataset": "hotpotqa",
                    "question": str(r["question"]).strip(),
                    "answers": [str(r["answer"]).strip()],
                    "hop_count": 2,
                    "question_type": str(r.get("type") or "bridge"),
                    "passages": passages,
                }
            )
    idx = rng.permutation(len(out))
    return [out[int(i)] for i in idx]


def load_2wiki(rng: np.random.Generator) -> List[Dict]:
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    p_file = hf_hub_download(
        "framolfese/2WikiMultihopQA",
        filename="data/validation-00000-of-00001.parquet",
        repo_type="dataset",
    )
    rows = pq.read_table(p_file).to_pylist()
    out = []
    for r in rows:
        titles = r["context"]["title"]
        sents_list = r["context"]["sentences"]
        sup_titles = set(r["supporting_facts"]["title"])
        if len(titles) < 6 or not str(r["answer"]).strip():
            continue
        passages = []
        for t, sents in zip(titles, sents_list):
            clean_s = [str(s).strip() for s in sents if str(s).strip()]
            if clean_s:
                passages.append(
                    {
                        "title": str(t).strip(),
                        "sentences": clean_s,
                        "text": " ".join(clean_s),
                        "is_supporting": str(t) in sup_titles,
                    }
                )
        qtype = str(r.get("type") or "compositional")
        hop_est = 4 if "bridge_comparison" in qtype else 2
        if len(passages) >= 6:
            out.append(
                {
                    "id": f"2wiki_{r['id']}",
                    "dataset": "2wikimultihopqa",
                    "question": str(r["question"]).strip(),
                    "answers": [str(r["answer"]).strip()],
                    "hop_count": hop_est,
                    "question_type": qtype,
                    "passages": passages,
                }
            )
    idx = rng.permutation(len(out))
    return [out[int(i)] for i in idx]


def load_musique(rng: np.random.Generator) -> tuple[List[Dict], List[Dict]]:
    """
    Loads MuSiQue-Ans (`dgslibisey/MuSiQue` validation split, 2-4 hop connected reasoning).
    Constructs:
      1. Standard 12-passage retrieval pool (all supporting passages + shuffled hard distractors)
         for main benchmark evaluation (`Dev-100` + `Test-400`).
      2. Full 20-passage pool (`N=200` stratified across 2/3/4 hops from Test-400) for
         the controlled distractor-ratio stress test (`K in {6, 10, 15, 20}`).
    """
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    j_file = hf_hub_download(
        "dgslibisey/MuSiQue",
        filename="musique_ans_v1.0_dev.jsonl",
        repo_type="dataset",
    )
    raw_rows = [json.loads(ln) for ln in open(j_file, "r", encoding="utf-8") if ln.strip()]

    standard_pool = []
    full20_map = {}

    for r in raw_rows:
        if r.get("answerable") is False:
            continue
        ans = str(r.get("answer") or "").strip()
        if not ans:
            continue
        aliases = [ans] + [str(a).strip() for a in (r.get("answer_aliases") or []) if str(a).strip()]
        aliases = list(dict.fromkeys(aliases))
        hops = max(2, len(r.get("question_decomposition") or [1, 2]))

        paras = r.get("paragraphs") or []
        if len(paras) < 12:
            continue

        parsed_all = []
        for p in paras:
            txt = re.sub(r"\s+", " ", str(p.get("paragraph_text") or "").strip())
            if txt:
                parsed_all.append(
                    {
                        "title": str(p.get("title") or "Wikipedia").strip(),
                        "text": txt,
                        "is_supporting": bool(p.get("is_supporting")),
                    }
                )
        sup_p = [p for p in parsed_all if p["is_supporting"]]
        dist_p = [p for p in parsed_all if not p["is_supporting"]]
        if not sup_p or len(parsed_all) < 12:
            continue

        # Select 12 passages (all supporting + hard distractors) and deterministically permute order
        keep_dist = dist_p[: max(0, 12 - len(sup_p))]
        pool12 = sup_p + keep_dist
        perm = rng.permutation(len(pool12))
        pool12_shuffled = [pool12[int(i)] for i in perm]

        qid = f"musique_{r['id']}"
        rec12 = {
            "id": qid,
            "dataset": "musique",
            "question": str(r["question"]).strip(),
            "answers": aliases,
            "hop_count": hops,
            "question_type": f"{hops}hop",
            "passages": pool12_shuffled,
        }
        standard_pool.append(rec12)

        if len(parsed_all) >= 18:
            full20_map[qid] = {
                "id": qid,
                "dataset": "musique_full20",
                "question": str(r["question"]).strip(),
                "answers": aliases,
                "hop_count": hops,
                "question_type": f"{hops}hop",
                "passages": parsed_all[:20],
            }

    idx = rng.permutation(len(standard_pool))
    shuffled_std = [standard_pool[int(i)] for i in idx]
    # Build stress subset solely from test portion (indices >= 100) so Dev-100 remains untouched
    stress_candidates = [
        full20_map[it["id"]]
        for it in shuffled_std[100:500]
        if it["id"] in full20_map
    ]
    return shuffled_std, stress_candidates[:200]


def load_triviaqa(rng: np.random.Generator, needed: int = 500) -> List[Dict]:
    """
    Loads TriviaQA (`mandarjoshi/trivia_qa` RC validation split), segments long web/wiki
    evidence documents into ~135-word passages, and retrieves Top-10 BM25 candidate chunks.
    """
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    p_file = hf_hub_download(
        "mandarjoshi/trivia_qa",
        filename="rc.wikipedia/validation-00000-of-00001.parquet",
        repo_type="dataset",
    )
    table = pq.read_table(
        p_file, columns=["question_id", "question", "answer", "entity_pages", "search_results"]
    )
    total_rows = table.num_rows
    perm = rng.permutation(total_rows)

    collected = []
    for row_idx in perm:
        if len(collected) >= needed:
            break
        r = table.slice(int(row_idx), 1).to_pylist()[0]
        ans_obj = r["answer"]
        val = str(ans_obj.get("value") or "").strip()
        if not val:
            continue
        aliases = list(
            dict.fromkeys([val] + [str(a).strip() for a in (ans_obj.get("aliases") or []) if str(a).strip()])
        )

        # Gather candidate ~135-word chunks from entity_pages and search_results
        raw_chunks = []
        ep = r.get("entity_pages") or {}
        for title, ctx in zip(ep.get("title") or [], ep.get("wiki_context") or []):
            words = str(ctx or "").split()
            for start in range(0, min(len(words), 1350), 135):
                seg = " ".join(words[start : start + 135]).strip()
                if len(seg.split()) >= 25:
                    raw_chunks.append((str(title or "Wikipedia").strip(), seg))

        sr = r.get("search_results") or {}
        for title, ctx in zip(sr.get("title") or [], sr.get("search_context") or []):
            words = str(ctx or "").split()
            for start in range(0, min(len(words), 810), 135):
                seg = " ".join(words[start : start + 135]).strip()
                if len(seg.split()) >= 25:
                    raw_chunks.append((str(title or "Web Evidence").strip(), seg))

        if len(raw_chunks) < 10:
            continue

        q_str = str(r["question"]).strip()
        bm25 = BM25Okapi([_tok(f"{t} {c}") for t, c in raw_chunks])
        scores = bm25.get_scores(_tok(q_str))
        top10_idx = np.argsort(-np.asarray(scores))[:10]
        top10 = [raw_chunks[int(i)] for i in top10_idx]

        # Ensure standard RC answerability: at least one retrieved passage contains an alias
        joined_low = " ".join(c for _, c in top10).lower()
        ans_present = any(a.lower() in joined_low for a in aliases if len(a) >= 2)
        if not ans_present:
            continue

        passages = []
        for t, c in top10:
            is_sup = any(a.lower() in c.lower() for a in aliases if len(a) >= 2)
            passages.append(
                {
                    "title": t,
                    "text": c,
                    "is_supporting": is_sup,
                }
            )

        collected.append(
            {
                "id": f"trivia_{r['question_id']}",
                "dataset": "triviaqa",
                "question": q_str,
                "answers": aliases[:8],
                "hop_count": 1,
                "question_type": "single_hop_fact",
                "passages": passages,
            }
        )

    return collected


def save_jsonl(path: Path, records: List[Dict]) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def verify_existing() -> None:
    manifest_path = OUT_DIR / "dataset_split_manifest.json"
    assert manifest_path.exists(), "Manifest missing!"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    dev_rows = [json.loads(l) for l in open(OUT_DIR / "dev_400_calibration.jsonl", encoding="utf-8")]
    test_rows = [json.loads(l) for l in open(OUT_DIR / "test_1600_benchmark.jsonl", encoding="utf-8")]

    dev_ids = {r["id"] for r in dev_rows}
    test_ids = {r["id"] for r in test_rows}
    assert len(dev_rows) == 400, f"Expected 400 dev rows, got {len(dev_rows)}"
    assert len(test_rows) == 1600, f"Expected 1600 test rows, got {len(test_rows)}"
    assert len(dev_ids & test_ids) == 0, "LEAKAGE DETECTED between dev and test!"

    for fname, expected_sha in manifest["sha256_checksums"].items():
        actual_sha = sha256_file(OUT_DIR / fname)
        assert actual_sha == expected_sha, f"Checksum mismatch for {fname}"

    print("VERIFICATION PASSED: 400 Dev + 1,600 Test, zero ID overlap, all SHA-256 checksums match!")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()

    if args.verify:
        verify_existing()
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(MASTER_SEED)

    print("Sampling HotpotQA...")
    hotpot = load_hotpotqa(rng)
    print("Sampling 2WikiMultiHopQA...")
    wiki2 = load_2wiki(rng)
    print("Sampling MuSiQue-Ans (2-4 hops)...")
    musique_std, musique_stress = load_musique(rng)
    print("Sampling TriviaQA-RC...")
    trivia = load_triviaqa(rng, needed=500)

    dev_records = (
        hotpot[:100]
        + wiki2[:100]
        + musique_std[:100]
        + trivia[:100]
    )
    test_records = (
        hotpot[100:500]
        + wiki2[100:500]
        + musique_std[100:500]
        + trivia[100:500]
    )

    dev_path = OUT_DIR / "dev_400_calibration.jsonl"
    test_path = OUT_DIR / "test_1600_benchmark.jsonl"
    stress_path = OUT_DIR / "noise_stress_subset.jsonl"

    save_jsonl(dev_path, dev_records)
    save_jsonl(test_path, test_records)
    save_jsonl(stress_path, musique_stress)

    dev_ids = {r["id"] for r in dev_records}
    test_ids = {r["id"] for r in test_records}
    assert len(dev_ids & test_ids) == 0, "Zero overlap assertion failed!"

    hop_dist_musique = {}
    for r in musique_std[100:500]:
        hop_dist_musique[str(r["hop_count"])] = hop_dist_musique.get(str(r["hop_count"]), 0) + 1

    manifest = {
        "project": "Second_RAG_Project (CARE-RAG)",
        "master_seed": MASTER_SEED,
        "datasets": {
            "hotpotqa": {"source": "hotpotqa/hotpot_qa (distractor validation)", "dev": 100, "test": 400},
            "2wikimultihopqa": {"source": "framolfese/2WikiMultihopQA (validation)", "dev": 100, "test": 400},
            "musique": {
                "source": "dgslibisey/MuSiQue (musique_ans_v1.0_dev)",
                "dev": 100,
                "test": 400,
                "test_hop_distribution": hop_dist_musique,
            },
            "triviaqa": {"source": "mandarjoshi/trivia_qa (rc validation)", "dev": 100, "test": 400},
        },
        "total_dev_queries": len(dev_records),
        "total_test_queries": len(test_records),
        "stress_subset_queries": len(musique_stress),
        "dev_test_id_overlap": len(dev_ids & test_ids),
        "sha256_checksums": {
            dev_path.name: sha256_file(dev_path),
            test_path.name: sha256_file(test_path),
            stress_path.name: sha256_file(stress_path),
        },
    }
    (OUT_DIR / "dataset_split_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    verify_existing()
    print("Manifest summary:", json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
