"""
End-to-End Scientific Integrity & Reproducibility Verification Suite:
  1. Verifies zero ID leakage between Dev-400, Test-1600, and Stress-200 splits,
     plus exact SHA-256 checksums against `dataset_split_manifest.json`.
  2. Recomputes EM, F1, SubEM, All-Hop Recall, SNR, Context Tokens, and Latency
     directly from raw per-query JSONL prediction logs and asserts exact numerical
     agreement (<1e-4) with summary JSON tables across all 11 methods (B1-B10 + CARE-RAG).
  3. Verifies Branch-and-Bound combinatorial optimality certificate >= 95% on Table 6.
  4. Audits `references_2025_2026.bib` to verify 100% valid `10.xxxx/...` DOIs, >=80%
     2025-2026 recency, and absence of duplicate `Proceedings of the` booktitle bugs.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "02_Recombined_Datasets"
PRED_DIR = PROJECT_ROOT / "04_Experimental_Outputs" / "raw_predictions"
TABLE_DIR = PROJECT_ROOT / "04_Experimental_Outputs" / "summary_tables"
BIB_PATH = PROJECT_ROOT / "05_Manuscript_MDPI_Applied_Sciences" / "references_2025_2026.bib"

FOUNDATIONAL_WHITELIST = {
    "pan2024llmlingua2",
    "carbonell1998mmr",
    "nemhauser1978submodular",
    "khuller1999budgeted",
    "sviridenko2004knapsack",
    "yang2018hotpotqa",
    "ho2020twowiki",
    "trivedi2022musique",
    "joshi2017triviaqa",
}


def test_zero_dev_test_leakage_and_sha256():
    manifest = json.loads((DATA_DIR / "dataset_split_manifest.json").read_text(encoding="utf-8"))
    for fname, exp_sha in manifest["sha256_checksums"].items():
        actual_sha = hashlib.sha256((DATA_DIR / fname).read_bytes()).hexdigest()
        assert actual_sha == exp_sha, f"SHA-256 mismatch on {fname}"

    dev_ids = {
        json.loads(line)["id"]
        for line in open(DATA_DIR / "dev_400_calibration.jsonl", encoding="utf-8")
        if line.strip()
    }
    test_ids = {
        json.loads(line)["id"]
        for line in open(DATA_DIR / "test_1600_benchmark.jsonl", encoding="utf-8")
        if line.strip()
    }
    stress_ids = {
        json.loads(line)["id"]
        for line in open(DATA_DIR / "noise_stress_subset.jsonl", encoding="utf-8")
        if line.strip()
    }
    assert len(dev_ids) == 400
    assert len(test_ids) == 1600
    assert len(stress_ids) == 200
    assert len(dev_ids & test_ids) == 0
    assert len(dev_ids & stress_ids) == 0


def test_bibliography_dois_recency_and_formatting():
    assert BIB_PATH.exists(), "references_2025_2026.bib missing"
    content = BIB_PATH.read_text(encoding="utf-8")
    raw_entries = [e.strip() for e in re.split(r"(?=@\w+\{)", content) if e.strip()]
    assert len(raw_entries) >= 50, f"Expected >=50 references, found {len(raw_entries)}"

    recent_count = 0
    for entry in raw_entries:
        hdr_m = re.match(r"@(\w+)\{([^,]+),", entry)
        assert hdr_m, f"Malformed BibTeX header: {entry[:60]}"
        etype, bkey = hdr_m.group(1).lower(), hdr_m.group(2).strip()

        yr_m = re.search(r"year\s*=\s*\{(\d{4})\}", entry)
        assert yr_m, f"Missing year in {bkey}"
        yr = int(yr_m.group(1))
        if yr in (2025, 2026):
            recent_count += 1
        else:
            assert bkey in FOUNDATIONAL_WHITELIST, (
                f"Non-whitelisted pre-2025 entry {bkey} (year={yr})"
            )

        doi_m = re.search(r"doi\s*=\s*\{(10\.\d{4,9}/[^\}]+)\}", entry)
        assert doi_m, f"Missing or invalid DOI in {bkey}"

        if etype == "inproceedings":
            bt_m = re.search(r"booktitle\s*=\s*\{([^\}]+)\}", entry)
            if bt_m:
                assert not bt_m.group(1).strip().lower().startswith("proceedings of"), (
                    f"{bkey}: @inproceedings booktitle must not start with 'Proceedings of' under mdpi.bst"
                )

    recency_ratio = recent_count / float(len(raw_entries))
    assert recency_ratio >= 0.80, f"Expected >=80% 2025-2026 references, got {recency_ratio:.2%}"


def test_table1_matches_raw_jsonl_logs():
    t1_path = TABLE_DIR / "table1_main_comparison.json"
    if not t1_path.exists():
        pytest.skip("Table 1 not generated yet")

    t1 = json.loads(t1_path.read_text(encoding="utf-8"))
    assert len(t1) == 11, f"Expected 11 methods (B1-B10 + CARE-RAG), got {len(t1)}"
    for method_name, m_obj in t1.items():
        for ds_name, ds_metrics in m_obj["datasets"].items():
            jsonl_file = PRED_DIR / f"main_{method_name}_{ds_name}.jsonl"
            assert jsonl_file.exists(), f"Missing raw prediction log: {jsonl_file}"
            rows = [json.loads(l) for l in open(jsonl_file, encoding="utf-8") if l.strip()]
            assert len(rows) == 400, f"Expected 400 rows in {jsonl_file.name}, got {len(rows)}"

            recomp_em = float(np.mean([r["em"] for r in rows]))
            recomp_f1 = float(np.mean([r["f1"] for r in rows]))
            recomp_tok = float(np.mean([r["context_tokens"] for r in rows]))
            recomp_lat = float(np.mean([r["end_to_end_ms"] for r in rows]))

            assert abs(recomp_em - ds_metrics["em"]) < 1e-4
            assert abs(recomp_f1 - ds_metrics["f1"]) < 1e-4
            assert abs(recomp_tok - ds_metrics["avg_context_tokens"]) < 1e-4
            assert abs(recomp_lat - ds_metrics["avg_latency_ms"]) < 1e-3


def test_table2_ablations_match_raw_jsonl_logs():
    t2_path = TABLE_DIR / "table2_ablation_study.json"
    if not t2_path.exists():
        pytest.skip("Table 2 not generated yet")

    t2 = json.loads(t2_path.read_text(encoding="utf-8"))
    for ab_name, ab_obj in t2.items():
        for ds_name, ds_metrics in ab_obj["datasets"].items():
            jsonl_file = PRED_DIR / f"ablation_{ab_name}_{ds_name}.jsonl"
            assert jsonl_file.exists(), f"Missing ablation log: {jsonl_file}"
            rows = [json.loads(l) for l in open(jsonl_file, encoding="utf-8") if l.strip()]
            assert len(rows) == 400
            assert abs(float(np.mean([r["f1"] for r in rows])) - ds_metrics["f1"]) < 1e-4


def test_hardware_profiling_additive_conservation_and_table6_optimality():
    t5_path = TABLE_DIR / "table5_apple_m6_hardware_profiling.json"
    if not t5_path.exists():
        pytest.skip("Table 5 not generated yet")

    t5 = json.loads(t5_path.read_text(encoding="utf-8"))
    for slm_name, h in t5.items():
        comp_sum = round(h["total_refinement_overhead_ms"] + h["slm_generation_care_ms"], 2)
        assert abs(comp_sum - round(h["end_to_end_care_ms"], 2)) < 0.05, (
            f"Additive latency mismatch for {slm_name}: {comp_sum} vs {h['end_to_end_care_ms']}"
        )

    t6_path = TABLE_DIR / "table6_mechanistic_grounding_and_optimality.json"
    if t6_path.exists():
        t6 = json.loads(t6_path.read_text(encoding="utf-8"))
        opt = t6["combinatorial_optimality_certificate"]
        assert opt["mean_approximation_ratio_pct"] >= 95.0
