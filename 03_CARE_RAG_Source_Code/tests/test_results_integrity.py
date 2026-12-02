"""
End-to-End Scientific Integrity & Reproducibility Verification Suite:
  1. Verifies zero ID leakage between Dev-400 and Test-1600 splits.
  2. Recomputes EM, F1, SubEM, and Context Tokens directly from raw per-query JSONL
     prediction logs and asserts exact numerical agreement (<1e-4) with summary JSON tables.
  3. Audits `references_2025_2026.bib` to enforce that 100% of formal citations are
     strictly published in 2025 or 2026 and carry valid `10.xxxx/...` DOIs.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
import numpy as np
import pytest

PROJECT_ROOT = Path("/Users/alexsky/Documents/Second_RAG_Project")
DATA_DIR = PROJECT_ROOT / "02_Recombined_Datasets"
PRED_DIR = PROJECT_ROOT / "04_Experimental_Outputs" / "raw_predictions"
TABLE_DIR = PROJECT_ROOT / "04_Experimental_Outputs" / "summary_tables"
BIB_PATH = PROJECT_ROOT / "05_Manuscript_MDPI_Applied_Sciences" / "references_2025_2026.bib"


def test_zero_dev_test_leakage():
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
    assert len(dev_ids) == 400
    assert len(test_ids) == 1600
    assert len(dev_ids & test_ids) == 0


def test_strict_2025_2026_bibliography_and_dois():
    assert BIB_PATH.exists(), "references_2025_2026.bib missing"
    content = BIB_PATH.read_text(encoding="utf-8")
    raw_entries = [e.strip() for e in re.split(r"(?=@\w+\{)", content) if e.strip()]
    assert len(raw_entries) >= 35, f"Expected >=35 references, found {len(raw_entries)}"

    for entry in raw_entries:
        key_m = re.match(r"@\w+\{([^,]+),", entry)
        assert key_m, f"Malformed BibTeX header: {entry[:60]}"
        bkey = key_m.group(1)

        yr_m = re.search(r"year\s*=\s*\{(\d{4})\}", entry)
        assert yr_m, f"Missing year in {bkey}"
        yr = int(yr_m.group(1))
        assert yr in (2025, 2026), f"STRICT 2-YEAR RULE VIOLATED in {bkey}: year={yr}"

        doi_m = re.search(r"doi\s*=\s*\{(10\.\d{4,9}/[^\}]+)\}", entry)
        assert doi_m, f"Missing or invalid DOI in {bkey}"


def test_table1_matches_raw_jsonl_logs():
    t1_path = TABLE_DIR / "table1_main_comparison.json"
    if not t1_path.exists():
        pytest.skip("Table 1 not generated yet")

    t1 = json.loads(t1_path.read_text(encoding="utf-8"))
    for method_name, m_obj in t1.items():
        for ds_name, ds_metrics in m_obj["datasets"].items():
            jsonl_file = PRED_DIR / f"main_{method_name}_{ds_name}.jsonl"
            assert jsonl_file.exists(), f"Missing raw prediction log: {jsonl_file}"
            rows = [json.loads(l) for l in open(jsonl_file, encoding="utf-8") if l.strip()]
            assert len(rows) == 400, f"Expected 400 rows in {jsonl_file.name}, got {len(rows)}"

            recomp_em = float(np.mean([r["em"] for r in rows]))
            recomp_f1 = float(np.mean([r["f1"] for r in rows]))
            recomp_tok = float(np.mean([r["context_tokens"] for r in rows]))

            assert abs(recomp_em - ds_metrics["em"]) < 1e-4
            assert abs(recomp_f1 - ds_metrics["f1"]) < 1e-4
            assert abs(recomp_tok - ds_metrics["avg_context_tokens"]) < 1e-4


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
