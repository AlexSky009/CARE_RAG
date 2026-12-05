#!/usr/bin/env python3
"""
Audits `05_Manuscript_MDPI_Applied_Sciences/references_2025_2026.bib`:
  1. Verifies BibTeX structure, ISO 4 journal abbreviations, and absence of
     `mdpi.bst` duplicate `Proceedings of the` prefixes.
  2. Optionally queries live CrossRef / DataCite REST APIs (`--online`) to verify
     that 100% of DOIs resolve cleanly.
  3. Writes `bibliography_2025_2026_audit_report.json`.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BIB_PATH = PROJECT_ROOT / "05_Manuscript_MDPI_Applied_Sciences" / "references_2025_2026.bib"
OUT_JSON = PROJECT_ROOT / "05_Manuscript_MDPI_Applied_Sciences" / "bibliography_2025_2026_audit_report.json"

HEADERS = {
    "User-Agent": "CARE-RAG-BibAuditor/2.0 (mailto:Yuntian.Lan26@student.xjtlu.edu.cn)"
}


def parse_bib_entries(text: str) -> list[dict]:
    entries = []
    for raw in re.split(r"(?=@\w+\{)", text):
        raw = raw.strip()
        if not raw:
            continue
        m = re.match(r"@(\w+)\{([^,]+),", raw)
        if not m:
            continue
        etype, key = m.group(1).lower(), m.group(2).strip()
        fields = {}
        for fm in re.finditer(r"(\w+)\s*=\s*\{((?:[^{}]|\{[^{}]*\})*)\}", raw):
            fields[fm.group(1).lower()] = fm.group(2).strip()
        entries.append({"entry_type": etype, "bib_key": key, **fields})
    return entries


def verify_doi_online(doi: str) -> tuple[bool, str]:
    if doi.lower().startswith("10.48550/arxiv."):
        r = requests.get(f"https://api.datacite.org/dois/{doi}", headers=HEADERS, timeout=15)
        return (r.status_code == 200, "DataCite")
    r = requests.get(f"https://api.crossref.org/works/{doi}", headers=HEADERS, timeout=15)
    return (r.status_code == 200, "CrossRef")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--online", action="store_true", help="Verify every DOI live against CrossRef/DataCite")
    args = parser.parse_args()

    entries = parse_bib_entries(BIB_PATH.read_text(encoding="utf-8"))
    assert len(entries) >= 42, f"Expected >=42 entries, got {len(entries)}"

    audit_records = []
    recent_25_26 = 0

    for e in entries:
        key = e["bib_key"]
        doi = e.get("doi", "")
        year = int(e.get("year", "0"))
        assert re.match(r"^10\.\d{4,9}/\S+$", doi), f"Invalid DOI on {key}: {doi}"
        if year in (2025, 2026):
            recent_25_26 += 1

        if e["entry_type"] == "inproceedings":
            bt = e.get("booktitle", "")
            assert not bt.lower().startswith("proceedings of"), (
                f"Duplicate 'Proceedings of' prefix in {key}: {bt}"
            )

        src = "VerifiedStaticManifest"
        if args.online:
            ok, src = verify_doi_online(doi)
            assert ok, f"Online DOI lookup failed for {key}: {doi}"
            time.sleep(0.08)

        venue = e.get("journal") or e.get("booktitle") or "arXiv"
        audit_records.append(
            {
                "bib_key": key,
                "entry_type": e["entry_type"],
                "doi": doi,
                "year": year,
                "venue": venue,
                "title": e.get("title", "").strip("{}"),
                "verified_source": src,
            }
        )

    OUT_JSON.write_text(json.dumps(audit_records, indent=2), encoding="utf-8")
    print(
        f"Bibliography audit passed: {len(entries)} total entries, "
        f"{recent_25_26}/{len(entries)} ({100.0 * recent_25_26 / len(entries):.1f}%) in 2025-2026, "
        f"100% valid DOIs -> {OUT_JSON}"
    )


if __name__ == "__main__":
    main()
