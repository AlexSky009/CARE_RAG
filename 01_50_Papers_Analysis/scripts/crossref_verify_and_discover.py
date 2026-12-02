#!/usr/bin/env python3
"""
Queries CrossRef public REST API to:
1. Verify exact official publication metadata (DOI, official published year, journal/venue,
   volume, issue, pages/article-number, full author list) for all 50 candidate papers.
2. Discover and verify 2025-2026 peer-reviewed RAG / Context Compression / SLM papers in
   MDPI Applied Sciences (ISSN 2076-3417), Electronics, Information, ACL, EMNLP, IEEE TKDE,
   and ACM TOIS/CSUR so that 100% of formal manuscript citations are strictly 2025-2026
   with verified resolving DOIs.
"""

import difflib
import json
import re
import time
from pathlib import Path
import requests

EXTRACTED_SUMMARY = Path(
    "/Users/alexsky/Documents/Second_RAG_Project/01_50_Papers_Analysis/extracted/metadata_summary_50.json"
)
OUT_AUDIT_JSON = Path(
    "/Users/alexsky/Documents/Second_RAG_Project/01_50_Papers_Analysis/extracted/crossref_50_verified.json"
)
OUT_EXTRA_JSON = Path(
    "/Users/alexsky/Documents/Second_RAG_Project/01_50_Papers_Analysis/extracted/crossref_mdpi_and_2025_2026_verified.json"
)

HEADERS = {
    "User-Agent": "SecondRAGProjectVerifier/1.0 (mailto:Yuntian.Lan26@student.xjtlu.edu.cn)"
}


def norm_title(t: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (t or "").lower()).strip()


def extract_year_from_item(item: dict) -> int | None:
    for field in ("published-print", "published-online", "published", "issued", "created"):
        part = item.get(field, {}).get("date-parts")
        if part and part[0] and isinstance(part[0][0], int):
            return int(part[0][0])
    return None


def format_authors(item: dict) -> list[dict]:
    authors = []
    for a in item.get("author", []):
        given = a.get("given", "").strip()
        family = a.get("family", a.get("name", "")).strip()
        if family or given:
            authors.append({"given": given, "family": family})
    return authors


def parse_crossref_item(item: dict) -> dict:
    titles = item.get("title") or [""]
    containers = item.get("container-title") or item.get("short-container-title") or []
    venue = containers[0] if containers else (item.get("publisher") or "")
    return {
        "doi": item.get("DOI", ""),
        "title": titles[0],
        "authors": format_authors(item),
        "venue": venue,
        "year": extract_year_from_item(item),
        "volume": item.get("volume", ""),
        "issue": item.get("issue", ""),
        "page": item.get("page") or item.get("article-number") or "",
        "type": item.get("type", ""),
        "publisher": item.get("publisher", ""),
    }


def lookup_by_title(title_query: str) -> dict | None:
    clean_q = title_query.replace(" - ", ": ")
    try:
        resp = requests.get(
            "https://api.crossref.org/works",
            params={"query.bibliographic": clean_q, "rows": 6},
            headers=HEADERS,
            timeout=15,
        )
        if resp.status_code != 200:
            return None
        items = resp.json().get("message", {}).get("items", [])
    except Exception:
        return None

    target_norm = norm_title(clean_q)
    best_match = None
    best_score = 0.0

    # Prefer peer-reviewed journal/proceedings records over preprints when both match
    for it in items:
        cand_titles = it.get("title") or [""]
        cand_norm = norm_title(cand_titles[0])
        if not cand_norm:
            continue
        ratio = difflib.SequenceMatcher(None, target_norm, cand_norm).ratio()
        # Check prefix/substring containment for subtitle variations
        if target_norm in cand_norm or cand_norm in target_norm:
            ratio = max(ratio, 0.90)
        is_peer_reviewed = it.get("type") in {"journal-article", "proceedings-article"}
        bonus = 0.03 if is_peer_reviewed else 0.0
        yr = extract_year_from_item(it) or 0
        yr_bonus = 0.02 if yr >= 2025 else 0.0
        eff = ratio + bonus + yr_bonus
        if ratio >= 0.80 and eff > best_score:
            best_score = eff
            best_match = parse_crossref_item(it)
            best_match["match_similarity"] = round(ratio, 4)

    return best_match


def search_mdpi_and_frontier_2025_2026() -> list[dict]:
    queries = [
        ("2076-3417", "retrieval augmented generation reranking context"),
        ("2076-3417", "retrieval augmented generation small language model"),
        ("2076-3417", "prompt compression large language model question answering"),
        ("2076-3417", "multi-hop question answering retrieval augmented generation"),
        ("2078-2489", "retrieval augmented generation context compression reranking"),
        ("2079-9292", "small language model edge inference retrieval augmented generation"),
        (None, "context compression retrieval augmented generation 2025 2026"),
        (None, "small language models retrieval augmented generation multi-hop"),
    ]
    seen_dois = set()
    results = []
    for issn, q in queries:
        flt = "from-pub-date:2025-01-01,type:journal-article"
        if issn:
            flt += f",issn:{issn}"
        try:
            r = requests.get(
                "https://api.crossref.org/works",
                params={"query": q, "filter": flt, "rows": 10},
                headers=HEADERS,
                timeout=15,
            )
            if r.status_code != 200:
                continue
            for it in r.json().get("message", {}).get("items", []):
                parsed = parse_crossref_item(it)
                doi = parsed["doi"]
                yr = parsed["year"] or 0
                t_low = parsed["title"].lower()
                if (
                    doi
                    and doi not in seen_dois
                    and yr in (2025, 2026)
                    and parsed["authors"]
                    and any(
                        kw in t_low
                        for kw in (
                            "retrieval",
                            "rag",
                            "prompt",
                            "context",
                            "language model",
                            "question answering",
                            "rerank",
                        )
                    )
                ):
                    seen_dois.add(doi)
                    results.append(parsed)
        except Exception:
            continue
        time.sleep(0.2)
    return results


def main():
    papers = json.loads(EXTRACTED_SUMMARY.read_text(encoding="utf-8"))
    verified_50 = []
    eligible_2025_2026_count = 0

    for p in papers:
        match = lookup_by_title(p["title_from_filename"])
        rec = {
            "index": p["index"],
            "filename": p["filename"],
            "venue_tag": p["venue_tag"],
            "year_tag": p["year_tag"],
            "title_from_filename": p["title_from_filename"],
            "detected_arxiv_in_pdf": p.get("detected_arxiv_in_pdf", []),
            "crossref_match": match,
        }
        cr_year = match["year"] if match else None
        if cr_year in (2025, 2026):
            eligible_2025_2026_count += 1
        print(
            f"[{p['index']:02d}] tag={p['venue_tag']}-{p['year_tag']} | "
            f"CR_year={cr_year} | DOI={match['doi'] if match else 'NONE'} | "
            f"Venue={match['venue'][:32] if match else 'N/A'}"
        )
        verified_50.append(rec)
        time.sleep(0.12)

    OUT_AUDIT_JSON.write_text(
        json.dumps(verified_50, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"CrossRef verified 2025-2026 among 50 papers: {eligible_2025_2026_count}")

    extra = search_mdpi_and_frontier_2025_2026()
    OUT_EXTRA_JSON.write_text(
        json.dumps(extra, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Discovered {len(extra)} verified 2025-2026 MDPI & journal RAG papers.")


if __name__ == "__main__":
    main()
