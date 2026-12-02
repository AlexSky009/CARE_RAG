#!/usr/bin/env python3
"""
Independent PDF text and metadata extractor for all 50 candidate papers in Topic 01.
Reads directly from:
  /Users/alexsky/Documents/面向小语言模型（SLM）检索增强生成（RAG）的查询感知自适应上下文压缩与冗余过滤方法
Outputs structured batch JSON files under:
  /Users/alexsky/Documents/Second_RAG_Project/01_50_Papers_Analysis/extracted/
"""

import json
import os
import re
from pathlib import Path
from pypdf import PdfReader

PDF_DIR = Path(
    "/Users/alexsky/Documents/面向小语言模型（SLM）检索增强生成（RAG）的查询感知自适应上下文压缩与冗余过滤方法"
)
OUT_DIR = Path(
    "/Users/alexsky/Documents/Second_RAG_Project/01_50_Papers_Analysis/extracted"
)


def clean_text(text: str) -> str:
    if not text:
        return ""
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_single_pdf(pdf_path: Path) -> dict:
    fname = pdf_path.name
    m = re.match(r"\[(\d+)\]\[([^\]]+)-(\d{4})\]\s*(.*)\.pdf", fname)
    idx = int(m.group(1)) if m else -1
    venue_tag = m.group(2) if m else "UNKNOWN"
    year_tag = int(m.group(3)) if m else -1
    title_tag = m.group(4) if m else fname

    reader = PdfReader(str(pdf_path))
    num_pages = len(reader.pages)
    page_texts = []
    for p_i in range(num_pages):
        try:
            t = clean_text(reader.pages[p_i].extract_text() or "")
        except Exception as exc:
            t = f"[PAGE_EXTRACT_ERROR: {exc}]"
        page_texts.append(t)

    full_text = "\n\n--- PAGE BREAK ---\n\n".join(page_texts)

    # Extract candidate DOIs and arXiv identifiers from first 2 and last 2 pages
    boundary_text = "\n".join(page_texts[:2] + page_texts[-2:])
    dois = list(
        dict.fromkeys(
            d.rstrip(".,;)")
            for d in re.findall(r"10\.\d{4,9}/[-._;()/:A-Za-z0-9]+", boundary_text)
            if "nnnnnnn" not in d.lower()
        )
    )
    arxiv_ids = list(
        dict.fromkeys(
            re.findall(r"arXiv:\d{4}\.\d{4,5}(?:v\d+)?", boundary_text, flags=re.I)
        )
    )

    # Slice strategic sections so every paper's theme, method, theory, experiments, and conclusion are captured
    front_matter = "\n\n".join(page_texts[: min(3, num_pages)])[:9000]

    # Locate method / formulation pages (typically pages 2..min(8, num_pages-2))
    mid_start = min(2, max(0, num_pages - 1))
    mid_end = min(max(mid_start + 5, num_pages // 2 + 2), num_pages)
    method_theory_excerpt = "\n\n".join(page_texts[mid_start:mid_end])[:12000]

    # Locate experiment & conclusion pages (typically second half excluding pure references tail)
    exp_start = min(max(3, num_pages // 2 - 1), max(0, num_pages - 3))
    # Heuristic: find last page before pure References or include up to last 3 non-ref pages
    ref_page_idx = num_pages
    for p_i in range(num_pages - 1, max(1, num_pages // 2) - 1, -1):
        if re.search(r"(?:^|\n)\s*(?:References|REFERENCES|Bibliography)\s*(?:\n|$)", page_texts[p_i]):
            ref_page_idx = p_i + 1
            break

    exp_pages = page_texts[exp_start:ref_page_idx]
    if len(exp_pages) < 2:
        exp_pages = page_texts[max(0, num_pages - 5) : num_pages]
    experiments_conclusions_excerpt = "\n\n".join(exp_pages)[:14000]

    return {
        "index": idx,
        "filename": fname,
        "venue_tag": venue_tag,
        "year_tag": year_tag,
        "title_from_filename": title_tag,
        "num_pages": num_pages,
        "detected_dois_in_pdf": dois[:5],
        "detected_arxiv_in_pdf": arxiv_ids[:5],
        "front_matter_text": front_matter,
        "method_and_theory_text": method_theory_excerpt,
        "experiments_and_conclusion_text": experiments_conclusions_excerpt,
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pdf_files = sorted(PDF_DIR.glob("*.pdf"))
    assert len(pdf_files) == 50, f"Expected 50 PDFs, found {len(pdf_files)}"

    all_records = []
    for pdf_path in pdf_files:
        rec = extract_single_pdf(pdf_path)
        all_records.append(rec)
        print(
            f"[{rec['index']:02d}] pages={rec['num_pages']:2d} | year={rec['year_tag']} | "
            f"venue={rec['venue_tag']:12s} | dois={rec['detected_dois_in_pdf'][:1]} | {rec['title_from_filename'][:50]}"
        )

    # Save master metadata summary and 5 batch JSON files (10 papers each)
    summary = [
        {
            k: v
            for k, v in r.items()
            if k
            not in (
                "front_matter_text",
                "method_and_theory_text",
                "experiments_and_conclusion_text",
            )
        }
        for r in all_records
    ]
    (OUT_DIR / "metadata_summary_50.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    for start in range(0, 50, 10):
        batch = all_records[start : start + 10]
        b_name = f"batch_{start+1:02d}_{start+10:02d}.json"
        (OUT_DIR / b_name).write_text(
            json.dumps(batch, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    print("Successfully extracted all 50 PDFs into 5 structured batches.")


if __name__ == "__main__":
    main()
