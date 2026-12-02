"""
Module 1 (CEBP): Coreference-Safe Discourse Anchoring and Two-Step Bipartite
Entity-Bridge Graph Propagation for Multi-Hop Evidence Discovery.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Set, Tuple
import numpy as np

# Common English abbreviations protected during sentence boundary segmentation
_ABBREV_PATTERN = re.compile(
    r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|Mt|Rev|Gen|Col|Capt|Lt|Sgt|Gov|Sen|Rep|"
    r"Inc|Ltd|Corp|Co|vs|etc|al|Fig|Eq|No|Vol|pp|Jan|Feb|Mar|Apr|Jun|Jul|Aug|"
    r"Sep|Sept|Oct|Nov|Dec|U\.S|U\.K)\.",
    flags=re.IGNORECASE,
)

# Leading anaphoric pronouns / definite entity nominals that suffer from context detachment
_ANAPHORA_PREFIX = re.compile(
    r"^(?:He|She|They|It|His|Her|Their|Its|This|These|That|Those|"
    r"The\s+(?:film|movie|series|show|album|song|band|novel|book|play|opera|"
    r"city|town|village|county|country|island|river|mountain|university|college|"
    r"company|corporation|club|team|treaty|war|battle|award|building|species|"
    r"genus|family|organization|institution|station|airport|bridge))\b",
    flags=re.IGNORECASE,
)

_STOPWORDS_CAP = {
    "the", "a", "an", "in", "on", "at", "by", "for", "with", "from", "to", "of",
    "and", "or", "but", "as", "is", "are", "was", "were", "be", "been", "being",
    "he", "she", "it", "they", "his", "her", "their", "its", "this", "that",
    "these", "those", "who", "whom", "whose", "which", "what", "where", "when",
    "why", "how", "after", "before", "during", "since", "until", "while", "under",
    "over", "between", "among", "through", "into", "onto", "upon", "also", "both",
    "each", "other", "many", "most", "some", "such", "more", "most", "only",
    "however", "therefore", "moreover", "furthermore", "meanwhile", "later",
    "early", "first", "second", "third", "one", "two", "three", "four", "five",
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december", "yes", "no",
}


@dataclass
class DiscourseUnit:
    """Represents a fine-grained, discourse-anchored candidate evidence sentence."""

    unit_id: int
    doc_idx: int
    sent_idx: int
    title: str
    raw_sentence: str
    prompt_text: str
    scoring_text: str
    has_anaphora_repair: bool = False
    token_count: int = 0
    entities: Set[str] = field(default_factory=set)


def split_into_sentences(paragraph: str, max_words_per_unit: int = 75) -> List[str]:
    """
    Abbreviation-safe sentence splitter for encyclopedic and web RAG passages.
    Splits overly long semicolon/clause blocks to prevent 200-word mega-sentences.
    """
    text = re.sub(r"\s+", " ", (paragraph or "").strip())
    if not text:
        return []

    # Protect abbreviations and single-letter initials (e.g., "J. K. Rowling")
    protected = _ABBREV_PATTERN.sub(lambda m: m.group(0).replace(".", "<PRD>"), text)
    protected = re.sub(r"\b([A-Z])\.\s*(?=[A-Z])", r"\1<PRD> ", protected)
    protected = re.sub(r"(\d)\.(\d)", r"\1<PRD>\2", protected)

    raw_parts = re.split(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9])", protected)
    sentences: List[str] = []
    for part in raw_parts:
        restored = part.replace("<PRD>", ".").strip()
        if not restored:
            continue
        words = restored.split()
        if len(words) > max_words_per_unit and "; " in restored:
            subparts = [s.strip() for s in restored.split("; ") if s.strip()]
            sentences.extend(subparts)
        elif len(words) > max_words_per_unit * 2:
            # Chunk excessively long unpunctuated web tables/lists into ~65-word windows
            for start in range(0, len(words), 65):
                chunk = " ".join(words[start : start + 65]).strip()
                if chunk:
                    sentences.append(chunk)
        else:
            sentences.append(restored)

    # Merge ultra-short trailing fragments (<4 words) into predecessor when possible
    merged: List[str] = []
    for s in sentences:
        if len(s.split()) < 4 and merged and len(merged[-1].split()) < 55:
            merged[-1] = f"{merged[-1]} {s}"
        else:
            merged.append(s)
    return merged


def _extract_lead_gloss(lead_sentence: str, title: str, max_tokens: int = 16) -> str:
    """Extracts a compact subject-predicate header from sentence 0 for coreference repair."""
    clean = re.sub(r"\([^)]*\)", "", lead_sentence).strip()
    words = clean.split()
    if not words:
        return title
    snippet = " ".join(words[:max_tokens]).rstrip(",;:")
    return snippet


def extract_bridge_entities(text: str) -> Set[str]:
    """
    Extracts normalized proper-noun phrases, quoted work titles, and 4-digit years
    for bipartite entity-bridge graph construction.
    """
    if not text:
        return set()
    entities: Set[str] = set()

    # 1. Multi-word capitalized proper noun spans (e.g., "Christopher Nolan", "New York City")
    for m in re.finditer(
        r"\b([A-Z][a-zA-Z0-9'-]+(?:\s+(?:of|the|and|de|von|van|di|la|le)\s+[A-Z][a-zA-Z0-9'-]+|\s+[A-Z][a-zA-Z0-9'-]+)+)\b",
        text,
    ):
        span = m.group(1).strip().lower()
        tokens = [t for t in span.split() if t not in _STOPWORDS_CAP]
        if tokens:
            entities.add(" ".join(tokens))
            for t in tokens:
                if len(t) >= 4:
                    entities.add(t)

    # 2. Single capitalized proper nouns (excluding sentence-initial common stopwords)
    for idx, tok in enumerate(re.findall(r"\b[A-Za-z0-9'-]+\b", text)):
        if tok[0].isupper() and len(tok) >= 3:
            low = tok.lower()
            if low not in _STOPWORDS_CAP and not low.isdigit():
                # Keep even if idx == 0 unless it's a stopword (already filtered)
                entities.add(low)

    # 3. Quoted titles ("...") and 4-digit historical/modern years (1000-2099)
    for qm in re.finditer(r'["“]([^"”]{3,45})["”]', text):
        q_norm = re.sub(r"\s+", " ", qm.group(1).strip().lower())
        if len(q_norm) >= 3 and q_norm not in _STOPWORDS_CAP:
            entities.add(q_norm)

    for ym in re.finditer(r"\b(1[0-9]{3}|20[0-9]{2})\b", text):
        entities.add(ym.group(1))

    return entities


def decompose_passages_to_units(
    passages: Sequence[Dict[str, object]],
    use_discourse_anchoring: bool = True,
) -> List[DiscourseUnit]:
    """
    Decomposes retrieved Top-K passages into fine-grained DiscourseUnits with
    document-title anchoring and local coreference-safe scoring context.

    Each item in `passages` supports either:
      - {"title": str, "sentences": List[str]} (HotpotQA / 2WikiMultiHopQA format), or
      - {"title": str, "text": str} (MuSiQue / TriviaQA format).
    """
    units: List[DiscourseUnit] = []
    uid = 0

    for doc_idx, p in enumerate(passages):
        title = str(p.get("title") or f"Passage {doc_idx + 1}").strip()
        raw_sents = p.get("sentences")
        if isinstance(raw_sents, list) and len(raw_sents) > 0:
            sents: List[str] = []
            for rs in raw_sents:
                s_clean = re.sub(r"\s+", " ", str(rs).strip())
                if s_clean:
                    if len(s_clean.split()) > 85:
                        sents.extend(split_into_sentences(s_clean))
                    else:
                        sents.append(s_clean)
        else:
            body = str(p.get("text") or p.get("paragraph_text") or "").strip()
            sents = split_into_sentences(body)

        if not sents:
            continue

        lead_gloss = _extract_lead_gloss(sents[0], title)

        for sent_idx, sent in enumerate(sents):
            if use_discourse_anchoring:
                prompt_text = f"[{title}] {sent}"
                needs_repair = bool(sent_idx > 0 and _ANAPHORA_PREFIX.search(sent))
                if needs_repair:
                    scoring_text = f"[{title} | {lead_gloss}] {sent}"
                else:
                    scoring_text = prompt_text
            else:
                prompt_text = sent
                scoring_text = sent
                needs_repair = False

            ents = extract_bridge_entities(f"{title} {sent}")
            units.append(
                DiscourseUnit(
                    unit_id=uid,
                    doc_idx=doc_idx,
                    sent_idx=sent_idx,
                    title=title,
                    raw_sentence=sent,
                    prompt_text=prompt_text,
                    scoring_text=scoring_text,
                    has_anaphora_repair=needs_repair,
                    entities=ents,
                )
            )
            uid += 1

    return units


def compute_bipartite_entity_bridge_scores(
    query: str,
    units: Sequence[DiscourseUnit],
    anchor_scores: np.ndarray,
    damping_step2: float = 0.45,
    top_anchor_quantile: float = 0.70,
) -> np.ndarray:
    """
    Executes Two-Step Damped Bipartite Entity-Bridge Propagation (CEBP) over the
    Discourse-Unit <-> Bridge-Entity graph G = (U, E, W).

    Captures both explicit Wikipedia title-hyperlink bridges (Hop-1 sentence mentions
    Hop-2 document title) and rare shared entity/year bridges across 2 to 4 hops.
    Returns normalized bridge salience in [0, 1] for all M units.
    """
    m = len(units)
    if m == 0:
        return np.zeros(0, dtype=np.float32)

    anchor = np.asarray(anchor_scores, dtype=np.float64)
    if np.ptp(anchor) < 1e-8:
        return np.zeros(m, dtype=np.float32)

    # Normalize initial anchor scores into [0, 1]
    a_min, a_max = float(np.min(anchor)), float(np.max(anchor))
    a_norm = (anchor - a_min) / (a_max - a_min + 1e-8)

    q_entities = extract_bridge_entities(query)
    q_lower = query.lower()

    # Build entity -> unit incidence lists and inverse document frequency weights
    entity_to_units: Dict[str, List[int]] = {}
    doc_freq: Dict[str, Set[int]] = {}
    norm_titles: List[str] = []
    unit_raw_lower: List[str] = []

    for i, u in enumerate(units):
        t_clean = re.sub(r"\([^)]*\)", "", u.title).strip().lower()
        norm_titles.append(t_clean)
        unit_raw_lower.append(u.raw_sentence.lower())
        for e in u.entities:
            if e in q_entities:
                continue  # Bridge entities must discover NEW intermediate concepts beyond q
            entity_to_units.setdefault(e, []).append(i)
            doc_freq.setdefault(e, set()).add(u.doc_idx)

    num_docs = max(1, len({u.doc_idx for u in units}))
    entity_idf: Dict[str, float] = {}
    for e, dset in doc_freq.items():
        # Entities appearing in >=2 distinct documents (and not ubiquitous across all docs) act as bridges
        if 2 <= len(dset) <= max(2, int(0.6 * num_docs)):
            entity_idf[e] = math.log((1.0 + num_docs) / (1.0 + len(dset))) + 0.5

    def _propagate_once(source_activation: np.ndarray) -> np.ndarray:
        thresh = float(np.quantile(source_activation, top_anchor_quantile))
        active_idx = np.where(source_activation >= max(thresh, 1e-4))[0]
        if len(active_idx) == 0:
            return np.zeros(m, dtype=np.float64)

        out = np.zeros(m, dtype=np.float64)

        # Channel A: Cross-document Title-Mention Hyperlink Bridge
        for src_i in active_idx:
            src_w = float(source_activation[src_i])
            src_doc = units[src_i].doc_idx
            src_sent_low = unit_raw_lower[src_i]
            for dst_i in range(m):
                if units[dst_i].doc_idx == src_doc:
                    continue
                dst_title = norm_titles[dst_i]
                if (
                    len(dst_title) >= 4
                    and dst_title not in q_lower
                    and dst_title in src_sent_low
                ):
                    # Lead sentence of target bridged document gets minor structural bonus
                    lead_bonus = 1.15 if units[dst_i].sent_idx == 0 else 1.0
                    out[dst_i] = max(out[dst_i], 1.25 * src_w * lead_bonus)

        # Channel B: Rare Entity Bipartite Message Passing
        for e, idf_w in entity_idf.items():
            inc = entity_to_units[e]
            # Find strongest source activation per document for entity e
            best_src_w = 0.0
            best_src_doc = -1
            second_src_w = 0.0
            for idx_u in inc:
                w_u = float(source_activation[idx_u])
                if w_u >= thresh:
                    if w_u > best_src_w:
                        if units[idx_u].doc_idx != best_src_doc:
                            second_src_w = best_src_w
                        best_src_w = w_u
                        best_src_doc = units[idx_u].doc_idx
                    elif units[idx_u].doc_idx != best_src_doc and w_u > second_src_w:
                        second_src_w = w_u

            if best_src_w <= 0.0:
                continue

            for dst_i in inc:
                eff_src = (
                    best_src_w
                    if units[dst_i].doc_idx != best_src_doc
                    else second_src_w
                )
                if eff_src > 0.0:
                    out[dst_i] += 0.35 * idf_w * eff_src

        return out

    # Step 1 discovers Hop-2 units; Step 2 discovers Hop-3/4 units (crucial for MuSiQue)
    bridge_step1 = _propagate_once(a_norm)
    if np.max(bridge_step1) > 1e-8:
        b1_norm = bridge_step1 / (np.max(bridge_step1) + 1e-8)
        bridge_step2 = _propagate_once(0.5 * a_norm + 0.5 * b1_norm)
    else:
        bridge_step2 = np.zeros(m, dtype=np.float64)

    total_bridge = bridge_step1 + damping_step2 * bridge_step2
    max_b = float(np.max(total_bridge))
    if max_b > 1e-8:
        # Bounded denominator prevents weak accidental single-token matches from inflating to 1.0
        total_bridge = total_bridge / max(max_b, 1.05)
    return total_bridge.astype(np.float32)
