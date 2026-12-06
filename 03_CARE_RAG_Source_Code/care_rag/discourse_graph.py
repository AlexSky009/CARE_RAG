"""
Module 1 (CEBP): Coreference-Safe Discourse Anchoring, Unicode-Normalized
Two-Step Bipartite Entity-Bridge Graph Propagation, and Stage-1 Bridge-Guided Shortlisting.
"""

from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Set
import numpy as np
from scipy.stats import rankdata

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
    r"genus|family|organization|institution|station|airport|bridge|race|district))\b",
    flags=re.IGNORECASE,
)

_STOPWORDS_CAP = {
    "the", "a", "an", "in", "on", "at", "by", "for", "with", "from", "to", "of",
    "and", "or", "but", "as", "is", "are", "was", "were", "be", "been", "being",
    "he", "she", "it", "they", "his", "her", "their", "its", "this", "that",
    "these", "those", "who", "whom", "whose", "which", "what", "where", "when",
    "why", "how", "after", "before", "during", "since", "until", "while", "under",
    "over", "between", "among", "through", "into", "onto", "upon", "also", "both",
    "each", "other", "many", "most", "some", "such", "more", "only",
    "however", "therefore", "moreover", "furthermore", "meanwhile", "later",
    "early", "first", "second", "third", "one", "two", "three", "four", "five",
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december", "yes", "no",
}

_STROKE_MAP = str.maketrans(
    {"Đ": "D", "đ": "d", "Ø": "O", "ø": "o", "Ł": "L", "ł": "l", "ß": "ss", "Æ": "AE", "æ": "ae"}
)


def fold_diacritics_ascii(text: str) -> str:
    """
    Normalizes Latin/Vietnamese/European diacritics to canonical ASCII (e.g.,
    'Đà Nẵng' -> 'Da Nang', 'Orléans' -> 'Orleans', 'Beyoncé' -> 'Beyonce') so
    cross-document entity and title bridges match across orthographic variants.
    """
    if not text:
        return ""
    if text.isascii():
        return text
    mapped = text.translate(_STROKE_MAP)
    return unicodedata.normalize("NFKD", mapped).encode("ascii", "ignore").decode("ascii")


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
    body_token_count: int = 0
    header_token_count: int = 0
    is_supporting_doc: bool = False
    entities: Set[str] = field(default_factory=set)

    def marginal_tokens(self, doc_already_open: bool, deduplicate_headers: bool = True) -> int:
        """
        Cluster-header amortized token cost:
        If `deduplicate_headers` is True and `body_token_count > 0`, opening a new
        document pays `header_token_count + body_token_count`, whereas adding subsequent
        units from an already-selected document pays only `body_token_count`.
        """
        if deduplicate_headers and self.body_token_count > 0:
            if doc_already_open:
                return max(1, int(self.body_token_count))
            return max(1, int(self.header_token_count + self.body_token_count))
        return max(1, int(self.token_count))


def split_into_sentences(paragraph: str, max_words_per_unit: int = 75) -> List[str]:
    """
    Abbreviation-safe sentence splitter for encyclopedic and web RAG passages.
    Splits overly long semicolon/clause blocks to prevent 200-word mega-sentences.
    """
    text = re.sub(r"\s+", " ", (paragraph or "").strip())
    if not text:
        return []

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
            for start in range(0, len(words), 65):
                chunk = " ".join(words[start : start + 65]).strip()
                if chunk:
                    sentences.append(chunk)
        else:
            sentences.append(restored)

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
    Extracts diacritic-normalized proper-noun phrases, hyphenated compound names,
    quoted work titles, and 4-digit years for bipartite entity-bridge construction.
    """
    if not text:
        return set()
    ftext = fold_diacritics_ascii(text)
    entities: Set[str] = set()

    # 1. Multi-word capitalized proper noun spans (e.g., "Christopher Nolan", "Da Nang")
    for m in re.finditer(
        r"\b([A-Z][a-zA-Z0-9'-]+(?:\s+(?:of|the|and|de|von|van|di|la|le|in|at)\s+[A-Z][a-zA-Z0-9'-]+|\s+[A-Z][a-zA-Z0-9'-]+)+)\b",
        ftext,
    ):
        span = m.group(1).strip().lower()
        tokens = [t for t in span.split() if t not in _STOPWORDS_CAP]
        if tokens:
            entities.add(" ".join(tokens))
            for t in tokens:
                if len(t) >= 4:
                    entities.add(t)

    # 2. Single capitalized proper nouns & hyphenated surnames (e.g., "Llewyn-Smith")
    for tok in re.findall(r"\b[A-Za-z0-9'-]+\b", ftext):
        if tok[0].isupper() and len(tok) >= 3:
            low = tok.lower()
            if low not in _STOPWORDS_CAP and not low.isdigit():
                entities.add(low)
                if "-" in low:
                    for sub_t in low.split("-"):
                        if len(sub_t) >= 4 and sub_t not in _STOPWORDS_CAP:
                            entities.add(sub_t)

    # 3. Quoted titles ("...") and 4-digit historical/modern years (1000-2099)
    for qm in re.finditer(r'["“]([^"”]{3,45})["”]', ftext):
        q_norm = re.sub(r"\s+", " ", qm.group(1).strip().lower())
        if len(q_norm) >= 3 and q_norm not in _STOPWORDS_CAP:
            entities.add(q_norm)

    for ym in re.finditer(r"\b(1[0-9]{3}|20[0-9]{2})\b", ftext):
        entities.add(ym.group(1))

    return entities


def decompose_passages_to_units(
    passages: Sequence[Dict[str, object]],
    use_discourse_anchoring: bool = True,
) -> List[DiscourseUnit]:
    """
    Decomposes retrieved Top-K passages into fine-grained DiscourseUnits with
    document-title anchoring and local coreference-safe scoring context.
    """
    units: List[DiscourseUnit] = []
    uid = 0

    for doc_idx, p in enumerate(passages):
        title = str(p.get("title") or f"Passage {doc_idx + 1}").strip()
        is_sup = bool(p.get("is_supporting", False))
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
                    is_supporting_doc=is_sup,
                    entities=ents,
                )
            )
            uid += 1

    return units


def compute_bipartite_entity_bridge_scores(
    query: str,
    units: Sequence[DiscourseUnit],
    anchor_scores: np.ndarray,
    damping_step2: float = 0.50,
    top_anchor_quantile: float = 0.68,
) -> np.ndarray:
    """
    Executes Two-Step Damped Bipartite Entity-Bridge Propagation (CEBP) over the
    Discourse-Unit <-> Bridge-Entity graph G = (U, E, W) with ASCII diacritic folding
    and discourse-positional lead weighting on incoming title-hyperlink bridges.
    """
    m = len(units)
    if m == 0:
        return np.zeros(0, dtype=np.float32)

    anchor = np.asarray(anchor_scores, dtype=np.float64)
    if np.ptp(anchor) < 1e-8:
        return np.zeros(m, dtype=np.float32)

    a_min, a_max = float(np.min(anchor)), float(np.max(anchor))
    a_norm = (anchor - a_min) / (a_max - a_min + 1e-8)

    q_entities = extract_bridge_entities(query)
    q_folded_low = fold_diacritics_ascii(query).lower()

    entity_to_units: Dict[str, List[int]] = {}
    doc_freq: Dict[str, Set[int]] = {}
    norm_titles: List[str] = []
    unit_raw_lower: List[str] = []

    for i, u in enumerate(units):
        t_clean = re.sub(r"\([^)]*\)", "", fold_diacritics_ascii(u.title)).strip().lower()
        norm_titles.append(t_clean)
        unit_raw_lower.append(fold_diacritics_ascii(u.raw_sentence).lower())
        u_ents = u.entities if u.entities else extract_bridge_entities(f"{u.title} {u.raw_sentence}")
        for e in u_ents:
            if e in q_entities:
                continue
            entity_to_units.setdefault(e, []).append(i)
            doc_freq.setdefault(e, set()).add(u.doc_idx)

    num_docs = max(1, len({u.doc_idx for u in units}))
    entity_idf: Dict[str, float] = {}
    for e, dset in doc_freq.items():
        if 2 <= len(dset) <= max(2, int(0.6 * num_docs)):
            entity_idf[e] = math.log((1.0 + num_docs) / (1.0 + len(dset))) + 0.5

    def _propagate_once(source_activation: np.ndarray) -> np.ndarray:
        thresh = max(float(np.quantile(source_activation, top_anchor_quantile)), 0.12)
        active_idx = np.where(source_activation >= thresh)[0]
        if len(active_idx) == 0:
            return np.zeros(m, dtype=np.float64)

        out = np.zeros(m, dtype=np.float64)

        # Channel A: Cross-document Title-Mention Hyperlink Bridge with lead-sentence positional decay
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
                    and dst_title not in q_folded_low
                    and dst_title in src_sent_low
                ):
                    pos_weight = 1.25 / (1.0 + 0.25 * units[dst_i].sent_idx)
                    out[dst_i] = max(out[dst_i], pos_weight * src_w)

        # Channel B: Rare Entity Bipartite Message Passing
        for e, idf_w in entity_idf.items():
            inc = entity_to_units[e]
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
                    out[dst_i] += 0.38 * idf_w * eff_src

        return out

    bridge_step1 = _propagate_once(a_norm)
    if np.max(bridge_step1) > 1e-8:
        b1_norm = bridge_step1 / (np.max(bridge_step1) + 1e-8)
        bridge_step2 = _propagate_once(0.5 * a_norm + 0.5 * b1_norm)
    else:
        bridge_step2 = np.zeros(m, dtype=np.float64)

    total_bridge = bridge_step1 + damping_step2 * bridge_step2
    max_b = float(np.max(total_bridge))
    if max_b > 1e-8:
        total_bridge = total_bridge / max(max_b, 1.05)
    return total_bridge.astype(np.float32)


def _fast_rank_calibrate(scores: np.ndarray) -> np.ndarray:
    s = np.asarray(scores, dtype=np.float64)
    m = len(s)
    if m <= 1 or np.ptp(s) < 1e-9:
        return np.full(m, 0.5, dtype=np.float64)
    q_norm = (rankdata(s, method="average") - 0.5) / float(m)
    med = float(np.median(s))
    q75, q25 = np.percentile(s, [75, 25])
    sigma = max((float(q75 - q25) / 1.349), 0.30 * float(np.std(s)), 1e-6)
    z_prob = 1.0 / (1.0 + np.exp(-1.15 * np.clip((s - med) / sigma, -8.0, 8.0)))
    return 0.42 * q_norm + 0.58 * z_prob


def compute_stage1_bridge_shortlist(
    query: str,
    units: Sequence[DiscourseUnit],
    dense_sims: np.ndarray,
    lex_scores: np.ndarray,
    shortlist_k: int = 36,
) -> np.ndarray:
    """
    Stage-1 Bridge-Guided Shortlisting:
    Combines rank-calibrated dense bi-encoder alignment and moderate lexical BM25
    salience with online two-step bipartite entity-bridge propagation BEFORE invoking
    the cross-encoder, reserving a protected 25% bridge quota inside `shortlist_k`
    so multi-hop bridge sentences with zero query lexical overlap are retained.
    """
    m = len(units)
    if m == 0:
        return np.zeros(0, dtype=np.int64)
    if m <= shortlist_k:
        return np.arange(m, dtype=np.int64)

    qd = _fast_rank_calibrate(dense_sims)
    ql = _fast_rank_calibrate(lex_scores) if np.ptp(lex_scores) > 1e-8 else np.zeros(m)
    anchor_prior = 0.74 * qd + 0.26 * ql if np.ptp(lex_scores) > 1e-8 else qd

    bridge_prior = compute_bipartite_entity_bridge_scores(
        query=query,
        units=units,
        anchor_scores=anchor_prior,
        damping_step2=0.55,
        top_anchor_quantile=0.65,
    )
    b_arr = np.asarray(bridge_prior, dtype=np.float64)
    combined_prior = anchor_prior + 0.48 * b_arr

    k_bridge = max(1, shortlist_k // 4)
    k_main = shortlist_k - k_bridge

    chosen: List[int] = [int(i) for i in np.argsort(-combined_prior)[:k_main]]
    chosen_set = set(chosen)

    for b_idx in np.argsort(-b_arr):
        bi = int(b_idx)
        if len(chosen) >= shortlist_k:
            break
        if bi not in chosen_set and b_arr[bi] > 0.02:
            chosen.append(bi)
            chosen_set.add(bi)

    if len(chosen) < shortlist_k:
        for c_idx in np.argsort(-combined_prior):
            ci = int(c_idx)
            if len(chosen) >= shortlist_k:
                break
            if ci not in chosen_set:
                chosen.append(ci)
                chosen_set.add(ci)

    return np.sort(np.asarray(chosen, dtype=np.int64))
