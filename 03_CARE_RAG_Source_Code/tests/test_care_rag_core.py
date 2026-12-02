"""
Unit tests verifying mathematical properties, budget constraints, coreference
anchoring, multi-hop entity-bridge propagation, intra-document chronological
U-scheduling, and QA evaluation metrics of CARE-RAG.
"""

import sys
from pathlib import Path
import numpy as np

SRC_ROOT = Path(__file__).resolve().parents[1]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from care_rag.discourse_graph import (
    decompose_passages_to_units,
    compute_bipartite_entity_bridge_scores,
)
from care_rag.calibrated_scorer import (
    CalibratedScorerConfig,
    calibrate_signal_distribution,
    compute_lexical_bm25_scores,
    compute_calibrated_relevance,
)
from care_rag.submodular_selector import (
    SubmodularSelectorConfig,
    select_submodular_evidence_set,
)
from care_rag.entropy_scheduler import (
    EntropyBudgetConfig,
    compute_entropy_token_budget,
    schedule_coherent_u_order,
    run_care_rag_refinement,
)
from care_rag.evaluation import (
    evaluate_prediction,
    paired_bootstrap_significance,
)


def test_coreference_anchoring_and_bridge_propagation():
    passages = [
        {
            "title": "Inception",
            "sentences": [
                "Inception is a 2010 science fiction action film written and directed by Christopher Nolan.",
                "It grossed over 836 million dollars worldwide.",
            ],
        },
        {
            "title": "Christopher Nolan",
            "sentences": [
                "Christopher Edward Nolan is a British and American filmmaker.",
                "His younger brother Jonathan Nolan frequently collaborates on screenplays.",
            ],
        },
        {
            "title": "Jonathan Nolan",
            "sentences": [
                "Jonathan Nolan was born on 6 June 1976 in London.",
            ],
        },
        {
            "title": "Random Distractor",
            "sentences": [
                "Bananas are cultivated in tropical regions with high humidity.",
            ],
        },
    ]
    units = decompose_passages_to_units(passages, use_discourse_anchoring=True)
    assert len(units) == 6
    # Sentence 1 of Inception starts with "It" -> must trigger coreference repair
    assert units[1].has_anaphora_repair is True
    assert "Inception" in units[1].scoring_text
    # Sentence 1 of Christopher Nolan starts with "His" -> must trigger coreference repair
    assert units[3].has_anaphora_repair is True

    # Simulate high Hop-1 anchor relevance on Inception sentence 0
    anchor = np.array([0.95, 0.20, 0.25, 0.30, 0.15, 0.05], dtype=np.float32)
    bridge = compute_bipartite_entity_bridge_scores(
        query="When was the younger brother of the director of Inception born?",
        units=units,
        anchor_scores=anchor,
    )
    # Hop-2 (Christopher Nolan) and Hop-3 (Jonathan Nolan) must receive strictly positive bridge mass,
    # whereas Random Distractor receives 0.0
    assert bridge[2] > 0.20
    assert bridge[3] > 0.20
    assert bridge[4] > 0.05  # 2nd-step bridge to Jonathan Nolan!
    assert bridge[5] == 0.0


def test_calibration_scale_invariance():
    raw = np.array([0.1, 0.2, 0.5, 2.0, 10.0], dtype=np.float64)
    scaled = raw * 500.0 + 1234.0
    c1 = calibrate_signal_distribution(raw)
    c2 = calibrate_signal_distribution(scaled)
    assert np.allclose(c1, c2, atol=1e-6)
    assert np.all((c1 > 0.0) & (c1 < 1.0))
    assert np.all(np.diff(c1) > 0.0)


def test_submodular_duplicate_suppression_and_budget():
    passages = [
        {"title": "DocA", "sentences": ["Marie Curie won the Nobel Prize in Physics in 1903."]},
        {"title": "DocB", "sentences": ["In 1903, Marie Curie was awarded the Nobel Prize in Physics."]},
        {"title": "DocC", "sentences": ["Marie Curie was born in Warsaw, Poland in 1867."]},
    ]
    units = decompose_passages_to_units(passages)
    for u in units:
        u.token_count = 15

    rel = np.array([0.92, 0.90, 0.78], dtype=np.float32)
    # DocA and DocB are near-identical embeddings; DocC is orthogonal
    emb = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.99, 0.05, 0.0],
            [0.10, 0.99, 0.0],
        ],
        dtype=np.float32,
    )
    cfg = SubmodularSelectorConfig(lambda_red=0.80, tau_sim=0.65, early_stop_ratio=0.05)
    sel = select_submodular_evidence_set(units, rel, emb, token_budget=32, cfg=cfg)
    # Budget allows 2 units (30 <= 32): must pick unit 0 and complementary unit 2, skipping clone unit 1
    assert sel == [0, 2]


def test_entropy_monotonicity_and_coherent_u_schedule():
    passages = [
        {"title": f"Doc{d}", "sentences": [f"Fact {d}.1 about entity.", f"Fact {d}.2 follow-up."]}
        for d in range(4)
    ]
    units = decompose_passages_to_units(passages)
    for u in units:
        u.token_count = 20

    # Concentrated single-peak relevance vs flat diffuse multi-hop relevance
    peaked = np.array([0.99, 0.05, 0.04, 0.03, 0.03, 0.02, 0.02, 0.01], dtype=np.float32)
    diffuse = np.array([0.82, 0.79, 0.78, 0.76, 0.75, 0.73, 0.70, 0.68], dtype=np.float32)

    b_low, h_low, _ = compute_entropy_token_budget("When did X happen?", units, peaked)
    b_high, h_high, _ = compute_entropy_token_budget(
        "Which director born earlier worked with both X's father and Y's founder?",
        units,
        diffuse,
    )
    assert h_high > h_low
    assert b_high > b_low

    # Verify intra-document chronological sentence ordering in U-schedule
    selected = [1, 0, 5, 4, 2]  # deliberately reversed sent_idx within Doc0 and Doc2
    scores = np.array([0.95, 0.80, 0.70, 0.10, 0.88, 0.85, 0.10, 0.10], dtype=np.float32)
    ordered = schedule_coherent_u_order(selected, units, scores, use_u_schedule=True)
    # Doc0 (peak 0.95) at head in chronological order [0, 1]; Doc2 (peak 0.88) at tail in order [4, 5]
    assert ordered[:2] == [0, 1]
    assert ordered[-2:] == [4, 5]


def test_metrics_and_bootstrap():
    res = evaluate_prediction("Answer: The 1976 Summer Olympics.", ["1976 Summer Olympics"])
    assert res["em"] == 100.0
    assert res["f1"] == 100.0
    assert res["sub_em"] == 100.0

    ours = [100.0, 100.0, 80.0, 90.0, 100.0] * 20
    base = [60.0, 50.0, 80.0, 40.0, 50.0] * 20
    stats = paired_bootstrap_significance(ours, base, n_resamples=2000)
    assert stats["mean_diff"] > 30.0
    assert stats["p_two_sided"] < 0.001
