"""
Unit tests verifying mathematical properties, exact set-function marginal identity,
CELF lazy-greedy equivalence, Branch-and-Bound exact optimality upper bounds,
cluster-header amortized token accounting, Stage-1 bridge-guided shortlisting,
2025-2026 baselines (B9, B10), and mechanistic grounding metrics of CARE-RAG.
"""

import sys
from pathlib import Path
import numpy as np

SRC_ROOT = Path(__file__).resolve().parents[1]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from care_rag.baselines import (
    baseline_b9_window_contextual_pruner,
    baseline_b10_entity_graph_topk,
)
from care_rag.calibrated_scorer import (
    CalibratedScorerConfig,
    calibrate_signal_distribution,
    compute_calibrated_relevance,
    compute_noisy_or_doc_priors,
)
from care_rag.discourse_graph import (
    compute_bipartite_entity_bridge_scores,
    compute_stage1_bridge_shortlist,
    decompose_passages_to_units,
)
from care_rag.entropy_scheduler import (
    EntropyBudgetConfig,
    compute_entropy_token_budget,
    render_scheduled_units,
    run_care_rag_refinement,
    schedule_coherent_u_order,
)
from care_rag.evaluation import (
    evaluate_context_grounding,
    evaluate_prediction,
    paired_bootstrap_significance,
)
from care_rag.submodular_selector import (
    SubmodularSelectorConfig,
    build_similarity_and_coverage_matrices,
    compute_exact_marginal_gain,
    evaluate_submodular_objective,
    select_submodular_evidence_set,
    solve_exact_submodular_knapsack,
)


def test_coreference_anchoring_bridge_propagation_and_shortlisting():
    passages = [
        {
            "title": "Inception",
            "is_supporting": True,
            "sentences": [
                "Inception is a 2010 science fiction action film written and directed by Christopher Nolan.",
                "It grossed over 836 million dollars worldwide.",
            ],
        },
        {
            "title": "Christopher Nolan",
            "is_supporting": True,
            "sentences": [
                "Christopher Edward Nolan is a British and American filmmaker.",
                "His younger brother Jonathan Nolan frequently collaborates on screenplays.",
            ],
        },
        {
            "title": "Jonathan Nolan",
            "is_supporting": True,
            "sentences": [
                "Jonathan Nolan was born on 6 June 1976 in London.",
            ],
        },
        {
            "title": "Random Distractor",
            "is_supporting": False,
            "sentences": [
                "Bananas are cultivated in tropical regions with high humidity.",
            ],
        },
    ]
    units = decompose_passages_to_units(passages, use_discourse_anchoring=True)
    assert len(units) == 6
    assert units[1].has_anaphora_repair is True
    assert "Inception" in units[1].scoring_text
    assert units[3].has_anaphora_repair is True

    anchor = np.array([0.95, 0.20, 0.25, 0.30, 0.15, 0.05], dtype=np.float32)
    bridge = compute_bipartite_entity_bridge_scores(
        query="When was the younger brother of the director of Inception born?",
        units=units,
        anchor_scores=anchor,
    )
    assert bridge[2] > 0.20
    assert bridge[3] > 0.20
    assert bridge[4] > 0.05
    assert bridge[5] == 0.0

    # Verify Stage-1 bridge-guided shortlisting rescues Hop-3 unit (idx 4) even if raw query lex=0
    dense_sims = np.array([0.85, 0.35, 0.30, 0.32, 0.18, 0.28], dtype=np.float32)
    lex_scores = np.array([5.2, 0.4, 0.2, 0.5, 0.0, 0.3], dtype=np.float32)
    short_idx = compute_stage1_bridge_shortlist(
        query="When was the younger brother of the director of Inception born?",
        units=units,
        dense_sims=dense_sims,
        lex_scores=lex_scores,
        shortlist_k=4,
    )
    assert 0 in short_idx and 3 in short_idx and 4 in short_idx
    assert 5 not in short_idx


def test_calibration_scale_invariance_and_noisy_or_prior():
    raw = np.array([0.1, 0.2, 0.5, 2.0, 10.0], dtype=np.float64)
    scaled = raw * 500.0 + 1234.0
    c1 = calibrate_signal_distribution(raw)
    c2 = calibrate_signal_distribution(scaled)
    assert np.allclose(c1, c2, atol=1e-6)
    assert np.all((c1 > 0.0) & (c1 < 1.0))
    assert np.all(np.diff(c1) > 0.0)

    passages = [
        {"title": "D1", "sentences": ["S1.", "S2."]},
        {"title": "D2", "sentences": ["S3."]},
    ]
    units = decompose_passages_to_units(passages)
    priors = compute_noisy_or_doc_priors(units, np.array([0.80, 0.50, 0.10]))
    assert priors[0] == priors[1]
    assert priors[0] > 0.80
    assert abs(priors[2] - 0.10) < 1e-6


def test_exact_marginal_identity_and_branch_and_bound_optimality():
    rng = np.random.default_rng(42)
    passages = [
        {"title": f"Doc{d}", "sentences": [f"Unique sentence {d}_{s} content words." for s in range(3)]}
        for d in range(4)
    ]
    units = decompose_passages_to_units(passages)
    for u in units:
        u.token_count = 20
        u.body_token_count = 15
        u.header_token_count = 5

    m = len(units)
    rel = rng.uniform(0.1, 0.95, size=m).astype(np.float64)
    emb = rng.normal(size=(m, 16)).astype(np.float64)
    cfg = SubmodularSelectorConfig(gamma_cov=0.25, lambda_red=0.50, tau_sim=0.55)

    dense_sim, psi_ex_sq, cov_idx, cov_w = build_similarity_and_coverage_matrices(
        units, rel, emb, cfg
    )

    # Verify exact mathematical identity: Delta F_q(u | S) == F_q(S U {u}) - F_q(S)
    # including C^1-smooth concave document-cluster saturation!
    cfg_sat = SubmodularSelectorConfig(
        gamma_cov=0.25, lambda_red=0.50, tau_sim=0.55, doc_sat_threshold=0.50, doc_sat_exponent=0.55
    )
    subset = [0, 1, 3, 7]
    f_base = evaluate_submodular_objective(
        subset,
        rel,
        dense_sim,
        psi_ex_sq,
        cov_idx,
        cov_w,
        cfg_sat.gamma_cov,
        cfg_sat.lambda_red,
        units=units,
        doc_sat_threshold=cfg_sat.doc_sat_threshold,
        doc_sat_exponent=cfg_sat.doc_sat_exponent,
        use_doc_saturation=True,
    )
    doc_masses = {}
    for idx_s in subset:
        doc_masses[units[idx_s].doc_idx] = doc_masses.get(units[idx_s].doc_idx, 0.0) + float(rel[idx_s])
    cov_max = np.max(np.maximum(0.0, dense_sim[np.ix_(cov_idx, subset)]), axis=1)
    for cand in range(m):
        if cand in subset:
            continue
        mg = compute_exact_marginal_gain(
            cand,
            subset,
            cov_max,
            rel,
            dense_sim,
            psi_ex_sq,
            cov_idx,
            cov_w,
            cfg_sat.gamma_cov,
            cfg_sat.lambda_red,
            current_doc_mass=doc_masses.get(units[cand].doc_idx, 0.0),
            doc_sat_threshold=cfg_sat.doc_sat_threshold,
            doc_sat_exponent=cfg_sat.doc_sat_exponent,
            use_doc_saturation=True,
        )
        f_new = evaluate_submodular_objective(
            subset + [cand],
            rel,
            dense_sim,
            psi_ex_sq,
            cov_idx,
            cov_w,
            cfg_sat.gamma_cov,
            cfg_sat.lambda_red,
            units=units,
            doc_sat_threshold=cfg_sat.doc_sat_threshold,
            doc_sat_exponent=cfg_sat.doc_sat_exponent,
            use_doc_saturation=True,
        )
        assert abs(mg - (f_new - f_base)) < 1e-11

    # Verify exact Branch-and-Bound global optimum >= CELF greedy value under concave saturation
    greedy_sel = select_submodular_evidence_set(units, rel, emb, token_budget=75, cfg=cfg_sat, enforce_early_stop=False)
    greedy_val = evaluate_submodular_objective(
        greedy_sel,
        rel,
        dense_sim,
        psi_ex_sq,
        cov_idx,
        cov_w,
        cfg_sat.gamma_cov,
        cfg_sat.lambda_red,
        units=units,
        doc_sat_threshold=cfg_sat.doc_sat_threshold,
        doc_sat_exponent=cfg_sat.doc_sat_exponent,
        use_doc_saturation=True,
    )
    opt_sel, opt_val, certified = solve_exact_submodular_knapsack(
        units, rel, emb, token_budget=75, cfg=cfg_sat, max_candidates=m
    )
    assert certified is True
    assert opt_val >= greedy_val - 1e-9
    assert greedy_val / max(opt_val, 1e-8) >= 0.90


def test_submodular_duplicate_suppression_and_cluster_header_deduplication():
    passages = [
        {"title": "DocA", "sentences": ["Marie Curie won the Nobel Prize in Physics in 1903."]},
        {"title": "DocB", "sentences": ["In 1903, Marie Curie was awarded the Nobel Prize in Physics."]},
        {"title": "DocC", "sentences": ["Marie Curie was born in Warsaw, Poland in 1867."]},
    ]
    units = decompose_passages_to_units(passages)
    for u in units:
        u.token_count = 15

    rel = np.array([0.92, 0.90, 0.78], dtype=np.float32)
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
    assert sel == [0, 2]

    # Verify deduplicated cluster header rendering
    multi_p = [{"title": "Inception", "sentences": ["First fact.", "Second fact."]}]
    u_m = decompose_passages_to_units(multi_p)
    rendered = render_scheduled_units([0, 1], u_m, use_u_schedule=True, deduplicate_cluster_headers=True)
    assert rendered == "[Inception] First fact. Second fact."
    assert rendered.count("[Inception]") == 1


def test_entropy_monotonicity_u_schedule_baselines_and_grounding():
    passages = [
        {
            "title": f"Doc{d}",
            "is_supporting": d in (0, 2),
            "sentences": [f"Fact {d}.1 about entity Mario Andretti.", f"Fact {d}.2 follow-up race."],
        }
        for d in range(4)
    ]
    units = decompose_passages_to_units(passages)
    for u in units:
        u.token_count = 20
        u.body_token_count = 16
        u.header_token_count = 4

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

    selected = [1, 0, 5, 4, 2]
    scores = np.array([0.95, 0.80, 0.70, 0.10, 0.88, 0.85, 0.10, 0.10], dtype=np.float32)
    ordered = schedule_coherent_u_order(selected, units, scores, use_u_schedule=True)
    assert ordered[:2] == [0, 1]
    assert ordered[-2:] == [4, 5]

    # Verify B9 & B10 baselines
    b9_ctx = baseline_b9_window_contextual_pruner(units, scores, threshold_tau=0.25, max_budget=80)
    b10_ctx = baseline_b10_entity_graph_topk("Who is Mario Andretti?", units, scores, fixed_budget=80)
    assert len(b9_ctx) > 10
    assert len(b10_ctx) > 10

    # Verify grounding metrics
    clean_ctx = "[Doc0] Fact 0.1 about entity Mario Andretti.\n[Doc2] Fact 2.1 about entity Mario Andretti."
    g_metrics = evaluate_context_grounding(clean_ctx, passages, ["Mario Andretti"])
    assert g_metrics["all_hop_recall"] == 100.0
    assert g_metrics["answer_in_context"] == 100.0
    assert g_metrics["support_word_snr"] >= 90.0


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


def test_default_configs_match_calibrated_dev400_manifest():
    import json

    manifest_path = (
        SRC_ROOT.parent / "04_Experimental_Outputs" / "logs" / "dev_400_calibrated_config.json"
    )
    if not manifest_path.exists():
        return
    locked = json.loads(manifest_path.read_text(encoding="utf-8"))["selected_hyperparameters"]
    sc = CalibratedScorerConfig()
    sel = SubmodularSelectorConfig()
    bud = EntropyBudgetConfig()

    assert abs(sc.w_cross - locked["w_cross"]) < 1e-6
    assert abs(sc.w_dense - locked["w_dense"]) < 1e-6
    assert abs(sc.w_lex - locked["w_lex"]) < 1e-6
    assert abs(sc.eta_bridge - locked["eta_bridge"]) < 1e-6
    assert abs(sel.gamma_cov - locked["gamma_cov"]) < 1e-6
    assert abs(sel.lambda_red - locked["lambda_red"]) < 1e-6
    assert abs(sel.tau_sim - locked["tau_sim"]) < 1e-6
    assert abs(sel.cost_smoothing - locked["cost_smoothing"]) < 1e-6
    assert abs(sel.cost_exponent - locked["cost_exponent"]) < 1e-6
    assert bud.b_min == locked["b_min"]
    assert bud.b_max == locked["b_max"]
    assert abs(bud.softmax_temp - locked["softmax_temp"]) < 1e-6
    assert abs(bud.rho_entropy - locked["rho_entropy"]) < 1e-6
