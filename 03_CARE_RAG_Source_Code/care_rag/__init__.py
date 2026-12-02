"""
CARE-RAG: Calibrated Discourse-Aware Submodular Context Compression and
Entropy-Budgeted Retrieval-Augmented Generation for Edge Small Language Models.

Author: Yuntian Lan (Xi'an Jiaotong-Liverpool University)
"""

from .discourse_graph import (
    DiscourseUnit,
    decompose_passages_to_units,
    compute_bipartite_entity_bridge_scores,
)
from .calibrated_scorer import (
    CalibratedScorerConfig,
    compute_lexical_bm25_scores,
    compute_calibrated_relevance,
)
from .submodular_selector import (
    SubmodularSelectorConfig,
    select_submodular_evidence_set,
)
from .entropy_scheduler import (
    EntropyBudgetConfig,
    compute_entropy_token_budget,
    schedule_coherent_u_order,
    run_care_rag_refinement,
)

__all__ = [
    "DiscourseUnit",
    "decompose_passages_to_units",
    "compute_bipartite_entity_bridge_scores",
    "CalibratedScorerConfig",
    "compute_lexical_bm25_scores",
    "compute_calibrated_relevance",
    "SubmodularSelectorConfig",
    "select_submodular_evidence_set",
    "EntropyBudgetConfig",
    "compute_entropy_token_budget",
    "schedule_coherent_u_order",
    "run_care_rag_refinement",
]
