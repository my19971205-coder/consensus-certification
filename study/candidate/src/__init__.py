"""Refactored core package for:
"Minimum-cost consensus with non-additive adjustment gains"

Implements:
- Foundational HFLTS metrics, consensus, cost, scores, and attribution (Section 3 & Appendix A)
- Algorithm 1: Grade-boundary dynamic programming (Section 4)
- Algorithm 2: Loss-based backward dynamic programming for ranking certification (Section 5.2)
- Proposition 5: Weight-class dynamic programming for ranking certification (Section 5.3)
- Retained controls: Endpoint frontier DP and Compact interval count-flow MILP
"""
from .data_loader import load_kunshan_case, normalize_rational_weights
from .grade_boundary_dp import GradeBoundaryResult, solve_grade_boundary_dp
from .metrics_and_attribution import (
    apply_plan,
    composite_scores,
    decompose_plan_interactions,
    endpoint_distance,
    global_consensus,
    identify_subgroups,
    multilevel_conflict_decomposition,
    plan_cost,
)
from .ranking_certification_dp import (
    BackwardLossGraph,
    MarginCertificate,
    build_backward_loss_graph,
    certify_all_pairs_backward_dp,
    certify_all_pairs_weight_class_dp,
    certify_pair_backward_dp,
    certify_pair_weight_class_dp,
)
from .reference_compact_milp import certify_rankings_compact_milp, solve_compact_interval_milp
from .reference_endpoint_dp import solve_endpoint_frontier_dp

__all__ = [
    "load_kunshan_case",
    "normalize_rational_weights",
    "endpoint_distance",
    "global_consensus",
    "plan_cost",
    "composite_scores",
    "apply_plan",
    "decompose_plan_interactions",
    "identify_subgroups",
    "multilevel_conflict_decomposition",
    "GradeBoundaryResult",
    "solve_grade_boundary_dp",
    "BackwardLossGraph",
    "MarginCertificate",
    "build_backward_loss_graph",
    "certify_pair_backward_dp",
    "certify_all_pairs_backward_dp",
    "certify_pair_weight_class_dp",
    "certify_all_pairs_weight_class_dp",
    "solve_endpoint_frontier_dp",
    "solve_compact_interval_milp",
    "certify_rankings_compact_milp",
]
