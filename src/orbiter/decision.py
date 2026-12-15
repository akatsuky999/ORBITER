from __future__ import annotations

from .disagreement import stable_tie_key
from .schemas import DisagreementReport, OrderId


def fused_scores(report: DisagreementReport) -> dict[OrderId, float]:
    diagnostics = report.proposer_diagnostics
    denominator = sum((diagnostic.concentration for diagnostic in diagnostics))
    out: dict[OrderId, float] = {}
    for index, order_id in enumerate(report.candidate_ids):
        if denominator > 0:
            score = (
                sum(
                    (
                        diagnostic.concentration * diagnostic.normalized_scores[index]
                        for diagnostic in diagnostics
                    )
                )
                / denominator
            )
        else:
            score = sum(
                (diagnostic.normalized_scores[index] for diagnostic in diagnostics)
            ) / len(diagnostics)
        out[order_id] = float(score)
    return out


def order_by_fused(
    decision_id: str,
    order_ids: list[OrderId] | tuple[OrderId, ...],
    scores: dict[OrderId, float],
    *,
    namespace: str,
) -> list[OrderId]:
    return sorted(
        order_ids,
        key=lambda order_id: (
            -scores[order_id],
            stable_tie_key(decision_id, namespace, order_id),
        ),
    )


def strongest_rival(
    report: DisagreementReport, selected_order_id: OrderId, scores: dict[OrderId, float]
) -> OrderId:
    rivals = [
        order_id
        for order_id in report.hypothesis_order_ids
        if order_id != selected_order_id
    ]
    if not rivals:
        raise ValueError("the hypothesis set has no rival for the selected order")
    return order_by_fused(report.decision_id, rivals, scores, namespace="fusion")[0]


def fallback_selection(
    report: DisagreementReport, scores: dict[OrderId, float]
) -> OrderId:
    return order_by_fused(
        report.decision_id, report.hypothesis_order_ids, scores, namespace="fusion"
    )[0]


def build_final_ranking(
    report: DisagreementReport, selected_order_id: OrderId, scores: dict[OrderId, float]
) -> tuple[OrderId, ...]:
    if selected_order_id not in report.hypothesis_order_ids:
        raise ValueError("selected order is outside the initial hypothesis set")
    hypothesis_rivals = order_by_fused(
        report.decision_id,
        [
            order_id
            for order_id in report.hypothesis_order_ids
            if order_id != selected_order_id
        ],
        scores,
        namespace="fusion",
    )
    head = [selected_order_id, *hypothesis_rivals[:2]]
    remaining = order_by_fused(
        report.decision_id,
        [order_id for order_id in report.candidate_ids if order_id not in head],
        scores,
        namespace="fusion",
    )
    ranking = tuple([*head, *remaining])
    if len(ranking) != len(report.candidate_ids) or len(ranking) != len(set(ranking)):
        raise AssertionError("final ranking must contain every candidate exactly once")
    return ranking
