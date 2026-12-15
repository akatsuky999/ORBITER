from __future__ import annotations

import hashlib
import math
from collections import Counter, defaultdict
from itertools import combinations
from typing import Sequence

import numpy as np

from .schemas import (
    CandidateDiagnostic,
    CueAdvantage,
    DecisionPoint,
    DisagreementReport,
    KendallRecord,
    OrderId,
    PrincipalTradeoff,
    ProposalBundle,
    ProposerDiagnostic,
    VoteRecord,
)

_CUE_META = {
    "distance": ("distance_to_courier_m", "m"),
    "deadline": ("deadline_remaining_s", "s"),
    "waiting_time": ("wait_time_s", "s"),
    "aoi_density": ("aoi_density", "orders"),
}


def stable_tie_key(decision_id: str, namespace: str, value: object) -> str:
    payload = f"{decision_id}\x1f{namespace}\x1f{value}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def competition_ranks(scores: Sequence[float]) -> tuple[int, ...]:
    values = np.asarray(scores, dtype=float)
    return tuple((int(1 + np.sum(values > value)) for value in values))


def minmax_normalize(scores: Sequence[float]) -> tuple[float, ...]:
    values = np.asarray(scores, dtype=float)
    minimum = float(np.min(values))
    span = float(np.max(values) - minimum)
    if span <= 0:
        return tuple((0.0 for _ in values))
    return tuple((float((value - minimum) / span) for value in values))


def score_concentration(normalized_scores: Sequence[float]) -> float:
    values = np.asarray(normalized_scores, dtype=float)
    if len(values) <= 1 or float(values.sum()) <= 0:
        return 0.0
    probabilities = values / values.sum()
    positive = probabilities[probabilities > 0]
    entropy = -float(np.sum(positive * np.log(positive)))
    concentration = 1.0 - entropy / math.log(len(values))
    return float(min(1.0, max(0.0, concentration)))


def kendall_tau_b(left: Sequence[int], right: Sequence[int]) -> float | None:
    if len(left) != len(right):
        raise ValueError("Kendall vectors must have equal length")
    concordant = discordant = left_ties = right_ties = 0
    for i, j in combinations(range(len(left)), 2):
        dx = left[i] - left[j]
        dy = right[i] - right[j]
        if dx == 0 and dy == 0:
            continue
        if dx == 0:
            left_ties += 1
        elif dy == 0:
            right_ties += 1
        elif (dx > 0) == (dy > 0):
            concordant += 1
        else:
            discordant += 1
    denominator = math.sqrt(
        (concordant + discordant + left_ties) * (concordant + discordant + right_ties)
    )
    if denominator == 0:
        return None
    return float((concordant - discordant) / denominator)


def utility_percentiles(
    values: Sequence[float], *, higher_is_better: bool
) -> tuple[float, ...]:
    raw = np.asarray(values, dtype=float)
    utility = raw if higher_is_better else -raw
    if len(utility) == 1:
        return (0.5,)
    out = []
    for value in utility:
        lower = int(np.sum(utility < value))
        equal_other = int(np.sum(utility == value)) - 1
        out.append(float((lower + 0.5 * equal_other) / (len(utility) - 1)))
    return tuple(out)


def _ranked_ids(
    decision_id: str,
    proposer_name: str,
    candidate_ids: Sequence[OrderId],
    scores: Sequence[float],
) -> tuple[OrderId, ...]:
    rows = zip(candidate_ids, scores)
    return tuple(
        (
            order_id
            for order_id, _ in sorted(
                rows,
                key=lambda row: (
                    -float(row[1]),
                    stable_tie_key(decision_id, proposer_name, row[0]),
                ),
            )
        )
    )


def _proposer_diagnostics(bundle: ProposalBundle) -> tuple[ProposerDiagnostic, ...]:
    diagnostics = []
    for proposer in bundle.proposers:
        normalized = minmax_normalize(proposer.scores)
        ranks = competition_ranks(proposer.scores)
        ranked_ids = _ranked_ids(
            bundle.decision_id, proposer.name, bundle.candidate_ids, proposer.scores
        )
        diagnostics.append(
            ProposerDiagnostic(
                name=proposer.name,
                family=proposer.family,
                raw_scores=proposer.scores,
                normalized_scores=normalized,
                ranks=ranks,
                ranked_order_ids=ranked_ids,
                top1_order_id=ranked_ids[0],
                concentration=score_concentration(normalized),
                contextual_reliability=proposer.contextual_reliability,
            )
        )
    return tuple(diagnostics)


def _vote_entropy(top1: Sequence[OrderId]) -> float:
    total = len(top1)
    if total <= 1:
        return 0.0
    probabilities = np.asarray(list(Counter(top1).values()), dtype=float) / total
    entropy = -float(np.sum(probabilities * np.log(probabilities)))
    return float(entropy / math.log(total))


def _cue_arrays(
    decision: DecisionPoint,
) -> tuple[dict[str, tuple[float, ...]], dict[OrderId, int]]:
    aoi_counts = Counter((candidate.aoi_id for candidate in decision.candidates))
    densities = {
        candidate.order_id: int(aoi_counts[candidate.aoi_id])
        for candidate in decision.candidates
    }
    raw = {
        "distance": tuple(
            (candidate.distance_to_courier_m for candidate in decision.candidates)
        ),
        "deadline": tuple(
            (candidate.deadline_remaining_s for candidate in decision.candidates)
        ),
        "waiting_time": tuple(
            (candidate.wait_time_s for candidate in decision.candidates)
        ),
        "aoi_density": tuple(
            (float(densities[candidate.order_id]) for candidate in decision.candidates)
        ),
    }
    return (raw, densities)


def _build_tradeoff(
    decision: DecisionPoint,
    reference: OrderId,
    rival: OrderId,
    cue_percentiles: dict[OrderId, dict[str, float]],
    densities: dict[OrderId, int],
) -> PrincipalTradeoff:
    reference_candidate = decision.candidate(reference)
    rival_candidate = decision.candidate(rival)
    raw_reference = {
        "distance": reference_candidate.distance_to_courier_m,
        "deadline": reference_candidate.deadline_remaining_s,
        "waiting_time": reference_candidate.wait_time_s,
        "aoi_density": float(densities[reference]),
    }
    raw_rival = {
        "distance": rival_candidate.distance_to_courier_m,
        "deadline": rival_candidate.deadline_remaining_s,
        "waiting_time": rival_candidate.wait_time_s,
        "aoi_density": float(densities[rival]),
    }
    differences = {
        cue: float(cue_percentiles[reference][cue] - cue_percentiles[rival][cue])
        for cue in _CUE_META
    }
    positive = [(cue, gap) for cue, gap in differences.items() if gap > 1e-12]
    negative = [(cue, gap) for cue, gap in differences.items() if gap < -1e-12]
    reference_best = (
        max(positive, key=lambda row: (row[1], row[0])) if positive else None
    )
    rival_best = min(negative, key=lambda row: (row[1], row[0])) if negative else None

    def advantage(
        row: tuple[str, float] | None, favored: OrderId
    ) -> CueAdvantage | None:
        if row is None:
            return None
        cue, gap = row
        return CueAdvantage(
            cue=cue,
            favored_order_id=favored,
            percentile_gap=abs(float(gap)),
            reference_value=float(raw_reference[cue]),
            rival_value=float(raw_rival[cue]),
            unit=_CUE_META[cue][1],
        )

    reference_advantage = advantage(reference_best, reference)
    rival_advantage = advantage(rival_best, rival)
    if reference_advantage and rival_advantage:
        question = f"Does Order {rival}'s {rival_advantage.cue} advantage outweigh Order {reference}'s {reference_advantage.cue} advantage?"
    elif rival_advantage:
        question = f"Is Order {rival}'s {rival_advantage.cue} advantage sufficient to replace Order {reference}?"
    elif reference_advantage:
        question = f"Does evidence preserve Order {reference}'s {reference_advantage.cue} advantage over Order {rival}?"
    else:
        question = (
            f"What admissible evidence separates tied Orders {reference} and {rival}?"
        )
    return PrincipalTradeoff(
        reference_order_id=reference,
        rival_order_id=rival,
        reference_advantage=reference_advantage,
        rival_advantage=rival_advantage,
        raw_differences={
            "reference_minus_rival_distance_m": raw_reference["distance"]
            - raw_rival["distance"],
            "reference_minus_rival_deadline_s": raw_reference["deadline"]
            - raw_rival["deadline"],
            "reference_minus_rival_wait_s": raw_reference["waiting_time"]
            - raw_rival["waiting_time"],
            "reference_minus_rival_aoi_density": raw_reference["aoi_density"]
            - raw_rival["aoi_density"],
        },
        verification_question=question,
    )


def analyze_disagreement(
    decision: DecisionPoint, bundle: ProposalBundle, *, hypothesis_min_size: int = 3
) -> DisagreementReport:
    if (
        type(decision) is not DecisionPoint
        or decision.decision_id != bundle.decision_id
        or decision.candidate_ids != bundle.candidate_ids
    ):
        raise ValueError("proposal_alignment")
    diagnostics = _proposer_diagnostics(bundle)
    candidate_ids = bundle.candidate_ids
    id_to_idx = {order_id: index for index, order_id in enumerate(candidate_ids)}
    rrf = {
        order_id: float(
            sum((1.0 / diagnostic.ranks[index] for diagnostic in diagnostics))
        )
        for index, order_id in enumerate(candidate_ids)
    }
    rank_spans = {
        order_id: int(
            max((diagnostic.ranks[index] for diagnostic in diagnostics))
            - min((diagnostic.ranks[index] for diagnostic in diagnostics))
        )
        for index, order_id in enumerate(candidate_ids)
    }
    top1 = [diagnostic.top1_order_id for diagnostic in diagnostics]
    vote_names: dict[OrderId, list[str]] = defaultdict(list)
    for diagnostic in diagnostics:
        vote_names[diagnostic.top1_order_id].append(diagnostic.name)
    votes = tuple(
        (
            VoteRecord(
                order_id=order_id,
                votes=len(names),
                share=len(names) / len(diagnostics),
                proposer_names=tuple(sorted(names)),
            )
            for order_id, names in sorted(
                vote_names.items(),
                key=lambda item: (
                    -len(item[1]),
                    -rrf[item[0]],
                    stable_tie_key(decision.decision_id, "votes", item[0]),
                ),
            )
        )
    )
    hypotheses = sorted(
        set(top1),
        key=lambda order_id: (
            -rrf[order_id],
            stable_tie_key(decision.decision_id, "hypothesis", order_id),
        ),
    )
    target_size = min(len(candidate_ids), max(2, int(hypothesis_min_size)))
    for order_id in sorted(
        candidate_ids,
        key=lambda value: (
            -rrf[value],
            stable_tie_key(decision.decision_id, "rrf", value),
        ),
    ):
        if len(hypotheses) >= target_size:
            break
        if order_id not in hypotheses:
            hypotheses.append(order_id)
    reference_diagnostic = min(
        diagnostics,
        key=lambda diagnostic: (
            -diagnostic.contextual_reliability,
            stable_tie_key(decision.decision_id, "reference_proposer", diagnostic.name),
        ),
    )
    reference = reference_diagnostic.top1_order_id
    rivals = [order_id for order_id in hypotheses if order_id != reference]
    if not rivals:
        rivals = [order_id for order_id in candidate_ids if order_id != reference]
    leading_rival = min(
        rivals,
        key=lambda order_id: (
            -rrf[order_id],
            stable_tie_key(decision.decision_id, "leading_rival", order_id),
        ),
    )
    pairwise = tuple(
        (
            KendallRecord(
                left=left.name,
                right=right.name,
                tau_b=kendall_tau_b(left.ranks, right.ranks),
            )
            for left, right in combinations(diagnostics, 2)
        )
    )
    raw_cues, densities = _cue_arrays(decision)
    cue_arrays = {
        "distance": utility_percentiles(raw_cues["distance"], higher_is_better=False),
        "deadline": utility_percentiles(raw_cues["deadline"], higher_is_better=False),
        "waiting_time": utility_percentiles(
            raw_cues["waiting_time"], higher_is_better=True
        ),
        "aoi_density": utility_percentiles(
            raw_cues["aoi_density"], higher_is_better=True
        ),
    }
    cue_percentiles = {
        order_id: {cue: float(values[index]) for cue, values in cue_arrays.items()}
        for index, order_id in enumerate(candidate_ids)
    }
    candidate_diagnostics = tuple(
        (
            CandidateDiagnostic(
                order_id=order_id,
                rrf=rrf[order_id],
                rank_span=rank_spans[order_id],
                ranks_by_proposer={
                    diagnostic.name: diagnostic.ranks[id_to_idx[order_id]]
                    for diagnostic in diagnostics
                },
                distance_to_courier_m=decision.candidate(
                    order_id
                ).distance_to_courier_m,
                deadline_remaining_s=decision.candidate(order_id).deadline_remaining_s,
                wait_time_s=decision.candidate(order_id).wait_time_s,
                aoi_density=densities[order_id],
                cue_percentiles=cue_percentiles[order_id],
            )
            for order_id in candidate_ids
        )
    )
    return DisagreementReport(
        decision_id=decision.decision_id,
        candidate_ids=candidate_ids,
        proposer_diagnostics=diagnostics,
        hypothesis_order_ids=tuple(hypotheses),
        reference_proposer=reference_diagnostic.name,
        reference_order_id=reference,
        leading_rival_order_id=leading_rival,
        top1_votes=votes,
        normalized_vote_entropy=_vote_entropy(top1),
        pairwise_kendall_tau_b=pairwise,
        candidate_diagnostics=candidate_diagnostics,
        principal_tradeoff=_build_tradeoff(
            decision, reference, leading_rival, cue_percentiles, densities
        ),
    )
