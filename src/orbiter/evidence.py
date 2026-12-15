from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Iterable

from .schemas import (
    FORBIDDEN_INFERENCE_FIELDS,
    DecisionPoint,
    EvidenceObservation,
    HypothesisRecord,
    OrderId,
)


def _contains_forbidden_key(value: Any) -> bool:
    if isinstance(value, dict):
        if FORBIDDEN_INFERENCE_FIELDS.intersection(value):
            return True
        return any((_contains_forbidden_key(item) for item in value.values()))
    if isinstance(value, (list, tuple)):
        return any((_contains_forbidden_key(item) for item in value))
    return False


def _time_leq(left: datetime, right: datetime) -> bool:
    if left.tzinfo is None and right.tzinfo is not None:
        left = left.replace(tzinfo=right.tzinfo)
    elif left.tzinfo is not None and right.tzinfo is None:
        right = right.replace(tzinfo=left.tzinfo)
    return left <= right


@dataclass
class EvidenceLedger:
    decision: DecisionPoint
    _observations: list[EvidenceObservation] = field(default_factory=list)
    _ids: set[str] = field(default_factory=set)

    @property
    def observations(self) -> tuple[EvidenceObservation, ...]:
        return tuple(self._observations)

    def get(self, evidence_id: str) -> EvidenceObservation | None:
        return next(
            (item for item in self._observations if item.evidence_id == evidence_id),
            None,
        )

    def add(self, draft: EvidenceObservation) -> EvidenceObservation:
        reasons = []
        candidate_ids = set(self.decision.candidate_ids)
        if draft.evidence_id in self._ids:
            raise ValueError("duplicate_evidence")
        if (
            draft.candidate_order_id not in candidate_ids
            or draft.rival_order_id not in candidate_ids
        ):
            reasons.append("evidence references an unknown candidate")
        if draft.candidate_order_id == draft.rival_order_id:
            reasons.append("candidate and rival must differ")
        if not draft.provenance:
            reasons.append("missing provenance")
        if not _time_leq(draft.as_of, self.decision.decision_time):
            reasons.append("evidence is not time-safe")
        if _contains_forbidden_key(draft.measurements):
            reasons.append("evidence measurements contain a forbidden inference field")
        valid_claim_ids = {draft.candidate_order_id, draft.rival_order_id}
        if any(
            (claim.candidate_order_id not in valid_claim_ids for claim in draft.claims)
        ):
            reasons.append("claim is not directed at the tested candidate pair")
        if draft.admissibility_reason and draft.admissibility_reason != "not checked":
            reasons.append(draft.admissibility_reason)
        admitted = draft.model_copy(
            update={
                "admissible": not reasons,
                "admissibility_reason": "admissible"
                if not reasons
                else "; ".join(reasons),
            }
        )
        self._ids.add(admitted.evidence_id)
        self._observations.append(admitted)
        return admitted

    def pair_observations(
        self, first: OrderId, second: OrderId, *, admissible_only: bool = True
    ) -> tuple[EvidenceObservation, ...]:
        pair = {first, second}
        return tuple(
            (
                observation
                for observation in self._observations
                if {observation.candidate_order_id, observation.rival_order_id} == pair
                and (observation.admissible or not admissible_only)
            )
        )

    def hypothesis_records(
        self, hypothesis_ids: dict[OrderId, str]
    ) -> tuple[HypothesisRecord, ...]:
        support: dict[OrderId, list[str]] = defaultdict(list)
        contradict: dict[OrderId, list[str]] = defaultdict(list)
        for observation in self._observations:
            if not observation.admissible:
                continue
            for claim in observation.claims:
                target = support if claim.direction == "support" else contradict
                target[claim.candidate_order_id].append(observation.evidence_id)
        records = []
        for order_id, hypothesis_id in hypothesis_ids.items():
            positive = tuple(dict.fromkeys(support[order_id]))
            negative = tuple(dict.fromkeys(contradict[order_id]))
            if positive and negative:
                status = "contested"
            elif positive:
                status = "supported"
            elif negative:
                status = "contradicted"
            else:
                status = "untested"
            records.append(
                HypothesisRecord(
                    hypothesis_id=hypothesis_id,
                    candidate_order_id=order_id,
                    status=status,
                    supporting_evidence_ids=positive,
                    contradicting_evidence_ids=negative,
                )
            )
        return tuple(records)

    def cited(self, evidence_ids: Iterable[str]) -> tuple[EvidenceObservation, ...]:
        requested = list(evidence_ids)
        found = {item.evidence_id: item for item in self._observations}
        return tuple(
            (found[evidence_id] for evidence_id in requested if evidence_id in found)
        )
