from __future__ import annotations

import math
from datetime import datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

OrderId = int
FORBIDDEN_INFERENCE_FIELDS = frozenset(
    {
        "next_chosen_order_id",
        "next_chosen_idx",
        "next_order_id",
        "actual_next_order_id",
        "target_order_id",
        "true_order_id",
        "selected_order_id",
        "label",
        "label_next",
        "target",
        "route_label",
        "full_future_seq",
        "full_future_ranks",
        "future_route",
        "future_service_order",
        "future_service_sequence",
        "future_completion_order",
        "future_completion_sequence",
        "ground_truth",
    }
)


def _find_forbidden_paths(
    value: Any,
    forbidden: set[str],
    *,
    path: tuple[str, ...] = (),
    allowed_root_fields: set[str] | None = None,
) -> list[str]:
    allowed_root_fields = allowed_root_fields or set()
    found: list[str] = []
    if isinstance(value, dict):
        for key, item in value.items():
            key_text = str(key)
            child_path = (*path, key_text)
            if key_text in forbidden and (
                not (not path and key_text in allowed_root_fields)
            ):
                found.append(".".join(child_path))
            found.extend(
                _find_forbidden_paths(
                    item,
                    forbidden,
                    path=child_path,
                    allowed_root_fields=allowed_root_fields,
                )
            )
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            found.extend(
                _find_forbidden_paths(
                    item,
                    forbidden,
                    path=(*path, str(index)),
                    allowed_root_fields=allowed_root_fields,
                )
            )
    return found


class FrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class CandidateOrder(FrozenModel):
    order_id: OrderId
    lng: float
    lat: float
    aoi_id: str
    aoi_type: int | None = None
    region_id: str | None = None
    accept_time: datetime
    time_window_start: datetime | None = None
    time_window_end: datetime | None = None
    distance_to_courier_m: float = Field(ge=0)
    deadline_remaining_s: float
    wait_time_s: float = Field(ge=0)

    @model_validator(mode="after")
    def validate_numbers(self) -> "CandidateOrder":
        numeric = (
            self.lng,
            self.lat,
            self.distance_to_courier_m,
            self.deadline_remaining_s,
            self.wait_time_s,
        )
        if not all((math.isfinite(float(value)) for value in numeric)):
            raise ValueError("candidate numeric fields must be finite")
        if not -180 <= self.lng <= 180 or not -90 <= self.lat <= 90:
            raise ValueError(
                "candidate coordinates are outside valid longitude/latitude bounds"
            )
        return self


class DecisionPoint(FrozenModel):
    decision_id: str = Field(min_length=1)
    city: str = Field(min_length=1)
    courier_id: str = Field(min_length=1)
    decision_time: datetime
    courier_lng: float
    courier_lat: float
    completed_today: int = Field(default=0, ge=0)
    time_of_day_seconds: int | None = Field(default=None, ge=0, le=86399)
    day_of_week: int | None = Field(default=None, ge=0, le=6)
    candidates: tuple[CandidateOrder, ...]

    @model_validator(mode="before")
    @classmethod
    def reject_inference_leakage(cls, value: Any) -> Any:
        if isinstance(value, dict):
            forbidden = set(FORBIDDEN_INFERENCE_FIELDS)
            allowed_root = (
                {"selected_order_id"}
                if "selected_order_id" in cls.model_fields
                else set()
            )
            leaked = sorted(
                _find_forbidden_paths(
                    value, forbidden, allowed_root_fields=allowed_root
                )
            )
            if leaked:
                raise ValueError(
                    f"inference record contains forbidden fields: {leaked}"
                )
        return value

    @model_validator(mode="after")
    def validate_state(self) -> "DecisionPoint":
        if len(self.candidates) < 2:
            raise ValueError("a decision point requires at least two candidates")
        ids = [candidate.order_id for candidate in self.candidates]
        if len(ids) != len(set(ids)):
            raise ValueError("candidate order IDs must be unique")
        if not math.isfinite(self.courier_lng) or not math.isfinite(self.courier_lat):
            raise ValueError("courier coordinates must be finite")
        if not -180 <= self.courier_lng <= 180 or not -90 <= self.courier_lat <= 90:
            raise ValueError(
                "courier coordinates are outside valid longitude/latitude bounds"
            )
        future_accepts = [
            candidate.order_id
            for candidate in self.candidates
            if candidate.accept_time > self.decision_time
        ]
        if future_accepts:
            raise ValueError(
                f"candidates accepted after decision time: {future_accepts}"
            )
        for c in self.candidates:
            if (
                abs(
                    (self.decision_time - c.accept_time).total_seconds() - c.wait_time_s
                )
                > 1
            ):
                raise ValueError("wait_time_s")
            if (
                c.time_window_end
                and abs(
                    (c.time_window_end - self.decision_time).total_seconds()
                    - c.deadline_remaining_s
                )
                > 1
            ):
                raise ValueError("deadline_remaining_s")
        return self

    @property
    def candidate_ids(self) -> tuple[OrderId, ...]:
        return tuple((candidate.order_id for candidate in self.candidates))

    def candidate(self, order_id: OrderId) -> CandidateOrder:
        for candidate in self.candidates:
            if candidate.order_id == order_id:
                return candidate
        raise KeyError(f"unknown candidate order ID: {order_id}")


class HistoryRecord(DecisionPoint):
    split: Literal["train"] = "train"
    selected_order_id: OrderId

    @model_validator(mode="after")
    def validate_selected(self) -> "HistoryRecord":
        if self.selected_order_id not in self.candidate_ids:
            raise ValueError(
                "historical selected order is absent from its candidate set"
            )
        return self


class LabelRecord(FrozenModel):
    decision_id: str = Field(min_length=1)
    selected_order_id: OrderId


class ProposerScores(FrozenModel):
    name: str = Field(min_length=1, max_length=64, pattern=r"^[a-zA-Z0-9_.-]+$")
    family: str = Field(min_length=1)
    scores: tuple[float, ...]
    contextual_reliability: float = Field(ge=0, le=1)
    score_direction: Literal["higher_is_better"] = "higher_is_better"

    @model_validator(mode="after")
    def finite_scores(self) -> "ProposerScores":
        if not self.scores or not all(
            (math.isfinite(float(value)) for value in self.scores)
        ):
            raise ValueError("proposer scores must be a non-empty finite vector")
        return self


class ProposalBundle(FrozenModel):
    decision_id: str = Field(min_length=1)
    candidate_ids: tuple[OrderId, ...]
    proposers: tuple[ProposerScores, ...]

    @model_validator(mode="after")
    def validate_bundle(self) -> "ProposalBundle":
        if len(self.candidate_ids) < 2 or len(self.candidate_ids) != len(
            set(self.candidate_ids)
        ):
            raise ValueError(
                "proposal candidate IDs must be unique and contain at least two orders"
            )
        if len(self.proposers) < 2:
            raise ValueError("ORBITER requires at least two proposers")
        names = [proposer.name for proposer in self.proposers]
        if len(names) != len(set(names)):
            raise ValueError("proposer names must be unique")
        wrong = [
            p.name for p in self.proposers if len(p.scores) != len(self.candidate_ids)
        ]
        if wrong:
            raise ValueError(f"score length mismatch for proposers: {wrong}")
        return self


class ProposerDiagnostic(FrozenModel):
    name: str
    family: str
    raw_scores: tuple[float, ...]
    normalized_scores: tuple[float, ...]
    ranks: tuple[int, ...]
    ranked_order_ids: tuple[OrderId, ...]
    top1_order_id: OrderId
    concentration: float
    contextual_reliability: float


class VoteRecord(FrozenModel):
    order_id: OrderId
    votes: int
    share: float
    proposer_names: tuple[str, ...]


class KendallRecord(FrozenModel):
    left: str
    right: str
    tau_b: float | None


class CandidateDiagnostic(FrozenModel):
    order_id: OrderId
    rrf: float
    rank_span: int
    ranks_by_proposer: dict[str, int]
    distance_to_courier_m: float
    deadline_remaining_s: float
    wait_time_s: float
    aoi_density: int
    cue_percentiles: dict[str, float]


class CueAdvantage(FrozenModel):
    cue: Literal["distance", "deadline", "waiting_time", "aoi_density"]
    favored_order_id: OrderId
    percentile_gap: float
    reference_value: float
    rival_value: float
    unit: str


class PrincipalTradeoff(FrozenModel):
    reference_order_id: OrderId
    rival_order_id: OrderId
    reference_advantage: CueAdvantage | None
    rival_advantage: CueAdvantage | None
    raw_differences: dict[str, float]
    verification_question: str


class DisagreementReport(FrozenModel):
    decision_id: str
    candidate_ids: tuple[OrderId, ...]
    proposer_diagnostics: tuple[ProposerDiagnostic, ...]
    hypothesis_order_ids: tuple[OrderId, ...]
    reference_proposer: str
    reference_order_id: OrderId
    leading_rival_order_id: OrderId
    top1_votes: tuple[VoteRecord, ...]
    normalized_vote_entropy: float
    pairwise_kendall_tau_b: tuple[KendallRecord, ...]
    candidate_diagnostics: tuple[CandidateDiagnostic, ...]
    principal_tradeoff: PrincipalTradeoff


EvidenceDirection = Literal["support", "contradict"]


class EvidenceClaim(FrozenModel):
    candidate_order_id: OrderId
    direction: EvidenceDirection
    dimension: str
    summary: str


class EvidenceObservation(FrozenModel):
    evidence_id: str
    tool_name: str
    candidate_order_id: OrderId
    rival_order_id: OrderId
    conclusion: Literal["supports_candidate", "supports_rival", "mixed", "inconclusive"]
    claims: tuple[EvidenceClaim, ...] = ()
    measurements: dict[str, Any] = Field(default_factory=dict)
    provenance: tuple[str, ...]
    as_of: datetime
    assumptions: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()
    admissible: bool = False
    admissibility_reason: str = "not checked"


class HypothesisRecord(FrozenModel):
    hypothesis_id: str
    candidate_order_id: OrderId
    status: Literal["untested", "supported", "contradicted", "contested"] = "untested"
    supporting_evidence_ids: tuple[str, ...] = ()
    contradicting_evidence_ids: tuple[str, ...] = ()


class ComparisonRecord(FrozenModel):
    candidate_order_id: OrderId
    rival_order_id: OrderId
    question: str
    source: Literal["report", "controller", "critic"]
    resolved: bool = False
    recommended_tool: str | None = None


class ToolCallAction(FrozenModel):
    type: Literal["tool_call"]
    tool_name: str
    hypothesis_id: str
    candidate_order_id: OrderId
    rival_order_id: OrderId
    question: str
    change_condition: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class CompareAction(FrozenModel):
    type: Literal["compare"]
    candidate_order_id: OrderId
    rival_order_id: OrderId
    question: str
    reason: str


class ProposeAction(FrozenModel):
    type: Literal["propose"]
    selected_order_id: OrderId
    evidence_ids: tuple[str, ...]
    counterevidence_resolution: str = ""
    rationale: str
    stop_reason: str


ControllerAction = Annotated[
    ToolCallAction | CompareAction | ProposeAction, Field(discriminator="type")
]


class ControllerResponse(FrozenModel):
    summary: str
    action: ControllerAction


class MissingComparison(FrozenModel):
    candidate_order_id: OrderId
    rival_order_id: OrderId
    question: str
    recommended_tool: str | None = None


class CriticResponse(FrozenModel):
    verdict: Literal["approve", "reject", "request_evidence"]
    reason: str
    missing_comparison: MissingComparison | None = None

    @model_validator(mode="after")
    def validate_request(self) -> "CriticResponse":
        if self.verdict == "request_evidence" and self.missing_comparison is None:
            raise ValueError("request_evidence requires a missing_comparison")
        if self.verdict != "request_evidence" and self.missing_comparison is not None:
            raise ValueError("only request_evidence may include a missing_comparison")
        return self


class Decision(FrozenModel):
    ranked_order_ids: tuple[OrderId, ...]
    fusion_top: OrderId
    certified: bool
    termination: str

    @property
    def selected_order_id(self) -> OrderId:
        return self.ranked_order_ids[0]
