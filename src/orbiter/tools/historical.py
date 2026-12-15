from __future__ import annotations

import hashlib
import math
from bisect import bisect_left
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Literal

import numpy as np

from ..disagreement import utility_percentiles
from ..schemas import (
    DecisionPoint,
    EvidenceClaim,
    EvidenceObservation,
    HistoryRecord,
    OrderId,
)
from .base import EvidenceTool, ToolContext
from .routing import haversine_m


def _time_lt(left: datetime, right: datetime) -> bool:
    if left.tzinfo is None and right.tzinfo is not None:
        left = left.replace(tzinfo=right.tzinfo)
    elif left.tzinfo is not None and right.tzinfo is None:
        right = right.replace(tzinfo=left.tzinfo)
    return left < right


def _time_of_day(decision: DecisionPoint) -> int:
    if decision.time_of_day_seconds is not None:
        return decision.time_of_day_seconds
    moment = decision.decision_time
    return moment.hour * 3600 + moment.minute * 60 + moment.second


def _day_of_week(decision: DecisionPoint) -> int:
    return (
        decision.day_of_week
        if decision.day_of_week is not None
        else decision.decision_time.weekday()
    )


def _context_vector(decision: DecisionPoint) -> np.ndarray:
    candidates = decision.candidates
    distances = np.asarray(
        [item.distance_to_courier_m for item in candidates], dtype=float
    )
    deadlines = np.asarray(
        [item.deadline_remaining_s for item in candidates], dtype=float
    )
    waits = np.asarray([item.wait_time_s for item in candidates], dtype=float)
    aoi_counts = Counter((item.aoi_id for item in candidates))
    tod_angle = 2 * math.pi * _time_of_day(decision) / 86400.0
    day_angle = 2 * math.pi * _day_of_week(decision) / 7.0
    return np.asarray(
        [
            len(candidates),
            math.sin(tod_angle),
            math.cos(tod_angle),
            math.sin(day_angle),
            math.cos(day_angle),
            decision.courier_lng,
            decision.courier_lat,
            decision.completed_today,
            float(np.mean(deadlines < 0)),
            float(np.median(distances)),
            float(np.percentile(distances, 75) - np.percentile(distances, 25)),
            float(np.median(deadlines)),
            float(np.percentile(deadlines, 75) - np.percentile(deadlines, 25)),
            float(np.median(waits)),
            float(np.percentile(waits, 75) - np.percentile(waits, 25)),
            float(max(aoi_counts.values())),
        ],
        dtype=float,
    )


def _role_vectors(decision: DecisionPoint) -> dict[OrderId, np.ndarray]:
    distances = [item.distance_to_courier_m for item in decision.candidates]
    deadlines = [item.deadline_remaining_s for item in decision.candidates]
    waits = [item.wait_time_s for item in decision.candidates]
    counts = Counter((item.aoi_id for item in decision.candidates))
    density = [float(counts[item.aoi_id]) for item in decision.candidates]
    values = (
        utility_percentiles(distances, higher_is_better=False),
        utility_percentiles(deadlines, higher_is_better=False),
        utility_percentiles(waits, higher_is_better=True),
        utility_percentiles(density, higher_is_better=True),
    )
    return {
        candidate.order_id: np.asarray(
            [column[index] for column in values], dtype=float
        )
        for index, candidate in enumerate(decision.candidates)
    }


_CONFLICT_CUES = ("distance", "deadline", "waiting_time", "aoi_density")


def _cue_utilities(decision: DecisionPoint) -> dict[str, tuple[float, ...]]:
    counts = Counter((item.aoi_id for item in decision.candidates))
    return {
        "distance": utility_percentiles(
            [item.distance_to_courier_m for item in decision.candidates],
            higher_is_better=False,
        ),
        "deadline": utility_percentiles(
            [item.deadline_remaining_s for item in decision.candidates],
            higher_is_better=False,
        ),
        "waiting_time": utility_percentiles(
            [item.wait_time_s for item in decision.candidates], higher_is_better=True
        ),
        "aoi_density": utility_percentiles(
            [float(counts[item.aoi_id]) for item in decision.candidates],
            higher_is_better=True,
        ),
    }


def _pair_conflict(
    decision: DecisionPoint, candidate_order_id: OrderId, rival_order_id: OrderId
) -> tuple[str, str, dict[str, float]] | None:
    ids = decision.candidate_ids
    candidate_index = ids.index(candidate_order_id)
    rival_index = ids.index(rival_order_id)
    utilities = _cue_utilities(decision)
    deltas = {
        cue: float(values[candidate_index] - values[rival_index])
        for cue, values in utilities.items()
    }
    candidate_cues = [cue for cue in _CONFLICT_CUES if deltas[cue] > 1e-12]
    rival_cues = [cue for cue in _CONFLICT_CUES if deltas[cue] < -1e-12]
    if not candidate_cues or not rival_cues:
        return None
    candidate_cue = max(candidate_cues, key=lambda cue: deltas[cue])
    rival_cue = max(rival_cues, key=lambda cue: -deltas[cue])
    return (candidate_cue, rival_cue, deltas)


def _cue_top_set(decision: DecisionPoint, cue: str) -> set[OrderId]:
    candidates = decision.candidates
    counts = Counter((item.aoi_id for item in candidates))
    if cue == "distance":
        values = [item.distance_to_courier_m for item in candidates]
        best = min(values)
    elif cue == "deadline":
        values = [item.deadline_remaining_s for item in candidates]
        best = min(values)
    elif cue == "waiting_time":
        values = [item.wait_time_s for item in candidates]
        best = max(values)
    elif cue == "aoi_density":
        values = [float(counts[item.aoi_id]) for item in candidates]
        best = max(values)
    else:
        raise ValueError(f"unknown conflict cue: {cue}")
    return {
        candidate.order_id
        for candidate, value in zip(candidates, values)
        if abs(float(value) - float(best)) <= 1e-12
    }


def _has_overdue(decision: DecisionPoint) -> bool:
    return any((item.deadline_remaining_s < 0 for item in decision.candidates))


def _daypart(decision: DecisionPoint) -> int:
    return _time_of_day(decision) // (6 * 3600)


def _circular_time_gap(left: int, right: int) -> int:
    gap = abs(left - right)
    return min(gap, 86400 - gap)


def _wilson(success: int, total: int) -> tuple[float, float]:
    if total <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    proportion = success / total
    denominator = 1 + z * z / total
    center = (proportion + z * z / (2 * total)) / denominator
    half = (
        z
        * math.sqrt(proportion * (1 - proportion) / total + z * z / (4 * total * total))
        / denominator
    )
    return (float(max(0.0, center - half)), float(min(1.0, center + half)))


@dataclass(frozen=True)
class AnalogResult:
    records: tuple[HistoryRecord, ...]
    distances: tuple[float, ...]


@dataclass(frozen=True)
class CalibrationResult:
    value: float | None
    sample_size: int
    record_count: int
    latest_time: datetime | None
    source_digest: str


def _time_key(moment: datetime) -> float:
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc).timestamp()


def _nearest_neighbor_distances(decision: DecisionPoint) -> tuple[float, ...]:
    candidates = decision.candidates
    rows = []
    for index, candidate in enumerate(candidates):
        origin = (candidate.lng, candidate.lat)
        distances = [
            haversine_m(origin, (other.lng, other.lat))
            for other_index, other in enumerate(candidates)
            if other_index != index
        ]
        if distances:
            rows.append(float(min(distances)))
    return tuple(rows)


class HistoricalIndex:
    def __init__(self, records: list[HistoryRecord]):
        if not records:
            raise ValueError("training history is required and cannot be empty")
        if any((record.split != "train" for record in records)):
            raise ValueError(
                "historical evidence may only use records marked split=train"
            )
        if len({r.decision_id for r in records}) != len(records):
            raise ValueError("duplicate_history")
        self.records = tuple(
            sorted(records, key=lambda r: (r.decision_time, r.decision_id))
        )
        records = self.records
        self._stats: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._waiting_samples: dict[tuple[str, str], tuple[float, ...]] = {}
        self._neighborhood_samples: dict[tuple[str, str], tuple[float, ...]] = {}
        self._city_time: dict[str, tuple[tuple[float, HistoryRecord], ...]] = {}
        self._city_courier_time: dict[
            tuple[str, str], tuple[tuple[float, HistoryRecord], ...]
        ] = {}
        self._city_timestamps: dict[str, tuple[float, ...]] = {}
        self._city_courier_timestamps: dict[tuple[str, str], tuple[float, ...]] = {}
        self._normalized_context: dict[tuple[str, str], np.ndarray] = {}
        for record in records:
            key = (record.city, record.decision_id)
            self._waiting_samples[key] = tuple(
                (float(item.wait_time_s) for item in record.candidates)
            )
            self._neighborhood_samples[key] = _nearest_neighbor_distances(record)
        for city in sorted({record.city for record in records}):
            city_records = [record for record in records if record.city == city]
            matrix = np.stack([_context_vector(record) for record in city_records])
            median = np.median(matrix, axis=0)
            q75 = np.percentile(matrix, 75, axis=0)
            q25 = np.percentile(matrix, 25, axis=0)
            scale = np.where(q75 - q25 > 1e-09, q75 - q25, 1.0)
            self._stats[city] = (median, scale)
            for record, vector in zip(city_records, matrix):
                self._normalized_context[record.city, record.decision_id] = (
                    vector - median
                ) / scale
        city_rows: dict[str, list[tuple[float, HistoryRecord]]] = {}
        courier_rows: dict[tuple[str, str], list[tuple[float, HistoryRecord]]] = {}
        for record in records:
            row = (_time_key(record.decision_time), record)
            city_rows.setdefault(record.city, []).append(row)
            courier_rows.setdefault((record.city, record.courier_id), []).append(row)
        self._city_time = {
            city: tuple(sorted(rows, key=lambda row: (row[0], row[1].decision_id)))
            for city, rows in city_rows.items()
        }
        self._city_courier_time = {
            key: tuple(sorted(rows, key=lambda row: (row[0], row[1].decision_id)))
            for key, rows in courier_rows.items()
        }
        self._city_timestamps = {
            city: tuple((timestamp for timestamp, _ in rows))
            for city, rows in self._city_time.items()
        }
        self._city_courier_timestamps = {
            key: tuple((timestamp for timestamp, _ in rows))
            for key, rows in self._city_courier_time.items()
        }

    def eligible_records(
        self, decision: DecisionPoint, *, courier_only: bool = False
    ) -> tuple[HistoryRecord, ...]:
        key = (decision.city, decision.courier_id)
        rows = (
            self._city_courier_time.get(key, ())
            if courier_only
            else self._city_time.get(decision.city, ())
        )
        timestamps = (
            self._city_courier_timestamps.get(key, ())
            if courier_only
            else self._city_timestamps.get(decision.city, ())
        )
        cutoff = _time_key(decision.decision_time)
        end = bisect_left(timestamps, cutoff)
        return tuple(
            (
                record
                for timestamp, record in rows[:end]
                if timestamp < cutoff
                and _time_lt(record.decision_time, decision.decision_time)
            )
        )

    def calibration(
        self,
        decision: DecisionPoint,
        *,
        metric: Literal["waiting_time_s", "nearest_neighbor_distance_m"],
        quantile: float,
    ) -> CalibrationResult:
        records = self.eligible_records(decision)
        source = (
            self._waiting_samples
            if metric == "waiting_time_s"
            else self._neighborhood_samples
        )
        minimum_value = 0.0 if metric == "waiting_time_s" else 1e-06
        values = [
            value
            for record in records
            for value in source.get((record.city, record.decision_id), ())
            if math.isfinite(value) and value >= minimum_value
        ]
        digest_payload = "\n".join(
            sorted((f"{record.city}\t{record.decision_id}" for record in records))
        )
        digest = hashlib.sha256(digest_payload.encode("utf-8")).hexdigest()
        latest = max(
            (record.decision_time for record in records), key=_time_key, default=None
        )
        return CalibrationResult(
            value=float(np.quantile(values, quantile)) if values else None,
            sample_size=len(values),
            record_count=len(records),
            latest_time=latest,
            source_digest=digest,
        )

    def query(
        self, decision: DecisionPoint, *, k: int, courier_only: bool
    ) -> AnalogResult:
        eligible = self.eligible_records(decision, courier_only=courier_only)
        if decision.city not in self._stats:
            return AnalogResult(records=(), distances=())
        median, scale = self._stats[decision.city]
        target = (_context_vector(decision) - median) / scale
        rows = []
        for record in eligible:
            vector = self._normalized_context[record.city, record.decision_id]
            rows.append(
                (float(np.linalg.norm(vector - target)), record.decision_id, record)
            )
        rows.sort(key=lambda row: (row[0], row[1]))
        selected = rows[:k]
        return AnalogResult(
            records=tuple((row[2] for row in selected)),
            distances=tuple((row[0] for row in selected)),
        )


def _analog_observation(
    *,
    tool_name: str,
    scope: str,
    context: ToolContext,
    candidate_order_id: OrderId,
    rival_order_id: OrderId,
    evidence_id: str,
    courier_only: bool,
) -> EvidenceObservation:
    result = context.history_index.query(
        context.decision, k=context.settings.historical_k, courier_only=courier_only
    )
    current_roles = _role_vectors(context.decision)
    candidate_role = current_roles[candidate_order_id]
    rival_role = current_roles[rival_order_id]
    candidate_support = rival_support = ties = 0
    analog_rows = []
    for record, context_distance in zip(result.records, result.distances):
        roles = _role_vectors(record)
        selected_role = roles[record.selected_order_id]
        candidate_distance = float(np.linalg.norm(selected_role - candidate_role))
        rival_distance = float(np.linalg.norm(selected_role - rival_role))
        if abs(candidate_distance - rival_distance) <= 1e-12:
            ties += 1
            assignment = "tie"
        elif candidate_distance < rival_distance:
            candidate_support += 1
            assignment = "candidate_role"
        else:
            rival_support += 1
            assignment = "rival_role"
        analog_rows.append(
            {
                "decision_id": record.decision_id,
                "context_distance": context_distance,
                "role_assignment": assignment,
            }
        )
    usable = candidate_support + rival_support
    interval = _wilson(candidate_support, usable)
    if (
        len(result.records) < context.settings.min_history_samples
        or usable < context.settings.min_history_samples
    ):
        winner = None
        quality_reason = f"insufficient {scope} history: retrieved={len(result.records)}, usable={usable}, required={context.settings.min_history_samples}"
    elif interval[0] > 0.5:
        winner = candidate_order_id
        quality_reason = "not checked"
    elif interval[1] < 0.5:
        winner = rival_order_id
        quality_reason = "not checked"
    else:
        winner = None
        quality_reason = "not checked"
    if winner is None:
        claims: tuple[EvidenceClaim, ...] = ()
        conclusion: Literal["supports_candidate", "supports_rival", "inconclusive"] = (
            "inconclusive"
        )
    else:
        loser = rival_order_id if winner == candidate_order_id else candidate_order_id
        summary = f"The 95% analog interval favors Order {winner}'s candidate role"
        claims = (
            EvidenceClaim(
                candidate_order_id=winner,
                direction="support",
                dimension=tool_name,
                summary=summary,
            ),
            EvidenceClaim(
                candidate_order_id=loser,
                direction="contradict",
                dimension=tool_name,
                summary=summary,
            ),
        )
        conclusion = (
            "supports_candidate" if winner == candidate_order_id else "supports_rival"
        )
    as_of = max(
        (record.decision_time for record in result.records),
        default=context.decision.decision_time,
    )
    limitations = [
        "Analog evidence compares observable candidate roles, not persistent order identities.",
        "Historical association is evidence, not a causal service policy.",
    ]
    if courier_only:
        limitations.append(
            "No population fallback is used when same-courier history is sparse."
        )
    return EvidenceObservation(
        evidence_id=evidence_id,
        tool_name=tool_name,
        candidate_order_id=candidate_order_id,
        rival_order_id=rival_order_id,
        conclusion=conclusion,
        claims=claims,
        measurements={
            "scope": scope,
            "requested_k": context.settings.historical_k,
            "retrieved": len(result.records),
            "usable": usable,
            "candidate_role_count": candidate_support,
            "rival_role_count": rival_support,
            "tie_count": ties,
            "candidate_role_rate": candidate_support / usable if usable else 0.0,
            "candidate_role_wilson95": interval,
            "analogs": analog_rows,
        },
        provenance=tuple(
            (f"train_history:{record.decision_id}" for record in result.records)
        ),
        as_of=as_of,
        assumptions=(
            "context similarity uses robust-scaled observable state features",
            "candidate roles use distance, deadline, waiting-time, and AOI-density percentiles",
        ),
        limitations=tuple(limitations),
        admissibility_reason=quality_reason,
    )


class HistoricalAnalogTool(EvidenceTool):
    name = "historical_analog"
    description = "Compare candidate roles in similar city history."

    def execute(
        self,
        context: ToolContext,
        candidate_order_id: OrderId,
        rival_order_id: OrderId,
        arguments: dict[str, Any],
        evidence_id: str,
    ) -> EvidenceObservation:
        return _analog_observation(
            tool_name=self.name,
            scope="city_train_history",
            context=context,
            candidate_order_id=candidate_order_id,
            rival_order_id=rival_order_id,
            evidence_id=evidence_id,
            courier_only=False,
        )


class CourierConditionedAnalogTool(EvidenceTool):
    name = "courier_conditioned_analog"
    description = "Compare candidate roles in same-courier history."

    def execute(
        self,
        context: ToolContext,
        candidate_order_id: OrderId,
        rival_order_id: OrderId,
        arguments: dict[str, Any],
        evidence_id: str,
    ) -> EvidenceObservation:
        return _analog_observation(
            tool_name=self.name,
            scope="same_courier_train_history",
            context=context,
            candidate_order_id=candidate_order_id,
            rival_order_id=rival_order_id,
            evidence_id=evidence_id,
            courier_only=True,
        )


class ConflictConditionedHistoryTool(EvidenceTool):
    name = "conflict_conditioned_history"
    description = "Compare how similar historical cue conflicts were resolved."

    def execute(
        self,
        context: ToolContext,
        candidate_order_id: OrderId,
        rival_order_id: OrderId,
        arguments: dict[str, Any],
        evidence_id: str,
    ) -> EvidenceObservation:
        conflict = _pair_conflict(context.decision, candidate_order_id, rival_order_id)
        if conflict is None:
            return EvidenceObservation(
                evidence_id=evidence_id,
                tool_name=self.name,
                candidate_order_id=candidate_order_id,
                rival_order_id=rival_order_id,
                conclusion="inconclusive",
                measurements={"conflict_found": False},
                provenance=(f"decision:{context.decision.decision_id}",),
                as_of=context.decision.decision_time,
                limitations=(
                    "The tested pair does not have opposing observable cue advantages.",
                ),
                admissibility_reason="no opposing cue conflict for the tested pair",
            )
        candidate_cue, rival_cue, cue_deltas = conflict
        candidate_cue_leaders = _cue_top_set(context.decision, candidate_cue)
        rival_cue_leaders = _cue_top_set(context.decision, rival_cue)
        if (
            candidate_order_id not in candidate_cue_leaders
            or rival_order_id not in rival_cue_leaders
        ):
            return EvidenceObservation(
                evidence_id=evidence_id,
                tool_name=self.name,
                candidate_order_id=candidate_order_id,
                rival_order_id=rival_order_id,
                conclusion="inconclusive",
                measurements={
                    "conflict_found": True,
                    "candidate_cue": candidate_cue,
                    "rival_cue": rival_cue,
                    "candidate_cue_leader_order_ids": sorted(candidate_cue_leaders),
                    "rival_cue_leader_order_ids": sorted(rival_cue_leaders),
                },
                provenance=(f"decision:{context.decision.decision_id}",),
                as_of=context.decision.decision_time,
                limitations=(
                    "Historical cue-leader outcomes cannot be attributed to a pair that does not lead those cues.",
                ),
                admissibility_reason="tested orders are not the current leaders of their opposing cues",
            )
        current_count = len(context.decision.candidates)
        current_time = _time_of_day(context.decision)
        current_daypart = _daypart(context.decision)
        current_overdue = _has_overdue(context.decision)
        tolerance = context.settings.conflict_candidate_count_tolerance
        rows = []
        for record in context.history_index.eligible_records(context.decision):
            if abs(len(record.candidates) - current_count) > tolerance:
                continue
            if (
                _daypart(record) != current_daypart
                or _has_overdue(record) != current_overdue
            ):
                continue
            candidate_role = _cue_top_set(record, candidate_cue)
            rival_role = _cue_top_set(record, rival_cue)
            if candidate_role & rival_role:
                continue
            selected = record.selected_order_id
            if selected in candidate_role:
                assignment = "candidate_cue"
            elif selected in rival_role:
                assignment = "rival_cue"
            else:
                assignment = "other"
            rows.append(
                (
                    abs(len(record.candidates) - current_count),
                    _circular_time_gap(_time_of_day(record), current_time),
                    record.decision_id,
                    record,
                    assignment,
                )
            )
        rows.sort(key=lambda row: (row[0], row[1], row[2]))
        rows = rows[: context.settings.historical_k]
        candidate_support = sum((row[4] == "candidate_cue" for row in rows))
        rival_support = sum((row[4] == "rival_cue" for row in rows))
        other = len(rows) - candidate_support - rival_support
        usable = candidate_support + rival_support
        interval = _wilson(candidate_support, usable)
        minimum = context.settings.min_history_samples
        if len(rows) < minimum or usable < minimum:
            winner = None
            quality_reason = f"insufficient conflict-conditioned history: retrieved={len(rows)}, usable={usable}, required={minimum}"
        elif interval[0] > 0.5:
            winner = candidate_order_id
            quality_reason = "not checked"
        elif interval[1] < 0.5:
            winner = rival_order_id
            quality_reason = "not checked"
        else:
            winner = None
            quality_reason = "not checked"
        if winner is None:
            claims: tuple[EvidenceClaim, ...] = ()
            conclusion: Literal[
                "supports_candidate", "supports_rival", "inconclusive"
            ] = "inconclusive"
        else:
            loser = (
                rival_order_id if winner == candidate_order_id else candidate_order_id
            )
            summary = f"Matching {candidate_cue}-versus-{rival_cue} decisions favor Order {winner}'s cue role"
            claims = (
                EvidenceClaim(
                    candidate_order_id=winner,
                    direction="support",
                    dimension=self.name,
                    summary=summary,
                ),
                EvidenceClaim(
                    candidate_order_id=loser,
                    direction="contradict",
                    dimension=self.name,
                    summary=summary,
                ),
            )
            conclusion = (
                "supports_candidate"
                if winner == candidate_order_id
                else "supports_rival"
            )
        records = [row[3] for row in rows]
        as_of = max(
            (record.decision_time for record in records),
            key=_time_key,
            default=context.decision.decision_time,
        )
        return EvidenceObservation(
            evidence_id=evidence_id,
            tool_name=self.name,
            candidate_order_id=candidate_order_id,
            rival_order_id=rival_order_id,
            conclusion=conclusion,
            claims=claims,
            measurements={
                "conflict_found": True,
                "candidate_cue": candidate_cue,
                "rival_cue": rival_cue,
                "cue_utility_deltas_candidate_minus_rival": cue_deltas,
                "matching_policy": {
                    "city": context.decision.city,
                    "daypart_hours": 6,
                    "same_overdue_presence": True,
                    "candidate_count_tolerance": tolerance,
                    "disjoint_cue_top_sets": True,
                },
                "requested_k": context.settings.historical_k,
                "retrieved": len(rows),
                "usable": usable,
                "candidate_cue_count": candidate_support,
                "rival_cue_count": rival_support,
                "other_count": other,
                "candidate_cue_rate": candidate_support / usable if usable else 0.0,
                "candidate_cue_wilson95": interval,
                "analogs": [
                    {
                        "decision_id": row[3].decision_id,
                        "candidate_count_gap": row[0],
                        "time_gap_s": row[1],
                        "assignment": row[4],
                    }
                    for row in rows
                ],
            },
            provenance=tuple(
                (f"train_history:{record.decision_id}" for record in records)
            ),
            as_of=as_of,
            assumptions=(
                "conflict types and matching fields are fixed before inference",
                "historical cue roles are defined by observable top sets",
            ),
            limitations=(
                "Conflict-conditioned association does not identify a causal courier policy.",
                "Orders outside the two cue-leading sets are retained as other outcomes.",
            ),
            admissibility_reason=quality_reason,
        )
