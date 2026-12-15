from __future__ import annotations

from typing import Any, Literal

from ..disagreement import utility_percentiles
from ..schemas import EvidenceClaim, EvidenceObservation, OrderId
from .base import EvidenceTool, ToolContext
from .routing import (
    GeodesicRouteEstimator,
    haversine_m,
    robustness_scenarios,
    sequence_metrics,
)


def _paired_claims(
    candidate: OrderId,
    rival: OrderId,
    winner: OrderId | None,
    dimension: str,
    summary: str,
) -> tuple[EvidenceClaim, ...]:
    if winner is None:
        return ()
    loser = rival if winner == candidate else candidate
    return (
        EvidenceClaim(
            candidate_order_id=winner,
            direction="support",
            dimension=dimension,
            summary=summary,
        ),
        EvidenceClaim(
            candidate_order_id=loser,
            direction="contradict",
            dimension=dimension,
            summary=summary,
        ),
    )


def _conclusion(
    candidate: OrderId, winner: OrderId | None
) -> Literal["supports_candidate", "supports_rival", "inconclusive"]:
    if winner is None:
        return "inconclusive"
    return "supports_candidate" if winner == candidate else "supports_rival"


class DeadlineFeasibilityTool(EvidenceTool):
    name = "deadline_feasibility"
    description = "Compare direct-arrival slack."

    def execute(
        self,
        context: ToolContext,
        candidate_order_id: OrderId,
        rival_order_id: OrderId,
        arguments: dict[str, Any],
        evidence_id: str,
    ) -> EvidenceObservation:
        candidate = context.decision.candidate(candidate_order_id)
        rival = context.decision.candidate(rival_order_id)
        profile = context.mobility_profile
        speed = profile.speed_mps.base
        factor = profile.route_factor.base
        estimator = GeodesicRouteEstimator()
        origin = (context.decision.courier_lng, context.decision.courier_lat)
        candidate_distance = estimator.distance_m(
            origin, (candidate.lng, candidate.lat), factor
        )
        rival_distance = estimator.distance_m(origin, (rival.lng, rival.lat), factor)
        candidate_arrival = candidate_distance / speed
        rival_arrival = rival_distance / speed
        candidate_slack = candidate.deadline_remaining_s - candidate_arrival
        rival_slack = rival.deadline_remaining_s - rival_arrival
        if abs(candidate_slack - rival_slack) <= 1e-09:
            winner = None
        else:
            winner = (
                candidate_order_id if candidate_slack < rival_slack else rival_order_id
            )
        summary = (
            f"Order {winner} has less direct-arrival slack"
            if winner is not None
            else "The pair has equal direct-arrival slack"
        )
        return EvidenceObservation(
            evidence_id=evidence_id,
            tool_name=self.name,
            candidate_order_id=candidate_order_id,
            rival_order_id=rival_order_id,
            conclusion=_conclusion(candidate_order_id, winner),
            claims=_paired_claims(
                candidate_order_id,
                rival_order_id,
                winner,
                "deadline_feasibility",
                summary,
            ),
            measurements={
                "candidate": {
                    "order_id": candidate_order_id,
                    "estimated_distance_m": candidate_distance,
                    "arrival_s": candidate_arrival,
                    "slack_s": candidate_slack,
                    "feasible": candidate_slack >= 0,
                },
                "rival": {
                    "order_id": rival_order_id,
                    "estimated_distance_m": rival_distance,
                    "arrival_s": rival_arrival,
                    "slack_s": rival_slack,
                    "feasible": rival_slack >= 0,
                },
            },
            provenance=(
                f"decision:{context.decision.decision_id}",
                f"mobility_profile:{context.decision.city}",
            ),
            as_of=context.decision.decision_time,
            assumptions=(
                f"speed_mps={speed}",
                f"route_factor={factor}",
                f"profile_source={profile.provenance}",
            ),
            limitations=("Direct-arrival slack does not model downstream orders.",),
        )


class AoiDensityTool(EvidenceTool):
    name = "aoi_density"
    description = "Compare same-AOI density and compactness."

    @staticmethod
    def _cluster_statistics(
        context: ToolContext, aoi_id: str
    ) -> dict[str, float | int]:
        members = [
            item for item in context.decision.candidates if item.aoi_id == aoi_id
        ]
        pairwise = [
            haversine_m((left.lng, left.lat), (right.lng, right.lat))
            for index, left in enumerate(members)
            for right in members[index + 1 :]
        ]
        mean_pairwise = sum(pairwise) / len(pairwise) if pairwise else 0.0
        diameter = max(pairwise, default=0.0)
        return {
            "same_aoi_count": len(members),
            "mean_pairwise_distance_m": float(mean_pairwise),
            "diameter_m": float(diameter),
        }

    def execute(
        self,
        context: ToolContext,
        candidate_order_id: OrderId,
        rival_order_id: OrderId,
        arguments: dict[str, Any],
        evidence_id: str,
    ) -> EvidenceObservation:
        candidate = context.decision.candidate(candidate_order_id)
        rival = context.decision.candidate(rival_order_id)
        candidate_stats = self._cluster_statistics(context, candidate.aoi_id)
        rival_stats = self._cluster_statistics(context, rival.aoi_id)
        candidate_count = int(candidate_stats["same_aoi_count"])
        rival_count = int(rival_stats["same_aoi_count"])
        if candidate_count != rival_count:
            winner = (
                candidate_order_id if candidate_count > rival_count else rival_order_id
            )
            rule = "maximize_same_aoi_count"
        else:
            candidate_compactness = float(candidate_stats["mean_pairwise_distance_m"])
            rival_compactness = float(rival_stats["mean_pairwise_distance_m"])
            if abs(candidate_compactness - rival_compactness) <= 1e-09:
                winner = None
            else:
                winner = (
                    candidate_order_id
                    if candidate_compactness < rival_compactness
                    else rival_order_id
                )
            rule = "tie_break_by_lower_mean_pairwise_distance"
        summary = (
            f"Order {winner} belongs to the stronger visible AOI cluster"
            if winner is not None
            else "The pair has equal visible AOI cluster evidence"
        )
        return EvidenceObservation(
            evidence_id=evidence_id,
            tool_name=self.name,
            candidate_order_id=candidate_order_id,
            rival_order_id=rival_order_id,
            conclusion=_conclusion(candidate_order_id, winner),
            claims=_paired_claims(
                candidate_order_id, rival_order_id, winner, "aoi_density", summary
            ),
            measurements={
                "selection_rule": rule,
                "candidate": {
                    "order_id": candidate_order_id,
                    "aoi_id": candidate.aoi_id,
                    **candidate_stats,
                },
                "rival": {
                    "order_id": rival_order_id,
                    "aoi_id": rival.aoi_id,
                    **rival_stats,
                },
            },
            provenance=(
                f"decision:{context.decision.decision_id}",
                "current.visible_candidates.aoi_id",
            ),
            as_of=context.decision.decision_time,
            assumptions=("within-AOI compactness uses geodesic pairwise distance",),
            limitations=(
                "AOI clustering is a batching cue, not a route-optimality guarantee.",
            ),
        )


class WaitingPressureTool(EvidenceTool):
    name = "waiting_pressure"
    description = "Compare calibrated waiting pressure."

    def execute(
        self,
        context: ToolContext,
        candidate_order_id: OrderId,
        rival_order_id: OrderId,
        arguments: dict[str, Any],
        evidence_id: str,
    ) -> EvidenceObservation:
        candidate = context.decision.candidate(candidate_order_id)
        rival = context.decision.candidate(rival_order_id)
        quantile = context.settings.waiting_tail_quantile
        calibration = context.history_index.calibration(
            context.decision, metric="waiting_time_s", quantile=quantile
        )
        waits = [item.wait_time_s for item in context.decision.candidates]
        percentiles = utility_percentiles(waits, higher_is_better=True)
        ids = context.decision.candidate_ids
        candidate_percentile = float(percentiles[ids.index(candidate_order_id)])
        rival_percentile = float(percentiles[ids.index(rival_order_id)])
        threshold = calibration.value
        candidate_tail = threshold is not None and candidate.wait_time_s >= threshold
        rival_tail = threshold is not None and rival.wait_time_s >= threshold
        percentile_gap = candidate_percentile - rival_percentile
        minimum_gap = context.settings.waiting_min_percentile_gap
        if candidate_tail != rival_tail:
            winner = candidate_order_id if candidate_tail else rival_order_id
            rule = "unique_city_tail_candidate"
        elif candidate_tail and rival_tail and (abs(percentile_gap) >= minimum_gap):
            winner = candidate_order_id if percentile_gap > 0 else rival_order_id
            rule = "both_in_city_tail_compare_candidate_set_percentile"
        else:
            winner = None
            rule = "insufficient_waiting_separation"
        if (
            threshold is None
            or calibration.record_count < context.settings.min_history_samples
        ):
            winner = None
            quality_reason = f"insufficient waiting calibration: records={calibration.record_count}, required={context.settings.min_history_samples}"
        else:
            quality_reason = "not checked"
        summary = (
            f"Order {winner} has materially stronger calibrated waiting pressure"
            if winner is not None
            else "The pair has no material calibrated waiting-pressure separation"
        )
        return EvidenceObservation(
            evidence_id=evidence_id,
            tool_name=self.name,
            candidate_order_id=candidate_order_id,
            rival_order_id=rival_order_id,
            conclusion=_conclusion(candidate_order_id, winner),
            claims=_paired_claims(
                candidate_order_id, rival_order_id, winner, "waiting_pressure", summary
            ),
            measurements={
                "selection_rule": rule,
                "city_tail_quantile": quantile,
                "city_tail_threshold_s": threshold,
                "minimum_candidate_set_percentile_gap": minimum_gap,
                "calibration_record_count": calibration.record_count,
                "calibration_sample_size": calibration.sample_size,
                "calibration_latest_time": calibration.latest_time,
                "candidate": {
                    "order_id": candidate_order_id,
                    "wait_time_s": candidate.wait_time_s,
                    "candidate_set_percentile": candidate_percentile,
                    "in_city_waiting_tail": candidate_tail,
                },
                "rival": {
                    "order_id": rival_order_id,
                    "wait_time_s": rival.wait_time_s,
                    "candidate_set_percentile": rival_percentile,
                    "in_city_waiting_tail": rival_tail,
                },
            },
            provenance=(
                f"decision:{context.decision.decision_id}",
                f"train_history_calibration:{context.decision.city}:sha256:{calibration.source_digest}",
            ),
            as_of=context.decision.decision_time,
            assumptions=(
                f"waiting_tail_quantile={quantile}",
                f"minimum_percentile_gap={minimum_gap}",
            ),
            limitations=(
                "Waiting pressure identifies exceptional backlog but does not establish route feasibility.",
            ),
            admissibility_reason=quality_reason,
        )


class LocalNeighborhoodTool(EvidenceTool):
    name = "local_neighborhood"
    description = "Compare cross-AOI local density."

    @staticmethod
    def _statistics(
        context: ToolContext, order_id: OrderId, radius_m: float
    ) -> dict[str, Any]:
        candidate = context.decision.candidate(order_id)
        distances = sorted(
            (
                haversine_m((candidate.lng, candidate.lat), (other.lng, other.lat))
                for other in context.decision.candidates
                if other.order_id != order_id
            )
        )
        nearby = [distance for distance in distances if distance <= radius_m]
        return {
            "neighbor_count": len(nearby),
            "mean_neighbor_distance_m": sum(nearby) / len(nearby) if nearby else None,
            "nearest_visible_order_distance_m": distances[0] if distances else None,
            "neighborhood_diameter_m": max(nearby, default=None),
        }

    def execute(
        self,
        context: ToolContext,
        candidate_order_id: OrderId,
        rival_order_id: OrderId,
        arguments: dict[str, Any],
        evidence_id: str,
    ) -> EvidenceObservation:
        quantile = context.settings.neighborhood_radius_quantile
        calibration = context.history_index.calibration(
            context.decision, metric="nearest_neighbor_distance_m", quantile=quantile
        )
        radius = calibration.value
        if radius is None or radius <= 0:
            candidate_stats = rival_stats = {
                "neighbor_count": 0,
                "mean_neighbor_distance_m": None,
                "nearest_visible_order_distance_m": None,
                "neighborhood_diameter_m": None,
            }
            winner = None
            rule = "calibration_unavailable"
        else:
            candidate_stats = self._statistics(context, candidate_order_id, radius)
            rival_stats = self._statistics(context, rival_order_id, radius)
            candidate_count = int(candidate_stats["neighbor_count"])
            rival_count = int(rival_stats["neighbor_count"])
            if candidate_count != rival_count:
                winner = (
                    candidate_order_id
                    if candidate_count > rival_count
                    else rival_order_id
                )
                rule = "maximize_visible_neighbor_count"
            elif candidate_count == 0:
                winner = None
                rule = "no_neighbors_within_calibrated_radius"
            else:
                candidate_mean = float(candidate_stats["mean_neighbor_distance_m"])
                rival_mean = float(rival_stats["mean_neighbor_distance_m"])
                if abs(candidate_mean - rival_mean) <= 1e-09:
                    winner = None
                else:
                    winner = (
                        candidate_order_id
                        if candidate_mean < rival_mean
                        else rival_order_id
                    )
                rule = "tie_break_by_lower_mean_neighbor_distance"
        if (
            radius is None
            or radius <= 0
            or calibration.record_count < context.settings.min_history_samples
        ):
            winner = None
            quality_reason = f"insufficient neighborhood calibration: records={calibration.record_count}, required={context.settings.min_history_samples}"
        else:
            quality_reason = "not checked"
        summary = (
            f"Order {winner} has the stronger cross-AOI visible neighborhood"
            if winner is not None
            else "The pair has no separable cross-AOI neighborhood evidence"
        )
        return EvidenceObservation(
            evidence_id=evidence_id,
            tool_name=self.name,
            candidate_order_id=candidate_order_id,
            rival_order_id=rival_order_id,
            conclusion=_conclusion(candidate_order_id, winner),
            claims=_paired_claims(
                candidate_order_id,
                rival_order_id,
                winner,
                "local_neighborhood",
                summary,
            ),
            measurements={
                "selection_rule": rule,
                "radius_quantile": quantile,
                "calibrated_radius_m": radius,
                "calibration_record_count": calibration.record_count,
                "calibration_sample_size": calibration.sample_size,
                "calibration_latest_time": calibration.latest_time,
                "candidate": {"order_id": candidate_order_id, **candidate_stats},
                "rival": {"order_id": rival_order_id, **rival_stats},
            },
            provenance=(
                f"decision:{context.decision.decision_id}",
                f"train_history_calibration:{context.decision.city}:sha256:{calibration.source_digest}",
            ),
            as_of=context.decision.decision_time,
            assumptions=(
                f"nearest_neighbor_radius_quantile={quantile}",
                "neighborhood distance is geodesic and independent of AOI labels",
            ),
            limitations=(
                "Local density is a batching cue and does not imply a globally optimal route.",
            ),
            admissibility_reason=quality_reason,
        )


def _sequence_winner(
    candidate_metrics: Any, rival_metrics: Any, candidate: OrderId, rival: OrderId
) -> OrderId | None:
    if abs(candidate_metrics.total_lateness_s - rival_metrics.total_lateness_s) > 1e-09:
        return (
            candidate
            if candidate_metrics.total_lateness_s < rival_metrics.total_lateness_s
            else rival
        )
    if abs(candidate_metrics.total_distance_m - rival_metrics.total_distance_m) > 1e-09:
        return (
            candidate
            if candidate_metrics.total_distance_m < rival_metrics.total_distance_m
            else rival
        )
    return None


class CounterfactualRouteTool(EvidenceTool):
    name = "counterfactual_route"
    description = "Compare candidate-first and rival-first two-stop routes."

    def execute(
        self,
        context: ToolContext,
        candidate_order_id: OrderId,
        rival_order_id: OrderId,
        arguments: dict[str, Any],
        evidence_id: str,
    ) -> EvidenceObservation:
        candidate = context.decision.candidate(candidate_order_id)
        rival = context.decision.candidate(rival_order_id)
        profile = context.mobility_profile
        kwargs = {
            "speed_mps": profile.speed_mps.base,
            "service_time_s": profile.service_time_s.base,
            "route_factor": profile.route_factor.base,
        }
        candidate_first = sequence_metrics(context.decision, candidate, rival, **kwargs)
        rival_first = sequence_metrics(context.decision, rival, candidate, **kwargs)
        winner = _sequence_winner(
            candidate_first, rival_first, candidate_order_id, rival_order_id
        )
        summary = (
            f"Order {winner}-first is preferred by lateness then distance"
            if winner is not None
            else "The two counterfactual sequences are tied"
        )
        return EvidenceObservation(
            evidence_id=evidence_id,
            tool_name=self.name,
            candidate_order_id=candidate_order_id,
            rival_order_id=rival_order_id,
            conclusion=_conclusion(candidate_order_id, winner),
            claims=_paired_claims(
                candidate_order_id,
                rival_order_id,
                winner,
                "counterfactual_route",
                summary,
            ),
            measurements={
                "selection_rule": "minimize_total_lateness_then_total_distance",
                "candidate_first": candidate_first.__dict__,
                "rival_first": rival_first.__dict__,
                "distance_delta_candidate_minus_rival_m": candidate_first.total_distance_m
                - rival_first.total_distance_m,
                "lateness_delta_candidate_minus_rival_s": candidate_first.total_lateness_s
                - rival_first.total_lateness_s,
            },
            provenance=(
                f"decision:{context.decision.decision_id}",
                f"mobility_profile:{context.decision.city}",
            ),
            as_of=context.decision.decision_time,
            assumptions=(
                f"speed_mps={profile.speed_mps.base}",
                f"service_time_s={profile.service_time_s.base}",
                f"route_factor={profile.route_factor.base}",
                f"profile_source={profile.provenance}",
            ),
            limitations=(
                "The built-in estimator uses calibrated geodesic travel rather than a road-network router.",
            ),
        )


class RouteRobustnessTool(EvidenceTool):
    name = "route_robustness"
    description = "Check route-order stability across calibrated profiles."

    def execute(
        self,
        context: ToolContext,
        candidate_order_id: OrderId,
        rival_order_id: OrderId,
        arguments: dict[str, Any],
        evidence_id: str,
    ) -> EvidenceObservation:
        candidate = context.decision.candidate(candidate_order_id)
        rival = context.decision.candidate(rival_order_id)
        rows = []
        winners: list[OrderId | None] = []
        for name, speed, service, factor in robustness_scenarios(
            context.mobility_profile
        ):
            candidate_first = sequence_metrics(
                context.decision,
                candidate,
                rival,
                speed_mps=speed,
                service_time_s=service,
                route_factor=factor,
            )
            rival_first = sequence_metrics(
                context.decision,
                rival,
                candidate,
                speed_mps=speed,
                service_time_s=service,
                route_factor=factor,
            )
            winner = _sequence_winner(
                candidate_first, rival_first, candidate_order_id, rival_order_id
            )
            winners.append(winner)
            rows.append(
                {
                    "scenario": name,
                    "speed_mps": speed,
                    "service_time_s": service,
                    "route_factor": factor,
                    "winner_order_id": winner,
                    "candidate_first_lateness_s": candidate_first.total_lateness_s,
                    "rival_first_lateness_s": rival_first.total_lateness_s,
                    "candidate_first_distance_m": candidate_first.total_distance_m,
                    "rival_first_distance_m": rival_first.total_distance_m,
                }
            )
        non_ties = [winner for winner in winners if winner is not None]
        unique = set(non_ties)
        if len(unique) == 1 and len(non_ties) == len(winners):
            winner = non_ties[0]
            conclusion: Literal[
                "supports_candidate", "supports_rival", "mixed", "inconclusive"
            ] = _conclusion(candidate_order_id, winner)
            claims = _paired_claims(
                candidate_order_id,
                rival_order_id,
                winner,
                "route_robustness",
                f"Order {winner}-first wins in all nine calibrated scenarios",
            )
        elif unique:
            winner = None
            conclusion = "mixed"
            claims = ()
        else:
            winner = None
            conclusion = "inconclusive"
            claims = ()
        return EvidenceObservation(
            evidence_id=evidence_id,
            tool_name=self.name,
            candidate_order_id=candidate_order_id,
            rival_order_id=rival_order_id,
            conclusion=conclusion,
            claims=claims,
            measurements={
                "scenario_count": len(rows),
                "stable_winner_order_id": winner,
                "scenarios": rows,
            },
            provenance=(
                f"decision:{context.decision.decision_id}",
                f"mobility_profile:{context.decision.city}",
            ),
            as_of=context.decision.decision_time,
            assumptions=(f"profile_source={context.mobility_profile.provenance}",),
            limitations=(
                "Robustness is bounded by the supplied calibrated intervals.",
            ),
        )
