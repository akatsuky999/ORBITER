from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

from ..config import MobilityProfile
from ..schemas import CandidateOrder, DecisionPoint

Coordinate = tuple[float, float]


def haversine_m(left: Coordinate, right: Coordinate) -> float:
    lon1, lat1 = map(math.radians, left)
    lon2, lat2 = map(math.radians, right)
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    value = (
        math.sin(dlat / 2) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    )
    return float(2 * 6371008.8 * math.asin(min(1.0, math.sqrt(value))))


class RouteEstimator(Protocol):
    def distance_m(
        self, origin: Coordinate, destination: Coordinate, route_factor: float
    ) -> float: ...


class GeodesicRouteEstimator:
    def distance_m(
        self, origin: Coordinate, destination: Coordinate, route_factor: float
    ) -> float:
        return haversine_m(origin, destination) * route_factor


@dataclass(frozen=True)
class SequenceMetrics:
    first_order_id: int
    second_order_id: int
    first_leg_m: float
    second_leg_m: float
    total_distance_m: float
    first_arrival_s: float
    second_arrival_s: float
    first_slack_s: float
    second_slack_s: float
    total_lateness_s: float
    both_feasible: bool


def candidate_coordinate(candidate: CandidateOrder) -> Coordinate:
    return (candidate.lng, candidate.lat)


def sequence_metrics(
    decision: DecisionPoint,
    first: CandidateOrder,
    second: CandidateOrder,
    *,
    speed_mps: float,
    service_time_s: float,
    route_factor: float,
    estimator: RouteEstimator | None = None,
) -> SequenceMetrics:
    estimator = estimator or GeodesicRouteEstimator()
    current = (decision.courier_lng, decision.courier_lat)
    first_leg = estimator.distance_m(current, candidate_coordinate(first), route_factor)
    second_leg = estimator.distance_m(
        candidate_coordinate(first), candidate_coordinate(second), route_factor
    )
    first_arrival = first_leg / speed_mps
    second_arrival = first_arrival + service_time_s + second_leg / speed_mps
    first_slack = first.deadline_remaining_s - first_arrival
    second_slack = second.deadline_remaining_s - second_arrival
    total_lateness = max(0.0, -first_slack) + max(0.0, -second_slack)
    return SequenceMetrics(
        first_order_id=first.order_id,
        second_order_id=second.order_id,
        first_leg_m=float(first_leg),
        second_leg_m=float(second_leg),
        total_distance_m=float(first_leg + second_leg),
        first_arrival_s=float(first_arrival),
        second_arrival_s=float(second_arrival),
        first_slack_s=float(first_slack),
        second_slack_s=float(second_slack),
        total_lateness_s=float(total_lateness),
        both_feasible=bool(first_slack >= 0 and second_slack >= 0),
    )


def robustness_scenarios(
    profile: MobilityProfile,
) -> tuple[tuple[str, float, float, float], ...]:
    scenarios = [
        (
            "base",
            profile.speed_mps.base,
            profile.service_time_s.base,
            profile.route_factor.base,
        )
    ]
    for speed_name, speed in (
        ("low", profile.speed_mps.low),
        ("high", profile.speed_mps.high),
    ):
        for service_name, service in (
            ("low", profile.service_time_s.low),
            ("high", profile.service_time_s.high),
        ):
            for factor_name, factor in (
                ("low", profile.route_factor.low),
                ("high", profile.route_factor.high),
            ):
                scenarios.append(
                    (
                        f"speed_{speed_name}__service_{service_name}__factor_{factor_name}",
                        speed,
                        service,
                        factor,
                    )
                )
    return tuple(scenarios)
