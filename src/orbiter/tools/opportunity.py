from ..schemas import EvidenceObservation
from .base import EvidenceTool
from .routing import candidate_coordinate, haversine_m, robustness_scenarios
from .spatiotemporal import _conclusion, _paired_claims


class OpportunityCostTool(EvidenceTool):
    name = "opportunity_cost"
    description = "Compare other reachable deadlines lost by serving either stop first, across travel scenarios."

    def execute(
        self, context, candidate_order_id, rival_order_id, arguments, evidence_id
    ):
        state = context.decision
        pair = candidate_order_id, rival_order_id
        first = [state.candidate(i) for i in pair]
        others = [o for o in state.candidates if o.order_id not in pair]
        legs = [
            [
                haversine_m(candidate_coordinate(o), candidate_coordinate(q))
                for q in others
            ]
            for o in first
        ]

        def ready(o):
            if o.time_window_start is None:
                return 0.0
            return max(0.0, (o.time_window_start - state.decision_time).total_seconds())

        result = []
        for scenario, speed, service, factor in robustness_scenarios(
            context.mobility_profile
        ):
            pace = factor / speed
            reachable = [
                j
                for j, o in enumerate(others)
                if max(ready(o), o.distance_to_courier_m * pace)
                <= o.deadline_remaining_s
            ]
            losses = []
            for o, distances in zip(first, legs):
                departure = max(ready(o), o.distance_to_courier_m * pace) + service
                delays = [
                    max(
                        0.0,
                        departure
                        + distances[j] * pace
                        - others[j].deadline_remaining_s,
                    )
                    for j in reachable
                ]
                losses.append((sum(d > 0 for d in delays), sum(delays)))
            result.append(
                dict(
                    scenario=scenario,
                    reachable=len(reachable),
                    candidate_lost=losses[0][0],
                    rival_lost=losses[1][0],
                    candidate_excess_s=round(losses[0][1], 2),
                    rival_excess_s=round(losses[1][1], 2),
                )
            )

        def dominates(a, b):
            return all(
                row[a + "_lost"] < row[b + "_lost"]
                and row[a + "_excess_s"] <= row[b + "_excess_s"]
                for row in result
            )

        winner = None
        if dominates("candidate", "rival"):
            winner = pair[0]
        if dominates("rival", "candidate"):
            winner = pair[1]
        return EvidenceObservation(
            evidence_id=evidence_id,
            tool_name=self.name,
            candidate_order_id=pair[0],
            rival_order_id=pair[1],
            conclusion=_conclusion(pair[0], winner),
            claims=_paired_claims(
                *pair,
                winner,
                self.name,
                "Fewer lost third-stop windows in every scenario.",
            ),
            measurements=dict(other_orders=len(others), scenarios=result),
            provenance=("visible_windows", context.mobility_profile.provenance),
            as_of=state.decision_time,
            limitations=("Independent earliest arrivals, no joint route guarantee.",),
            admissibility_reason="not checked" if others else "no_third_stop",
        )
