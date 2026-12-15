from ..decision import strongest_rival


def numeric_values(value):
    if isinstance(value, dict):
        return {
            k: numeric_values(v)
            for k, v in value.items()
            if not (
                k.endswith("_id")
                or k.endswith("_ids")
                or k
                in {
                    "lng",
                    "lat",
                    "timestamp",
                    "decision_time",
                    "neighbors",
                    "analogs",
                    "history",
                    "records",
                    "source",
                    "courier",
                    "aoi",
                    "order",
                    "city",
                    "region",
                    "examples",
                }
                or k.isnumeric()
            )
            and not isinstance(v, str)
        }
    if isinstance(value, (list, tuple)):
        return [numeric_values(v) for v in value if not isinstance(v, str)]
    if isinstance(value, float):
        return round(value, 4)
    if isinstance(value, (int, bool)):
        return value
    return None


class EpisodeView:
    def __init__(self, report, scores):
        self.ids = report.hypothesis_order_ids
        self.alias = {o: i + 1 for i, o in enumerate(self.ids)}
        self.scores = scores
        self.report = report

    def original(self, index):
        if index < 1 or index > len(self.ids):
            raise ValueError("invalid_alias")
        return self.ids[index - 1]

    def rival(self, order):
        return self.alias[strongest_rival(self.report, order, self.scores)]

    def observation(self, e):
        return dict(
            evidence_id=e.evidence_id,
            tool_name=e.tool_name,
            candidate_order_id=self.alias[e.candidate_order_id],
            rival_order_id=self.alias[e.rival_order_id],
            supports=[
                self.alias[c.candidate_order_id]
                for c in e.claims
                if c.direction == "support"
            ],
            contradicts=[
                self.alias[c.candidate_order_id]
                for c in e.claims
                if c.direction == "contradict"
            ],
            conclusion=e.conclusion,
            measurements=numeric_values(e.measurements),
        )

    def report_view(self):
        r = self.report
        rows = []
        for c in r.candidate_diagnostics:
            o = c.order_id
            if o not in self.alias:
                continue
            rows.append(
                dict(
                    order_id=self.alias[o],
                    distance_m=round(c.distance_to_courier_m),
                    slack_s=c.deadline_remaining_s,
                    waiting_s=c.wait_time_s,
                    aoi_density=c.aoi_density,
                    rrf=c.rrf,
                    ranks=c.ranks_by_proposer,
                    span=c.rank_span,
                    fused_score=self.scores[o],
                    strongest_rival=self.rival(o),
                )
            )
        trade = r.principal_tradeoff
        return dict(
            candidates=sorted(rows, key=lambda x: x["order_id"]),
            candidate_count=len(r.candidate_ids),
            reference=self.alias[r.reference_order_id],
            leading_rival=self.alias[r.leading_rival_order_id],
            reference_cue=trade.reference_advantage.cue
            if trade.reference_advantage
            else None,
            rival_cue=trade.rival_advantage.cue if trade.rival_advantage else None,
            vote_entropy=r.normalized_vote_entropy,
            proposers=[
                dict(
                    name=p.name,
                    top1=self.alias[p.top1_order_id],
                    reliability=p.contextual_reliability,
                    concentration=p.concentration,
                )
                for p in r.proposer_diagnostics
            ],
            kendall=[p.model_dump() for p in r.pairwise_kendall_tau_b],
        )
