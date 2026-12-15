from ..decision import strongest_rival
from ..schemas import CriticResponse, MissingComparison


def verify(proposal, report, scores, ledger):
    choice = proposal.selected_order_id
    if choice not in report.hypothesis_order_ids:
        return "outside_hypotheses"
    if not proposal.rationale.strip() or not proposal.stop_reason.strip():
        return "empty_proposal"
    citations = set(proposal.evidence_ids)
    if len(citations) != len(proposal.evidence_ids):
        return "duplicate_citation"
    cited = ledger.cited(citations)
    if len(cited) != len(citations) or any(not e.admissible for e in cited):
        return "invalid_citation"
    rival = strongest_rival(report, choice, scores)
    direct = ledger.pair_observations(choice, rival)
    if not any(
        e.evidence_id in citations
        and any(
            c.candidate_order_id == choice and c.direction == "support"
            for c in e.claims
        )
        for e in direct
    ):
        return "missing_direct_support"
    opposing = {
        e.evidence_id
        for e in ledger.observations
        if e.admissible
        and any(
            c.candidate_order_id == choice and c.direction == "contradict"
            for c in e.claims
        )
    }
    if opposing and (
        not opposing.issubset(citations)
        or not proposal.counterevidence_resolution.strip()
    ):
        return "unresolved_counterevidence"
    return None


def review(packet):
    choice = packet["proposal"]["selected_order_id"]
    rival = packet["strongest_rival_order_id"]
    evidence = [
        e
        for e in packet["evidence"]
        if {e["candidate_order_id"], e["rival_order_id"]} == {choice, rival}
    ]
    used = {e["tool_name"] for e in evidence}
    opposed = any(choice in e["contradicts"] for e in evidence)
    if opposed and "route_robustness" not in used:
        return CriticResponse(
            verdict="request_evidence",
            reason="route_sensitivity",
            missing_comparison=MissingComparison(
                candidate_order_id=choice,
                rival_order_id=rival,
                question="Does the order survive travel and service time variation?",
                recommended_tool="route_robustness",
            ),
        )
    if opposed and any(
        e["tool_name"] == "route_robustness" and choice in e["contradicts"]
        for e in evidence
    ):
        return CriticResponse(verdict="reject", reason="unstable_choice")
    return CriticResponse(verdict="approve", reason="direct_support")
