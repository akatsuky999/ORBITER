from collections import defaultdict

from ..schemas import ControllerResponse, ProposeAction, ToolCallAction


def offline(packet):
    state = packet["state"]
    lead, second = packet["leading_pair"]
    seen = state["attempted_tools"]
    budget = packet["budget"]
    pending = next((c for c in state["unresolved"] if c["source"] == "critic"), None)
    tools = {t["name"] for t in packet["tools"]}
    checks = [
        "counterfactual_route",
        "conflict_conditioned_history",
        "deadline_feasibility",
        "route_robustness",
    ]
    if "opportunity_cost" in tools and packet["report"]["candidate_count"] > 2:
        checks.append("opportunity_cost")

    def ask(tool, a, b):
        return ControllerResponse(
            summary=tool,
            action=ToolCallAction(
                type="tool_call",
                tool_name=tool,
                hypothesis_id=f"H{a}",
                candidate_order_id=a,
                rival_order_id=b,
                question=f"Does {tool} favor {a} over {b}?",
                change_condition="Reverse on consistent rival support.",
            ),
        )

    if (
        pending
        and pending["recommended_tool"]
        and pending["recommended_tool"] not in seen
    ):
        return ask(
            pending["recommended_tool"],
            pending["candidate_order_id"],
            pending["rival_order_id"],
        )
    admitted = state["evidence"]
    supporting = defaultdict(set)
    for e in admitted:
        for i in e["supports"]:
            group = (
                "route"
                if e["tool_name"] in {"counterfactual_route", "route_robustness"}
                else e["tool_name"]
            )
            supporting[i].add(group)
    available = [t for t in checks if t not in seen]
    contested = bool(supporting[lead] and supporting[second])
    should_ask = len(seen) < 3 or not any(supporting.values()) or contested
    if (
        available
        and should_ask
        and budget["remaining_rounds_after_this"]
        and budget["remaining_evidence_calls"]
    ):
        name = (
            "route_robustness"
            if contested and "route_robustness" in available
            else available[0]
        )
        return ask(name, lead, second)
    choice = max((lead, second), key=lambda i: (len(supporting[i]), i == lead))
    return ControllerResponse(
        summary="offline_vote",
        action=ProposeAction(
            type="propose",
            selected_order_id=choice,
            evidence_ids=tuple(e["evidence_id"] for e in admitted if e["supports"]),
            counterevidence_resolution="Distinct supporting tool groups; fused rank breaks ties."
            if contested
            else "",
            rationale="Pairwise support by tool group.",
            stop_reason="comparison_complete",
        ),
    )
