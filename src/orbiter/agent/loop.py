import json

from ..decision import (
    build_final_ranking,
    fallback_selection,
    fused_scores,
    order_by_fused,
)
from ..disagreement import analyze_disagreement
from ..evidence import EvidenceLedger
from ..schemas import (
    CompareAction,
    ComparisonRecord,
    ControllerResponse,
    CriticResponse,
    DecisionPoint,
    Decision,
    ToolCallAction,
)
from ..tools import ToolContext, build_default_registry
from ..tools.base import call_signature
from .controller import offline
from .critic import review, verify
from .prompts import CONTROLLER_SYSTEM_PROMPT, CRITIC_SYSTEM_PROMPT
from .view import EpisodeView


def complete(client, role, packet):
    if client is None:
        return offline(packet) if role == "controller" else review(packet)
    prompt, schema = (
        (CONTROLLER_SYSTEM_PROMPT, ControllerResponse)
        if role == "controller"
        else (CRITIC_SYSTEM_PROMPT, CriticResponse)
    )
    messages = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": json.dumps(packet, allow_nan=False)},
    ]
    return client.complete(messages, schema, role=role)


class OrbiterAgent:
    def __init__(self, settings, history, controller=None, critic=None, mode="offline"):
        if mode not in {"llm", "offline", "fusion"}:
            raise ValueError("mode")
        if mode == "llm" and (
            controller is None or critic is None or controller is critic
        ):
            raise ValueError("separate_clients")
        if mode != "llm" and (controller or critic):
            raise ValueError("unexpected_client")
        self.mode = mode
        self.settings = settings.agent
        self.mobility = settings.mobility
        self.history = history
        self.controller = controller
        self.critic = critic
        self.registry = build_default_registry(settings.agent.opportunity_cost)
        self.cities = {r.city for r in history.records}
        self.latest = max(r.decision_time.date() for r in history.records)
        self.known = {r.decision_id for r in history.records}

    def decide(self, d: DecisionPoint, proposals):
        if (
            type(d) is not DecisionPoint
            or {d.city} != self.cities
            or d.decision_time.date() <= self.latest
            or d.decision_id in self.known
        ):
            raise ValueError("inference_boundary")
        report = analyze_disagreement(
            d, proposals, hypothesis_min_size=self.settings.hypothesis_min_size
        )
        scores = fused_scores(report)
        ctx = ToolContext(d, report, self.history, self.mobility, self.settings)
        view = EpisodeView(report, scores)
        ledger = EvidenceLedger(d)
        hypothesis_ids = {o: f"H{i}" for o, i in view.alias.items()}
        pair = order_by_fused(d.decision_id, view.ids, scores, namespace="fusion")[:2]
        comparisons = [
            ComparisonRecord(
                candidate_order_id=report.reference_order_id,
                rival_order_id=report.leading_rival_order_id,
                question="Which alternative resolves the principal cue conflict?",
                source="report",
            )
        ]
        calls = set()
        used = []
        feedback = None
        fusion = tuple(
            order_by_fused(
                d.decision_id, report.candidate_ids, scores, namespace="fusion"
            )
        )

        def finish(reason, action=None):
            ranking = fusion
            if self.mode != "fusion":
                selected = (
                    action.selected_order_id
                    if action
                    else fallback_selection(report, scores)
                )
                ranking = build_final_ranking(report, selected, scores)
            return Decision(
                ranked_order_ids=ranking,
                fusion_top=fusion[0],
                certified=bool(action and self.mode == "llm"),
                termination=reason,
            )

        if self.mode == "fusion":
            return finish("fusion")
        for step in range(1, self.settings.max_reasoning_rounds + 1):
            hypotheses = ledger.hypothesis_records(hypothesis_ids)
            public = [view.observation(e) for e in ledger.observations if e.admissible]
            current = [
                dict(
                    h.model_dump(), candidate_order_id=view.alias[h.candidate_order_id]
                )
                for h in hypotheses
            ]
            pending = [
                dict(
                    c.model_dump(),
                    candidate_order_id=view.alias[c.candidate_order_id],
                    rival_order_id=view.alias[c.rival_order_id],
                )
                for c in comparisons
                if not c.resolved
            ]
            budget = dict(
                round=step,
                remaining_rounds_after_this=self.settings.max_reasoning_rounds - step,
                remaining_evidence_calls=self.settings.max_evidence_calls - len(calls),
            )
            common = dict(
                report=view.report_view(),
                budget=budget,
                tools=self.registry.specs_for_prompt(),
            )
            packet = dict(
                **common,
                leading_pair=[view.alias[o] for o in pair],
                feedback=feedback,
                state=dict(
                    hypotheses=current,
                    unresolved=pending,
                    evidence=public,
                    attempted_tools=used,
                ),
            )
            try:
                response = complete(self.controller, "controller", packet)
            except Exception:
                if not self.controller:
                    raise
                return finish("controller_error")
            action = response.action
            feedback = None
            if isinstance(action, (ToolCallAction, CompareAction)):
                try:
                    a = view.original(action.candidate_order_id)
                    b = view.original(action.rival_order_id)
                    if a == b or not action.question.strip():
                        raise ValueError("invalid_pair")
                except ValueError:
                    feedback = "invalid_pair"
                    continue
                if isinstance(action, CompareAction):
                    row = ComparisonRecord(
                        candidate_order_id=a,
                        rival_order_id=b,
                        question=action.question,
                        source="controller",
                    )
                    if row not in comparisons:
                        comparisons.append(row)
                    continue
                name = action.tool_name
                if (
                    name not in self.registry.names
                    or action.hypothesis_id != hypothesis_ids[a]
                    or not action.change_condition.strip()
                    or action.arguments
                ):
                    feedback = "invalid_tool_request"
                    continue
                key = call_signature(name, a, b, action.arguments)
                if key in calls or not budget["remaining_evidence_calls"]:
                    feedback = "duplicate_or_over_budget"
                    continue
                calls.add(key)
                used.append(name)
                eid = f"E{len(calls):02d}"
                try:
                    draft = self.registry.execute(
                        name, ctx, a, b, action.arguments, eid
                    )
                except (ArithmeticError, ValueError):
                    feedback = "tool_error"
                    continue
                if (
                    draft.evidence_id,
                    draft.tool_name,
                    draft.candidate_order_id,
                    draft.rival_order_id,
                ) != (eid, name, a, b):
                    raise ValueError("tool_result_mismatch")
                obs = ledger.add(draft)
                if not obs.admissible:
                    feedback = "insufficient_evidence"
                    continue
                if obs.claims:
                    for i, c in enumerate(comparisons):
                        if (
                            not c.resolved
                            and {a, b} == {c.candidate_order_id, c.rival_order_id}
                            and c.recommended_tool in (None, name)
                        ):
                            comparisons[i] = c.model_copy(update={"resolved": True})
                continue
            try:
                choice = view.original(action.selected_order_id)
            except ValueError:
                feedback = "outside_hypotheses"
                continue
            proposed = action.model_copy(update={"selected_order_id": choice})
            feedback = verify(proposed, report, scores, ledger)
            if any(not c.resolved and c.source == "critic" for c in comparisons):
                feedback = "pending_critic_request"
            if feedback:
                continue
            review_packet = dict(
                **common,
                hypotheses=current,
                proposal=action.model_dump(mode="json"),
                strongest_rival_order_id=view.rival(choice),
                evidence=public,
            )
            try:
                result = complete(self.critic, "critic", review_packet)
            except Exception:
                if not self.critic:
                    raise
                return finish("critic_error")
            if result.verdict == "approve":
                return finish(
                    "critic_approved" if self.mode == "llm" else "offline_review",
                    proposed,
                )
            feedback = result.reason
            missing = result.missing_comparison
            if missing:
                try:
                    a = view.original(missing.candidate_order_id)
                    b = view.original(missing.rival_order_id)
                    if (
                        a == b
                        or not missing.question.strip()
                        or missing.recommended_tool not in (None, *self.registry.names)
                    ):
                        raise ValueError
                except ValueError:
                    feedback = "invalid_critic_request"
                    continue
                comparisons.append(
                    ComparisonRecord(
                        candidate_order_id=a,
                        rival_order_id=b,
                        question=missing.question,
                        source="critic",
                        recommended_tool=missing.recommended_tool,
                    )
                )
        return finish("budget_exhausted")
