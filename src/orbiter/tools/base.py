from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict

from ..config import AgentSettings, MobilityProfile
from ..schemas import DecisionPoint, DisagreementReport, EvidenceObservation, OrderId


class EmptyArguments(BaseModel):
    model_config = ConfigDict(extra="forbid")


@dataclass(frozen=True)
class ToolContext:
    decision: DecisionPoint
    report: DisagreementReport
    history_index: Any
    mobility_profile: MobilityProfile
    settings: AgentSettings


class EvidenceTool(ABC):
    name: str
    description: str
    argument_model: type[BaseModel] = EmptyArguments

    @abstractmethod
    def execute(
        self,
        context: ToolContext,
        candidate_order_id: OrderId,
        rival_order_id: OrderId,
        arguments: dict[str, Any],
        evidence_id: str,
    ) -> EvidenceObservation:
        raise NotImplementedError

    def schema_for_prompt(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "arguments_schema": self.argument_model.model_json_schema(),
        }


class ToolRegistry:
    def __init__(self, tools: list[EvidenceTool]):
        names = [tool.name for tool in tools]
        if len(names) != len(set(names)):
            raise ValueError("tool names must be unique")
        self._tools = {tool.name: tool for tool in tools}

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self._tools)

    def specs_for_prompt(self) -> list[dict[str, Any]]:
        return [self._tools[name].schema_for_prompt() for name in sorted(self._tools)]

    def execute(
        self,
        name: str,
        context: ToolContext,
        candidate_order_id: OrderId,
        rival_order_id: OrderId,
        arguments: dict[str, Any],
        evidence_id: str,
    ) -> EvidenceObservation:
        try:
            tool = self._tools[name]
        except KeyError as exc:
            raise ValueError(f"unknown evidence tool: {name}") from exc
        parsed = tool.argument_model.model_validate(arguments)
        return tool.execute(
            context,
            candidate_order_id,
            rival_order_id,
            parsed.model_dump(mode="json"),
            evidence_id,
        )


def call_signature(
    tool_name: str,
    candidate_order_id: OrderId,
    rival_order_id: OrderId,
    arguments: dict[str, Any],
) -> str:
    payload = json.dumps(
        {
            "tool": tool_name,
            "candidate": min(candidate_order_id, rival_order_id),
            "rival": max(candidate_order_id, rival_order_id),
            "arguments": arguments,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
