from .base import ToolRegistry
from .historical import (
    ConflictConditionedHistoryTool,
    CourierConditionedAnalogTool,
    HistoricalAnalogTool,
)
from .opportunity import OpportunityCostTool
from .spatiotemporal import (
    AoiDensityTool,
    CounterfactualRouteTool,
    DeadlineFeasibilityTool,
    LocalNeighborhoodTool,
    RouteRobustnessTool,
    WaitingPressureTool,
)


def build_default_registry(opportunity_cost: bool = False) -> ToolRegistry:
    return ToolRegistry(
        [
            DeadlineFeasibilityTool(),
            WaitingPressureTool(),
            AoiDensityTool(),
            LocalNeighborhoodTool(),
            CounterfactualRouteTool(),
            HistoricalAnalogTool(),
            CourierConditionedAnalogTool(),
            ConflictConditionedHistoryTool(),
            RouteRobustnessTool(),
            *([OpportunityCostTool()] if opportunity_cost else []),
        ]
    )
