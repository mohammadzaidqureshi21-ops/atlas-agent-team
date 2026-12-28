"""Default tool suite builder combining all specialist tools."""

from __future__ import annotations

from agent_team.tools.code_tools import get_code_tools
from agent_team.tools.data_tools import get_data_tools
from agent_team.tools.doc_tools import get_doc_tools
from agent_team.tools.fs_tools import get_fs_tools
from agent_team.tools.ops_tools import get_ops_tools
from agent_team.tools.qa_tools import get_qa_tools
from agent_team.tools.registry import (
    RunContext,
    ToolAccessDeniedError,
    ToolError,
    ToolNotFoundError,
    ToolRegistry,
    ToolResult,
    ToolSpec,
    ToolValidationError,
    requires_approval,
)
from agent_team.tools.research_tools import get_research_tools


def build_default_tool_registry(
    agent_allowlists: dict[str, frozenset[str]] | None = None,
) -> ToolRegistry:
    """Create a ``ToolRegistry`` pre-loaded with all Atlas Agent Team tools."""
    reg = ToolRegistry(agent_allowlists=agent_allowlists)
    for builder in (
        get_fs_tools,
        get_research_tools,
        get_code_tools,
        get_data_tools,
        get_doc_tools,
        get_ops_tools,
        get_qa_tools,
    ):
        for spec in builder():
            reg.register(spec)
    return reg


__all__ = [
    "RunContext",
    "ToolAccessDeniedError",
    "ToolError",
    "ToolNotFoundError",
    "ToolRegistry",
    "ToolResult",
    "ToolSpec",
    "ToolValidationError",
    "build_default_tool_registry",
    "requires_approval",
]
