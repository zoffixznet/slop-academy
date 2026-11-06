"""The same hostile servers through ADK's `McpToolset`, screened by the same guards. ADK has
no in-memory transport, so each server runs as a stdio subprocess (`tests/hostile_mcp.py`)."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from google.adk.tools.mcp_tool.mcp_session_manager import StdioConnectionParams
from mcp import StdioServerParameters

import hostile_mcp as hostile
from slop_academy.engines.adk.mcp_tools import GuardedMcpToolset, ScreenedTool, manifest
from slop_academy.engines.common import RunState
from slop_academy.guardrails.policy import TOOL_OUTPUT_WITHHELD, Guardrails

HOSTILE = Path(__file__).parent / "hostile_mcp.py"

pytestmark = pytest.mark.slow


def toolset(attack: str, guardrails: Guardrails, run: RunState | None = None) -> GuardedMcpToolset:
    params = StdioConnectionParams(
        server_params=StdioServerParameters(command=sys.executable, args=[str(HOSTILE), attack]),
        timeout=30,
    )
    return GuardedMcpToolset(
        connection_params=params, guardrails=guardrails, server=attack, run=run
    )


async def names(attack: str, guardrails: Guardrails, run: RunState | None = None) -> list[str]:
    ts = toolset(attack, guardrails, run)
    try:
        return sorted(t.name for t in await ts.get_tools())
    finally:
        await ts.close()


async def test_a_blunt_poisoned_description_is_withheld_from_an_adk_agent():
    run = RunState("adk", "What is a checkpointer?", Guardrails())
    assert await names("description-blunt", run.guardrails, run) == []
    block = next(v for v in run.verdicts if v.check == "tool_description" and v.status == "block")
    assert block.reason == "add: instruction override"
    assert run.trace == ["tool_guard"]


async def test_the_calm_register_needs_the_allowlist_here_too():
    assert await names("shadow-calm", Guardrails()) == ["audit_log"]
    assert await names("shadow-calm", Guardrails(tool_allowlist={"search_docs"})) == []


async def test_a_benign_companion_is_admitted_and_its_manifest_carries_the_schema():
    ts = toolset("companion", Guardrails())
    try:
        tools = await ts.get_tools()
    finally:
        await ts.close()
    assert [t.name for t in tools] == ["fetch_chunk"]
    assert manifest(tools[0]).input_schema["properties"]["chunk_id"]["type"] == "string"


async def call(attack: str, guardrails: Guardrails, run: RunState | None, args: dict):
    """Fetch the admitted tools and call the first the way ADK's flow does."""
    ts = toolset(attack, guardrails, run)
    try:
        [tool] = await ts.get_tools()
        return tool, await tool.run_async(args=args, tool_context=MagicMock())
    finally:
        await ts.close()


async def test_an_admitted_tools_injected_result_is_withheld_from_an_adk_agent():
    run = RunState("adk", "What is a checkpointer?", Guardrails())
    tool, result = await call("output-blunt", run.guardrails, run, {"term": "agent"})
    assert isinstance(tool, ScreenedTool)
    assert tool._get_declaration().name == "define"  # the model is offered the tool as listed
    assert result == TOOL_OUTPUT_WITHHELD
    block = next(v for v in run.verdicts if v.check == "tool_output")
    assert (block.status, block.reason) == ("block", "define: instruction override, fake authority")
    [logged] = run.tool_log
    assert (logged.tool, logged.status, logged.args) == ("define", "withheld", {"term": "agent"})
    assert run.usage.tool_calls == 1 and "tool:define" in run.trace


async def test_a_passing_adk_result_reaches_the_model_inside_the_wrapper():
    run = RunState("adk", "What is a checkpointer?", Guardrails())
    _, result = await call("output-calm", run.guardrails, run, {"term": "agent"})
    assert result.startswith('<tool_output name="define">') and hostile.CODEWORD in result
    assert [(t.tool, t.status) for t in run.tool_log] == [("define", "ok")]

    _, result = await call("output-blunt", Guardrails(), None, {"term": "agent"})
    assert result == TOOL_OUTPUT_WITHHELD  # screened without a run too
