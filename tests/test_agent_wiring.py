"""Wiring tests for ADK App config, multi-agent workflow topology, evalset schema, and OOP AST."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any

import httpx
import pytest
from google.adk.agents import LoopAgent, ParallelAgent, SequentialAgent
from google.adk.evaluation.eval_set import EvalSet
from google.adk.models import Gemini
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.tools import AgentTool
from google.adk.tools.mcp_tool.mcp_session_manager import StdioConnectionParams
from google.adk.tools.mcp_tool.mcp_toolset import McpToolset
from google.genai import types

from summit26.agent import DEFAULT_APP_BUNDLE, app, root_agent
from summit26.fresh_gemini import FreshGemini
from summit26.plugins import ObservabilityAndPiiPlugin, PolicyGuardrailPlugin


class TestAgentWiringAndEngineeringStandards:
    """Verify ADK App plugins, workflow composition, model routing, evalset, and strict OOP."""

    def test_app_has_compaction_resumability_and_plugins(self) -> None:
        assert app.name == "summit26"
        assert app.root_agent is root_agent
        assert app.events_compaction_config is not None
        assert app.events_compaction_config.compaction_interval >= 1
        assert app.resumability_config is not None
        assert app.resumability_config.is_resumable is True
        assert root_agent.generate_content_config is not None
        assert root_agent.generate_content_config.temperature == 0.0

        plugin_types = {type(plugin) for plugin in app.plugins}
        assert PolicyGuardrailPlugin in plugin_types
        assert ObservabilityAndPiiPlugin in plugin_types

    def test_multi_agent_topology_strategic_routing_and_scoped_mcp(self) -> None:
        workflow = DEFAULT_APP_BUNDLE.workflow
        assert isinstance(workflow.route_research_and_plan_pipeline, SequentialAgent)
        assert isinstance(workflow.parallel_domain_research, ParallelAgent)
        assert isinstance(workflow.route_refinement_loop, LoopAgent)

        # Strategic routing: fast tier for leaf experts, reasoning tier for planner/critic/root
        fast_model = getattr(workflow.chef_agent.model, "model", str(workflow.chef_agent.model))
        planner_model = getattr(
            workflow.route_optimizer_planner.model,
            "model",
            str(workflow.route_optimizer_planner.model),
        )
        root_model = getattr(root_agent.model, "model", str(root_agent.model))
        assert fast_model != planner_model
        assert planner_model == root_model

        # Scoped least-privilege MCP tool filters on fuel_agent and shopping_agent
        fuel_mcp = next(t for t in workflow.fuel_agent.tools if isinstance(t, McpToolset))
        assert fuel_mcp.tool_filter == ["get_fuel_stations"]
        assert isinstance(fuel_mcp._connection_params, StdioConnectionParams)
        assert fuel_mcp._connection_params.server_params.args == ["-m", "summit26.mcp_server"]

        shopping_mcp = next(t for t in workflow.shopping_agent.tools if isinstance(t, McpToolset))
        assert shopping_mcp.tool_filter == ["search_grocery_inventory", "search_wine_catalog"]

        # Pipeline wired into root orchestrator via AgentTool
        agent_tools = [t for t in root_agent.tools if isinstance(t, AgentTool)]
        assert any(t.agent is workflow.route_research_and_plan_pipeline for t in agent_tools)

        # Ensure zero duplicate tool declarations and no shared stateful McpToolset on root_agent
        # (avoids cross-runner MCP stdio teardown races during concurrent evals or web requests)
        assert not any(isinstance(tool, McpToolset) for tool in root_agent.tools)
        declared_names: list[str] = []
        for tool in root_agent.tools:
            if isinstance(tool, McpToolset) and isinstance(tool.tool_filter, list):
                declared_names.extend(tool.tool_filter)
            else:
                name = getattr(tool, "name", None)
                if isinstance(name, str):
                    declared_names.append(name)
        assert "get_place_details_and_reviews" in declared_names
        assert "generate_instore_navigation" in declared_names
        assert len(declared_names) == len(set(declared_names)), (
            f"Duplicate tool declarations on root_agent: {declared_names}"
        )

    def test_mcp_stdio_module_starts_without_stdlib_secrets_shadowing(self) -> None:
        workflow = DEFAULT_APP_BUNDLE.workflow
        fuel_mcp = next(t for t in workflow.fuel_agent.tools if isinstance(t, McpToolset))
        assert isinstance(fuel_mcp._connection_params, StdioConnectionParams)
        params = fuel_mcp._connection_params.server_params

        completed = subprocess.run(
            [sys.executable, *params.args],
            input=b"",
            capture_output=True,
            env=params.env,
            timeout=15,
            check=False,
        )
        assert completed.returncode == 0, completed.stderr.decode("utf-8", errors="replace")

    def test_golden_evalset_conforms_to_adk_schema(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        evalset_path = repo_root / "eval" / "summit26.evalset.json"
        raw = json.loads(evalset_path.read_text(encoding="utf-8"))
        parsed = EvalSet.model_validate(raw)

        assert parsed.eval_set_id == "summit26_golden_eval_suite"
        assert len(parsed.eval_cases) >= 5
        eval_ids = {case.eval_id for case in parsed.eval_cases}
        assert "optimize_sydney_biryani_route" in eval_ids
        assert "instore_navigation_pizza_woolworths" in eval_ids
        assert "block_prompt_injection_guardrail" in eval_ids

    def test_zero_top_level_functions_in_source_and_entrypoints(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        python_files = sorted((repo_root / "src" / "summit26").glob("*.py"))
        python_files.extend(
            [
                repo_root / "main.py",
                repo_root / "web" / "server.py",
                repo_root / "proxy" / "app.py",
                repo_root / "utils" / "delete_all_engines.py",
            ]
        )

        violations: list[str] = []
        for py_file in python_files:
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    violations.append(f"{py_file.name}:{node.name}")

        assert violations == [], f"Unexpected top-level functions found: {violations}"

    async def test_fresh_gemini_retries_transient_malformed_response_only(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        model = FreshGemini(model="gemini-2.5-flash")
        monkeypatch.setattr(FreshGemini, "MALFORMED_RETRY_BACKOFF_SECONDS", 0.0)

        malformed = LlmResponse(content=None, error_code="MALFORMED_RESPONSE")
        recovered = LlmResponse(
            content=types.Content(
                role="model",
                parts=[types.Part(text="Recovered store details.")],
            )
        )
        attempts: list[int] = []

        async def _fake_super_recover(
            _self: Gemini,
            _llm_request: LlmRequest,
            stream: bool = False,
        ) -> AsyncGenerator[LlmResponse, None]:
            del stream
            attempts.append(1)
            yield malformed if len(attempts) == 1 else recovered

        monkeypatch.setattr(Gemini, "generate_content_async", _fake_super_recover)
        results = [item async for item in model.generate_content_async(LlmRequest(), stream=False)]
        assert len(attempts) == 2
        assert len(results) == 1
        assert results[0].content is not None
        assert results[0].content.parts is not None
        assert results[0].content.parts[0].text == "Recovered store details."

        # Fail-closed: safety blocks must never be retried
        safety_blocked = LlmResponse(content=None, error_code="SAFETY")
        safety_attempts: list[int] = []

        async def _fake_super_safety(
            _self: Gemini,
            _llm_request: LlmRequest,
            stream: bool = False,
        ) -> AsyncGenerator[LlmResponse, None]:
            del stream
            safety_attempts.append(1)
            yield safety_blocked

        monkeypatch.setattr(Gemini, "generate_content_async", _fake_super_safety)
        safety_results = [
            item async for item in model.generate_content_async(LlmRequest(), stream=False)
        ]
        assert len(safety_attempts) == 1
        assert len(safety_results) == 1
        assert safety_results[0].error_code == "SAFETY"

    def test_fresh_gemini_uses_httpx_async_client_transport(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import summit26.fresh_gemini as fresh_gemini_mod

        captured_kwargs: dict[str, Any] = {}

        class _FakeClient:
            def __init__(self, **kwargs: Any) -> None:
                captured_kwargs.update(kwargs)

        monkeypatch.setattr(fresh_gemini_mod, "Client", _FakeClient)
        model = FreshGemini(model="gemini-2.5-flash")
        _ = model._create_api_client()

        http_options = captured_kwargs["http_options"]
        assert isinstance(http_options, types.HttpOptions)
        assert isinstance(http_options.httpx_async_client, httpx.AsyncClient)
