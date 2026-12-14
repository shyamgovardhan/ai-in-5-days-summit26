"""Wiring tests for ADK 2 App config, graph Workflow topology, evalset schema, and OOP AST."""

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
from google.adk.agents import LlmAgent
from google.adk.apps.app import App
from google.adk.evaluation.eval_set import EvalSet
from google.adk.models import Gemini
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.mcp_tool.mcp_session_manager import StdioConnectionParams
from google.adk.tools.mcp_tool.mcp_toolset import McpToolset
from google.adk.workflow import DEFAULT_ROUTE, START, JoinNode, RetryConfig, Workflow, node
from google.genai import types

from summit26.agent import DEFAULT_APP_BUNDLE, app, root_agent
from summit26.fresh_gemini import FreshGemini
from summit26.plugins import ObservabilityAndPiiPlugin, PolicyGuardrailPlugin
from summit26.sub_agents import RouteRefinementController


class _StubGraphLlm(BaseLlm):
    """Deterministic offline BaseLlm stub recording node execution counts."""

    model: str = "stub-gemini"
    reply_prefix: str = "ok"
    calls: int = 0

    async def generate_content_async(
        self,
        llm_request: LlmRequest,
        stream: bool = False,
    ) -> AsyncGenerator[LlmResponse, None]:
        del llm_request, stream
        self.calls += 1
        yield LlmResponse(
            content=types.Content(
                role="model",
                parts=[types.Part(text=f"{self.reply_prefix}-{self.calls}")],
            )
        )


class TestAgentWiringAndEngineeringStandards:
    """Verify ADK 2 App plugins, graph Workflow composition, model routing, evalset, and OOP."""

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

    def test_multi_agent_graph_workflow_strategic_routing_and_scoped_mcp(self) -> None:
        workflow_bundle = DEFAULT_APP_BUNDLE.workflow
        pipeline = workflow_bundle.route_research_and_plan_pipeline
        assert isinstance(pipeline, Workflow)
        assert isinstance(workflow_bundle.research_join, JoinNode)
        assert pipeline.max_concurrency == 3
        assert isinstance(pipeline.retry_config, RetryConfig)
        assert pipeline.retry_config.max_attempts == 2
        assert workflow_bundle.refinement_controller.max_iterations == 2

        # Verify compiled ADK 2 graph nodes and routed edges
        assert pipeline.graph is not None
        node_names = {graph_node.name for graph_node in pipeline.graph.nodes}
        assert {
            START.name,
            "chef_agent",
            "wine_agent",
            "fuel_agent",
            "research_join",
            "shopping_agent",
            "route_optimizer_planner",
            "route_policy_critic",
            "route_policy_gate",
            "finalize_route_plan",
        }.issubset(node_names)

        edge_triples = {
            (edge.from_node.name, edge.to_node.name, edge.route) for edge in pipeline.graph.edges
        }
        assert (START.name, "chef_agent", None) in edge_triples
        assert (START.name, "wine_agent", None) in edge_triples
        assert (START.name, "fuel_agent", None) in edge_triples
        assert ("chef_agent", "research_join", None) in edge_triples
        assert ("wine_agent", "research_join", None) in edge_triples
        assert ("fuel_agent", "research_join", None) in edge_triples
        assert ("research_join", "shopping_agent", None) in edge_triples
        assert ("shopping_agent", "route_optimizer_planner", None) in edge_triples
        assert ("route_optimizer_planner", "route_policy_critic", None) in edge_triples
        assert ("route_policy_critic", "route_policy_gate", None) in edge_triples
        assert ("route_policy_gate", "route_optimizer_planner", "revise") in edge_triples
        assert ("route_policy_gate", "finalize_route_plan", "approved") in edge_triples
        assert ("route_policy_gate", "finalize_route_plan", DEFAULT_ROUTE) in edge_triples

        # Strategic routing: fast tier for leaf experts, reasoning tier for planner/critic/root
        fast_model = getattr(
            workflow_bundle.chef_agent.model, "model", str(workflow_bundle.chef_agent.model)
        )
        planner_model = getattr(
            workflow_bundle.route_optimizer_planner.model,
            "model",
            str(workflow_bundle.route_optimizer_planner.model),
        )
        root_model = getattr(root_agent.model, "model", str(root_agent.model))
        assert fast_model != planner_model
        assert planner_model == root_model

        # Scoped least-privilege MCP tool filters on fuel_agent and shopping_agent
        fuel_mcp = next(t for t in workflow_bundle.fuel_agent.tools if isinstance(t, McpToolset))
        assert fuel_mcp.tool_filter == ["get_fuel_stations"]
        assert isinstance(fuel_mcp._connection_params, StdioConnectionParams)
        assert fuel_mcp._connection_params.server_params.args == ["-m", "summit26.mcp_server"]

        shopping_mcp = next(
            t for t in workflow_bundle.shopping_agent.tools if isinstance(t, McpToolset)
        )
        assert shopping_mcp.tool_filter == ["search_grocery_inventory", "search_wine_catalog"]

        # Workflow wired directly into root orchestrator and auto-wrapped as NodeTool
        wrapped_workflow = next(
            (
                t
                for t in root_agent.tools
                if isinstance(t, BaseTool) and t.name == "route_research_and_plan_pipeline"
            ),
            None,
        )
        assert wrapped_workflow is not None
        assert type(wrapped_workflow).__name__ == "NodeTool"

        # Ensure zero duplicate tool declarations and no shared stateful McpToolset on root_agent
        assert not any(isinstance(tool, McpToolset) for tool in root_agent.tools)
        declared_names: list[str] = []
        for tool in root_agent.tools:
            if isinstance(tool, McpToolset) and isinstance(tool.tool_filter, list):
                declared_names.extend(tool.tool_filter)
            else:
                name = getattr(tool, "name", None)
                if isinstance(name, str):
                    declared_names.append(name)
        assert "route_research_and_plan_pipeline" in declared_names
        assert "get_place_details_and_reviews" in declared_names
        assert "generate_instore_navigation" in declared_names
        assert len(declared_names) == len(set(declared_names)), (
            f"Duplicate tool declarations on root_agent: {declared_names}"
        )

    def test_route_refinement_controller_rejects_invalid_iteration_bound(self) -> None:
        with pytest.raises(ValueError, match="max_iterations must be >= 1"):
            RouteRefinementController(max_iterations=0)

    async def test_adk2_workflow_exits_early_when_critic_approves_on_iteration_one(self) -> None:
        stubs = {
            name: _StubGraphLlm(reply_prefix=name)
            for name in ("chef", "wine", "fuel", "shop", "plan", "crit")
        }
        chef = LlmAgent(name="chef_agent", model=stubs["chef"], instruction="c", output_key="r")
        wine = LlmAgent(name="wine_agent", model=stubs["wine"], instruction="w", output_key="w")
        fuel = LlmAgent(name="fuel_agent", model=stubs["fuel"], instruction="f", output_key="f")
        join = JoinNode(name="research_join")
        shop = LlmAgent(name="shopping_agent", model=stubs["shop"], instruction="s", output_key="s")
        planner = LlmAgent(
            name="route_optimizer_planner",
            model=stubs["plan"],
            instruction="p",
            output_key=RouteRefinementController.PLAN_STATE_KEY,
        )
        critic = LlmAgent(
            name="route_policy_critic",
            model=stubs["crit"],
            instruction="k",
            output_key="route_policy_critique",
        )
        controller = RouteRefinementController(max_iterations=2)
        gate_node = node(controller.evaluate_policy_gate, name="route_policy_gate")
        final_node = node(controller.finalize_route_plan, name="finalize_route_plan")

        graph_wf = Workflow(
            name="test_approved_graph",
            edges=[
                (START, (chef, wine, fuel)),
                ((chef, wine, fuel), join),
                (join, shop),
                (shop, planner),
                (planner, critic),
                (critic, gate_node),
                (
                    gate_node,
                    {
                        "revise": planner,
                        "approved": final_node,
                        DEFAULT_ROUTE: final_node,
                    },
                ),
            ],
        )

        sessions = InMemorySessionService()
        await sessions.create_session(
            app_name="test_wf_app",
            user_id="commuter",
            session_id="sess-approve",
            state={RouteRefinementController.APPROVED_STATE_KEY: True},
        )
        runner = Runner(app=App(name="test_wf_app", root_agent=graph_wf), session_service=sessions)
        async for _ in runner.run_async(
            user_id="commuter",
            session_id="sess-approve",
            new_message=types.Content(role="user", parts=[types.Part(text="Biryani route")]),
        ):
            pass

        assert stubs["chef"].calls == 1
        assert stubs["wine"].calls == 1
        assert stubs["fuel"].calls == 1
        assert stubs["shop"].calls == 1
        assert stubs["plan"].calls == 1
        assert stubs["crit"].calls == 1

        session = await sessions.get_session(
            app_name="test_wf_app", user_id="commuter", session_id="sess-approve"
        )
        assert session is not None
        assert session.state[RouteRefinementController.ITERATION_STATE_KEY] == 0
        assert session.state[RouteRefinementController.APPROVED_STATE_KEY] is False

    async def test_adk2_workflow_loops_and_resets_state_across_reused_session(self) -> None:
        stubs = {
            name: _StubGraphLlm(reply_prefix=name)
            for name in ("chef", "wine", "fuel", "shop", "plan", "crit")
        }
        chef = LlmAgent(name="chef_agent", model=stubs["chef"], instruction="c", output_key="r")
        wine = LlmAgent(name="wine_agent", model=stubs["wine"], instruction="w", output_key="w")
        fuel = LlmAgent(name="fuel_agent", model=stubs["fuel"], instruction="f", output_key="f")
        join = JoinNode(name="research_join")
        shop = LlmAgent(name="shopping_agent", model=stubs["shop"], instruction="s", output_key="s")
        planner = LlmAgent(
            name="route_optimizer_planner",
            model=stubs["plan"],
            instruction="p",
            output_key=RouteRefinementController.PLAN_STATE_KEY,
        )
        critic = LlmAgent(
            name="route_policy_critic",
            model=stubs["crit"],
            instruction="k",
            output_key="route_policy_critique",
        )
        controller = RouteRefinementController(max_iterations=2)
        gate_node = node(controller.evaluate_policy_gate, name="route_policy_gate")
        final_node = node(controller.finalize_route_plan, name="finalize_route_plan")

        graph_wf = Workflow(
            name="test_bounded_loop_graph",
            edges=[
                (START, (chef, wine, fuel)),
                ((chef, wine, fuel), join),
                (join, shop),
                (shop, planner),
                (planner, critic),
                (critic, gate_node),
                (
                    gate_node,
                    {
                        "revise": planner,
                        "approved": final_node,
                        DEFAULT_ROUTE: final_node,
                    },
                ),
            ],
        )

        sessions = InMemorySessionService()
        await sessions.create_session(
            app_name="test_wf_loop",
            user_id="commuter",
            session_id="sess-loop",
        )
        runner = Runner(app=App(name="test_wf_loop", root_agent=graph_wf), session_service=sessions)

        for prompt in ("Biryani route", "Pizza route"):
            async for _ in runner.run_async(
                user_id="commuter",
                session_id="sess-loop",
                new_message=types.Content(role="user", parts=[types.Part(text=prompt)]),
            ):
                pass

        # Two turns x 1 fan-out each, and two turns x 2 bounded refinement iterations each
        assert stubs["chef"].calls == 2
        assert stubs["wine"].calls == 2
        assert stubs["fuel"].calls == 2
        assert stubs["shop"].calls == 2
        assert stubs["plan"].calls == 4
        assert stubs["crit"].calls == 4

    def test_mcp_stdio_module_starts_without_stdlib_secrets_shadowing(self) -> None:
        workflow_bundle = DEFAULT_APP_BUNDLE.workflow
        fuel_mcp = next(t for t in workflow_bundle.fuel_agent.tools if isinstance(t, McpToolset))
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
            for tree_node in tree.body:
                if isinstance(tree_node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    violations.append(f"{py_file.name}:{tree_node.name}")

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
