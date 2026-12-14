"""Specialised Summit26 sub-agents composed with ADK 2 graph-based Workflow orchestration."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from google.adk.agents import LlmAgent
from google.adk.agents.context import Context
from google.adk.tools.function_tool import FunctionTool
from google.adk.tools.mcp_tool.mcp_session_manager import StdioConnectionParams
from google.adk.tools.mcp_tool.mcp_toolset import McpToolset
from google.adk.workflow import (
    DEFAULT_ROUTE,
    START,
    BaseNode,
    JoinNode,
    RetryConfig,
    Workflow,
    node,
)
from mcp import StdioServerParameters

from summit26.config import DEFAULT_CONFIG, DEFAULT_MODEL_ROUTER, ModelRouter, SummitConfig
from summit26.schemas import (
    OptimizedRoutePlanOutput,
    RecipeIngredientsOutput,
    WinePairingOutput,
)
from summit26.tools import DEFAULT_TOOL_SUITE, SummitToolSuite


class RouteRefinementController:
    """Deterministic routing and state-lifecycle controller for the planner-critic cycle."""

    ITERATION_STATE_KEY: str = "route_refinement_iteration"
    APPROVED_STATE_KEY: str = "route_plan_approved"
    PLAN_STATE_KEY: str = "current_route_plan"

    def __init__(self, *, max_iterations: int = 2) -> None:
        if max_iterations < 1:
            raise ValueError("max_iterations must be >= 1.")
        self._max_iterations = max_iterations

    @property
    def max_iterations(self) -> int:
        """Maximum planner-critic cycles permitted before forced terminal exit."""
        return self._max_iterations

    def evaluate_policy_gate(self, ctx: Context) -> dict[str, Any]:
        """Emit deterministic graph routes (`approved` or `revise`) with a hard iteration cap."""
        iteration = int(ctx.state.get(self.ITERATION_STATE_KEY, 0)) + 1
        ctx.state[self.ITERATION_STATE_KEY] = iteration
        approved = bool(ctx.state.get(self.APPROVED_STATE_KEY, False))

        if approved or iteration >= self._max_iterations:
            ctx.route = "approved"
            return {
                "route": "approved",
                "approved_by_critic": approved,
                "iteration": iteration,
                "max_iterations": self._max_iterations,
            }

        ctx.state[self.APPROVED_STATE_KEY] = False
        ctx.route = "revise"
        return {
            "route": "revise",
            "approved_by_critic": False,
            "iteration": iteration,
            "max_iterations": self._max_iterations,
        }

    def finalize_route_plan(self, ctx: Context) -> Any:
        """Return the validated route plan and reset cycle state for future turns in the session."""
        plan = ctx.state.get(self.PLAN_STATE_KEY, {})
        ctx.state[self.ITERATION_STATE_KEY] = 0
        ctx.state[self.APPROVED_STATE_KEY] = False
        return plan


@dataclass(frozen=True)
class SummitWorkflowBundle:
    """Typed container holding all domain sub-agents, graph nodes, and the ADK 2 Workflow."""

    chef_agent: LlmAgent
    wine_agent: LlmAgent
    fuel_agent: LlmAgent
    research_join: JoinNode
    shopping_agent: LlmAgent
    route_optimizer_planner: LlmAgent
    route_policy_critic: LlmAgent
    route_policy_gate: BaseNode
    finalize_route_plan: BaseNode
    refinement_controller: RouteRefinementController
    route_research_and_plan_pipeline: Workflow


class WorkflowPipelineFactory:
    """Builds scoped MCP toolsets and the ADK 2 graph-based multi-agent Workflow."""

    MAX_CONCURRENCY: int = 3
    MAX_REFINEMENT_ITERATIONS: int = 2

    def __init__(
        self,
        *,
        config: SummitConfig | None = None,
        model_router: ModelRouter | None = None,
        tool_suite: SummitToolSuite | None = None,
    ) -> None:
        self._config = config or DEFAULT_CONFIG
        self._router = model_router or DEFAULT_MODEL_ROUTER
        self._tools = tool_suite or DEFAULT_TOOL_SUITE
        self._src_root = str(Path(__file__).resolve().parent.parent)

    def build_scoped_mcp_toolset(self, allowed_tools: list[str]) -> McpToolset:
        """Create a least-privilege stdio McpToolset restricted to allowed_tools.

        Launches the server via ``-m summit26.mcp_server`` rather than direct file path so
        ``src/summit26`` is never placed on ``sys.path[0]`` to shadow stdlib ``secrets``.
        """
        server_env = dict(os.environ)
        existing_py_path = server_env.get("PYTHONPATH", "")
        path_parts = [p for p in existing_py_path.split(os.pathsep) if p]
        if self._src_root not in path_parts:
            path_parts.insert(0, self._src_root)
        server_env["PYTHONPATH"] = os.pathsep.join(path_parts)

        return McpToolset(
            connection_params=StdioConnectionParams(
                server_params=StdioServerParameters(
                    command=sys.executable,
                    args=["-m", "summit26.mcp_server"],
                    env=server_env,
                ),
                timeout=15,
            ),
            tool_filter=allowed_tools,
        )

    def build_workflow_bundle(self) -> SummitWorkflowBundle:
        """Assemble domain experts, JoinNode fan-in, policy gate, and the ADK 2 Workflow graph."""
        chef_agent = LlmAgent(
            name="chef_agent",
            description=(
                "Generates authentic recipes and standardises grocery ingredient lists "
                "into strict JSON for Biryani, Pizza, Sushi, or custom dishes."
            ),
            model=self._router.select_model("fast", allow_fast_mock=True),
            instruction=(
                "You are a culinary expert specialising in authentic recipes and structured "
                "shopping lists.\n"
                "For Biryani, use ingredients: chicken, basmati rice, yogurt, ghee, "
                "biryani spices.\n"
                "For Pizza, use ingredients: pizza dough, mozzarella cheese, tomato sauce, "
                "pepperoni, basil.\n"
                "For Sushi, use ingredients: sushi rice, salmon fillet, nori sheets, soy sauce, "
                "wasabi.\n"
                "Return strictly valid JSON matching RecipeIngredientsOutput."
            ),
            output_schema=RecipeIngredientsOutput,
            output_key="chef_recipe",
            tools=[],
        )

        wine_agent = LlmAgent(
            name="wine_agent",
            description="Certified sommelier recommending paired wine varietals in strict JSON.",
            model=self._router.select_model("fast", allow_fast_mock=True),
            instruction=(
                "You are a certified sommelier pairing wines with international cuisine.\n"
                "For Biryani recommend ['syrah', 'grenache']. For Pizza recommend "
                "['sangiovese', 'chianti']. For Sushi recommend ['pinot noir', 'chardonnay'].\n"
                "Return strictly valid JSON matching WinePairingOutput."
            ),
            output_schema=WinePairingOutput,
            output_key="wine_pairings",
            tools=[],
        )

        fuel_agent = LlmAgent(
            name="fuel_agent",
            description=(
                "Queries the scoped MCP server for Sydney corridor fuel prices and station ratings."
            ),
            model=self._router.select_model("fast", allow_fast_mock=True),
            instruction=(
                "You are the Fuel Optimisation Agent for Sydney travel corridors.\n"
                "Call get_fuel_stations for regular and premium grades without asking for "
                "clarification, and return grounded station IDs, names, coordinates, ratings, "
                "and prices."
            ),
            output_key="fuel_stations",
            tools=[self.build_scoped_mcp_toolset(["get_fuel_stations"])],
        )

        research_join = JoinNode(
            name="research_join",
            description=(
                "Synchronises parallel recipe, wine, and fuel outputs before retail lookup."
            ),
        )

        shopping_agent = LlmAgent(
            name="shopping_agent",
            description=(
                "Queries supermarket and bottle shop inventories via scoped MCP tools to compute "
                "availability, pricing, and pickup coordinates."
            ),
            model=self._router.select_model("fast", allow_fast_mock=True),
            instruction=(
                "You are the Shopping Agent acting as the retail catalog gateway.\n"
                "Using chef_recipe ({chef_recipe?}) and wine_pairings ({wine_pairings?}), call "
                "search_grocery_inventory and search_wine_catalog via MCP and summarise matched "
                "stores, bottle shops, coordinates, ratings, and total costs. "
                "Never fabricate prices."
            ),
            output_key="shopping_matches",
            tools=[
                self.build_scoped_mcp_toolset(["search_grocery_inventory", "search_wine_catalog"])
            ],
        )

        route_optimizer_planner = LlmAgent(
            name="route_optimizer_planner",
            description=(
                "Synthesises parallel research and shopping catalog outputs into three "
                "schema-validated Sydney route options."
            ),
            model=self._router.select_model("reasoning"),
            instruction=(
                "You are a Senior Multi-Stop Route Planner.\n"
                "Combine the upstream findings into OptimizedRoutePlanOutput:\n"
                "- Recipe: {chef_recipe?}\n"
                "- Wine pairings: {wine_pairings?}\n"
                "- Fuel stations: {fuel_stations?}\n"
                "- Shopping matches: {shopping_matches?}\n"
                "- Prior policy critique: {route_policy_critique?}\n\n"
                "Rules:\n"
                "1. Build exactly three routes: fastest, cheapest, and premium.\n"
                "2. Ground every stop name, coordinate, and cost in tool results.\n"
                f"3. Set requires_human_approval=true when total > AUD "
                f"${self._config.approval_threshold_aud:.0f} or alcohol is included.\n"
                f"4. Keep all route totals <= AUD ${self._config.hard_order_ceiling_aud:.0f}.\n"
                "5. Resolve every issue raised in any prior policy critique."
            ),
            output_schema=OptimizedRoutePlanOutput,
            output_key=RouteRefinementController.PLAN_STATE_KEY,
        )

        route_policy_critic = LlmAgent(
            name="route_policy_critic",
            description=(
                "Self-evaluation auditor verifying cost arithmetic, spend ceilings, "
                "and HITL flags before approving the route plan."
            ),
            model=self._router.select_model("reasoning"),
            instruction=(
                "You are a Route Policy and Expense Auditor.\n"
                "Audit the proposed route plan:\n"
                "{current_route_plan?}\n\n"
                "Verify:\n"
                "1. Totals and approval flags match validate_route_budget_and_policy.\n"
                "2. All three profiles (fastest, cheapest, premium) are present.\n"
                f"3. No route exceeds AUD ${self._config.hard_order_ceiling_aud:.0f}.\n"
                "4. All stops match grounded Sydney catalog locations.\n\n"
                "If all checks pass, call approve_route_plan immediately so route_policy_gate "
                "routes to finalize_route_plan. Otherwise list concrete, actionable corrections "
                "for route_optimizer_planner."
            ),
            tools=[
                FunctionTool(func=self._tools.validate_route_budget_and_policy),
                FunctionTool(func=self._tools.approve_route_plan),
            ],
            output_key="route_policy_critique",
        )

        refinement_controller = RouteRefinementController(
            max_iterations=self.MAX_REFINEMENT_ITERATIONS
        )
        route_policy_gate = node(
            refinement_controller.evaluate_policy_gate,
            name="route_policy_gate",
        )
        finalize_route_plan = node(
            refinement_controller.finalize_route_plan,
            name="finalize_route_plan",
        )

        route_research_and_plan_pipeline = Workflow(
            name="route_research_and_plan_pipeline",
            description=(
                "ADK 2 graph workflow coordinating parallel recipe, wine, and fuel research, "
                "explicit JoinNode fan-in to Sydney retail search, and a deterministic bounded "
                "planner-critic policy refinement cycle."
            ),
            max_concurrency=self.MAX_CONCURRENCY,
            retry_config=RetryConfig(max_attempts=2, initial_delay=1.0),
            edges=[
                (START, (chef_agent, wine_agent, fuel_agent)),
                ((chef_agent, wine_agent, fuel_agent), research_join),
                (research_join, shopping_agent),
                (shopping_agent, route_optimizer_planner),
                (route_optimizer_planner, route_policy_critic),
                (route_policy_critic, route_policy_gate),
                (
                    route_policy_gate,
                    {
                        "revise": route_optimizer_planner,
                        "approved": finalize_route_plan,
                        DEFAULT_ROUTE: finalize_route_plan,
                    },
                ),
            ],
        )

        return SummitWorkflowBundle(
            chef_agent=chef_agent,
            wine_agent=wine_agent,
            fuel_agent=fuel_agent,
            research_join=research_join,
            shopping_agent=shopping_agent,
            route_optimizer_planner=route_optimizer_planner,
            route_policy_critic=route_policy_critic,
            route_policy_gate=route_policy_gate,
            finalize_route_plan=finalize_route_plan,
            refinement_controller=refinement_controller,
            route_research_and_plan_pipeline=route_research_and_plan_pipeline,
        )


DEFAULT_WORKFLOW_FACTORY: WorkflowPipelineFactory = WorkflowPipelineFactory()
DEFAULT_WORKFLOW_BUNDLE: SummitWorkflowBundle = DEFAULT_WORKFLOW_FACTORY.build_workflow_bundle()
