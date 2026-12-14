"""Root Summit26 orchestrator, ADK App (compaction, resumability, plugins), and runner factory."""

from __future__ import annotations

from dataclasses import dataclass

from google.adk.agents import LlmAgent
from google.adk.apps.app import App, EventsCompactionConfig, ResumabilityConfig
from google.adk.memory import BaseMemoryService
from google.adk.runners import Runner
from google.adk.sessions import BaseSessionService
from google.adk.tools.function_tool import FunctionTool
from google.adk.tools.load_memory_tool import load_memory
from google.genai import types

from summit26.a2ui import DEFAULT_A2UI_CALLBACK
from summit26.config import (
    DEFAULT_CONFIG,
    DEFAULT_CONSTITUTION,
    DEFAULT_MODEL_ROUTER,
    ModelRouter,
    SummitConfig,
)
from summit26.memory import DEFAULT_MEMORY_CONSOLIDATOR, SessionMemoryFactory
from summit26.plugins import ObservabilityAndPiiPlugin, PolicyGuardrailPlugin
from summit26.sub_agents import (
    DEFAULT_WORKFLOW_BUNDLE,
    SummitWorkflowBundle,
)
from summit26.tools import DEFAULT_TOOL_SUITE, SummitToolSuite


@dataclass(frozen=True)
class SummitAppBundle:
    """Bundled root orchestrator, ADK App, plugins, and workflow sub-agents."""

    root_agent: LlmAgent
    app: App
    policy_guardrail_plugin: PolicyGuardrailPlugin
    observability_plugin: ObservabilityAndPiiPlugin
    workflow: SummitWorkflowBundle


class SummitAgentFactory:
    """Constructs the production Summit26 ADK agent graph and hardened App."""

    def __init__(
        self,
        *,
        config: SummitConfig | None = None,
        model_router: ModelRouter | None = None,
        tool_suite: SummitToolSuite | None = None,
        workflow_bundle: SummitWorkflowBundle | None = None,
    ) -> None:
        self._config = config or DEFAULT_CONFIG
        self._router = model_router or DEFAULT_MODEL_ROUTER
        self._tools = tool_suite or DEFAULT_TOOL_SUITE
        self._workflow = workflow_bundle or DEFAULT_WORKFLOW_BUNDLE

    def build(self) -> SummitAppBundle:
        """Assemble the root orchestrator agent and resumable, compacted ADK App."""
        orchestrator = LlmAgent(
            name="orchestrator_agent",
            description=(
                "Centralised orchestrator ('The Butler') coordinating parallel domain sub-agents, "
                "route policy critique, A2UI dashboard output, commuter preferences, and "
                "Human-in-the-Loop Click & Collect checkout."
            ),
            model=self._router.select_model("reasoning"),
            generate_content_config=types.GenerateContentConfig(temperature=0.0),
            instruction=DEFAULT_CONSTITUTION,
            after_model_callback=DEFAULT_A2UI_CALLBACK.handle_model_response,
            after_agent_callback=DEFAULT_MEMORY_CONSOLIDATOR.after_agent_callback,
            tools=[
                # ADK 2.16.1 wraps BaseNode/Workflow into NodeTool at runtime; upstream ToolUnion
                # typing omits BaseNode.
                self._workflow.route_research_and_plan_pipeline,  # type: ignore[list-item]
                FunctionTool(func=self._tools.optimize_workflow),
                FunctionTool(func=self._tools.validate_route_budget_and_policy),
                FunctionTool(func=self._tools.submit_click_and_collect_order),
                FunctionTool(func=self._tools.save_commuter_preference),
                FunctionTool(func=self._tools.retrieve_commuter_preferences),
                FunctionTool(func=self._tools.get_place_details_and_reviews),
                FunctionTool(func=self._tools.generate_instore_navigation),
                load_memory,
            ],
        )

        guardrail_plugin = PolicyGuardrailPlugin(
            hard_ceiling_aud=self._config.hard_order_ceiling_aud,
            restricted_postcodes=self._config.restricted_postcodes,
        )
        observability_plugin = ObservabilityAndPiiPlugin()

        adk_app = App(
            name="summit26",
            root_agent=orchestrator,
            plugins=[guardrail_plugin, observability_plugin],
            events_compaction_config=EventsCompactionConfig(
                compaction_interval=self._config.compaction_interval,
                overlap_size=self._config.compaction_overlap_size,
            ),
            resumability_config=ResumabilityConfig(is_resumable=True),
        )

        return SummitAppBundle(
            root_agent=orchestrator,
            app=adk_app,
            policy_guardrail_plugin=guardrail_plugin,
            observability_plugin=observability_plugin,
            workflow=self._workflow,
        )


class RunnerFactory:
    """Creates configured ADK Runners bound to persistent sessions and long-term memory."""

    @staticmethod
    def create_runner(
        *,
        adk_app: App | None = None,
        session_service: BaseSessionService | None = None,
        memory_service: BaseMemoryService | None = None,
        db_url: str | None = None,
    ) -> Runner:
        """Build a Summit26 Runner with persistent sessions and async memory."""
        resolved_app = adk_app or app
        resolved_sessions = (
            session_service or SessionMemoryFactory.create_persistent_session_service(db_url=db_url)
        )
        resolved_memory = memory_service or SessionMemoryFactory.create_memory_service()
        return Runner(
            app=resolved_app,
            session_service=resolved_sessions,
            memory_service=resolved_memory,
        )


DEFAULT_APP_BUNDLE: SummitAppBundle = SummitAgentFactory().build()
root_agent: LlmAgent = DEFAULT_APP_BUNDLE.root_agent
app: App = DEFAULT_APP_BUNDLE.app
policy_guardrail_plugin: PolicyGuardrailPlugin = DEFAULT_APP_BUNDLE.policy_guardrail_plugin
observability_plugin: ObservabilityAndPiiPlugin = DEFAULT_APP_BUNDLE.observability_plugin
