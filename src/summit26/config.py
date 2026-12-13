"""Configuration, strategic model routing, and system constitution for Summit26."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Literal

from google.genai import types

from summit26.fresh_gemini import FastSubagentModel, FreshGemini

PLACEHOLDER_PROJECT_IDS: frozenset[str] = frozenset(
    {
        "",
        "your-gcp-project-id",
        "<your-gcp-project-id>",
        "your-project-id",
        "example-project-id",
    }
)


@dataclass(frozen=True)
class SummitConfig:
    """Immutable runtime settings loaded from environment variables."""

    fast_model_name: str
    reasoning_model_name: str
    approval_threshold_aud: float
    hard_order_ceiling_aud: float
    require_alcohol_approval: bool
    session_db_url: str
    compaction_interval: int
    compaction_overlap_size: int
    default_origin: str
    default_destination: str
    default_dish: str
    use_fast_subagent_mock: bool
    restricted_postcodes: frozenset[str]

    @classmethod
    def from_env(cls) -> SummitConfig:
        """Load configuration from process environment variables with safe defaults."""
        return cls(
            fast_model_name=os.environ.get("SUMMIT26_FAST_MODEL", "gemini-2.5-flash-lite"),
            reasoning_model_name=os.environ.get(
                "SUMMIT26_REASONING_MODEL",
                os.environ.get("MODEL", "gemini-2.5-flash"),
            ),
            approval_threshold_aud=float(os.environ.get("SUMMIT26_APPROVAL_THRESHOLD_AUD", "50.0")),
            hard_order_ceiling_aud=float(os.environ.get("SUMMIT26_HARD_CEILING_AUD", "500.0")),
            require_alcohol_approval=os.environ.get(
                "SUMMIT26_REQUIRE_ALCOHOL_APPROVAL", "true"
            ).lower()
            in {"1", "true", "yes"},
            session_db_url=os.environ.get(
                "SUMMIT26_SESSION_DB_URL",
                "sqlite+aiosqlite:///summit26_sessions.db",
            ),
            compaction_interval=int(os.environ.get("SUMMIT26_COMPACTION_INTERVAL", "4")),
            compaction_overlap_size=int(os.environ.get("SUMMIT26_COMPACTION_OVERLAP", "1")),
            default_origin="-33.8760,151.2009",
            default_destination="-33.9764,151.0811",
            default_dish="Indian Chicken Biryani",
            use_fast_subagent_mock=os.environ.get("SUMMIT26_FAST_SUBAGENT_MOCK", "false").lower()
            in {"1", "true", "yes"},
            restricted_postcodes=frozenset({"0000", "9999"}),
        )

    @staticmethod
    def validate_live_project_id(project_id: str | None) -> str:
        """Validate a Google Cloud project ID and fail closed on empty or placeholder values."""
        candidate = (project_id or "").strip()
        if candidate.lower() in PLACEHOLDER_PROJECT_IDS or "<" in candidate or ">" in candidate:
            raise ValueError(
                "A valid GOOGLE_CLOUD_PROJECT must be configured; placeholder or empty values "
                "are rejected."
            )
        return candidate


class ModelRouter:
    """Strategic model router selecting fast versus reasoning Gemini tiers.

    Routes fast parallel leaf tasks to ``SUMMIT26_FAST_MODEL`` (default
    ``gemini-2.5-flash-lite``) and complex synthesis, critique, and orchestration
    to ``SUMMIT26_REASONING_MODEL`` (default ``gemini-2.5-flash``; set to
    ``gemini-2.5-pro`` when deeper multi-step planning is desired).
    """

    DEFAULT_RETRY_OPTIONS: types.HttpRetryOptions = types.HttpRetryOptions(
        attempts=5,
        exp_base=4,
        initial_delay=1,
        http_status_codes=[429, 500, 503, 504],
    )

    def __init__(self, config: SummitConfig | None = None) -> None:
        self._config = config or SummitConfig.from_env()

    def select_model(
        self,
        tier: Literal["fast", "reasoning"],
        *,
        allow_fast_mock: bool = False,
    ) -> FreshGemini:
        """Return an event-loop-safe Gemini model matching the requested complexity tier.

        Args:
            tier: ``"fast"`` for low-latency parallel extraction and lookups or
                ``"reasoning"`` for route aggregation, policy critique, and orchestration.
            allow_fast_mock: When True and ``SUMMIT26_FAST_SUBAGENT_MOCK=true``, returns
                ``FastSubagentModel`` for sub-millisecond live demo traces.

        Returns:
            Configured ``FreshGemini`` model instance with retry options.
        """
        if tier == "fast":
            model_name = self._config.fast_model_name
            if allow_fast_mock and self._config.use_fast_subagent_mock:
                return FastSubagentModel(
                    model=model_name,
                    retry_options=self.DEFAULT_RETRY_OPTIONS,
                )
            return FreshGemini(
                model=model_name,
                retry_options=self.DEFAULT_RETRY_OPTIONS,
            )
        return FreshGemini(
            model=self._config.reasoning_model_name,
            retry_options=self.DEFAULT_RETRY_OPTIONS,
        )


class CoordinatorConstitution:
    """Builds the orchestrator system constitution and A2UI response contract."""

    def __init__(self, config: SummitConfig | None = None) -> None:
        self._config = config or SummitConfig.from_env()

    def build_instruction(self) -> str:
        """Construct the full system constitution for The Butler orchestrator agent."""
        approval_limit = self._config.approval_threshold_aud
        hard_ceiling = self._config.hard_order_ceiling_aud
        alcohol_rule = (
            "Any Click & Collect order containing wine or alcohol REQUIRES explicit human "
            "confirmation via submit_click_and_collect_order."
            if self._config.require_alcohol_approval
            else "Alcohol orders follow standard spend thresholds."
        )

        role_description = (
            "You are the Centralised Orchestrator Agent, 'The Butler', a policy-compliant "
            "Sydney Multi-Agent Route and Shopping Optimiser. Coordinate domain sub-agents, "
            "MCP catalog tools, commuter preferences, and Click & Collect checkout to deliver "
            "three verified routes (Fastest, Cheapest, Premium) rendered via a Google Maps UI."
        )

        workflow_description = (
            "## Core Constitution and Governance Rules\n"
            "1. Grounding Rule: Never invent prices, store IDs, coordinates, or confirmation IDs. "
            "Every cost and stop must come from tool outputs.\n"
            "2. Spend and Checkout Policy:\n"
            f"   - Non-alcohol Click & Collect orders <= AUD ${approval_limit:.0f} "
            "may auto-approve.\n"
            f"   - Orders > AUD ${approval_limit:.0f} REQUIRE explicit human confirmation via "
            "submit_click_and_collect_order (Human-in-the-Loop pause and resume).\n"
            f"   - {alcohol_rule}\n"
            f"   - Orders exceeding AUD ${hard_ceiling:.0f} are prohibited by hard "
            "policy guardrails.\n"
            "3. Privacy and PII Hygiene: Never request or repeat credit card numbers, Tax File "
            "Numbers, Social Security Numbers, passport numbers, or raw API keys.\n"
            "4. Guided Error Recovery: If any tool returns status == 'error', inspect its "
            "recovery_hint and valid_examples and retry with corrected parameters or ask "
            "concisely.\n\n"
            "## Routing Rules\n"
            "- For place review or highlight lookups (for example 'Tell me about Woolworths Town "
            "Hall Express at coordinates...'), call get_place_details_and_reviews immediately and "
            "return its output directly.\n"
            "- For in-store aisle navigation requests (for example 'Generate in-store navigation "
            "for pizza dough, mozzarella cheese at Woolworths...'), call "
            "generate_instore_navigation immediately and return its output directly.\n"
            "- For commuter preferences (home suburb, preferred fuel grade, dietary notes, budget "
            "cap), call save_commuter_preference or retrieve_commuter_preferences (and load_memory "
            "for prior trips).\n"
            "- For Click & Collect order checkout, verify totals with "
            "validate_route_budget_and_policy first, then call submit_click_and_collect_order.\n"
            "- For route optimisation requests:\n"
            "  - Do not ask for extra confirmation or missing parameters. Default origin to "
            f"'{self._config.default_origin}' (ICC Sydney), destination to "
            f"'{self._config.default_destination}' (Mortdale), and dish to "
            f"'{self._config.default_dish}'.\n"
            "  - Use optimize_workflow for fast deterministic A2UI route calculation or delegate "
            "to route_research_and_plan_pipeline for full parallel research plus policy-critic "
            "refinement.\n"
            "  - Output a valid flat JSON block containing recipe_title, ingredients, "
            "wine_pairings, and optimized_routes."
        )

        ui_description = (
            "When returning route options, format the final response strictly as a flat JSON "
            "object matching:\n"
            "{\n"
            '  "recipe_title": "Authentic Indian Chicken Biryani",\n'
            '  "ingredients": ["chicken", "basmati rice", "yogurt", "ghee", "biryani spices"],\n'
            '  "wine_pairings": ["syrah", "grenache"],\n'
            '  "optimized_routes": [\n'
            "    {\n"
            '      "id": "fastest",\n'
            '      "name": "Option 1: Fastest (Time Optimized)",\n'
            '      "time_min": 35,\n'
            '      "distance_km": 11.2,\n'
            '      "cost": 61.94,\n'
            '      "stops": ["Ampol Foodary (On-Route)", "Woolworths Town Hall Express", '
            '"BWS George St Wine Express"],\n'
            '      "waypoints": [\n'
            '        {"name": "ICC Sydney", "coords": "-33.8760,151.2009"},\n'
            '        {"name": "Ampol Foodary (On-Route)", "coords": "-33.8890,151.1920"},\n'
            '        {"name": "Woolworths Town Hall Express", "coords": "-33.8736,151.2069"},\n'
            '        {"name": "Destination (Home)", "coords": "-33.9764,151.0811"}\n'
            "      ]\n"
            "    }\n"
            "  ]\n"
            "}\n"
            "Do not include markdown or text outside the JSON block for route responses."
        )

        return "\n\n".join(
            [
                role_description,
                workflow_description,
                "## UI Output Contract (A2UI v0.8)",
                ui_description,
            ]
        )


DEFAULT_CONFIG: SummitConfig = SummitConfig.from_env()
DEFAULT_MODEL_ROUTER: ModelRouter = ModelRouter(DEFAULT_CONFIG)
DEFAULT_CONSTITUTION: str = CoordinatorConstitution(DEFAULT_CONFIG).build_instruction()
