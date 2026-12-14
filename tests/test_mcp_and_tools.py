"""Unit tests for all six Summit26 MCP tools, workflow optimisation, preferences, and HITL."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import pytest
from pydantic import ValidationError

from summit26.mcp_server import SummitMcpToolbox
from summit26.schemas import (
    ClickAndCollectOrderInput,
    CommuterPreferenceSaveInput,
    FuelStationQueryInput,
    RouteBudgetValidationInput,
)
from summit26.tools import SummitToolSuite


@dataclass
class FakeConfirmation:
    """Minimal stand-in for ADK ToolConfirmation."""

    confirmed: bool


@dataclass
class FakeActions:
    """Minimal stand-in for ADK EventActions."""

    escalate: bool = False


@dataclass
class FakeToolContext:
    """Minimal stand-in for ADK ToolContext supporting state, HITL, and escalation."""

    state: dict[str, Any] = field(default_factory=dict)
    tool_confirmation: FakeConfirmation | None = None
    actions: FakeActions = field(default_factory=FakeActions)
    requested_hint: str | None = None
    requested_payload: dict[str, Any] | None = None

    def request_confirmation(self, *, hint: str, payload: dict[str, Any]) -> None:
        self.requested_hint = hint
        self.requested_payload = payload


class TestMcpToolboxAndGuidedErrors:
    """Verify full Summit26 MCP tool parity and structured guided error recovery."""

    def test_get_fuel_stations_regular_premium_and_invalid(self) -> None:
        toolbox = SummitMcpToolbox()

        regular = json.loads(toolbox.get_fuel_stations("regular"))
        assert len(regular) == 3
        assert {item["id"] for item in regular} == {"bp", "ampol", "seven_eleven"}

        premium = json.loads(toolbox.get_fuel_stations("premium"))
        assert len(premium) == 3
        assert all(item["fuel_type"] == "premium" for item in premium)

        invalid = json.loads(toolbox.get_fuel_stations("rocket_fuel"))
        assert invalid["status"] == "error"
        assert invalid["error_code"] == "INVALID_FUEL_TYPE"
        assert "regular" in invalid["valid_examples"]
        assert "premium" in invalid["valid_examples"]

    def test_calculate_routes_profiles_and_guided_errors(self) -> None:
        toolbox = SummitMcpToolbox()

        fastest = json.loads(
            toolbox.calculate_routes("-33.8760,151.2009", "-33.9764,151.0811", ["woolworths"])
        )
        assert fastest["profile"] == "fastest"
        assert fastest["total_time_min"] == 35

        cheapest = json.loads(
            toolbox.calculate_routes("-33.8760,151.2009", "-33.9764,151.0811", ["coles"])
        )
        assert cheapest["profile"] == "cheapest"
        assert cheapest["total_time_min"] == 45

        premium = json.loads(
            toolbox.calculate_routes("-33.8760,151.2009", "-33.9764,151.0811", ["harris farm"])
        )
        assert premium["profile"] == "premium"
        assert premium["total_time_min"] == 40

        empty_err = json.loads(toolbox.calculate_routes("", "Mortdale", ["woolworths"]))
        assert empty_err["status"] == "error"
        assert empty_err["error_code"] == "INVALID_ROUTE_ENDPOINTS"

        missing_wp = json.loads(toolbox.calculate_routes("ICC Sydney", "Mortdale", []))
        assert missing_wp["status"] == "error"
        assert missing_wp["error_code"] == "EMPTY_WAYPOINTS"

        unknown_wp = json.loads(toolbox.calculate_routes("ICC Sydney", "Mortdale", ["Mars Base"]))
        assert unknown_wp["status"] == "error"
        assert unknown_wp["error_code"] == "UNRECOGNISED_WAYPOINTS"

    def test_search_grocery_inventory_and_wine_catalog(self) -> None:
        toolbox = SummitMcpToolbox()

        groceries = json.loads(
            toolbox.search_grocery_inventory(["chicken", "basmati rice", "yogurt"])
        )
        assert len(groceries) == 3
        assert all(store["all_ingredients_available"] for store in groceries)

        empty_groc = json.loads(toolbox.search_grocery_inventory([]))
        assert empty_groc["status"] == "error"
        assert empty_groc["error_code"] == "EMPTY_INGREDIENTS_LIST"

        unknown_groc = json.loads(toolbox.search_grocery_inventory(["unobtainium"]))
        assert unknown_groc["status"] == "error"
        assert unknown_groc["error_code"] == "NO_GROCERY_MATCHES"

        wines = json.loads(toolbox.search_wine_catalog(["syrah", "grenache"]))
        assert len(wines) == 3
        assert all(shop["lowest_price"] > 0 for shop in wines)

        unknown_wine = json.loads(toolbox.search_wine_catalog(["klingon_bloodwine"]))
        assert unknown_wine["status"] == "error"
        assert unknown_wine["error_code"] == "NO_WINE_MATCHES"

    async def test_instore_navigation_and_place_details_fail_closed(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        toolbox = SummitMcpToolbox()

        nav = await toolbox.generate_instore_navigation(
            "Woolworths Town Hall Express",
            ["pizza dough", "basil", "mozzarella cheese"],
        )
        assert "Woolworths Town Hall Express" in nav
        assert "Aisle 1" in nav
        assert "Aisle 8" in nav
        assert nav.index("Aisle 1") < nav.index("Aisle 8")

        nav_err = json.loads(await toolbox.generate_instore_navigation("", ["basil"]))
        assert nav_err["status"] == "error"
        assert nav_err["error_code"] == "MISSING_STORE_NAME"

        monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "your-gcp-project-id")
        place_err = json.loads(
            await toolbox.get_place_details_and_reviews(
                "Woolworths Town Hall Express",
                "-33.8736,151.2069",
            )
        )
        assert place_err["status"] == "error"
        assert place_err["error_code"] == "MISSING_PROJECT_CONFIG"

    async def test_place_details_falls_back_to_reasoning_model_on_regional_404(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import google.genai as google_genai

        attempted_models: list[str] = []

        class _FakeResponse:
            text = "ICC Sydney is rated 4.7 stars at Darling Harbour."

        class _FakeModels:
            def generate_content(
                self,
                *,
                model: str,
                contents: str,
                config: Any,
            ) -> _FakeResponse:
                del contents, config
                attempted_models.append(model)
                if model == "gemini-2.5-flash-lite":
                    raise RuntimeError("404 NOT_FOUND: Publisher model not available in region.")
                return _FakeResponse()

        class _FakeClient:
            def __init__(self, **kwargs: Any) -> None:
                del kwargs
                self.models = _FakeModels()

        monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "valid-test-project")
        monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "australia-southeast1")
        monkeypatch.setattr(google_genai, "Client", _FakeClient)

        toolbox = SummitMcpToolbox()
        summary = await toolbox.get_place_details_and_reviews("ICC Sydney", "-33.8760,151.2009")

        assert attempted_models == ["gemini-2.5-flash-lite", "gemini-2.5-flash"]
        assert "ICC Sydney is rated 4.7 stars" in summary


class TestSummitToolSuiteAndHitl:
    """Verify multi-dish route optimisation, policy validation, preferences, and HITL flows."""

    @pytest.mark.parametrize(
        ("dish_query", "expected_title"),
        [
            ("Indian Chicken Biryani", "Authentic Indian Chicken Biryani"),
            ("Pepperoni Pizza", "Authentic Italian Pepperoni Pizza"),
            ("Japanese Salmon Sushi", "Authentic Japanese Salmon Sushi"),
        ],
    )
    async def test_optimize_workflow_supports_all_summit26_dishes(
        self,
        dish_query: str,
        expected_title: str,
    ) -> None:
        suite = SummitToolSuite()
        payload = json.loads(await suite.optimize_workflow(dish_query, "ICC Sydney", "Mortdale"))

        assert payload["recipe_title"] == expected_title
        assert len(payload["optimized_routes"]) == 3
        ids = [route["id"] for route in payload["optimized_routes"]]
        assert ids == ["fastest", "cheapest", "premium"]
        assert all(route["cost"] > 0 for route in payload["optimized_routes"])
        assert all(
            route["requires_human_approval"] is True for route in payload["optimized_routes"]
        )

    def test_validate_route_budget_and_policy_flags(self) -> None:
        suite = SummitToolSuite()

        low_non_alcohol = suite.validate_route_budget_and_policy(
            route_profile="cheapest",
            fuel_price_per_unit=1.80,
            grocery_cost_aud=20.0,
            wine_cost_aud=0.0,
            includes_alcohol=False,
        )
        assert low_non_alcohol["total_cost_aud"] == 38.0
        assert low_non_alcohol["requires_human_approval"] is False
        assert low_non_alcohol["exceeds_hard_ceiling"] is False

        alcohol_order = suite.validate_route_budget_and_policy(
            route_profile="fastest",
            fuel_price_per_unit=1.95,
            grocery_cost_aud=26.45,
            wine_cost_aud=15.99,
            includes_alcohol=True,
        )
        assert alcohol_order["total_cost_aud"] == 61.94
        assert alcohol_order["requires_human_approval"] is True
        assert alcohol_order["exceeds_hard_ceiling"] is False

        over_ceiling = suite.validate_route_budget_and_policy(
            route_profile="premium",
            fuel_price_per_unit=2.50,
            grocery_cost_aud=400.0,
            wine_cost_aud=200.0,
            includes_alcohol=True,
        )
        assert over_ceiling["exceeds_hard_ceiling"] is True

        invalid = suite.validate_route_budget_and_policy(
            route_profile="teleport",
            fuel_price_per_unit=1.95,
            grocery_cost_aud=20.0,
            wine_cost_aud=0.0,
            includes_alcohol=False,
        )
        assert invalid["status"] == "error"
        assert invalid["error_code"] == "INVALID_ROUTE_PROFILE"

    def test_click_and_collect_auto_approve_below_threshold_without_alcohol(self) -> None:
        suite = SummitToolSuite()
        ctx = FakeToolContext()

        result = suite.submit_click_and_collect_order(
            route_profile="cheapest",
            grocery_store_id="coles",
            total_cost_aud=38.50,
            includes_alcohol=False,
            tool_context=ctx,  # type: ignore[arg-type]
        )
        assert result["status"] == "confirmed"
        assert result["approval_required"] is False
        assert result["order_id"].startswith("SUMMIT-CC-")
        assert ctx.requested_hint is None

    def test_click_and_collect_hitl_pause_approve_and_reject(self) -> None:
        suite = SummitToolSuite()

        pause_ctx = FakeToolContext()
        paused = suite.submit_click_and_collect_order(
            route_profile="fastest",
            grocery_store_id="woolworths",
            wine_shop_id="woolworths_wine",
            total_cost_aud=61.94,
            includes_alcohol=True,
            tool_context=pause_ctx,  # type: ignore[arg-type]
        )
        assert paused["status"] == "pending_approval"
        assert paused["order_id"] is None
        assert pause_ctx.requested_hint is not None
        assert pause_ctx.requested_payload is not None
        assert pause_ctx.requested_payload["grocery_store_id"] == "woolworths"

        approve_ctx = FakeToolContext(tool_confirmation=FakeConfirmation(confirmed=True))
        approved = suite.submit_click_and_collect_order(
            route_profile="fastest",
            grocery_store_id="woolworths",
            wine_shop_id="woolworths_wine",
            total_cost_aud=61.94,
            includes_alcohol=True,
            tool_context=approve_ctx,  # type: ignore[arg-type]
        )
        assert approved["status"] == "confirmed"
        assert approved["order_id"].startswith("SUMMIT-CC-")
        assert approved["approval_required"] is True

        reject_ctx = FakeToolContext(tool_confirmation=FakeConfirmation(confirmed=False))
        rejected = suite.submit_click_and_collect_order(
            route_profile="fastest",
            grocery_store_id="woolworths",
            wine_shop_id="woolworths_wine",
            total_cost_aud=61.94,
            includes_alcohol=True,
            tool_context=reject_ctx,  # type: ignore[arg-type]
        )
        assert rejected["status"] == "rejected"
        assert rejected["order_id"] is None

    def test_click_and_collect_rejects_unknown_ids_missing_context_and_ceiling(self) -> None:
        suite = SummitToolSuite()

        bad_store = suite.submit_click_and_collect_order(
            route_profile="fastest",
            grocery_store_id="nonexistent_market",
            total_cost_aud=30.0,
            includes_alcohol=False,
        )
        assert bad_store["status"] == "error"
        assert bad_store["error_code"] == "UNKNOWN_GROCERY_STORE"

        bad_wine = suite.submit_click_and_collect_order(
            route_profile="fastest",
            grocery_store_id="woolworths",
            wine_shop_id="fake_cellar",
            total_cost_aud=30.0,
            includes_alcohol=True,
        )
        assert bad_wine["status"] == "error"
        assert bad_wine["error_code"] == "UNKNOWN_WINE_SHOP"

        over_ceiling = suite.submit_click_and_collect_order(
            route_profile="premium",
            grocery_store_id="harris_farm",
            total_cost_aud=550.0,
            includes_alcohol=False,
        )
        assert over_ceiling["status"] == "error"
        assert over_ceiling["error_code"] == "POLICY_HARD_CEILING_EXCEEDED"

        missing_ctx = suite.submit_click_and_collect_order(
            route_profile="premium",
            grocery_store_id="harris_farm",
            total_cost_aud=85.0,
            includes_alcohol=True,
            tool_context=None,
        )
        assert missing_ctx["status"] == "error"
        assert missing_ctx["error_code"] == "MISSING_TOOL_CONTEXT"

    def test_commuter_preferences_and_loop_escalation(self) -> None:
        suite = SummitToolSuite()
        ctx = FakeToolContext()

        saved = suite.save_commuter_preference(
            "home_suburb",
            "Mortdale",
            ctx,  # type: ignore[arg-type]
        )
        assert saved["status"] == "saved"
        assert ctx.state["user:home_suburb"] == "Mortdale"

        retrieved = suite.retrieve_commuter_preferences(ctx)  # type: ignore[arg-type]
        assert retrieved["preferences"] == {"home_suburb": "Mortdale"}

        bad_key = suite.save_commuter_preference(
            "unknown_pref",
            "value",
            ctx,  # type: ignore[arg-type]
        )
        assert bad_key["status"] == "error"
        assert bad_key["error_code"] == "INVALID_PREFERENCE_KEY"

        exit_res = suite.approve_route_plan(
            "Verified all three routes.",
            ctx,  # type: ignore[arg-type]
        )
        assert exit_res["status"] == "approved"
        assert ctx.state["route_plan_approved"] is True
        assert ctx.state["route_plan_approval_summary"] == "Verified all three routes."

    def test_strict_pydantic_input_schemas_reject_extra_fields_and_invalid_values(self) -> None:
        with pytest.raises(ValidationError):
            FuelStationQueryInput.model_validate({"fuel_type": "regular", "extra_field": 1})

        with pytest.raises(ValidationError):
            RouteBudgetValidationInput.model_validate(
                {
                    "route_profile": "fastest",
                    "fuel_price_per_unit": -1.0,
                    "grocery_cost_aud": 20.0,
                }
            )

        with pytest.raises(ValidationError):
            ClickAndCollectOrderInput.model_validate(
                {
                    "route_profile": "fastest",
                    "grocery_store_id": "woolworths",
                    "total_cost_aud": 55.0,
                    "unexpected": True,
                }
            )

        with pytest.raises(ValidationError):
            CommuterPreferenceSaveInput.model_validate(
                {"preference_key": "invalid_key", "preference_value": "Mortdale"}
            )
