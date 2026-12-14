"""ADK FunctionTool suite for route optimisation, policy critique, preferences, and HITL."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from google.adk.tools.tool_context import ToolContext
from opentelemetry import trace
from pydantic import ValidationError

from summit26.catalog import DEFAULT_CATALOG, SyntheticCatalogRepository
from summit26.config import DEFAULT_CONFIG, SummitConfig
from summit26.mcp_server import DEFAULT_MCP_TOOLBOX, SummitMcpToolbox
from summit26.observability import ObservabilityConfigurer
from summit26.schemas import (
    ApprovalExitOutput,
    ClickAndCollectOrderInput,
    ClickAndCollectOrderOutput,
    CommuterPreferenceSaveInput,
    CommuterPreferenceSaveOutput,
    CommuterPreferencesOutput,
    RouteBudgetValidationInput,
    RouteBudgetValidationOutput,
    RouteOptionSchema,
    ToolErrorResponse,
    WaypointSchema,
    WorkflowOptimizationOutput,
)


class SummitToolSuite:
    """Object-oriented collection of ADK tools with strict schemas and guided errors."""

    ALLOWED_PREFERENCE_KEYS: frozenset[str] = frozenset(
        {
            "home_suburb",
            "preferred_fuel_type",
            "dietary_notes",
            "max_budget_aud",
            "preferred_wine_style",
        }
    )

    VALID_PROFILES: frozenset[str] = frozenset({"fastest", "cheapest", "premium"})

    def __init__(
        self,
        *,
        catalog: SyntheticCatalogRepository | None = None,
        config: SummitConfig | None = None,
        mcp_toolbox: SummitMcpToolbox | None = None,
    ) -> None:
        self._catalog = catalog or DEFAULT_CATALOG
        self._config = config or DEFAULT_CONFIG
        self._mcp_toolbox = mcp_toolbox or DEFAULT_MCP_TOOLBOX
        self._tracer: trace.Tracer = ObservabilityConfigurer.configure_tracing()

    async def optimize_workflow(
        self,
        dish_name: str,
        origin: str = "",
        destination: str = "",
        tool_context: ToolContext | None = None,
    ) -> str:
        """Coordinate Chef, Wine, Fuel, and Shopping domains to build three optimised Sydney routes.

        Args:
            dish_name: Requested meal name (for example ``"Biryani"``, ``"Pizza"``, or ``"Sushi"``).
            origin: Start landmark or lat,lng coordinates (defaults to ICC Sydney).
            destination: End suburb or lat,lng coordinates (defaults to Mortdale).
            tool_context: Active ADK ``ToolContext`` carrying session state and trace context.

        Returns:
            JSON string conforming to ``WorkflowOptimizationOutput`` containing ``recipe_title``,
            ``ingredients``, ``wine_pairings``, and three ``optimized_routes`` (Fastest, Cheapest,
            Premium) priced deterministically from the synthetic Sydney catalog.
        """
        del tool_context
        orig_str = origin.strip() or self._config.default_origin
        dest_str = destination.strip() or self._config.default_destination
        dish_str = dish_name.strip() or self._config.default_dish
        dish = self._catalog.resolve_dish_profile(dish_str)

        with self._tracer.start_as_current_span("invoke_agent chef_agent"):
            chef_payload = {
                "recipe_name": dish.recipe_name,
                "ingredients": list(dish.ingredients),
            }
            chef_raw = json.dumps(chef_payload, indent=2)

        with self._tracer.start_as_current_span("invoke_agent wine_agent"):
            wine_payload = {"wine_pairings": list(dish.wine_pairings)}
            wine_raw = json.dumps(wine_payload, indent=2)

        with self._tracer.start_as_current_span("invoke_agent fuel_agent"):
            reg_stations_res = self._catalog.get_fuel_stations("regular")
            prem_stations_res = self._catalog.get_fuel_stations("premium")
            if isinstance(reg_stations_res, ToolErrorResponse):
                return reg_stations_res.model_dump_json(indent=2)
            if isinstance(prem_stations_res, ToolErrorResponse):
                return prem_stations_res.model_dump_json(indent=2)
            reg_stations = {s.id: s for s in reg_stations_res}
            prem_stations = {s.id: s for s in prem_stations_res}
            fuel_raw = json.dumps(
                {"optimal_stations": [s.model_dump(mode="json") for s in reg_stations_res]},
                indent=2,
            )

        with self._tracer.start_as_current_span("invoke_agent shopping_agent"):
            groceries_res = self._catalog.search_grocery_inventory(list(dish.ingredients))
            wines_res = self._catalog.search_wine_catalog(list(dish.wine_pairings))
            if isinstance(groceries_res, ToolErrorResponse):
                return groceries_res.model_dump_json(indent=2)
            if isinstance(wines_res, ToolErrorResponse):
                return wines_res.model_dump_json(indent=2)
            stores = {s.store_id: s for s in groceries_res}
            wine_shops = {w.shop_id: w for w in wines_res}
            shopping_raw = json.dumps(
                {
                    "grocery_matches": [s.model_dump(mode="json") for s in groceries_res],
                    "wine_matches": [w.model_dump(mode="json") for w in wines_res],
                },
                indent=2,
            )

        orig_coords = self._catalog.geocode_address(orig_str)
        dest_coords = self._catalog.geocode_address(dest_str)
        start_label = (
            "ICC Sydney"
            if "-33.8760,151.2009" in orig_str or "sydney" in orig_str.lower()
            else orig_str
        )
        dest_label = dest_str if "," not in dest_str else "Destination (Home)"

        gas_fastest = reg_stations["ampol"]
        groc_fastest = stores["woolworths"]
        wine_fastest = wine_shops["woolworths_wine"]
        cost_fastest = round(
            gas_fastest.price_per_gallon * 10.0
            + groc_fastest.estimated_total_cost
            + wine_fastest.lowest_price,
            2,
        )

        gas_cheapest = reg_stations["seven_eleven"]
        groc_cheapest = stores["coles"]
        wine_cheapest = wine_shops["dan_murphys"]
        cost_cheapest = round(
            gas_cheapest.price_per_gallon * 10.0
            + groc_cheapest.estimated_total_cost
            + wine_cheapest.lowest_price,
            2,
        )

        gas_premium = prem_stations["bp"]
        groc_premium = stores["harris_farm"]
        wine_premium = wine_shops["vintage_cellars"]
        cost_premium = round(
            gas_premium.price_per_gallon * 10.0
            + groc_premium.estimated_total_cost
            + wine_premium.lowest_price,
            2,
        )

        routes = [
            RouteOptionSchema(
                id="fastest",
                name="Option 1: Fastest (Time Optimized)",
                time_min=35,
                distance_km=11.2,
                cost=cost_fastest,
                stops=[gas_fastest.name, groc_fastest.store_name, wine_fastest.shop_name],
                waypoints=[
                    WaypointSchema(name=start_label, coords=orig_coords),
                    WaypointSchema(name=gas_fastest.name, coords=gas_fastest.coords),
                    WaypointSchema(name=groc_fastest.store_name, coords=groc_fastest.coords),
                    WaypointSchema(name=dest_label, coords=dest_coords),
                ],
                requires_human_approval=(
                    cost_fastest > self._config.approval_threshold_aud
                    or self._config.require_alcohol_approval
                ),
            ),
            RouteOptionSchema(
                id="cheapest",
                name="Option 2: Cheapest (Cost Optimized)",
                time_min=45,
                distance_km=13.5,
                cost=cost_cheapest,
                stops=[gas_cheapest.name, groc_cheapest.store_name, wine_cheapest.shop_name],
                waypoints=[
                    WaypointSchema(name=start_label, coords=orig_coords),
                    WaypointSchema(name=gas_cheapest.name, coords=gas_cheapest.coords),
                    WaypointSchema(name=groc_cheapest.store_name, coords=groc_cheapest.coords),
                    WaypointSchema(name=wine_cheapest.shop_name, coords=wine_cheapest.coords),
                    WaypointSchema(name=dest_label, coords=dest_coords),
                ],
                requires_human_approval=(
                    cost_cheapest > self._config.approval_threshold_aud
                    or self._config.require_alcohol_approval
                ),
            ),
            RouteOptionSchema(
                id="premium",
                name="Option 3: Premium (Quality Experience)",
                time_min=40,
                distance_km=12.8,
                cost=cost_premium,
                stops=[gas_premium.name, groc_premium.store_name, wine_premium.shop_name],
                waypoints=[
                    WaypointSchema(name=start_label, coords=orig_coords),
                    WaypointSchema(name=gas_premium.name, coords=gas_premium.coords),
                    WaypointSchema(name=groc_premium.store_name, coords=groc_premium.coords),
                    WaypointSchema(name=wine_premium.shop_name, coords=wine_premium.coords),
                    WaypointSchema(name=dest_label, coords=dest_coords),
                ],
                requires_human_approval=(
                    cost_premium > self._config.approval_threshold_aud
                    or self._config.require_alcohol_approval
                ),
            ),
        ]

        output = WorkflowOptimizationOutput(
            recipe_title=dish.recipe_name,
            ingredients=list(dish.ingredients),
            wine_pairings=list(dish.wine_pairings),
            optimized_routes=routes,
            chef_raw=chef_raw,
            wine_raw=wine_raw,
            fuel_raw=fuel_raw,
            shopping_raw=shopping_raw,
        )
        return output.model_dump_json(indent=2)

    def validate_route_budget_and_policy(
        self,
        route_profile: str,
        fuel_price_per_unit: float,
        grocery_cost_aud: float,
        wine_cost_aud: float,
        includes_alcohol: bool,
        fuel_units: float = 10.0,
    ) -> dict[str, Any]:
        """Compute deterministic route cost totals and evaluate approval and ceiling policies.

        Args:
            route_profile: One of ``"fastest"``, ``"cheapest"``, or ``"premium"``.
            fuel_price_per_unit: Fuel unit price from ``get_fuel_stations`` (must be > 0).
            grocery_cost_aud: Supermarket basket total in AUD (must be >= 0).
            wine_cost_aud: Bottle shop total in AUD (must be >= 0; pass ``0.0`` when none).
            includes_alcohol: Explicit flag indicating whether wine or alcohol is included.
            fuel_units: Fuel volume units assumed for the fill-up (default ``10.0``).

        Returns:
            Dictionary matching ``RouteBudgetValidationOutput`` with exact totals and
            policy flags, or ``ToolErrorResponse`` when inputs are invalid.
        """
        profile_norm = route_profile.lower().strip()
        try:
            validated = RouteBudgetValidationInput.model_validate(
                {
                    "route_profile": profile_norm,
                    "fuel_price_per_unit": fuel_price_per_unit,
                    "grocery_cost_aud": grocery_cost_aud,
                    "wine_cost_aud": wine_cost_aud,
                    "fuel_units": fuel_units,
                    "includes_alcohol": includes_alcohol,
                }
            )
        except ValidationError:
            if profile_norm not in self.VALID_PROFILES:
                return ToolErrorResponse(
                    error_code="INVALID_ROUTE_PROFILE",
                    message=f"Unsupported route_profile '{route_profile}'.",
                    recovery_hint="Pass 'fastest', 'cheapest', or 'premium'.",
                    valid_examples=["fastest", "cheapest", "premium"],
                ).model_dump(mode="json")
            return ToolErrorResponse(
                error_code="INVALID_COST_INPUTS",
                message="Cost and volume inputs must be non-negative (and fuel price > 0).",
                recovery_hint="Pass grounded positive prices returned by the MCP catalog tools.",
                valid_examples=["fuel_price_per_unit=1.95", "grocery_cost_aud=26.45"],
            ).model_dump(mode="json")

        fuel_total = round(validated.fuel_price_per_unit * validated.fuel_units, 2)
        grocery_total = round(validated.grocery_cost_aud, 2)
        wine_total = round(validated.wine_cost_aud, 2)
        grand_total = round(fuel_total + grocery_total + wine_total, 2)

        exceeds_ceiling = grand_total > self._config.hard_order_ceiling_aud
        requires_approval = grand_total > self._config.approval_threshold_aud or (
            validated.includes_alcohol and self._config.require_alcohol_approval
        )

        notes: list[str] = []
        if exceeds_ceiling:
            notes.append(
                f"Total AUD ${grand_total:.2f} exceeds hard ceiling "
                f"AUD ${self._config.hard_order_ceiling_aud:.2f}."
            )
        else:
            notes.append(
                f"Total AUD ${grand_total:.2f} is within hard ceiling "
                f"AUD ${self._config.hard_order_ceiling_aud:.2f}."
            )
        if validated.includes_alcohol and self._config.require_alcohol_approval:
            notes.append("Alcohol purchase requires explicit human confirmation.")
        if grand_total > self._config.approval_threshold_aud:
            notes.append(
                f"Total exceeds auto-approval threshold AUD "
                f"${self._config.approval_threshold_aud:.2f}."
            )

        return RouteBudgetValidationOutput(
            route_profile=validated.route_profile,
            fuel_cost_aud=fuel_total,
            grocery_cost_aud=grocery_total,
            wine_cost_aud=wine_total,
            total_cost_aud=grand_total,
            includes_alcohol=validated.includes_alcohol,
            requires_human_approval=requires_approval,
            exceeds_hard_ceiling=exceeds_ceiling,
            policy_notes=notes,
        ).model_dump(mode="json")

    def submit_click_and_collect_order(
        self,
        route_profile: str,
        grocery_store_id: str,
        total_cost_aud: float,
        includes_alcohol: bool = True,
        wine_shop_id: str | None = None,
        tool_context: ToolContext | None = None,
    ) -> dict[str, Any]:
        """Submit a synthetic Click & Collect checkout with Human-in-the-Loop confirmation.

        Orders above ``SUMMIT26_APPROVAL_THRESHOLD_AUD`` (default AUD $50) or containing
        alcohol pause execution via ``tool_context.request_confirmation`` and require explicit
        human approval before confirming the order.

        Args:
            route_profile: Route option (``"fastest"``, ``"cheapest"``, or ``"premium"``).
            grocery_store_id: Catalog supermarket ID (``woolworths``, ``coles``, ``harris_farm``).
            total_cost_aud: Verified order total in AUD.
            includes_alcohol: Whether wine or alcohol items are included in the order.
            wine_shop_id: Optional bottle shop ID (``woolworths_wine``, ``dan_murphys``,
                or ``vintage_cellars``).
            tool_context: Active ADK ``ToolContext`` used for Human-in-the-Loop confirmation.

        Returns:
            Dictionary conforming to ``ClickAndCollectOrderOutput`` (``confirmed``,
            ``pending_approval``, or ``rejected``) or ``ToolErrorResponse`` on invalid IDs/totals.
        """
        profile_norm = route_profile.lower().strip()
        store_norm = grocery_store_id.lower().strip()
        wine_norm: str | None = (
            wine_shop_id.lower().strip()
            if wine_shop_id is not None and wine_shop_id.strip()
            else None
        )
        try:
            validated = ClickAndCollectOrderInput.model_validate(
                {
                    "route_profile": profile_norm,
                    "grocery_store_id": store_norm,
                    "total_cost_aud": total_cost_aud,
                    "includes_alcohol": includes_alcohol,
                    "wine_shop_id": wine_norm,
                }
            )
        except ValidationError:
            if profile_norm not in self.VALID_PROFILES:
                return ToolErrorResponse(
                    error_code="INVALID_ROUTE_PROFILE",
                    message=f"Unsupported route_profile '{route_profile}'.",
                    recovery_hint="Specify 'fastest', 'cheapest', or 'premium'.",
                    valid_examples=["fastest", "cheapest", "premium"],
                ).model_dump(mode="json")
            if not store_norm:
                return ToolErrorResponse(
                    error_code="UNKNOWN_GROCERY_STORE",
                    message="grocery_store_id must be a non-empty valid catalog store ID.",
                    recovery_hint="Use a valid store_id returned by search_grocery_inventory.",
                    valid_examples=self._catalog.valid_grocery_store_ids,
                ).model_dump(mode="json")
            return ToolErrorResponse(
                error_code="INVALID_ORDER_TOTAL",
                message="total_cost_aud must be strictly greater than zero.",
                recovery_hint="Compute the total via validate_route_budget_and_policy first.",
                valid_examples=["40.28", "61.94"],
            ).model_dump(mode="json")

        if validated.grocery_store_id not in self._catalog.valid_grocery_store_ids:
            return ToolErrorResponse(
                error_code="UNKNOWN_GROCERY_STORE",
                message=f"Grocery store ID '{grocery_store_id}' does not exist in catalog.",
                recovery_hint="Use a valid store_id returned by search_grocery_inventory.",
                valid_examples=self._catalog.valid_grocery_store_ids,
            ).model_dump(mode="json")

        if (
            validated.wine_shop_id is not None
            and validated.wine_shop_id not in self._catalog.valid_wine_shop_ids
        ):
            return ToolErrorResponse(
                error_code="UNKNOWN_WINE_SHOP",
                message=f"Wine shop ID '{wine_shop_id}' does not exist in catalog.",
                recovery_hint="Use a valid shop_id returned by search_wine_catalog.",
                valid_examples=self._catalog.valid_wine_shop_ids,
            ).model_dump(mode="json")

        if validated.total_cost_aud > self._config.hard_order_ceiling_aud:
            return ToolErrorResponse(
                error_code="POLICY_HARD_CEILING_EXCEEDED",
                message=(
                    f"Order total AUD ${validated.total_cost_aud:.2f} exceeds hard ceiling "
                    f"AUD ${self._config.hard_order_ceiling_aud:.2f}."
                ),
                recovery_hint="Choose a lower-cost route option within the hard spend ceiling.",
                valid_examples=["cheapest", "fastest"],
            ).model_dump(mode="json")

        needs_approval = validated.total_cost_aud > self._config.approval_threshold_aud or (
            validated.includes_alcohol and self._config.require_alcohol_approval
        )
        profile_literal = validated.route_profile
        store_norm = validated.grocery_store_id
        wine_norm = validated.wine_shop_id
        total_cost_aud = validated.total_cost_aud
        includes_alcohol = validated.includes_alcohol

        if needs_approval:
            if tool_context is None:
                return ToolErrorResponse(
                    error_code="MISSING_TOOL_CONTEXT",
                    message="Human-in-the-Loop approval requires an active ADK ToolContext.",
                    recovery_hint=(
                        "Invoke submit_click_and_collect_order through the resumable ADK Runner."
                    ),
                    valid_examples=["ResumabilityConfig(is_resumable=True)"],
                ).model_dump(mode="json")

            confirmation = tool_context.tool_confirmation
            if confirmation is None:
                tool_context.request_confirmation(
                    hint=(
                        f"Approve Click & Collect order ({profile_literal}) at '{store_norm}' "
                        f"for AUD ${total_cost_aud:.2f} (includes_alcohol={includes_alcohol})?"
                    ),
                    payload={
                        "route_profile": profile_literal,
                        "grocery_store_id": store_norm,
                        "wine_shop_id": wine_norm,
                        "total_cost_aud": round(total_cost_aud, 2),
                        "includes_alcohol": includes_alcohol,
                    },
                )
                return ClickAndCollectOrderOutput(
                    status="pending_approval",
                    order_id=None,
                    route_profile=profile_literal,
                    grocery_store_id=store_norm,
                    wine_shop_id=wine_norm,
                    total_cost_aud=round(total_cost_aud, 2),
                    includes_alcohol=includes_alcohol,
                    approval_required=True,
                    message=(
                        f"Paused for human confirmation: order total AUD ${total_cost_aud:.2f} "
                        f"(includes_alcohol={includes_alcohol})."
                    ),
                ).model_dump(mode="json")

            if not confirmation.confirmed:
                return ClickAndCollectOrderOutput(
                    status="rejected",
                    order_id=None,
                    route_profile=profile_literal,
                    grocery_store_id=store_norm,
                    wine_shop_id=wine_norm,
                    total_cost_aud=round(total_cost_aud, 2),
                    includes_alcohol=includes_alcohol,
                    approval_required=True,
                    message="Click & Collect checkout was rejected by the human approver.",
                ).model_dump(mode="json")

        digest = (
            hashlib.sha256(
                f"{profile_literal}:{store_norm}:{wine_norm}:{total_cost_aud:.2f}".encode()
            )
            .hexdigest()[:8]
            .upper()
        )
        order_id = f"SUMMIT-CC-{digest}"
        return ClickAndCollectOrderOutput(
            status="confirmed",
            order_id=order_id,
            route_profile=profile_literal,
            grocery_store_id=store_norm,
            wine_shop_id=wine_norm,
            total_cost_aud=round(total_cost_aud, 2),
            includes_alcohol=includes_alcohol,
            approval_required=needs_approval,
            message=f"Synthetic Click & Collect order {order_id} confirmed.",
        ).model_dump(mode="json")

    def save_commuter_preference(
        self,
        preference_key: str,
        preference_value: str,
        tool_context: ToolContext,
    ) -> dict[str, Any]:
        """Persist a user-scoped commuter preference inside ADK session state.

        Args:
            preference_key: Preference attribute name (one of ``home_suburb``,
                ``preferred_fuel_type``, ``dietary_notes``, ``max_budget_aud``,
                or ``preferred_wine_style``).
            preference_value: Non-empty preference value string.
            tool_context: Active ADK ``ToolContext`` storing ``user:`` scoped state.

        Returns:
            Dictionary matching ``CommuterPreferenceSaveOutput`` or ``ToolErrorResponse``.
        """
        key_norm = preference_key.lower().strip()
        val_clean = preference_value.strip()
        try:
            validated = CommuterPreferenceSaveInput.model_validate(
                {"preference_key": key_norm, "preference_value": val_clean}
            )
        except ValidationError:
            if key_norm not in self.ALLOWED_PREFERENCE_KEYS:
                return ToolErrorResponse(
                    error_code="INVALID_PREFERENCE_KEY",
                    message=f"Preference key '{preference_key}' is not supported.",
                    recovery_hint="Choose a supported preference_key from valid_examples.",
                    valid_examples=sorted(self.ALLOWED_PREFERENCE_KEYS),
                ).model_dump(mode="json")
            return ToolErrorResponse(
                error_code="EMPTY_PREFERENCE_VALUE",
                message="preference_value must be a non-empty string.",
                recovery_hint="Provide a non-empty value for the commuter preference.",
                valid_examples=["Mortdale", "premium", "vegetarian", "80"],
            ).model_dump(mode="json")

        tool_context.state[f"user:{validated.preference_key}"] = validated.preference_value
        return CommuterPreferenceSaveOutput(
            preference_key=validated.preference_key,
            preference_value=validated.preference_value,
        ).model_dump(mode="json")

    def retrieve_commuter_preferences(self, tool_context: ToolContext) -> dict[str, Any]:
        """Retrieve all stored user-scoped commuter preferences from persistent session state.

        Args:
            tool_context: Active ADK ``ToolContext``.

        Returns:
            Dictionary conforming to ``CommuterPreferencesOutput`` containing all stored
            ``user:`` preferences.
        """
        prefs: dict[str, str] = {}
        for key in sorted(self.ALLOWED_PREFERENCE_KEYS):
            raw = tool_context.state.get(f"user:{key}")
            if raw is not None:
                prefs[key] = str(raw)
        return CommuterPreferencesOutput(preferences=prefs).model_dump(mode="json")

    def approve_route_plan(
        self,
        approval_summary: str,
        tool_context: ToolContext,
    ) -> dict[str, Any]:
        """Approve a policy-compliant route plan for the ADK 2 workflow policy gate.

        Records explicit approval state in session state so the deterministic
        ``route_policy_gate`` node routes the graph to ``finalize_route_plan`` instead of
        looping back to ``route_optimizer_planner``.

        Args:
            approval_summary: Concise explanation confirming all policy checks passed.
            tool_context: Active ADK ``ToolContext`` carrying session state.

        Returns:
            Dictionary matching ``ApprovalExitOutput``.
        """
        summary = approval_summary.strip() or "All route policy checks passed."
        tool_context.state["route_plan_approved"] = True
        tool_context.state["route_plan_approval_summary"] = summary
        return ApprovalExitOutput(summary=summary).model_dump(mode="json")

    async def get_place_details_and_reviews(
        self,
        place_name: str,
        coordinates: str,
    ) -> str:
        """Fetch grounded store highlights, reviews, and opening hours for a Sydney location.

        Args:
            place_name: Store or fuel station name.
            coordinates: Latitude,longitude string.

        Returns:
            Grounded summary paragraph or structured ``ToolErrorResponse`` JSON string.
        """
        return await self._mcp_toolbox.get_place_details_and_reviews(place_name, coordinates)

    async def generate_instore_navigation(
        self,
        store_name: str,
        ingredients: list[str],
    ) -> str:
        """Generate an aisle-sorted in-store shopping sequence for a Sydney supermarket.

        Args:
            store_name: Supermarket name.
            ingredients: List of recipe ingredients to collect.

        Returns:
            Formatted aisle-by-aisle navigation text or ``ToolErrorResponse`` JSON string.
        """
        return await self._mcp_toolbox.generate_instore_navigation(store_name, ingredients)


DEFAULT_TOOL_SUITE: SummitToolSuite = SummitToolSuite()
