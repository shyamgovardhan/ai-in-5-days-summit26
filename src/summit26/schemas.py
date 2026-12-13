"""Strict Pydantic v2 schemas for Summit26 tools, sub-agent outputs, and guided errors."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class StrictSchema(BaseModel):
    """Base Pydantic schema rejecting undeclared fields."""

    model_config = ConfigDict(extra="forbid")


class RouteCalculationInput(StrictSchema):
    """Validated input arguments for corridor route calculation."""

    origin: str = Field(..., min_length=1)
    destination: str = Field(..., min_length=1)
    waypoints: list[str] = Field(..., min_length=1)


class FuelStationQueryInput(StrictSchema):
    """Validated input arguments for Sydney fuel station lookup."""

    fuel_type: Literal["regular", "premium"] = "regular"


class GrocerySearchInput(StrictSchema):
    """Validated input arguments for supermarket inventory search."""

    ingredients: list[str] = Field(..., min_length=1)


class WineSearchInput(StrictSchema):
    """Validated input arguments for bottle shop varietal lookup."""

    varietals: list[str] = Field(..., min_length=1)


class PlaceDetailsQueryInput(StrictSchema):
    """Validated input arguments for grounded place highlights lookup."""

    place_name: str = Field(..., min_length=1)
    coordinates: str = Field(..., min_length=3)


class InstoreNavigationInput(StrictSchema):
    """Validated input arguments for aisle-sorted in-store navigation."""

    store_name: str = Field(..., min_length=1)
    ingredients: list[str] = Field(..., min_length=1)


class RouteBudgetValidationInput(StrictSchema):
    """Validated input arguments for deterministic budget and policy verification."""

    route_profile: Literal["fastest", "cheapest", "premium"]
    fuel_price_per_unit: float = Field(..., gt=0.0)
    grocery_cost_aud: float = Field(..., ge=0.0)
    wine_cost_aud: float = Field(default=0.0, ge=0.0)
    fuel_units: float = Field(default=10.0, ge=0.0)
    includes_alcohol: bool = True


class ClickAndCollectOrderInput(StrictSchema):
    """Validated input arguments for Click & Collect Human-in-the-Loop checkout."""

    route_profile: Literal["fastest", "cheapest", "premium"]
    grocery_store_id: str = Field(..., min_length=1)
    total_cost_aud: float = Field(..., gt=0.0)
    includes_alcohol: bool = True
    wine_shop_id: str | None = None


class CommuterPreferenceSaveInput(StrictSchema):
    """Validated input arguments for persisting a user-scoped commuter preference."""

    preference_key: Literal[
        "home_suburb",
        "preferred_fuel_type",
        "dietary_notes",
        "max_budget_aud",
        "preferred_wine_style",
    ]
    preference_value: str = Field(..., min_length=1)


class ToolErrorResponse(StrictSchema):
    """Structured error response returning actionable recovery guidance to the LLM."""

    status: Literal["error"] = "error"
    error_code: str = Field(..., description="Machine-readable error category identifier.")
    message: str = Field(..., description="Human-readable explanation of why the call failed.")
    recovery_hint: str = Field(
        ...,
        description="Explicit corrective instruction describing how the agent should recover.",
    )
    valid_examples: list[str] = Field(
        default_factory=list,
        description="Representative valid values or argument examples.",
    )


class WaypointSchema(StrictSchema):
    """Named coordinate waypoint rendered on the Google Maps overlay."""

    name: str = Field(..., min_length=1)
    coords: str = Field(..., min_length=3, description="Latitude,longitude string.")


class RouteMetricsOutput(StrictSchema):
    """Corridor routing metrics returned by the MCP route calculator tool."""

    status: Literal["ok"] = "ok"
    profile: Literal["fastest", "cheapest", "premium"]
    route_name: str
    total_time_min: int = Field(..., gt=0)
    total_distance_km: float = Field(..., gt=0.0)
    gas_station: str
    grocery_store: str
    wine_shop: str
    route_polyline: str


class FuelStationQuote(StrictSchema):
    """Single fuel station quote returned along the Sydney travel corridor."""

    id: str
    name: str
    address: str
    coords: str
    rating: float = Field(..., ge=0.0, le=5.0)
    price_per_gallon: float = Field(..., gt=0.0)
    fuel_type: Literal["regular", "premium"]


class MatchedGroceryItem(StrictSchema):
    """Matched synthetic grocery SKU with brand, price, and availability."""

    price: float = Field(..., ge=0.0)
    brand: str
    in_stock: bool


class GroceryStoreMatch(StrictSchema):
    """Aggregated grocery inventory match for a single supermarket."""

    store_id: str
    store_name: str
    address: str
    coords: str
    rating: float = Field(..., ge=0.0, le=5.0)
    matched_items: dict[str, MatchedGroceryItem]
    total_items_matched: int = Field(..., ge=0)
    estimated_total_cost: float = Field(..., ge=0.0)
    all_ingredients_available: bool


class MatchedWineBottle(StrictSchema):
    """Single matched bottle in a synthetic wine shop catalog."""

    varietal: str
    name: str
    price: float = Field(..., ge=0.0)
    in_stock: bool


class WineShopMatch(StrictSchema):
    """Aggregated wine catalog match for a single bottle shop."""

    shop_id: str
    shop_name: str
    address: str
    coords: str
    rating: float = Field(..., ge=0.0, le=5.0)
    matched_bottles: list[MatchedWineBottle]
    lowest_price: float = Field(..., ge=0.0)


class RecipeIngredientsOutput(StrictSchema):
    """Structured recipe and standardised grocery ingredient list from Chef Agent."""

    recipe_name: str = Field(..., min_length=1)
    summary: str = Field(default="")
    ingredients: list[str] = Field(..., min_length=1)


class WinePairingOutput(StrictSchema):
    """Structured wine varietal pairing list from Wine Agent."""

    rationale: str = Field(default="")
    wine_pairings: list[str] = Field(..., min_length=1)


class FuelStationSummary(StrictSchema):
    """Compact station entry output by Fuel Agent."""

    id: str
    name: str
    price_per_gallon: float = Field(..., gt=0.0)
    rating: float = Field(..., ge=0.0, le=5.0)
    coords: str


class FuelStationsOutput(StrictSchema):
    """Structured station shortlist produced by Fuel Agent."""

    optimal_stations: list[FuelStationSummary] = Field(..., min_length=1)


class ShoppingGrocerySummary(StrictSchema):
    """Compact grocery match entry output by Shopping Agent."""

    store_id: str
    store_name: str
    estimated_total_cost: float = Field(..., ge=0.0)
    coords: str
    rating: float = Field(..., ge=0.0, le=5.0)


class ShoppingWineSummary(StrictSchema):
    """Compact wine shop match entry output by Shopping Agent."""

    shop_id: str
    shop_name: str
    lowest_price: float = Field(..., ge=0.0)
    coords: str
    rating: float = Field(..., ge=0.0, le=5.0)


class ShoppingMatchesOutput(StrictSchema):
    """Structured shopping catalog comparison produced by Shopping Agent."""

    grocery_matches: list[ShoppingGrocerySummary] = Field(..., min_length=1)
    wine_matches: list[ShoppingWineSummary] = Field(..., min_length=1)


class RouteOptionSchema(StrictSchema):
    """Single optimised route profile formatted for A2UI and Google Maps rendering."""

    id: Literal["fastest", "cheapest", "premium"]
    name: str
    time_min: int = Field(..., gt=0)
    distance_km: float = Field(..., gt=0.0)
    cost: float = Field(..., ge=0.0)
    stops: list[str] = Field(..., min_length=1)
    waypoints: list[WaypointSchema] = Field(..., min_length=2)
    requires_human_approval: bool = Field(
        default=False,
        description="True when submitting Click & Collect checkout requires human confirmation.",
    )


class OptimizedRoutePlanOutput(StrictSchema):
    """Schema-enforced multi-route plan produced by the refinement planner."""

    recipe_title: str = Field(..., min_length=1)
    ingredients: list[str] = Field(..., min_length=1)
    wine_pairings: list[str] = Field(..., min_length=1)
    optimized_routes: list[RouteOptionSchema] = Field(..., min_length=1)


class WorkflowOptimizationOutput(OptimizedRoutePlanOutput):
    """Full programmatic optimisation payload including raw sub-agent outputs for parity."""

    chef_raw: str = ""
    wine_raw: str = ""
    fuel_raw: str = ""
    shopping_raw: str = ""


class RouteBudgetValidationOutput(StrictSchema):
    """Deterministic budget and expense policy verification breakdown."""

    status: Literal["ok"] = "ok"
    route_profile: Literal["fastest", "cheapest", "premium"]
    fuel_cost_aud: float = Field(..., ge=0.0)
    grocery_cost_aud: float = Field(..., ge=0.0)
    wine_cost_aud: float = Field(..., ge=0.0)
    total_cost_aud: float = Field(..., ge=0.0)
    includes_alcohol: bool
    requires_human_approval: bool
    exceeds_hard_ceiling: bool
    policy_notes: list[str] = Field(default_factory=list)


class ClickAndCollectOrderOutput(StrictSchema):
    """Status output returned by the Human-in-the-Loop Click & Collect checkout tool."""

    status: Literal["confirmed", "pending_approval", "rejected"]
    order_id: str | None = None
    route_profile: Literal["fastest", "cheapest", "premium"]
    grocery_store_id: str
    wine_shop_id: str | None = None
    total_cost_aud: float = Field(..., ge=0.0)
    includes_alcohol: bool
    approval_required: bool
    message: str


class CommuterPreferenceSaveOutput(StrictSchema):
    """Confirmation payload after persisting a user-scoped commuter preference."""

    status: Literal["saved"] = "saved"
    preference_key: str
    preference_value: str
    scope: Literal["user"] = "user"


class CommuterPreferencesOutput(StrictSchema):
    """All stored user-scoped commuter preferences from persistent session state."""

    status: Literal["ok"] = "ok"
    preferences: dict[str, str] = Field(default_factory=dict)


class ApprovalExitOutput(StrictSchema):
    """Output returned when the policy compliance critic approves and exits the refinement loop."""

    status: Literal["approved"] = "approved"
    summary: str
