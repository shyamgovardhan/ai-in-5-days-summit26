"""Synthetic Sydney store, fuel, wine, and dish catalog repository."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import ValidationError

from summit26.schemas import (
    FuelStationQueryInput,
    FuelStationQuote,
    GrocerySearchInput,
    GroceryStoreMatch,
    InstoreNavigationInput,
    MatchedGroceryItem,
    MatchedWineBottle,
    RouteCalculationInput,
    RouteMetricsOutput,
    ToolErrorResponse,
    WineSearchInput,
    WineShopMatch,
)


@dataclass(frozen=True)
class DishProfile:
    """Standardised synthetic recipe and wine pairing profile."""

    key: Literal["biryani", "pizza", "sushi"]
    recipe_name: str
    summary: str
    ingredients: tuple[str, ...]
    wine_pairings: tuple[str, ...]
    wine_rationale: str


class SyntheticCatalogRepository:
    """Loads and queries the synthetic Sydney stores, wine shops, and fuel stations JSON catalog."""

    _DISH_PROFILES: dict[str, DishProfile] = {
        "biryani": DishProfile(
            key="biryani",
            recipe_name="Authentic Indian Chicken Biryani",
            summary="Fragrant layered basmati rice with spiced chicken, yogurt, ghee, and saffron.",
            ingredients=("chicken", "basmati rice", "yogurt", "ghee", "biryani spices"),
            wine_pairings=("syrah", "grenache"),
            wine_rationale=(
                "Barossa Syrah and McLaren Vale Grenache provide vibrant acidity, dark fruit, "
                "and smooth tannins that balance warm biryani spices."
            ),
        ),
        "pizza": DishProfile(
            key="pizza",
            recipe_name="Authentic Italian Pepperoni Pizza",
            summary=(
                "Crisp rustic pizza dough topped with San Marzano sauce, mozzarella, "
                "pepperoni, and basil."
            ),
            ingredients=("pizza dough", "mozzarella cheese", "tomato sauce", "pepperoni", "basil"),
            wine_pairings=("sangiovese", "chianti"),
            wine_rationale=(
                "Sangiovese and Chianti cut cleanly through rich mozzarella and tomato acidity."
            ),
        ),
        "sushi": DishProfile(
            key="sushi",
            recipe_name="Authentic Japanese Salmon Sushi",
            summary=(
                "Seasoned Koshihikari sushi rice rolled with sashimi-grade salmon, "
                "nori, soy, and wasabi."
            ),
            ingredients=("sushi rice", "salmon fillet", "nori sheets", "soy sauce", "wasabi"),
            wine_pairings=("pinot noir", "chardonnay"),
            wine_rationale=(
                "Cool-climate Pinot Noir and crisp Margaret River Chardonnay complement delicate "
                "salmon without overpowering nori or wasabi."
            ),
        ),
    }

    _AISLE_MAP: dict[str, tuple[str, int]] = {
        "basil": ("Aisle 1 (Produce & Herbs)", 0),
        "biryani spices": ("Aisle 2 (Spices & Baking)", 1),
        "wasabi": ("Aisle 2 (Asian Foods)", 1),
        "tomato sauce": ("Aisle 3 (Canned Goods)", 1),
        "chicken": ("Aisle 4 (Meat & Poultry)", 1),
        "pepperoni": ("Aisle 4 (Deli & Meats)", 1),
        "salmon fillet": ("Aisle 4 (Seafood & Fish)", 1),
        "yogurt": ("Aisle 5 (Dairy & Eggs)", 2),
        "mozzarella cheese": ("Aisle 5 (Dairy & Eggs)", 2),
        "ghee": ("Aisle 6 (Oils & Condiments)", 2),
        "soy sauce": ("Aisle 6 (Sauces & Condiments)", 2),
        "basmati rice": ("Aisle 7 (Rice & Grains)", 3),
        "sushi rice": ("Aisle 7 (Rice & Grains)", 3),
        "nori sheets": ("Aisle 7 (International)", 3),
        "pizza dough": ("Aisle 8 (Bakery & Bread)", 3),
    }

    _DEMO_GEOCODE: dict[str, str] = {
        "icc sydney": "-33.8760,151.2009",
        "sydney cbd": "-33.8760,151.2009",
        "mortdale": "-33.9764,151.0811",
        "bankstown": "-33.9174,151.0358",
    }

    def __init__(self, db_path: Path | None = None) -> None:
        resolved_path = db_path or (
            Path(__file__).resolve().parent / "data" / "stores_database.json"
        )
        raw_text = resolved_path.read_text(encoding="utf-8")
        self._data: dict[str, list[dict[str, Any]]] = json.loads(raw_text)

    @property
    def valid_grocery_store_ids(self) -> list[str]:
        """Return all valid synthetic grocery store identifiers."""
        return [str(store["id"]) for store in self._data["groceries"]]

    @property
    def valid_wine_shop_ids(self) -> list[str]:
        """Return all valid synthetic wine shop identifiers."""
        return [str(shop["id"]) for shop in self._data["wine_shops"]]

    @property
    def valid_fuel_station_ids(self) -> list[str]:
        """Return all valid synthetic fuel station identifiers."""
        return [str(station["id"]) for station in self._data["fuel_stations"]]

    def resolve_dish_profile(self, dish_text: str) -> DishProfile:
        """Map free-text dish input to the closest synthetic dish profile."""
        lower = dish_text.lower()
        if "pizza" in lower or "pizza dough" in lower or "mozzarella" in lower:
            return self._DISH_PROFILES["pizza"]
        if "sushi" in lower or "sushi rice" in lower or "salmon" in lower:
            return self._DISH_PROFILES["sushi"]
        return self._DISH_PROFILES["biryani"]

    def geocode_address(self, address: str) -> str:
        """Resolve known Sydney demo landmarks to coordinates, preserving raw coordinates."""
        cleaned = address.strip()
        lower = cleaned.lower()
        for keyword, coords in self._DEMO_GEOCODE.items():
            if keyword in lower:
                return coords
        return cleaned

    def calculate_route_metrics(
        self,
        origin: str,
        destination: str,
        waypoints: list[str],
    ) -> RouteMetricsOutput | ToolErrorResponse:
        """Compute synthetic Sydney corridor travel metrics for the supplied waypoints."""
        cleaned_waypoints = [w.lower().strip() for w in waypoints if w.strip()]
        try:
            validated = RouteCalculationInput.model_validate(
                {
                    "origin": origin.strip(),
                    "destination": destination.strip(),
                    "waypoints": cleaned_waypoints,
                }
            )
        except ValidationError:
            if not origin.strip() or not destination.strip():
                return ToolErrorResponse(
                    error_code="INVALID_ROUTE_ENDPOINTS",
                    message="Both origin and destination must be non-empty strings.",
                    recovery_hint="Provide origin and destination coordinates or suburb names.",
                    valid_examples=[
                        "-33.8760,151.2009",
                        "ICC Sydney",
                        "-33.9764,151.0811",
                        "Mortdale",
                    ],
                )
            return ToolErrorResponse(
                error_code="EMPTY_WAYPOINTS",
                message="At least one non-empty intermediate waypoint is required.",
                recovery_hint=(
                    "Pass one or more store or fuel station names from the catalog "
                    "(for example woolworths, ampol, coles, 7-eleven, harris farm, or bp)."
                ),
                valid_examples=[
                    "['woolworths', 'ampol']",
                    "['7-eleven', 'coles', 'dan murphy']",
                    "['harris farm', 'vintage cellars', 'bp']",
                ],
            )

        waypoints_normalised = validated.waypoints

        is_premium = any(
            "harris farm" in w or "vintage cellars" in w or "bp" in w for w in waypoints_normalised
        )
        is_cheapest = any(
            "7-eleven" in w or "coles" in w or "dan murphy" in w for w in waypoints_normalised
        )
        is_fastest = any(
            "woolworths" in w or "ampol" in w or "bws" in w for w in waypoints_normalised
        )

        if is_premium:
            return RouteMetricsOutput(
                profile="premium",
                route_name="Premium (Quality & Convenience)",
                total_time_min=40,
                total_distance_km=12.8,
                gas_station="BP Connect Premium Station",
                grocery_store="Harris Farm Markets (Premium Organic)",
                wine_shop="Vintage Cellars Boutique Wines",
                route_polyline="encoded_polyline_premium_data_placeholder",
            )
        if is_cheapest:
            return RouteMetricsOutput(
                profile="cheapest",
                route_name="Cheapest (Cost Optimized)",
                total_time_min=45,
                total_distance_km=13.5,
                gas_station="7-Eleven Fuel Discount",
                grocery_store="Coles World Square (Discount)",
                wine_shop="Dan Murphy's Double Bay",
                route_polyline="encoded_polyline_cheapest_data_placeholder",
            )
        if is_fastest:
            return RouteMetricsOutput(
                profile="fastest",
                route_name="Fastest (Time Optimized)",
                total_time_min=35,
                total_distance_km=11.2,
                gas_station="Ampol Foodary (On-Route)",
                grocery_store="Woolworths Town Hall Express",
                wine_shop="BWS George St Wine Express",
                route_polyline="encoded_polyline_fastest_data_placeholder",
            )

        return ToolErrorResponse(
            error_code="UNRECOGNISED_WAYPOINTS",
            message=f"None of the supplied waypoints matched supported Sydney stops: {waypoints}.",
            recovery_hint=(
                "Choose waypoints from the Sydney catalog returned by get_fuel_stations, "
                "search_grocery_inventory, or search_wine_catalog."
            ),
            valid_examples=[
                "Ampol Foodary (On-Route)",
                "Woolworths Town Hall Express",
                "Coles World Square (Discount)",
                "Harris Farm Markets (Premium Organic)",
            ],
        )

    def get_fuel_stations(
        self,
        fuel_type: str = "regular",
    ) -> list[FuelStationQuote] | ToolErrorResponse:
        """Return fuel station quotes for a validated fuel grade."""
        try:
            validated = FuelStationQueryInput.model_validate(
                {"fuel_type": fuel_type.lower().strip()}
            )
        except ValidationError:
            return ToolErrorResponse(
                error_code="INVALID_FUEL_TYPE",
                message=f"Unsupported fuel_type '{fuel_type}'.",
                recovery_hint=(
                    "Retry get_fuel_stations with fuel_type set to 'regular' or 'premium'."
                ),
                valid_examples=["regular", "premium"],
            )
        fuel_literal = validated.fuel_type
        return [
            FuelStationQuote(
                id=str(station["id"]),
                name=str(station["name"]),
                address=str(station["address"]),
                coords=str(station["coords"]),
                rating=float(station["rating"]),
                price_per_gallon=float(station["prices"][fuel_literal]),
                fuel_type=fuel_literal,
            )
            for station in self._data["fuel_stations"]
        ]

    def search_grocery_inventory(
        self,
        ingredients: list[str],
    ) -> list[GroceryStoreMatch] | ToolErrorResponse:
        """Search all synthetic supermarkets for the requested ingredient list."""
        try:
            validated = GrocerySearchInput.model_validate(
                {"ingredients": [item.lower().strip() for item in ingredients if item.strip()]}
            )
        except ValidationError:
            return ToolErrorResponse(
                error_code="EMPTY_INGREDIENTS_LIST",
                message="The ingredients list cannot be empty.",
                recovery_hint="Provide one or more grocery ingredient names from Chef Agent.",
                valid_examples=["chicken", "basmati rice", "pizza dough", "sushi rice"],
            )
        cleaned = validated.ingredients

        results: list[GroceryStoreMatch] = []
        any_match_across_stores = False

        for store in self._data["groceries"]:
            matched_items: dict[str, MatchedGroceryItem] = {}
            total_cost = 0.0
            all_in_stock = True
            inventory: dict[str, dict[str, Any]] = store["inventory"]

            for ingredient in cleaned:
                found = False
                for inv_key, inv_item in inventory.items():
                    if inv_key in ingredient or ingredient in inv_key:
                        matched_items[inv_key] = MatchedGroceryItem(
                            price=float(inv_item["price"]),
                            brand=str(inv_item["brand"]),
                            in_stock=bool(inv_item["in_stock"]),
                        )
                        total_cost += float(inv_item["price"])
                        found = True
                        any_match_across_stores = True
                        break
                if not found:
                    all_in_stock = False

            results.append(
                GroceryStoreMatch(
                    store_id=str(store["id"]),
                    store_name=str(store["name"]),
                    address=str(store["address"]),
                    coords=str(store["coords"]),
                    rating=float(store["rating"]),
                    matched_items=matched_items,
                    total_items_matched=len(matched_items),
                    estimated_total_cost=round(total_cost, 2),
                    all_ingredients_available=all_in_stock,
                )
            )

        if not any_match_across_stores:
            sample_keys = sorted(self._data["groceries"][0]["inventory"].keys())[:6]
            return ToolErrorResponse(
                error_code="NO_GROCERY_MATCHES",
                message=f"No catalog ingredients matched {cleaned}.",
                recovery_hint="Map recipe items to standard catalog ingredient terms and retry.",
                valid_examples=sample_keys,
            )

        return results

    def search_wine_catalog(
        self,
        varietals: list[str],
    ) -> list[WineShopMatch] | ToolErrorResponse:
        """Search all synthetic Sydney wine shops for matching varietals."""
        try:
            validated = WineSearchInput.model_validate(
                {"varietals": [item.lower().strip() for item in varietals if item.strip()]}
            )
        except ValidationError:
            return ToolErrorResponse(
                error_code="EMPTY_VARIETALS_LIST",
                message="The varietals list cannot be empty.",
                recovery_hint="Provide one or more wine varietal names from Wine Agent.",
                valid_examples=[
                    "syrah",
                    "grenache",
                    "sangiovese",
                    "chianti",
                    "pinot noir",
                    "chardonnay",
                ],
            )
        cleaned = validated.varietals

        results: list[WineShopMatch] = []
        any_bottle_found = False

        for shop in self._data["wine_shops"]:
            matched_bottles: list[MatchedWineBottle] = []
            inventory: dict[str, dict[str, Any]] = shop["inventory"]

            for varietal in cleaned:
                for inv_key, inv_item in inventory.items():
                    if inv_key in varietal or varietal in inv_key:
                        matched_bottles.append(
                            MatchedWineBottle(
                                varietal=inv_key,
                                name=str(inv_item["name"]),
                                price=float(inv_item["price"]),
                                in_stock=bool(inv_item["in_stock"]),
                            )
                        )
                        any_bottle_found = True

            lowest = min((b.price for b in matched_bottles), default=0.0)
            results.append(
                WineShopMatch(
                    shop_id=str(shop["id"]),
                    shop_name=str(shop["name"]),
                    address=str(shop["address"]),
                    coords=str(shop["coords"]),
                    rating=float(shop["rating"]),
                    matched_bottles=matched_bottles,
                    lowest_price=lowest,
                )
            )

        if not any_bottle_found:
            sample_varietals = sorted(self._data["wine_shops"][0]["inventory"].keys())
            return ToolErrorResponse(
                error_code="NO_WINE_MATCHES",
                message=f"No wine bottles matched varietals {cleaned}.",
                recovery_hint="Select supported varietals from valid_examples and retry.",
                valid_examples=sample_varietals,
            )

        return results

    def build_instore_navigation(
        self,
        store_name: str,
        ingredients: list[str],
    ) -> str | ToolErrorResponse:
        """Generate an aisle-sorted in-store shopping path for a Sydney supermarket."""
        cleaned_store = store_name.strip()
        cleaned_items = [item.strip() for item in ingredients if item.strip()]
        try:
            validated = InstoreNavigationInput.model_validate(
                {"store_name": cleaned_store, "ingredients": cleaned_items}
            )
        except ValidationError:
            if not cleaned_store:
                return ToolErrorResponse(
                    error_code="MISSING_STORE_NAME",
                    message="store_name must be provided for in-store navigation.",
                    recovery_hint="Pass a supermarket name such as 'Woolworths Town Hall Express'.",
                    valid_examples=[
                        "Woolworths Town Hall Express",
                        "Coles World Square (Discount)",
                        "Harris Farm Markets (Premium Organic)",
                    ],
                )
            return ToolErrorResponse(
                error_code="EMPTY_INGREDIENTS_LIST",
                message="At least one ingredient is required to plan an in-store path.",
                recovery_hint="Provide the list of recipe ingredients to collect inside the store.",
                valid_examples=["chicken", "basmati rice", "pizza dough", "salmon fillet"],
            )
        cleaned_store = validated.store_name
        cleaned_items = validated.ingredients

        categorised: list[tuple[int, str, str]] = []
        for item in cleaned_items:
            item_lower = item.lower()
            matched_aisle: tuple[str, int] | None = None
            for key, mapping in self._AISLE_MAP.items():
                if key in item_lower or item_lower in key:
                    matched_aisle = mapping
                    break
            aisle, order = matched_aisle or ("Aisle 3 (General Grocery)", 2)
            categorised.append((order, aisle, item.capitalize()))

        categorised.sort(key=lambda entry: (entry[0], entry[1]))

        route_steps: list[str] = []
        prev_aisle: str | None = None
        for _, aisle, label in categorised:
            if aisle != prev_aisle:
                route_steps.append(f"-> {aisle}: Pick up {label}")
                prev_aisle = aisle
            else:
                route_steps[-1] += f", {label}"

        route_str = "\n".join(route_steps)
        est_minutes = max(2.0, len(categorised) * 1.2)
        return (
            f"⚡ **[Nano Banana] Optimised In-Store Navigation** at *{cleaned_store}*\n\n"
            "Follow this aisle-ordered path to minimise backtracking:\n\n"
            f"{route_str}\n\n"
            "-> **Checkout & Exit**\n\n"
            f"⏱️ *Estimated Shopping Time: {est_minutes:.1f} minutes.*"
        )


DEFAULT_CATALOG: SyntheticCatalogRepository = SyntheticCatalogRepository()
