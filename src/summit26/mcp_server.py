"""Unified FastMCP tools server exposing all six Summit26 Sydney domain tools."""

from __future__ import annotations

import json
import os
from typing import Any

from mcp.server.mcpserver import MCPServer
from pydantic import ValidationError

from summit26.catalog import DEFAULT_CATALOG, SyntheticCatalogRepository
from summit26.config import DEFAULT_CONFIG, SummitConfig
from summit26.observability import ObservabilityConfigurer
from summit26.pii import DEFAULT_REDACTOR, PiiRedactor
from summit26.schemas import PlaceDetailsQueryInput, ToolErrorResponse


class SummitMcpToolbox:
    """Object-oriented MCP tool implementations with strict schemas, guided errors, and tracing."""

    def __init__(
        self,
        *,
        catalog: SyntheticCatalogRepository | None = None,
        config: SummitConfig | None = None,
        redactor: PiiRedactor | None = None,
    ) -> None:
        self._catalog = catalog or DEFAULT_CATALOG
        self._config = config or DEFAULT_CONFIG
        self._redactor = redactor or DEFAULT_REDACTOR
        self._tracer = ObservabilityConfigurer.configure_tracing("summit26-mcp-server")
        self._logger = ObservabilityConfigurer.configure_structured_logging("summit26.mcp")

    def calculate_routes(
        self,
        origin: str,
        destination: str,
        waypoints: list[str],
    ) -> str:
        """Calculate Sydney corridor travel time, distance, and route profile for waypoints.

        Args:
            origin: Start coordinates (for example '-33.8760,151.2009') or Sydney landmark name.
            destination: End coordinates (for example '-33.9764,151.0811') or suburb name.
            waypoints: Non-empty list of intermediate fuel, grocery, or wine stop names.

        Returns:
            JSON string conforming to ``RouteMetricsOutput`` on success, or
            ``ToolErrorResponse`` with ``error_code``, ``recovery_hint``, and ``valid_examples``
            when endpoints are blank or waypoints do not match the Sydney catalog.
        """
        with self._tracer.start_as_current_span("mcp.tool.calculate_routes") as span:
            span.set_attribute("mcp.waypoint_count", len(waypoints))
            result = self._catalog.calculate_route_metrics(origin, destination, waypoints)
            if isinstance(result, ToolErrorResponse):
                span.set_attribute("mcp.status", "error")
                return result.model_dump_json(indent=2)
            span.set_attribute("mcp.profile", result.profile)
            return result.model_dump_json(indent=2)

    def get_fuel_stations(self, fuel_type: str = "regular") -> str:
        """Retrieve Sydney corridor fuel stations with prices, ratings, and coordinates.

        Args:
            fuel_type: Requested fuel grade; must be strictly ``"regular"`` or ``"premium"``.

        Returns:
            JSON array of ``FuelStationQuote`` objects on success, or ``ToolErrorResponse``
            with valid fuel grades if ``fuel_type`` is unsupported.
        """
        with self._tracer.start_as_current_span("mcp.tool.get_fuel_stations") as span:
            span.set_attribute("mcp.fuel_type", fuel_type)
            result = self._catalog.get_fuel_stations(fuel_type)
            if isinstance(result, ToolErrorResponse):
                span.set_attribute("mcp.status", "error")
                return result.model_dump_json(indent=2)
            return json.dumps([item.model_dump(mode="json") for item in result], indent=2)

    def search_grocery_inventory(self, ingredients: list[str]) -> str:
        """Search Sydney supermarkets for ingredient stock, brands, and basket cost.

        Args:
            ingredients: Non-empty list of grocery ingredient names (for example
                ``["chicken", "basmati rice", "yogurt", "ghee", "biryani spices"]``).

        Returns:
            JSON array of ``GroceryStoreMatch`` objects across Harris Farm Markets,
            Woolworths Town Hall Express, and Coles World Square, or ``ToolErrorResponse``
            when the list is empty or no items match the catalog.
        """
        with self._tracer.start_as_current_span("mcp.tool.search_grocery_inventory") as span:
            span.set_attribute("mcp.ingredient_count", len(ingredients))
            result = self._catalog.search_grocery_inventory(ingredients)
            if isinstance(result, ToolErrorResponse):
                span.set_attribute("mcp.status", "error")
                return result.model_dump_json(indent=2)
            return json.dumps([item.model_dump(mode="json") for item in result], indent=2)

    def search_wine_catalog(self, varietals: list[str]) -> str:
        """Search Sydney bottle shops for paired wine varietals and lowest bottle prices.

        Args:
            varietals: Non-empty list of wine varietals (for example ``["syrah", "grenache"]``,
                ``["sangiovese", "chianti"]``, or ``["pinot noir", "chardonnay"]``).

        Returns:
            JSON array of ``WineShopMatch`` objects across Vintage Cellars, BWS George St,
            and Dan Murphy's Double Bay, or ``ToolErrorResponse`` when unmatched.
        """
        with self._tracer.start_as_current_span("mcp.tool.search_wine_catalog") as span:
            span.set_attribute("mcp.varietal_count", len(varietals))
            result = self._catalog.search_wine_catalog(varietals)
            if isinstance(result, ToolErrorResponse):
                span.set_attribute("mcp.status", "error")
                return result.model_dump_json(indent=2)
            return json.dumps([item.model_dump(mode="json") for item in result], indent=2)

    async def get_place_details_and_reviews(
        self,
        place_name: str,
        coordinates: str,
    ) -> str:
        """Fetch store highlights, reviews, and hours via Vertex AI Search Grounding.

        Args:
            place_name: Human-readable store or fuel station name (for example
                ``"Woolworths Town Hall Express"``).
            coordinates: Latitude,longitude pair (for example ``"-33.8736,151.2069"``).

        Returns:
            Concise grounded paragraph for chat display, or a ``ToolErrorResponse`` JSON payload
            when inputs are empty or Vertex AI credentials/project configuration are unavailable.
        """
        with self._tracer.start_as_current_span("mcp.tool.get_place_details_and_reviews") as span:
            try:
                validated = PlaceDetailsQueryInput.model_validate(
                    {
                        "place_name": place_name.strip(),
                        "coordinates": coordinates.strip(),
                    }
                )
            except ValidationError:
                return ToolErrorResponse(
                    error_code="INVALID_PLACE_QUERY",
                    message="Both place_name and coordinates are required.",
                    recovery_hint="Provide a store name and its lat,lng coordinate string.",
                    valid_examples=["Woolworths Town Hall Express", "-33.8736,151.2069"],
                ).model_dump_json(indent=2)
            clean_name = validated.place_name
            clean_coords = validated.coordinates

            try:
                project_id = SummitConfig.validate_live_project_id(
                    os.getenv("GOOGLE_CLOUD_PROJECT")
                )
            except ValueError as exc:
                return ToolErrorResponse(
                    error_code="MISSING_PROJECT_CONFIG",
                    message=str(exc),
                    recovery_hint=(
                        "Set GOOGLE_CLOUD_PROJECT to a valid Google Cloud project ID and "
                        "authenticate via Application Default Credentials before calling live "
                        "Google Search Grounding."
                    ),
                    valid_examples=["export GOOGLE_CLOUD_PROJECT=<project-id>"],
                ).model_dump_json(indent=2)

            location = os.getenv("GOOGLE_CLOUD_LOCATION", "australia-southeast1")
            candidate_models = self._build_place_grounding_models()

            try:
                from google import genai
                from google.genai import types

                client = genai.Client(vertexai=True, project=project_id, location=location)
                prompt = (
                    f"Provide a concise, factual review summary for '{clean_name}' at "
                    f"coordinates '{clean_coords}'. Mention typical opening hours, customer "
                    "highlights, and notable features using live web search results."
                )
                last_exc: Exception | None = None
                for idx, model_name in enumerate(candidate_models):
                    try:
                        response = client.models.generate_content(
                            model=model_name,
                            contents=prompt,
                            config=types.GenerateContentConfig(
                                tools=[types.Tool(google_search=types.GoogleSearch())]
                            ),
                        )
                        text = response.text or ""
                        span.set_attribute("mcp.status", "ok")
                        span.set_attribute("mcp.model", model_name)
                        return self._redactor.redact_text(text)
                    except Exception as exc:
                        last_exc = exc
                        has_fallback = idx + 1 < len(candidate_models)
                        if has_fallback and self._is_model_not_found_error(exc):
                            self._logger.info(
                                "Fast model unavailable in region; falling back to reasoning model",
                                extra={
                                    "event_type": "mcp_place_lookup_fallback",
                                    "failed_model": model_name,
                                    "fallback_model": candidate_models[idx + 1],
                                    "location": location,
                                },
                            )
                            continue
                        raise
                if last_exc is not None:
                    raise last_exc
            except Exception as exc:
                self._logger.warning(
                    "Live place review lookup failed",
                    extra={
                        "event_type": "mcp_place_lookup_error",
                        "error": self._redactor.redact_text(str(exc)),
                    },
                )
                return ToolErrorResponse(
                    error_code="LIVE_GROUNDING_UNAVAILABLE",
                    message=f"Unable to fetch live details for '{clean_name}'.",
                    recovery_hint=(
                        "Verify ADC authentication and Vertex AI API access, or present the "
                        "synthetic catalog rating and address instead."
                    ),
                    valid_examples=["gcloud auth application-default login"],
                ).model_dump_json(indent=2)
            return ToolErrorResponse(
                error_code="LIVE_GROUNDING_UNAVAILABLE",
                message=f"Unable to fetch live details for '{clean_name}'.",
                recovery_hint="Verify Vertex AI model configuration and retry.",
                valid_examples=["export SUMMIT26_FAST_MODEL=gemini-2.5-flash"],
            ).model_dump_json(indent=2)

    def _build_place_grounding_models(self) -> list[str]:
        """Return ordered, deduplicated Gemini models for regional place grounding."""
        ordered = [self._config.fast_model_name, self._config.reasoning_model_name]
        return list(dict.fromkeys(model for model in ordered if model.strip()))

    @staticmethod
    def _is_model_not_found_error(exc: Exception) -> bool:
        """Detect regional HTTP 404 model unavailability errors eligible for fallback."""
        detail = str(exc).upper()
        return "404" in detail and "NOT_FOUND" in detail

    async def generate_instore_navigation(
        self,
        store_name: str,
        ingredients: list[str],
    ) -> str:
        """Generate an aisle-ordered in-store shopping route simulating on-device Nano optimisation.

        Args:
            store_name: Target supermarket name (for example ``"Woolworths Town Hall Express"``).
            ingredients: Non-empty list of ingredients to pick up in-store.

        Returns:
            Formatted aisle-by-aisle navigation sequence string, or ``ToolErrorResponse`` JSON
            when ``store_name`` or ``ingredients`` is empty.
        """
        with self._tracer.start_as_current_span("mcp.tool.generate_instore_navigation") as span:
            span.set_attribute("mcp.ingredient_count", len(ingredients))
            result = self._catalog.build_instore_navigation(store_name, ingredients)
            if isinstance(result, ToolErrorResponse):
                span.set_attribute("mcp.status", "error")
                return result.model_dump_json(indent=2)
            return result

    def register_on(self, server: MCPServer) -> MCPServer:
        """Register all six Summit26 tools on an MCPServer instance."""
        tools: tuple[Any, ...] = (
            self.calculate_routes,
            self.get_fuel_stations,
            self.search_grocery_inventory,
            self.search_wine_catalog,
            self.get_place_details_and_reviews,
            self.generate_instore_navigation,
        )
        for tool_fn in tools:
            server.add_tool(tool_fn)
        return server


class SummitMcpServerRunner:
    """Factory and CLI entrypoint for the Summit26 MCPServer stdio server."""

    @staticmethod
    def build_server(toolbox: SummitMcpToolbox | None = None) -> MCPServer:
        """Build an MCPServer populated with all Summit26 domain tools."""
        active_toolbox = toolbox or SummitMcpToolbox()
        server = MCPServer("Summit26 Route & Shopping MCP Server")
        return active_toolbox.register_on(server)

    @classmethod
    def run(cls) -> None:
        """Start the MCP server over stdio."""
        cls.build_server().run()


DEFAULT_MCP_TOOLBOX: SummitMcpToolbox = SummitMcpToolbox()
mcp: MCPServer = SummitMcpServerRunner.build_server(DEFAULT_MCP_TOOLBOX)

if __name__ == "__main__":
    SummitMcpServerRunner.run()
