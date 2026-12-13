"""A2UI payload builder and ADK after_model_callback with full Summit26 UI parity."""

from __future__ import annotations

import json
import re
from typing import Any

from google.adk.agents.callback_context import CallbackContext
from google.adk.models.llm_response import LlmResponse
from google.genai import types

from summit26.secrets import DEFAULT_SECRET_RESOLVER, SecretResolver


class A2uiPayloadBuilder:
    """Builds A2UI beginRendering and surfaceUpdate payloads matching the Summit26 web UI."""

    SURFACE_ID: str = "route-optimizer-dashboard"

    def __init__(self, secret_resolver: SecretResolver | None = None) -> None:
        self._secrets = secret_resolver or DEFAULT_SECRET_RESOLVER

    def wrap_a2ui_part(self, a2ui_message: dict[str, Any]) -> types.Part:
        """Wrap one A2UI JSON message in an inline Part for ADK Web and proxy streaming."""
        datapart_json = json.dumps(
            {
                "kind": "data",
                "metadata": {"mimeType": "application/json+a2ui"},
                "data": a2ui_message,
            }
        )
        blob_data = b"<a2a_datapart_json>" + datapart_json.encode("utf-8") + b"</a2a_datapart_json>"
        return types.Part(
            inline_data=types.Blob(
                data=blob_data,
                mime_type="text/plain",
            )
        )

    def generate_text_fallback(self, routes: list[dict[str, Any]]) -> str:
        """Render a concise plain-text summary of all optimised route options."""
        lines = ["🚗 Sydney Multi-Agent Route Optimizer\n"]
        for route in routes:
            stops_str = ", ".join(str(s) for s in route.get("stops", []))
            lines.append(f"**{route.get('name')}**")
            lines.append(
                f"Time: {route.get('time_min')} min | "
                f"Distance: {route.get('distance_km')} km | "
                f"Total Cost: ${route.get('cost')}"
            )
            lines.append(f"Stops: {stops_str}\n")
        return "\n".join(lines)

    def build_a2ui_payload(self, payload_data: dict[str, Any]) -> list[dict[str, Any]]:
        """Construct the A2UI component tree with RecipeIngredientsCard and GoogleMapsOverlay."""
        routes: list[dict[str, Any]] = list(payload_data.get("optimized_routes", []))
        recipe_title = str(payload_data.get("recipe_title", "Gourmet Ingredients"))
        ingredients = list(payload_data.get("ingredients", []))
        wine_pairings = list(payload_data.get("wine_pairings", []))
        api_key = self._secrets.resolve_maps_api_key()

        children = ["header-title", "recipe-details", "maps-view"]
        children.extend(f"card-{route.get('id')}" for route in routes)

        components: list[dict[str, Any]] = [
            {
                "id": "main-container",
                "type": "Container",
                "properties": {"layout": "vertical", "padding": "16px", "gap": "12px"},
                "children": children,
            },
            {
                "id": "header-title",
                "type": "Text",
                "properties": {
                    "text": "🚗 Sydney Multi-Agent Route Optimizer",
                    "variant": "h1",
                },
            },
            {
                "id": "recipe-details",
                "type": "CustomComponent",
                "properties": {
                    "componentName": "RecipeIngredientsCard",
                    "data": {
                        "recipe_title": recipe_title,
                        "ingredients": ingredients,
                        "wine_pairings": wine_pairings,
                    },
                },
            },
            {
                "id": "maps-view",
                "type": "CustomComponent",
                "properties": {
                    "componentName": "GoogleMapsOverlay",
                    "data": {
                        "routes": [
                            {
                                "id": route.get("id"),
                                "name": route.get("name"),
                                "color": self._route_colour(str(route.get("id", ""))),
                                "waypoints": route.get("waypoints", []),
                            }
                            for route in routes
                        ],
                        "apiKey": api_key,
                    },
                },
            },
        ]

        for route in routes:
            stops_str = ", ".join(str(s) for s in route.get("stops", []))
            components.append(
                {
                    "id": f"card-{route.get('id')}",
                    "type": "Card",
                    "properties": {
                        "title": route.get("name"),
                        "subtitle": (
                            f"Time: {route.get('time_min')} min | "
                            f"Cost: ${route.get('cost')} | "
                            f"Stops: {stops_str}"
                        ),
                    },
                }
            )

        return [
            {
                "beginRendering": {
                    "surfaceId": self.SURFACE_ID,
                    "root": "main-container",
                }
            },
            {
                "surfaceUpdate": {
                    "surfaceId": self.SURFACE_ID,
                    "components": components,
                }
            },
        ]

    @staticmethod
    def _route_colour(route_id: str) -> str:
        if route_id == "fastest":
            return "#00E5FF"
        if route_id == "cheapest":
            return "#00E676"
        return "#E040FB"


class A2uiResponseCallback:
    """Parses orchestrator JSON output into A2UI data parts plus plain-text fallback."""

    _TAG_RE: re.Pattern[str] = re.compile(
        r"<(?:a2ui-json|a2a_datapart_json|a2ui)>(.*?)</(?:a2ui-json|a2a_datapart_json|a2ui)>",
        re.DOTALL,
    )
    _FENCE_RE: re.Pattern[str] = re.compile(r"```json\s*(.*?)\s*```", re.DOTALL)

    def __init__(self, builder: A2uiPayloadBuilder | None = None) -> None:
        self._builder = builder or A2uiPayloadBuilder()

    def parse_orchestrator_output(self, text: str) -> dict[str, Any] | None:
        """Extract the structured orchestrator dictionary from raw, tagged, or fenced text."""
        cleaned = self._TAG_RE.sub(r"\1", text.strip()).strip()
        cleaned = re.sub(r"</?a2ui-json>", "", cleaned).strip()

        fence_match = self._FENCE_RE.search(cleaned)
        json_str = (fence_match.group(1) if fence_match else cleaned).strip()
        json_str = json_str.replace('\\"', '"')

        for candidate in (json_str, json_str.replace("'", '"')):
            try:
                parsed = json.loads(candidate)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict):
                return parsed
        return None

    def parse_routes(self, text: str) -> list[dict[str, Any]]:
        """Extract the list of optimised routes from orchestrator model output."""
        data = self.parse_orchestrator_output(text)
        if data is None:
            return []
        routes = data.get("optimized_routes")
        if isinstance(routes, list):
            return [r for r in routes if isinstance(r, dict)]
        return []

    def handle_model_response(
        self,
        callback_context: CallbackContext,
        llm_response: LlmResponse,
    ) -> LlmResponse | None:
        """ADK after_model_callback converting route JSON into A2UI parts and text fallback."""
        del callback_context
        if not llm_response.content or not llm_response.content.parts:
            return None

        payload_data: dict[str, Any] | None = None
        for part in llm_response.content.parts:
            if not part.text:
                continue
            candidate = self.parse_orchestrator_output(part.text)
            if not candidate:
                continue
            if "generate_instore_navigation_response" in candidate:
                nav_payload = candidate["generate_instore_navigation_response"]
                nav_text = (
                    str(nav_payload.get("result", "")) if isinstance(nav_payload, dict) else ""
                )
                return LlmResponse(
                    content=types.Content(role="model", parts=[types.Part(text=nav_text)]),
                    custom_metadata={"a2a:response": "true"},
                )
            if candidate.get("optimized_routes"):
                payload_data = candidate
                break

        if not payload_data or not isinstance(payload_data.get("optimized_routes"), list):
            return None

        routes_data: list[dict[str, Any]] = payload_data["optimized_routes"]
        fallback_text = self._builder.generate_text_fallback(routes_data)
        a2ui_messages = self._builder.build_a2ui_payload(payload_data)

        new_parts: list[types.Part] = [types.Part(text=fallback_text)]
        new_parts.extend(self._builder.wrap_a2ui_part(msg) for msg in a2ui_messages)

        return LlmResponse(
            content=types.Content(role="model", parts=new_parts),
            custom_metadata={"a2a:response": "true"},
        )


DEFAULT_A2UI_BUILDER: A2uiPayloadBuilder = A2uiPayloadBuilder()
DEFAULT_A2UI_CALLBACK: A2uiResponseCallback = A2uiResponseCallback(DEFAULT_A2UI_BUILDER)
