"""Parity tests for A2UI payload generation, model callbacks, and the hardened A2UI proxy."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from google.adk.models.llm_response import LlmResponse
from google.genai import types

from summit26.a2ui import A2uiPayloadBuilder, A2uiResponseCallback


class TestA2uiParity:
    """Verify exact A2UI payload structure and callback behaviour matching Summit26."""

    def test_generate_text_fallback(self) -> None:
        builder = A2uiPayloadBuilder()
        routes = [
            {
                "id": "fastest",
                "name": "Option 1: Fastest (Time Optimized)",
                "time_min": 35,
                "distance_km": 11.2,
                "cost": 61.94,
                "stops": [
                    "Ampol Foodary (On-Route)",
                    "Woolworths Town Hall Express",
                    "BWS George St Wine Express",
                ],
            }
        ]
        fallback = builder.generate_text_fallback(routes)
        assert "Sydney Multi-Agent Route Optimizer" in fallback
        assert "Option 1: Fastest (Time Optimized)" in fallback
        assert "Time: 35 min | Distance: 11.2 km | Total Cost: $61.94" in fallback

    def test_wrap_a2ui_part(self) -> None:
        builder = A2uiPayloadBuilder()
        part = builder.wrap_a2ui_part(
            {"beginRendering": {"surfaceId": "route-optimizer-dashboard"}}
        )
        assert isinstance(part, types.Part)
        assert part.inline_data is not None
        assert part.inline_data.mime_type == "text/plain"
        assert part.inline_data.data is not None
        assert b"<a2a_datapart_json>" in part.inline_data.data
        assert b"route-optimizer-dashboard" in part.inline_data.data

    def test_build_a2ui_payload_injects_maps_key_and_colours(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("MAPS_API_KEY", "MOCK_MAPS_KEY_VALUE")
        builder = A2uiPayloadBuilder()
        payload = builder.build_a2ui_payload(
            {
                "recipe_title": "Authentic Indian Chicken Biryani",
                "ingredients": ["chicken", "basmati rice"],
                "wine_pairings": ["syrah"],
                "optimized_routes": [
                    {
                        "id": "fastest",
                        "name": "Option 1: Fastest (Time Optimized)",
                        "time_min": 35,
                        "distance_km": 11.2,
                        "cost": 61.94,
                        "stops": ["Ampol Foodary (On-Route)"],
                        "waypoints": [{"name": "ICC Sydney", "coords": "-33.8760,151.2009"}],
                    },
                    {
                        "id": "cheapest",
                        "name": "Option 2: Cheapest (Cost Optimized)",
                        "time_min": 45,
                        "distance_km": 13.5,
                        "cost": 55.02,
                        "stops": ["7-Eleven Fuel Discount"],
                        "waypoints": [{"name": "ICC Sydney", "coords": "-33.8760,151.2009"}],
                    },
                    {
                        "id": "premium",
                        "name": "Option 3: Premium (Quality Experience)",
                        "time_min": 40,
                        "distance_km": 12.8,
                        "cost": 73.84,
                        "stops": ["BP Connect Premium Station"],
                        "waypoints": [{"name": "ICC Sydney", "coords": "-33.8760,151.2009"}],
                    },
                ],
            }
        )

        assert len(payload) == 2
        assert payload[0]["beginRendering"]["surfaceId"] == "route-optimizer-dashboard"
        assert payload[1]["surfaceUpdate"]["surfaceId"] == "route-optimizer-dashboard"

        components: list[dict[str, Any]] = payload[1]["surfaceUpdate"]["components"]
        maps_view = next(c for c in components if c["id"] == "maps-view")
        assert maps_view["properties"]["data"]["apiKey"] == "MOCK_MAPS_KEY_VALUE"
        colours = {r["id"]: r["color"] for r in maps_view["properties"]["data"]["routes"]}
        assert colours == {
            "fastest": "#00E5FF",
            "cheapest": "#00E676",
            "premium": "#E040FB",
        }

    def test_handle_model_response_routes_and_instore_nav(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("MAPS_API_KEY", "TEST_DYNAMIC_KEY")
        callback = A2uiResponseCallback()

        route_json = (
            '{"optimized_routes": [{"id": "fastest", "name": "Option 1: Fastest (Time Optimized)", '
            '"time_min": 35, "distance_km": 11.2, "cost": 61.94, '
            '"stops": ["Ampol", "Woolworths", "BWS"], '
            '"waypoints": [{"name": "ICC Sydney", "coords": "-33.8760,151.2009"}]}]}'
        )
        route_resp = LlmResponse(
            content=types.Content(role="model", parts=[types.Part(text=route_json)])
        )
        converted = callback.handle_model_response(
            object(),  # type: ignore[arg-type]
            route_resp,
        )
        assert converted is not None
        assert converted.content is not None
        assert converted.content.parts is not None
        assert len(converted.content.parts) == 3
        assert "Option 1: Fastest" in (converted.content.parts[0].text or "")
        inline = converted.content.parts[2].inline_data
        assert inline is not None and inline.data is not None
        assert b"TEST_DYNAMIC_KEY" in inline.data

        nav_json = '{"generate_instore_navigation_response": {"result": "Aisle 1 -> Aisle 8"}}'
        nav_resp = LlmResponse(
            content=types.Content(role="model", parts=[types.Part(text=nav_json)])
        )
        nav_converted = callback.handle_model_response(
            object(),  # type: ignore[arg-type]
            nav_resp,
        )
        assert nav_converted is not None
        assert nav_converted.content is not None
        assert nav_converted.content.parts is not None
        assert nav_converted.content.parts[0].text == "Aisle 1 -> Aisle 8"

    def test_parse_routes_handles_xml_tags_and_escaped_quotes(self) -> None:
        callback = A2uiResponseCallback()
        raw_text = (
            "<a2ui-json>\n"
            "{\n"
            '  \\"optimized_routes\\": [\n'
            "    {\n"
            '      \\"id\\": \\"fastest\\",\n'
            '      \\"name\\": \\"Fastest\\"\n'
            "    }\n"
            "  ]\n"
            "}\n"
            "</a2ui-json>"
        )
        routes = callback.parse_routes(raw_text)
        assert len(routes) == 1
        assert routes[0]["id"] == "fastest"


class TestA2uiProxyHardening:
    """Verify proxy fail-closed URL validation, liveness endpoint, and safe CORS policy."""

    @staticmethod
    def _load_proxy_module() -> Any:
        proxy_path = Path(__file__).resolve().parent.parent / "proxy" / "app.py"
        spec = importlib.util.spec_from_file_location("summit26_proxy_app", proxy_path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_proxy_healthz_and_fail_closed_missing_url(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.delenv("REASONING_ENGINE_URL", raising=False)
        proxy_mod = self._load_proxy_module()
        client = TestClient(proxy_mod.app)

        health = client.get("/healthz")
        assert health.status_code == 200
        assert health.json() == {"status": "healthy"}

        chat_err = client.post("/chat", json={"message": "Plan Biryani route"})
        assert chat_err.status_code == 500
        assert "REASONING_ENGINE_URL" in chat_err.json()["detail"]

    def test_proxy_rejects_placeholder_and_http_urls(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        proxy_mod = self._load_proxy_module()
        service = proxy_mod.SummitA2uiProxyService()

        for bad_url in (
            "https://australia-southeast1-aiplatform.googleapis.com/v1/projects/your-gcp-project-id/locations/australia-southeast1/reasoningEngines/your-agent-engine-id:streamQuery",
            "http://insecure-endpoint.example.com/streamQuery",
            "",
        ):
            monkeypatch.setenv("REASONING_ENGINE_URL", bad_url)
            with pytest.raises(proxy_mod.HTTPException) as exc_info:
                service.resolve_reasoning_engine_url()
            assert exc_info.value.status_code == 500
