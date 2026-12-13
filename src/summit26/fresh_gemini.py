"""Event-loop-safe Gemini model wrappers preserving Vertex AI Agent Engine parity."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator
from typing import Any, ClassVar

import httpx
from google.adk.models import Gemini
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.utils.variant_utils import GoogleLLMVariant
from google.genai import Client, types

from summit26.catalog import DEFAULT_CATALOG
from summit26.schemas import ToolErrorResponse


class FreshGemini(Gemini):
    """Gemini subclass caching API clients per asyncio event loop.

    Prevents stale closed-loop errors when Vertex AI Agent Engine spawns a new
    asyncio event loop per request while reusing one client within each loop,
    and retries transient empty ``MALFORMED_RESPONSE`` turns without polluting
    session history.
    """

    MAX_MALFORMED_RETRIES: ClassVar[int] = 2
    MALFORMED_RETRY_BACKOFF_SECONDS: ClassVar[float] = 0.5

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._loop_clients: dict[asyncio.AbstractEventLoop, Client] = {}
        self._loop_live_clients: dict[asyncio.AbstractEventLoop, Client] = {}

    def _create_api_client(self) -> Client:
        base_url, api_version = self._base_url_and_api_version
        http_opts: dict[str, Any] = {
            "headers": self._tracking_headers(),
            "retry_options": self.retry_options,
            "base_url": base_url,
            "httpx_async_client": httpx.AsyncClient(),
        }
        if api_version:
            http_opts["api_version"] = api_version
        client_kwargs: dict[str, Any] = {
            "http_options": types.HttpOptions(**http_opts),
        }
        if self.model.startswith("projects/"):
            client_kwargs["vertexai"] = True
        return Client(**client_kwargs)

    def _create_live_api_client(self) -> Client:
        base_url, _ = self._base_url_and_api_version
        client_kwargs: dict[str, Any] = {
            "http_options": types.HttpOptions(
                headers=self._tracking_headers(),
                api_version=self._live_api_version,
                base_url=base_url,
            ),
        }
        if self.model.startswith("projects/"):
            client_kwargs["vertexai"] = True
        return Client(**client_kwargs)

    @property
    def api_client(self) -> Client:
        """Return a Client bound to the currently running event loop."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return self._create_api_client()

        if loop not in self._loop_clients:
            self._loop_clients[loop] = self._create_api_client()
        return self._loop_clients[loop]

    @property
    def _live_api_client(self) -> Client:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return self._create_live_api_client()

        if loop not in self._loop_live_clients:
            self._loop_live_clients[loop] = self._create_live_api_client()
        return self._loop_live_clients[loop]

    @property
    def _api_backend(self) -> GoogleLLMVariant:
        return (
            GoogleLLMVariant.VERTEX_AI if self.api_client.vertexai else GoogleLLMVariant.GEMINI_API
        )

    @staticmethod
    def _has_actionable_parts(response: LlmResponse) -> bool:
        """Return True when response carries visible text, tool calls, or inline data."""
        if response.content is None or not response.content.parts:
            return False
        return any(
            (
                (bool(part.text) and not bool(getattr(part, "thought", False)))
                or part.function_call is not None
                or part.function_response is not None
                or part.inline_data is not None
            )
            for part in response.content.parts
        )

    @classmethod
    def _is_transient_malformed_response(cls, response: LlmResponse) -> bool:
        """Detect empty malformed turns eligible for retry while preserving safety blocks."""
        if cls._has_actionable_parts(response):
            return False
        finish_str = str(getattr(response, "finish_reason", None) or "").upper()
        error_str = str(getattr(response, "error_code", None) or "").upper()
        blocked_reasons = ("SAFETY", "RECITATION", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII")
        if any(reason in finish_str or reason in error_str for reason in blocked_reasons):
            return False
        return (
            "MALFORMED" in finish_str
            or "MALFORMED" in error_str
            or (
                finish_str in {"", "FINISH_REASON_UNSPECIFIED", "OTHER"}
                and error_str in {"", "MALFORMED_RESPONSE", "MALFORMED_FUNCTION_CALL"}
            )
        )

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        """Generate content while retrying transient empty/MALFORMED_RESPONSE turns."""
        if stream:
            async for response in super().generate_content_async(llm_request, stream=True):
                yield response
            return

        last_responses: list[LlmResponse] = []
        for attempt in range(self.MAX_MALFORMED_RETRIES + 1):
            collected: list[LlmResponse] = []
            async for response in super().generate_content_async(llm_request, stream=False):
                collected.append(response)
            last_responses = collected

            is_retryable = (
                len(collected) == 1
                and self._is_transient_malformed_response(collected[0])
                and attempt < self.MAX_MALFORMED_RETRIES
            )
            if is_retryable:
                await asyncio.sleep(self.MALFORMED_RETRY_BACKOFF_SECONDS * (attempt + 1))
                continue

            for response in collected:
                yield response
            return

        for response in last_responses:
            yield response


class FastSubagentModel(FreshGemini):
    """Optional deterministic sub-agent responder for sub-millisecond demo traces.

    Preserves full Summit26 Biryani, Pizza, and Sushi demo parity when
    ``SUMMIT26_FAST_SUBAGENT_MOCK=true`` is enabled.
    """

    def _extract_prompt_text(self, llm_request: LlmRequest) -> str:
        parts_text: list[str] = []
        for content in llm_request.contents or []:
            for part in content.parts or []:
                if part.text:
                    parts_text.append(part.text)
        return " ".join(parts_text).lower()

    def _build_mock_payload(self, instruction_lower: str, prompt_lower: str) -> str | None:
        dish = DEFAULT_CATALOG.resolve_dish_profile(prompt_lower)

        if "culinary expert" in instruction_lower:
            payload = {
                "recipe_name": dish.recipe_name,
                "summary": dish.summary,
                "ingredients": list(dish.ingredients),
            }
            return json.dumps(payload, indent=2)

        if "sommelier" in instruction_lower:
            payload_wine = {
                "rationale": dish.wine_rationale,
                "wine_pairings": list(dish.wine_pairings),
            }
            return json.dumps(payload_wine, indent=2)

        if "fuel optimization" in instruction_lower or "fuel optimisation" in instruction_lower:
            stations = DEFAULT_CATALOG.get_fuel_stations("regular")
            if isinstance(stations, ToolErrorResponse):
                return stations.model_dump_json(indent=2)
            payload_fuel = {
                "optimal_stations": [
                    {
                        "id": s.id,
                        "name": s.name,
                        "price_per_gallon": s.price_per_gallon,
                        "rating": s.rating,
                        "coords": s.coords,
                    }
                    for s in stations
                ]
            }
            return json.dumps(payload_fuel, indent=2)

        if "shopping agent" in instruction_lower or "supermarket" in instruction_lower:
            groceries = DEFAULT_CATALOG.search_grocery_inventory(list(dish.ingredients))
            if isinstance(groceries, ToolErrorResponse):
                return groceries.model_dump_json(indent=2)
            wines = DEFAULT_CATALOG.search_wine_catalog(list(dish.wine_pairings))
            if isinstance(wines, ToolErrorResponse):
                return wines.model_dump_json(indent=2)
            payload_shop = {
                "grocery_matches": [
                    {
                        "store_id": g.store_id,
                        "store_name": g.store_name,
                        "estimated_total_cost": g.estimated_total_cost,
                        "coords": g.coords,
                        "rating": g.rating,
                    }
                    for g in groceries
                ],
                "wine_matches": [
                    {
                        "shop_id": w.shop_id,
                        "shop_name": w.shop_name,
                        "lowest_price": w.lowest_price,
                        "coords": w.coords,
                        "rating": w.rating,
                    }
                    for w in wines
                ],
            }
            return json.dumps(payload_shop, indent=2)

        return None

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        """Serve deterministic sub-agent JSON or fall back to live Gemini."""
        sys_inst = str(llm_request.config.system_instruction or "").lower()
        prompt_text = self._extract_prompt_text(llm_request)
        mock_json = self._build_mock_payload(sys_inst, prompt_text)

        if mock_json is None:
            async for res in super().generate_content_async(llm_request, stream):
                yield res
            return

        response_obj = types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    content=types.Content(
                        role="model",
                        parts=[types.Part(text=mock_json)],
                    ),
                    finish_reason=types.FinishReason.STOP,
                )
            ]
        )
        yield LlmResponse.create(response_obj)
