# Architecture and Technical Reference: Summit26 ("The Butler")

This document provides the deep technical reference for the Summit26 multi-agent system built with the [Google Agent Development Kit (ADK)](https://google.github.io/adk-docs/). See [README.md](../README.md) for quick start and deployment commands.

## Scope Labels

- **Implemented Behaviour:** Every Python module, ADK workflow, Model Context Protocol (MCP) server tool, policy guardrail plugin, OpenTelemetry (OTel) tracing hook, Personally Identifiable Information (PII) redactor, Agent-to-User Interface (A2UI) callback, FastAPI dashboard, A2UI proxy, Terraform template, CI/CD workflow, golden evaluation suite, and unit test suite described in this document is implemented and verified in this repository.
- **Planned / Optional Cloud Extensions:** Live Google Cloud Trace export (`SUMMIT26_ENABLE_CLOUD_TRACE=true`), Google Cloud Sensitive Data Protection / Data Loss Prevention (DLP) API de-identification (`SUMMIT26_ENABLE_CLOUD_DLP=true`), Cloud SQL PostgreSQL session persistence (`SUMMIT26_SESSION_DB_URL=postgresql+asyncpg://...`), Vertex AI Agent Engine deployment, and Google Cloud Agent Registry registration are supported through runtime flags and Terraform templates when connected to an authenticated Google Cloud project.

## System Architecture

![Summit26 Multi-Agent Architecture](diagrams/summit26-architecture.png)

## Plain-Language ADK Concepts

- **Agent (`LlmAgent`):** A Large Language Model (LLM) worker given a specific role, system instructions, and a constrained set of Python or MCP tools.
- **Graph Workflow (`Workflow`, `JoinNode`, `START`, `Edge`):** Declarative ADK 2 orchestration graph that fans out specialist agents concurrently, synchronises parallel branches at an explicit join barrier, and routes bounded plan-and-audit cycles via deterministic Python controllers.
- **Tools and MCP (`FunctionTool`, `McpToolset`):** Typed Python functions and MCP server endpoints that fetch synthetic catalogue data, enforce strict input/output JSON schemas, and return guided errors instead of guessing.
- **Plugins (`BasePlugin`):** Cross-cutting interceptors attached to the ADK `App` that run before and after every model or tool call to block unsafe prompts, redact PII, log structured JSON, and record distributed traces.
- **Sessions and Async Memory:** A persistent database stores conversation history and user preferences (`user:` keys) across restarts, while a background async task scrubs PII and saves long-term memories without slowing down replies.
- **Human-in-the-Loop (HITL):** An explicit pause-and-resume safety stop (`request_confirmation`) requiring a human to approve or reject high-value orders (above Australian Dollars (AUD) \$50) or alcohol purchases before checkout completes.

## Multi-Agent Execution Flow

1. **Client Interfaces and A2UI Edge:** Commuters interact through the dark-theme Sydney web dashboard ([web/server.py](../web/server.py), [web/index.html](../web/index.html)), the hardened Cloud Run A2UI proxy ([proxy/app.py](../proxy/app.py)), the local CLI ([main.py](../main.py)), or `adk web`.
2. **Centralised Orchestrator ("The Butler"):** `orchestrator_agent` in [src/summit26/agent.py](../src/summit26/agent.py) runs on the reasoning model tier (`gemini-2.5-flash` by default). It enforces the system constitution defined in [src/summit26/config.py](../src/summit26/config.py) and converts structured route JSON into A2UI payloads via `after_model_callback` in [src/summit26/a2ui.py](../src/summit26/a2ui.py).
3. **Deterministic ADK Plugins:** The ADK `App` registers two [ADK BasePlugin](https://adk.dev/plugins/) components from [src/summit26/plugins.py](../src/summit26/plugins.py):
   - `PolicyGuardrailPlugin` (`fail-closed`): Blocks prompt injection and policy bypass attempts in `before_model_callback`, and blocks restricted postcodes (`0000`, `9999`) or Click & Collect orders exceeding AUD \$500 in `before_tool_callback`.
   - `ObservabilityAndPiiPlugin`: Emits structured JSON logs (`invocation_start`, `agent_start`, `tool_intent`, `tool_outcome`, `tool_error`, `agent_end`, `invocation_end`) with active `trace_id` and `span_id`, opens nested OTel spans, and scrubs PII before emitting logs.
4. **ADK 2 Graph Multi-Agent Workflow (`START` -> Fan-Out -> `JoinNode` -> Bounded Policy Cycle):** Defined in [src/summit26/sub_agents.py](../src/summit26/sub_agents.py) via [ADK Graph Workflows](https://adk.dev/agents/workflow-agents/) (`Workflow`, `max_concurrency=3`, `RetryConfig(max_attempts=2)`) and passed directly into `orchestrator_agent.tools` (wrapped as `NodeTool`):
   - **Parallel Fan-Out (`START -> (chef_agent, wine_agent, fuel_agent)`):** Runs culinary, sommelier, and scoped MCP fuel lookup (`tool_filter=["get_fuel_stations"]`) concurrently on the fast model tier (`gemini-2.5-flash-lite`) with strict Pydantic v2 `output_schema` JSON (`RecipeIngredientsOutput`, `WinePairingOutput`).
   - **Explicit Fan-In & Retail Lookup (`research_join -> shopping_agent`):** `JoinNode` synchronises all three research branches before `shopping_agent` queries supermarket and bottle shop stock via scoped MCP tools (`tool_filter=["search_grocery_inventory", "search_wine_catalog"]`).
   - **Bounded Plan-and-Audit Cycle (`route_optimizer_planner -> route_policy_critic -> route_policy_gate`):** Pairs `route_optimizer_planner` (reasoning tier, `output_schema=OptimizedRoutePlanOutput`) with `route_policy_critic` (reasoning tier), which audits totals via `validate_route_budget_and_policy` and marks `route_plan_approved=True` via `approve_route_plan`. `RouteRefinementController.evaluate_policy_gate` deterministically emits `"revise"` or `"approved"` (with `DEFAULT_ROUTE` fallback and a hard `max_iterations=2` bound) before `finalize_route_plan` returns the plan and resets cycle state.
5. **Context Compaction, Persistent Sessions, and Async Memory:**
   - [EventsCompactionConfig](https://adk.dev/context/compaction/) compacts conversation history automatically (`compaction_interval=4`, `overlap_size=1`).
   - [DatabaseSessionService](https://adk.dev/sessions/session/) persists session state and `user:` commuter preferences (`home_suburb`, `preferred_fuel_type`, `dietary_notes`, `max_budget_aud`, `preferred_wine_style`) across restarts.
   - `AsyncMemoryConsolidator` in [src/summit26/memory.py](../src/summit26/memory.py) runs via `after_agent_callback` using `asyncio.create_task`, scrubbing PII before writing to [ADK Memory](https://adk.dev/sessions/memory/) for cross-session recall via `load_memory`.
6. **HITL Checkout:** `App` enables `ResumabilityConfig(is_resumable=True)`. Non-alcohol orders up to AUD \$50 auto-approve; orders above AUD \$50 or containing wine/alcohol pause via [tool_context.request_confirmation](https://adk.dev/tools-custom/confirmation/) in `submit_click_and_collect_order` until a human approves or rejects.

## Agent-to-Agent (A2A) Cards and Scoped Capabilities

| Agent Card | Capability / Skill IDs | Model Tier | Scoped Tools |
| :--- | :--- | :--- | :--- |
| [orchestrator_agent.json](../src/summit26/agent_cards/orchestrator_agent.json) | `optimize_workflow`, `get_place_details_and_reviews`, `generate_instore_navigation`, `submit_click_and_collect_order` | Reasoning (`gemini-2.5-flash`) | ADK 2 graph `Workflow` (`NodeTool`), route/policy/HITL/preference tools, `load_memory`, `SummitMcpToolbox`-backed `FunctionTool`s (`get_place_details_and_reviews`, `generate_instore_navigation`) |
| [chef_agent.json](../src/summit26/agent_cards/chef_agent.json) | `dev.culinary.recipe.generation` | Fast (`gemini-2.5-flash-lite`) | None (strict `RecipeIngredientsOutput` schema) |
| [wine_agent.json](../src/summit26/agent_cards/wine_agent.json) | `dev.sommelier.wine.pairing` | Fast (`gemini-2.5-flash-lite`) | None (strict `WinePairingOutput` schema) |
| [fuel_agent.json](../src/summit26/agent_cards/fuel_agent.json) | `dev.logistics.fuel.optimization` | Fast (`gemini-2.5-flash-lite`) | Scoped MCP (`get_fuel_stations`) |
| [shopping_agent.json](../src/summit26/agent_cards/shopping_agent.json) | `dev.commerce.catalog.search` | Fast (`gemini-2.5-flash-lite`) | Scoped MCP (`search_grocery_inventory`, `search_wine_catalog`) |

Two additional internal reasoning agents (`route_optimizer_planner` and `route_policy_critic`) run inside `route_refinement_loop` in [sub_agents.py](../src/summit26/sub_agents.py) to synthesise and audit route totals before returning results. In-store aisle navigation (`generate_instore_navigation`) simulates offline supermarket routing using synthetic store layouts in [stores_database.json](../src/summit26/data/stores_database.json).

## Engineering Capabilities

| Domain | Capability | Implementation | Public Reference |
| :--- | :--- | :--- | :--- |
| **Tool & Interface Design** | Comprehensive Tool Docstrings | Complete Args, Returns, examples, and error contracts on all MCP and ADK tools in [mcp_server.py](../src/summit26/mcp_server.py) and [tools.py](../src/summit26/tools.py) | [ADK MCP Tools](https://adk.dev/tools-custom/mcp-tools/) |
| | Descriptive Naming | Verb-first, domain-specific names (`search_grocery_inventory`, `validate_route_budget_and_policy`, `submit_click_and_collect_order`, `save_commuter_preference`) | [ADK Docs](https://google.github.io/adk-docs/) |
| | Explicit JSON Schemas | 9 strict Pydantic v2 `BaseModel` (`extra="forbid"`) input models and 17 output/error schemas in [schemas.py](../src/summit26/schemas.py), plus ADK `output_schema` enforcement on `chef_agent`, `wine_agent`, and `route_optimizer_planner` | [ADK Docs](https://google.github.io/adk-docs/) |
| | Guided Error Handling | Structured `ToolErrorResponse` (`status="error"`, `error_code`, `message`, `recovery_hint`, `valid_examples`) returned across invalid inputs in [catalog.py](../src/summit26/catalog.py), [mcp_server.py](../src/summit26/mcp_server.py), and [tools.py](../src/summit26/tools.py) | [ADK MCP Tools](https://adk.dev/tools-custom/mcp-tools/) |
| **Context & Memory** | Robust System Constitution | `CoordinatorConstitution` in [config.py](../src/summit26/config.py) specifying role, grounding rules, spend/alcohol ceilings, PII rules, error recovery, and A2UI contract | [ADK Docs](https://google.github.io/adk-docs/) |
| | History Compaction | `EventsCompactionConfig(compaction_interval=4, overlap_size=1)` configured on `App` in [agent.py](../src/summit26/agent.py) | [ADK Context Compaction](https://adk.dev/context/compaction/) |
| | Persistent Session State | `DatabaseSessionService` (`sqlite+aiosqlite` default, PostgreSQL supported) plus `user:` commuter preference tools in [memory.py](../src/summit26/memory.py) and [tools.py](../src/summit26/tools.py) | [ADK Sessions](https://adk.dev/sessions/session/) |
| | Non-Blocking Async Memory | `AsyncMemoryConsolidator` schedules `asyncio.create_task` in `after_agent_callback`, scrubs PII, and writes to `InMemoryMemoryService` (or opt-in `VertexAiMemoryBankService`) for `load_memory` recall in [memory.py](../src/summit26/memory.py) | [ADK Memory](https://adk.dev/sessions/memory/) |
| **Orchestration & Logic** | Multi-Agent ADK 2 Graph Workflow | Declarative `Workflow` (`START` fan-out, `JoinNode` fan-in, deterministic `RouteRefinementController` cycle) in [sub_agents.py](../src/summit26/sub_agents.py) wired directly to `orchestrator_agent.tools` (`NodeTool`) | [ADK Workflows](https://adk.dev/agents/workflow-agents/) |
| | Strategic Model Routing | `ModelRouter` in [config.py](../src/summit26/config.py) assigns `gemini-2.5-flash-lite` to parallel leaf experts and `gemini-2.5-flash` to orchestrator, planner, and critic | [ADK Docs](https://google.github.io/adk-docs/) |
| | Guardrails & Policy Plugins | Deterministic `PolicyGuardrailPlugin` (`before_model_callback` + `before_tool_callback`, `fail-closed`) in [plugins.py](../src/summit26/plugins.py) plus `route_policy_critic` self-eval loop | [ADK Plugins](https://adk.dev/plugins/), [Model Armor](https://adk.dev/integrations/model-armor/) |
| | Human-in-the-Loop Hooks | `ResumabilityConfig(is_resumable=True)` and `tool_context.request_confirmation(...)` pausing orders above AUD \$50 or containing alcohol in [tools.py](../src/summit26/tools.py) | [ADK Tool Confirmation](https://adk.dev/tools-custom/confirmation/) |
| **Observability & Tracing** | Structured JSON Logging | `python-json-logger` with `TraceContextJsonFormatter` emitting JSON logs containing `trace_id`, `span_id`, and `event_type` in [observability.py](../src/summit26/observability.py) | [ADK Logging](https://adk.dev/observability/logging/) |
| | Intent vs. Outcome Capture | `ObservabilityAndPiiPlugin` logs redacted pre-execution `tool_intent` and post-execution `tool_outcome`/`tool_error` with elapsed `duration_ms` | [ADK Plugins](https://adk.dev/plugins/) |
| | Distributed Tracing | OTel `TracerProvider` with nested `invocation -> agent -> tool` spans, W3C `traceparent` propagation, `ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS=false`, and `fail-open` Cloud Trace export | [ADK Cloud Trace](https://adk.dev/integrations/cloud-trace/) |
| | PII Redaction | Recursive `PiiRedactor` (regex + optional Google Cloud DLP `content:deidentify`) scrubbing emails, phones, cards, SSNs, passports, addresses, and API keys across logs and memory in [pii.py](../src/summit26/pii.py) | [ADK Cloud Trace](https://adk.dev/integrations/cloud-trace/) |
| **Infrastructure & CI/CD** | Automated Evaluation Suites | ADK golden evalset ([eval/summit26.evalset.json](../eval/summit26.evalset.json), [eval/test_config.json](../eval/test_config.json)), offline `pytest` suite ([tests/](../tests/)), and GitHub Actions workflow ([.github/workflows/ci.yml](../.github/workflows/ci.yml)) | [ADK Evaluation](https://adk.dev/evaluate/) |
| | Infrastructure as Code (IaC) | Parameterised Terraform ([terraform/main.tf](../terraform/main.tf), [variables.tf](../terraform/variables.tf), [outputs.tf](../terraform/outputs.tf)) defaulting to `australia-southeast1` plus [Vertex AI Agent Engine](https://docs.cloud.google.com/agent-builder/agent-engine/overview) deployment targets | [Vertex AI Agent Engine](https://docs.cloud.google.com/agent-builder/agent-engine/overview) |
| | Secure Secret Management | `SecretResolver` in [secrets.py](../src/summit26/secrets.py) using Application Default Credentials (ADC), environment variables, or Secret Manager (`fail-closed` on placeholder project IDs); zero hardcoded secrets | [Vertex AI Agent Engine](https://docs.cloud.google.com/agent-builder/agent-engine/overview) |

## Governance and Failure Behaviour Summary

| Control | Behaviour | Configuration Key / Scope |
| :--- | :--- | :--- |
| Prompt injection & policy bypass check | `fail-closed` | `PolicyGuardrailPlugin.before_model_callback` |
| Restricted postcode & hard spend ceiling (> AUD \$500) | `fail-closed` | `SUMMIT26_HARD_CEILING_AUD`, `PolicyGuardrailPlugin.before_tool_callback` |
| Live Google Cloud project validation & Secret Manager access | `fail-closed` | `GOOGLE_CLOUD_PROJECT`, `SummitConfig.validate_live_project_id` |
| Proxy upstream Reasoning Engine URL validation | `fail-closed` | `REASONING_ENGINE_URL` (HTTPS required, placeholders rejected) |
| Cross-Origin Resource Sharing (CORS) policy on A2UI proxy | Restricted allowlist | `CORS_ALLOWED_ORIGINS` (disables `allow_credentials` if `*` is supplied) |
| Auxiliary Cloud Trace exporter & GenAI span instrumentation | `fail-open` | `SUMMIT26_ENABLE_CLOUD_TRACE` (`ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS=false`) |
| Auxiliary Cloud DLP API de-identification | `fail-open` (local regex always runs first) | `SUMMIT26_ENABLE_CLOUD_DLP` |
| Terraform runtime Identity and Access Management (IAM) bindings | Least privilege | `roles/aiplatform.user`, `roles/cloudtrace.agent`, `roles/logging.logWriter`, `roles/monitoring.metricWriter`, plus secret-scoped `roles/secretmanager.secretAccessor` |

> **Scope Note on Terraform IaC:** This standalone repository includes `terraform/` configuration files to provision required Google Cloud APIs, least-privilege IAM roles, Secret Manager bindings, and Artifact Registry in one place. In enterprise platforms governed by a separate Zero-IaC model, infrastructure manifests reside in a dedicated platform infrastructure repository rather than inside the agent application repository.

## Web Dashboard and A2UI Client

The FastAPI web dashboard ([web/server.py](../web/server.py), [web/index.html](../web/index.html)) renders structured `beginRendering` and `surfaceUpdate` payloads emitted by [a2ui.py](../src/summit26/a2ui.py):

![Summit26 Stop InfoWindow and Ask Butler Interaction](screenshots/summit26-dashboard-infowindow.png)

- **Route Corridors on Google Maps:** Renders three colour-coded polylines (`#00E5FF` Fastest, `#00E676` Cheapest, `#E040FB` Premium) alongside a floating recipe ingredient card and route selection panel.
- **Stop InfoWindows and Street View:** Clicking a stop pin opens a Street View thumbnail and an "Ask Butler" button that triggers `get_place_details_and_reviews`.
- **3D Photorealistic Fly-Over:** Mounts a `<gmp-map-3d>` camera view powered by [Photorealistic 3D Maps in the Maps JavaScript API](https://developers.google.com/maps/documentation/javascript/3d/overview) along the selected route path.
- **Input-Agnostic Voice Mode:** Transcribes spoken commuter requests and submits them through the same A2UI backend contract, reading responses aloud in Australian English (`en-AU`) where supported.
- **Route Video Preview and In-Store Map:** Provides a staged preview modal per route card and displays the simulated aisle-by-aisle store map ([instore_map.png](../web/static/instore_map.png)) when `generate_instore_navigation` runs.

### Optional A2UI REST Proxy (`proxy/`)

While [web/server.py](../web/server.py) serves the interactive Sydney Google Maps dashboard, the standalone [proxy/](../proxy/) service provides an optional, headless Cloud Run REST gateway for external HTTP clients or custom frontends integrating with a deployed [Vertex AI Agent Engine](https://docs.cloud.google.com/agent-builder/agent-engine/overview) instance:

- **Headless Upstream Bridging ([proxy/app.py](../proxy/app.py)):** Exposes `POST /chat` and `GET /healthz` so callers submit simple JSON payloads (`message`, `user_id`, optional `session_id`) without managing Google Cloud OAuth tokens or parsing Vertex AI `:streamQuery` frames.
- **Auth, Tracing, and Stream Decoding:** Authenticates upstream via ADC, propagates W3C `traceparent` headers, scrubs PII from request logs, Base64-decodes embedded `<a2a_datapart_json>` A2UI blocks, and returns combined plain text plus structured `a2ui_messages`.
- **Hardening and Deployment:** Enforces `fail-closed` HTTPS validation on `REASONING_ENGINE_URL`, restricts origins via `CORS_ALLOWED_ORIGINS`, publishes an OpenAPI 3.0.0 schema ([proxy/openapi.yaml](../proxy/openapi.yaml)), and deploys to Cloud Run with `--no-allow-unauthenticated` via `make deploy-proxy`. It is not required for local execution (`make run`, `make demo`, or `make eval`).

## Engineering Standards Verified in Repository

- Python `>= 3.11` with `from __future__ import annotations`, modern built-in generic types, and Pydantic v2 `BaseModel` schemas.
- Strictly object-oriented modules under `src/summit26/` and all entry points (`main.py`, `web/server.py`, `proxy/app.py`, `utils/delete_all_engines.py`) with zero top-level functions, enforced statically by Abstract Syntax Tree (AST) inspection in [tests/test_agent_wiring.py](../tests/test_agent_wiring.py).
- Passes `ruff format --check`, `ruff check` (`E`, `F`, `I`, `UP`, `B`, `line-length = 100`), `mypy --strict`, `pytest -v`, and `terraform fmt -check` / `terraform validate`.
