# Summit26 Multi-Agent Route and Shopping Optimiser ("The Butler")

> **Google Cloud Summit Sydney 2026 (Track 5, Builders):**
> This repository extends the live multi-agent demonstration presented in [Dev Guide to Multi-Agent Systems: Frameworks, Tooling, and Implementation](https://cloudonair.withgoogle.com/events/summit-sydney-2026?talk=track5_builders_t3) with production guardrails, persistent sessions, distributed tracing, automated evaluation, and Terraform Infrastructure as Code (IaC).

Summit26 is an enterprise-hardened multi-agent concierge built with the [Google Agent Development Kit (ADK)](https://google.github.io/adk-docs/). It plans evening commutes across Sydney (Warrane) by combining refuelling, recipe ingredient shopping, paired wine selection, and Click & Collect checkout inside one governed workflow.

- **Example Prompt:** `"I am at ICC Sydney. I live in Mortdale. I want to refuel and pick up ingredients for Biryani and matching wine."`
- **Structured Output:** Streams a live reasoning log and returns three grounded route corridors (Fastest, Cheapest, and Premium) with store stops, fuel prices, and Click & Collect totals.
- **Synthetic Data:** All Sydney grocery prices, wine catalogues, fuel station prices, in-store aisle layouts, and order confirmations use synthetic data from [stores_database.json](src/summit26/data/stores_database.json). No real transactions or bookings occur.

**Contents:** [Video Demonstration](#video-demonstration) | [System Architecture](#system-architecture) | [Quick Start](#quick-start) | [Repository Layout](#repository-layout-and-reading-order) | **[Full Technical Reference (`docs/ARCHITECTURE.md`)](docs/ARCHITECTURE.md)**

## Video Demonstration

[![Watch the Summit26 3-Minute Demonstration on YouTube](docs/screenshots/summit26-demo-thumbnail.png)](https://youtu.be/y0WIv5VW-98)

Watch the 3-minute walkthrough on YouTube: [Summit26 Multi-Agent Route and Shopping Optimiser Demo](https://youtu.be/y0WIv5VW-98).

## System Architecture

![Summit26 Multi-Agent Architecture](docs/diagrams/summit26-architecture.png)

Summit26 applies six architectural patterns grounded in [Towards a Science of Scaling Agent Systems (arXiv:2512.08296)](https://arxiv.org/abs/2512.08296), pairing centralised verification with selective parallel execution to contain error amplification and tool-coordination overhead:

1. **Centralised Orchestrator ("The Who"):** `orchestrator_agent` ("The Butler") acts as the single root broker on the reasoning tier (`gemini-2.5-flash`), enforcing spend policies and Human-in-the-Loop (HITL) checkout approvals.
2. **Progressive Disclosure and Bundled Expertise ("The Why"):** Agent-to-Agent (A2A) agent cards ([agent_cards/](src/summit26/agent_cards/)) and scoped Model Context Protocol (MCP) tool filters keep each specialist context focused.
3. **A2A Coordination and Concurrency ("The How"):** An ADK 2 graph `Workflow` fans out `chef_agent`, `wine_agent`, and `fuel_agent` concurrently (`gemini-2.5-flash-lite`) into an explicit `JoinNode`, followed by shopping lookup and a deterministic bounded planner-critic policy cycle (`max_iterations=2`).
4. **Decoupled Grounding via MCP ("The Data"):** All six synthetic catalogue and route tools sit behind [mcp_server.py](src/summit26/mcp_server.py) with strict Pydantic v2 validation and guided error responses.
5. **Structured Agent-to-User Interface (A2UI) Handoff ("The Output"):** [a2ui.py](src/summit26/a2ui.py) enforces strict JSON payloads so typed CLI, web dashboard, and voice prompts render identically on Google Maps.
6. **Day-2 Observability, Memory, and Guardrails:** Deterministic ADK plugins enforce `fail-closed` policy checks, Personally Identifiable Information (PII) redaction, structured JSON logs, nested OpenTelemetry (OTel) spans, context compaction, persistent sessions, and async memory consolidation.

> **Full Technical Reference:** See **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** for the plain-language ADK glossary, six-step execution flow, A2A agent card matrix, engineering capabilities index, A2UI web client notes, and `fail-closed` / `fail-open` governance table.

## Quick Start

### 1. Setup and Offline Verification

Create an isolated Python `>= 3.11` environment, copy [.env.example](.env.example) to configure Google Cloud credentials (Application Default Credentials (ADC) with Vertex AI or a Secret Manager key), and run all offline quality gates and unit tests:

```bash
make setup
make check
make test
```

### 2. Run Locally (CLI, Web Dashboard, or ADK Web)

```bash
# Interactive local CLI with persistent sessions and HITL checkout prompts
make run

# Dark-theme Sydney web dashboard on port 8080 (local ADK Runner mode)
SUMMIT26_LOCAL_MODE=true make demo

# Built-in ADK Web developer UI
make adkweb
```

### 3. Automated ADK Evaluation

Run the golden evaluation dataset ([eval/summit26.evalset.json](eval/summit26.evalset.json)) against live Gemini credentials:

```bash
make eval
```

### 4. Terraform Provisioning (`australia-southeast1`)

Terraform uses the Google Cloud Storage remote state backend `gs://ai-in-5-days-summit26/terraform` ([terraform/main.tf](terraform/main.tf)). Create the regional state bucket with Uniform Bucket-Level Access, Public Access Prevention, Object Versioning, and Soft Delete enabled before applying:

```bash
make tf-validate
GCP_PROJECT=<google-cloud-project-id> GCP_REGION=australia-southeast1 make tf-apply
```

By default, Terraform relies on Vertex AI ADC (`enable_gemini_api_key_secret = false`) and references an existing `google_map_api_key` secret read-only (`create_maps_api_key_secret = false`). Pass `-var="create_maps_api_key_secret=true"` on a greenfield project, or `-var="enable_gemini_api_key_secret=true"` to bind a Gemini API key secret.

### 5. Cloud Deployment (Vertex AI Agent Engine, Agent Registry, and Cloud Run)

Deploy using direct CLI commands or the equivalent [Makefile](Makefile) targets:

```bash
# Deploy backend directly to Vertex AI Agent Engine
adk deploy agent_engine \
  --project=<google-cloud-project-id> \
  --region=australia-southeast1 \
  --display_name=ai_in_5_days_summit26 \
  src/summit26 \
  --agent_engine_config_file=src/summit26/.agent_engine_config.json

# Register the A2A agent card in Google Cloud Agent Registry
gcloud alpha agent-registry services create ai-in-5-days-summit26 \
  --project=<google-cloud-project-id> \
  --location=australia-southeast1 \
  --display-name="ai_in_5_days_summit26" \
  --agent-spec-type=a2a-agent-card \
  --agent-spec-content="$(cat src/summit26/agent_cards/orchestrator_agent.json)"

# Equivalent Makefile targets (including Cloud Build web dashboard and IAM-authenticated proxy)
GCP_PROJECT=<google-cloud-project-id> GCP_REGION=australia-southeast1 make deploy-agent
GCP_PROJECT=<google-cloud-project-id> GCP_REGION=australia-southeast1 make register-agent
GCP_PROJECT=<google-cloud-project-id> GCP_REGION=australia-southeast1 make deploy-webapp
GCP_PROJECT=<google-cloud-project-id> GCP_REGION=australia-southeast1 \
  PROXY_URL=https://australia-southeast1-aiplatform.googleapis.com/v1/projects/<google-cloud-project-id>/locations/australia-southeast1/reasoningEngines/<engine-id>:streamQuery \
  make deploy-proxy
```

## Repository Layout and Reading Order

| Path | Purpose |
| :--- | :--- |
| [src/summit26/](src/summit26/) | Core ADK multi-agent package: policies, schemas, MCP server, workflows, plugins, memory, tracing, PII redaction, A2UI, and A2A cards |
| [main.py](main.py) | Local interactive CLI runner with HITL pause/resume approval prompts |
| [web/](web/) | Sydney dark-theme web dashboard (FastAPI server, Google Maps overlay, 3D fly-over, voice mode) |
| [proxy/](proxy/) | Optional Identity and Access Management (IAM) authenticated Cloud Run A2UI REST proxy and OpenAPI spec |
| [tests/](tests/) & [eval/](eval/) | 45 offline `pytest` unit/integration tests and ADK golden evaluation suite |
| [terraform/](terraform/) | Terraform IaC for Google Cloud APIs, least-privilege IAM, Secret Manager bindings, and Artifact Registry |
| [docs/](docs/) | Technical architecture reference ([ARCHITECTURE.md](docs/ARCHITECTURE.md)), architecture diagram, and web dashboard screenshots |
| [.github/workflows/ci.yml](.github/workflows/ci.yml) | Automated CI pipeline (Ruff, Mypy strict, `pytest`, Terraform validation, ADK evaluation) |

**Suggested 5-Step Code Reading Order:**
1. [config.py](src/summit26/config.py) for the system constitution, spend ceilings, and two-tier model router.
2. [schemas.py](src/summit26/schemas.py) for strict Pydantic v2 input, output, and `ToolErrorResponse` contracts.
3. [mcp_server.py](src/summit26/mcp_server.py) and [tools.py](src/summit26/tools.py) for grounded tools and HITL checkout.
4. [sub_agents.py](src/summit26/sub_agents.py) and [agent.py](src/summit26/agent.py) for the composed workflow and ADK `App`.
5. [plugins.py](src/summit26/plugins.py), [memory.py](src/summit26/memory.py), [observability.py](src/summit26/observability.py), and [pii.py](src/summit26/pii.py) for guardrails, persistence, tracing, and PII redaction.
