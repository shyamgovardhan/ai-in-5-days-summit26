-include .env

VENV        := .venv
export PATH := $(CURDIR)/$(VENV)/bin:$(PATH)
PYTHON      := $(VENV)/bin/python
PIP         := $(VENV)/bin/pip
LINT_PATHS  := src tests main.py web/server.py proxy/app.py utils/delete_all_engines.py
MYPY_PATHS  := src/summit26 main.py web/server.py proxy/app.py utils/delete_all_engines.py
GCP_PROJECT ?= $(GOOGLE_CLOUD_PROJECT)
GCP_REGION  ?= australia-southeast1
TF_ENV      ?= dev
AR_REPO     ?= ai-in-5-days-summit26
SA_PREFIX   ?= ai5d-summit26
PROXY_URL   ?= $(REASONING_ENGINE_URL)

.PHONY: setup format format-check lint typecheck tf-format tf-format-check check test eval \
	run demo adkweb mcp_server tf-validate tf-apply deploy-agent register-agent \
	deploy-webapp deploy-proxy clean-engines clean

setup:
	python3 -m venv $(VENV)
	$(PIP) install --upgrade pip
	$(PIP) install -e ".[dev,eval]"

format:
	$(PYTHON) -m ruff format $(LINT_PATHS)

format-check:
	$(PYTHON) -m ruff format --check $(LINT_PATHS)

lint:
	$(PYTHON) -m ruff check $(LINT_PATHS)

typecheck:
	$(PYTHON) -m mypy --strict $(MYPY_PATHS)

tf-format:
	terraform -chdir=terraform fmt -recursive

tf-format-check:
	terraform -chdir=terraform fmt -check -recursive

check: format-check lint typecheck tf-format-check

test:
	$(PYTHON) -m pytest -v

eval:
	adk eval src/summit26 eval/summit26.evalset.json \
		--config_file_path=eval/test_config.json \
		--print_detailed_results

run:
	$(PYTHON) main.py

demo:
	$(PYTHON) web/server.py

adkweb:
	adk web --port 8080 src

mcp_server:
	$(PYTHON) -m summit26.mcp_server

tf-validate:
	cd terraform && terraform fmt -check -recursive && terraform init -backend=false && terraform validate

tf-apply:
	@test -n "$(GCP_PROJECT)" && test "$(GCP_PROJECT)" != "your-gcp-project-id" || (echo "Set a valid GCP_PROJECT or GOOGLE_CLOUD_PROJECT first." && exit 1)
	cd terraform && terraform init && terraform apply \
		-var="project_id=$(GCP_PROJECT)" \
		-var="region=$(GCP_REGION)" \
		-var="environment=$(TF_ENV)"

deploy-agent:
	@test -n "$(GCP_PROJECT)" && test "$(GCP_PROJECT)" != "your-gcp-project-id" || (echo "Set a valid GCP_PROJECT or GOOGLE_CLOUD_PROJECT first." && exit 1)
	adk deploy agent_engine \
		--project="$(GCP_PROJECT)" \
		--region="$(GCP_REGION)" \
		--display_name="ai_in_5_days_summit26" \
		"$(CURDIR)/src/summit26" \
		--agent_engine_config_file="$(CURDIR)/src/summit26/.agent_engine_config.json"

register-agent:
	@test -n "$(GCP_PROJECT)" && test "$(GCP_PROJECT)" != "your-gcp-project-id" || (echo "Set a valid GCP_PROJECT or GOOGLE_CLOUD_PROJECT first." && exit 1)
	-gcloud alpha agent-registry services delete ai-in-5-days-summit26 \
		--project="$(GCP_PROJECT)" \
		--location="$(GCP_REGION)" \
		--quiet
	gcloud alpha agent-registry services create ai-in-5-days-summit26 \
		--project="$(GCP_PROJECT)" \
		--location="$(GCP_REGION)" \
		--display-name="ai_in_5_days_summit26" \
		--agent-spec-type=a2a-agent-card \
		--agent-spec-content="$$(cat src/summit26/agent_cards/orchestrator_agent.json)"

deploy-webapp:
	@test -n "$(GCP_PROJECT)" && test "$(GCP_PROJECT)" != "your-gcp-project-id" || (echo "Set a valid GCP_PROJECT or GOOGLE_CLOUD_PROJECT first." && exit 1)
	gcloud builds submit --config cloudbuild.yaml \
		--substitutions=_REGION="$(GCP_REGION)",_REPOSITORY="$(AR_REPO)" \
		--project="$(GCP_PROJECT)"

deploy-proxy:
	@test -n "$(GCP_PROJECT)" && test "$(GCP_PROJECT)" != "your-gcp-project-id" || (echo "Set a valid GCP_PROJECT or GOOGLE_CLOUD_PROJECT first." && exit 1)
	@test -n "$(PROXY_URL)" || (echo "Set PROXY_URL or REASONING_ENGINE_URL first." && exit 1)
	gcloud builds submit --project="$(GCP_PROJECT)" --config=proxy/cloudbuild.yaml --substitutions=_REGION="$(GCP_REGION)",_REPOSITORY="$(AR_REPO)" .
	gcloud run deploy ai-in-5-days-summit26-proxy \
		--image="$(GCP_REGION)-docker.pkg.dev/$(GCP_PROJECT)/$(AR_REPO)/ai-in-5-days-summit26-proxy:latest" \
		--region="$(GCP_REGION)" \
		--project="$(GCP_PROJECT)" \
		--service-account="$(SA_PREFIX)-$(TF_ENV)-sa@$(GCP_PROJECT).iam.gserviceaccount.com" \
		--no-allow-unauthenticated \
		--set-env-vars="REASONING_ENGINE_URL=$(PROXY_URL)"

clean-engines:
	@test -n "$(GCP_PROJECT)" && test "$(GCP_PROJECT)" != "your-gcp-project-id" || (echo "Set a valid GCP_PROJECT or GOOGLE_CLOUD_PROJECT first." && exit 1)
	GOOGLE_CLOUD_PROJECT="$(GCP_PROJECT)" GOOGLE_CLOUD_LOCATION="$(GCP_REGION)" $(PYTHON) utils/delete_all_engines.py

clean:
	rm -rf $(VENV) *.db *.log .pytest_cache .ruff_cache .mypy_cache
	find . -type d -name "__pycache__" -exec rm -rf {} +
