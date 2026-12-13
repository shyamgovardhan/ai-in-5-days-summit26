terraform {
  required_version = ">= 1.5.0"

  backend "gcs" {
    bucket = "ai-in-5-days-summit26"
    prefix = "terraform"
  }

  required_providers {
    google = {
      source  = "hashicorp/google"
      version = ">= 6.0.0"
    }
  }
}

provider "google" {
  project = var.project_id
  region  = var.region
}

locals {
  required_apis = toset([
    "aiplatform.googleapis.com",
    "artifactregistry.googleapis.com",
    "cloudbuild.googleapis.com",
    "cloudtrace.googleapis.com",
    "dlp.googleapis.com",
    "logging.googleapis.com",
    "monitoring.googleapis.com",
    "run.googleapis.com",
    "secretmanager.googleapis.com",
  ])

  runtime_roles = toset([
    "roles/aiplatform.user",
    "roles/cloudtrace.agent",
    "roles/logging.logWriter",
    "roles/monitoring.metricWriter",
  ])
}

resource "google_project_service" "apis" {
  for_each           = local.required_apis
  project            = var.project_id
  service            = each.value
  disable_on_destroy = false
}

# Dedicated least-privilege runtime service account for Summit26
resource "google_service_account" "summit26_runtime" {
  account_id   = "${var.app_name}-${var.environment}-sa"
  display_name = "Summit26 Butler Runtime (${var.environment})"
  description  = "Least-privilege runtime service account for the Summit26 ADK multi-agent system."
  depends_on   = [google_project_service.apis]
}

resource "google_project_iam_member" "runtime_roles" {
  for_each = local.runtime_roles
  project  = var.project_id
  role     = each.value
  member   = "serviceAccount:${google_service_account.summit26_runtime.email}"
}

# Optional GEMINI_API_KEY secret wiring (not required when using Vertex AI ADC)
data "google_secret_manager_secret" "existing_gemini_api_key" {
  count      = var.enable_gemini_api_key_secret && !var.create_gemini_api_key_secret ? 1 : 0
  project    = var.project_id
  secret_id  = var.gemini_api_key_secret_id
  depends_on = [google_project_service.apis]
}

resource "google_secret_manager_secret" "gemini_api_key" {
  count     = var.enable_gemini_api_key_secret && var.create_gemini_api_key_secret ? 1 : 0
  secret_id = var.gemini_api_key_secret_id

  replication {
    auto {}
  }

  labels = {
    app         = var.app_name
    environment = var.environment
    managed_by  = "terraform"
  }

  depends_on = [google_project_service.apis]
}

locals {
  gemini_api_key_secret_id = var.enable_gemini_api_key_secret ? (
    var.create_gemini_api_key_secret
    ? google_secret_manager_secret.gemini_api_key[0].secret_id
    : data.google_secret_manager_secret.existing_gemini_api_key[0].secret_id
  ) : null

  gemini_api_key_secret_name = var.enable_gemini_api_key_secret ? (
    var.create_gemini_api_key_secret
    ? google_secret_manager_secret.gemini_api_key[0].name
    : data.google_secret_manager_secret.existing_gemini_api_key[0].name
  ) : null
}

resource "google_secret_manager_secret_iam_member" "runtime_gemini_secret_accessor" {
  count     = var.enable_gemini_api_key_secret ? 1 : 0
  project   = var.project_id
  secret_id = local.gemini_api_key_secret_id
  role      = "roles/secretmanager.secretAccessor"
  member    = "serviceAccount:${google_service_account.summit26_runtime.email}"
}

# Read-only reference to existing Google Maps API key secret by default
data "google_secret_manager_secret" "existing_maps_api_key" {
  count      = var.enable_maps_api_key_secret && !var.create_maps_api_key_secret ? 1 : 0
  project    = var.project_id
  secret_id  = var.maps_api_key_secret_id
  depends_on = [google_project_service.apis]
}

resource "google_secret_manager_secret" "maps_api_key" {
  count     = var.enable_maps_api_key_secret && var.create_maps_api_key_secret ? 1 : 0
  secret_id = var.maps_api_key_secret_id

  replication {
    auto {}
  }

  labels = {
    app         = var.app_name
    environment = var.environment
    managed_by  = "terraform"
  }

  depends_on = [google_project_service.apis]
}

locals {
  maps_api_key_secret_id = var.enable_maps_api_key_secret ? (
    var.create_maps_api_key_secret
    ? google_secret_manager_secret.maps_api_key[0].secret_id
    : data.google_secret_manager_secret.existing_maps_api_key[0].secret_id
  ) : null

  maps_api_key_secret_name = var.enable_maps_api_key_secret ? (
    var.create_maps_api_key_secret
    ? google_secret_manager_secret.maps_api_key[0].name
    : data.google_secret_manager_secret.existing_maps_api_key[0].name
  ) : null
}

# Least-privilege secret access scoped solely to the configured Maps API key secret
resource "google_secret_manager_secret_iam_member" "runtime_maps_secret_accessor" {
  count     = var.enable_maps_api_key_secret ? 1 : 0
  project   = var.project_id
  secret_id = local.maps_api_key_secret_id
  role      = "roles/secretmanager.secretAccessor"
  member    = "serviceAccount:${google_service_account.summit26_runtime.email}"
}

# Artifact Registry Docker repository for web UI and A2UI proxy images
resource "google_artifact_registry_repository" "agent_repo" {
  location      = var.region
  repository_id = var.artifact_registry_repository_id
  description   = "Container images for ai-in-5-days-summit26 web dashboard and A2UI proxy deployments."
  format        = "DOCKER"

  labels = {
    app         = var.app_name
    environment = var.environment
    managed_by  = "terraform"
  }

  depends_on = [google_project_service.apis]
}
