output "runtime_service_account_email" {
  description = "Dedicated least-privilege service account email for Summit26."
  value       = google_service_account.summit26_runtime.email
}

output "gemini_api_key_secret_name" {
  description = "Fully qualified Secret Manager secret resource name for GEMINI_API_KEY when enable_gemini_api_key_secret is true."
  value       = local.gemini_api_key_secret_name
}

output "maps_api_key_secret_name" {
  description = "Fully qualified Secret Manager secret resource name for the Google Maps API key when enable_maps_api_key_secret is true."
  value       = local.maps_api_key_secret_name
}

output "artifact_registry_repository" {
  description = "Artifact Registry Docker repository URL."
  value       = "${var.region}-docker.pkg.dev/${var.project_id}/${google_artifact_registry_repository.agent_repo.repository_id}"
}
