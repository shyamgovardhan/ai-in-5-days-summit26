variable "project_id" {
  description = "Google Cloud project ID where Summit26 resources are provisioned."
  type        = string
}

variable "region" {
  description = "Primary Google Cloud region for Summit26 infrastructure."
  type        = string
  default     = "australia-southeast1"
}

variable "environment" {
  description = "Deployment environment label (for example dev, staging, or prod)."
  type        = string
  default     = "dev"
}

variable "app_name" {
  description = "Short application name prefix for IAM service accounts (kept short to stay within the 30-character Google Cloud account_id limit)."
  type        = string
  default     = "ai5d-summit26"
}

variable "artifact_registry_repository_id" {
  description = "Artifact Registry Docker repository ID for container images."
  type        = string
  default     = "ai-in-5-days-summit26"
}

variable "enable_gemini_api_key_secret" {
  description = "When true, wire Secret Manager access for a Gemini API key. Leave false when authenticating Gemini exclusively through Vertex AI ADC."
  type        = bool
  default     = false
}

variable "gemini_api_key_secret_id" {
  description = "Secret Manager secret ID storing the Gemini API key when enable_gemini_api_key_secret is true."
  type        = string
  default     = "GEMINI_API_KEY"
}

variable "create_gemini_api_key_secret" {
  description = "When true (and enable_gemini_api_key_secret is true), Terraform creates the Gemini API key secret container."
  type        = bool
  default     = false
}

variable "enable_maps_api_key_secret" {
  description = "When true, wire Secret Manager access for the Google Maps JavaScript API key."
  type        = bool
  default     = true
}

variable "maps_api_key_secret_id" {
  description = "Secret Manager secret ID storing the Google Maps API key."
  type        = string
  default     = "google_map_api_key"
}

variable "create_maps_api_key_secret" {
  description = "When true (and enable_maps_api_key_secret is true), Terraform creates the Maps API key secret container. Keep false to reference a pre-existing secret read-only."
  type        = bool
  default     = false
}
