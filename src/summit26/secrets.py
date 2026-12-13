"""Secure secret resolution via ADC, environment variables, and Secret Manager."""

from __future__ import annotations

import base64
import os
from pathlib import Path

from summit26.config import SummitConfig


class SecretResolver:
    """Resolves runtime secrets without hardcoded keys or static service account files."""

    def load_dotenv_if_present(self, env_file: Path | None = None) -> None:
        """Load key-value pairs from a local env file without overriding process environment."""
        candidate = env_file or (Path.cwd() / ".env")
        if not candidate.is_file():
            return
        for raw_line in candidate.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export ") :].strip()
            if "=" not in line:
                continue
            key, val = line.split("=", 1)
            clean_key = key.strip()
            clean_val = val.strip().strip('"').strip("'")
            if clean_key and clean_key not in os.environ:
                os.environ[clean_key] = clean_val

    def fetch_secret_from_secret_manager(
        self,
        secret_id: str,
        *,
        project_id: str | None = None,
    ) -> str:
        """Fetch the latest secret version from Google Cloud Secret Manager via ADC.

        Fails closed when no valid Google Cloud project ID is available or when
        the Secret Manager API returns an error.
        """
        import google.auth
        from google.auth.transport.requests import AuthorizedSession

        credentials, default_project = google.auth.default(
            scopes=["https://www.googleapis.com/auth/cloud-platform"]
        )
        raw_project = project_id or os.environ.get("GOOGLE_CLOUD_PROJECT") or default_project
        resolved_project = SummitConfig.validate_live_project_id(raw_project)

        session = AuthorizedSession(credentials)  # type: ignore[no-untyped-call]  # google-auth untyped
        url = (
            f"https://secretmanager.googleapis.com/v1/"
            f"projects/{resolved_project}/secrets/{secret_id}/versions/latest:access"
        )
        response = session.get(
            url,
            headers={"x-goog-user-project": resolved_project},
            timeout=30,
        )
        response.raise_for_status()
        payload = response.json()
        encoded = str(payload["payload"]["data"])
        return base64.b64decode(encoded).decode("utf-8").strip()

    def ensure_api_credentials(
        self,
        *,
        secret_id: str | None = None,
        project_id: str | None = None,
        env_file: Path | None = None,
    ) -> str:
        """Activate Vertex AI ADC, environment key, or Secret Manager key for Gemini.

        Returns the credential source identifier (never the secret value itself).
        """
        self.load_dotenv_if_present(env_file)

        if os.environ.get("GOOGLE_GENAI_USE_VERTEXAI", "").lower() in {
            "1",
            "true",
            "yes",
        } or os.environ.get("GOOGLE_GENAI_USE_ENTERPRISE", "").lower() in {"1", "true", "yes"}:
            return "vertex_ai_adc"

        existing = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
        if existing and not existing.strip().startswith("your-"):
            os.environ["GOOGLE_API_KEY"] = existing.strip()
            return "environment"

        resolved_secret_id = (
            secret_id or os.environ.get("SUMMIT26_GEMINI_SECRET_ID", "GEMINI_API_KEY")
        ).strip()
        secret_value = self.fetch_secret_from_secret_manager(
            secret_id=resolved_secret_id,
            project_id=project_id,
        )
        os.environ["GOOGLE_API_KEY"] = secret_value
        return "google_cloud_secret_manager"

    def resolve_maps_api_key(
        self,
        *,
        secret_id: str | None = None,
        project_id: str | None = None,
    ) -> str:
        """Resolve optional Maps API key from env or Secret Manager, or empty string."""
        existing = os.environ.get("MAPS_API_KEY", "").strip()
        if existing and not existing.startswith("your-"):
            return existing
        if os.environ.get("SUMMIT26_FETCH_MAPS_SECRET", "false").lower() in {"1", "true", "yes"}:
            resolved_secret_id = (
                secret_id or os.environ.get("SUMMIT26_MAPS_SECRET_ID", "MAPS_API_KEY")
            ).strip()
            return self.fetch_secret_from_secret_manager(
                secret_id=resolved_secret_id,
                project_id=project_id,
            )
        return ""


DEFAULT_SECRET_RESOLVER: SecretResolver = SecretResolver()
