"""Tests for SecretResolver, live project ID validation, web server, and engine cleanup."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from summit26.config import SummitConfig
from summit26.secrets import SecretResolver


class TestSecretsAndValidation:
    """Verify credential resolution order and fail-closed project validation."""

    def test_validate_live_project_id_rejects_placeholders(self) -> None:
        for bad in ("", "   ", "your-gcp-project-id", "<project-id>", "example-project-id"):
            with pytest.raises(ValueError, match="GOOGLE_CLOUD_PROJECT"):
                SummitConfig.validate_live_project_id(bad)

        assert SummitConfig.validate_live_project_id("valid-demo-proj") == "valid-demo-proj"

    def test_ensure_api_credentials_vertex_and_env(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        resolver = SecretResolver()
        missing_env = tmp_path / "nonexistent.env"

        monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "TRUE")
        assert resolver.ensure_api_credentials(env_file=missing_env) == "vertex_ai_adc"

        monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "false")
        monkeypatch.setenv("GEMINI_API_KEY", "test-runtime-key")
        monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
        assert resolver.ensure_api_credentials(env_file=missing_env) == "environment"

    def test_resolve_maps_api_key_ignores_placeholder(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        resolver = SecretResolver()
        monkeypatch.setenv("MAPS_API_KEY", "your-google-maps-api-key")
        monkeypatch.setenv("SUMMIT26_FETCH_MAPS_SECRET", "false")
        assert resolver.resolve_maps_api_key() == ""

        monkeypatch.setenv("MAPS_API_KEY", "actual-demo-maps-key")
        assert resolver.resolve_maps_api_key() == "actual-demo-maps-key"

    def test_resolve_maps_api_key_reads_custom_secret_id_from_env(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        resolver = SecretResolver()
        captured: dict[str, str] = {}

        def fake_fetch(secret_id: str, *, project_id: str | None = None) -> str:
            captured["secret_id"] = secret_id
            del project_id
            return "SECRET_MANAGER_MAPS_KEY"

        monkeypatch.delenv("MAPS_API_KEY", raising=False)
        monkeypatch.setenv("SUMMIT26_FETCH_MAPS_SECRET", "true")
        monkeypatch.setenv("SUMMIT26_MAPS_SECRET_ID", "google_map_api_key")
        monkeypatch.setattr(resolver, "fetch_secret_from_secret_manager", fake_fetch)

        assert resolver.resolve_maps_api_key() == "SECRET_MANAGER_MAPS_KEY"
        assert captured["secret_id"] == "google_map_api_key"


class TestWebServerAndCleanupUtility:
    """Verify web dashboard routes and fail-closed engine cleanup validation."""

    @staticmethod
    def _load_module(rel_path: str, mod_name: str) -> Any:
        file_path = Path(__file__).resolve().parent.parent / rel_path
        spec = importlib.util.spec_from_file_location(mod_name, file_path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_web_server_healthz_and_index_maps_key_injection(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("MAPS_API_KEY", "DEMO_INJECTED_MAPS_KEY")
        web_mod = self._load_module("web/server.py", "summit26_web_server")
        client = TestClient(web_mod.app)

        health = client.get("/healthz")
        assert health.status_code == 200
        assert health.json() == {"status": "healthy"}

        index = client.get("/")
        assert index.status_code == 200
        assert "DEMO_INJECTED_MAPS_KEY" in index.text
        assert "__MAPS_API_KEY_PLACEHOLDER__" not in index.text

    def test_delete_all_engines_fails_closed_on_placeholder_project(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "your-gcp-project-id")
        cleanup_mod = self._load_module("utils/delete_all_engines.py", "summit26_cleanup")
        with pytest.raises(ValueError, match="GOOGLE_CLOUD_PROJECT"):
            cleanup_mod.EngineCleanupUtility.from_env()
