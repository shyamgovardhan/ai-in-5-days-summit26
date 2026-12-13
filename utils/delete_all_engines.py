"""Utility to clean up stale Summit26 Vertex AI Agent Engine deployments."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any

_SRC_DIR = str(Path(__file__).resolve().parent.parent / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import google.auth  # noqa: E402
import google.auth.transport.requests  # noqa: E402
import requests  # noqa: E402

from summit26.config import SummitConfig  # noqa: E402
from summit26.observability import ObservabilityConfigurer  # noqa: E402


class EngineCleanupUtility:
    """Deletes Vertex AI Reasoning Engine deployments matching AGENT_ENGINE_DISPLAY_NAME."""

    def __init__(self) -> None:
        self._logger = ObservabilityConfigurer.configure_structured_logging("summit26.cleanup")

    @classmethod
    def from_env(cls) -> tuple[str, str, str]:
        """Validate required project, region, and display name from environment (fail-closed)."""
        project_id = SummitConfig.validate_live_project_id(os.environ.get("GOOGLE_CLOUD_PROJECT"))
        location = os.environ.get("GOOGLE_CLOUD_LOCATION", "australia-southeast1")
        display_name = os.environ.get("AGENT_ENGINE_DISPLAY_NAME", "ai_in_5_days_summit26")
        return project_id, location, display_name

    def run(self) -> int:
        """List and delete matching Reasoning Engines using ADC (fail-closed on missing project)."""
        credentials, ambient_project = google.auth.default()
        credentials.refresh(  # type: ignore[no-untyped-call]  # google-auth untyped
            google.auth.transport.requests.Request()
        )

        project_id = SummitConfig.validate_live_project_id(
            os.environ.get("GOOGLE_CLOUD_PROJECT") or ambient_project
        )
        location = os.environ.get("GOOGLE_CLOUD_LOCATION", "australia-southeast1")
        display_name = os.environ.get("AGENT_ENGINE_DISPLAY_NAME", "ai_in_5_days_summit26")

        list_url = (
            f"https://{location}-aiplatform.googleapis.com/v1beta1/"
            f"projects/{project_id}/locations/{location}/reasoningEngines"
        )
        headers = {
            "Authorization": f"Bearer {credentials.token}",
            "Content-Type": "application/json",
        }
        response = requests.get(list_url, headers=headers, timeout=30)
        if response.status_code != 200:
            self._logger.error(
                "Failed to list Reasoning Engines",
                extra={"event_type": "cleanup_list_error", "status_code": response.status_code},
            )
            return 1

        engines: list[dict[str, Any]] = response.json().get("reasoningEngines", [])
        deleted_count = 0
        for engine in engines:
            if engine.get("displayName") != display_name:
                continue
            name = str(engine.get("name", ""))
            delete_url = f"https://{location}-aiplatform.googleapis.com/v1beta1/{name}?force=true"
            del_resp = requests.delete(delete_url, headers=headers, timeout=30)
            if del_resp.status_code in {200, 202, 204}:
                deleted_count += 1
                self._logger.info(
                    "Initiated Reasoning Engine deletion",
                    extra={"event_type": "cleanup_delete_ok", "resource_name": name},
                )
            else:
                self._logger.warning(
                    "Reasoning Engine deletion failed",
                    extra={
                        "event_type": "cleanup_delete_error",
                        "resource_name": name,
                        "status_code": del_resp.status_code,
                    },
                )
            time.sleep(15)

        self._logger.info(
            "Cleanup complete",
            extra={"event_type": "cleanup_complete", "deleted_count": deleted_count},
        )
        return 0


if __name__ == "__main__":
    raise SystemExit(EngineCleanupUtility().run())
