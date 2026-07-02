import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


@pytest.mark.parametrize("env_name", ["OPENAI_API_KEY"])
def test_create_app_imports_health_router(monkeypatch, env_name):
    monkeypatch.setenv(env_name, "test-key")

    from vehicle_assistant.main import create_app

    app = create_app()

    assert app is not None
    assert any(
        getattr(route, "path", None) == "/api/v1/health"
        for route in app.router.routes
    )
