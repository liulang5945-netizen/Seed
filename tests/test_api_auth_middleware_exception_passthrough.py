"""The JWT auth middleware must not rewrite application errors as auth failures.

Regression for the 2026-12-10 QA finding: when auth is disabled (the desktop
default) the middleware used to call the wrapped app *inside* its own ``try``,
so any route exception surfaced as ``503 {"detail": "Authentication service
unavailable"}`` instead of the real 500. That masked the workbench failure and
made every server-side crash look like an authentication outage.
"""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.app import JWTAuthMiddleware
from api.legacy_bridge import get_legacy_auth_manager


def _throwing_app() -> FastAPI:
    app = FastAPI()

    @app.get("/boom")
    def boom() -> dict[str, str]:
        raise RuntimeError("business route exploded")

    @app.get("/ok")
    def ok() -> dict[str, str]:
        return {"status": "ok"}

    return app


def test_route_exception_is_not_masked_as_authentication_failure(monkeypatch) -> None:
    # Auth disabled = the desktop default; force it so the test does not depend on
    # the developer machine's auth settings.
    manager = get_legacy_auth_manager()
    monkeypatch.setattr(manager, "enabled", False, raising=False)

    client = TestClient(JWTAuthMiddleware(_throwing_app()), raise_server_exceptions=False)
    response = client.get("/boom")

    assert response.status_code == 500, response.text
    assert "Authentication service unavailable" not in response.text


def test_healthy_route_still_passes_through(monkeypatch) -> None:
    manager = get_legacy_auth_manager()
    monkeypatch.setattr(manager, "enabled", False, raising=False)

    client = TestClient(JWTAuthMiddleware(_throwing_app()))
    response = client.get("/ok")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
