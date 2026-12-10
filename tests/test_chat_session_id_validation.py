"""POST /api/chat/sessions must validate the session id like every history endpoint.

Regression for the 2026-12-10 QA finding: the create-session route joined the raw
request-body ``id`` into ``user_data/chat_history/<id>.json`` while the sibling
history routes already used ``_safe_session_id``. ``{"id": "../../x"}`` wrote a
JSON file outside the chat-history directory (and could overwrite settings).
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api import routes_chat


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    history_dir = tmp_path / "chat_history"
    history_dir.mkdir()
    monkeypatch.setattr(routes_chat, "_history_dir", str(history_dir))

    app = FastAPI()
    app.include_router(routes_chat.router)
    return TestClient(app)


def test_traversal_session_id_is_rejected(client: TestClient, tmp_path: Path) -> None:
    response = client.post("/api/chat/sessions", json={"id": "../../escape", "name": "x"})

    assert response.status_code == 400, response.text
    assert not (tmp_path / "escape.json").exists()


def test_absolute_style_and_slash_ids_are_rejected(client: TestClient) -> None:
    for bad in ("a/b", "..", "x\\y", "a b"):
        response = client.post("/api/chat/sessions", json={"id": bad})
        assert response.status_code == 400, (bad, response.text)


def test_legal_session_id_still_creates_the_file(client: TestClient, tmp_path: Path) -> None:
    response = client.post("/api/chat/sessions", json={"id": "qa-legal_1", "name": "probe"})

    assert response.status_code == 200, response.text
    assert response.json()["session_id"] == "qa-legal_1"
    assert (tmp_path / "chat_history" / "qa-legal_1.json").is_file()


def test_missing_id_falls_back_to_a_timestamp_session(client: TestClient) -> None:
    response = client.post("/api/chat/sessions", json={"name": "no id"})

    assert response.status_code == 200, response.text
    assert response.json()["session_id"].isdigit()
