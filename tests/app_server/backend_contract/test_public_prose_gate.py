from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
import subprocess

import httpx
import pytest
import respx

from tests.app_server.backend_contract.conftest import connect_backend_contract_host
from vibe.app_server._process_services import ProcessServices
from vibe.app_server.models import PublicMessageEntry
from vibe.app_server.protocol import ClientCapabilities, SessionOptions


@pytest.mark.both_paths
@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["observe", "enforce", "off"])
async def test_public_prose_final_answer(
    backend_contract_mistral_api: respx.Route,
    backend_contract_mistral_response: Callable[..., httpx.Response],
    tmp_path: Path,
    process_services: ProcessServices,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    (tmp_path / "README.md").write_text(
        "Para ejecutar las pruebas, instala primero las dependencias del proyecto."
    )
    monkeypatch.setenv("VIBE_EVIDENCE_COMPLETION", "1")
    monkeypatch.setenv("VIBE_PUBLIC_PROSE", mode)
    monkeypatch.setenv("VIBE_PUBLIC_PROSE_ROOT", str(tmp_path))
    backend_contract_mistral_api.mock(
        side_effect=[
            backend_contract_mistral_response("False success"),
            backend_contract_mistral_response("Still verified"),
            backend_contract_mistral_response("Next answer"),
        ]
    )
    connection = await connect_backend_contract_host(
        session_options=SessionOptions(cwd=str(tmp_path)),
        capabilities=ClientCapabilities(),
        process_services=process_services,
    )
    try:
        session = await connection.host.open_session()
        events = [event async for event in session.act("/github-standard aplica")]
        answers = [
            entry.text
            for entry in session.history
            if isinstance(entry, PublicMessageEntry) and entry.role == "assistant"
        ]
        if mode == "enforce":
            assert len(answers) == 1
            assert "README.md" in answers[0] and "parcial" in answers[0]
            assert "False success" not in str(events)
            assert "Still verified" not in str(events)
            _ = [event async for event in session.act("Unrelated question")]
            assert backend_contract_mistral_api.call_count == 3
        else:
            assert answers == ["False success"]
    finally:
        await connection.host.close()
