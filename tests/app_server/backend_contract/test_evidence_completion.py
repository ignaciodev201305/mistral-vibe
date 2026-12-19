from __future__ import annotations

from collections.abc import Callable
import json
from pathlib import Path

import httpx
import pytest
import respx

from tests.app_server.backend_contract.conftest import connect_backend_contract_host
from vibe.app_server._process_services import ProcessServices
from vibe.app_server.models import PublicMessageEntry
from vibe.app_server.protocol import ClientCapabilities, SessionOptions


@pytest.mark.both_paths
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "outcome", ["disabled", "verified", "failed", "negative", "length"]
)
async def test_only_the_accepted_answer_reaches_history_after_an_edit(
    backend_contract_mistral_api: respx.Route,
    backend_contract_mistral_response: Callable[..., httpx.Response],
    tmp_path: Path,
    process_services: ProcessServices,
    monkeypatch: pytest.MonkeyPatch,
    outcome: str,
) -> None:
    def tool(call_id: str, name: str, **arguments: str) -> httpx.Response:
        return backend_contract_mistral_response(
            "",
            tool_calls=[
                {
                    "id": call_id,
                    "index": 0,
                    "function": {"name": name, "arguments": json.dumps(arguments)},
                }
            ],
        )

    monkeypatch.setenv(
        "VIBE_EVIDENCE_COMPLETION", "0" if outcome == "disabled" else "1"
    )
    monkeypatch.setenv("VIBE_OUTPUT_LIMIT_RETRIES", "0")
    script = {
        "failed": "raise SystemExit(1)\n",
        "negative": """print('{"valid":false}')\n""",
    }.get(outcome, "print('checked')\n")
    backend_contract_mistral_api.mock(
        side_effect=[
            tool("write1", "write_file", path="smoke.py", content=script),
            backend_contract_mistral_response(
                "Unverified draft",
                finish_reason="length" if outcome == "length" else "stop",
            ),
            tool("check1", "bash", command="python smoke.py"),
            backend_contract_mistral_response(
                'Verified.\n<vibe-evidence>{"status":"verified","checks":["check1"],"open":[]}</vibe-evidence>'
            ),
            backend_contract_mistral_response("A new turn"),
        ]
    )
    connection = await connect_backend_contract_host(
        session_options=SessionOptions(
            cwd=str(tmp_path), enabled_tools=["write_file", "bash"], auto_approve=True
        ),
        capabilities=ClientCapabilities(),
        process_services=process_services,
    )
    try:
        session = await connection.host.open_session()
        events = [event async for event in session.act("Write and check a script")]
        answers = [
            entry.text
            for entry in session.history
            if isinstance(entry, PublicMessageEntry) and entry.role == "assistant"
        ]
        assert (tmp_path / "smoke.py").exists()
        if outcome in {"disabled", "length"}:
            assert backend_contract_mistral_api.call_count == 2
            assert answers == ["Unverified draft"]
            return
        assert "Unverified draft" not in str(events)
        assert "<vibe-evidence>" not in str(events)
        assert backend_contract_mistral_api.call_count == 4
        if outcome == "verified":
            assert answers == ["Verified."]
            assert (
                b"Evidence ID: check1"
                in backend_contract_mistral_api.calls.last.request.content
            )
        else:
            assert len(answers) == 1
            assert "Partial result" in answers[0]
            assert "Verified." not in answers[0]

        _ = [event async for event in session.act("A simple question")]
        assert backend_contract_mistral_api.call_count == 5
    finally:
        await connection.host.close()
