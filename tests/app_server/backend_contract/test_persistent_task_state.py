from __future__ import annotations

from collections.abc import Callable
import json
from pathlib import Path

import httpx
import pytest
import respx

from tests.app_server.backend_contract.conftest import connect_backend_contract_host
from vibe.app_server._process_services import ProcessServices
from vibe.app_server._runtime import HarnessProcess
from vibe.app_server.models import PublicMessageEntry
from vibe.app_server.protocol import ClientCapabilities, SessionOptions


@pytest.mark.both_paths
@pytest.mark.asyncio
async def test_task_context_survives_reopening_without_reauthorizing_checks(
    backend_contract_persistent_config: None,
    backend_contract_mistral_api: respx.Route,
    backend_contract_mistral_response: Callable[..., httpx.Response],
    tmp_path: Path,
    process_services: ProcessServices,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def tool(cid: str, name: str, **args: str) -> httpx.Response:
        return backend_contract_mistral_response(
            "",
            tool_calls=[
                {
                    "id": cid,
                    "index": 0,
                    "function": {"name": name, "arguments": json.dumps(args)},
                }
            ],
        )

    async def connect():
        return await connect_backend_contract_host(
            session_options=SessionOptions(
                cwd=str(tmp_path),
                enabled_tools=["write_file", "bash"],
                auto_approve=True,
            ),
            capabilities=ClientCapabilities(),
            process_services=process_services,
            process=HarnessProcess(services=process_services),
        )

    monkeypatch.setenv("VIBE_PERSISTENT_TASK_STATE", "1")
    monkeypatch.setenv("VIBE_OUTPUT_LIMIT_RETRIES", "0")
    report = {
        "status": "partial",
        "checks": ["old_check"],
        "open": ["Awaiting fixture"],
        "decisions": ["Keep the old format"],
        "risks": ["Unusual encoding"],
        "requirements": [
            {
                "id": "R1",
                "files": ["smoke.py"],
                "checks": ["old_check"],
                "evidence": "sample passed",
                "pending": [],
            }
        ],
    }
    answer = (
        "Partially done.\n<vibe-evidence>" + json.dumps(report) + "</vibe-evidence>"
    )
    backend_contract_mistral_api.mock(
        side_effect=[
            tool(
                "edit",
                "write_file",
                path="smoke.py",
                content="print('sample passed')\n",
            ),
            tool("old_check", "bash", command="python smoke.py"),
            backend_contract_mistral_response(answer),
            backend_contract_mistral_response("A follow-up."),
            backend_contract_mistral_response(answer),
            backend_contract_mistral_response("No edits."),
        ]
    )
    first = await connect()
    try:
        session = await first.host.open_session()
        sid = session.session_id
        _ = [
            event
            async for event in session.act("## Acceptance criteria\n- Parse samples")
        ]
        snapshot = tmp_path / "sessions" / "unified" / sid / "task-state.json"
        saved = json.loads(snapshot.read_text())
        assert saved["status"] == "partial"
        assert saved["requirements"] == ["Parse samples"]
        assert saved["decisions"] == ["Keep the old format"]
        assert saved["risks"] == ["Unusual encoding"]
        assert saved["pending"] == ["Awaiting fixture"]
        assert saved["checks"]
        assert "sample passed" not in snapshot.read_text()
        assert "old_check" not in snapshot.read_text()
        await session.close()
    finally:
        await first.host.close()

    second = await connect()
    try:
        resumed = await second.host.resume_session(sid)
        _ = [event async for event in resumed.act("What remains?")]
        request = backend_contract_mistral_api.calls[3].request.content
        assert b"Historical task state" in request
        assert b"Keep the old format" in request
        assert json.loads(snapshot.read_text()) == saved
        assert all(
            "Historical task state" not in entry.text
            and "Keep the old format" not in entry.text
            for entry in resumed.history
            if isinstance(entry, PublicMessageEntry)
        )
        _ = [event async for event in resumed.act("Continue")]
        assert (
            b"Unknown check old_check"
            in backend_contract_mistral_api.calls[5].request.content
        )
        assert json.loads(snapshot.read_text()) == saved
    finally:
        await second.host.close()
