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
async def test_flow_requires_a_cited_scenario_after_component_checks(
    backend_contract_mistral_api: respx.Route,
    backend_contract_mistral_response: Callable[..., httpx.Response],
    tmp_path: Path,
    process_services: ProcessServices,
    monkeypatch: pytest.MonkeyPatch,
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

    def answer(body: str, checks: list[str], evidence: str) -> httpx.Response:
        report = {
            "status": "verified",
            "checks": checks,
            "open": [],
            "requirements": [
                {
                    "id": "R1",
                    "files": ["api/routes.py", "persistence/repo.py"],
                    "checks": checks,
                    "evidence": evidence,
                    "pending": [],
                }
            ],
        }
        return backend_contract_mistral_response(
            f"{body}\n<vibe-evidence>{json.dumps(report)}</vibe-evidence>"
        )

    monkeypatch.setenv("VIBE_END_TO_END_VERIFICATION", "1")
    monkeypatch.setenv("VIBE_OUTPUT_LIMIT_RETRIES", "0")
    tests = tmp_path / "tests" / "e2e"
    tests.mkdir(parents=True)
    (tests / "test_flow.py").write_text(
        "from api.routes import save, load\n"
        "def test_reopen(tmp_path):\n"
        "    path = tmp_path / 'items'\n"
        "    save(path, 'one')\n"
        "    save(path, 'two')\n"
        "    assert load(path) == 'two'\n"
        "    print('reopened latest value')\n"
    )
    backend_contract_mistral_api.mock(
        side_effect=[
            tool(
                "api",
                "write_file",
                path="api/routes.py",
                content="from persistence.repo import save, load\n",
            ),
            tool(
                "db",
                "write_file",
                path="persistence/repo.py",
                content="def save(path, value): path.write_text(value)\ndef load(path): return path.read_text()\n",
            ),
            tool("suite", "bash", command="python -m pytest -q -s"),
            answer("Premature draft", ["suite"], "reopened latest value"),
            tool("fresh", "bash", command="python -m pytest -q -s"),
            tool(
                "flow", "bash", command="python -m pytest tests/e2e/test_flow.py -q -s"
            ),
            answer("Verified reload.", ["fresh", "flow"], "reopened latest value"),
            backend_contract_mistral_response('{"verdict":"clear"}'),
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
        events = [
            event
            async for event in session.act(
                "## Acceptance criteria\n- Reopen the latest saved value"
            )
        ]
        calls = backend_contract_mistral_api.calls
        assert b"exercise a complete flow" in calls[0].request.content
        assert b"Missing passing end-to-end evidence" in calls[4].request.content
        assert b"Evidence ID: flow" in calls[6].request.content
        packet = json.loads(
            json.loads(calls[7].request.content)["messages"][-1]["content"]
        )
        assert packet["flow_checks"] == ["flow"]
        assert "Premature draft" not in str(events)
        assert [
            entry.text
            for entry in session.history
            if isinstance(entry, PublicMessageEntry) and entry.role == "assistant"
        ] == ["Verified reload."]
    finally:
        await connection.host.close()
