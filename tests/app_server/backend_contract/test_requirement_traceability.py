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
@pytest.mark.parametrize("reuse_stale", [False, True])
async def test_requirement_traceability_retries_missing_requirement_until_new_evidence(
    backend_contract_mistral_api: respx.Route,
    backend_contract_mistral_response: Callable[..., httpx.Response],
    tmp_path: Path,
    process_services: ProcessServices,
    monkeypatch: pytest.MonkeyPatch,
    reuse_stale: bool,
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

    monkeypatch.delenv("VIBE_EVIDENCE_COMPLETION", raising=False)
    monkeypatch.setenv("VIBE_REQUIREMENT_TRACEABILITY", "1")
    monkeypatch.setenv("VIBE_OUTPUT_LIMIT_RETRIES", "0")

    missing_r2_tag = json.dumps({
        "status": "verified",
        "checks": ["check1"],
        "open": [],
        "requirements": [
            {
                "id": "R1",
                "files": ["smoke.py"],
                "checks": ["check1"],
                "evidence": "snapshot passed",
                "pending": [],
            }
        ],
    })
    snapshot_check = "check1" if reuse_stale else "check2"
    complete_tag = json.dumps({
        "status": "verified",
        "checks": ["check1", "check2"] if reuse_stale else ["check2"],
        "open": [],
        "requirements": [
            {
                "id": "R1",
                "files": ["smoke.py"],
                "checks": [snapshot_check],
                "evidence": "snapshot passed",
                "pending": [],
            },
            {
                "id": "R2",
                "files": ["smoke.py"],
                "checks": ["check2"],
                "evidence": "graph patched",
                "pending": [],
            },
        ],
    })

    backend_contract_mistral_api.mock(
        side_effect=[
            tool(
                "write1",
                "write_file",
                path="smoke.py",
                content="print('snapshot passed')\nprint('graph patched')\n",
            ),
            tool("check1", "bash", command="python smoke.py"),
            backend_contract_mistral_response(
                f"Draft missing R2.\n<vibe-evidence>{missing_r2_tag}</vibe-evidence>"
            ),
            tool("check2", "bash", command="python smoke.py"),
            backend_contract_mistral_response(
                f"Verified.\n<vibe-evidence>{complete_tag}</vibe-evidence>"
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
        events = [
            event
            async for event in session.act(
                "Implement changes.\n## Acceptance criteria\n- Refresh snapshot\n- Patch graph"
            )
        ]
        answers = [
            entry.text
            for entry in session.history
            if isinstance(entry, PublicMessageEntry) and entry.role == "assistant"
        ]

        assert (tmp_path / "smoke.py").exists()
        assert backend_contract_mistral_api.call_count == 5

        first_request = backend_contract_mistral_api.calls[0].request.content
        assert b"R1" in first_request
        assert b"R2" in first_request

        assert (
            b"Evidence ID: check1"
            in backend_contract_mistral_api.calls[2].request.content
        )
        assert (
            b"Evidence ID: check2"
            in backend_contract_mistral_api.calls[4].request.content
        )

        assert "Draft missing R2." not in str(events)
        assert "<vibe-evidence>" not in str(events)
        if reuse_stale:
            assert len(answers) == 1
            assert "Partial result" in answers[0]
            assert "Missing R2" in answers[0]
            assert "stale check: check1" in answers[0]
        else:
            assert answers == ["Verified."]

        _ = [event async for event in session.act("A simple question")]
        assert backend_contract_mistral_api.call_count == 6
    finally:
        await connection.host.close()


@pytest.mark.both_paths
@pytest.mark.asyncio
async def test_only_current_acceptance_criteria_reach_verification(
    backend_contract_mistral_api: respx.Route,
    backend_contract_mistral_response: Callable[..., httpx.Response],
    tmp_path: Path,
    process_services: ProcessServices,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VIBE_REQUIREMENT_TRACEABILITY", "1")
    backend_contract_mistral_api.mock(
        return_value=backend_contract_mistral_response("OK")
    )
    connection = await connect_backend_contract_host(
        session_options=SessionOptions(cwd=str(tmp_path)),
        capabilities=ClientCapabilities(),
        process_services=process_services,
    )
    history = "## Acceptance criteria\n- Historical criterion"
    try:
        session = await connection.host.open_session()
        for criteria in ("", "\n## Acceptance criteria\n- First item\n- Second item"):
            current = "Write the guide.\n- React concepts" + criteria
            combined = (
                "<t3_code_instructions>\n- Coordinate tools\n</t3_code_instructions>\n"
                "<user_request>\nContext handoff (full_thread_summary):\n"
                f"{history}\nUser message:\n{current}\n</user_request>\n"
                "<runtime_info>session</runtime_info>\n<workspace_folders>\n/work\n</workspace_folders>"
            )
            for text, length in (
                (current, None),
                (current + "\n\n" + history, len(current)),
                (combined, None),
            ):
                _ = [
                    event async for event in session.act(text, user_text_length=length)
                ]
                request = json.loads(
                    backend_contract_mistral_api.calls[-1].request.content
                )
                message = json.dumps(request["messages"][-1]["content"])
                assert "Write the guide." in message
                if length is not None or text == combined:
                    assert "Historical criterion" in message
                assert "R1: Historical criterion" not in message
                assert "R3:" not in message
                if criteria:
                    assert "R1: First item" in message
                    assert "R2: Second item" in message
                else:
                    assert "R1:" not in message
    finally:
        await connection.host.close()
