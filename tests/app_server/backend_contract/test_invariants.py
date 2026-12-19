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
async def test_invariant_driven_disabled_accepts_unverified_edit(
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

    monkeypatch.delenv("VIBE_EVIDENCE_COMPLETION", raising=False)
    monkeypatch.delenv("VIBE_REQUIREMENT_TRACEABILITY", raising=False)
    monkeypatch.delenv("VIBE_ADVERSARIAL_REVIEW", raising=False)
    monkeypatch.delenv("VIBE_CROSS_COMPONENT_REASONING", raising=False)
    monkeypatch.setenv("VIBE_INVARIANT_DRIVEN", "0")
    monkeypatch.setenv("VIBE_OUTPUT_LIMIT_RETRIES", "0")

    backend_contract_mistral_api.mock(
        side_effect=[
            tool("w1", "write_file", path="persistence/repo.py", content="REPO = 1\n"),
            backend_contract_mistral_response("Unverified invariant draft"),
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
        _ = [
            event
            async for event in session.act(
                "Update persistence/repo.py. Writes must be atomic."
            )
        ]
        answers = [
            entry.text
            for entry in session.history
            if isinstance(entry, PublicMessageEntry) and entry.role == "assistant"
        ]
        assert backend_contract_mistral_api.call_count == 2
        assert answers == ["Unverified invariant draft"]
    finally:
        await connection.host.close()


@pytest.mark.both_paths
@pytest.mark.asyncio
async def test_invariant_driven_enables_stack_retries_unverified_and_feeds_reviewer(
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

    def evidence_tag(checks: list[str], evidence_line: str) -> str:
        return json.dumps({
            "status": "verified",
            "checks": checks,
            "open": [],
            "requirements": [
                {
                    "id": "R1",
                    "files": ["persistence/repo.py"],
                    "checks": checks,
                    "evidence": evidence_line,
                    "pending": [],
                }
            ],
        })

    read_file = tmp_path / "persistence" / "notes.py"
    read_file.parent.mkdir(parents=True)
    read_file.write_text("# READ_PROSE_SENTINEL\n")

    monkeypatch.delenv("VIBE_EVIDENCE_COMPLETION", raising=False)
    monkeypatch.delenv("VIBE_REQUIREMENT_TRACEABILITY", raising=False)
    monkeypatch.delenv("VIBE_ADVERSARIAL_REVIEW", raising=False)
    monkeypatch.delenv("VIBE_CROSS_COMPONENT_REASONING", raising=False)
    monkeypatch.setenv("VIBE_INVARIANT_DRIVEN", "1")
    monkeypatch.setenv("VIBE_OUTPUT_LIMIT_RETRIES", "0")

    backend_contract_mistral_api.mock(
        side_effect=[
            tool("r1", "read_file", path="persistence/notes.py"),
            tool("w1", "write_file", path="persistence/repo.py", content="REPO = 1\n"),
            tool(
                "w2",
                "write_file",
                path="persistence/verify.py",
                content='print("basic_ok")\n',
            ),
            tool(
                "w3",
                "write_file",
                path="persistence/test_atomic.py",
                content='print("atomic_write_ok")\n',
            ),
            tool("check1", "bash", command="python persistence/verify.py"),
            backend_contract_mistral_response(
                f"Draft SECRET_DRAFT_SENTINEL.\n<vibe-evidence>{evidence_tag(['check1'], 'basic_ok')}</vibe-evidence>"
            ),
            tool("check2", "bash", command="python persistence/test_atomic.py"),
            backend_contract_mistral_response(
                f"Verified invariant.\n<vibe-evidence>{evidence_tag(['check2'], 'atomic_write_ok')}</vibe-evidence>"
            ),
            backend_contract_mistral_response('{"verdict":"clear"}'),
            backend_contract_mistral_response("A simple follow-up answer"),
        ]
    )

    connection = await connect_backend_contract_host(
        session_options=SessionOptions(
            cwd=str(tmp_path),
            enabled_tools=["read_file", "write_file", "bash"],
            auto_approve=True,
        ),
        capabilities=ClientCapabilities(),
        process_services=process_services,
    )
    try:
        session = await connection.host.open_session()
        events = [
            event
            async for event in session.act(
                "Implement changes.\n## Acceptance criteria\n"
                "- Persistence writes must be atomic."
            )
        ]
        answers = [
            entry.text
            for entry in session.history
            if isinstance(entry, PublicMessageEntry) and entry.role == "assistant"
        ]

        start_request = backend_contract_mistral_api.calls[0].request.content
        assert b"R1" in start_request
        assert b"I1 [atomicity]" in start_request

        retry_request = backend_contract_mistral_api.calls[6].request.content
        assert b"Unverified relevant invariants: I1" in retry_request

        review_request = backend_contract_mistral_api.calls[8].request.content
        assert b"invariants" in review_request
        assert b"cross_component" in review_request
        assert b"atomicity" in review_request
        assert b"SECRET_DRAFT_SENTINEL" not in review_request
        assert b"READ_PROSE_SENTINEL" not in review_request

        assert "<vibe-evidence>" not in str(events)
        assert "SECRET_DRAFT_SENTINEL" not in str(events)
        assert backend_contract_mistral_api.call_count == 9
        assert answers == ["Verified invariant."]

        _ = [event async for event in session.act("A simple question")]
        assert backend_contract_mistral_api.call_count == 10
    finally:
        await connection.host.close()
