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
async def test_cross_component_disabled_accepts_unverified_multi_component_edit(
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
    monkeypatch.setenv("VIBE_CROSS_COMPONENT_REASONING", "0")
    monkeypatch.setenv("VIBE_OUTPUT_LIMIT_RETRIES", "0")

    backend_contract_mistral_api.mock(
        side_effect=[
            tool("w1", "write_file", path="api/routes.py", content="ROUTE = 1\n"),
            tool("w2", "write_file", path="persistence/repo.py", content="REPO = 1\n"),
            backend_contract_mistral_response("Unverified multi-component draft"),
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
        _ = [event async for event in session.act("Update api and persistence")]
        answers = [
            entry.text
            for entry in session.history
            if isinstance(entry, PublicMessageEntry) and entry.role == "assistant"
        ]
        assert backend_contract_mistral_api.call_count == 3
        assert answers == ["Unverified multi-component draft"]
    finally:
        await connection.host.close()


@pytest.mark.both_paths
@pytest.mark.asyncio
async def test_cross_component_enables_stack_retries_unverified_subsystem_and_feeds_reviewer(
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
                    "files": ["api/routes.py", "persistence/repo.py"],
                    "checks": checks,
                    "evidence": evidence_line,
                    "pending": [],
                }
            ],
        })

    client_file = tmp_path / "client" / "api.ts"
    client_file.parent.mkdir(parents=True)
    client_file.write_text("export const CLIENT_PROSE_SENTINEL = true;\n")

    monkeypatch.delenv("VIBE_EVIDENCE_COMPLETION", raising=False)
    monkeypatch.delenv("VIBE_REQUIREMENT_TRACEABILITY", raising=False)
    monkeypatch.delenv("VIBE_ADVERSARIAL_REVIEW", raising=False)
    monkeypatch.setenv("VIBE_CROSS_COMPONENT_REASONING", "1")
    monkeypatch.setenv("VIBE_OUTPUT_LIMIT_RETRIES", "0")

    api_route = (
        "class UserSchema(BaseModel):\n"
        "    id: str\n"
        '@router.get("/users")\n'
        "def list_users():\n"
        "    return []\n"
    )
    api_verify = 'print("api_verified_marker")\n'
    persistence_verify = 'print("persistence_verified_marker")\n'

    backend_contract_mistral_api.mock(
        side_effect=[
            tool("r1", "read_file", path="client/api.ts"),
            tool("w1", "write_file", path="api/routes.py", content=api_route),
            tool("w2", "write_file", path="persistence/repo.py", content="REPO = 1\n"),
            tool("w3", "write_file", path="api/verify.py", content=api_verify),
            tool(
                "w4",
                "write_file",
                path="persistence/verify.py",
                content=persistence_verify,
            ),
            tool("check1", "bash", command="python api/verify.py"),
            backend_contract_mistral_response(
                f"Draft SECRET_DRAFT_SENTINEL.\n<vibe-evidence>{evidence_tag(['check1'], 'api_verified_marker')}</vibe-evidence>"
            ),
            tool("check2", "bash", command="python api/verify.py"),
            tool("check3", "bash", command="python persistence/verify.py"),
            backend_contract_mistral_response(
                f"Verified both.\n<vibe-evidence>{evidence_tag(['check2', 'check3'], 'persistence_verified_marker')}</vibe-evidence>"
            ),
            backend_contract_mistral_response('{"verdict":"clear"}'),
            backend_contract_mistral_response("A new turn"),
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
                "Implement changes.\n## Acceptance criteria\n- Sync api and persistence"
            )
        ]
        answers = [
            entry.text
            for entry in session.history
            if isinstance(entry, PublicMessageEntry) and entry.role == "assistant"
        ]

        # Requirements and cross-component instructions are injected on turn start.
        assert b"R1" in backend_contract_mistral_api.calls[0].request.content
        assert (
            b"multiple subsystems"
            in backend_contract_mistral_api.calls[0].request.content
        )

        # Retry feedback names the unverified persistence subsystem.
        retry_request = backend_contract_mistral_api.calls[7].request.content
        assert b"Unverified affected components: persistence" in retry_request

        # Review request carries cross_component summary without draft or read prose.
        review_request = backend_contract_mistral_api.calls[10].request.content
        assert b"cross_component" in review_request
        assert b"api" in review_request
        assert b"persistence" in review_request
        assert b"client" in review_request
        assert b"route_or_endpoint" in review_request
        assert b"SECRET_DRAFT_SENTINEL" not in review_request
        assert b"CLIENT_PROSE_SENTINEL" not in review_request

        assert "<vibe-evidence>" not in str(events)
        assert "SECRET_DRAFT_SENTINEL" not in str(events)
        assert backend_contract_mistral_api.call_count == 11
        assert answers == ["Verified both."]

        _ = [event async for event in session.act("A simple question")]
        assert backend_contract_mistral_api.call_count == 12
    finally:
        await connection.host.close()
