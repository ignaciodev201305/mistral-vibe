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
@pytest.mark.parametrize("verdict", ["clear", "challenge", "invalid"])
async def test_adversarial_review_challenges_verified_draft_once_without_leakage(
    backend_contract_mistral_api: respx.Route,
    backend_contract_mistral_response: Callable[..., httpx.Response],
    tmp_path: Path,
    process_services: ProcessServices,
    monkeypatch: pytest.MonkeyPatch,
    verdict: str,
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

    def evidence_tag(check_id: str) -> str:
        extra = []
        if check_id == "check2":
            extra.append({
                "id": "review",
                "files": ["smoke.py"],
                "checks": [check_id],
                "evidence": "same metadata checked",
                "pending": [],
            })
        return json.dumps({
            "status": "verified",
            "checks": [check_id],
            "open": [],
            "requirements": [
                {
                    "id": "R1",
                    "files": ["smoke.py"],
                    "checks": [check_id],
                    "evidence": "check_output_marker",
                    "pending": [],
                },
                *extra,
            ],
        })

    monkeypatch.delenv("VIBE_EVIDENCE_COMPLETION", raising=False)
    monkeypatch.delenv("VIBE_REQUIREMENT_TRACEABILITY", raising=False)
    monkeypatch.setenv("VIBE_ADVERSARIAL_REVIEW", "1")
    monkeypatch.setenv("VIBE_OUTPUT_LIMIT_RETRIES", "0")

    review_json = (
        '{"verdict":"clear"}'
        if verdict == "clear"
        else '{"verdict":"challenge","risk":"same metadata","steps":"change content and restore mtime"}'
    )
    if verdict == "invalid":
        review_json = "malformed"
    correct = """import sys

def changed(a, b):
    return a != b

assert changed(b"a", b"bb")
print("check_output_marker")
if "--counterexample" in sys.argv:
    assert changed(b"x=1", b"x=2")
    print("same metadata checked")
"""
    buggy = correct.replace("return a != b", "return len(a) != len(b)")
    responses: list[httpx.Response] = [
        tool(
            "write1",
            "write_file",
            path="smoke.py",
            content=buggy if verdict == "challenge" else correct,
        ),
        tool("check1", "bash", command="python smoke.py"),
        backend_contract_mistral_response(
            f"Draft answer SECRET_DRAFT_SENTINEL.\n<vibe-evidence>{evidence_tag('check1')}</vibe-evidence>"
        ),
        backend_contract_mistral_response(review_json),
    ]
    if verdict == "challenge":
        responses.extend([
            tool("probe", "bash", command="python smoke.py --counterexample"),
            tool("fix", "write_file", path="smoke.py", content=correct),
            tool("check2", "bash", command="python smoke.py --counterexample"),
            backend_contract_mistral_response(
                f"Verified.\n<vibe-evidence>{evidence_tag('check2')}</vibe-evidence>"
            ),
        ])
    responses.append(backend_contract_mistral_response("A new turn"))

    backend_contract_mistral_api.mock(side_effect=responses)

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
                "<t3_code_instructions>\n- Control reminder\n</t3_code_instructions>\n"
                "<user_request>\nContext handoff (delta_since_target_last_seen):\n"
                "## Acceptance criteria\n- Historical criterion\nUser message:\n"
                "Implement changes.\n## Acceptance criteria\n- Detect changed content\n"
                "</user_request>"
            )
        ]
        answers = [
            entry.text
            for entry in session.history
            if isinstance(entry, PublicMessageEntry) and entry.role == "assistant"
        ]

        assert (tmp_path / "smoke.py").exists()
        assert b"R1" in backend_contract_mistral_api.calls[0].request.content
        assert (
            b"Evidence ID: check1"
            in backend_contract_mistral_api.calls[2].request.content
        )

        review_request = backend_contract_mistral_api.calls[3].request.content
        assert b"Detect changed content" in review_request
        assert b"Historical criterion" not in review_request
        assert b"Control reminder" not in review_request
        assert b"smoke.py" in review_request
        assert b"def changed" in review_request
        assert not json.loads(review_request).get("tools")
        assert b"check_output_marker" in review_request
        assert b"SECRET_DRAFT_SENTINEL" not in review_request

        assert "<vibe-evidence>" not in str(events)
        if verdict == "clear":
            assert backend_contract_mistral_api.call_count == 4
            assert answers == ["Draft answer SECRET_DRAFT_SENTINEL."]
        elif verdict == "invalid":
            assert "Independent review unavailable" in answers[0]
        else:
            assert (
                b"change content and restore mtime"
                in backend_contract_mistral_api.calls[4].request.content
            )
            assert backend_contract_mistral_api.call_count == 8
            assert (
                b"Evidence ID: check2"
                in backend_contract_mistral_api.calls[7].request.content
            )
            assert "SECRET_DRAFT_SENTINEL" not in str(events)
            assert (
                b"AssertionError"
                in backend_contract_mistral_api.calls[5].request.content
            )
            assert answers == ["Verified."]

        _ = [event async for event in session.act("A simple question")]
        assert backend_contract_mistral_api.call_count == (
            9 if verdict == "challenge" else 5
        )
    finally:
        await connection.host.close()
