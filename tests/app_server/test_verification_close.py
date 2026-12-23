from __future__ import annotations

import json

import pytest

from vibe.app_server._evidence_completion import EvidenceCompletion


def _policy() -> EvidenceCompletion:
    policy = EvidenceCompletion(
        requirements={},
        persistent_task_state=True,
        invariant_driven=True,
        prompt="Writes must be atomic.",
    )
    policy.record("edit", "write_file", {"path": "src/store.py"}, "", False)
    return policy


def _response(check: str, status: str = "verified") -> str:
    report = json.dumps({
        "status": status,
        "open": [] if status == "verified" else ["External check missing."],
        "checks": [check],
    })
    return (
        "All tasks are complete.\n## CLI contract\n```\ntool search <query>\n```\n"
        "## Tests\nAll 300 tests passed.\n## Limitations\nOnly local files are indexed.\n"
        "Evidence ID: FAKE\n<vibe-evidence>" + report + "</vibe-evidence>"
    )


def test_exhausted_coverage_preserves_usage_without_accepting_the_draft() -> None:
    policy = _policy()
    for cid in ("first", "last"):
        policy.record(
            cid, "bash", {"command": "cargo test"}, "test unrelated ... ok", False
        )
        decision = policy.evaluate(_response(cid))
        if cid == "first":
            assert decision.action == "retry"
            assert "tool search" not in decision.text
            continue
        assert decision.reason == "exhausted"
        assert "tool search <query>" in decision.text
        assert "Only local files" in decision.text
        assert "I1" in decision.text
        for private in ["FAKE", "All tasks", "300 tests", "vibe-evidence"]:
            assert private not in decision.text
        state = policy.task_snapshot("s", "t", "/repo", decision)
        assert state and state.status == "unverified"
        assert "I1" in str(state.pending)


def test_stale_or_invented_ids_cannot_publish_any_draft_section() -> None:
    policy = _policy()
    assert policy.evaluate(_response("fake")).action == "retry"
    decision = policy.evaluate(_response("fake2"))
    assert "tool search" not in decision.text


def test_review_outage_keeps_valid_documentation_and_no_success_claim() -> None:
    policy = _policy()
    policy.record("test", "bash", {"command": "pytest"}, "test_atomic PASSED", False)
    valid = policy.evaluate(_response("test"))
    assert valid.reason == "verified"
    result = policy.incomplete_review(valid)
    assert "review unavailable" in result.text
    assert "tool search" in result.text
    assert "300 tests" not in result.text


@pytest.mark.parametrize("status", ["partial", "unverified", "blocked", "failed"])
def test_incomplete_status_survives_review_and_checkpoint(status: str) -> None:
    policy = _policy()
    policy.record("test", "bash", {"command": "pytest"}, "test_atomic PASSED", False)
    result = policy.incomplete_review(policy.evaluate(_response("test", status)))
    assert "tool search" in result.text
    assert "All tasks" not in result.text
    state = policy.task_snapshot("s", "t", "/repo", result)
    assert state and state.status == status
    assert "External check missing." in state.pending
