from __future__ import annotations

import json

import pytest

from vibe.app_server._evidence_completion import EvidenceCompletion

_REQUIREMENTS = {"R1": "Refresh snapshot", "R2": "Patch graph"}
_REFRESH_CHECK = "check-refresh"
_GRAPH_CHECK = "check-graph"
_REFRESH_COMMAND = "uv run pytest tests/test_refresh.py"
_GRAPH_COMMAND = "uv run pytest tests/test_graph.py"
_REFRESH_EVIDENCE = "test_refresh PASSED"
_GRAPH_EVIDENCE = "test_graph PASSED"


def _completion() -> EvidenceCompletion:
    return EvidenceCompletion(requirements=dict(_REQUIREMENTS))


def _row(
    requirement_id: str,
    *,
    files: list[str] | None = None,
    checks: list[str] | None = None,
    evidence: str = "",
    pending: list[str] | None = None,
) -> dict[str, object]:
    return {
        "id": requirement_id,
        "files": [] if files is None else files,
        "checks": [] if checks is None else checks,
        "evidence": evidence,
        "pending": [] if pending is None else pending,
    }


def _valid_rows() -> list[dict[str, object]]:
    return [
        _row(
            "R1",
            files=["snapshot.py"],
            checks=[_REFRESH_CHECK],
            evidence=_REFRESH_EVIDENCE,
        ),
        _row("R2", files=["graph.py"], checks=[_GRAPH_CHECK], evidence=_GRAPH_EVIDENCE),
    ]


def _answer(
    text: str,
    *,
    requirements: list[dict[str, object]],
    checks: list[str],
    status: str = "verified",
    open_issues: list[str] | None = None,
) -> str:
    payload = {
        "status": status,
        "checks": checks,
        "open": open_issues or [],
        "requirements": requirements,
    }
    encoded = json.dumps(payload, separators=(",", ":"))
    return f"{text}\n<vibe-evidence>{encoded}</vibe-evidence>"


def _verified_candidate(
    rows: list[dict[str, object]], *, checks: list[str] | None = None
) -> str:
    return _answer(
        "Implemented both requirements.",
        requirements=rows,
        checks=[_REFRESH_CHECK, _GRAPH_CHECK] if checks is None else checks,
    )


def _record_write(completion: EvidenceCompletion, call_id: str, path: str) -> None:
    completion.record(
        call_id=call_id,
        name="write_file",
        arguments={"path": path, "content": "new"},
        output="ok",
        failed=False,
    )


def _record_check(
    completion: EvidenceCompletion,
    call_id: str,
    *,
    command: str,
    output: str,
    failed: bool = False,
) -> None:
    completion.record(
        call_id=call_id,
        name="bash",
        arguments={"command": command},
        output=output,
        failed=failed,
    )


def _record_writes(completion: EvidenceCompletion) -> None:
    _record_write(completion, "write-snapshot", "snapshot.py")
    _record_write(completion, "write-graph", "graph.py")


def _record_verified_turn(completion: EvidenceCompletion) -> None:
    _record_writes(completion)
    _record_check(
        completion,
        _REFRESH_CHECK,
        command=_REFRESH_COMMAND,
        output=f"{_REFRESH_EVIDENCE}\n1 passed",
    )
    _record_check(
        completion,
        _GRAPH_CHECK,
        command=_GRAPH_COMMAND,
        output=f"{_GRAPH_EVIDENCE}\n1 passed",
    )


def test_valid_requirement_rows_replace_the_candidate_without_the_tag() -> None:
    completion = _completion()
    _record_verified_turn(completion)

    decision = completion.evaluate(_verified_candidate(_valid_rows()))

    assert decision.action == "replace"
    assert decision.text == "Implemented both requirements."
    assert "<vibe-evidence>" not in decision.text


def test_verified_rejects_an_omitted_graph_patch_requirement() -> None:
    completion = _completion()
    _record_verified_turn(completion)

    decision = completion.evaluate(_verified_candidate(_valid_rows()[:1]))

    assert decision.action == "retry"
    assert "R2" in f"{decision.text}\n{decision.reason}"


@pytest.mark.parametrize("extra_id", ["R1", "R3"])
def test_verified_rejects_repeated_or_undeclared_requirement_ids(extra_id: str) -> None:
    completion = _completion()
    _record_verified_turn(completion)
    _record_check(
        completion,
        "check-refresh-extra",
        command="uv run pytest tests/test_refresh_extra.py",
        output="test_refresh_extra PASSED\n1 passed",
    )
    rows = _valid_rows()
    rows.append(
        _row(
            extra_id,
            files=["snapshot.py"],
            checks=["check-refresh-extra"],
            evidence="test_refresh_extra PASSED",
        )
    )

    decision = completion.evaluate(
        _verified_candidate(
            rows, checks=[_REFRESH_CHECK, _GRAPH_CHECK, "check-refresh-extra"]
        )
    )

    assert decision.action == "retry"


def test_verified_rejects_a_file_that_was_not_recorded() -> None:
    completion = _completion()
    _record_verified_turn(completion)
    rows = _valid_rows()
    rows[1]["files"] = ["unrecorded.py"]

    decision = completion.evaluate(_verified_candidate(rows))

    assert decision.action == "retry"


def test_an_edit_makes_requirement_evidence_stale() -> None:
    completion = _completion()
    _record_verified_turn(completion)
    candidate = _verified_candidate(_valid_rows())
    _record_write(completion, "write-graph-late", "graph.py")

    decision = completion.evaluate(candidate)

    assert decision.action == "retry"


@pytest.mark.parametrize(
    "evidence", ["", "test_refresh FAILED"], ids=["empty", "not-in-output"]
)
def test_verified_rejects_empty_or_false_output_evidence(evidence: str) -> None:
    completion = _completion()
    _record_verified_turn(completion)
    rows = _valid_rows()
    rows[0]["evidence"] = evidence

    decision = completion.evaluate(_verified_candidate(rows))

    assert decision.action == "retry"


def test_verified_rejects_a_failed_check_even_with_a_literal_excerpt() -> None:
    completion = _completion()
    _record_writes(completion)
    _record_check(
        completion,
        _REFRESH_CHECK,
        command=_REFRESH_COMMAND,
        output="test_refresh FAILED\n1 failed",
        failed=True,
    )
    _record_check(
        completion,
        _GRAPH_CHECK,
        command=_GRAPH_COMMAND,
        output=f"{_GRAPH_EVIDENCE}\n1 passed",
    )
    rows = _valid_rows()
    rows[0]["evidence"] = "test_refresh FAILED"

    decision = completion.evaluate(_verified_candidate(rows))

    assert decision.action == "retry"


def test_verified_rejects_reusing_one_excerpt_for_multiple_requirements() -> None:
    completion = _completion()
    _record_verified_turn(completion)
    rows = _valid_rows()
    rows[0]["evidence"] = "1 passed"
    rows[1]["evidence"] = "1 passed"

    decision = completion.evaluate(_verified_candidate(rows))

    assert decision.action == "retry"
    assert "distinct" in decision.text.lower()


@pytest.mark.parametrize(
    "row_checks", [[], ["check-unknown"]], ids=["empty", "unknown"]
)
def test_verified_requires_valid_checks_on_each_row(row_checks: list[str]) -> None:
    completion = _completion()
    _record_verified_turn(completion)
    rows = _valid_rows()
    rows[1]["checks"] = row_checks

    decision = completion.evaluate(_verified_candidate(rows))

    assert decision.action == "retry"


def test_partial_requirement_pending_work_is_visible_in_the_response() -> None:
    completion = _completion()
    _record_writes(completion)
    _record_check(
        completion,
        _REFRESH_CHECK,
        command=_REFRESH_COMMAND,
        output=f"{_REFRESH_EVIDENCE}\n1 passed",
    )
    rows = [
        _row(
            "R1",
            files=["snapshot.py"],
            checks=[_REFRESH_CHECK],
            evidence=_REFRESH_EVIDENCE,
        ),
        _row("R2", pending=["pending measurement", "GUI"]),
    ]

    decision = completion.evaluate(
        _answer(
            "Refresh snapshot is verified; the graph patch still needs review.",
            status="partial",
            checks=[_REFRESH_CHECK],
            requirements=rows,
        )
    )

    assert decision.action == "replace"
    assert "Refresh snapshot is verified" in decision.text
    assert "pending measurement" in decision.text
    assert "GUI" in decision.text
    assert "<vibe-evidence>" not in decision.text


def test_end_to_end_requires_a_quote_from_the_cited_flow() -> None:
    policy = EvidenceCompletion(
        requirements={"R1": "Reload saved data"}, end_to_end=True
    )
    files = ["api/routes.py", "db/repo.py"]
    for path in files:
        policy.record(path, "write_file", {"path": path}, "", False)
    policy.record(
        "suite", "bash", {"command": "pytest"}, "unrelated unit result", False
    )
    policy.record(
        "flow",
        "bash",
        {"command": "pytest tests/e2e/test_flow.py -q"},
        "1 passed in 0.02s",
        False,
    )
    checks = ["suite", "flow"]
    row = _row("R1", files=files, checks=checks, evidence="unrelated unit result")
    decision = policy.evaluate(_answer("Done", requirements=[row], checks=checks))
    assert decision.reason == "end_to_end"


@pytest.mark.parametrize(
    "line", ["Tests  337 passed (337)", "337 passed in 1s", "blocked read PASSED"]
)
def test_plan_rows_require_distinct_behavior_evidence_alongside_user_rows(
    line: str,
) -> None:
    policy = EvidenceCompletion(
        requirements={"R1": "Save"}, prompt="Implement docs/plan.md", cwd="/repo"
    )
    assert policy.bind_plan(["Respect timeouts"]) == {"P1": "Respect timeouts"}
    assert not policy.bind_plan(["Replace criteria"])
    policy.record("edit", "write_file", {"path": "a.py"}, "", False)
    policy.record("check", "bash", {"command": "pytest"}, f"save PASSED\n{line}", False)
    rows = [
        _row("R1", files=["a.py"], checks=["check"], evidence="save PASSED"),
        _row("P1", files=["a.py"], checks=["check"], evidence=line),
    ]
    decision = policy.evaluate(_answer("Done", requirements=rows, checks=["check"]))
    assert decision.reason == (
        "verified" if line == "blocked read PASSED" else "requirements"
    )
