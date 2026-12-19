from __future__ import annotations

import json

import pytest

from vibe.app_server._evidence_completion import EvidenceCompletion


def _evidence(
    status: str, checks: list[str], open_issues: list[str] | None = None
) -> str:
    payload = {"status": status, "checks": checks, "open": open_issues or []}
    encoded = json.dumps(payload, separators=(",", ":"))
    return f"<vibe-evidence>{encoded}</vibe-evidence>"


def _answer(
    text: str,
    *,
    status: str = "verified",
    checks: list[str],
    open_issues: list[str] | None = None,
) -> str:
    return f"{text}\n{_evidence(status, checks, open_issues)}"


def _record_edit(
    completion: EvidenceCompletion,
    call_id: str = "edit-1",
    *,
    name: str = "write_file",
    failed: bool = False,
) -> None:
    arguments = (
        {"path": "example.py", "content": "new"}
        if name == "write_file"
        else {"path": "example.py", "old_string": "old", "new_string": "new"}
    )
    completion.record(
        call_id=call_id,
        name=name,
        arguments=arguments,
        output="error" if failed else "ok",
        failed=failed,
    )


def _record_bash(
    completion: EvidenceCompletion,
    call_id: str,
    *,
    command: str = "uv run pytest tests/test_example.py",
    outcome: str = "success",
    exit_code: int = 0,
    failed: bool = False,
) -> None:
    output = json.dumps(
        {"outcome": outcome, "exit_code": exit_code, "returncode": exit_code},
        separators=(",", ":"),
    )
    completion.record(
        call_id=call_id,
        name="bash",
        arguments={"command": command},
        output=output,
        failed=failed,
    )


def test_valid_bash_pytest_evidence_replaces_the_candidate_without_the_tag() -> None:
    completion = EvidenceCompletion()
    _record_edit(completion)
    _record_bash(completion, "check-1")

    decision = completion.evaluate(
        _answer("Implemented and checked.", checks=["check-1"])
    )

    assert decision.action == "replace"
    assert decision.text.strip() == "Implemented and checked."
    assert "<vibe-evidence>" not in decision.text


def test_an_honest_partial_evidence_envelope_is_accepted_and_stripped() -> None:
    completion = EvidenceCompletion()
    _record_edit(completion)

    decision = completion.evaluate(
        _answer(
            "Implemented; one counterexample remains.",
            status="partial",
            checks=[],
            open_issues=["counterexample remains"],
        )
    )

    assert decision.action == "replace"
    assert decision.text.strip() == "Implemented; one counterexample remains."
    assert "<vibe-evidence>" not in decision.text


@pytest.mark.parametrize("tool_name", ["write_file", "search_replace", "edit"])
def test_a_successful_edit_activates_the_evidence_requirement(tool_name: str) -> None:
    completion = EvidenceCompletion()
    _record_edit(completion, name=tool_name)

    decision = completion.evaluate("Implemented without an evidence envelope.")

    assert decision.action == "retry"
    assert decision.text.strip()


def test_a_failed_edit_does_not_activate_the_evidence_requirement() -> None:
    completion = EvidenceCompletion()
    _record_edit(completion, failed=True)
    candidate = "I could not edit the file."

    decision = completion.evaluate(candidate)

    assert decision.action == "accept"
    assert decision.text == candidate


def test_the_evidence_envelope_must_be_the_last_line() -> None:
    completion = EvidenceCompletion()
    _record_edit(completion)
    _record_bash(completion, "check-1")
    candidate = _answer("Implemented and checked.", checks=["check-1"])

    decision = completion.evaluate(f"{candidate}\nTrailing prose after the envelope.")

    assert decision.action == "retry"
    assert decision.text.strip()


def test_a_failed_counterexample_contradicts_a_green_check() -> None:
    completion = EvidenceCompletion()
    _record_edit(completion)
    _record_bash(completion, "check-green")
    _record_bash(
        completion,
        "check-red",
        command="uv run pytest tests/test_counterexample.py",
        outcome="failure",
        exit_code=1,
        failed=True,
    )

    decision = completion.evaluate(
        _answer("Everything passes.", checks=["check-green"])
    )

    assert decision.action == "retry"
    assert "check-red" in f"{decision.text}\n{decision.reason}"


def test_a_structured_failure_outcome_counts_despite_a_zero_exit_code() -> None:
    completion = EvidenceCompletion()
    _record_edit(completion)
    _record_bash(completion, "check-structured", outcome="failure", exit_code=0)

    decision = completion.evaluate(
        _answer("Everything passes.", checks=["check-structured"])
    )

    assert decision.action == "retry"
    assert "check-structured" in f"{decision.text}\n{decision.reason}"


def test_an_unknown_check_id_is_rejected_with_actionable_feedback() -> None:
    completion = EvidenceCompletion()
    _record_edit(completion)
    _record_bash(completion, "check-known")

    decision = completion.evaluate(
        _answer("Everything passes.", checks=["check-known", "check-unknown"])
    )

    assert decision.action == "retry"
    assert "check-unknown" in f"{decision.text}\n{decision.reason}"


def test_an_edit_makes_older_evidence_stale_until_a_new_check_runs() -> None:
    completion = EvidenceCompletion()
    _record_edit(completion, "edit-1")
    _record_bash(completion, "check-old")
    _record_edit(completion, "edit-2", name="search_replace")

    stale = completion.evaluate(_answer("Still verified.", checks=["check-old"]))

    assert stale.action == "retry"
    assert "check-old" in f"{stale.text}\n{stale.reason}"

    _record_bash(completion, "check-new")
    corrected = completion.evaluate(_answer("Verified again.", checks=["check-new"]))

    assert corrected.action == "replace"
    assert corrected.text.strip() == "Verified again."


def test_one_retry_then_partial_for_a_persistent_contradiction() -> None:
    completion = EvidenceCompletion()
    _record_edit(completion)
    _record_bash(completion, "check-1")
    candidate = _answer(
        "Everything passes.",
        checks=["check-1"],
        open_issues=["counterexample still fails"],
    )

    first = completion.evaluate(candidate)
    second = completion.evaluate(candidate)

    assert first.action == "retry"
    assert first.text.strip()
    assert second.action == "replace"
    assert "partial" in second.text.lower()
    assert "counterexample still fails" in second.text
    assert "<vibe-evidence>" not in second.text


@pytest.mark.parametrize(
    "failed_exploration", [False, True], ids=["simple-query", "failed-exploration"]
)
def test_a_turn_without_a_successful_edit_is_left_unchanged(
    failed_exploration: bool,
) -> None:
    completion = EvidenceCompletion()
    if failed_exploration:
        completion.record(
            call_id="explore-1",
            name="grep",
            arguments={"pattern": "missing", "path": "src"},
            output="search failed",
            failed=True,
        )
    candidate = "A plain answer that needs no verification envelope."

    decision = completion.evaluate(candidate)

    assert decision.action == "accept"
    assert decision.text == candidate


def test_unrelated_failed_exploration_does_not_invalidate_a_real_check() -> None:
    completion = EvidenceCompletion()
    _record_edit(completion)
    _record_bash(completion, "check-1")
    completion.record(
        call_id="explore-1",
        name="grep",
        arguments={"pattern": "missing", "path": "src"},
        output="search failed",
        failed=True,
    )

    decision = completion.evaluate(
        _answer("Implemented and checked.", checks=["check-1"])
    )

    assert decision.action == "replace"
    assert decision.text.strip() == "Implemented and checked."


def test_a_different_green_suite_does_not_resolve_a_failed_counterexample() -> None:
    completion = EvidenceCompletion()
    _record_edit(completion)
    _record_bash(completion, "red", command="pytest tests/test_race.py", exit_code=1)
    _record_bash(completion, "green")

    assert completion.evaluate(_answer("Done", checks=["green"])).action == "retry"

    _record_edit(completion, "fix")
    _record_bash(completion, "fixed", command="pytest tests/test_race.py")
    decision = completion.evaluate(_answer("Fixed", checks=["fixed"]))
    assert decision.text == "Fixed"


@pytest.mark.parametrize(
    "command",
    [
        "echo pytest",
        "pytest || true",
        "ls",
        "cat pytest.log",
        "pytest --collect-only",
        "pytest --version",
    ],
)
def test_exploration_or_masked_failures_cannot_verify_an_edit(command: str) -> None:
    completion = EvidenceCompletion()
    _record_edit(completion)
    _record_bash(completion, "check", command=command)
    assert completion.evaluate(_answer("Done", checks=["check"])).action == "retry"


def test_dropping_a_known_issue_without_new_evidence_cannot_verify_an_edit() -> None:
    completion = EvidenceCompletion()
    _record_edit(completion)
    _record_bash(completion, "green")
    completion.evaluate(
        _answer("Done", checks=["green"], open_issues=["missed change"])
    )
    result = completion.evaluate(_answer("Everything passed", checks=["green"]))
    assert "missed change" in result.text
    assert "Everything passed" not in result.text


def test_a_question_after_an_edit_can_report_the_missing_input() -> None:
    completion = EvidenceCompletion()
    _record_edit(completion)
    result = completion.evaluate(
        _answer(
            "Which backend?",
            status="partial",
            checks=[],
            open_issues=["Which backend?"],
        )
    )
    assert result.text == "Which backend?"
