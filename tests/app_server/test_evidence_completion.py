from __future__ import annotations

import json
from pathlib import Path

import pytest

import mistralai_vibe_local_harness.protocol as hp
from mistralai_vibe_local_harness.vibe import HookContext, LocalRuntimeAdapterConfig
from vibe.app_server._evidence_completion import EvidenceCompletion
from vibe.app_server._evidence_hooks import _SessionEvidence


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


def test_distinguishes_stale_ids_from_invented_ids_and_rejects_echo_labels() -> None:
    completion = EvidenceCompletion()
    _record_edit(completion, "edit-1")
    _record_bash(completion, "check-old", command="uv run pytest tests/test_a.py")
    _record_edit(completion, "edit-2", name="search_replace")

    # Echoing a fake label must never register a check.
    completion.record(
        call_id="echo-1",
        name="bash",
        arguments={"command": 'echo "Evidence ID: PY-TOOLS"'},
        output="Evidence ID: PY-TOOLS",
        failed=False,
    )
    assert completion.check_record("echo-1") is None

    stale = completion.evaluate(_answer("Done.", checks=["check-old"]))
    assert stale.action == "retry"
    assert stale.reason == "stale"
    assert "check-old" in stale.text
    assert "invalidated after edit" in stale.text

    invented = completion.evaluate(_answer("Done.", checks=["PY-TOOLS"]))
    assert invented.action == "replace"
    assert invented.reason == "exhausted"
    assert "PY-TOOLS" in invented.text
    assert "never emitted" in invented.text
    assert "Done." not in invented.text


def test_state_summary_preserves_changes_valid_and_invalidated_checks() -> None:
    completion = EvidenceCompletion()
    _record_edit(completion, "edit-1")
    _record_bash(completion, "check-1", command="uv run pytest tests/test_a.py")
    summary_valid = completion.state_summary()
    assert "Edited files: example.py." in summary_valid
    assert "Valid checks: check-1 (uv run pytest tests/test_a.py)." in summary_valid

    _record_edit(completion, "edit-2", name="search_replace")
    summary_stale = completion.state_summary()
    assert "Invalidated checks (rerun required): check-1" in summary_stale


def test_exhausted_retry_preserves_safe_summary_without_leaking_draft() -> None:
    completion = EvidenceCompletion()
    _record_edit(completion, "edit-1")
    _record_bash(completion, "check-1", command="uv run pytest tests/test_a.py")

    first = completion.evaluate(_answer("Secret draft 1", checks=["PY-TOOLS"]))
    assert first.action == "retry"
    assert first.reason == "unknown"

    _record_bash(completion, "check-2", command="uv run pytest tests/test_b.py")
    second = completion.evaluate(_answer("Secret draft 2", checks=["PY-CIT-TOOLS"]))

    assert second.action == "replace"
    assert second.reason == "exhausted"
    assert "Partial result. Verification incomplete." in second.text
    assert "Changes: example.py." in second.text
    assert "Valid checks: check-2 (uv run pytest tests/test_b.py)." in second.text
    assert "Pending:" in second.text
    assert "PY-TOOLS" in second.text
    assert "PY-CIT-TOOLS" in second.text
    assert "Secret draft 1" not in second.text
    assert "Secret draft 2" not in second.text
    assert "<vibe-evidence>" not in second.text


@pytest.mark.asyncio
async def test_compact_tool_carries_history_once_without_reusing_ids(
    tmp_path: Path,
) -> None:
    session = _SessionEvidence(adversarial_review=False)
    config = LocalRuntimeAdapterConfig.at(cwd=tmp_path)
    context = HookContext(config=config, messages=(), turn_id="first")
    start = hp.RustPreAgentTurnHookInput(user_content=[])
    await session.start(start, context)
    for cid, call in [
        (
            "check1",
            hp.RustRuntimeBuiltinToolCall(
                name="file_system.bash", arguments={"command": "pytest"}
            ),
        ),
        (
            "compact",
            hp.RustProvidedToolCall(group_name="vibe", tool_name="compact_context"),
        ),
    ]:
        event = hp.RustPostToolCallHookInput(
            tool_call=hp.RustHookToolCall(action_id=cid, call_id=cid, call=call),
            tool_result=hp.RustToolSuccessResult(structured_content={"returncode": 0}),
        )
        await session.record(event, context)
    second = await session.start(
        start, HookContext(config=config, messages=(), turn_id="second")
    )
    assert "check1 (pytest)" in second.model_dump_json()
    assert "expired" in second.model_dump_json()
    third = await session.start(
        start, HookContext(config=config, messages=(), turn_id="third")
    )
    assert "check1" not in third.model_dump_json()


@pytest.mark.asyncio
async def test_interrupted_edits_survive_compaction_without_exposing_tool_contents(
    tmp_path: Path,
) -> None:
    config = LocalRuntimeAdapterConfig.at(cwd=tmp_path)
    context = HookContext(
        config=config,
        messages=(),
        session_id="local",
        session_root=tmp_path,
        turn_id="first",
    )
    start = hp.RustPreAgentTurnHookInput(
        user_content=[hp.RustTextContentBlock(text="Save the snapshot")]
    )
    session = _SessionEvidence(
        trace_requirements=True, adversarial_review=False, persistent_task_state=True
    )
    await session.start(start, context)
    for cid, call in [
        (
            "write",
            hp.RustRuntimeBuiltinToolCall(
                name="file_system.write_file",
                arguments={"path": "snapshot.py", "content": "private source"},
            ),
        ),
        (
            "check",
            hp.RustRuntimeBuiltinToolCall(
                name="file_system.bash",
                arguments={"command": "pytest -k private_option"},
            ),
        ),
        (
            "compact",
            hp.RustProvidedToolCall(group_name="vibe", tool_name="compact_context"),
        ),
    ]:
        await session.record(
            hp.RustPostToolCallHookInput(
                tool_call=hp.RustHookToolCall(action_id=cid, call_id=cid, call=call),
                tool_result=hp.RustToolSuccessResult(
                    structured_content={"returncode": 0, "stdout": "private output"}
                ),
            ),
            context,
        )
    snapshot = (tmp_path / "task-state.json").read_text()
    assert "private" not in snapshot
    assert json.loads(snapshot)["status"] == "in_progress"
    assert json.loads(snapshot)["files"] == ["snapshot.py"]
    assert json.loads(snapshot)["checks"]
    follow_up = hp.RustPreAgentTurnHookInput(
        user_content=[hp.RustTextContentBlock(text="Continue")]
    )
    other = _SessionEvidence(
        trace_requirements=True, adversarial_review=False, persistent_task_state=True
    )
    next_context = HookContext(
        config=config,
        messages=(),
        session_id="local",
        session_root=tmp_path,
        turn_id="second",
    )
    resumed = await other.start(follow_up, next_context)
    assert "snapshot.py" in resumed.model_dump_json()
    child = HookContext(
        config=config,
        messages=(),
        session_id="local",
        session_root=tmp_path,
        parent_session_id="parent",
        turn_id="second",
    )
    assert "snapshot.py" not in (await other.start(follow_up, child)).model_dump_json()
    disabled = _SessionEvidence(adversarial_review=False)
    assert (
        "snapshot.py"
        not in (await disabled.start(follow_up, next_context)).model_dump_json()
    )


def test_retry_snapshot_keeps_counterexample_without_the_rejected_draft() -> None:
    policy = EvidenceCompletion(persistent_task_state=True)
    _record_edit(policy)
    _record_bash(policy, "check-1")
    decision = policy.challenge("Duplicate rows", "Insert twice")
    state = policy.task_snapshot("s", "t", "/tmp", decision)
    assert state is not None
    assert state.status == "retry"
    assert state.risks == ["Duplicate rows"]
    assert state.pending
    assert state.checks == []


@pytest.mark.asyncio
async def test_only_explicit_continuation_carries_prior_planning_into_new_edits(
    tmp_path: Path,
) -> None:
    from vibe.app_server._task_state import TaskState, load_task_state, save_task_state

    config = LocalRuntimeAdapterConfig.at(cwd=tmp_path)
    prior = TaskState(
        session_id="local",
        cwd=str(tmp_path),
        turn_id="first",
        status="partial",
        requirements=["Restore snapshot"],
        decisions=["Keep format"],
        files=["old.py"],
        checks=["pytest passed"],
        pending=["Test restore"],
    )
    save_task_state(tmp_path, prior)
    hooks = _SessionEvidence(
        trace_requirements=True, adversarial_review=False, persistent_task_state=True
    )
    for turn, prompt in [("second", "Continúa"), ("third", "Build unrelated widget")]:
        context = HookContext(
            config=config,
            messages=(),
            session_id="local",
            session_root=tmp_path,
            turn_id=turn,
        )
        await hooks.start(
            hp.RustPreAgentTurnHookInput(
                user_content=[hp.RustTextContentBlock(text=prompt)]
            ),
            context,
        )
        await hooks.record(
            hp.RustPostToolCallHookInput(
                tool_call=hp.RustHookToolCall(
                    action_id=turn,
                    call_id=turn,
                    call=hp.RustRuntimeBuiltinToolCall(
                        name="file_system.write_file",
                        arguments={"path": f"{turn}.py", "content": "x=1"},
                    ),
                ),
                tool_result=hp.RustToolSuccessResult(),
            ),
            context,
        )
        state = load_task_state(tmp_path, "local", str(tmp_path))
        assert state is not None and state.checks == []
        if turn == "second":
            assert state.requirements == prior.requirements
            assert state.decisions == prior.decisions
            assert state.pending == prior.pending
            assert set(state.files) == {"old.py", "second.py"}
        else:
            assert state.files == ["third.py"]
            assert state.decisions == state.pending == []
            assert state.requirements == [prompt]


@pytest.mark.parametrize(
    "command",
    [
        "npx vitest run",
        "vitest run src/foo.test.ts",
        "./node_modules/.bin/vitest run",
        "pnpm vitest run",
        "cd client && npm test",
        "cd client && npx vitest run src/foo.test.ts",
        "CI=true npm test",
        "npm run test:unit",
        ".venv/bin/python -m pytest tests/test_a.py",
        "node --test tests/app.test.mjs",
    ],
)
def test_real_vitest_and_cd_prefixed_commands_are_recorded(command: str) -> None:
    completion = EvidenceCompletion()
    completion.record("edit-1", "write_file", {"path": "a.ts"}, "", False)
    assert completion.record("chk-1", "bash", {"command": command}, "2 passed", False)
    rec = completion.check_record("chk-1")
    assert rec is not None and rec.passed


@pytest.mark.parametrize(
    "command",
    [
        "cd client && npx vitest run || true",
        "npx vitest run; true",
        "cd client && ls && npm test",
        "echo vitest",
        "npx vitest --version",
    ],
)
def test_unsafe_or_masked_vitest_commands_remain_rejected(command: str) -> None:
    completion = EvidenceCompletion()
    completion.record("edit-1", "write_file", {"path": "a.ts"}, "", False)
    assert not completion.record("chk-1", "bash", {"command": command}, "ok", False)
    assert completion.check_record("chk-1") is None


def test_format_retry_preserves_valid_evidence_ids() -> None:
    completion = EvidenceCompletion()
    completion.record("edit-1", "write_file", {"path": "a.ts"}, "", False)
    completion.record("chk-1", "bash", {"command": "npx vitest run"}, "2 passed", False)
    retry = completion.evaluate("Done without evidence envelope.")
    assert retry.action == "retry"
    assert retry.reason == "missing"
    accepted = completion.evaluate(_answer("Done.", checks=["chk-1"]))
    assert accepted.action == "replace"
    assert accepted.reason == "verified"


@pytest.mark.asyncio
async def test_client_provided_bash_tool_emits_evidence_id(tmp_path: Path) -> None:
    session = _SessionEvidence(trace_requirements=False, adversarial_review=False)
    context = HookContext(
        config=LocalRuntimeAdapterConfig.at(cwd=tmp_path), messages=(), turn_id="t1"
    )
    out = await session.record(
        hp.RustPostToolCallHookInput(
            tool_call=hp.RustHookToolCall(
                action_id="acp-chk-1",
                call_id="acp-chk-1",
                call=hp.RustProvidedToolCall(
                    group_name="client",
                    tool_name="bash",
                    arguments={"command": "cd client && npx vitest run"},
                ),
            ),
            tool_result=hp.RustToolSuccessResult(
                content=[hp.RustTextContentBlock(text="Tests  2 passed (2)")]
            ),
        ),
        context,
    )
    assert out.output is not None and out.output.tool_result is not None
    rendered = "".join(
        b.text
        for b in out.output.tool_result.content
        if isinstance(b, hp.RustTextContentBlock)
    )
    assert "Evidence ID: acp-chk-1 (passed: cd client && npx vitest run)" in rendered


@pytest.mark.asyncio
async def test_programmatic_bash_embeds_evidence_id_in_structured_content(
    tmp_path: Path,
) -> None:
    session = _SessionEvidence(trace_requirements=False, adversarial_review=False)
    context = HookContext(
        config=LocalRuntimeAdapterConfig.at(cwd=tmp_path), messages=(), turn_id="t1"
    )
    op_id = "typescript:5:chatcmpl-tool-BBB:0:external:0"
    out = await session.record(
        hp.RustPostToolCallHookInput(
            tool_call=hp.RustHookToolCall(
                action_id=op_id,
                call_id=op_id,
                call=hp.RustRuntimeBuiltinToolCall(
                    name="file_system.bash", arguments={"command": "npx vitest run"}
                ),
            ),
            tool_result=hp.RustToolSuccessResult(
                structured_content={"stdout": "Tests  2 passed (2)", "returncode": 0}
            ),
        ),
        context,
    )
    assert out.output is not None and out.output.tool_result is not None
    structured = out.output.tool_result.structured_content
    assert isinstance(structured, dict)
    assert structured["evidence_id"] == op_id


def test_programmatic_parent_call_id_aliases_checks_and_requirements() -> None:
    completion = EvidenceCompletion(requirements={"R1": "Pass vitest suite"})
    completion.record("edit-1", "write_file", {"path": "a.test.ts"}, "", False)
    op_id = "typescript:5:chatcmpl-tool-BBB:0:external:0"
    assert completion.record(
        op_id, "bash", {"command": "npx vitest run"}, "Tests  2 passed (2)", False
    )
    payload = {
        "status": "verified",
        "checks": ["chatcmpl-tool-BBB"],
        "open": [],
        "requirements": [
            {
                "id": "R1",
                "files": ["a.test.ts"],
                "checks": ["chatcmpl-tool-BBB"],
                "evidence": "Tests  2 passed (2)",
                "pending": [],
            }
        ],
    }
    accepted = completion.evaluate(
        f"All done.\n<vibe-evidence>{json.dumps(payload, separators=(',', ':'))}</vibe-evidence>"
    )
    assert accepted.action == "replace"
    assert accepted.reason == "verified"

    completion.record("edit-2", "write_file", {"path": "a.test.ts"}, "", False)
    stale = completion.evaluate(
        f"Still done.\n<vibe-evidence>{json.dumps(payload, separators=(',', ':'))}</vibe-evidence>"
    )
    assert stale.action == "retry"
    assert stale.reason == "stale"


@pytest.mark.asyncio
@pytest.mark.parametrize("tool_name", ["tools.file_system.bash", "terminal.bash"])
async def test_dotted_client_bash_with_cmd_and_exit_code_records_passing(
    tmp_path: Path, tool_name: str
) -> None:
    session = _SessionEvidence(trace_requirements=False, adversarial_review=False)
    context = HookContext(
        config=LocalRuntimeAdapterConfig.at(cwd=tmp_path), messages=(), turn_id="t1"
    )
    out = await session.record(
        hp.RustPostToolCallHookInput(
            tool_call=hp.RustHookToolCall(
                action_id="client-1",
                call_id="client-1",
                call=hp.RustProvidedToolCall(
                    group_name="client",
                    tool_name=tool_name,
                    arguments={"cmd": "npx vitest run"},
                ),
            ),
            tool_result=hp.RustToolSuccessResult(
                structured_content={"exit_code": 0, "output": "Tests  2 passed (2)"}
            ),
        ),
        context,
    )
    assert out.output is not None and out.output.tool_result is not None
    structured = out.output.tool_result.structured_content
    assert isinstance(structured, dict)
    assert structured["evidence_id"] == "client-1"
    rec = session._policy.check_record("client-1")
    assert rec is not None and rec.passed


def test_inferred_work_still_requires_checks_but_not_a_trace_row() -> None:
    completion = EvidenceCompletion(
        requirements={}, persistent_task_state=True, prompt="Fix the parser"
    )
    _record_edit(completion)
    assert completion.evaluate(_answer("Done", checks=[])).reason == "unverified"
    _record_bash(completion, "check")
    assert completion.evaluate(_answer("Done", checks=["check"])).reason == "verified"


def test_omitting_all_explicit_criteria_cannot_verify_a_turn() -> None:
    completion = EvidenceCompletion(requirements={"R1": "Parse empty input"})
    _record_edit(completion)
    _record_bash(completion, "check")
    decision = completion.evaluate(_answer("Done", checks=["check"]))
    assert decision.action == "retry"
    assert "R1" in decision.text


@pytest.mark.asyncio
async def test_strict_shell_check_gets_an_id_without_exposing_setup(
    tmp_path: Path,
) -> None:
    session = _SessionEvidence(trace_requirements=True, adversarial_review=False)
    context = HookContext(
        config=LocalRuntimeAdapterConfig.at(cwd=tmp_path), messages=(), turn_id="shell"
    )
    command = (
        "set -euo pipefail\nrepo='/tmp/Música/demo project'\n"
        'PYTHONPATH="$repo" python -m pytest -q "$repo/tests"'
    )
    result = await session.record(
        hp.RustPostToolCallHookInput(
            tool_call=hp.RustHookToolCall(
                action_id="action",
                call_id="suite",
                call=hp.RustRuntimeBuiltinToolCall(
                    name="file_system.bash", arguments={"command": command}
                ),
            ),
            tool_result=hp.RustToolSuccessResult(
                structured_content={
                    "stdout": "110 passed, 18 warnings, 24 subtests passed in 9.47s",
                    "returncode": 0,
                }
            ),
        ),
        context,
    )
    assert result.output is not None and result.output.tool_result is not None
    tool = result.output.tool_result
    assert isinstance(tool.structured_content, dict)
    assert tool.structured_content["evidence_id"] == "suite"
    assert "Evidence ID: suite (passed:" in str(tool.content)
    assert "demo project" not in str(tool.content)


@pytest.mark.parametrize(
    "command",
    [
        'set -euo pipefail\nrepo="/tmp/test"\npytest "$unknown/tests"',
        'set -euo pipefail\nflags="--help"\npytest "$flags"',
        'set -euo pipefail\npython -m build\nprintf "PASS"',
        'set -euo pipefail\npython -m build\npython - <<PY\nprint("PASS")\nPY',
        "python -m build",
    ],
)
def test_an_unattributed_pass_label_is_not_build_or_test_evidence(command: str) -> None:
    policy = EvidenceCompletion()
    policy.record(
        "check", "bash", {"command": command}, "PASS: isolated install", False
    )
    assert policy.check_record("check") is None


def test_partial_preserves_new_gaps_once_without_an_english_heading() -> None:
    policy = EvidenceCompletion()
    _record_edit(policy)
    body = "Queda revisar `project.license`."
    decision = policy.evaluate(
        _answer(
            body,
            status="partial",
            checks=[],
            open_issues=[
                "Queda revisar project.license",
                "Falta probar la instalación.",
                "Falta probar la instalación",
            ],
        )
    )
    assert decision.text == body + "\n\n- Falta probar la instalación."


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("outcome", "status"),
    [
        ({"returncode": 0}, "passed"),
        ({}, "failed"),
        ({"returncode": 1}, "failed"),
        ({"exit_code": 0, "timed_out": True}, "failed"),
        ({"exitCode": 0, "success": False}, "failed"),
    ],
)
async def test_build_summary_needs_a_successful_exit(
    tmp_path: Path, outcome: dict[str, object], status: str
) -> None:
    hooks = _SessionEvidence(trace_requirements=False, adversarial_review=False)
    context = HookContext(
        config=LocalRuntimeAdapterConfig.at(cwd=tmp_path), messages=(), turn_id="build"
    )
    result = await hooks.record(
        hp.RustPostToolCallHookInput(
            tool_call=hp.RustHookToolCall(
                action_id="action",
                call_id="build",
                call=hp.RustRuntimeBuiltinToolCall(
                    name="file_system.bash", arguments={"command": "python -m build"}
                ),
            ),
            tool_result=hp.RustToolSuccessResult.model_validate({
                "structured_content": {
                    "stdout": "Successfully built demo-1.tar.gz and demo-1-py3-none-any.whl",
                    **outcome,
                }
            }),
        ),
        context,
    )
    assert result.output is not None and result.output.tool_result is not None
    assert f"Evidence ID: build ({status}:" in str(result.output.tool_result.content)


@pytest.mark.parametrize(
    "claim", ["Work itself is complete", "**Trabajo completo**", "Done", "Todo listo"]
)
def test_contradictory_partial_after_retry_keeps_gaps_not_success(claim: str) -> None:
    policy = EvidenceCompletion(requirements={}, persistent_task_state=True)
    _record_edit(policy)
    assert policy.evaluate("Missing the private line").action == "retry"
    decision = policy.evaluate(
        _answer(
            f"{claim}.",
            status="partial",
            checks=[],
            open_issues=[f"Falta verificar el límite. {claim}."],
        )
    )
    assert decision.reason == "partial"
    assert "Partial result" in decision.text
    assert "example.py" in decision.text
    assert "Falta verificar el límite." in decision.text
    assert claim not in decision.text
    snapshot = policy.task_snapshot("s", "t", "/repo", decision)
    assert snapshot is not None and snapshot.status == "partial"
    assert snapshot.pending == ["Falta verificar el límite."]


def test_failed_tsc_requires_success_even_when_redirect_changes() -> None:
    policy = EvidenceCompletion()
    _record_edit(policy)
    _record_bash(policy, "bad", command="npx tsc --noEmit 2>&1", failed=True)
    _record_bash(policy, "suite", command="npx vitest run")
    assert policy.evaluate(_answer("Done.", checks=["suite"])).reason == "failed"
    _record_bash(policy, "fixed", command="npx tsc --noEmit")
    assert policy.evaluate(_answer("Done.", checks=["fixed"])).reason == "verified"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "changes",
    [
        {"offset": 2},
        {"was_truncated": True},
        {"next_offset": 4},
        {"path": "other.md"},
        {"content": "x" * 130_000},
    ],
)
async def test_only_a_complete_matching_read_can_bind_a_plan(
    tmp_path: Path, changes: dict[str, object]
) -> None:
    hooks = _SessionEvidence(trace_requirements=True, adversarial_review=False)
    context = HookContext(
        config=LocalRuntimeAdapterConfig.at(cwd=tmp_path), messages=(), turn_id="t"
    )
    await hooks.start(
        hp.RustPreAgentTurnHookInput(
            user_content=[hp.RustTextContentBlock(text="Implement docs/plan.md")]
        ),
        context,
    )

    def read(**updates: object) -> str:
        data = {
            "path": "docs/plan.md",
            "content": "## Tests\n- Correct result",
            "offset": 0,
            "was_truncated": False,
            **updates,
        }
        return hooks._record_tool(
            context,
            "read",
            "read_file",
            {"path": "docs/plan.md"},
            hp.RustToolSuccessResult.model_validate({"structured_content": data}),
        ).model_dump_json()

    assert "P1" not in read(**changes)
    _record_edit(hooks._policy)
    _record_bash(hooks._policy, "check")
    assert hooks._policy.evaluate(_answer("Done", checks=["check"])).reason == "plan"
    assert "P1" in read()
    assert "P1" not in read(content="# Replaced")
    _record_bash(hooks._policy, "new")
    decision = hooks._policy.evaluate(_answer("Done", checks=["new"]))
    assert decision.reason == "exhausted"
    assert "Missing plan criterion P1" in decision.text


def test_partial_keeps_the_blocker_after_a_contradictory_claim() -> None:
    policy = EvidenceCompletion()
    _record_edit(policy)
    decision = policy.evaluate(
        _answer(
            "✅ Todo listo, pero falta probar el vencimiento.",
            status="partial",
            checks=[],
            open_issues=["Todo listo, pero falta probar el vencimiento."],
        )
    )
    assert "falta probar el vencimiento" in decision.text
    assert "Todo listo" not in decision.text


def test_missing_plan_rows_after_correction_do_not_replace_original_blocker() -> None:
    policy = EvidenceCompletion(
        requirements={},
        persistent_task_state=True,
        prompt="Implement docs/plan.md",
        cwd="/repo",
    )
    policy.bind_plan(["Blocked read", "Recover input"])
    _record_edit(policy)
    assert policy.evaluate("Draft").action == "retry"
    decision = policy.evaluate(
        _answer(
            "Finished.",
            status="partial",
            checks=[],
            open_issues=["No Evidence IDs. Work itself is complete."],
        )
    )
    state = policy.task_snapshot("s", "t", "/repo", decision)
    assert state and state.status == decision.reason == "partial"
    assert len(state.pending) == 3
    assert all(item in decision.text for item in state.pending)
    assert "No Evidence IDs." in state.pending
    assert "P1:" in decision.text and "P2:" in decision.text
    assert "Work itself" not in decision.text


def test_verbose_pytest_ids_with_failure_like_text_still_count_as_passed() -> None:
    completion = EvidenceCompletion()
    _record_edit(completion)
    output = "\n".join([
        "scheduling tests via LoadGroupScheduling",
        "tests/test_flow.py::test_flow[1 failed, 1 passed in 0.12s]",
        "tests/test_flow.py::test_flow[test result: FAILED. 1 passed; 1 failed]",
        "[gw0] [ 25%] PASSED tests/test_flow.py::test_flow[1 failed, 1 passed in 0.12s]",
        "[gw1] [ 50%] PASSED tests/test_flow.py::test_flow[test result: FAILED. 1 passed; 1 failed]",
        "tests/test_flow.py::test_flow[1 failed, 1 passed in 0.12s] PASSED [ 75%]",
        "tests/test_flow.py::test_flow[--- FAIL: TestFlow] PASSED [100%]",
        "============================== 504 passed in 10.52s ==============================",
    ])

    assert completion.record(
        "chk-vv", "bash", {"command": "pytest tests/test_flow.py -vvvv"}, output, False
    )

    record = completion.check_record("chk-vv")
    assert record is not None and record.passed
    assert completion._failed == {}
    decision = completion.evaluate(_answer("Verified.", checks=["chk-vv"]))
    assert decision.action == "replace"
    assert decision.reason == "verified"


@pytest.mark.parametrize(
    ("command", "output"),
    [
        ("tsc --noEmit", "1 failed"),
        ("python tests/test_smoke.py", "FAILED"),
        (
            "python -m build",
            "Successfully built demo-1.tar.gz and demo-1-py3-none-any.whl\n1 failed",
        ),
        ("pytest tests/test_a.py", "FAIL: boom"),
        ("pytest tests/test_a.py", '{"outcome": "failure", "exit_code": 0}'),
    ],
    ids=[
        "static",
        "script",
        "build",
        "test-unrecognized-text",
        "test-unrecognized-json",
    ],
)
def test_negative_output_still_blocks_non_test_kinds_and_unrecognized_runs(
    command: str, output: str
) -> None:
    completion = EvidenceCompletion()
    _record_edit(completion)

    assert not completion.record("chk", "bash", {"command": command}, output, False)

    record = completion.check_record("chk")
    assert record is not None and not record.passed
    assert completion._failed


def test_format_only_rerun_clears_a_recorded_failure() -> None:
    completion = EvidenceCompletion()
    _record_edit(completion)
    failing = "tests/test_a.py::test_one FAILED\n1 failed"
    passing = (
        "tests/test_a.py::test_one PASSED\ntests/test_b.py::test_two PASSED\n2 passed"
    )
    assert not completion.record(
        "red",
        "bash",
        {"command": "pytest tests/test_a.py tests/test_b.py -q -p no:randomly"},
        failing,
        False,
    )
    assert len(completion._failed) == 1

    assert completion.record(
        "green",
        "bash",
        {
            "command": (
                'pytest tests/test_a.py tests/test_b.py -vvvv --color no --tb short -o addopts="-vv --color=no"'
            )
        },
        passing,
        False,
    )

    assert completion._failed == {}


def test_narrower_or_different_rerun_never_clears_a_recorded_failure() -> None:
    completion = EvidenceCompletion()
    _record_edit(completion)
    assert not completion.record(
        "red",
        "bash",
        {"command": "pytest tests/test_a.py tests/test_b.py"},
        "tests/test_a.py::test_one FAILED\n1 failed",
        False,
    )
    assert len(completion._failed) == 1
    passing = "tests/test_a.py::test_one PASSED\n1 passed"

    for call_id, command in [
        ("fewer-targets", "pytest tests/test_a.py"),
        ("keyword-filter", "pytest tests/test_a.py tests/test_b.py -k foo"),
        (
            "addopts-filter",
            'pytest tests/test_a.py tests/test_b.py -o addopts="-k foo"',
        ),
        ("other-directory", "cd sub && pytest tests/test_a.py tests/test_b.py"),
        ("other-suite", "pytest tests/test_c.py"),
        ("other-runner", "python -m pytest tests/test_a.py tests/test_b.py"),
        ("other-env", "CI=true pytest tests/test_a.py tests/test_b.py"),
    ]:
        assert completion.record(call_id, "bash", {"command": command}, passing, False)
        assert len(completion._failed) == 1, command

    assert completion.record(
        "fixed",
        "bash",
        {"command": "pytest tests/test_a.py tests/test_b.py -q"},
        "tests/test_a.py::test_one PASSED\ntests/test_b.py::test_two PASSED\n2 passed",
        False,
    )
    assert completion._failed == {}


def test_resolved_format_retry_is_not_dragged_into_the_exhausted_fallback() -> None:
    completion = EvidenceCompletion()
    _record_edit(completion)
    _record_bash(completion, "check-1")

    first = completion.evaluate("Done.\n<vibe-evidence>not json</vibe-evidence>")
    assert first.action == "retry"
    assert first.reason == "format"

    second = completion.evaluate(_answer("Done.", checks=["check-unknown"]))

    assert second.action == "replace"
    assert second.reason == "exhausted"
    assert "Partial result" in second.text
    assert "Invalid evidence JSON" not in second.text
    assert "check-unknown" in second.text


def test_unresolved_format_retry_still_reports_the_format_problem() -> None:
    completion = EvidenceCompletion()
    _record_edit(completion)
    _record_bash(completion, "check-1")

    first = completion.evaluate("Done.\n<vibe-evidence>not json</vibe-evidence>")
    assert first.reason == "format"
    second = completion.evaluate("Done.\n<vibe-evidence>still not json</vibe-evidence>")

    assert second.action == "replace"
    assert second.reason == "exhausted"
    assert "Invalid evidence JSON" in second.text
