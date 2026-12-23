"""Replay public runner formats against the same implementation contract."""

from __future__ import annotations

import json

import pytest

import mistralai_vibe_local_harness.protocol as hp
from vibe.app_server._evidence_completion import EvidenceCompletion
from vibe.app_server._evidence_hooks import _bash_result


def _policy(prompt: str = "Writes must be atomic.") -> EvidenceCompletion:
    policy = EvidenceCompletion(
        requirements={},
        prompt=prompt,
        cwd="/repo",
        persistent_task_state=True,
        invariant_driven=True,
        cross_component=True,
        end_to_end=True,
    )
    policy.record("edit", "write_file", {"path": "src/store.py"}, "", False)
    return policy


def _answer(
    *checks: str,
    body: str = "Done.",
    status: str = "verified",
    issues: tuple[str, ...] = (),
) -> str:
    report = json.dumps({"status": status, "checks": checks, "open": issues})
    return f"{body}\n<vibe-evidence>{report}</vibe-evidence>"


@pytest.mark.parametrize("prefix", ["", "cd . && ", "cd /repo && "])
@pytest.mark.parametrize(
    ("command", "output"),
    [
        ("cargo test", "test sqlite_error_rolls_back_the_whole_save ... ok"),
        ("python -m pytest -v", "test_store.py::test_atomic_write PASSED [100%]"),
        ("go test -v ./...", "--- PASS: TestAtomicSave (0.00s)"),
        ("node --test", "ok 1 - rollsBackOnError"),
        ("npm test", "ok 1 - rollsBackOnError"),
        ("npx vitest run", "✓ atomic_write (2 ms)"),
        ("uv run --no-sync pytest", "test_guardado_todo_o_nada PASSED"),
    ],
)
def test_named_results_cover_late_evidence(
    prefix: str, command: str, output: str
) -> None:
    policy = _policy()
    assert policy.record(
        "run", "bash", {"cmd": prefix + command}, "progress\n" * 1300 + output, False
    )
    assert policy.evaluate(_answer("run")).reason == "verified"


@pytest.mark.parametrize(
    ("command", "output"),
    [
        (
            "cargo test rollback",
            "running 0 tests\ntest result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 3 filtered out",
        ),
        ("cargo test", "test atomic_write ... ignored\ntest help ... ok"),
        ("pytest -k rollback", "test_other PASSED\n1 passed"),
        ("pytest", "test_atomic.py::test_help PASSED [100%]"),
        ("pytest", "test_atomic_write SKIPPED (disabled)\ntest_help PASSED"),
        ("pytest", "test_atom_parser PASSED"),
        ("npm test", "ok 1 - atomic_write # SKIP disabled\nok 2 - help"),
        ("go test -run Atomic", "testing: warning: no tests to run\nPASS"),
        ("tsc --noEmit", "test_atomic PASSED"),
        ("cargo test", "test_atomic ... ok\ntest result: FAILED. 1 passed; 1 failed"),
    ],
)
def test_irrelevant_or_unexecuted_tests_never_verify(command: str, output: str) -> None:
    policy = _policy()
    policy.record("c", "bash", {"command": command}, output, False)
    assert policy.evaluate(_answer("c")).action == "retry"


def test_stderr_and_stdout_agree_with_review() -> None:
    result = hp.RustToolSuccessResult(
        structured_content={
            "stdout": "",
            "stderr": "test_atomic (test_store.Save.test_atomic) ... ok\nRan 1 test in 0.001s\nOK",
            "returncode": 0,
        }
    )
    output, failed = _bash_result(result)
    policy = _policy()
    assert policy.record(
        "run", "bash", {"command": "python -m unittest -v"}, output, failed
    )
    assert policy.evaluate(_answer("run")).reason == "verified"
    assert '"unverified_ids": []' in json.dumps(policy.review_coverage())


def test_compound_condition_requires_both_properties() -> None:
    policy = _policy("Writes must be atomic and thread-safe.")
    policy.record("a", "bash", {"command": "pytest"}, "test_atomic PASSED", False)
    policy.record("b", "bash", {"command": "pytest"}, "test_thread_safe PASSED", False)
    assert policy.evaluate(_answer("a", "b")).reason == "verified"
    assert policy.evaluate(_answer("a")).reason == "invariant"


def test_cd_subdirectory_is_not_workspace_coverage() -> None:
    policy = EvidenceCompletion(cross_component=True, cwd="/repo")
    for path in ("client/ui.js", "api/routes.js"):
        policy.record(path, "write_file", {"path": path}, "", False)
    policy.record(
        "js", "bash", {"command": "cd client && npm test"}, "ok 1 - renders", False
    )
    result = policy.evaluate(_answer("js"))
    assert result.reason == "cross_component"
    assert "components: api." in result.text
