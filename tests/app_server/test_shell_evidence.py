from __future__ import annotations

import pytest

from vibe.app_server._evidence_completion import (
    EvidenceCompletion,
    unrecognized_check_hint,
)

_SET_LINE = "set -euo pipefail"
_REPO_LINE = "repo='/tmp/council'"
_PYTEST_LINE = 'PYTHONPATH="$repo" python -m pytest -q "$repo/tests"'
_PYTEST_SCRIPT = "\n".join([_SET_LINE, _REPO_LINE, _PYTEST_LINE])


def _edited_completion() -> EvidenceCompletion:
    completion = EvidenceCompletion()
    completion.record("edit-1", "write_file", {"path": "a.py"}, "", False)
    return completion


def _assert_rejected(command: str, output: str = "3 passed") -> None:
    completion = _edited_completion()
    assert not completion.record("chk-1", "bash", {"command": command}, output, False)
    assert completion.check_record("chk-1") is None


def _assert_accepted(command: str, output: str = "3 passed") -> None:
    completion = _edited_completion()
    assert completion.record("chk-1", "bash", {"command": command}, output, False)
    rec = completion.check_record("chk-1")
    assert rec is not None
    assert rec.passed


def test_records_set_euo_pipefail_script_with_pytest_runner() -> None:
    completion = _edited_completion()
    assert completion.record(
        "chk-1", "bash", {"command": _PYTEST_SCRIPT}, "3 passed in 0.02s", False
    )
    rec = completion.check_record("chk-1")
    assert rec is not None
    assert rec.passed
    assert "pytest" in rec.command


def test_records_python_m_unittest_discover() -> None:
    completion = _edited_completion()
    assert completion.record(
        "chk-1",
        "bash",
        {"command": "python -m unittest discover"},
        "Ran 3 tests in 0.001s\n\nOK",
        False,
    )
    rec = completion.check_record("chk-1")
    assert rec is not None
    assert rec.passed


def test_records_python_m_build_with_successfully_built_output() -> None:
    completion = _edited_completion()
    output = "Successfully built demo-1.tar.gz and demo-1-py3-none-any.whl"
    assert completion.record(
        "chk-1", "bash", {"command": "python -m build"}, output, False
    )
    rec = completion.check_record("chk-1")
    assert rec is not None
    assert rec.passed


@pytest.mark.parametrize(
    "command",
    [
        "\n".join([_SET_LINE, _REPO_LINE, _PYTEST_LINE + " || true"]),
        "python -m pytest -q tests || true",
    ],
    ids=["script-runner", "single-line"],
)
def test_rejects_or_true_failure_masking(command: str) -> None:
    _assert_rejected(command)


@pytest.mark.parametrize(
    "command",
    [
        "\n".join([_SET_LINE, 'repo="$(pwd)"', _PYTEST_LINE]),
        "\n".join([_SET_LINE, "repo=`pwd`", _PYTEST_LINE]),
        "\n".join([
            _SET_LINE,
            _REPO_LINE,
            'PYTHONPATH="$repo" python -m pytest -q "$(pwd)/tests"',
        ]),
    ],
    ids=["assign-dollar-paren", "assign-backtick", "runner-arg-dollar-paren"],
)
def test_rejects_command_substitution(command: str) -> None:
    _assert_rejected(command)


@pytest.mark.parametrize(
    "command",
    ['echo "PASS"', "\n".join([_SET_LINE, _REPO_LINE, 'echo "PASS"'])],
    ids=["single-line", "script-runner"],
)
def test_rejects_echoed_pass_label(command: str) -> None:
    _assert_rejected(command, output="PASS")


@pytest.mark.parametrize(
    "command",
    [
        _PYTEST_SCRIPT + "\necho done",
        "\n".join([_SET_LINE, _REPO_LINE, _PYTEST_LINE + " && echo done"]),
    ],
    ids=["extra-line", "chained-after-runner"],
)
def test_rejects_extra_command_after_pytest(command: str) -> None:
    _assert_rejected(command)


@pytest.mark.parametrize(
    "command,output",
    [
        ("pytest -q 2>&1", "3 passed"),
        ("cd /tmp/council && python -m pytest -q tests 2>&1", "3 passed"),
        ("export CI=1 && pytest -q 2>&1", "3 passed"),
        ("vitest run 2>&1", "3 passed"),
        (".venv/bin/python -m pytest -q 2>&1", "3 passed"),
        ("tsc --noEmit", ""),
        ("tsc --noEmit -p tsconfig.json", ""),
        ("npx tsc --noEmit", ""),
        ("npx tsc --noEmit 2>&1", ""),
        ("cd frontend && npx tsc --noEmit 2>&1", ""),
        ("./node_modules/.bin/tsc --noEmit", ""),
        ("pnpm exec tsc --noEmit", ""),
    ],
    ids=[
        "pytest-redirect",
        "cd-pytest-redirect",
        "export-pytest-redirect",
        "vitest-redirect",
        "venv-python-redirect",
        "tsc-direct",
        "tsc-project",
        "tsc-npx",
        "tsc-npx-redirect",
        "tsc-cd-npx-redirect",
        "tsc-bin-path",
        "tsc-pnpm-exec",
    ],
)
def test_records_single_runner_with_harmless_redirect_and_tsc(
    command: str, output: str
) -> None:
    _assert_accepted(command, output)


def test_records_script_runner_with_trailing_stderr_redirect() -> None:
    script = "\n".join([_SET_LINE, _REPO_LINE, _PYTEST_LINE + " 2>&1"])
    _assert_accepted(script, "3 passed in 0.02s")


@pytest.mark.parametrize(
    "command",
    [
        "tsc --noEmit | tail -20",
        "npx tsc --noEmit && npx vitest run",
        "npx tsc --noEmit && npx vitest run 2>&1 | tail -20",
        "tsc --help",
        "tsc --version",
        "npx tsc --showConfig",
        "tsc --noEmit --showConfig",
        "tsc",
        "pytest -q | tail -20",
        "pytest -q; echo done",
        "pytest -q && echo done",
        "pytest -q > /dev/null 2>&1",
        "pytest -q 2>/dev/null",
        "pytest -q 2>&1 2>&1",
        "cd /tmp && pytest -q | tail -5",
        "pytest -q 2>&1 && echo done",
    ],
    ids=[
        "tsc-pipe-tail",
        "tsc-and-vitest",
        "tsc-vitest-tail",
        "tsc-help",
        "tsc-version",
        "tsc-showconfig-npx",
        "tsc-noemit-showconfig",
        "tsc-bare",
        "pytest-pipe-tail",
        "pytest-semicolon-list",
        "pytest-and-echo",
        "pytest-to-devnull",
        "pytest-stderr-devnull",
        "pytest-double-redirect",
        "cd-pytest-pipe-tail",
        "pytest-redirect-and-echo",
    ],
)
def test_rejects_pipelines_lists_masking_and_other_redirections(command: str) -> None:
    _assert_rejected(command)


@pytest.mark.parametrize(
    "command",
    [
        "pytest -q",
        "pytest -q 2>&1",
        "cd app && pytest -q 2>&1",
        "tsc --noEmit",
        "npx tsc --noEmit 2>&1",
        _PYTEST_SCRIPT,
    ],
    ids=[
        "pytest",
        "pytest-redirect",
        "cd-pytest-redirect",
        "tsc",
        "tsc-npx-redirect",
        "script-pytest",
    ],
)
def test_hint_none_for_recognized_checks(command: str) -> None:
    assert unrecognized_check_hint(command) is None


@pytest.mark.parametrize(
    "command",
    ["echo hello", "git status", "ls -la", "cat pytest.log", "grep -r pytest .", ""],
    ids=["echo", "git-status", "ls", "cat-log", "grep", "empty"],
)
def test_hint_none_for_non_check_commands(command: str) -> None:
    assert unrecognized_check_hint(command) is None


@pytest.mark.parametrize(
    "command",
    [
        "pytest -q | tail -20",
        "npx tsc --noEmit && npx vitest run 2>&1 | tail -20",
        "tsc --noEmit | head -5",
        "uv run pytest -q || true",
        "cd app && npx tsc --noEmit && npx vitest run",
        "pytest -q > /dev/null 2>&1",
        _PYTEST_SCRIPT + "\necho done",
    ],
    ids=[
        "pytest-pipe-tail",
        "tsc-vitest-tail",
        "tsc-pipe-head",
        "pytest-or-true",
        "tsc-and-vitest",
        "pytest-to-devnull",
        "script-extra-line",
    ],
)
def test_hint_for_rejected_check_attempts(command: str) -> None:
    hint = unrecognized_check_hint(command)
    assert hint is not None
    assert command not in hint


def test_hint_for_combined_tsc_vitest_tail_copies_no_command() -> None:
    command = "npx tsc --noEmit && npx vitest run 2>&1 | tail -20"
    hint = unrecognized_check_hint(command)
    assert hint is not None
    assert command not in hint
    assert "tsc" not in hint
    assert "vitest" not in hint
    assert "tail" not in hint


@pytest.mark.parametrize(
    "command",
    [
        "tsc --help",
        "tsc --version",
        "npx tsc --showConfig",
        "tsc",
        "pytest --collect-only",
    ],
    ids=[
        "tsc-help",
        "tsc-version",
        "tsc-showconfig",
        "tsc-bare",
        "pytest-collect-only",
    ],
)
def test_hint_none_for_non_running_variants(command: str) -> None:
    assert unrecognized_check_hint(command) is None


@pytest.mark.parametrize(
    "args",
    [
        "--noCheck",
        "--listFilesOnly",
        "--all",
        "-v",
        "--HELP",
        "-showConfig",
        "--init",
        "--dry",
        "false",
        "--watch",
        "--noEmit false",
    ],
)
def test_tsc_requires_a_real_type_check(args: str) -> None:
    _assert_rejected(f"npx tsc --noEmit {args}")


@pytest.mark.parametrize(
    "command", ["cd app>log && pytest -q", "npx tsc # --noEmit", "pytest -q # 2>&1"]
)
def test_setup_redirections_and_commented_arguments_are_not_checks(
    command: str,
) -> None:
    _assert_rejected(command)
