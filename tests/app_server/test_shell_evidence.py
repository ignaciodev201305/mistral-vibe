from __future__ import annotations

import pytest

from vibe.app_server._evidence_completion import EvidenceCompletion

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
