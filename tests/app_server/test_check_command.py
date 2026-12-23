from __future__ import annotations

import pytest

from vibe.app_server._check_command import (
    check_directory,
    is_check_command,
    normalize_check_tokens,
    unrecognized_check_hint,
)

_SET_LINE = "set -euo pipefail"
_REPO_LINE = "repo='/tmp/council'"
_PYTEST_LINE = 'PYTHONPATH="$repo" python -m pytest -q "$repo/tests"'
_PYTEST_SCRIPT = "\n".join([_SET_LINE, _REPO_LINE, _PYTEST_LINE])


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("pytest -q", ["pytest", "-q"]),
        ("cd app && pytest -q", ["pytest", "-q"]),
        ("export CI=1 && pytest -q", ["pytest", "-q"]),
        ("CI=true npm test", ["npm", "test"]),
        (".venv/bin/python -m pytest -q", ["python", "-m", "pytest", "-q"]),
        ("uv run pytest -q", ["pytest", "-q"]),
        ("uv run --no-sync pytest -q", ["pytest", "-q"]),
        ("uv run --frozen pytest -q", ["pytest", "-q"]),
        ("uv run --no-sync --frozen pytest -q", ["pytest", "-q"]),
        ("uv run --no-sync -- pytest -q", ["pytest", "-q"]),
        ("npx vitest run", ["vitest", "run"]),
        ("npx --yes vitest run", ["vitest", "run"]),
        ("npx --yes -- vitest run", ["vitest", "run"]),
        ("pnpm exec tsc --noEmit", ["tsc", "--noEmit"]),
        ("pytest -n auto", ["pytest", "-n", "auto"]),
    ],
)
def test_normalize_check_tokens_accepts_standalone_runners(
    command: str, expected: list[str]
) -> None:
    assert normalize_check_tokens(command) == expected


def test_normalize_check_tokens_preserves_literal_script_setup() -> None:
    assert normalize_check_tokens(_PYTEST_SCRIPT) == [
        "python",
        "-m",
        "pytest",
        "-q",
        "VARIABLE/tests",
    ]


@pytest.mark.parametrize(
    "command",
    [
        "pytest -q || true",
        "pytest -q | tail -20",
        "pytest -q; echo done",
        "pytest -q && echo done",
        "cd app && ls && pytest -q",
        "pytest -q > /dev/null 2>&1",
        "pytest -q 2>/dev/null",
        "pytest -q 2>&1 2>&1",
        "pytest -q # 2>&1",
        "pytest -q $(echo done)",
        _PYTEST_SCRIPT + "\necho done",
    ],
)
def test_normalize_check_tokens_rejects_masking_pipes_lists_and_substitution(
    command: str,
) -> None:
    assert normalize_check_tokens(command) is None
    assert not is_check_command(command, "3 passed", failed=False)


@pytest.mark.parametrize(
    "command",
    [
        "pytest --collect-only",
        "pytest --co",
        "pytest --dry-run",
        "pytest --dry-run=true",
        "pytest -dry-run",
        "go test -list . ./...",
        "go test -list=TestAtomic ./...",
        "go test --list=TestAtomic ./...",
        "go test -dry-run ./...",
        "go test -n ./...",
        "cargo test --no-run",
        "npx playwright test --list",
    ],
)
def test_non_executing_variants_are_not_checks(command: str) -> None:
    assert normalize_check_tokens(command) is None
    assert not is_check_command(command, "PASS", failed=False)
    assert unrecognized_check_hint(command) is None


def test_go_test_filter_and_pytest_xdist_remain_recognized() -> None:
    assert is_check_command("go test -run Atomic ./...", "", failed=False)
    assert is_check_command("go test n", "", failed=False)
    assert is_check_command("go test list", "", failed=False)
    assert is_check_command("pytest -n auto", "", failed=False)


def test_wrapper_flags_do_not_allow_shell_masking() -> None:
    for command in (
        "uv run --no-sync pytest -q || true",
        "uv run --frozen pytest -q | tail -5",
        "npx --yes vitest run; true",
        "npx --yes vitest run && echo done",
    ):
        assert normalize_check_tokens(command) is None
        assert not is_check_command(command, "1 passed", failed=False)


def test_build_requires_artifact_output_unless_the_command_failed() -> None:
    output = "Successfully built demo-1.tar.gz and demo-1-py3-none-any.whl"
    assert is_check_command("python -m build", output, failed=False)
    assert not is_check_command("python -m build", "", failed=False)
    assert is_check_command("python -m build", "", failed=True)


@pytest.mark.parametrize(
    "command",
    [
        "pytest -q | tail -20",
        "uv run --no-sync pytest -q || true",
        "npx --yes vitest run && echo done",
        "npx tsc --noEmit && npx vitest run 2>&1 | tail -20",
    ],
)
def test_hint_for_rejected_check_attempts(command: str) -> None:
    hint = unrecognized_check_hint(command)
    assert hint is not None
    assert command not in hint


@pytest.mark.parametrize(
    "command",
    [
        "pytest -q",
        "uv run --no-sync pytest -q",
        "uv run --frozen pytest -q",
        "npx --yes vitest run",
        "echo hello",
        "git status",
        "",
    ],
)
def test_hint_none_for_recognized_or_non_check_commands(command: str) -> None:
    assert unrecognized_check_hint(command) is None


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("cd client && npm test", "client"),
        ("cd '/tmp/my app' && pytest -q", "/tmp/my app"),
        ("export CI=1 && cd app && uv run --frozen pytest", "app"),
        ("pytest -q", None),
        ("cd app && pytest -q | tail -5", None),
        ("cd app && cd nested && pytest -q", None),
    ],
)
def test_check_directory_returns_only_an_unambiguous_safe_cd_target(
    command: str, expected: str | None
) -> None:
    assert check_directory(command) == expected
