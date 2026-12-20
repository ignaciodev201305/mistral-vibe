"""Pure detection of observable end-to-end, integration, or contract flow checks."""

from __future__ import annotations

from enum import StrEnum, auto
import re
import shlex

_SHELL_META = frozenset(";&|\n\r`$")
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_FLOW_MARKER = re.compile(
    r"(?:^|[/_.:\\-])(?:e2e|end[-_]?to[-_]?end|integrations?|contracts?)(?:$|[/_.:\\-])",
    re.IGNORECASE,
)
_UNIT_MARKER = re.compile(
    r"(?:^|[/_.:\\-])(?:units?|unit[-_]?tests?)(?:$|[/_.:\\-])", re.IGNORECASE
)
_NON_TEST_ACTION = re.compile(
    r"(?:^|[/_.:\\-])(?:"
    r"lint|build|format|fmt|typecheck|type[-_]?check|compile|clean|"
    r"install|setup|deploy|start|dev|serve|preview|watch|"
    r"generate|gen|codegen|docs|release|publish|echo|print"
    r")(?:$|[/_.:\\-])",
    re.IGNORECASE,
)
_NEGATED_FLOW = re.compile(
    r"\bnot\s+(?:e2e|end[-_]?to[-_]?end|integrations?|contracts?)\b", re.IGNORECASE
)
_FLOW_WORD = re.compile(
    r"\b(?:e2e|end[-_]?to[-_]?end|integrations?|contracts?)\b", re.IGNORECASE
)

_REJECTED_FLAGS = frozenset({
    "--version",
    "-V",
    "--help",
    "-h",
    "--collect-only",
    "--co",
    "--dry-run",
    "--list",
    "--list-tests",
    "--no-run",
})
_PYTEST_VALUE_FLAGS = frozenset({
    "-c",
    "-n",
    "-o",
    "-p",
    "-W",
    "--basetemp",
    "--confcutdir",
    "--deselect",
    "--dist",
    "--durations",
    "--ignore",
    "--ignore-glob",
    "--junitxml",
    "--log-cli-level",
    "--log-level",
    "--maxfail",
    "--override-ini",
    "--rootdir",
    "--tb",
    "--timeout",
})
_CARGO_DISALLOWED_FLAGS = frozenset({"--lib", "--bins", "--doc", "--tests"})

_FAILURE_RE = re.compile(
    r"(?im)(?:^\s*(?:FAILED|FAIL|ERROR)\b|"
    r"^\s*[^\s:]+\.py::[^\s\[]+(?:\[[^\]]+\])?\s+(?:FAILED|ERROR)(?:\s+\[\s*\d+%\])?\s*$|"
    r"\b[1-9]\d*\s+(?:failed|failing|timed out|interrupted)\b|"
    r"(?:,\s*|\b)[1-9]\d*\s+errors?\s+in\s+\d+(?:\.\d+)?s\b|"
    r",\s*[1-9]\d*\s+errors?\b|"
    r"^\s*test result:\s+FAILED\.|"
    r"--- FAIL:|"
    r"^\s*no tests ran\b|"
    r"^\s*collected 0 items\b|"
    r"^\s*No tests found\b)"
)
_PYTEST_SUMMARY_PASS = re.compile(
    r"(?m)^\s*=*\s*(?:\d+\s+(?:skipped|deselected|xfailed|xpassed|warnings?),\s+)*"
    r"[1-9]\d*\s+passed"
    r"(?:,\s+\d+\s+(?:skipped|deselected|xfailed|xpassed|warnings?))*"
    r"\s+in\s+\d+(?:\.\d+)?s(?:\s+\(\d+:\d+:\d+\))?\s*=*\s*$"
)
_PYTEST_VERBOSE_PASS = re.compile(
    r"(?m)^\s*(?P<nodeid>[^\s:]+\.py::[^\s\[]+(?:\[[^\]]+\])?)"
    r"\s+PASSED(?:\s+\[\s*\d+%\])?\s*$"
)
_PLAYWRIGHT_SUMMARY_PASS = re.compile(
    r"(?m)^\s*[1-9]\d*\s+passed(?:,\s+\d+\s+(?:skipped|flaky))?"
    r"\s+\(\d+(?:\.\d+)?(?:ms|s|m|h)\)\s*$"
)
_JEST_SUMMARY_PASS = re.compile(
    r"(?m)^\s*Tests:\s+(?:\d+\s+(?:skipped|todo),\s+)*[1-9]\d*\s+passed,\s+\d+\s+total\s*$"
)
_VITEST_SUMMARY_PASS = re.compile(
    r"(?m)^\s*Tests\s+[1-9]\d*\s+passed(?:\s+\|\s+\d+\s+(?:skipped|todo))?\s+\(\d+\)\s*$"
)
_MOCHA_SUMMARY_PASS = re.compile(
    r"(?m)^\s*[1-9]\d*\s+passing\s+\(\d+(?:\.\d+)?(?:ms|s|m|h)\)\s*$"
)
_CARGO_SUMMARY_PASS = re.compile(
    r"(?m)^\s*test result:\s+ok\.\s+[1-9]\d*\s+passed;\s+0\s+failed;\s+"
    r"\d+\s+ignored;\s+\d+\s+measured;\s+\d+\s+filtered out"
    r"(?:;\s+finished in\s+\d+(?:\.\d+)?s)?\s*$"
)


class _Runner(StrEnum):
    PYTEST = auto()
    PLAYWRIGHT = auto()
    NODE_SCRIPT = auto()
    CARGO = auto()


def _has_positive_flow_expr(expr: str) -> bool:
    if _UNIT_MARKER.search(expr):
        return False
    return bool(_FLOW_WORD.search(_NEGATED_FLOW.sub(" ", expr)))


def _tokenize_command(command: str) -> list[str] | None:
    stripped = command.strip()
    if not stripped or any(ch in stripped for ch in _SHELL_META):
        return None
    try:
        tokens = shlex.split(stripped)
    except ValueError:
        return None
    if not tokens or _REJECTED_FLAGS.intersection(tokens):
        return None
    return tokens


def _unwrap_prefix(tokens: list[str]) -> list[str]:
    match tokens:
        case ["uv" | "poetry", "run", "--", *rest]:
            return rest
        case ["uv" | "poetry", "run", *rest]:
            return rest
        case ["npx" | "pnpx" | "bunx", *rest]:
            return rest
        case ["npm" | "pnpm" | "yarn", "exec", "--", *rest]:
            return rest
        case ["npm" | "pnpm" | "yarn", "exec", *rest]:
            return rest
        case _:
            return tokens


def _is_pytest_flow(args: list[str]) -> bool:
    has_flow = False
    skip_next = False
    expect_expr = False
    for arg in args:
        if skip_next:
            skip_next = False
            continue
        if expect_expr:
            expect_expr = False
            has_flow = has_flow or _has_positive_flow_expr(arg)
            continue
        if arg in {"-m", "-k"}:
            expect_expr = True
            continue
        if arg.startswith(("-m=", "-k=")):
            has_flow = has_flow or _has_positive_flow_expr(arg[3:])
            continue
        if arg in _PYTEST_VALUE_FLAGS:
            skip_next = True
            continue
        if arg.startswith("-"):
            continue
        if _UNIT_MARKER.search(arg):
            return False
        if _FLOW_MARKER.search(arg):
            has_flow = True
    return has_flow


def _is_playwright_flow(args: list[str]) -> bool:
    return not any(not arg.startswith("-") and _UNIT_MARKER.search(arg) for arg in args)


def _is_cargo_flow(args: list[str]) -> bool:
    targets: list[str] = []
    expect_target = False
    for arg in args:
        if arg == "--":
            break
        if expect_target:
            expect_target = False
            targets.append(arg)
            continue
        if arg in _CARGO_DISALLOWED_FLAGS:
            return False
        if arg == "--test":
            expect_target = True
            continue
        if arg.startswith("--test="):
            targets.append(arg[7:])
    if not targets:
        return False
    return all(
        target
        and not target.startswith("-")
        and "*" not in target
        and "?" not in target
        and not _UNIT_MARKER.search(target)
        for target in targets
    )


def _extract_node_script(tokens: list[str]) -> tuple[str, list[str]] | None:
    match tokens:
        case ["npm" | "pnpm" | "yarn" | "bun", "run", script, *rest]:
            return script, rest
        case ["pnpm" | "yarn", script, *rest]:
            return script, rest
        case _:
            return None


def _is_node_script_flow(tokens: list[str]) -> bool:
    extracted = _extract_node_script(tokens)
    if extracted is None:
        return False
    script, rest = extracted
    if (
        not _FLOW_MARKER.search(script)
        or _UNIT_MARKER.search(script)
        or _NON_TEST_ACTION.search(script)
    ):
        return False
    return not any(not arg.startswith("-") and _UNIT_MARKER.search(arg) for arg in rest)


def _classify_command(command: str) -> _Runner | None:
    tokens = _tokenize_command(command)
    if tokens is None:
        return None
    unwrapped = _unwrap_prefix(tokens)
    match unwrapped:
        case ["python" | "python3", "-m", "pytest", *args] | ["pytest", *args]:
            return _Runner.PYTEST if _is_pytest_flow(args) else None
        case ["playwright", "test", *args] | ["yarn", "playwright", "test", *args]:
            return _Runner.PLAYWRIGHT if _is_playwright_flow(args) else None
        case ["cargo", "test", *args]:
            return _Runner.CARGO if _is_cargo_flow(args) else None
        case _:
            return _Runner.NODE_SCRIPT if _is_node_script_flow(tokens) else None


def _has_pytest_pass(output: str) -> bool:
    nodeids = [m.group("nodeid") for m in _PYTEST_VERBOSE_PASS.finditer(output)]
    if nodeids:
        return any(not _UNIT_MARKER.search(nodeid) for nodeid in nodeids)
    return bool(_PYTEST_SUMMARY_PASS.search(output))


def _has_passing_evidence(runner: _Runner, output: str) -> bool:
    match runner:
        case _Runner.PYTEST:
            return _has_pytest_pass(output)
        case _Runner.PLAYWRIGHT:
            return bool(_PLAYWRIGHT_SUMMARY_PASS.search(output))
        case _Runner.NODE_SCRIPT:
            return bool(
                _PLAYWRIGHT_SUMMARY_PASS.search(output)
                or _JEST_SUMMARY_PASS.search(output)
                or _VITEST_SUMMARY_PASS.search(output)
                or _MOCHA_SUMMARY_PASS.search(output)
            )
        case _Runner.CARGO:
            return bool(_CARGO_SUMMARY_PASS.search(output))


def is_flow_command(command: str) -> bool:
    """Recognize targeted attempts even when the runner fails before its summary."""
    return _classify_command(command) is not None


def verifies_flow(command: str, output: str) -> bool:
    """Return True when command and output show a passing E2E, integration, or contract flow test."""
    runner = _classify_command(command)
    if runner is None:
        return False
    cleaned = _ANSI_RE.sub("", output)
    if not cleaned.strip() or _FAILURE_RE.search(cleaned):
        return False
    return _has_passing_evidence(runner, cleaned)
