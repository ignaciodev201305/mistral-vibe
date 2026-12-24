"""Pure detection of observable end-to-end, integration, or contract flow checks."""

from __future__ import annotations

from enum import StrEnum, auto
import re

from vibe.app_server._check_command import normalize_check_tokens
from vibe.app_server._check_observation import CheckObservation
from vibe.app_server._test_results import ResultFormat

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
_GO_EXPR_FLAGS = frozenset({"-run", "-skip"})
_GO_VALUE_FLAGS = frozenset({
    "-args",
    "-asmflags",
    "-bench",
    "-benchtime",
    "-buildvcs",
    "-compiler",
    "-count",
    "-covermode",
    "-coverpkg",
    "-coverprofile",
    "-cpu",
    "-cpuprofile",
    "-exec",
    "-gccgoflags",
    "-gcflags",
    "-installsuffix",
    "-ldflags",
    "-memprofile",
    "-blockprofile",
    "-mutexprofile",
    "-mod",
    "-modfile",
    "-o",
    "-outputdir",
    "-overlay",
    "-p",
    "-parallel",
    "-pgo",
    "-pkgdir",
    "-tags",
    "-timeout",
    "-toolexec",
    "-trace",
})
_NODE_TEST_VALUE_FLAGS = frozenset({
    "--test-concurrency",
    "--test-reporter",
    "--test-reporter-destination",
    "--test-timeout",
})


class _Runner(StrEnum):
    PYTEST = auto()
    PLAYWRIGHT = auto()
    NODE_SCRIPT = auto()
    NODE_TEST = auto()
    CARGO = auto()
    GO = auto()


# Output families whose passing evidence can verify each runner's flow.
_RUNNER_FORMATS: dict[_Runner, frozenset[ResultFormat]] = {
    _Runner.PYTEST: frozenset({ResultFormat.PYTEST}),
    _Runner.PLAYWRIGHT: frozenset({ResultFormat.PLAYWRIGHT}),
    _Runner.NODE_SCRIPT: frozenset({
        ResultFormat.PLAYWRIGHT,
        ResultFormat.JEST,
        ResultFormat.VITEST,
        ResultFormat.MOCHA,
    }),
    _Runner.NODE_TEST: frozenset({ResultFormat.TAP}),
    _Runner.CARGO: frozenset({ResultFormat.CARGO}),
    _Runner.GO: frozenset({ResultFormat.GO}),
}


def _has_positive_flow_expr(expr: str) -> bool:
    if _UNIT_MARKER.search(expr):
        return False
    return bool(_FLOW_WORD.search(_NEGATED_FLOW.sub(" ", expr)))


def _tokenize_command(command: str) -> list[str] | None:
    return normalize_check_tokens(command)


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


def _is_go_flow(args: list[str]) -> bool:
    has_flow = False
    skip_next = False
    expect_expr: str | None = None
    for arg in args:
        if skip_next:
            skip_next = False
            continue
        if expect_expr is not None:
            flag, expect_expr = expect_expr, None
            if _has_positive_flow_expr(arg):
                if flag == "-skip":
                    return False
                has_flow = True
            continue
        if arg == "--":
            break
        flag, separator, value = arg.partition("=")
        if flag in _GO_EXPR_FLAGS:
            if separator:
                if _has_positive_flow_expr(value):
                    if flag == "-skip":
                        return False
                    has_flow = True
            else:
                expect_expr = flag
            continue
        if arg in _GO_VALUE_FLAGS:
            skip_next = True
            continue
        if arg.startswith("-"):
            continue
        if _UNIT_MARKER.search(arg):
            return False
        if _FLOW_MARKER.search(arg):
            has_flow = True
    return has_flow


def _is_node_test_flow(args: list[str]) -> bool:
    has_flow = False
    skip_next = False
    expect_expr: str | None = None
    for arg in args:
        if skip_next:
            skip_next = False
            continue
        if expect_expr is not None:
            flag, expect_expr = expect_expr, None
            if _has_positive_flow_expr(arg):
                if flag == "--test-skip-pattern":
                    return False
                has_flow = True
            continue
        if arg == "--":
            break
        flag, separator, value = arg.partition("=")
        if flag in {"--test-name-pattern", "--test-skip-pattern"}:
            if separator:
                if _has_positive_flow_expr(value):
                    if flag == "--test-skip-pattern":
                        return False
                    has_flow = True
            else:
                expect_expr = flag
            continue
        if arg in _NODE_TEST_VALUE_FLAGS:
            skip_next = True
            continue
        if arg.startswith("-"):
            continue
        if _UNIT_MARKER.search(arg):
            return False
        if _FLOW_MARKER.search(arg):
            has_flow = True
    return has_flow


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


def _is_js_runner_flow(args: list[str]) -> bool:
    has_flow = False
    for arg in args:
        if arg.startswith("-"):
            continue
        if _UNIT_MARKER.search(arg):
            return False
        if _FLOW_MARKER.search(arg):
            has_flow = True
    return has_flow


def _classify_command(command: str) -> _Runner | None:
    tokens = _tokenize_command(command)
    if tokens is None:
        return None
    match tokens:
        case ["python" | "python3", "-m", "pytest", *args] | ["pytest", *args]:
            runner = _Runner.PYTEST if _is_pytest_flow(args) else None
        case ["playwright", "test", *args] | ["yarn", "playwright", "test", *args]:
            runner = _Runner.PLAYWRIGHT if _is_playwright_flow(args) else None
        case ["vitest" | "jest" | "mocha", *args]:
            runner = _Runner.NODE_SCRIPT if _is_js_runner_flow(args) else None
        case ["cargo", "test", *args]:
            runner = _Runner.CARGO if _is_cargo_flow(args) else None
        case ["go", "test", *args]:
            runner = _Runner.GO if _is_go_flow(args) else None
        case ["node", *args] if "--test" in args:
            runner = _Runner.NODE_TEST if _is_node_test_flow(args) else None
        case _:
            runner = _Runner.NODE_SCRIPT if _is_node_script_flow(tokens) else None
    return runner


def is_flow_command(command: str) -> bool:
    """Recognize targeted attempts even when the runner fails before its summary."""
    return _classify_command(command) is not None


def verifies_flow(command: str, output: str) -> bool:
    """Return True when command and output show a passing E2E, integration, or contract flow test."""
    runner = _classify_command(command)
    if runner is None:
        return False
    observation = CheckObservation.from_output(command, output)
    if observation is None:
        return False
    results = observation.results
    # Skipped-only or zero-test runs never accredit a flow.
    if results.failed or results.empty or not results.ran:
        return False
    if not results.passed_formats & _RUNNER_FORMATS[runner]:
        return False
    if runner is _Runner.PYTEST and results.passed:
        # Verbose nodeids decide alone: at least one passing test must sit
        # outside unit-test paths.
        return any(not _UNIT_MARKER.search(line) for line in results.passed)
    return True
