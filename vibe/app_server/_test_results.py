from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum, auto
import re

__all__ = [
    "MAX_STORED_LINE_CHARS",
    "MAX_STORED_RESULT_LINES",
    "ResultFormat",
    "TestResults",
    "parse_test_results",
]

MAX_STORED_RESULT_LINES = 1000
MAX_STORED_LINE_CHARS = 1024


class ResultFormat(StrEnum):
    """Test-runner output family that produced passing evidence."""

    TAP = auto()
    GO = auto()
    CARGO = auto()
    UNITTEST = auto()
    PYTEST = auto()
    JEST = auto()
    VITEST = auto()
    MOCHA = auto()
    PLAYWRIGHT = auto()


_ANSI_RE = re.compile(r"\x1b(?:\[[0-9;:?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\))")

_TAP_PLAN_RE = re.compile(r"^1\.\.(\d+)(?:\s+#.*)?$")
_TAP_COUNT_RE = re.compile(r"^#\s*(tests|pass|fail|skipped|todo|cancelled)\s+(\d+)\b")
_TAP_RESULT_RE = re.compile(r"^(not ok|ok)\s+(?:\d+\s+-\s+|\d+\s+|-\s+)(.*)$")
_TAP_DIRECTIVE_RE = re.compile(r"#\s*(SKIP|TODO)\b", re.IGNORECASE)

_GO_RESULT_RE = re.compile(r"^---\s+(PASS|FAIL|SKIP):")
_GO_PACKAGE_RE = re.compile(r"^(ok|FAIL)\s+(\S+)\s+(?:\d[\d.]*s\b|\(cached\)|\[)")
_GO_NO_FILES_RE = re.compile(r"^\?\s+\S+\s+\[no test files\]")
_GO_NO_TESTS = "testing: warning: no tests to run"

_CARGO_SUMMARY_RE = re.compile(
    r"^test result:\s+(ok|FAILED)\.\s+(\d+) passed;\s+(\d+) failed(?:;\s+(\d+) ignored)?"
)
_CARGO_RUNNING_ZERO_RE = re.compile(r"^running 0 tests?\b")
_CARGO_TEST_RE = re.compile(r"^test\s+.+\s+\.\.\.\s+(ok|FAILED|ignored)$")

_UNITTEST_RAN_RE = re.compile(r"^Ran (\d+) tests?\b")
_UNITTEST_STATUS_RE = re.compile(r"^(OK|FAILED)(?:\s+\(([^)]*)\))?$")
_UNITTEST_KV_RE = re.compile(r"([\w ]+?)=(\d+)")
_UNITTEST_TEST_RE = re.compile(
    r"^.+ \.\.\. (ok|FAIL|ERROR|skipped\b.*|expected failure|unexpected success)$"
)

_PYTEST_SEGMENT = r"\d+ (?:passed|failed|skipped|errors?|xfailed|xpassed|deselected|warnings?|reruns?)"
_PYTEST_SUMMARY_BODY_RE = re.compile(rf"{_PYTEST_SEGMENT}(?:, {_PYTEST_SEGMENT})*")
_PYTEST_SEGMENT_RE = re.compile(r"(\d+) (\w+)")
_PYTEST_DURATION_RE = re.compile(r"\s+in\s+[\d.]+s(?:\s+\([^)]*\))?$")
_PYTEST_COLLECTED_ZERO_RE = re.compile(r"^collected 0 items?$")
_PYTEST_ERROR_COLLECTING_RE = re.compile(r"^ERROR collecting\b")
_PYTEST_SHORT_RE = re.compile(
    r"^(?:\[gw\d+\]\s+(?:\[\s*\d+%\]\s+)?)?(PASSED|FAILED|ERROR|SKIPPED|XFAIL|XPASS)\s+(.+)$"
)
_PYTEST_VERBOSE_RE = re.compile(
    r"^(.+)\s+(PASSED|FAILED|ERROR|SKIPPED|XFAIL|XPASS)(?:\s+(?:\[\s*\d+%\]|\([^)]*\)))?$"
)
_PYTEST_BARE_TEST_RE = re.compile(r"test_[\w.\[\]-]+")

_TESTS_SUMMARY_RE = re.compile(r"^Tests(?::|\s)\s*(.*)$")
_SUITE_SUMMARY_RE = re.compile(r"^Test (?:Suites|Files)(?::|\s)\s*(.*)$")
_COUNT_SEGMENT_RE = re.compile(r"(\d+)\s+(passed|failed|skipped|todo|pending|total)\b")
_JEST_FILE_RE = re.compile(r"^(PASS|FAIL)\s+\S+")
_VITEST_FILE_RE = re.compile(r"^\S+\s+\((\d+) tests?\b([^)]*)\)")
_VITEST_FILE_SEGMENT_RE = re.compile(r"(\d+)\s+(failed|skipped|todo)\b")
_NO_TESTS_FOUND = ("No tests found", "No test files found")
_MARKER_CATEGORY = {
    "✓": "passed",
    "✔": "passed",
    "✕": "failed",
    "×": "failed",
    "✗": "failed",
    "✖": "failed",
    "○": "skipped",
    "↓": "skipped",
    "✎": "skipped",
}

_JS_SUMMARY_WORD = (
    r"passed|passing|failed|failing|skipped|pending|flaky|timed out|interrupted"
)
_JS_SUMMARY_DURATION_RE = re.compile(
    rf"^(?P<segments>\d+\s+(?:{_JS_SUMMARY_WORD})"
    rf"(?:,\s*\d+\s+(?:{_JS_SUMMARY_WORD}))*"
    rf")\s+\((?P<duration>\d[\d.]*)(?:ms|s|m|h)\)$"
)
_JS_SUMMARY_BARE_RE = re.compile(
    r"^(?P<segments>\d+\s+(?:failed|failing|skipped|pending|flaky|timed out|interrupted))$"
)
_JS_SUMMARY_SEGMENT_RE = re.compile(rf"(\d+)\s+({_JS_SUMMARY_WORD})\b")


@dataclass(frozen=True, slots=True)
class TestResults:
    __test__ = False

    passed: tuple[str, ...] = ()
    skipped: tuple[str, ...] = ()
    failed: bool = False
    empty: bool = False
    ran: bool = False
    passed_formats: frozenset[ResultFormat] = frozenset()


@dataclass
class _State:
    passed_lines: list[str] = field(default_factory=list)
    skipped_lines: list[str] = field(default_factory=list)
    passed_total: int = 0
    failed_total: int = 0
    skipped_total: int = 0
    other_executed_total: int = 0
    passed_formats: set[ResultFormat] = field(default_factory=set)
    saw_passed_individual: bool = False
    saw_failed_individual: bool = False
    saw_skipped_individual: bool = False
    saw_executed_individual: bool = False
    saw_failure: bool = False
    zero_seen: bool = False
    go_pending_zero: bool = False
    go_individual_seen: bool = False
    go_package_pass_seen: bool = False
    jest_pass_file_seen: bool = False
    tests_summary_seen: bool = False
    unittest_ran_total: int = 0
    unittest_failed_total: int = 0
    unittest_skipped_total: int = 0
    unittest_xfail_total: int = 0
    unittest_status_seen: bool = False
    tap_tests_total: int = 0
    tap_pass_total: int = 0
    tap_fail_total: int = 0
    tap_counts_seen: bool = False

    def add_passed(self, line: str, *formats: ResultFormat) -> None:
        self.saw_passed_individual = True
        self.saw_executed_individual = True
        self.passed_formats.update(formats)
        self._store(self.passed_lines, line)

    def add_skipped(self, line: str) -> None:
        self.saw_skipped_individual = True
        self._store(self.skipped_lines, line)

    def add_failed(self) -> None:
        self.saw_failed_individual = True
        self.saw_executed_individual = True

    def mark_executed(self) -> None:
        self.saw_executed_individual = True

    def _store(self, bucket: list[str], line: str) -> None:
        if len(bucket) < MAX_STORED_RESULT_LINES and len(line) <= MAX_STORED_LINE_CHARS:
            bucket.append(line)


def _tap_count(state: _State, kind: str, count: int) -> None:
    state.tap_counts_seen = True
    match kind:
        case "tests":
            state.tap_tests_total += count
        case "pass":
            state.tap_pass_total += count
            state.passed_total += count
            if count > 0:
                state.passed_formats.add(ResultFormat.TAP)
        case "fail":
            state.tap_fail_total += count
            state.failed_total += count
        case "skipped" | "todo":
            state.skipped_total += count
        case "cancelled":
            state.other_executed_total += count
            if count > 0:
                state.saw_failure = True


def _tap_line(state: _State, line: str) -> bool:
    if match := _TAP_PLAN_RE.match(line):
        if int(match[1]) == 0:
            state.zero_seen = True
        return True
    if line.startswith("Bail out!"):
        state.saw_failure = True
        return True
    if match := _TAP_COUNT_RE.match(line):
        _tap_count(state, match[1], int(match[2]))
        return True
    if match := _TAP_RESULT_RE.match(line):
        if _TAP_DIRECTIVE_RE.search(match[2]):
            state.add_skipped(line)
        elif match[1] == "not ok":
            state.add_failed()
        else:
            state.add_passed(line, ResultFormat.TAP)
        return True
    return False


def _go_line(state: _State, line: str) -> bool:
    if line.startswith(_GO_NO_TESTS):
        state.go_pending_zero = True
        state.zero_seen = True
        return True
    if line in {"PASS", "FAIL"}:
        if line == "FAIL":
            state.saw_failure = True
        return True
    if match := _GO_RESULT_RE.match(line):
        state.go_individual_seen = True
        match match[1]:
            case "PASS":
                state.add_passed(line, ResultFormat.GO)
            case "FAIL":
                state.add_failed()
            case "SKIP":
                state.add_skipped(line)
        return True
    if _GO_NO_FILES_RE.match(line):
        state.zero_seen = True
        return True
    if match := _GO_PACKAGE_RE.match(line):
        if match[1] == "ok" and not state.go_pending_zero:
            state.go_package_pass_seen = True
        elif match[1] == "FAIL":
            state.saw_failure = True
        state.go_pending_zero = False
        return True
    return False


def _cargo_line(state: _State, line: str) -> bool:
    if match := _CARGO_SUMMARY_RE.match(line):
        passed = int(match[2])
        failed = int(match[3])
        state.passed_total += passed
        state.failed_total += failed
        state.skipped_total += int(match[4] or 0)
        if passed > 0:
            state.passed_formats.add(ResultFormat.CARGO)
        if match[1] == "FAILED":
            state.saw_failure = True
        if passed == 0 and failed == 0:
            state.zero_seen = True
        return True
    if _CARGO_RUNNING_ZERO_RE.match(line):
        state.zero_seen = True
        return True
    if match := _CARGO_TEST_RE.match(line):
        match match[1]:
            case "ok":
                state.add_passed(line, ResultFormat.CARGO)
            case "FAILED":
                state.add_failed()
            case "ignored":
                state.add_skipped(line)
        return True
    return False


def _unittest_status_count(state: _State, key: str, value: int) -> None:
    match key:
        case "failures" | "errors" | "unexpected successes":
            state.unittest_failed_total += value
        case "skipped":
            state.unittest_skipped_total += value
        case "expected failures":
            state.unittest_xfail_total += value


def _unittest_test(state: _State, line: str, word: str) -> None:
    if word == "ok":
        state.add_passed(line, ResultFormat.UNITTEST)
    elif word in {"FAIL", "ERROR"}:
        state.add_failed()
    elif word.startswith("skipped"):
        state.add_skipped(line)
    elif word == "expected failure":
        state.mark_executed()
    else:
        state.add_failed()


def _unittest_line(state: _State, line: str) -> bool:
    if match := _UNITTEST_RAN_RE.match(line):
        ran = int(match[1])
        state.unittest_ran_total += ran
        if ran == 0:
            state.zero_seen = True
        return True
    if match := _UNITTEST_STATUS_RE.match(line):
        state.unittest_status_seen = True
        if match[1] == "FAILED":
            state.saw_failure = True
        for key, value in _UNITTEST_KV_RE.findall(match[2] or ""):
            _unittest_status_count(state, key.strip(), int(value))
        return True
    if match := _UNITTEST_TEST_RE.match(line):
        _unittest_test(state, line, match[1])
        return True
    return False


def _pytest_summary_counts(line: str) -> dict[str, int] | None:
    text = _PYTEST_DURATION_RE.sub("", line.strip("= "))
    if text == "no tests ran":
        return {}
    if _PYTEST_SUMMARY_BODY_RE.fullmatch(text) is None:
        return None
    counts: dict[str, int] = {}
    for amount, word in _PYTEST_SEGMENT_RE.findall(text):
        counts[word] = counts.get(word, 0) + int(amount)
    return counts


def _apply_pytest_status(state: _State, line: str, status: str) -> None:
    match status:
        case "PASSED" | "XPASS":
            state.add_passed(line, ResultFormat.PYTEST)
        case "SKIPPED":
            state.add_skipped(line)
        case "FAILED" | "ERROR":
            state.add_failed()
        case "XFAIL":
            state.mark_executed()


def _pytest_line(state: _State, line: str) -> bool:
    if (counts := _pytest_summary_counts(line)) is not None:
        passed = counts.get("passed", 0) + counts.get("xpassed", 0)
        failed = (
            counts.get("failed", 0) + counts.get("error", 0) + counts.get("errors", 0)
        )
        state.passed_total += passed
        state.failed_total += failed
        state.skipped_total += counts.get("skipped", 0)
        state.other_executed_total += counts.get("xfailed", 0)
        if passed > 0:
            state.passed_formats.add(ResultFormat.PYTEST)
        if passed == 0 and failed == 0 and counts.get("xfailed", 0) == 0:
            state.zero_seen = True
        return True
    if _PYTEST_COLLECTED_ZERO_RE.match(line):
        state.zero_seen = True
        return True
    if _PYTEST_ERROR_COLLECTING_RE.match(line):
        state.saw_failure = True
        return True
    if match := _PYTEST_SHORT_RE.match(line):
        _apply_pytest_status(state, line, match[1])
        return True
    if match := _PYTEST_VERBOSE_RE.match(line):
        if "::" in match[1] or _PYTEST_BARE_TEST_RE.fullmatch(match[1]) is not None:
            _apply_pytest_status(state, line, match[2])
            return True
    return False


def _summary_counts(line: str, pattern: re.Pattern[str]) -> dict[str, int] | None:
    match = pattern.match(line)
    if match is None:
        return None
    counts: dict[str, int] = {}
    for amount, word in _COUNT_SEGMENT_RE.findall(match[1]):
        key = "skipped" if word == "pending" else word
        counts[key] = counts.get(key, 0) + int(amount)
    return counts or None


def _vitest_file_counts(state: _State, category: str, match: re.Match[str]) -> None:
    total = int(match[1])
    segments: dict[str, int] = {}
    for amount, word in _VITEST_FILE_SEGMENT_RE.findall(match[2]):
        segments[word] = segments.get(word, 0) + int(amount)
    failed = segments.get("failed", 0)
    skipped = segments.get("skipped", 0) + segments.get("todo", 0)
    if category == "skipped" and total > skipped + failed:
        skipped = total - failed
    elif category == "failed" and failed == 0 and total > 0:
        failed = 1
    passed = max(0, total - failed - skipped)
    state.passed_total += passed
    state.failed_total += failed
    state.skipped_total += skipped
    if passed > 0:
        state.passed_formats.add(ResultFormat.VITEST)


def _marker_line(state: _State, line: str) -> None:
    category = _MARKER_CATEGORY[line[0]]
    if match := _VITEST_FILE_RE.match(line[1:].strip()):
        _vitest_file_counts(state, category, match)
        return
    match category:
        case "passed":
            # Bare marker lines are consistent with both jest and vitest verbose output.
            state.add_passed(line, ResultFormat.JEST, ResultFormat.VITEST)
        case "failed":
            state.add_failed()
        case _:
            state.add_skipped(line)


def _jest_vitest_line(state: _State, line: str) -> bool:
    if line.startswith(_NO_TESTS_FOUND):
        state.zero_seen = True
        return True
    if counts := _summary_counts(line, _TESTS_SUMMARY_RE):
        state.tests_summary_seen = True
        passed = counts.get("passed", 0)
        state.passed_total += passed
        state.failed_total += counts.get("failed", 0)
        state.skipped_total += counts.get("skipped", 0) + counts.get("todo", 0)
        if passed > 0:
            family = (
                ResultFormat.JEST if line.startswith("Tests:") else ResultFormat.VITEST
            )
            state.passed_formats.add(family)
        if counts.get("passed", 0) == 0 and counts.get("failed", 0) == 0:
            state.zero_seen = True
        return True
    if counts := _summary_counts(line, _SUITE_SUMMARY_RE):
        if counts.get("failed", 0) > 0:
            state.saw_failure = True
        return True
    if match := _JEST_FILE_RE.match(line):
        if match[1] == "PASS":
            state.jest_pass_file_seen = True
        else:
            state.saw_failure = True
        return True
    if line[0] in _MARKER_CATEGORY:
        _marker_line(state, line)
        return True
    return False


def _js_summary_line(state: _State, line: str) -> bool:
    """Playwright (``N passed (D)``) and mocha (``N passing (D)``) summaries."""
    found = _JS_SUMMARY_DURATION_RE.match(line) or _JS_SUMMARY_BARE_RE.match(line)
    if found is None:
        return False
    passed = failed = skipped = flaky = 0
    for amount, word in _JS_SUMMARY_SEGMENT_RE.findall(found["segments"]):
        count = int(amount)
        match word:
            case "passed":
                passed += count
                if count > 0:
                    state.passed_formats.add(ResultFormat.PLAYWRIGHT)
            case "passing":
                passed += count
                if count > 0:
                    state.passed_formats.add(ResultFormat.MOCHA)
            case "failed" | "failing" | "timed out" | "interrupted":
                failed += count
            case "skipped" | "pending":
                skipped += count
            case "flaky":
                # Flaky tests passed only on retry; never enough on their own.
                flaky += count
    state.passed_total += passed
    state.failed_total += failed
    state.skipped_total += skipped
    state.other_executed_total += flaky
    if failed > 0:
        state.saw_failure = True
    if passed == 0 and failed == 0 and flaky == 0:
        state.zero_seen = True
    return True


def _apply_unittest_totals(state: _State) -> None:
    if not state.unittest_status_seen:
        state.other_executed_total += state.unittest_ran_total
        return
    passed = max(
        0,
        state.unittest_ran_total
        - state.unittest_failed_total
        - state.unittest_skipped_total
        - state.unittest_xfail_total,
    )
    state.passed_total += passed
    state.failed_total += state.unittest_failed_total
    state.skipped_total += state.unittest_skipped_total
    state.other_executed_total += state.unittest_xfail_total
    if passed > 0:
        state.passed_formats.add(ResultFormat.UNITTEST)


def _apply_weak_evidence(state: _State) -> None:
    # Package/file pass lines carry no test count; trust them only when no
    # finer-grained evidence contradicts them.
    if state.go_package_pass_seen and not state.go_individual_seen:
        state.passed_total += 1
        state.passed_formats.add(ResultFormat.GO)
    if (
        state.jest_pass_file_seen
        and not state.tests_summary_seen
        and not state.saw_skipped_individual
    ):
        state.passed_total += 1
        state.passed_formats.add(ResultFormat.JEST)


def _build_results(state: _State) -> TestResults:
    if (
        state.tap_counts_seen
        and state.tap_pass_total == 0
        and state.tap_fail_total == 0
        and state.tap_tests_total == 0
    ):
        state.zero_seen = True
    ran = state.saw_passed_individual or state.passed_total > 0
    failed = state.saw_failed_individual or state.saw_failure or state.failed_total > 0
    executed = (
        state.saw_executed_individual
        or state.passed_total > 0
        or state.failed_total > 0
        or state.other_executed_total > 0
    )
    skipped_seen = state.saw_skipped_individual or state.skipped_total > 0
    empty = not executed and (state.zero_seen or skipped_seen)
    return TestResults(
        passed=tuple(state.passed_lines),
        skipped=tuple(state.skipped_lines),
        failed=failed,
        empty=empty,
        ran=ran,
        passed_formats=frozenset(state.passed_formats),
    )


_HANDLERS: tuple[Callable[[_State, str], bool], ...] = (
    _tap_line,
    _go_line,
    _cargo_line,
    _unittest_line,
    _pytest_line,
    _js_summary_line,
    _jest_vitest_line,
)


def parse_test_results(output: str) -> TestResults:
    """Parse test-runner output into bounded result evidence.

    Only complete individual passing/skipped lines are stored, at most
    MAX_STORED_RESULT_LINES entries of at most MAX_STORED_LINE_CHARS chars
    each; suite totals only drive ran/failed/empty. Unrecognized output
    yields all-false results.
    """
    if not output:
        return TestResults()
    state = _State()
    for raw_line in output.splitlines():
        line = _ANSI_RE.sub("", raw_line) if "\x1b" in raw_line else raw_line
        line = line.strip()
        if not line:
            continue
        for handler in _HANDLERS:
            if handler(state, line):
                break
    _apply_unittest_totals(state)
    _apply_weak_evidence(state)
    return _build_results(state)
