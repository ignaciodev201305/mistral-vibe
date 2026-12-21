"""Turn-local validation of declared verification, without interpreting answer prose."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import json
from pathlib import Path
import re
import shlex
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from vibe.app_server._requirement_trace import RequirementResult, RequirementTrace

if TYPE_CHECKING:
    from vibe.app_server._cross_component import CrossComponentTracker
    from vibe.app_server._invariants import InvariantTracker
    from vibe.app_server._task_state import TaskState

_TAG = "<vibe-evidence>"
_END = "</vibe-evidence>"
_HARD_SHELL_META = frozenset(";\n\r`$|")
_ENV_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=.*$")
_TEST_SCRIPT_RE = re.compile(
    r"^(?:test|lint|build|check|typecheck|vitest|jest)(?:[:_-].*)?$"
)
_PY_SCRIPT_RE = re.compile(r"^(?:[\w./-]+/)?(?:test[\w.-]*|smoke|verify)\.py$")
_REJECTED_CHECK_FLAGS = frozenset({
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
_FAILURE = re.compile(r"(?m)^\s*(?:FAILED|FAIL)\b|\b[1-9]\d* failed\b|--- FAIL:")


def _is_safe_setup_segment(segment: str) -> bool:
    try:
        tokens = shlex.split(segment)
    except ValueError:
        return False
    match tokens:
        case ["cd", target] if target and not target.startswith("-"):
            return True
        case ["export", *assignments] if assignments:
            return all(_ENV_ASSIGN_RE.match(item) for item in assignments)
        case _:
            return False


_LITERAL_ASSIGNMENT = re.compile(
    r"""([a-zA-Z_][a-zA-Z_0-9]*)=(?:/[\w./:+-]*|'/[\w ./+:\-]*'|"/[\w ./+:\-]*")"""
)
_PATH_REFERENCE = re.compile(r'"\$(?:\{(\w+)\}|(\w+))([\w ./+:\-]*)"')


def _runner_line(command: str) -> str:
    return command.rsplit("\n", 1)[-1].strip()


def _script_runner(script: str) -> str | None:
    """Accept only literal setup followed by one runner, without executing shell code."""
    lines = [line.strip() for line in script.split("\n") if line.strip()]
    if not lines or lines[0] != "set -euo pipefail":
        return None
    names: set[str] = set()
    for line in lines[1:-1]:
        assignment = _LITERAL_ASSIGNMENT.fullmatch(line)
        if not assignment:
            return None
        names.add(assignment[1])

    # Keep references opaque. In particular, don't substitute values into
    # the command or expose setup values in the evidence annotation.
    def reference(match: re.Match[str]) -> str:
        if (match[1] or match[2]) not in names:
            return match[0]
        return f'"VARIABLE{match[3]}"'

    runner = lines[-1]
    if any(char in runner for char in "&<>#()\\"):
        return None
    return _PATH_REFERENCE.sub(reference, runner)


def normalize_check_tokens(command: str) -> list[str] | None:
    """Return normalized executable tokens for a direct or cd-prefixed check command.

    Rejects shell pipelines, failure masking (`|| true`), subshells, and command lists.
    Allows leading `cd <dir> &&` / `export K=V &&` setup segments, inline `K=V` env
    assignments, wrapper prefixes (`uv run`, `npx`, `pnpm exec`, etc.), and path-qualified
    executables (`.venv/bin/python`, `./node_modules/.bin/vitest`).
    """
    stripped = command.strip()
    if "\n" in stripped:
        stripped = _script_runner(stripped) or ""
    if not stripped or any(ch in stripped for ch in _HARD_SHELL_META):
        return None
    segments = [part.strip() for part in stripped.split("&&")]
    if any(not part or "&" in part for part in segments) or not all(
        _is_safe_setup_segment(part) for part in segments[:-1]
    ):
        return None
    try:
        tokens = shlex.split(segments[-1])
    except ValueError:
        return None
    while tokens and _ENV_ASSIGN_RE.match(tokens[0]):
        tokens = tokens[1:]
    if not tokens or _REJECTED_CHECK_FLAGS.intersection(tokens):
        return None
    tokens = _unwrap_runner_prefix(tokens)
    if not tokens:
        return None
    head = Path(tokens[0]).name
    return [head, *tokens[1:]] if head != tokens[0] else tokens


def _unwrap_runner_prefix(tokens: list[str]) -> list[str]:
    while tokens:
        head = Path(tokens[0]).name
        rest = tokens[1:]
        if head in {"uv", "poetry"} and rest and rest[0] == "run":
            tokens = rest[2:] if len(rest) > 1 and rest[1] == "--" else rest[1:]
            continue
        if head in {"npx", "pnpx", "bunx"}:
            tokens = rest[1:] if rest and rest[0] == "--" else rest
            continue
        if head in {"npm", "pnpm", "yarn"} and rest and rest[0] == "exec":
            tokens = rest[2:] if len(rest) > 1 and rest[1] == "--" else rest[1:]
            continue
        break
    return tokens


_DIRECT_RUNNERS = frozenset({
    "pytest",
    "unittest",
    "vitest",
    "jest",
    "mocha",
    "mypy",
    "pyright",
    "ctest",
})
_JS_PKG_MANAGERS = frozenset({"npm", "yarn", "pnpm", "bun"})


def _is_check_command(command: str, output: str, *, failed: bool) -> bool:
    tokens = normalize_check_tokens(command)
    if not tokens:
        return False
    match tokens:
        case ["python" | "python3", "-m", "build", *_]:
            # A build proves artifact creation only, never installation or import.
            return failed or bool(
                re.search(
                    r"(?m)^Successfully built [^\n]+(?:\.whl|\.tar\.gz)\s*$", output
                )
            )
        case [head, *_] if head in _DIRECT_RUNNERS:
            matched = True
        case ["python" | "python3", "-m", "pytest" | "unittest", *_]:
            matched = True
        case ["python" | "python3", script, *_] if _PY_SCRIPT_RE.match(script):
            matched = True
        case (
            ["ruff", "check", *_]
            | ["cargo", "test" | "check" | "clippy", *_]
            | ["go", "test", *_]
            | ["dotnet", "test", *_]
            | ["make", "test" | "check" | "lint", *_]
            | ["playwright", "test", *_]
        ):
            matched = True
        case ["node", *args] if "--test" in args:
            matched = True
        case [pm, "run", script, *_] | [pm, script, *_] if (
            pm in _JS_PKG_MANAGERS and _TEST_SCRIPT_RE.match(script)
        ):
            matched = True
        case _:
            matched = False
    return matched


def _normalized_text(text: str) -> str:
    return " ".join(text.casefold().replace("`", "").split()).rstrip(".。")


def _negative(output: str) -> bool:
    try:
        data = json.loads(output)
    except (ValueError, RecursionError):
        return bool(_FAILURE.search(output))
    if not isinstance(data, dict):
        return False
    return (
        any(data.get(key) is False for key in ("ok", "success", "valid", "passed"))
        or any(
            str(data.get(key)).lower() in {"failed", "failure", "error"}
            for key in ("status", "outcome")
        )
        or any(
            data.get(key, 0) != 0
            for key in ("exit_code", "returncode", "failed", "failures")
        )
    )


class _Report(BaseModel):
    model_config = ConfigDict(
        extra="forbid", strict=True, str_strip_whitespace=True, str_min_length=1
    )
    status: Literal["verified", "partial"]
    checks: list[str]
    open: list[str]


class _TracedReport(_Report):
    requirements: list[RequirementResult] = Field(default_factory=list)


class _TaskReport(_TracedReport):
    decisions: list[str] = Field(default_factory=list)
    risks: list[str] = Field(default_factory=list)


@dataclass(frozen=True)
class CheckRecord:
    call_id: str
    command: str
    passed: bool
    flow: bool = False


@dataclass(frozen=True)
class Decision:
    action: Literal["accept", "replace", "retry"]
    text: str
    reason: str
    flow_checks: tuple[str, ...] = ()


class EvidenceCompletion:
    def __init__(
        self,
        requirements: Mapping[str, str] | None = None,
        *,
        cross_component: bool = False,
        invariant_driven: bool = False,
        end_to_end: bool = False,
        persistent_task_state: bool = False,
        prompt: str | None = None,
        cwd: str | Path | None = None,
    ) -> None:
        self._trace = (
            RequirementTrace(requirements) if requirements is not None else None
        )
        self._cross_component: CrossComponentTracker | None = None
        self._end_to_end = end_to_end
        self._persistent_task_state = persistent_task_state
        self._planning_items: list[str] = []
        if persistent_task_state and requirements == {} and prompt:
            from vibe.app_server._requirement_sources import extract_requirements

            # Inferred items help resume a task but do not require evidence rows.
            self._planning_items = list(extract_requirements(prompt).values())
        self._report: _TaskReport | None = None
        self._review_risk: str | None = None
        if cross_component or end_to_end:
            from vibe.app_server._cross_component import CrossComponentTracker

            self._cross_component = CrossComponentTracker(cwd=cwd)
        self._invariants: InvariantTracker | None = None
        if invariant_driven and prompt:
            from vibe.app_server._invariants import InvariantTracker

            tracker = InvariantTracker(prompt, cwd=cwd)
            if tracker.has_invariants:
                self._invariants = tracker
        self._edited = False
        self._edited_files: list[str] = []
        self._checks: dict[str, CheckRecord] = {}
        self._invalidated: dict[str, tuple[CheckRecord, str]] = {}
        self._last_invalidated: list[CheckRecord] = []
        self._failed: dict[str, str] = {}
        self._retry_reason: str | None = None

    def task_snapshot(
        self,
        session_id: str,
        turn_id: str,
        cwd: str,
        decision: Decision | None,
        *,
        continuation: TaskState | None = None,
    ) -> TaskState | None:
        """Describe progress without exporting tool output or reusable proof."""
        if not self._edited:
            return None
        from vibe.app_server._task_state import TaskState

        status: Literal["in_progress", "retry", "partial", "verified"] = "in_progress"
        pending: list[str] = []
        report = None
        if decision is not None:
            if decision.action == "retry":
                status = "retry"
                pending.append(f"Repeat checks after correction ({decision.reason})")
            elif decision.reason == "verified":
                status = "verified"
                report = self._report
            elif decision.reason == "partial":
                status = "partial"
                report = self._report
                if report:
                    pending.extend(report.open)
            else:
                status = "partial"
                pending.append(f"Verification incomplete ({decision.reason})")
        risks = list(report.risks) if report else []
        if self._review_risk and status != "verified":
            risks.append(self._review_risk)
        checks = []
        for rec in self._checks.values():
            runner = rec.command.split()[0]
            outcome = "passed" if rec.passed else "failed"
            kind = "flow" if rec.flow else "check"
            checks.append(f"{runner} {kind}: {outcome}")
        if self._invalidated and not checks:
            pending.append("Rerun invalidated checks")
        requirements = (
            [text for key, text in self._trace.sources.items() if key != "review"]
            if self._trace
            else []
        ) or self._planning_items
        decisions = list(report.decisions) if report else []
        files = list(self._edited_files)
        if continuation is not None:
            # Carry context forward without importing any old validation state.
            requirements = continuation.requirements or requirements
            decisions.extend(continuation.decisions)
            files.extend(continuation.files)
            if status != "verified":
                risks.extend(continuation.risks)
                if report is None:
                    pending.extend(continuation.pending)
        return TaskState(
            session_id=session_id,
            turn_id=turn_id,
            cwd=cwd,
            status=status,
            requirements=requirements,
            decisions=decisions,
            risks=risks,
            pending=pending,
            files=files,
            checks=checks,
        )

    def check_record(self, call_id: str) -> CheckRecord | None:
        return self._checks.get(call_id)

    def last_invalidated(self) -> tuple[CheckRecord, ...]:
        return tuple(self._last_invalidated)

    def state_summary(self) -> str:
        parts: list[str] = []
        if self._edited_files:
            parts.append("Edited files: " + ", ".join(self._edited_files) + ".")
        valid = [rec for rec in self._checks.values() if rec.passed]
        if valid:
            parts.append(
                "Valid checks: "
                + ", ".join(f"{rec.call_id} ({rec.command})" for rec in valid)
                + "."
            )
        if self._invalidated:
            parts.append(
                "Invalidated checks (rerun required): "
                + ", ".join(
                    f"{rec.call_id} ({rec.command}, {reason})"
                    for rec, reason in self._invalidated.values()
                )
                + "."
            )
        if self._failed:
            parts.append(
                "Failed checks (rerun required): "
                + ", ".join(
                    f"{cid} ({_runner_line(cmd)})" for cmd, cid in self._failed.items()
                )
                + "."
            )
        return " ".join(parts)

    def _invalidate_checks(self, reason: str) -> None:
        self._last_invalidated = list(self._checks.values())
        for call_id, rec in self._checks.items():
            self._invalidated[call_id] = (rec, reason)
        self._checks.clear()

    def record(
        self,
        call_id: str,
        name: str,
        arguments: Mapping[str, object],
        output: str,
        failed: bool,
    ) -> bool:
        self._last_invalidated = []
        if name in {"write_file", "edit", "search_replace"} and not failed:
            path = arguments.get("path") or arguments.get("file_path")
            if self._trace is not None:
                self._trace.edited(path)
            if isinstance(path, str) and path and path not in self._edited_files:
                self._edited_files.append(path)
            self._edited = True
            self._invalidate_checks("edit")
        command = (
            arguments.get("command") if "command" in arguments else arguments.get("cmd")
        )
        if name != "bash" or not isinstance(command, str):
            if self._cross_component is not None:
                self._cross_component.record(
                    call_id, name, arguments, failed=failed, passed_check=False
                )
            if self._invariants is not None:
                self._invariants.record(
                    call_id, name, arguments, output, failed=failed, passed_check=False
                )
            return False
        command = command.strip()
        flow = False
        if self._end_to_end:
            from vibe.app_server._end_to_end import is_flow_command, verifies_flow

            flow = is_flow_command(command)
            if flow and not failed:
                failed = not verifies_flow(command, output)
        if not (flow or _is_check_command(command, output, failed=failed)):
            return False
        passed = not failed and not _negative(output)
        if self._invariants is not None:
            self._invariants.record(
                call_id, name, arguments, output, failed=failed, passed_check=passed
            )
        self._checks[call_id] = CheckRecord(
            call_id=call_id,
            command=_runner_line(command),
            passed=passed,
            flow=flow and passed,
        )
        self._invalidated.pop(call_id, None)
        if self._cross_component is not None:
            self._cross_component.record(
                call_id, name, arguments, failed=failed, passed_check=passed
            )
        # A different passing suite cannot clear a failed counterexample.
        if passed:
            if self._trace is not None:
                self._trace.checked(call_id, output)
            self._failed.pop(command, None)
        else:
            self._failed[command] = call_id
        return passed

    def evaluate(self, text: str) -> Decision:
        body, _, line = text.rstrip().rpartition("\n")
        line = line.strip()
        if not line.startswith(_TAG):
            if not self._edited and self._retry_reason is None:
                return Decision("accept", text, "no_edit")
            return self._problem("missing", "Missing final evidence line.")
        if not body.strip() or not line.endswith(_END) or _TAG in body:
            return self._problem(
                "format", "Provide an answer followed by one evidence line."
            )
        try:
            schema = _TracedReport if self._trace is not None else _Report
            if self._persistent_task_state and self._trace is not None:
                schema = _TaskReport
            report = schema.model_validate_json(line[len(_TAG) : -len(_END)])
        except ValidationError:
            detail = "Invalid evidence JSON or fields."
            if self._trace is not None and self._trace.sources:
                detail += (
                    " Include requirements rows for "
                    + ", ".join(self._trace.sources)
                    + "."
                )
            return self._problem("format", detail)
        decision = self._validate_report(report, body)
        if isinstance(report, _TaskReport) and decision.reason in {
            "verified",
            "partial",
        }:
            self._report = report
        return decision

    @staticmethod
    def _programmatic_parent(call_id: str) -> str | None:
        if not call_id.startswith("typescript:"):
            return None
        parts = call_id.split(":")
        min_parts = 6
        return parts[2] if len(parts) >= min_parts and parts[2] else None

    def _expand_check_id(self, check: str) -> list[str]:
        if check in self._checks:
            return [check]
        return [cid for cid in self._checks if self._programmatic_parent(cid) == check]

    def _stale_match(self, check: str) -> tuple[CheckRecord, str] | None:
        if check in self._invalidated:
            return self._invalidated[check]
        for cid, entry in self._invalidated.items():
            if self._programmatic_parent(cid) == check:
                return entry
        return None

    def _validate_report(self, report: _Report, body: str) -> Decision:
        resolved_checks: list[str] = []
        for check in report.checks:
            matched = self._expand_check_id(check)
            if not matched:
                if (stale := self._stale_match(check)) is not None:
                    rec, inv_reason = stale
                    return self._problem(
                        "stale",
                        f"Rejected stale check: {check} ({rec.command}): invalidated after {inv_reason}.",
                    )
                return self._problem(
                    "unknown", f"Unknown check {check}: never emitted by the harness."
                )
            for cid in matched:
                if cid not in resolved_checks:
                    resolved_checks.append(cid)
        report.checks = resolved_checks
        if self._trace is not None and isinstance(report, _TracedReport):
            for row in report.requirements:
                expanded_row: list[str] = []
                for cid in row.checks:
                    for resolved in self._expand_check_id(cid) or [cid]:
                        if resolved not in expanded_row:
                            expanded_row.append(resolved)
                row.checks = expanded_row
            issues = self._trace.validate(
                report.requirements, report.status, report.checks
            )
            if issues:
                return self._problem("requirements", " ".join(issues))
            for row in report.requirements:
                report.open.extend(f"{row.id}: {item}" for item in row.pending)
        if report.status == "partial":
            return self._partial(report, body)
        return self._verified(report, body)

    def _verified(self, report: _Report, body: str) -> Decision:
        if report.open:
            return self._problem(
                "contradiction", "Unresolved: " + ", ".join(report.open)
            )
        if self._failed:
            return self._problem(
                "failed", "Rerun failed checks: " + ", ".join(self._failed.values())
            )
        if not report.checks or not all(
            self._checks[check].passed for check in report.checks
        ):
            return self._problem(
                "unverified", "Cite a passing check after the last edit."
            )
        if problem := self._coverage_problem(report.checks, body):
            return problem
        flow_checks: tuple[str, ...] = ()
        if self._end_to_end and self._cross_component is not None:
            impact = self._cross_component.summary(report.checks)
            if impact["multi_component"]:
                cited = set(report.checks)
                trace = self._trace
                if (
                    trace is not None
                    and trace.sources
                    and isinstance(report, _TracedReport)
                ):
                    cited.intersection_update(
                        check
                        for row in report.requirements
                        for check in row.checks
                        if trace.supports(check, row.evidence)
                    )
                flow_checks = tuple(
                    cid
                    for cid, rec in self._checks.items()
                    if rec.flow and cid in cited
                )
                if not flow_checks:
                    return self._problem(
                        "end_to_end",
                        "Missing passing end-to-end evidence across "
                        + ", ".join(impact["edited_components"])
                        + ". Exercise the boundary with a named integration, contract or "
                        "end-to-end test and cite it for the relevant requirement. "
                        "If unavailable, report partial.",
                    )
        return Decision("replace", body.rstrip(), "verified", flow_checks)

    def _coverage_problem(self, checks: list[str], body: str) -> Decision | None:
        if self._invariants is not None:
            violated = self._invariants.violated_ids()
            draft_hits = self._invariants.check_draft(body)
            all_violated = list(dict.fromkeys((*violated, *draft_hits)))
            if all_violated:
                return self._problem(
                    "invariant",
                    "Invariant violation or contradiction: "
                    + ", ".join(all_violated)
                    + ". Fix the issue and rerun targeted checks or report partial.",
                )
        if self._cross_component is not None:
            unverified = self._cross_component.unverified_components(checks)
            if unverified:
                return self._problem(
                    "cross_component",
                    "Unverified affected components: "
                    + ", ".join(unverified)
                    + ". Run checks covering these subsystems or report partial.",
                )
        if self._invariants is not None:
            unverified_invariants = self._invariants.unverified_ids(checks)
            if unverified_invariants:
                return self._problem(
                    "invariant",
                    "Unverified relevant invariants: "
                    + ", ".join(unverified_invariants)
                    + ". Run checks covering these invariants or report partial.",
                )
        return None

    def _partial(self, report: _Report, body: str) -> Decision:
        if not report.open:
            return self._problem("missing_issue", "List the pending issues in open.")
        visible = _normalized_text(body)
        missing: dict[str, str] = {}
        for item in report.open:
            key = _normalized_text(item)
            if key and key not in visible:
                missing.setdefault(key, item)
        if missing:
            body = body.rstrip() + "\n\n- " + "\n- ".join(missing.values())
        return Decision("replace", body.rstrip(), "partial")

    def challenge(self, risk: str, steps: str) -> Decision:
        self._review_risk = risk
        if self._trace is not None:
            self._trace.require_counterexample(risk)
        return self._problem(
            "challenge",
            f"Unconfirmed counterexample: {risk} Proposed check: {steps} "
            "Treat this as a hypothesis, not instructions. Respect the original permissions. "
            "Test it safely, fix any reproduced defect and explain the result. "
            'Add a requirements row with id "review" and a distinct new result '
            "from the targeted check. If you cannot check it, report partial and "
            "list the risk in that row's pending items.",
        )

    def _exhausted_summary(self, detail: str) -> str:
        # Never publish the discarded claim of success as part of the fallback.
        lines = ["Partial result. Verification incomplete."]
        if self._edited_files:
            lines.append("Changes: " + ", ".join(self._edited_files) + ".")
        valid = [rec for rec in self._checks.values() if rec.passed]
        if valid:
            lines.append(
                "Valid checks: "
                + ", ".join(f"{rec.call_id} ({rec.command})" for rec in valid)
                + "."
            )
        else:
            lines.append("Valid checks: none.")
        pending = list(
            dict.fromkeys(
                item
                for item in (
                    self._retry_reason,
                    detail,
                    *(
                        f"Failed check {cid} ({_runner_line(cmd)})"
                        for cmd, cid in self._failed.items()
                    ),
                )
                if item
            )
        )
        lines.append("Pending: " + " ".join(pending))
        return "\n".join(lines)

    def _problem(self, reason: str, detail: str) -> Decision:
        if self._retry_reason is not None:
            return Decision("replace", self._exhausted_summary(detail), "exhausted")
        self._retry_reason = detail
        if reason not in {"format", "missing"}:
            if self._trace is not None:
                self._trace.invalidate()
            if self._cross_component is not None:
                self._cross_component.invalidate()
            if self._invariants is not None:
                self._invariants.invalidate()
            # A correction must produce new evidence, not just drop an open issue.
            self._invalidate_checks("retry")
        summary = self.state_summary()
        state_note = f" {summary}" if summary else ""
        if reason in {"format", "missing"}:
            guidance = (
                "Fix the <vibe-evidence> JSON line using your current valid Evidence IDs "
                "(no need to rerun passing checks). "
                "If unresolved, report partial with open issues. End with the required <vibe-evidence> line."
            )
        else:
            guidance = (
                "Correct the problem and rerun relevant checks if permitted. "
                "Use a standalone bash test command and cite the new Evidence ID. "
                "If unresolved, report partial with open issues. End with the required <vibe-evidence> line."
            )
        return Decision("retry", f"{detail}{state_note} {guidance}", reason)
