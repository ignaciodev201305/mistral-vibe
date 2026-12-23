from __future__ import annotations

from collections.abc import Mapping
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict

REQUIREMENTS_BINDING_ID = "builtin:requirement_sources"

_SUITE_TOTAL = re.compile(
    r"^=*[ \t]*(?:(?:test files|tests|suites|test suites)\s*:?\s*)?"
    r"\d+\s+passed\b|^test result: ok\. \d+ passed\b",
    re.IGNORECASE,
)
_ANSI_COLOR = re.compile(r"\x1b\[[0-9;]*m")


class RequirementResult(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)

    id: str
    files: list[str]
    checks: list[str]
    evidence: str
    pending: list[str]


class RequirementTrace:
    def __init__(self, sources: Mapping[str, str]) -> None:
        self.sources = dict(sources)
        self.files: set[str] = set()
        self._outputs: dict[str, set[int]] = {}
        self._prior_lines: set[int] = set()

    def require_counterexample(self, risk: str) -> None:
        self.sources["review"] = risk
        self._prior_lines = set().union(*self._outputs.values())

    def edited(self, path: object) -> None:
        if isinstance(path, str) and path:
            self.files.add(path)
        self.invalidate()

    def invalidate(self) -> None:
        self._outputs.clear()

    def checked(self, check: str, output: str) -> None:
        # Keep only turn-local fingerprints. A report must quote a complete line,
        # so two substrings of a suite total cannot stand in for two results.
        self._outputs[check] = {
            hash(line.strip()) for line in output.splitlines() if line.strip()
        }

    def supports(self, check: str, evidence: str) -> bool:
        return hash(evidence) in self._outputs.get(check, ())

    def validate(
        self,
        rows: list[RequirementResult],
        status: Literal["partial", "verified"],
        checks: list[str],
    ) -> list[str]:
        issues: list[str] = []
        listed = set(checks)
        seen: set[str] = set()
        quotes: set[str] = set()
        for row in rows:
            if row.id not in self.sources or row.id in seen:
                issues.append(f"Unknown or repeated requirement {row.id}.")
                continue
            seen.add(row.id)
            if not self.files.issuperset(row.files):
                issues.append(f"{row.id}: cite only files edited this turn.")
            if row.pending:
                if status == "verified" or not all(row.pending):
                    issues.append(
                        f"{row.id}: unresolved work must be reported as partial."
                    )
                if not row.checks and not row.evidence:
                    continue
            elif not row.files:
                issues.append(f"{row.id}: missing implementation.")
            if (
                not row.checks
                or not listed.issuperset(row.checks)
                or not self._outputs.keys() >= set(row.checks)
            ):
                issues.append(f"{row.id}: cite only listed passing checks.")
            elif not row.evidence or not any(
                self.supports(check, row.evidence) for check in row.checks
            ):
                issues.append(f"{row.id}: quote a line from a current passing check.")
            elif re.search(
                r"^(?:running \d+ tests?\b|collected \d+ items?\b)|\b(?:SKIPPED|IGNORED|XFAIL|XFAILED|TODO)\b",
                _ANSI_COLOR.sub("", row.evidence),
                re.I,
            ):
                issues.append(f"{row.id}: cite an executed result.")
            elif row.id.startswith("P") and _SUITE_TOTAL.match(
                _ANSI_COLOR.sub("", row.evidence)
            ):
                issues.append(
                    f"{row.id}: quote a named plan result instead of a suite total."
                )
            elif row.id == "review" and hash(row.evidence) in self._prior_lines:
                issues.append(
                    "The review needs a new result specific to the counterexample."
                )
            elif row.evidence in quotes:
                issues.append(f"{row.id}: supply a distinct result for this criterion.")
            quotes.add(row.evidence)
        issues.extend(
            (
                f"Missing plan criterion {key}."
                if key.startswith("P")
                else f"Missing {key}: {text}"
            )
            for key, text in self.sources.items()
            if key not in seen
        )
        return issues
