"""One interpretation of a shell result, shared across turn-local policies."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import PurePosixPath

from vibe.app_server._check_command import check_directory, normalize_check_tokens
from vibe.app_server._test_results import TestResults, parse_test_results


class CheckKind(StrEnum):
    TEST = "test"
    SCRIPT = "script"
    STATIC = "static"
    BUILD = "build"


def check_kind(tokens: list[str]) -> CheckKind:
    match tokens:
        case ["python" | "python3", "-m", "build", *_]:
            return CheckKind.BUILD
        case ["python" | "python3", path, *_] if path.endswith(".py"):
            return CheckKind.SCRIPT
        case ["cargo", "check" | "clippy", *_] | [
            "tsc" | "ruff" | "pyright" | "mypy",
            *_,
        ]:
            return CheckKind.STATIC
        case ["npm" | "pnpm" | "yarn" | "bun" | "make", *args]:
            script = next((a for a in args if a != "run"), "")
            if script.startswith("build"):
                return CheckKind.BUILD
            if script.startswith(("lint", "typecheck", "check")):
                return CheckKind.STATIC
    return CheckKind.TEST


@dataclass(frozen=True)
class CheckObservation:
    tokens: tuple[str, ...]
    directory: str | None
    kind: CheckKind
    results: TestResults

    @classmethod
    def from_output(cls, command: str, output: str) -> CheckObservation | None:
        tokens = normalize_check_tokens(command)
        if not tokens:
            return None
        kind = check_kind(tokens)
        results = parse_test_results(output if kind == CheckKind.TEST else "")
        return cls(tuple(tokens), check_directory(command), kind, results)

    @property
    def runner(self) -> str:
        return PurePosixPath(self.tokens[0]).name

    @property
    def behavioral(self) -> bool:
        return self.kind == CheckKind.SCRIPT or (
            self.kind == CheckKind.TEST
            and self.results.ran
            and not self.results.failed
            and not self.results.empty
        )
