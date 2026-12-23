"""Recognize standalone shell commands that can serve as check evidence."""

from __future__ import annotations

from pathlib import Path
import re
import shlex

__all__ = [
    "check_directory",
    "is_check_command",
    "normalize_check_tokens",
    "unrecognized_check_hint",
]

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
    "-dry-run",
    "--list",
    "-list",
    "--list-tests",
    "-list-tests",
    "--no-run",
    "-no-run",
})
_TRAILING_STDERR_REDIRECT_RE = re.compile(r"[ \t]+2>&1$")
_SHELL_SEGMENT_SEPARATOR_RE = re.compile(r"&&|\|\||[|;&<>]|\r?\n")
_UNRECOGNIZED_CHECK_HINT = (
    "Use a single validation command on its own, without pipes, chaining, "
    "or masking, so it can be recorded as evidence."
)
_UV_RUN_FLAGS = frozenset({"--no-sync", "--frozen"})
_NPX_RUN_FLAGS = frozenset({"--yes"})
_GO_NON_CHECK_FLAGS = frozenset({"list", "dry-run", "n"})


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


def _strip_trailing_stderr_redirect(segment: str) -> str:
    """Remove one harmless trailing ``2>&1`` (stderr merged into stdout)."""
    return _TRAILING_STDERR_REDIRECT_RE.sub("", segment.rstrip(), count=1)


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

    runner = _strip_trailing_stderr_redirect(lines[-1])
    if any(char in runner for char in "&<>#()\\"):
        return None
    return _PATH_REFERENCE.sub(reference, runner)


def _option_name(token: str) -> str:
    return token.split("=", 1)[0]


def _has_rejected_check_flags(tokens: list[str]) -> bool:
    return any(_option_name(token) in _REJECTED_CHECK_FLAGS for token in tokens)


def _go_has_non_check_flags(tokens: list[str]) -> bool:
    match tokens:
        case ["go", "test", *args]:
            for token in args:
                if token == "--":
                    break
                if not token.startswith("-"):
                    continue
                name = token.lstrip("-").split("=", 1)[0]
                if name in _GO_NON_CHECK_FLAGS:
                    return True
            return False
        case _:
            return False


def _has_non_check_flags(tokens: list[str]) -> bool:
    return _has_rejected_check_flags(tokens) or _go_has_non_check_flags(tokens)


def normalize_check_tokens(command: str) -> list[str] | None:
    """Return normalized executable tokens for a direct or cd-prefixed check command.

    Rejects shell pipelines, failure masking (`|| true`), subshells, and command lists.
    Allows leading `cd <dir> &&` / `export K=V &&` setup segments, inline `K=V` env
    assignments, wrapper prefixes (`uv run`, `npx`, `pnpm exec`, etc.), path-qualified
    executables (`.venv/bin/python`, `./node_modules/.bin/vitest`), and one harmless
    trailing `2>&1` on the single runner (also after a `cd ... &&` prefix). Any other
    redirection (for example to a file or `/dev/null`) is rejected.
    """
    stripped = command.strip()
    if "\n" in stripped:
        stripped = _script_runner(stripped) or ""
    if not stripped or any(ch in stripped for ch in _HARD_SHELL_META):
        return None
    segments = [part.strip() for part in stripped.split("&&")]
    last = _strip_trailing_stderr_redirect(segments[-1])
    if (
        any(not part or any(c in part for c in "&<>#") for part in segments[:-1])
        or not all(_is_safe_setup_segment(part) for part in segments[:-1])
        or not last
        or any(ch in last for ch in "&<>#")
    ):
        return None
    try:
        tokens = shlex.split(last)
    except ValueError:
        return None
    while tokens and _ENV_ASSIGN_RE.match(tokens[0]):
        tokens = tokens[1:]
    if not tokens or _has_rejected_check_flags(tokens):
        return None
    tokens = _unwrap_runner_prefix(tokens)
    if not tokens or _has_non_check_flags(tokens):
        return None
    head = Path(tokens[0]).name
    return [head, *tokens[1:]] if head != tokens[0] else tokens


def _unwrap_runner_prefix(tokens: list[str]) -> list[str]:
    while tokens:
        head = Path(tokens[0]).name
        rest = tokens[1:]
        if head in {"uv", "poetry"} and rest and rest[0] == "run":
            rest = rest[1:]
            if head == "uv":
                while rest and rest[0] in _UV_RUN_FLAGS:
                    rest = rest[1:]
            tokens = rest[1:] if rest and rest[0] == "--" else rest
            continue
        if head in {"npx", "pnpx", "bunx"}:
            if head == "npx":
                while rest and rest[0] in _NPX_RUN_FLAGS:
                    rest = rest[1:]
            tokens = rest[1:] if rest and rest[0] == "--" else rest
            continue
        if head in {"npm", "pnpm", "yarn"} and rest and rest[0] == "exec":
            tokens = rest[2:] if len(rest) > 1 and rest[1] == "--" else rest[1:]
            continue
        break
    return tokens


# TypeScript accepts case-insensitive long options, including with a single dash.
_TSC_NON_CHECK_FLAGS = frozenset({
    "help",
    "h",
    "?",
    "version",
    "v",
    "all",
    "init",
    "showconfig",
    "listfilesonly",
    "nocheck",
    "watch",
    "w",
    "dry",
    "clean",
})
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


def _tokens_match_check(tokens: list[str]) -> bool:
    """Whether normalized tokens have a recognized check shape, output aside."""
    if _has_non_check_flags(tokens):
        return False
    match tokens:
        case ["python" | "python3", "-m", "build", *_]:
            matched = True
        case [head, *_] if head in _DIRECT_RUNNERS:
            matched = True
        case ["tsc", *args] if "--noEmit" in args:
            following = args[args.index("--noEmit") + 1 :]
            matched = (
                not (following and following[0].lower() == "false")
                and sum(arg.lower() == "--noemit" for arg in args) == 1
                and not any(
                    arg.lower().lstrip("-") in _TSC_NON_CHECK_FLAGS
                    for arg in args
                    if arg.startswith("-")
                )
            )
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


def is_check_command(command: str, output: str, *, failed: bool) -> bool:
    """Return whether a command is a recognized check with usable evidence semantics."""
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
        case _:
            return _tokens_match_check(tokens)


def _segment_check_tokens(segment: str) -> list[str] | None:
    """Tokens of one shell segment if it could be a single check on its own."""
    segment = segment.strip().strip("()")
    if not segment:
        return None
    try:
        tokens = shlex.split(segment)
    except ValueError:
        tokens = segment.split()
    tokens = [token.strip("()") for token in tokens]
    tokens = [token for token in tokens if token]
    while tokens and _ENV_ASSIGN_RE.match(tokens[0]):
        tokens = tokens[1:]
    if not tokens or _has_rejected_check_flags(tokens):
        return None
    tokens = _unwrap_runner_prefix(tokens)
    if not tokens or _has_non_check_flags(tokens):
        return None
    head = Path(tokens[0]).name
    return [head, *tokens[1:]] if head != tokens[0] else tokens


def unrecognized_check_hint(command: str) -> str | None:
    """Hint for a rejected check attempt, or None when no hint applies.

    Returns a fixed generic hint (never the command itself) only when the
    command contains a would-be run of a recognized check but is not itself
    accepted as one -- for example a check piped to ``tail``, chained after
    another runner, or with its failure masked. Recognized checks, non-check
    commands, and non-running variants (help, version, collection only)
    return None.
    """
    if not command.strip():
        return None
    tokens = normalize_check_tokens(command)
    if tokens is not None and _tokens_match_check(tokens):
        return None
    for segment in _SHELL_SEGMENT_SEPARATOR_RE.split(command):
        segment_tokens = _segment_check_tokens(segment)
        if segment_tokens is not None and _tokens_match_check(segment_tokens):
            return _UNRECOGNIZED_CHECK_HINT
    return None


def check_directory(command: str) -> str | None:
    """Return one literal safe ``cd`` setup target, or None when unavailable."""
    if normalize_check_tokens(command) is None:
        return None
    segments = [part.strip() for part in command.strip().split("&&")]
    directory: str | None = None
    for segment in segments[:-1]:
        try:
            tokens = shlex.split(segment)
        except ValueError:
            return None
        match tokens:
            case ["cd", target]:
                if directory is not None:
                    return None
                directory = target
            case _:
                continue
    return directory
