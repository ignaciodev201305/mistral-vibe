from __future__ import annotations

import json
import os
from pathlib import Path
import re
import stat
from typing import Any, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from vibe.observability.logging import logger
from vibe.utils.io import atomic_write_bytes
from vibe.utils.platform import is_windows

TASK_STATE_FILENAME: Final = "task-state.json"
TASK_STATE_VERSION: Final = 1

MAX_SESSION_ID_CHARS: Final = 256
MAX_CWD_CHARS: Final = 4096
MAX_TURN_ID_CHARS: Final = 256
MAX_LIST_ITEMS: Final = 16
MAX_ITEM_CHARS: Final = 240
MAX_RENDER_CHARS: Final = 4000
MAX_FILE_BYTES: Final = 32_768

_PRIVATE_FILE_MODE: Final = 0o600
_ELLIPSIS: Final = "..."
_REDACTED: Final = "[REDACTED]"

_ANSI_ESCAPE_RE: Final = re.compile(
    r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)|[@-Z\\-_])"
)
_WHITESPACE_CTRL_RE: Final = re.compile(r"[\t\n\r\x0b\x0c]+")
_CONTROL_AND_BIDI_RE: Final = re.compile(
    r"[\x00-\x1f\x7f-\x9f\u200e\u200f\u202a-\u202e\u2066-\u2069]"
)
_MULTI_SPACE_RE: Final = re.compile(r" {2,}")

_SECRET_PATTERNS: Final[tuple[tuple[re.Pattern[str], str], ...]] = (
    (re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*"), _REDACTED),
    (
        re.compile(r"(?i)\b(authorization\s*[:=]\s*(?:bearer|basic|token)\s+)\S+"),
        rf"\1{_REDACTED}",
    ),
    (re.compile(r"(?i)\b(bearer\s+)[A-Za-z0-9\-._~+/]{12,}=*"), rf"\1{_REDACTED}"),
    (
        re.compile(r"(?i)([a-z][a-z0-9+.-]*://)([^/\s:@]+):([^/\s@]+)@"),
        rf"\1{_REDACTED}@",
    ),
    (
        re.compile(
            r"\b(?:sk|pk|rk)-(?:proj-|ant-api\d+-|live-|test-)?[A-Za-z0-9_-]{16,}\b"
        ),
        _REDACTED,
    ),
    (re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"), _REDACTED),
    (re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"), _REDACTED),
    (re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"), _REDACTED),
    (re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"), _REDACTED),
    (re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{10,}\b"), _REDACTED),
    (re.compile(r"\b(?:hf_[A-Za-z0-9]{20,}|glpat-[A-Za-z0-9_-]{20,})\b"), _REDACTED),
    (
        re.compile(
            r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"
        ),
        _REDACTED,
    ),
    (
        re.compile(
            r"(?i)(\b[a-z0-9_.-]*(?:api[_-]?key|access[_-]?token|refresh[_-]?token|"
            r"auth[_-]?token|secret[_-]?key|client[_-]?secret|private[_-]?key|"
            r"password|passwd|pwd|secret|token)\s*[:=]\s*)"
            r"(?:\"[^\"]+\"|'[^']+'|[^\s,;]{6,})"
        ),
        rf"\1{_REDACTED}",
    ),
)

_RENDER_TRIM_ORDER: Final[tuple[str, ...]] = (
    "files",
    "checks",
    "decisions",
    "risks",
    "requirements",
    "pending",
)

type TaskStatus = Literal[
    "in_progress", "retry", "partial", "verified", "failed", "blocked", "unverified"
]


def _sanitize_text(text: str) -> str:
    cleaned = _ANSI_ESCAPE_RE.sub("", text)
    cleaned = _WHITESPACE_CTRL_RE.sub(" ", cleaned)
    cleaned = _CONTROL_AND_BIDI_RE.sub("", cleaned)
    return _MULTI_SPACE_RE.sub(" ", cleaned).strip()


def _redact_secrets(text: str) -> str:
    redacted = text
    for pattern, replacement in _SECRET_PATTERNS:
        redacted = pattern.sub(replacement, redacted)
    return redacted


def _truncate(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    if max_chars <= len(_ELLIPSIS):
        return text[:max_chars]
    return f"{text[: max_chars - len(_ELLIPSIS)].rstrip()}{_ELLIPSIS}"


def _clean_item(text: str, max_chars: int) -> str:
    return _truncate(_redact_secrets(_sanitize_text(text)), max_chars)


def _normalize_identity(value: str, max_chars: int) -> str | None:
    if not value.strip() or len(value) > max_chars:
        return None
    return value


def _normalize_cwd(value: str) -> str | None:
    # Spaces inside a directory name are significant for workspace isolation.
    if not value.strip() or len(value) > MAX_CWD_CHARS:
        return None
    return str(Path(value))


def _dumps_compact(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


class TaskState(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, validate_assignment=True)

    version: Literal[1] = TASK_STATE_VERSION
    session_id: str
    cwd: str
    turn_id: str
    status: TaskStatus
    requirements: list[str] = Field(default_factory=list)
    decisions: list[str] = Field(default_factory=list)
    risks: list[str] = Field(default_factory=list)
    files: list[str] = Field(default_factory=list)
    checks: list[str] = Field(default_factory=list)
    pending: list[str] = Field(default_factory=list)

    @field_validator("session_id")
    @classmethod
    def _validate_session_id(cls, value: str) -> str:
        normalized = _normalize_identity(value, MAX_SESSION_ID_CHARS)
        if normalized is None:
            raise ValueError("session_id must be a non-empty bounded string")
        return normalized

    @field_validator("cwd")
    @classmethod
    def _validate_cwd(cls, value: str) -> str:
        normalized = _normalize_cwd(value)
        if normalized is None:
            raise ValueError("cwd must be a non-empty bounded path string")
        return normalized

    @field_validator("turn_id")
    @classmethod
    def _validate_turn_id(cls, value: str) -> str:
        return _clean_item(value, MAX_TURN_ID_CHARS)

    @field_validator("requirements", "decisions", "risks", "files", "checks", "pending")
    @classmethod
    def _validate_items(cls, values: list[str]) -> list[str]:
        result: list[str] = []
        seen: set[str] = set()
        for raw in values:
            item = _clean_item(raw, MAX_ITEM_CHARS)
            if not item or item in seen:
                continue
            seen.add(item)
            result.append(item)
            if len(result) >= MAX_LIST_ITEMS:
                break
        return result

    def render(self) -> str:
        """Compact bounded JSON for the model, excluding ``cwd`` and ``session_id``."""
        payload: dict[str, Any] = {
            "version": self.version,
            "turn_id": _clean_item(self.turn_id, MAX_TURN_ID_CHARS),
            "status": self.status,
            "requirements": self._validate_items(self.requirements),
            "decisions": self._validate_items(self.decisions),
            "risks": self._validate_items(self.risks),
            "files": self._validate_items(self.files),
            "checks": self._validate_items(self.checks),
            "pending": self._validate_items(self.pending),
        }
        rendered = _dumps_compact(payload)
        while len(rendered) > MAX_RENDER_CHARS:
            non_empty = [key for key in _RENDER_TRIM_ORDER if payload[key]]
            if not non_empty:
                break
            target = max(non_empty, key=lambda key: len(payload[key]))
            payload[target].pop()
            rendered = _dumps_compact(payload)
        return rendered


def _is_real_directory(path: Path) -> bool:
    try:
        st = os.lstat(path)
    except OSError:
        return False
    return stat.S_ISDIR(st.st_mode)


def _is_unsafe_target(path: Path) -> bool:
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return False
    except OSError:
        return True
    return not stat.S_ISREG(st.st_mode)


def _read_bounded_regular_file(path: Path, max_bytes: int) -> bytes | None:
    try:
        lstat_res = os.lstat(path)
    except OSError:
        return None
    if not stat.S_ISREG(lstat_res.st_mode) or lstat_res.st_size > max_bytes:
        return None
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    try:
        fd = os.open(path, flags)
    except OSError:
        return None
    try:
        fstat_res = os.fstat(fd)
        if not stat.S_ISREG(fstat_res.st_mode) or fstat_res.st_size > max_bytes:
            return None
        chunks: list[bytes] = []
        remaining = max_bytes + 1
        while remaining > 0:
            chunk = os.read(fd, remaining)
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
    except OSError:
        return None
    finally:
        os.close(fd)
    data = b"".join(chunks)
    return None if len(data) > max_bytes else data


def save_task_state(root: Path, state: TaskState) -> None:
    if not _is_real_directory(root):
        return
    path = root / TASK_STATE_FILENAME
    if _is_unsafe_target(path):
        return
    try:
        validated = TaskState.model_validate(state.model_dump())
        data = validated.model_dump_json().encode("utf-8")
        # A long Unicode snapshot must not leave an older task on disk.
        while len(data) > MAX_FILE_BYTES:
            groups = [getattr(validated, key) for key in _RENDER_TRIM_ORDER]
            largest = max(groups, key=len)
            if not largest:
                return
            largest.pop()
            data = validated.model_dump_json().encode("utf-8")
        mode = None if is_windows() else _PRIVATE_FILE_MODE
        atomic_write_bytes(path, data, mode=mode)
    except (OSError, ValidationError) as exc:
        logger.warning("Failed to save task state: %s", type(exc).__name__)


def load_task_state(root: Path, session_id: str, cwd: str) -> TaskState | None:
    expected_session_id = _normalize_identity(session_id, MAX_SESSION_ID_CHARS)
    expected_cwd = _normalize_cwd(cwd)
    if expected_session_id is None or expected_cwd is None:
        return None
    if not _is_real_directory(root):
        return None
    raw = _read_bounded_regular_file(root / TASK_STATE_FILENAME, MAX_FILE_BYTES)
    if raw is None:
        return None
    try:
        state = TaskState.model_validate_json(raw)
    except ValidationError as exc:
        logger.debug("Ignoring invalid task state: %s", type(exc).__name__)
        return None
    if state.session_id != expected_session_id or state.cwd != expected_cwd:
        return None
    return state


__all__ = [
    "MAX_CWD_CHARS",
    "MAX_FILE_BYTES",
    "MAX_ITEM_CHARS",
    "MAX_LIST_ITEMS",
    "MAX_RENDER_CHARS",
    "MAX_SESSION_ID_CHARS",
    "MAX_TURN_ID_CHARS",
    "TASK_STATE_FILENAME",
    "TASK_STATE_VERSION",
    "TaskState",
    "TaskStatus",
    "load_task_state",
    "save_task_state",
]
