"""Assemble a bounded, prose-free packet for an independent adversarial review."""

from __future__ import annotations

from collections.abc import Mapping
import json
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vibe.app_server._cross_component import CrossComponentTracker
    from vibe.app_server._invariants import InvariantTracker

# Runtime meta annotation keys. They mirror `_unified_tool_projection`, whose
# tests pin the names; a rename there must be mirrored here.
_WRITE_FILE_ANNOTATION_KEY = "mistralai.vibe.sdk.write_file"
_SEARCH_REPLACE_ANNOTATION_KEY = "mistralai.vibe.sdk.search_replace"
_FILE_PREVIOUS_CONTENT_KEY = "mistralai.vibe.harness.file_previous_content"
_FILE_DIFF_PREVIEW_BLOCKS_KEY = "mistralai.vibe.harness.file_diff_preview_blocks"
_PREVIEW_TRUNCATED_WARNING = (
    "edit preview truncated because the diff exceeds preview limits"
)

_MAX_REQUEST_CHARS = 4_000
_MAX_TEXT_CHARS = 2_000
_MAX_PATH_CHARS = 500
_MAX_LINE_CHARS = 500
_MAX_BLOCK_LINES = 12
_MAX_BLOCKS = 4
_MAX_CHANGES = 32
_MAX_CHECKS = 16
_MAX_OMISSIONS = 24
_MAX_PREVIEW_CHARS = 8000


def _mapping(value: object) -> Mapping[str, object] | None:
    return value if isinstance(value, Mapping) else None


def _text(value: object, limit: int) -> tuple[str | None, bool]:
    """Bound a string at record time so oversized payloads are never retained."""
    if not isinstance(value, str):
        return None, False
    if len(value) <= limit:
        return value, False
    return value[:limit], True


def _head_tail(text: str, limit: int) -> tuple[str, bool]:
    if len(text) <= limit:
        return text, False
    half = limit // 2
    return f"{text[:half]}…{text[-half:]}", True


def _previous_content(meta: Mapping[str, object] | None) -> str | None:
    if meta is None:
        return None
    for key in (_WRITE_FILE_ANNOTATION_KEY, _SEARCH_REPLACE_ANNOTATION_KEY):
        annotation = _mapping(meta.get(key))
        if annotation is not None and isinstance(
            previous := annotation.get("previous_content"), str
        ):
            return previous
    flat = meta.get(_FILE_PREVIOUS_CONTENT_KEY)
    return flat if isinstance(flat, str) else None


def _raw_blocks(meta: Mapping[str, object] | None) -> list[object]:
    if meta is None:
        return []
    annotation = _mapping(meta.get(_SEARCH_REPLACE_ANNOTATION_KEY))
    if annotation is not None and isinstance(blocks := annotation.get("blocks"), list):
        return blocks
    flat = meta.get(_FILE_DIFF_PREVIEW_BLOCKS_KEY)
    return flat if isinstance(flat, list) else []


def _bounded_lines(value: object) -> list[str]:
    if not isinstance(value, list):
        return []
    lines: list[str] = []
    for item in value[:_MAX_BLOCK_LINES]:
        text, _ = _text(item, _MAX_LINE_CHARS)
        if text is not None:
            lines.append(text)
    return lines


def _int_field(block: Mapping[str, object], key: str) -> int | None:
    value = block.get(key)
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def check_output(data: object) -> str:
    if isinstance(data, str):
        return data
    mapping = _mapping(data)
    if mapping is None:
        return ""
    output = mapping.get("stdout") or mapping.get("output") or mapping.get("error")
    text = output if isinstance(output, str) else ""
    stderr = mapping.get("stderr")
    if isinstance(stderr, str) and stderr and stderr != text:
        text = f"{text}\n{stderr}" if text else stderr
    return text


class ReviewPacket:
    """Collect successful tool results into a bounded review JSON payload.

    Only the original request, criteria from a referenced plan, the file changes implied by edit tool calls
    and runtime meta annotations, and validated passing bash checks are
    kept. Assistant prose is never accepted, and nothing is read from disk.
    """

    def __init__(
        self,
        prompt: str,
        *,
        cross_component: bool = False,
        invariant_driven: bool = False,
        cwd: str | Path | None = None,
    ) -> None:
        raw_prompt = prompt if isinstance(prompt, str) else ""
        self._request, self._request_truncated = _head_tail(
            raw_prompt, _MAX_REQUEST_CHARS
        )
        self._changes: list[dict[str, object]] = []
        self._checks: list[dict[str, object]] = []
        self._criteria: dict[str, str] = {}
        self._omitted: list[str] = []
        self._cross_component: CrossComponentTracker | None = None
        if cross_component:
            from vibe.app_server._cross_component import CrossComponentTracker

            self._cross_component = CrossComponentTracker(cwd=cwd)
        self._invariants: InvariantTracker | None = None
        if invariant_driven:
            from vibe.app_server._invariants import InvariantTracker

            self._invariants = InvariantTracker(raw_prompt, cwd=cwd)
        if self._request_truncated:
            self._omitted.append(
                f"request truncated to {_MAX_REQUEST_CHARS} characters"
            )

    @property
    def has_changes(self) -> bool:
        return bool(self._changes)

    def invalidate_checks(self) -> None:
        self._checks.clear()
        if self._cross_component is not None:
            self._cross_component.invalidate()
        if self._invariants is not None:
            self._invariants.invalidate()

    def add_plan(self, criteria: Mapping[str, str]) -> None:
        remaining = _MAX_REQUEST_CHARS
        for key, item in criteria.items():
            remaining -= len(item) + len(key)
            if remaining < 0:
                self._omit("Plan criteria omitted to fit review budget")
                break
            self._criteria[key] = item

    def record(
        self,
        call_id: str,
        name: str,
        arguments: Mapping[str, object],
        data: object,
        meta: object,
        passed_check: bool,
    ) -> None:
        tool = name.removeprefix("file_system.") if isinstance(name, str) else ""
        if self._cross_component is not None:
            self._cross_component.record(
                call_id, tool, arguments, failed=False, passed_check=passed_check
            )
        if self._invariants is not None:
            self._invariants.record(
                call_id,
                tool,
                arguments,
                check_output(data) if tool == "bash" else "",
                failed=False,
                passed_check=passed_check,
            )
        if tool in {"write_file", "edit", "search_replace"}:
            self._checks.clear()
            if len(self._changes) >= _MAX_CHANGES:
                self._changes.pop(0)
                self._omit("Older change omitted to retain the latest edits")
        match tool:
            case "write_file":
                self._record_write(call_id, arguments, data, _mapping(meta))
            case "edit" | "search_replace":
                self._record_edit(tool, call_id, arguments, data, _mapping(meta))
            case "bash" if passed_check:
                self._record_check(call_id, arguments, data)
            case _:
                return

    def render(
        self,
        *,
        flow_checks: tuple[str, ...] = (),
        prose_coverage: str | None = None,
        partial: bool = False,
        coverage: Mapping[str, object] | None = None,
    ) -> str:
        omissions = list(self._omitted)

        def recent(
            entries: list[dict[str, object]], budget: int
        ) -> list[dict[str, object]]:
            kept = []
            for entry in reversed(entries):
                size = len(json.dumps(entry, ensure_ascii=False))
                if size > budget:
                    if "Entries omitted to fit review budget" not in omissions:
                        omissions.append("Entries omitted to fit review budget")
                    continue
                kept.append(entry)
                budget -= size
            return kept[::-1]

        payload: dict[str, object] = {
            "request": self._request,
            "request_truncated": self._request_truncated,
            "changes": recent(self._changes, 32000),
            "checks": recent(self._checks, 12000),
            "omitted": omissions,
        }
        if partial:
            payload["status"] = "partial"
        if self._criteria:
            payload["plan_criteria"] = self._criteria
        if self._cross_component is not None:
            payload["cross_component"] = self._cross_component.summary()
        if prose_coverage is not None:
            payload["public_prose_audit"] = prose_coverage[:400]
        if flow_checks:
            payload["flow_checks"] = [
                self._call_id(cid) for cid in flow_checks[:_MAX_CHECKS]
            ]
        if self._invariants is not None:
            payload["invariants"] = self._invariants.summary()
        if coverage:
            for key in ("invariants", "cross_component"):
                if key in coverage:
                    payload[key] = coverage[key]
        return json.dumps(payload, ensure_ascii=False)

    def _omit(self, message: str) -> None:
        if message[:200] not in self._omitted and len(self._omitted) < _MAX_OMISSIONS:
            self._omitted.append(message[:200])

    def _call_id(self, call_id: str) -> str:
        text, _ = _text(call_id, _MAX_PATH_CHARS)
        return text or ""

    def _path(self, *candidates: object) -> tuple[str | None, bool]:
        for candidate in candidates:
            text, truncated = _text(candidate, _MAX_PATH_CHARS)
            if text is not None:
                return text, truncated
        return None, False

    def _previous(self, label: str, meta: Mapping[str, object] | None) -> str | None:
        raw = _previous_content(meta)
        if raw is None:
            self._omit(f"previous content not provided by runtime for {label}")
            return None
        text, truncated = _text(raw, _MAX_TEXT_CHARS)
        if truncated:
            self._omit(f"previous content truncated for {label}")
        return text

    def _record_write(
        self,
        call_id: str,
        arguments: Mapping[str, object],
        data: object,
        meta: Mapping[str, object] | None,
    ) -> None:
        structured = _mapping(data)
        path, _ = self._path(
            arguments.get("path"),
            structured.get("path") if structured is not None else None,
        )
        content, truncated = _text(arguments.get("content"), _MAX_TEXT_CHARS)
        change: dict[str, object] = {
            "call_id": self._call_id(call_id),
            "tool": "write_file",
        }
        if path is not None:
            change["path"] = path
        if content is not None:
            change["content"] = content
        if truncated:
            change["truncated"] = True
            self._omit(f"written content truncated for {path or call_id}")
        previous = self._previous(path or call_id, meta)
        if previous is not None:
            change["previous_content"] = previous
        existed = structured.get("file_existed") if structured is not None else None
        if isinstance(existed, bool):
            change["file_existed"] = existed
        self._changes.append(change)

    def _record_edit(
        self,
        tool: str,
        call_id: str,
        arguments: Mapping[str, object],
        data: object,
        meta: Mapping[str, object] | None,
    ) -> None:
        structured = _mapping(data)
        path, _ = self._path(
            arguments.get("file_path"),
            arguments.get("path"),
            structured.get("file") if structured is not None else None,
        )
        label = path or call_id
        change: dict[str, object] = {"call_id": self._call_id(call_id), "tool": tool}
        if path is not None:
            change["path"] = path
        truncated = False
        for field in ("old_string", "new_string"):
            text, cut = _text(arguments.get(field), _MAX_TEXT_CHARS)
            truncated = truncated or cut
            if text is not None:
                change[field] = text
        if isinstance(arguments.get("replace_all"), bool):
            change["replace_all"] = arguments["replace_all"]
        warnings = self._warnings(structured, label)
        if warnings:
            change["warnings"] = warnings
        previous = self._previous(label, meta)
        if previous is not None:
            change["previous_content"] = previous
        blocks = self._blocks(label, meta)
        if blocks:
            if len(json.dumps(blocks, ensure_ascii=False)) <= _MAX_PREVIEW_CHARS:
                change["blocks"] = blocks
            else:
                self._omit("Oversized diff preview omitted; edit arguments retained")
        if truncated:
            change["truncated"] = True
            self._omit(f"edit strings truncated for {label}")
        self._changes.append(change)

    def _warnings(
        self, structured: Mapping[str, object] | None, label: str
    ) -> list[str]:
        raw = structured.get("warnings") if structured is not None else None
        if not isinstance(raw, list):
            return []
        warnings: list[str] = []
        for item in raw[:_MAX_BLOCKS]:
            text, _ = _text(item, _MAX_PATH_CHARS)
            if text is not None:
                warnings.append(text)
        if _PREVIEW_TRUNCATED_WARNING in warnings:
            self._omit(f"runtime preview truncated for {label}; blocks may be partial")
        return warnings

    def _blocks(
        self, label: str, meta: Mapping[str, object] | None
    ) -> list[dict[str, object]]:
        raw = _raw_blocks(meta)
        if len(raw) > _MAX_BLOCKS:
            self._omit(
                f"diff preview blocks truncated for {label} "
                f"to {_MAX_BLOCKS} of {len(raw)}"
            )
        blocks: list[dict[str, object]] = []
        for item in raw[:_MAX_BLOCKS]:
            block = _mapping(item)
            if block is None:
                continue
            normalized: dict[str, object] = {
                "old_lines": _bounded_lines(block.get("old_lines")),
                "new_lines": _bounded_lines(block.get("new_lines")),
            }
            for key in ("old_start_line", "new_start_line"):
                if (line := _int_field(block, key)) is not None:
                    normalized[key] = line
            blocks.append(normalized)
        return blocks

    def _record_check(
        self, call_id: str, arguments: Mapping[str, object], data: object
    ) -> None:
        if len(self._checks) >= _MAX_CHECKS:
            self._checks.pop(0)
            self._omit("Older check omitted to retain the latest results")
        command, _ = _text(arguments.get("command"), _MAX_TEXT_CHARS)
        output, truncated = _text(check_output(data), _MAX_TEXT_CHARS)
        check: dict[str, object] = {"call_id": self._call_id(call_id)}
        if command is not None:
            check["command"] = command
        check["output"] = output or ""
        if truncated:
            check["truncated"] = True
            self._omit(f"check output truncated for {call_id}")
        structured = _mapping(data)
        if structured is not None:
            returncode = _int_field(structured, "returncode")
            if returncode is not None:
                check["returncode"] = returncode
        self._checks.append(check)
