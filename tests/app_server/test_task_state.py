from __future__ import annotations

import asyncio
import errno
import json
import logging
import os
from pathlib import Path
import stat
from typing import Any

from pydantic import ValidationError
import pytest

import vibe.app_server._task_state as task_state_mod
from vibe.app_server._task_state import (
    MAX_FILE_BYTES,
    MAX_ITEM_CHARS,
    MAX_LIST_ITEMS,
    MAX_RENDER_CHARS,
    MAX_TURN_ID_CHARS,
    TASK_STATE_FILENAME,
    TASK_STATE_VERSION,
    TaskState,
    load_task_state,
    save_task_state,
)


def _sample_state(**overrides: Any) -> TaskState:
    data: dict[str, Any] = {
        "session_id": "sess-123",
        "cwd": "/workspace/project",
        "turn_id": "turn-1",
        "status": "in_progress",
        "requirements": ["Preserve completion verification guarantees"],
        "decisions": ["Store compact JSON snapshot"],
        "risks": ["Stale turn IDs must not count as proof"],
        "files": ["vibe/app_server/_task_state.py"],
        "checks": ["pytest -n0 tests/app_server/test_task_state.py"],
        "pending": ["Wire into turn lifecycle"],
    }
    data.update(overrides)
    return TaskState(**data)


def test_task_state_defaults_and_statuses() -> None:
    for status in ("in_progress", "retry", "partial", "verified"):
        state = TaskState(
            session_id="sess-1", cwd="/repo", turn_id="turn-1", status=status
        )
        assert state.version == TASK_STATE_VERSION
        assert state.status == status
        assert state.requirements == []
        assert state.decisions == []
        assert state.risks == []
        assert state.files == []
        assert state.checks == []
        assert state.pending == []


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"version": 2},
        {"version": "1"},
        {"session_id": 123},
        {"session_id": "   "},
        {"cwd": ""},
        {"status": "done"},
        {"requirements": "not-a-list"},
        {"requirements": [123]},
        {"unexpected": "field"},
    ],
)
def test_task_state_strict_validation_rejects_invalid_inputs(
    bad_kwargs: dict[str, Any],
) -> None:
    base: dict[str, Any] = {
        "session_id": "sess-1",
        "cwd": "/repo",
        "turn_id": "turn-1",
        "status": "in_progress",
    }
    base.update(bad_kwargs)
    with pytest.raises(ValidationError):
        TaskState(**base)


def test_constructor_bounds_long_lists_and_long_texts() -> None:
    long_list = [f"item-{i}-" + ("x" * 500) for i in range(MAX_LIST_ITEMS + 10)]
    long_list.insert(0, "   ")
    long_list.insert(2, long_list[1])

    state = _sample_state(
        turn_id="t" * (MAX_TURN_ID_CHARS + 50),
        requirements=long_list,
        decisions=long_list,
        risks=long_list,
        files=long_list,
        checks=long_list,
        pending=long_list,
    )

    assert len(state.turn_id) == MAX_TURN_ID_CHARS
    assert state.turn_id.endswith("...")
    for field_name in (
        "requirements",
        "decisions",
        "risks",
        "files",
        "checks",
        "pending",
    ):
        items = getattr(state, field_name)
        assert len(items) == MAX_LIST_ITEMS
        assert len(set(items)) == MAX_LIST_ITEMS
        assert all(0 < len(item) <= MAX_ITEM_CHARS for item in items)
        assert all(item.endswith("...") for item in items)


def test_sanitizes_control_characters_and_ansi_and_bidi() -> None:
    dirty = "\x1b[31mred\x1b[0m\x1b]0;title\x07\x00line1\r\n\tline2\u202e\x7f  extra   space"
    state = _sample_state(turn_id="turn\x00\n\x1b[32m-2\x1b[0m", requirements=[dirty])

    assert state.turn_id == "turn -2"
    assert state.requirements == ["redline1 line2 extra space"]
    for ch in state.requirements[0]:
        assert ord(ch) >= 0x20
        assert ch != "\x7f"


def test_redacts_obvious_secrets_without_mangling_normal_text() -> None:
    secrets_samples = [
        "Use sk-proj-1234567890abcdefghijklmnop for test",
        "Token ghp_123456789012345678901234567890123456 leaked",
        "AWS key AKIA1234567890ABCDEF here",
        "Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.signature123456",
        "MISTRAL_API_KEY=supersecretvalue123",
        "password: my_secret_password_42",
        "Clone https://alice:hunter2secret@example.com/org/repo.git",
        "-----BEGIN RSA PRIVATE KEY----- MIIEowIBAAKCAQEA...",
    ]
    normal = [
        "Set VIBE_PERSISTENT_TASK_STATE=1 to enable feature",
        "Edited vibe/app_server/_task_state.py",
        "pytest -n0 tests/app_server/test_task_state.py passed",
    ]

    state = _sample_state(requirements=secrets_samples, decisions=normal)

    joined = "\n".join(state.requirements)
    for forbidden in (
        "sk-proj-1234567890abcdefghijklmnop",
        "ghp_123456789012345678901234567890123456",
        "AKIA1234567890ABCDEF",
        "eyJhbGciOiJIUzI1NiJ9",
        "supersecretvalue123",
        "my_secret_password_42",
        "hunter2secret",
        "MIIEowIBAAKCAQEA",
    ):
        assert forbidden not in joined
    assert all("[REDACTED]" in item for item in state.requirements)
    assert state.decisions == normal


def test_render_is_compact_json_without_identity_and_strictly_bounded() -> None:
    heavy_items = [
        f"entry-{i}-" + ('"quoted\\path" ' * 30) for i in range(MAX_LIST_ITEMS)
    ]
    state = _sample_state(
        session_id="secret-session-id",
        cwd="/private/user/path",
        requirements=heavy_items,
        decisions=heavy_items,
        risks=heavy_items,
        files=heavy_items,
        checks=heavy_items,
        pending=heavy_items,
    )

    rendered = state.render()

    assert len(rendered) <= MAX_RENDER_CHARS
    assert "secret-session-id" not in rendered
    assert "/private/user/path" not in rendered
    parsed = json.loads(rendered)
    assert "session_id" not in parsed
    assert "cwd" not in parsed
    assert parsed["version"] == TASK_STATE_VERSION
    assert parsed["turn_id"] == state.turn_id
    assert parsed["status"] == state.status
    assert ": " not in rendered
    assert ", " not in rendered


def test_save_and_load_round_trip_and_private_permissions(tmp_path: Path) -> None:
    session_root = tmp_path / "session-1"
    session_root.mkdir()
    state = _sample_state()

    old_umask = os.umask(0o002)
    try:
        save_task_state(session_root, state)
    finally:
        os.umask(old_umask)

    path = session_root / TASK_STATE_FILENAME
    assert path.is_file()
    if os.name == "posix":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert list(session_root.iterdir()) == [path]

    loaded = load_task_state(session_root, state.session_id, state.cwd)
    assert loaded == state


def test_save_does_not_create_missing_root_directory(tmp_path: Path) -> None:
    missing_root = tmp_path / "does-not-exist" / "nested"
    state = _sample_state()

    save_task_state(missing_root, state)

    assert not missing_root.exists()
    assert not missing_root.parent.exists()
    assert load_task_state(missing_root, state.session_id, state.cwd) is None


def test_identity_isolation_by_session_id_and_cwd(tmp_path: Path) -> None:
    state = _sample_state(session_id="sess-a", cwd="/repo/alpha")
    save_task_state(tmp_path, state)

    assert load_task_state(tmp_path, "sess-b", "/repo/alpha") is None
    assert load_task_state(tmp_path, "sess-a", "/repo/beta") is None
    assert load_task_state(tmp_path, "", "/repo/alpha") is None
    assert load_task_state(tmp_path, "sess-a", "   ") is None
    assert load_task_state(tmp_path, "sess-a", "/repo/alpha/") == state


def test_in_place_mutation_is_sanitized_before_save_and_render(tmp_path: Path) -> None:
    state = _sample_state()
    state.requirements.append("leaked MISTRAL_API_KEY=secretvalue987654321\x1b[31m")

    rendered = state.render()
    assert "secretvalue987654321" not in rendered
    assert "\x1b" not in rendered

    save_task_state(tmp_path, state)
    raw = (tmp_path / TASK_STATE_FILENAME).read_text(encoding="utf-8")
    assert "secretvalue987654321" not in raw
    assert "\x1b" not in raw


@pytest.mark.parametrize(
    "raw_bytes",
    [
        pytest.param(b"", id="empty"),
        pytest.param(b"{not valid json", id="malformed-json"),
        pytest.param(b"\xff\xfe\xfd", id="invalid-utf8"),
        pytest.param(b"[]", id="non-object-json"),
        pytest.param(
            json.dumps({
                "version": 99,
                "session_id": "sess-123",
                "cwd": "/workspace/project",
                "turn_id": "turn-1",
                "status": "in_progress",
            }).encode("utf-8"),
            id="unsupported-version",
        ),
        pytest.param(
            json.dumps({
                "version": 1,
                "session_id": "sess-123",
                "cwd": "/workspace/project",
                "turn_id": "turn-1",
                "status": "in_progress",
                "extra_key": True,
            }).encode("utf-8"),
            id="extra-field",
        ),
        pytest.param(
            json.dumps({
                "version": 1,
                "session_id": "sess-123",
                "cwd": "/workspace/project",
                "turn_id": "turn-1",
                "status": "invalid",
            }).encode("utf-8"),
            id="invalid-status",
        ),
        pytest.param(b" " * (MAX_FILE_BYTES + 1), id="oversized"),
    ],
)
def test_load_tolerates_corrupt_or_invalid_files(
    tmp_path: Path, raw_bytes: bytes
) -> None:
    (tmp_path / TASK_STATE_FILENAME).write_bytes(raw_bytes)

    assert load_task_state(tmp_path, "sess-123", "/workspace/project") is None


def test_rejects_symlink_root_and_symlink_target(tmp_path: Path) -> None:
    real_dir = tmp_path / "real"
    real_dir.mkdir()
    link_dir = tmp_path / "link-dir"
    link_dir.symlink_to(real_dir, target_is_directory=True)
    state = _sample_state()

    save_task_state(link_dir, state)
    assert not (real_dir / TASK_STATE_FILENAME).exists()

    save_task_state(real_dir, state)
    assert load_task_state(link_dir, state.session_id, state.cwd) is None

    outside = tmp_path / "outside.json"
    outside.write_text('{"sentinel":true}', encoding="utf-8")
    session_with_link = tmp_path / "session-link-file"
    session_with_link.mkdir()
    (session_with_link / TASK_STATE_FILENAME).symlink_to(outside)

    save_task_state(session_with_link, state)
    assert outside.read_text(encoding="utf-8") == '{"sentinel":true}'
    assert load_task_state(session_with_link, state.session_id, state.cwd) is None


def test_tolerates_directory_at_target_path(tmp_path: Path) -> None:
    (tmp_path / TASK_STATE_FILENAME).mkdir()
    state = _sample_state()

    save_task_state(tmp_path, state)
    assert (tmp_path / TASK_STATE_FILENAME).is_dir()
    assert load_task_state(tmp_path, state.session_id, state.cwd) is None


def test_atomic_write_preserves_previous_snapshot_on_replace_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    first = _sample_state(turn_id="turn-1", pending=["first-step"])
    second = _sample_state(turn_id="turn-2", pending=["sensitive-note-xyz"])
    save_task_state(tmp_path, first)

    def fail_replace(src: Any, dst: Any) -> None:
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(os, "replace", fail_replace)

    with caplog.at_level(logging.DEBUG):
        save_task_state(tmp_path, second)

    assert load_task_state(tmp_path, first.session_id, first.cwd) == first
    assert list(tmp_path.iterdir()) == [tmp_path / TASK_STATE_FILENAME]
    assert "sensitive-note-xyz" not in caplog.text
    assert "sess-123" not in caplog.text


def test_disk_read_error_returns_none_without_logging_content(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    state = _sample_state(pending=["private-content-abc"])
    save_task_state(tmp_path, state)

    def fail_open(*args: Any, **kwargs: Any) -> int:
        raise PermissionError("Permission denied")

    monkeypatch.setattr(os, "open", fail_open)

    with caplog.at_level(logging.DEBUG):
        loaded = load_task_state(tmp_path, state.session_id, state.cwd)

    assert loaded is None
    assert "private-content-abc" not in caplog.text


def test_windows_save_passes_mode_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured_modes: list[int | None] = []

    def fake_atomic_write(path: Path, data: bytes, *, mode: int | None = None) -> None:
        captured_modes.append(mode)
        path.write_bytes(data)

    monkeypatch.setattr(task_state_mod, "is_windows", lambda: True)
    monkeypatch.setattr(task_state_mod, "atomic_write_bytes", fake_atomic_write)

    state = _sample_state()
    save_task_state(tmp_path, state)

    assert captured_modes == [None]
    assert load_task_state(tmp_path, state.session_id, state.cwd) == state


def test_compatible_with_asyncio_to_thread(tmp_path: Path) -> None:
    state = _sample_state(status="verified", pending=[])

    async def run() -> TaskState | None:
        await asyncio.to_thread(save_task_state, tmp_path, state)
        return await asyncio.to_thread(
            load_task_state, tmp_path, state.session_id, state.cwd
        )

    assert asyncio.run(run()) == state


def test_workspace_identity_preserves_internal_spaces(tmp_path: Path) -> None:
    saved = _sample_state(cwd="/workspace/my  project")
    save_task_state(tmp_path, saved)
    assert load_task_state(tmp_path, saved.session_id, "/workspace/my project") is None


def test_long_unicode_progress_replaces_previous_snapshot(tmp_path: Path) -> None:
    prior = _sample_state()
    save_task_state(tmp_path, prior)
    entries = [f"{i}-" + "界" * MAX_ITEM_CHARS for i in range(MAX_LIST_ITEMS)]
    updated = _sample_state(
        turn_id="next",
        requirements=entries,
        files=entries,
        checks=entries,
        decisions=entries,
        risks=entries,
        pending=entries,
    )
    save_task_state(tmp_path, updated)
    loaded = load_task_state(tmp_path, prior.session_id, prior.cwd)
    assert loaded is not None and loaded.turn_id == "next"
    assert loaded.pending
    assert (tmp_path / TASK_STATE_FILENAME).stat().st_size <= MAX_FILE_BYTES
