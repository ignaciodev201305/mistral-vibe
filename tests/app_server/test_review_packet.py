from __future__ import annotations

import json

from vibe.app_server._review_packet import _MAX_CHANGES, ReviewPacket

_WRITE_PREVIOUS_KEY = "mistralai.vibe.sdk.write_file"
_SEARCH_REPLACE_KEY = "mistralai.vibe.sdk.search_replace"
_FLAT_PREVIOUS_KEY = "mistralai.vibe.harness.file_previous_content"
_FLAT_BLOCKS_KEY = "mistralai.vibe.harness.file_diff_preview_blocks"
_TRUNCATED_WARNING = "edit preview truncated because the diff exceeds preview limits"


def _payload(packet: ReviewPacket) -> dict:
    return json.loads(packet.render())


def _write(
    packet: ReviewPacket,
    call_id: str = "write-1",
    *,
    path: str = "src/cache.py",
    content: str = "VALUE = 2\n",
    meta: object = None,
    data: object = None,
    name: str = "write_file",
) -> None:
    packet.record(
        call_id,
        name,
        {"path": path, "content": content},
        {"path": path, "file_existed": True} if data is None else data,
        meta,
        False,
    )


def _check(
    packet: ReviewPacket,
    call_id: str = "check-1",
    *,
    command: str = "uv run pytest tests/test_cache.py",
    stdout: str = "1 passed in 0.20s",
    passed: bool = True,
) -> None:
    packet.record(
        call_id,
        "bash",
        {"command": command},
        {"stdout": stdout, "stderr": "", "returncode": 0, "was_truncated": False},
        None,
        passed,
    )


def test_render_holds_request_actual_write_and_passing_check() -> None:
    packet = ReviewPacket("Fix the cache key and add a regression test.")
    _write(packet, meta={_WRITE_PREVIOUS_KEY: {"previous_content": "VALUE = 1\n"}})
    _check(packet)

    payload = _payload(packet)

    assert payload["request"] == "Fix the cache key and add a regression test."
    assert payload["request_truncated"] is False
    (change,) = payload["changes"]
    assert change["call_id"] == "write-1"
    assert change["path"] == "src/cache.py"
    assert change["content"] == "VALUE = 2\n"
    assert change["previous_content"] == "VALUE = 1\n"
    assert change["file_existed"] is True
    (check,) = payload["checks"]
    assert check["call_id"] == "check-1"
    assert check["command"] == "uv run pytest tests/test_cache.py"
    assert check["output"] == "1 passed in 0.20s"
    assert check["returncode"] == 0


def test_render_never_holds_non_edit_tool_payloads() -> None:
    packet = ReviewPacket("Question?")
    packet.record(
        "read-1",
        "read_file",
        {"path": "src/cache.py"},
        {"path": "src/cache.py", "content": "assistant prose must not leak"},
        None,
        True,
    )

    payload = _payload(packet)

    assert payload["changes"] == []
    assert payload["checks"] == []
    assert "assistant prose must not leak" not in packet.render()
    assert set(payload) == {
        "request",
        "request_truncated",
        "changes",
        "checks",
        "omitted",
    }


def test_request_is_bounded_head_and_tail_and_reports_the_omission() -> None:
    packet = ReviewPacket(f"head-marker {'x' * 8_000} tail-marker")

    payload = _payload(packet)

    assert payload["request_truncated"] is True
    assert "head-marker" in payload["request"]
    assert "tail-marker" in payload["request"]
    assert len(payload["request"]) <= 4_100
    assert len(packet.render()) < 5_000
    assert any("request truncated" in item for item in payload["omitted"])


def test_write_without_runtime_previous_content_reports_the_omission() -> None:
    packet = ReviewPacket("Edit it.")
    _write(packet, data={"path": "src/cache.py", "file_existed": False})

    payload = _payload(packet)

    (change,) = payload["changes"]
    assert "previous_content" not in change
    assert change["file_existed"] is False
    assert any("previous content not provided" in item for item in payload["omitted"])


def test_write_previous_content_from_the_target_flat_meta_key() -> None:
    packet = ReviewPacket("Edit it.")
    _write(packet, meta={_FLAT_PREVIOUS_KEY: "VALUE = 1\n"})

    (change,) = _payload(packet)["changes"]

    assert change["previous_content"] == "VALUE = 1\n"


def test_edit_keeps_call_strings_and_target_blocks_and_previous() -> None:
    packet = ReviewPacket("Patch it.")
    packet.record(
        "edit-1",
        "edit",
        {
            "file_path": "src/cache.py",
            "old_string": "VALUE = 1\n",
            "new_string": "VALUE = 2\n",
            "replace_all": False,
        },
        {"file": "src/cache.py", "warnings": []},
        {
            _FLAT_PREVIOUS_KEY: "VALUE = 1\nOTHER = 0\n",
            _FLAT_BLOCKS_KEY: [
                {
                    "old_start_line": 1,
                    "new_start_line": 1,
                    "old_lines": ["VALUE = 1\n"],
                    "new_lines": ["VALUE = 2\n"],
                }
            ],
        },
        False,
    )

    (change,) = _payload(packet)["changes"]

    assert change["tool"] == "edit"
    assert change["path"] == "src/cache.py"
    assert change["old_string"] == "VALUE = 1\n"
    assert change["new_string"] == "VALUE = 2\n"
    assert change["previous_content"] == "VALUE = 1\nOTHER = 0\n"
    assert change["blocks"] == [
        {
            "old_lines": ["VALUE = 1\n"],
            "new_lines": ["VALUE = 2\n"],
            "old_start_line": 1,
            "new_start_line": 1,
        }
    ]


def test_search_replace_keeps_local_annotation_blocks() -> None:
    packet = ReviewPacket("Patch it.")
    packet.record(
        "edit-1",
        "search_replace",
        {
            "path": "src/cache.py",
            "old_string": "VALUE = 1\n",
            "new_string": "VALUE = 2\n",
        },
        {"file": "src/cache.py", "warnings": []},
        {
            _SEARCH_REPLACE_KEY: {
                "previous_content": "VALUE = 1\n",
                "blocks": [
                    {
                        "old_start_line": 1,
                        "new_start_line": 1,
                        "old_lines": ["VALUE = 1\n"],
                        "new_lines": ["VALUE = 2\n"],
                    }
                ],
            }
        },
        False,
    )

    (change,) = _payload(packet)["changes"]

    assert change["tool"] == "search_replace"
    assert change["path"] == "src/cache.py"
    assert change["previous_content"] == "VALUE = 1\n"
    assert change["blocks"][0]["new_lines"] == ["VALUE = 2\n"]


def test_truncated_edit_preview_is_reported_as_partial_evidence() -> None:
    packet = ReviewPacket("Patch it.")
    packet.record(
        "edit-1",
        "edit",
        {"file_path": "big.py", "old_string": "a", "new_string": "b"},
        {"file": "big.py", "warnings": [_TRUNCATED_WARNING]},
        {_FLAT_PREVIOUS_KEY: "a\n"},
        False,
    )

    payload = _payload(packet)

    (change,) = payload["changes"]
    assert change["warnings"] == [_TRUNCATED_WARNING]
    assert "blocks" not in change
    assert any("preview truncated" in item for item in payload["omitted"])


def test_only_validated_passing_bash_results_become_checks() -> None:
    packet = ReviewPacket("Check it.")
    _check(packet, stdout="1 failed", passed=False)
    _check(packet, "check-2", stdout="1 passed")

    (check,) = _payload(packet)["checks"]

    assert check["call_id"] == "check-2"
    assert check["output"] == "1 passed"


def test_oversized_content_and_output_are_bounded_at_record_time() -> None:
    packet = ReviewPacket("Big edit.")
    _write(packet, content=f"{'y' * 100_000}TAIL-SHOULD-BE-CUT")
    _check(packet, stdout=f"{'z' * 100_000}TAIL-SHOULD-BE-CUT")

    payload = _payload(packet)
    rendered = packet.render()

    assert "TAIL-SHOULD-BE-CUT" not in rendered
    assert len(rendered) < 20_000
    assert payload["changes"][0]["truncated"] is True
    assert payload["checks"][0]["truncated"] is True
    assert any("written content truncated" in item for item in payload["omitted"])
    assert any("check output truncated" in item for item in payload["omitted"])


def test_change_cap_is_bounded_and_reports_dropped_changes() -> None:
    packet = ReviewPacket("Many edits.")
    for index in range(_MAX_CHANGES + 3):
        _write(packet, f"write-{index}", content=f"marker-{index}")

    payload = _payload(packet)

    assert len(payload["changes"]) == _MAX_CHANGES
    assert "marker-31" in packet.render()
    assert f"marker-{_MAX_CHANGES + 2}" in packet.render()
    assert "marker-0" not in packet.render()
    assert any("change omitted" in item for item in payload["omitted"])


def test_file_system_prefix_is_normalized() -> None:
    packet = ReviewPacket("Edit it.")
    _write(packet, name="file_system.write_file")

    (change,) = _payload(packet)["changes"]

    assert change["tool"] == "write_file"


def test_empty_packet_renders_valid_empty_json() -> None:
    payload = _payload(ReviewPacket("Just a question."))

    assert payload == {
        "request": "Just a question.",
        "request_truncated": False,
        "changes": [],
        "checks": [],
        "omitted": [],
    }


def test_malformed_payloads_do_not_crash_or_break_json() -> None:
    packet = ReviewPacket("Edit it.")
    packet.record("write-1", "write_file", {}, None, 42, False)
    packet.record("edit-1", "edit", {"file_path": 7}, "junk", [], False)
    _check(packet, stdout="")
    packet.record("check-x", "bash", {}, {"unexpected": "shape"}, None, True)

    payload = _payload(packet)

    assert len(payload["changes"]) == 2
    assert payload["checks"][-1]["output"] == ""


def test_recording_and_rendering_never_read_from_disk(monkeypatch) -> None:
    def fail_open(*args: object, **kwargs: object) -> None:
        raise AssertionError("disk read attempted")

    monkeypatch.setattr("builtins.open", fail_open)
    packet = ReviewPacket("Edit and check.")
    _write(packet, meta={_FLAT_PREVIOUS_KEY: "before\n"})
    _check(packet)

    payload = _payload(packet)

    assert payload["changes"][0]["previous_content"] == "before\n"
    assert payload["checks"][0]["output"] == "1 passed in 0.20s"


def test_new_edit_invalidates_earlier_passing_results() -> None:
    packet = ReviewPacket("Check the latest changes.")
    _write(packet)
    _check(packet, "old")
    _write(packet, "fix")
    _check(packet, "new")
    assert [check["call_id"] for check in _payload(packet)["checks"]] == ["new"]


def test_large_reviews_keep_latest_changes_and_results() -> None:
    packet = ReviewPacket("Check the final state.")
    for index in range(50):
        _write(packet, f"edit-{index}", content="x" * 3000)
    for index in range(30):
        _check(packet, f"check-{index}", stdout="y" * 3000)
    payload = _payload(packet)
    assert len(packet.render()) < 60000
    assert payload["changes"][-1]["call_id"] == "edit-49"
    assert payload["checks"][-1]["call_id"] == "check-29"
    assert payload["omitted"]
