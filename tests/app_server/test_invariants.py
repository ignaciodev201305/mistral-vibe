from __future__ import annotations

import json
from pathlib import Path

from vibe.app_server._evidence_completion import EvidenceCompletion
from vibe.app_server._invariants import (
    InvariantTracker,
    extract_invariants,
    format_invariants_instructions,
)
from vibe.app_server._review_packet import ReviewPacket


def _answer(
    text: str,
    *,
    status: str = "verified",
    checks: list[str],
    open_issues: list[str] | None = None,
) -> str:
    payload = {"status": status, "checks": checks, "open": open_issues or []}
    encoded = json.dumps(payload, separators=(",", ":"))
    return f"{text}\n<vibe-evidence>{encoded}</vibe-evidence>"


def test_extract_invariants_handles_english_and_spanish_cues_with_stable_ids() -> None:
    prompt = (
        "Update the storage engine.\n"
        "- Writes must be atomic.\n"
        "- Keep backward compatible responses with no regression.\n"
        "- Retry handling must be idempotent and thread-safe.\n"
        "- Nunca perder registros ante fallos.\n"
        "- Garantizar aislamiento entre tenants.\n"
        "- Siempre validar compatibilidad de esquema.\n"
    )

    invariants = extract_invariants(prompt)

    assert list(invariants) == ["I1", "I2", "I3", "I4", "I5", "I6"]
    assert invariants["I1"].category == "atomicity"
    assert invariants["I2"].category == "compatibility"
    assert invariants["I3"].category == "idempotency"
    assert invariants["I4"].category == "data_integrity"
    assert invariants["I5"].category == "isolation"
    assert invariants["I6"].category == "compatibility"


def test_extract_invariants_reads_explicit_sections_and_ignores_code_fences() -> None:
    prompt = (
        "Refactor parser.\n"
        "```python\n"
        "# must never leak secret\n"
        "raise RuntimeError('never lose data')\n"
        "```\n"
        "## Invariantes\n"
        "- [x] Preservar el orden de los eventos.\n"
        "- Las escrituras son atómicas.\n"
        "## Acceptance criteria\n"
        "- Sync api and persistence\n"
    )

    invariants = extract_invariants(prompt)

    assert list(invariants) == ["I1", "I2"]
    assert invariants["I1"].text == "Preservar el orden de los eventos."
    assert invariants["I2"].category == "atomicity"


def test_extract_invariants_returns_empty_for_plain_prompts() -> None:
    assert extract_invariants("A simple question about architecture.") == {}
    assert (
        extract_invariants(
            "Implement changes.\n## Acceptance criteria\n- Sync api and persistence"
        )
        == {}
    )


def test_extract_invariants_deduplicates_and_caps_count_and_length() -> None:
    bullets = [f"- Must never break rule {idx} {'x' * 300}." for idx in range(20)]
    prompt = "- Writes must be atomic.\n- writes must be atomic.\n" + "\n".join(bullets)

    invariants = extract_invariants(prompt)

    assert len(invariants) == 12
    assert invariants["I1"].text == "Writes must be atomic."
    assert all(len(inv.text) <= 240 for inv in invariants.values())


def test_tracker_scopes_component_invariants_and_keeps_global_invariants() -> None:
    prompt = (
        "- Auth tokens must never leak.\n"
        "- Persistence writes must be atomic.\n"
        "- No data loss across errors.\n"
    )
    tracker = InvariantTracker(prompt, cwd=Path("/repo"))
    tracker.record(
        "w1",
        "write_file",
        {"path": "/repo/auth/tokens.py", "content": "TOKEN = 1\n"},
        "",
        failed=False,
        passed_check=False,
    )

    assert tracker.relevant_ids() == ["I1", "I3"]
    assert tracker.unverified_ids() == ["I1", "I3"]


def test_evidence_completion_retries_unverified_invariant_then_accepts_covered_check() -> (
    None
):
    completion = EvidenceCompletion(
        invariant_driven=True, prompt="Update store.py. Writes must be atomic."
    )
    completion.record(
        "w1", "write_file", {"path": "store.py", "content": "x = 1"}, "ok", False
    )
    completion.record(
        "c1",
        "bash",
        {"command": "uv run pytest tests/test_store.py"},
        "test_basic_read PASSED\n1 passed",
        False,
    )

    first = completion.evaluate(_answer("Done.", checks=["c1"]))
    assert first.action == "retry"
    assert first.reason == "invariant"
    assert "I1" in first.text

    completion.record(
        "c2",
        "bash",
        {"command": "uv run pytest tests/test_store.py"},
        "test_atomic_write PASSED\n1 passed",
        False,
    )
    final = completion.evaluate(_answer("Verified atomicity.", checks=["c2"]))
    assert final.action == "replace"
    assert final.reason == "verified"
    assert final.text == "Verified atomicity."


def test_static_lint_and_unrelated_close_token_do_not_verify_invariants() -> None:
    completion = EvidenceCompletion(
        invariant_driven=True, prompt="Update store.py. Never lose data."
    )
    completion.record(
        "w1", "write_file", {"path": "store.py", "content": "x = 1"}, "ok", False
    )
    completion.record(
        "c1", "bash", {"command": "ruff check ."}, "All checks passed!", False
    )
    assert completion.evaluate(_answer("Done.", checks=["c1"])).reason == "invariant"

    completion_close = EvidenceCompletion(
        invariant_driven=True, prompt="Update store.py. Never lose data."
    )
    completion_close.record(
        "w1", "write_file", {"path": "store.py", "content": "x = 1"}, "ok", False
    )
    completion_close.record(
        "c1",
        "bash",
        {"command": "pytest tests/test_store.py"},
        "test_close_connection PASSED\n1 passed",
        False,
    )
    assert (
        completion_close.evaluate(_answer("Done.", checks=["c1"])).reason == "invariant"
    )


def test_tool_output_violation_blocks_until_fixed_and_reverified() -> None:
    completion = EvidenceCompletion(
        invariant_driven=True, prompt="Update store.py. Writes must be atomic."
    )
    completion.record(
        "w1", "write_file", {"path": "store.py", "content": "x = 1"}, "ok", False
    )
    completion.record(
        "c1",
        "bash",
        {"command": "python verify.py"},
        "INVARIANT_VIOLATION: I1 violated on partial write",
        False,
    )

    first = completion.evaluate(_answer("All good.", checks=["c1"]))
    assert first.action == "retry"
    assert first.reason == "invariant"
    assert "violation" in first.text.lower()
    assert "I1" in first.text

    completion.record(
        "w2", "write_file", {"path": "store.py", "content": "x = 2"}, "ok", False
    )
    completion.record(
        "c2", "bash", {"command": "python verify.py"}, "I1 verified ok", False
    )
    second = completion.evaluate(_answer("Fixed.", checks=["c2"]))
    assert second.action == "replace"
    assert second.reason == "verified"


def test_draft_contradiction_triggers_retry_and_partial_is_allowed() -> None:
    completion = EvidenceCompletion(
        invariant_driven=True, prompt="Update store.py. Writes must be atomic."
    )
    completion.record(
        "w1", "write_file", {"path": "store.py", "content": "x = 1"}, "ok", False
    )
    completion.record(
        "c1",
        "bash",
        {"command": "pytest tests/test_store.py"},
        "test_atomic_write PASSED\n1 passed",
        False,
    )

    retry = completion.evaluate(
        _answer("Done, though I1 is broken on crash.", checks=["c1"])
    )
    assert retry.action == "retry"
    assert retry.reason == "invariant"
    assert "I1" in retry.text

    partial = completion.evaluate(
        _answer(
            "Atomic write not finished on crash.",
            status="partial",
            checks=[],
            open_issues=["I1 broken on crash"],
        )
    )
    assert partial.action == "replace"
    assert partial.reason == "partial"


def test_prompt_without_invariants_and_read_only_turns_are_unaffected() -> None:
    read_only = EvidenceCompletion(
        invariant_driven=True, prompt="Writes must be atomic. Explain how."
    )
    assert read_only.evaluate("No changes made.").action == "accept"

    no_inv = EvidenceCompletion(invariant_driven=True, prompt="Rename helper variable.")
    no_inv.record("w1", "write_file", {"path": "a.py", "content": "x = 1"}, "ok", False)
    no_inv.record(
        "c1", "bash", {"command": "pytest tests/test_a.py"}, "1 passed", False
    )
    assert no_inv.evaluate(_answer("Done.", checks=["c1"])).reason == "verified"


def test_retry_budget_exhaustion_returns_partial_fallback() -> None:
    completion = EvidenceCompletion(
        invariant_driven=True, prompt="Update store.py. Writes must be atomic."
    )
    completion.record(
        "w1", "write_file", {"path": "store.py", "content": "x = 1"}, "ok", False
    )
    completion.record(
        "c1", "bash", {"command": "pytest tests/test_other.py"}, "1 passed", False
    )
    assert completion.evaluate(_answer("Done.", checks=["c1"])).action == "retry"

    completion.record(
        "c2", "bash", {"command": "pytest tests/test_other.py"}, "1 passed", False
    )
    exhausted = completion.evaluate(_answer("Done.", checks=["c2"]))
    assert exhausted.action == "replace"
    assert exhausted.reason == "exhausted"
    assert "Partial result" in exhausted.text
    assert "I1" in exhausted.text


def test_review_packet_includes_invariants_only_when_enabled() -> None:
    prompt = "Update persistence/repo.py. Writes must be atomic."
    disabled = ReviewPacket(prompt)
    assert set(json.loads(disabled.render())) == {
        "request",
        "request_truncated",
        "changes",
        "checks",
        "omitted",
    }

    enabled = ReviewPacket(prompt, invariant_driven=True)
    enabled.record(
        "r1",
        "read_file",
        {"path": "persistence/secret.py"},
        {"path": "persistence/secret.py", "content": "SECRET_READ_PROSE"},
        None,
        False,
    )
    enabled.record(
        "w1",
        "write_file",
        {"path": "persistence/repo.py", "content": "REPO = 1\n"},
        {"path": "persistence/repo.py", "file_existed": True},
        None,
        False,
    )
    enabled.record(
        "c1",
        "bash",
        {"command": "uv run pytest tests/test_repo.py"},
        {"stdout": "test_atomic_write PASSED\n1 passed", "returncode": 0},
        None,
        True,
    )

    rendered = enabled.render()
    payload = json.loads(rendered)
    assert "SECRET_READ_PROSE" not in rendered
    summary = payload["invariants"]
    assert summary["relevant_ids"] == ["I1"]
    assert summary["unverified_ids"] == []
    assert summary["violated_ids"] == []
    assert summary["invariants"][0]["status"] == "verified"
    assert summary["invariants"][0]["evidence_checks"] == ["c1"]


def test_format_invariants_instructions_lists_ids_and_categories() -> None:
    assert format_invariants_instructions({}) == ""
    invariants = extract_invariants("Writes must be atomic.")
    text = format_invariants_instructions(invariants)
    assert "I1 [atomicity]: Writes must be atomic." in text


def test_operational_workflow_instructions_do_not_create_invariants() -> None:
    assert extract_invariants("pero sin commits") == {}
    assert extract_invariants("no hagas commit ni push") == {}
    assert extract_invariants("Never commit.") == {}
    assert extract_invariants("Must never commit.") == {}
    assert extract_invariants("do not commit") == {}
    assert extract_invariants("without committing") == {}
    assert extract_invariants("No crees ningún archivo .md y sin commits.") == {}
    assert extract_invariants("sin push") == {}

    prompt = (
        "- pero sin commits\n- No hagas commit ni push.\n- Writes must be atomic.\n"
    )
    invariants = extract_invariants(prompt)
    assert list(invariants) == ["I1"]
    assert invariants["I1"].category == "atomicity"

    completion = EvidenceCompletion(
        invariant_driven=True,
        prompt="Update store.py pero sin commits. Writes must be atomic.",
    )
    completion.record(
        "w1", "write_file", {"path": "store.py", "content": "x = 1"}, "ok", False
    )
    completion.record(
        "c1",
        "bash",
        {"command": "pytest tests/test_store.py"},
        "test_atomic_write PASSED\n1 passed",
        False,
    )
    assert completion.evaluate(_answer("Done.", checks=["c1"])).reason == "verified"

    explicit = extract_invariants("## Invariantes\n- sin commits")
    assert list(explicit) == ["I1"]
    assert explicit["I1"].category == "constraint"


def test_spanish_invariant_credited_by_english_test_class_name() -> None:
    prompt = "Update cache.py. Nunca romper la caché del grafo de estudio."
    invariants = extract_invariants(prompt)
    assert invariants["I1"].category == "constraint"
    assert {"cache", "grafo", "estudio"} <= invariants["I1"].keywords

    completion = EvidenceCompletion(invariant_driven=True, prompt=prompt)
    completion.record(
        "w1", "write_file", {"path": "cache.py", "content": "x = 1"}, "ok", False
    )
    completion.record(
        "c1",
        "bash",
        {"command": "pytest -v"},
        "tests/test_session_study_graph_cache.py::TestStudyGraphCache"
        "::test_preserves_cache_entries PASSED\n1 passed",
        False,
    )
    assert completion.evaluate(_answer("Done.", checks=["c1"])).reason == "verified"

    plural = EvidenceCompletion(
        invariant_driven=True,
        prompt="Update cache.py. Nunca romper las sesiones del grafo.",
    )
    plural.record(
        "w1", "write_file", {"path": "cache.py", "content": "x = 1"}, "ok", False
    )
    plural.record(
        "c1",
        "bash",
        {"command": "pytest"},
        "test_graph_session PASSED\n1 passed",
        False,
    )
    assert plural.evaluate(_answer("Done.", checks=["c1"])).reason == "verified"


def test_test_class_name_credits_invariant_but_filename_does_not() -> None:
    by_class = EvidenceCompletion(
        invariant_driven=True, prompt="Update atomic.py. Writes must be atomic."
    )
    by_class.record(
        "w1", "write_file", {"path": "atomic.py", "content": "x = 1"}, "ok", False
    )
    by_class.record(
        "c1",
        "bash",
        {"command": "pytest"},
        "tests/test_crash.py::TestAtomicity::test_handles_crash PASSED\n1 passed",
        False,
    )
    assert by_class.evaluate(_answer("Done.", checks=["c1"])).reason == "verified"

    by_filename = EvidenceCompletion(
        invariant_driven=True, prompt="Update atomic.py. Writes must be atomic."
    )
    by_filename.record(
        "w1", "write_file", {"path": "atomic.py", "content": "x = 1"}, "ok", False
    )
    by_filename.record(
        "c1",
        "bash",
        {"command": "pytest"},
        "test_atomic.py::test_help PASSED [100%]\n1 passed",
        False,
    )
    assert by_filename.evaluate(_answer("Done.", checks=["c1"])).action == "retry"
