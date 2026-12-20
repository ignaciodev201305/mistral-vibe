from __future__ import annotations

import json
from pathlib import Path

import pytest

from vibe.app_server._cross_component import (
    CrossComponentTracker,
    classify_component,
    is_test_path,
    normalize_path,
)
from vibe.app_server._evidence_completion import EvidenceCompletion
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


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("src/api/routes.py", "api"),
        ("backend/routers/users.py", "api"),
        ("src/services/orders.py", "services"),
        ("src/db/models.py", "persistence"),
        ("src/repositories/item_repo.py", "persistence"),
        ("apps/desktop/src/view.tsx", "desktop"),
        ("vibe/cli-rust/src/main.rs", "cli"),
        ("vibe/app_server/_runtime.py", "app_server"),
        ("vibe/core/config/models.py", "core"),
        ("src/client/http.ts", "client"),
        ("packages/harness/runner.py", "harness"),
        ("src/schemas/user.py", "contracts"),
        ("tests/api/test_routes.py", "api"),
        ("tests/test_persistence.py", "persistence"),
        ("api.py", "api"),
        ("smoke.py", "root"),
        ("packages/billing/invoice.py", "billing"),
    ],
)
def test_classify_component_maps_architectural_boundaries(
    path: str, expected: str
) -> None:
    assert classify_component(path) == expected


def test_normalize_path_strips_workspace_prefix_and_normalizes_slashes() -> None:
    assert (
        normalize_path(
            "/workspace/project/src/api\\routes.py", cwd="/workspace/project"
        )
        == "src/api/routes.py"
    )
    assert normalize_path("./src/services/user.py") == "src/services/user.py"
    assert normalize_path("/workspace/project", cwd="/workspace/project") is None
    assert normalize_path("") is None


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("tests/api/test_users.py", True),
        ("src/api/test_users.py", True),
        ("src/client/button.test.tsx", True),
        ("src/client/button.spec.ts", True),
        ("pkg/users_test.go", True),
        ("tests/conftest.py", True),
        ("src/api/routes.py", False),
        ("src/services/testing_helpers.py", False),
    ],
)
def test_is_test_path_distinguishes_tests_from_production_files(
    path: str, expected: bool
) -> None:
    assert is_test_path(path) is expected


def test_tracker_detects_contract_signals_and_boundary_links() -> None:
    tracker = CrossComponentTracker(cwd=Path("/repo"))
    tracker.record(
        "read-1",
        "read_file",
        {"path": "/repo/client/api_client.ts"},
        failed=False,
        passed_check=False,
    )
    tracker.record(
        "edit-1",
        "edit",
        {
            "file_path": "/repo/api/routes.py",
            "old_string": "def get_user(id: int):\n    pass",
            "new_string": '@router.get("/users")\nclass UserOut(BaseModel):\n    id: str\ndef get_user(id: int, include_roles: bool = False):\n    pass',
        },
        failed=False,
        passed_check=False,
    )
    tracker.record(
        "edit-2",
        "write_file",
        {
            "path": "/repo/persistence/migrations.sql",
            "content": "ALTER TABLE users ADD COLUMN role TEXT;",
        },
        failed=False,
        passed_check=False,
    )

    summary = tracker.summary()
    assert summary["multi_component"] is True
    assert summary["edited_components"] == ["api", "persistence"]
    assert summary["read_components"] == ["client"]
    kinds = {entry["kind"] for entry in summary["contract_signals"]}
    assert {
        "contract_path",
        "route_or_endpoint",
        "schema_or_type",
        "public_signature",
        "db_model_or_migration",
    }.issubset(kinds)
    links = summary["links"]
    assert {
        "from": "api",
        "to": "persistence",
        "relation": "contract_boundary",
    } in links
    assert {"from": "api", "to": "client", "relation": "contract_boundary"} in links
    assert summary["unverified_components"] == ["api", "persistence"]


def test_tracker_caps_paths_components_signals_and_links() -> None:
    tracker = CrossComponentTracker()
    for index in range(30):
        tracker.record(
            f"edit-{index}",
            "write_file",
            {
                "path": f"svc_{index:02d}/schema.py",
                "content": "class Payload(BaseModel):\n    x: int\n",
            },
            failed=False,
            passed_check=False,
        )

    summary = tracker.summary()
    assert len(summary["edited_components"]) <= 16
    assert len(summary["links"]) <= 24
    assert len(summary["contract_signals"]) <= 16
    assert len(summary["unverified_components"]) <= 16


def test_evidence_completion_retries_unverified_subsystem_for_multi_component_edit() -> (
    None
):
    completion = EvidenceCompletion(cross_component=True)
    completion.record(
        "w1", "write_file", {"path": "api/routes.py", "content": "x = 1"}, "ok", False
    )
    completion.record(
        "w2",
        "write_file",
        {"path": "persistence/repo.py", "content": "y = 2"},
        "ok",
        False,
    )
    completion.record(
        "c1",
        "bash",
        {"command": "uv run pytest tests/api/test_routes.py"},
        "1 passed",
        False,
    )

    decision = completion.evaluate(_answer("Done.", checks=["c1"]))
    assert decision.action == "retry"
    assert decision.reason == "cross_component"
    assert "persistence" in decision.text

    # After retry, prior checks are invalidated; fresh checks covering both pass.
    completion.record(
        "c2",
        "bash",
        {
            "command": "uv run pytest tests/api/test_routes.py tests/persistence/test_repo.py"
        },
        "2 passed",
        False,
    )
    final = completion.evaluate(_answer("Verified both.", checks=["c2"]))
    assert final.action == "replace"
    assert final.reason == "verified"
    assert final.text == "Verified both."


def test_directory_scoped_check_does_not_credit_same_stem_in_other_component() -> None:
    tracker = CrossComponentTracker()
    tracker.record(
        "w1",
        "write_file",
        {"path": "api/users.py", "content": ""},
        failed=False,
        passed_check=False,
    )
    tracker.record(
        "w2",
        "write_file",
        {"path": "services/users.py", "content": ""},
        failed=False,
        passed_check=False,
    )
    tracker.record(
        "c1",
        "bash",
        {"command": "pytest tests/api/test_users.py"},
        failed=False,
        passed_check=True,
    )

    assert tracker.unverified_components(["c1"]) == ["services"]


def test_single_component_edit_with_test_file_and_broad_suite_are_not_blocked() -> None:
    single = EvidenceCompletion(cross_component=True)
    single.record(
        "w1", "write_file", {"path": "api/routes.py", "content": "x = 1"}, "ok", False
    )
    single.record(
        "w2",
        "write_file",
        {"path": "tests/api/test_routes.py", "content": "def test_x(): pass"},
        "ok",
        False,
    )
    single.record(
        "r1", "read_file", {"path": "client/api.ts"}, "export const a = 1;", False
    )
    single.record(
        "c1",
        "bash",
        {"command": "uv run pytest tests/api/test_routes.py"},
        "1 passed",
        False,
    )
    assert single.evaluate(_answer("Done.", checks=["c1"])).reason == "verified"

    multi_broad = EvidenceCompletion(cross_component=True)
    multi_broad.record(
        "w1", "write_file", {"path": "api/routes.py", "content": "x = 1"}, "ok", False
    )
    multi_broad.record(
        "w2",
        "write_file",
        {"path": "services/orders.py", "content": "y = 2"},
        "ok",
        False,
    )
    multi_broad.record("c1", "bash", {"command": "uv run pytest -q"}, "2 passed", False)
    assert multi_broad.evaluate(_answer("Done.", checks=["c1"])).reason == "verified"


def test_new_edit_and_retry_invalidate_previous_component_coverage() -> None:
    completion = EvidenceCompletion(cross_component=True)
    completion.record(
        "w1", "write_file", {"path": "api/routes.py", "content": "x = 1"}, "ok", False
    )
    completion.record(
        "c1", "bash", {"command": "pytest tests/api/test_routes.py"}, "1 passed", False
    )
    completion.record(
        "w2",
        "write_file",
        {"path": "persistence/repo.py", "content": "y = 2"},
        "ok",
        False,
    )
    completion.record(
        "c2", "bash", {"command": "pytest tests/api/test_routes.py"}, "1 passed", False
    )

    first = completion.evaluate(_answer("Done.", checks=["c2"]))
    assert first.action == "retry"
    assert first.reason == "cross_component"

    # Exhausting retry budget with still-unverified subsystem yields partial fallback.
    completion.record(
        "c3", "bash", {"command": "pytest tests/api/test_routes.py"}, "1 passed", False
    )
    second = completion.evaluate(_answer("Done.", checks=["c3"]))
    assert second.action == "replace"
    assert second.reason == "exhausted"
    assert "Partial result" in second.text
    assert "persistence" in second.text


def test_review_packet_includes_cross_component_summary_without_read_prose() -> None:
    packet = ReviewPacket("Update user route and repo.", cross_component=True)
    packet.record(
        "r1",
        "read_file",
        {"path": "client/api.ts"},
        {"path": "client/api.ts", "content": "SECRET_CLIENT_PROSE"},
        None,
        False,
    )
    packet.record(
        "w1",
        "write_file",
        {
            "path": "api/routes.py",
            "content": '@router.get("/u")\ndef list_users():\n    return []\n',
        },
        {"path": "api/routes.py", "file_existed": True},
        None,
        False,
    )
    packet.record(
        "w2",
        "write_file",
        {"path": "persistence/repo.py", "content": "def fetch(): return []\n"},
        {"path": "persistence/repo.py", "file_existed": True},
        None,
        False,
    )
    packet.record(
        "c1",
        "bash",
        {
            "command": "uv run pytest tests/api/test_routes.py tests/persistence/test_repo.py"
        },
        {"stdout": "2 passed", "returncode": 0},
        None,
        True,
    )

    rendered = packet.render()
    payload = json.loads(rendered)
    assert "SECRET_CLIENT_PROSE" not in rendered
    cc = payload["cross_component"]
    assert cc["multi_component"] is True
    assert cc["edited_components"] == ["api", "persistence"]
    assert cc["read_components"] == ["client"]
    assert cc["unverified_components"] == []
    assert any(s["kind"] == "route_or_endpoint" for s in cc["contract_signals"])
    assert any(link["to"] == "client" for link in cc["links"])


def test_static_lint_command_does_not_broadly_verify_multiple_subsystems() -> None:
    completion = EvidenceCompletion(cross_component=True)
    completion.record(
        "w1", "write_file", {"path": "api/routes.py", "content": "x = 1"}, "ok", False
    )
    completion.record(
        "w2",
        "write_file",
        {"path": "services/orders.py", "content": "y = 2"},
        "ok",
        False,
    )
    completion.record(
        "c1", "bash", {"command": "ruff check ."}, "All checks passed!", False
    )

    decision = completion.evaluate(_answer("Done.", checks=["c1"]))
    assert decision.action == "retry"
    assert decision.reason == "cross_component"
    assert set(decision.text.split("components: ")[1].split(".")[0].split(", ")) == {
        "api",
        "services",
    }


def test_end_to_end_only_requires_flow_for_multiple_production_components() -> None:
    policy = EvidenceCompletion(end_to_end=True)
    policy.record("a", "write_file", {"path": "api/routes.py"}, "", False)
    policy.record("t", "write_file", {"path": "tests/db/test_repo.py"}, "", False)
    policy.record("unit", "bash", {"command": "pytest"}, "2 passed", False)
    assert policy.evaluate(_answer("Done", checks=["unit"])).reason == "verified"


def test_end_to_end_requires_fresh_cited_flow_and_accepts_honest_partial() -> None:
    policy = EvidenceCompletion(end_to_end=True)
    policy.record("a", "write_file", {"path": "api/routes.py"}, "", False)
    policy.record(
        "old", "bash", {"command": "npm run test:e2e"}, "1 passed (1.2s)", False
    )
    policy.record("b", "edit", {"path": "db/repo.py"}, "", False)
    policy.record("suite", "bash", {"command": "pytest"}, "2 passed", False)
    decision = policy.evaluate(_answer("Done", checks=["suite"]))
    assert decision.reason == "end_to_end"
    assert "api" in decision.text and "persistence" in decision.text
    result = policy.evaluate(
        _answer(
            "Partial", status="partial", checks=[], open_issues=["Cannot run browser"]
        )
    )
    assert result.reason == "partial"
    assert "Cannot run browser" in result.text


def test_end_to_end_ignores_uncited_flow_and_accepts_fresh_evidence() -> None:
    policy = EvidenceCompletion(end_to_end=True)
    policy.record("a", "write_file", {"path": "api/routes.py"}, "", False)
    policy.record("b", "write_file", {"path": "client/src/ui.ts"}, "", False)
    for suffix in ("1", "2"):
        policy.record(
            "suite" + suffix, "bash", {"command": "pytest"}, "2 passed", False
        )
        policy.record(
            "flow" + suffix,
            "bash",
            {"command": "npm run test:e2e"},
            "1 passed (1.2s)",
            False,
        )
        if suffix == "1":
            assert (
                policy.evaluate(_answer("Done", checks=["suite1"])).reason
                == "end_to_end"
            )
    decision = policy.evaluate(_answer("Done", checks=["suite2", "flow2"]))
    assert decision.reason == "verified"
    assert decision.flow_checks == ("flow2",)


def test_failed_browser_flow_cannot_be_hidden_by_another_passing_flow() -> None:
    policy = EvidenceCompletion(end_to_end=True)
    policy.record("a", "write_file", {"path": "api/routes.py"}, "", False)
    policy.record("b", "write_file", {"path": "client/src/ui.ts"}, "", False)
    policy.record("browser", "bash", {"command": "npm run test:e2e"}, "1 failed", True)
    policy.record("suite", "bash", {"command": "pytest"}, "2 passed", False)
    policy.record(
        "flow",
        "bash",
        {"command": "pytest tests/e2e/test_flow.py"},
        "1 passed in 0.02s",
        False,
    )
    decision = policy.evaluate(_answer("Done", checks=["suite", "flow"]))
    assert decision.reason == "failed"
    assert "browser" in decision.text
