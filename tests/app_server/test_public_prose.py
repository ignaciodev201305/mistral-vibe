from __future__ import annotations

import os
from pathlib import Path
import subprocess

import pytest

from vibe.app_server._evidence_completion import Decision
from vibe.app_server._public_prose import Audit, ProseGate, history, requested, verify

_EN = "Read the complete installation guide before running the tests."
_ES = "Para ejecutar las pruebas, instala primero las dependencias del proyecto."


def git(root: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.name=Test", "-c", "user.email=test@example.org", *args],
        cwd=root,
        check=True,
    )


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    git(tmp_path, "init", "-q")
    (tmp_path / "README.md").write_text(_EN)
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-qm", "docs: add guide")
    monkeypatch.setenv("VIBE_PUBLIC_PROSE", "enforce")
    monkeypatch.setenv("VIBE_PUBLIC_PROSE_ROOT", str(tmp_path))
    return tmp_path


def test_prefix_cannot_certify_skill(repo: Path) -> None:
    skill = repo / "SKILL.md"
    prefix = "---\nname: council\ndescription: Consult the agent council"
    skill.write_text(prefix + "\n---\n" + _EN + "\n" + _ES)
    assert skill.read_text().startswith(prefix)
    result = verify(repo, Audit())
    assert result.scanned == 2
    assert "SKILL.md" in result.summary()
    assert result.issues
    skill.write_text(prefix + "\n---\n" + _EN)
    assert not verify(repo, Audit()).issues


def test_distinguish_snapshots(repo: Path) -> None:
    path = repo / "README.md"
    path.write_text(_ES)
    git(repo, "add", ".")
    path.write_text(_EN)
    assert verify(repo, Audit(), "index").issues
    assert not verify(repo, Audit()).issues
    assert not verify(repo, Audit(), "head").issues
    git(repo, "commit", "-qm", "docs: update guide")
    assert verify(repo, Audit(), "head").issues
    assert not verify(repo, Audit()).issues


def test_same_size_timestamp_and_removed_path(repo: Path) -> None:
    path = repo / "README.md"
    path.write_text(_EN.ljust(100))
    git(repo, "add", ".")
    gate = ProseGate.start(str(repo), "/github-standard migrate")
    assert gate
    initial = gate.check()
    assert not initial.issues
    old = path.stat()
    path.write_text(_ES.ljust(100))
    os.utime(path, ns=(old.st_atime_ns, old.st_mtime_ns))
    changed = gate.check()
    assert changed.issues and changed.manifest != initial.manifest
    git(repo, "mv", "README.md", "Guide.md")
    (repo / "Guide.md").write_text(_EN)
    assert "removed" in gate.check().summary()


@pytest.mark.parametrize(
    "data",
    [b"", b"\x00", b"\xff", b"a" * 1_000_001],
    ids=["empty", "binary", "encoding", "large"],
)
def test_incomplete_scan(repo: Path, data: bytes) -> None:
    (repo / "bad.md").write_bytes(data)
    result = verify(repo, Audit())
    assert result.issues and result.scanned == 1 and len(result.manifest) == 2


def test_symlink_and_localization(repo: Path) -> None:
    (repo / "README.es.md").write_text(_ES)
    assert not verify(repo, Audit()).issues
    (repo / "outside.md").symlink_to(repo.parent / "outside.md")
    result = verify(repo, Audit())
    assert result.issues and result.excluded == 1


def test_activation(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert not requested("/github-standard only commit history")
    assert not requested("Explain /github-standard")
    assert not requested("/github-standardish")
    assert requested("$github-standard migrate")
    assert not ProseGate.start(str(repo.parent), "/github-standard")
    monkeypatch.delenv("VIBE_PUBLIC_PROSE_ROOT")
    assert not ProseGate.start(str(repo), "/github-standard")


def test_no_false_success_or_repeated_retry(repo: Path) -> None:
    gate = ProseGate.start(str(repo), "/github-standard aplica")
    assert gate
    (repo / "README.md").write_text(_ES)
    decision = Decision("replace", "PASS verified", "verified")
    assert gate.apply(decision, gate.check()).action == "retry"
    final = gate.apply(decision, gate.check())
    assert "PASS" not in final.text and "parcial" in final.text
    partial = Decision("replace", "Missing tests", "partial")
    assert "Missing tests" in gate.apply(partial, gate.check()).text
    gate.mode = "observe"
    assert gate.apply(decision, gate.check()) == decision


def test_audit_english_directory_and_keep_authorized_locale(repo: Path) -> None:
    for lang in ["en", "es"]:
        folder = repo / "docs" / lang
        folder.mkdir(parents=True)
        (folder / "install.md").write_text(_ES)
    result = verify(repo, Audit())
    assert result.excluded == 1
    assert "docs/en/install.md" in result.summary()
    assert "docs/es/install.md" not in result.summary()


def test_readonly_does_not_request_edits(repo: Path) -> None:
    gate = ProseGate.start(str(repo), "/github-standard audit only")
    assert gate
    result = gate.apply(
        Decision("accept", "All clear", "no_edit"), Audit(issues=("problem",))
    )
    assert result.action == "replace"
    assert "problem" in result.text and "All clear" not in result.text


def test_repaired_turn_gets_new_proof(repo: Path) -> None:
    gate = ProseGate.start(str(repo), "/github-standard migrate")
    assert gate
    path = repo / "README.md"
    path.write_text(_ES)
    decision = Decision("replace", "Final", "verified")
    assert gate.apply(decision, gate.check()).action == "retry"
    path.write_text(_EN)
    final = gate.apply(decision, gate.check())
    assert final.reason == "verified" and "1/1" in final.text


@pytest.mark.parametrize(
    "name",
    [
        ".github/ISSUE_TEMPLATE/issue.yml",
        "docs/example.txt",
        "tools/cli.py",
        "skills/example/SKILL.md",
    ],
)
def test_extra_surfaces(repo: Path, name: str) -> None:
    path = repo / name
    path.parent.mkdir(parents=True, exist_ok=True)
    data = _ES
    if name.endswith(".py"):
        data = f'parser.add_argument("--context", help="{_ES}")'
    if name.endswith(".yml"):
        data = f'description: "{_ES}"'
    if name.endswith(".md"):
        data = "Use the following section:\n- `Qué se quiere decidir:` decision."
    path.write_text(data)
    assert name in verify(repo, Audit()).summary()


def test_history_is_scoped_and_inspects_body(repo: Path) -> None:

    git(repo, "commit", "--allow-empty", "-qm", "docs: update guide", "-m", _ES)
    assert history(repo, "HEAD~1..HEAD").issues
    assert not history(repo, "HEAD~1").issues
    assert history(repo, "--all").issues
    assert not verify(repo, Audit()).issues


def test_bilingual_exception_is_limited_to_translation_cells(repo: Path) -> None:
    path = repo / "docs/i18n/terms.md"
    path.parent.mkdir(parents=True)
    table = "| English | Approved Spanish |\n| --- | --- |\n| build | compilación |\n"
    path.write_text(table)
    assert not verify(repo, Audit()).issues
    path.write_text(table + "| Para ejecutar las pruebas | ejemplo |\n\n" + _ES)
    result = verify(repo, Audit())
    assert any(":4 " in issue for issue in result.issues)
    assert any(":6 " in issue for issue in result.issues)
