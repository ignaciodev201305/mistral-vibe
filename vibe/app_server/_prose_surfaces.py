"""Explicit public-text adapters. Never import the inspected project."""

from __future__ import annotations

import ast
from pathlib import Path
import re

_MAX_LINE = 8192
_TWO_COLUMN_PARTS = 4


def document_type(path: Path) -> str | None:
    ext = path.suffix.casefold()
    if ext in {".md", ".markdown", ".mdx"}:
        return "md"
    if path.parts[0] == ".github" and ext in {".yaml", ".yml"}:
        return "yaml"
    if path.parts[0] in {"docs", "examples"} and ext == ".txt":
        return "txt"
    if path.name in {"cli.py", "__main__.py"} and not {
        "tests",
        "vendor",
        "node_modules",
    }.intersection(path.parts):
        return "help"
    return None


def inspect_document(name: str, text: str) -> list[tuple[int, str]]:
    from vibe.app_server._prose_audit import audit_text

    kind = document_type(Path(name))
    if kind is None:
        return [(1, "unsupported format")]
    if any(len(line) > _MAX_LINE for line in text.splitlines()):
        return [(1, "line too long for safe analysis")]
    if kind == "help":
        return _help(text)
    if kind == "md" and name.startswith("docs/i18n/"):
        text = _glossary_source(text)
    # Locale exceptions belong to the inventory, including English docs/en/.
    findings = audit_text("document." + kind, text)
    if kind == "md":
        for number, line in enumerate(text.splitlines(), 1):
            for phrase in re.findall(r"`([A-Za-zÁÉÍÓÚáéíóúñÑ ]{6,120}):`", line):
                if len(phrase.split()) > 1 and audit_text("label.txt", phrase):
                    findings.append((number, "review Spanish section label"))
                    break
    return sorted(findings)


def _help(text: str) -> list[tuple[int, str]]:
    from vibe.app_server._prose_audit import audit_text

    try:
        module = ast.parse(text)
    except (SyntaxError, RecursionError, ValueError):
        return [(1, "unparsed Python CLI")]
    issues = []
    for call in ast.walk(module):
        if not isinstance(call, ast.Call):
            continue
        for kw in call.keywords:
            if kw.arg not in {"help", "epilog", "description", "short_help"}:
                continue
            if isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                if audit_text("help.txt", kw.value.value):
                    issues.append((kw.lineno, "review Spanish CLI text"))
            else:
                issues.append((kw.lineno, "dynamic CLI text requires review"))
    return issues


def _glossary_source(text: str) -> str:
    """Keep source cells and line numbers in approved bilingual term tables."""
    lines = text.split("\n")
    header = re.compile(r"\s*\|\s*English\s*\|\s*Approved Spanish\s*\|\s*", re.I)
    separator = re.compile(r"\s*\|(?:\s*:?-{3,}:?\s*\|){2}\s*")
    for index, line in enumerate(lines[:-1]):
        if not header.fullmatch(line) or not separator.fullmatch(lines[index + 1]):
            continue
        for row in range(index + 2, len(lines)):
            cells = lines[row].strip().split("|")
            if len(cells) != _TWO_COLUMN_PARTS or cells[0] or cells[-1]:
                break
            if cells[1].strip() and re.fullmatch(r"[\w -]{1,60}", cells[2]):
                lines[row] = f"|{cells[1]}| |"
    return "\n".join(lines)
