"""Prefer explicit acceptance sections. Otherwise use lists, then prose, outside instruction sections."""

from __future__ import annotations

import re
import unicodedata

_ACCEPTANCE_PHRASES = (
    "criterios de aceptacion",
    "criterio de aceptacion",
    "condiciones de aceptacion",
    "definicion de completado",
    "definicion de hecho",
    "definicion de terminado",
    "acceptance criteria",
    "acceptance criterion",
    "acceptance conditions",
    "criteria for acceptance",
    "definition of done",
    "completion criteria",
    "criteria for completion",
    "success criteria",
)
_INSTRUCTION_PHRASES = ("instruccion", "instruction")
_FENCE_RE = re.compile(r"^\s{0,3}(`{3,}|~{3,})")
_ATX_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*$")
_SETEXT_RE = re.compile(r"^(=+|-+)\s*$")
_BOLD_RE = re.compile(r"^\*\*(.+?)\*\*:?\.?$")
_BULLET_RE = re.compile(r"^\s*[-*+]\s+(.*\S)\s*$")
_NUMBERED_ITEM_RE = re.compile(r"^\s*\d{1,3}[.)]\s+(.*\S)\s*$")
_CHECKBOX_RE = re.compile(r"^\[[ xX]\]\s+")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
_WHITESPACE_RE = re.compile(r"\s+")
_HEADING_NUMBER_RE = re.compile(r"^\d{1,3}[.)]\s+")
_MAX_FALLBACK_ITEMS = 8

_Heading = tuple[int, int, str]


def extract_requirements(prompt: str, *, explicit_only: bool = False) -> dict[str, str]:
    lines = visible_lines(prompt)
    headings, skipped = _headings(lines)
    sections: list[list[str]] = []
    for pos, (index, _level, text) in enumerate(headings):
        if _is_acceptance(text):
            end = _section_end(headings, pos, len(lines))
            sections.append(_content(lines, range(index + 1, end), skipped))
    items: list[str] = []
    for section in sections:
        items.extend(_list_items(section) or _prose_sentences(section))
    if not items and not explicit_only:
        items = _fallback_items(lines, headings, skipped)
    return {f"R{position + 1}": item for position, item in enumerate(items)}


def _fallback_items(
    lines: list[str], headings: list[_Heading], skipped: set[int]
) -> list[str]:
    excluded: set[int] = set()
    for pos, (index, _level, text) in enumerate(headings):
        if _is_instruction(text) and not _is_acceptance(text):
            end = _section_end(headings, pos, len(lines))
            excluded.update(range(index, end))
    omitted = skipped | excluded
    document = [line for i, line in enumerate(lines) if i not in omitted]
    items = _list_items(document)
    resolved = items if items else _prose_sentences(document)
    return resolved[:_MAX_FALLBACK_ITEMS]


def visible_lines(prompt: str) -> list[str]:
    visible: list[str] = []
    fence: str | None = None
    for line in prompt.splitlines():
        match = _FENCE_RE.match(line)
        if fence is None and match is not None:
            fence = match.group(1)
            visible.append("")
        elif fence is not None:
            visible.append("")
            if (
                match is not None
                and match.group(1)[0] == fence[0]
                and len(match.group(1)) >= len(fence)
            ):
                fence = None
        else:
            visible.append(line)
    return visible


def _headings(lines: list[str]) -> tuple[list[_Heading], set[int]]:
    headings: list[_Heading] = []
    skipped: set[int] = set()
    index = 0
    while index < len(lines):
        line = lines[index]
        atx = _ATX_RE.match(line)
        if atx is not None:
            text = atx.group(2).strip().rstrip("#").rstrip()
            headings.append((index, len(atx.group(1)), text))
            skipped.add(index)
            index += 1
            continue
        if _is_setext(lines, index):
            underline = lines[index + 1]
            level = 1 if underline.strip().startswith("=") else 2
            headings.append((index, level, line.strip()))
            skipped.update({index, index + 1})
            index += 2
            continue
        bold = _BOLD_RE.match(line.strip())
        if bold is not None and _is_acceptance(bold.group(1)):
            headings.append((index, 2, bold.group(1)))
            skipped.add(index)
        index += 1
    return headings, skipped


def _is_setext(lines: list[str], index: int) -> bool:
    if not lines[index].strip() or index + 1 >= len(lines):
        return False
    if _list_item_text(lines[index]) is not None:
        return False
    return _SETEXT_RE.match(lines[index + 1]) is not None


def _section_end(headings: list[_Heading], pos: int, total: int) -> int:
    level = headings[pos][1]
    for offset in range(pos + 1, len(headings)):
        index, other_level, _text = headings[offset]
        if other_level <= level:
            return index
    return total


def _content(lines: list[str], span: range, skipped: set[int]) -> list[str]:
    return [lines[i] for i in span if i not in skipped]


def _fold(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text)
    folded = "".join(c for c in decomposed if not unicodedata.combining(c))
    folded = folded.casefold().replace("*", "").replace("`", "")
    folded = _HEADING_NUMBER_RE.sub("", folded.strip())
    return _WHITESPACE_RE.sub(" ", folded).strip().rstrip(":").strip()


def _is_acceptance(text: str) -> bool:
    folded = _fold(text)
    return any(phrase in folded for phrase in _ACCEPTANCE_PHRASES)


def _is_instruction(text: str) -> bool:
    folded = _fold(text)
    return any(phrase in folded for phrase in _INSTRUCTION_PHRASES)


def _list_item_text(line: str) -> str | None:
    match = _BULLET_RE.match(line) or _NUMBERED_ITEM_RE.match(line)
    if match is None:
        return None
    return _CHECKBOX_RE.sub("", match.group(1).strip())


def _list_items(lines: list[str]) -> list[str]:
    items: list[str] = []
    current: list[str] = []

    def flush() -> None:
        if current:
            text = " ".join(current)
            if text:
                items.append(text)
            current.clear()

    for line in lines:
        if not line.strip():
            flush()
            continue
        item = _list_item_text(line)
        if item is not None:
            flush()
            current.append(item)
        elif current:
            current.append(line.strip())
    flush()
    return items


def _prose_sentences(lines: list[str]) -> list[str]:
    sentences: list[str] = []
    paragraph: list[str] = []

    def flush() -> None:
        if not paragraph:
            return
        text = _WHITESPACE_RE.sub(" ", " ".join(paragraph)).strip()
        for fragment in _SENTENCE_RE.split(text):
            fragment = fragment.strip()
            if fragment and not fragment.endswith(":") and _has_alnum(fragment):
                sentences.append(fragment)

    for line in lines:
        if line.strip():
            paragraph.append(line.strip())
        else:
            flush()
            paragraph.clear()
    flush()
    return sentences


def _has_alnum(text: str) -> bool:
    return any(character.isalnum() for character in text)
