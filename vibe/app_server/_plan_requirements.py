"""Recognize explicit plan requests and bounded, testable Markdown criteria."""

from __future__ import annotations

from pathlib import PurePosixPath, PureWindowsPath
import re
import unicodedata

from vibe.app_server._requirement_sources import visible_lines

PLAN_REFERENCE_MAX_PROMPT_CHARS = 20_000
PLAN_REFERENCE_MAX_PATH_CHARS = 1_024
_MAX_CWD_CHARS = 4_096
PLAN_CRITERIA_MAX_TEXT_CHARS = 128_000
PLAN_CRITERIA_MAX_COUNT = 16
PLAN_CRITERION_MAX_CHARS = 500

_MARKDOWN_SUFFIXES = (".markdown", ".md")
_TRAILING_PUNCTUATION = ".,;:!?)"
_LEADING_TOKEN_STRIP = "([{\"'‘“`"
_TRAILING_TOKEN_STRIP = ")]}.,;:!?\"'’”`*"
_PROXIMITY_CHARS = 80
_CONTROL_CHAR_BOUNDARY = 32
_LIST_CONTINUATION_INDENT = 2
_DRIVE_RE = re.compile(r"^([A-Za-z]:)(/.*)?$")

_VERB_RE = re.compile(
    r"\b(?:(?:implement(?:a|ar|e|en|ad|emos|es)?|execute|complete|completa|completar|realiza|ejecut(?:a|ar|e))"
    r"|carry\s+out|roll\s+out|follow\s+through"
    r"|llev\w*\s+a\s+cabo|pon\w*\s+en\s+marcha)\b"
)
_NOUN_RE = re.compile(
    r"\b(?:plans?|planes?|phases?|fases?|stages?|etapas?|roadmap|steps?|pasos?)\b"
)
_HINT_RE = re.compile(
    r"(?:read\s+it\s+first|local\s+file|archivo\s+local|leelo\s+primero"
    r"|in\s+this\s+(?:repo|project)|en\s+este\s+(?:repo|proyecto))"
)
_NEGATION_WORDS = {
    "avoid",
    "dont",
    "don't",
    "evita",
    "evites",
    "never",
    "no",
    "not",
    "nunca",
    "tampoco",
}
# The single-quote span refuses a letter before the opening quote and after
# the closing one, so apostrophes inside words ("don't") never open a span.
_SPAN_PATTERNS = (
    re.compile(r"`+([^`\n]+)`+"),
    re.compile(r'"([^"\n]+)"'),
    re.compile(r"“([^”\n]+)”"),
    re.compile(r"(?<![A-Za-zÀ-ÿ])'([^'\n]+)'(?![A-Za-zÀ-ÿ])"),
)
_CRITERIA_HEADING_RE = re.compile(
    r"\b(?:tests?|pruebas?|criterios?|criterion|criteria|acceptance|aceptacion"
    r"|valida\w*|verif\w*|comprob\w*|obligator\w*"
    r"|must\s+pass|deben\s+pasar|debe\s+pasar|checklist"
    r"|casos|caso|cases|case|quality\s+gate|definition of done"
    r"|definicion de (?:terminado|hecho|completado))\b"
)
_PROCESS_HEADING_RE = re.compile(
    r"\b(?:secuencia|sequence|cronograma|timeline|roadmap|milestones?|hitos?)\b"
)
_EXPLICIT_CRITERION_RE = re.compile(
    r"^(?:criterios?|criteria|criterion|acceptance\s+criteria"
    r"|criterios\s+de\s+aceptacion)\b"
)
_ATX_HEADING_RE = re.compile(r"^\s{0,3}(#{1,6})\s+(.+?)\s*$")
_SETEXT_RE = re.compile(r"^\s{0,3}(=+|-+)\s*$")
_LIST_ITEM_RE = re.compile(r"^([ \t]*)(?:[-*+]|\d{1,3}[.)])\s+(.*\S)\s*$")
_TASK_ITEM_RE = re.compile(r"^\[(?: |x|X)\]\s+")
_SEPARATOR_CELL_RE = re.compile(r"^:?-+:?$")
_IMAGE_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_LINK_RE = re.compile(r"\[([^\]]*)\]\([^)]*\)")
_HTML_TAG_RE = re.compile(r"</?[A-Za-z][^>]*>")
_WHITESPACE_RE = re.compile(r"\s+")


def _fold(text: str) -> str:
    unified = (
        text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    )
    decomposed = unicodedata.normalize("NFKD", unified)
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return stripped.lower()


def _is_path_candidate(text: str) -> bool:
    if not text.lower().endswith(_MARKDOWN_SUFFIXES):
        return False
    if any(ch in text for ch in "<>|`") or any(
        ord(ch) < _CONTROL_CHAR_BOUNDARY for ch in text
    ):
        return False
    # A quoted span with spaces is only a path when it contains a separator;
    # otherwise prose like "implement plan.md" would become a candidate.
    return " " not in text or "/" in text or "\\" in text


def _extract_candidates(prompt: str) -> list[str]:
    accepted: list[tuple[int, int, str]] = []
    for pattern in _SPAN_PATTERNS:
        for match in pattern.finditer(prompt):
            start, end = match.span()
            if any(
                start < taken_end and end > taken_start
                for taken_start, taken_end, _ in accepted
            ):
                continue
            core = match[1].strip()
            if _is_path_candidate(core):
                accepted.append((start, end, core.rstrip(_TRAILING_PUNCTUATION)))
    remainder = list(prompt)
    for start, end, _ in accepted:
        for index in range(start, end):
            if remainder[index] != "\n":
                remainder[index] = " "
    candidates = [core for _, _, core in accepted]
    for match in re.finditer(r"\S+", "".join(remainder)):
        core = match[0].lstrip(_LEADING_TOKEN_STRIP).rstrip(_TRAILING_TOKEN_STRIP)
        if _is_path_candidate(core):
            candidates.append(core)
    return list(dict.fromkeys(candidates))


def _normalize_candidate(raw: str, cwd: str) -> str | None:
    value = raw.replace("\\", "/")
    if len(value) > PLAN_REFERENCE_MAX_PATH_CHARS or value.startswith(("~", "//")):
        return None
    path_class = PureWindowsPath if _DRIVE_RE.match(value) else PurePosixPath
    path = path_class(value)
    if path.anchor:
        base = path_class(cwd)
        if not path.is_absolute() or not path.is_relative_to(base):
            return None
        path = path.relative_to(base)
    if (
        not path.suffix
        or any(part.endswith((".", " ")) for part in path.parts)
        or any(char in path.as_posix() for char in '<>:"|*?#')
    ):
        return None
    return path.as_posix()


def _negated(folded: str, verb_start: int) -> bool:
    # Fail closed: a negation word among the five words before the verb
    # suppresses that verb ("do not implement", "no implementes").
    words = re.findall(r"[a-z']+", folded[max(0, verb_start - 48) : verb_start])[-5:]
    return any(word in _NEGATION_WORDS or word.endswith("n't") for word in words)


def _has_implementation_intent(prompt: str, candidates: list[str]) -> bool:
    folded = _fold(prompt)
    verbs = [
        match
        for match in _VERB_RE.finditer(folded)
        if not _negated(folded, match.start())
    ]
    if not verbs:
        return False
    if _NOUN_RE.search(folded) or _HINT_RE.search(folded):
        return True
    spans: list[tuple[int, int]] = []
    for candidate in candidates:
        core = _fold(candidate.strip().rstrip(_TRAILING_PUNCTUATION))
        start = folded.find(core)
        if start >= 0:
            spans.append((start, start + len(core)))
    for verb in verbs:
        for start, end in spans:
            gap = max(start - verb.end(), verb.start() - end, 0)
            if gap <= _PROXIMITY_CHARS and not re.search(
                r"\b(?:update|edit|modify|actualiza|edita|modifica)\b",
                folded[verb.end() : start],
            ):
                return True
    return False


def plan_reference(prompt: str, cwd: str) -> str | None:
    """Return the explicit local Markdown plan a prompt asks to implement.

    The result is a relative POSIX path inside ``cwd``, or ``None`` when the
    prompt does not clearly ask to implement a plan, when several distinct
    Markdown paths are mentioned, or when any mentioned path traverses
    outside ``cwd``. Pure: no disk, network or environment access.
    """
    if len(prompt) > PLAN_REFERENCE_MAX_PROMPT_CHARS or not prompt.strip():
        return None
    if len(cwd) > _MAX_CWD_CHARS or not cwd.strip():
        return None
    prompt = "\n".join(visible_lines(prompt))
    candidates = _extract_candidates(prompt)
    if not candidates:
        return None
    paths = {_normalize_candidate(candidate, cwd) for candidate in candidates}
    if (
        len(paths) != 1
        or None in paths
        or not _has_implementation_intent(prompt, candidates)
    ):
        return None
    return paths.pop()


def _clean_text(text: str) -> str:
    cleaned = _IMAGE_RE.sub("", text)
    cleaned = _LINK_RE.sub(r"\1", cleaned)
    cleaned = _HTML_TAG_RE.sub("", cleaned)
    cleaned = (
        cleaned
        .replace("\\|", "|")
        .replace("**", "")
        .replace("__", "")
        .replace("~~", "")
        .replace("`", "")
    )
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def _append_criterion(results: list[str], seen: set[str], criterion: str) -> None:
    if len(criterion) > PLAN_CRITERION_MAX_CHARS:
        raise ValueError(
            f"criterion has {len(criterion)} chars, above the"
            f" {PLAN_CRITERION_MAX_CHARS} limit; refusing to truncate it silently"
        )
    if criterion in seen:
        return
    if len(results) >= PLAN_CRITERIA_MAX_COUNT:
        raise ValueError(
            f"plan has more than {PLAN_CRITERIA_MAX_COUNT} criteria;"
            " refusing to truncate the list silently"
        )
    seen.add(criterion)
    results.append(criterion)


def _split_table_row(line: str) -> list[str]:
    row = line.strip()
    if row.startswith("|"):
        row = row[1:]
    if row.endswith("|") and not row.endswith("\\|"):
        row = row[:-1]
    return [cell.replace("\\|", "|").strip() for cell in re.split(r"(?<!\\)\|", row)]


def _is_table_separator(line: str | None, columns: int) -> bool:
    if line is None or columns == 0:
        return False
    cells = _split_table_row(line)
    return len(cells) == columns and all(
        _SEPARATOR_CELL_RE.match(cell) for cell in cells
    )


def _table_at(
    lines: list[str], start: int
) -> tuple[list[str], list[list[str]], int] | None:
    header_line = lines[start]
    if "|" not in header_line:
        return None
    header = _split_table_row(header_line)
    if not any(header) or start + 1 >= len(lines):
        return None
    if not _is_table_separator(lines[start + 1], len(header)):
        return None
    rows: list[list[str]] = []
    index = start + 2
    while index < len(lines):
        row_line = lines[index]
        if not row_line.strip() or "|" not in row_line:
            break
        if _ATX_HEADING_RE.match(row_line):
            break
        rows.append(_split_table_row(row_line))
        index += 1
    return header, rows, index


def _section_qualifies(stack: list[tuple[int, str]]) -> bool:
    if not stack:
        return False
    immediate = stack[-1][1]
    # Process sections (sequences, roadmaps) enumerate steps, not criteria,
    # even inside an acceptance section.
    if _PROCESS_HEADING_RE.search(immediate) and not _CRITERIA_HEADING_RE.search(
        immediate
    ):
        return False
    return any(_CRITERIA_HEADING_RE.search(heading) for _, heading in stack)


def _emit_table(
    header: list[str],
    rows: list[list[str]],
    section_qualifies: bool,
    results: list[str],
    seen: set[str],
) -> None:
    header_cleaned = [_clean_text(cell) for cell in header]
    header_folded = _fold(" ".join(header_cleaned))
    if not section_qualifies and not _CRITERIA_HEADING_RE.search(header_folded):
        return
    for row in rows:
        cells = [_clean_text(cell) for cell in row]
        if cells == header_cleaned:
            continue
        parts = [cell for cell in cells if cell]
        if parts:
            _append_criterion(results, seen, " — ".join(parts))


def _indent_of(line: str) -> int:
    return len(line[: len(line) - len(line.lstrip())].expandtabs(4))


class _CriterionScanner:
    def __init__(self, lines: list[str]) -> None:
        self._lines = lines
        self._results: list[str] = []
        self._seen: set[str] = set()
        self._stack: list[tuple[int, str]] = []
        self._pending_text: str | None = None
        self._pending_ok = False
        self._index = 0

    def run(self) -> list[str]:
        while self._index < len(self._lines):
            line = self._lines[self._index]
            if not line.strip() or line.lstrip().startswith(">"):
                self._flush()
                self._index += 1
                continue
            heading = _ATX_HEADING_RE.match(line)
            if heading is not None:
                self._flush()
                title = re.sub(r"\s+#+\s*$", "", heading[2])
                self._push_heading(len(heading[1]), title)
                self._index += 1
                continue
            level = self._setext_level(line)
            if level is not None:
                self._flush()
                self._push_heading(level, line.strip())
                self._index += 2
                continue
            table = _table_at(self._lines, self._index) if "|" in line else None
            if table is not None:
                self._flush()
                _emit_table(
                    table[0],
                    table[1],
                    _section_qualifies(self._stack),
                    self._results,
                    self._seen,
                )
                self._index = table[2]
                continue
            item = _LIST_ITEM_RE.match(line)
            if item is not None:
                self._start_item(item[2])
                continue
            if (
                self._pending_text is not None
                and _indent_of(line) >= _LIST_CONTINUATION_INDENT
            ):
                self._pending_text = f"{self._pending_text} {line.strip()}"
                self._index += 1
                continue
            self._flush()
            self._index += 1
        self._flush()
        return self._results

    def _flush(self) -> None:
        if self._pending_text is not None and self._pending_ok:
            cleaned = _clean_text(self._pending_text)
            if cleaned:
                _append_criterion(self._results, self._seen, cleaned)
        self._pending_text = None
        self._pending_ok = False

    def _push_heading(self, level: int, title: str) -> None:
        while self._stack and self._stack[-1][0] >= level:
            self._stack.pop()
        self._stack.append((level, _fold(_clean_text(title))))

    def _setext_level(self, line: str) -> int | None:
        if "|" in line or _LIST_ITEM_RE.match(line):
            return None
        following = (
            self._lines[self._index + 1] if self._index + 1 < len(self._lines) else None
        )
        if following is None:
            return None
        match = _SETEXT_RE.match(following)
        if match is None:
            return None
        return 1 if match[1].startswith("=") else 2

    def _start_item(self, raw_content: str) -> None:
        self._flush()
        content = _TASK_ITEM_RE.sub("", raw_content)
        self._pending_text = content
        self._pending_ok = _section_qualifies(self._stack) or bool(
            _EXPLICIT_CRITERION_RE.search(_fold(_clean_text(content)))
        )
        self._index += 1


def plan_criteria(text: str) -> list[str]:
    """Extract explicit acceptance criteria from Markdown plan text.

    Collects rows of test/validation tables and list items under
    test/criteria headings (English and Spanish), plus list items that
    explicitly start with a criterion label. Fenced code and narrative
    prose are skipped. Pure: no disk, network or environment access.

    Raises:
        ValueError: If ``text`` exceeds ``PLAN_CRITERIA_MAX_TEXT_CHARS``,
            if more than ``PLAN_CRITERIA_MAX_COUNT`` criteria are found, or
            if one criterion exceeds ``PLAN_CRITERION_MAX_CHARS``. Nothing
            is ever truncated silently.
    """
    if len(text) > PLAN_CRITERIA_MAX_TEXT_CHARS:
        raise ValueError(
            f"plan text has {len(text)} chars, above the"
            f" {PLAN_CRITERIA_MAX_TEXT_CHARS} limit;"
            " refusing to truncate it silently"
        )
    lines = visible_lines(text.lstrip("\ufeff"))
    return _CriterionScanner(lines).run()
