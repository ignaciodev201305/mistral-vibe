"""Deterministic, bounded invariant extraction and verification tracking."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
import re
from typing import Literal, TypedDict
import unicodedata

from vibe.app_server._check_observation import CheckKind, CheckObservation
from vibe.app_server._cross_component import (
    classify_component,
    is_test_path,
    normalize_path,
)

InvariantStatus = Literal["pending", "verified", "unverified", "violated"]


class InvariantSummary(TypedDict):
    invariants: list[dict[str, object]]
    relevant_ids: list[str]
    unverified_ids: list[str]
    violated_ids: list[str]


@dataclass(frozen=True)
class Invariant:
    id: str
    text: str
    category: str
    keywords: frozenset[str]
    match_terms: frozenset[str]
    components: frozenset[str]
    conditions: tuple[frozenset[str], ...] = ()


_EDIT_TOOLS = frozenset({"write_file", "edit", "search_replace"})

_MAX_INVARIANTS = 12
_MAX_TEXT_CHARS = 240
_MAX_KEYWORDS = 12
_MAX_COMPONENTS = 16
_MAX_EDITED_TOKENS = 128
_MAX_CHECKS = 16
_MAX_OUTPUT_SAMPLE = 8_000
_MIN_KEYWORD_LEN = 4
_MIN_STEM_TOKEN_LEN = 5
_MIN_GENERIC_OVERLAP = 2
_MIN_PATH_TOKEN_LEN = 2

_FENCE_RE = re.compile(r"^\s{0,3}(`{3,}|~{3,})")
_ATX_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*$")
_BOLD_HEADING_RE = re.compile(r"^\*\*(.+?)\*\*:?\.?$")
_BULLET_RE = re.compile(r"^\s*[-*+]\s+(.*\S)\s*$")
_NUMBERED_RE = re.compile(r"^\s*\d{1,3}[.)]\s+(.*\S)\s*$")
_CHECKBOX_RE = re.compile(r"^\[[ xX]\]\s+")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
_WHITESPACE_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"[a-z0-9_]+")
_SUBTOKEN_RE = re.compile(r"[a-z0-9]+")
_INVARIANT_ID_RE = re.compile(r"(?<![A-Za-z0-9])I([1-9]\d?)(?![A-Za-z0-9])")

_INVARIANT_SECTION_PHRASES = (
    "invariants",
    "invariant",
    "invariantes",
    "invariante",
    "guarantees",
    "garantias",
    "non-negotiable",
    "non negotiable",
    "no negociables",
    "constraints",
    "restricciones",
    "architectural rules",
    "reglas arquitectonicas",
    "behavioral rules",
    "must preserve",
    "debe preservar",
)

_CATEGORY_PATTERNS: tuple[tuple[str, re.Pattern[str], frozenset[str]], ...] = (
    (
        "atomicity",
        re.compile(
            r"\b(?:atomic|atomicity|atomicidad|atomic[oa]s?|all[- ]or[- ]nothing|"
            r"todo o nada|rollback|transaccional\w*|transactional)\b"
        ),
        frozenset({
            "atomic",
            "rollback",
            "transact",
            "transacc",
            "rolls_back",
            "roll_back",
            "all_or_nothing",
            "todo_o_nada",
            "reversion",
        }),
    ),
    (
        "isolation",
        re.compile(
            r"\b(?:isolation|isolate[sd]?|aislamiento|aislar|aislad[oa]s?|"
            r"cross[- ]?tenant|tenant isolation|sandbox\w*|sin filtrar)\b"
        ),
        frozenset({"isolat", "aisl", "tenant", "sandbox", "leak"}),
    ),
    (
        "compatibility",
        re.compile(
            r"\b(?:backwards?[- ]?compatib\w*|retrocompatib\w*|compatibilidad|"
            r"compatible\w*|no breaking change\w*|no regression\w*|sin regresion\w*|"
            r"preserve existing|preservar existente\w*|mantener compatib\w*)\b"
        ),
        frozenset({
            "compat",
            "regress",
            "retrocompat",
            "breaking",
            "preserv",
            "legacy",
            "existing",
            "backward",
            "fallback",
        }),
    ),
    (
        "idempotency",
        re.compile(
            r"\b(?:idempoten\w*|retry[- ]?safe|safe to retry|reintento seguro|"
            r"sin duplicar|no duplicate\w*|without duplicating)\b"
        ),
        frozenset({"idempoten", "duplicat", "duplicar", "retry_safe", "safe_to_retry"}),
    ),
    (
        "concurrency",
        re.compile(
            r"\b(?:thread[- ]?safe\w*|concurrency[- ]?safe|race[- ]?free|"
            r"race condition\w*|condicion(?:es)? de carrera|no race\w*|"
            r"sin carrera\w*|deadlock[- ]?free|sin deadlock\w*|lock[- ]?free|"
            r"serializab\w*)\b"
        ),
        frozenset({"thread", "race", "deadlock", "concurren", "serializ"}),
    ),
    (
        "data_integrity",
        re.compile(
            r"\b(?:sin perder\w*|sin perdida\w*|no data loss|never lose|"
            r"nunca perder|no silent loss|sin corrupcion|no corruption|"
            r"preserve data|preservar datos|durabil\w*|durabilidad|"
            r"consistent state|estado consistente|consistencia)\b"
        ),
        frozenset({
            "loss",
            "lose",
            "lost",
            "perder",
            "perdida",
            "corrupt",
            "durab",
            "consisten",
            "preserv",
            "retain",
            "persist",
            "intact",
        }),
    ),
    (
        "security",
        re.compile(
            r"\b(?:never leak|nunca filtrar|no secret\w*|sin secretos|"
            r"prevent injection|evitar inyeccion|never bypass|"
            r"nunca omitir.*permis\w*|nunca saltear|no leak\w*)\b"
        ),
        frozenset({
            "secret",
            "leak",
            "inject",
            "bypass",
            "sanitiz",
            "filtrar",
            "redact",
            "mask",
            "forbid",
            "deny",
            "auth",
            "permis",
            "escape",
        }),
    ),
    (
        "constraint",
        re.compile(
            r"\b(?:must never|must always|should never|should always|"
            r"never\s+\w+|always\s+(?:preserve|keep|maintain|validate|check|"
            r"enforce|return|close|release|clean|sanitize|escape|verify|ensure|"
            r"require)|guarantee(?:s|d)?|do not\s+(?:break|lose|drop|mutate|"
            r"overwrite|expose|leak|skip|bypass|corrupt|delete)|"
            r"don't\s+(?:break|lose|drop|mutate|overwrite|expose|leak|skip|"
            r"bypass|corrupt|delete)|invariant|no\s+(?:stale|silent|partial)\s+"
            r"(?:state|loss|writes?|reads?|corruption)|"
            r"nunca|jamas|siempre|debe(?:n)?\s+(?:preservar|mantener|garantizar|"
            r"asegurar|validar|respetar|cumplir|ser)|no debe(?:n)?|no puede(?:n)?|"
            r"no romper|sin\s+(?:romper|perder|duplicar|corromper|exponer|filtrar|"
            r"alterar|regresion(?:es)?)|invariante)\b"
        ),
        frozenset(),
    ),
)

_COMPONENT_WORDS: dict[str, str] = {
    "api": "api",
    "route": "api",
    "routes": "api",
    "router": "api",
    "endpoint": "api",
    "endpoints": "api",
    "service": "services",
    "services": "services",
    "persistence": "persistence",
    "database": "persistence",
    "db": "persistence",
    "repo": "persistence",
    "repository": "persistence",
    "repositories": "persistence",
    "storage": "persistence",
    "migration": "persistence",
    "migrations": "persistence",
    "client": "client",
    "clients": "client",
    "frontend": "client",
    "cli": "cli",
    "tui": "cli",
    "desktop": "desktop",
    "harness": "harness",
    "core": "core",
    "app_server": "app_server",
    "auth": "auth",
    "config": "config",
    "schema": "contracts",
    "schemas": "contracts",
    "contract": "contracts",
    "contracts": "contracts",
    "protocol": "contracts",
    "protocols": "contracts",
}

_STOPWORDS = frozenset({
    "that",
    "this",
    "with",
    "from",
    "have",
    "will",
    "must",
    "should",
    "never",
    "always",
    "when",
    "while",
    "without",
    "across",
    "after",
    "before",
    "into",
    "only",
    "also",
    "does",
    "make",
    "sure",
    "keep",
    "every",
    "each",
    "all",
    "none",
    "para",
    "como",
    "pero",
    "esta",
    "este",
    "estos",
    "estas",
    "sobre",
    "entre",
    "hacia",
    "debe",
    "deben",
    "puede",
    "pueden",
    "nunca",
    "siempre",
    "jamas",
    "todo",
    "todos",
    "todas",
    "ante",
    "bajo",
    "desde",
    "hasta",
    "unos",
    "unas",
    "solo",
    "mas",
    "que",
    "los",
    "las",
    "una",
    "uno",
    "por",
    "con",
    "sin",
    "ser",
    "are",
    "and",
    "the",
    "not",
    "for",
    "you",
    "your",
    "our",
    "its",
    "any",
    "been",
    "being",
    "remain",
    "stay",
    "maintains",
    "maintain",
    "preserve",
    "preserves",
    "preservar",
    "mantener",
    "garantizar",
    "asegurar",
    "existing",
    "existente",
    "existentes",
    "writes",
    "write",
    "reads",
    "read",
    "data",
    "datos",
    "error",
    "errors",
    "errores",
    "result",
    "results",
    "state",
    "estado",
    "code",
    "changes",
    "change",
    "behavior",
})

_GENERIC_VIOLATION_RE = re.compile(
    r"\b(?:invariant(?:s)?[ _-]*(?:violat(?:ed|ion)|fail(?:ed|ure)?|broken)|"
    r"violat(?:ed|ion) of invariant|invariante[s]? violad[oa]s?|"
    r"violacion(?:es)? de invariante[s]?)\b"
)

_ID_VIOLATION_NEAR_RE = re.compile(
    r"(?:(?<![a-z0-9])i([1-9]\d?)(?![a-z0-9])[^.\n]{0,40}\b(?:violat\w*|broken|"
    r"fail(?:ed|ure)?|contradict\w*|incumpl\w*|rot[oa]|no verificad\w*|"
    r"unverified|not verified)\b|"
    r"\b(?:violat\w*|broken|fail(?:ed|ure)?|contradict\w*|incumpl\w*|rot[oa]|"
    r"no verificad\w*|unverified|not verified)\b[^.\n]{0,40}"
    r"(?<![a-z0-9])i([1-9]\d?)(?![a-z0-9]))",
    re.IGNORECASE,
)

_DRAFT_NEGATION_RE = re.compile(
    r"\b(?:violat(?:es?|ed|ion)|brok(?:e|en)|break(?:s|ing)?|"
    r"contradict(?:s|ed)?|compromis(?:es?|ed)|"
    r"not (?:preserved|maintained|guaranteed|atomic|idempotent|thread[- ]?safe|"
    r"backwards?[- ]?compatib\w*|isolated|verified)|"
    r"no longer (?:atomic|idempotent|thread[- ]?safe|backwards?[- ]?compatib\w*|"
    r"isolated)|romp(?:e|i[oa])|viol(?:a|o|acion)|incumpl(?:e|ido)|"
    r"no (?:es|queda|garantiza|preserva|mantiene) "
    r"(?:atomic\w*|idempoten\w*|aisl\w*|compatib\w*|consisten\w*)|"
    r"pued(?:e|en) perder|could lose|may lose|loses data|drops data)\b"
)

# Workflow instructions about the agent's own process (commits, pushes, file
# formats) describe how to work, not invariants of the code under change.
# They fold to accent-free lowercase text, so accents never reach this regex.
_OPERATIONAL_RE = re.compile(
    r"\bno\s+hagas?\s+(?:commit\w*|push\w*)\b"
    r"|\bno\s+(?:commite\w*|comite\w*|commit\w*)\b"
    r"|\bno\s+push\b"
    r"|\bsin\s+(?:commits?\b|push\b|commite\w*)"
    r"|\bwithout\s+(?:committing|commits?\b|pushing|commit\b|push\b)"
    r"|\bdo\s+not\s+(?:commit\w*|push\w*)\b"
    r"|\bdon't\s+(?:commit\w*|push\w*)\b"
    r"|\bnever\s+(?:commit\w*|push\w*)\b"
    r"|\bno\s+(?:crees|crear)\b[^.!?]{0,60}\.md\b"
    r"|\bdo\s+not\s+create\b[^.!?]{0,60}\.md\b"
)

# Bounded ES->EN technical vocabulary so a Spanish invariant can be credited
# by an English-named check (and vice versa through stemming). Keys are folded.
_ES_EN_KEYWORDS: dict[str, str] = {
    "grafo": "graph",
    "estudio": "study",
    "sesion": "session",
    "flujo": "flow",
    "prueba": "test",
    "registro": "record",
    "archivo": "file",
    "comando": "command",
    "orden": "order",
    "respuesta": "response",
    "permiso": "permission",
    "usuario": "user",
    "esquema": "schema",
    "paquete": "package",
    "hilo": "thread",
    "cola": "queue",
    "reintento": "retry",
    "limite": "limit",
    "ventana": "window",
    "contexto": "context",
    "agente": "agent",
    "herramienta": "tool",
    "mensaje": "message",
    "memoria": "memory",
    "contrato": "contract",
    "modelo": "model",
    "servidor": "server",
    "cliente": "client",
    "politica": "policy",
    "regla": "rule",
    "evidencia": "evidence",
    "verificacion": "verif",
    "bloqueo": "lock",
    "prefijo": "prefix",
    "sufijo": "suffix",
    "ruta": "path",
    "directorio": "dir",
    "omitida": "skip",
    "vacio": "empty",
    "cache": "cache",
    "prompt": "prompt",
}


def _keyword_stem(token: str) -> str:
    if len(token) >= _MIN_STEM_TOKEN_LEN and token.endswith("es"):
        return token[:-2]
    if len(token) >= _MIN_STEM_TOKEN_LEN and token.endswith("s"):
        return token[:-1]
    return token


def _fold(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text)
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return _WHITESPACE_RE.sub(" ", stripped.casefold()).strip()


def _visible_lines(prompt: str) -> list[str]:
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


def _is_invariant_heading(text: str) -> bool:
    folded = _fold(text).replace("*", "").replace("`", "").rstrip(":").strip()
    return any(phrase in folded for phrase in _INVARIANT_SECTION_PHRASES)


def _list_item_text(line: str) -> str | None:
    match = _BULLET_RE.match(line) or _NUMBERED_RE.match(line)
    if match is None:
        return None
    return _CHECKBOX_RE.sub("", match.group(1).strip())


def _extract_candidates(lines: list[str]) -> tuple[list[str], set[int]]:
    headings: list[tuple[int, int, str]] = []
    heading_lines: set[int] = set()
    for index, line in enumerate(lines):
        atx = _ATX_RE.match(line)
        if atx is not None:
            headings.append((index, len(atx.group(1)), atx.group(2).strip()))
            heading_lines.add(index)
            continue
        bold = _BOLD_HEADING_RE.match(line.strip())
        if bold is not None and _is_invariant_heading(bold.group(1)):
            headings.append((index, 2, bold.group(1).strip()))
            heading_lines.add(index)

    explicit: list[str] = []
    explicit_lines: set[int] = set()
    for pos, (start, level, title) in enumerate(headings):
        if not _is_invariant_heading(title):
            continue
        end = len(lines)
        for next_start, next_level, _next_title in headings[pos + 1 :]:
            if next_level <= level:
                end = next_start
                break
        section = [lines[i] for i in range(start + 1, end) if i not in heading_lines]
        explicit_lines.update(range(start, end))
        explicit.extend(_items_or_sentences(section))

    general_lines = [
        line
        for index, line in enumerate(lines)
        if index not in heading_lines and index not in explicit_lines
    ]
    candidates = list(explicit)
    forced_count = len(explicit)
    candidates.extend(_items_or_sentences(general_lines))
    return candidates, set(range(forced_count))


def _items_or_sentences(lines: list[str]) -> list[str]:
    items: list[str] = []
    current_list: list[str] = []
    paragraph: list[str] = []

    def flush_list() -> None:
        if current_list:
            text = _WHITESPACE_RE.sub(" ", " ".join(current_list)).strip()
            if text:
                items.append(text)
            current_list.clear()

    def flush_paragraph() -> None:
        if not paragraph:
            return
        text = _WHITESPACE_RE.sub(" ", " ".join(paragraph)).strip()
        for fragment in _SENTENCE_RE.split(text):
            cleaned = fragment.strip()
            if cleaned and not cleaned.endswith(":"):
                items.append(cleaned)
        paragraph.clear()

    for line in lines:
        if not line.strip():
            flush_list()
            flush_paragraph()
            continue
        item = _list_item_text(line)
        if item is not None:
            flush_paragraph()
            flush_list()
            current_list.append(item)
        elif current_list:
            current_list.append(line.strip())
        else:
            paragraph.append(line.strip())
    flush_list()
    flush_paragraph()
    return items


def _classify_categories(folded: str) -> tuple[str | None, frozenset[str]]:
    primary: str | None = None
    terms: set[str] = set()
    for category, pattern, cat_terms in _CATEGORY_PATTERNS:
        if pattern.search(folded):
            if primary is None:
                primary = category
            terms.update(cat_terms)
    return primary, frozenset(terms)


def _extract_components(folded: str) -> frozenset[str]:
    components: set[str] = set()
    for token in _WORD_RE.findall(folded):
        mapped = _COMPONENT_WORDS.get(token)
        if mapped is not None:
            components.add(mapped)
        if len(components) >= _MAX_COMPONENTS:
            break
    return frozenset(components)


def _extract_keywords(folded: str) -> frozenset[str]:
    keywords: list[str] = []
    seen: set[str] = set()
    for token in _WORD_RE.findall(folded):
        if (
            len(token) < _MIN_KEYWORD_LEN
            or token in _STOPWORDS
            or token in _COMPONENT_WORDS
            or token.isdigit()
            or token in seen
        ):
            continue
        seen.add(token)
        keywords.append(token)
        if len(keywords) >= _MAX_KEYWORDS:
            break
    return frozenset(keywords)


def extract_invariants(prompt: str) -> dict[str, Invariant]:
    if not isinstance(prompt, str) or not prompt.strip():
        return {}
    lines = _visible_lines(prompt)
    candidates, forced = _extract_candidates(lines)
    result: dict[str, Invariant] = {}
    seen_folded: set[str] = set()
    for index, raw in enumerate(candidates):
        if len(result) >= _MAX_INVARIANTS:
            break
        cleaned = _WHITESPACE_RE.sub(" ", raw).strip()
        if not cleaned or not any(ch.isalnum() for ch in cleaned):
            continue
        folded = _fold(cleaned)
        if folded in seen_folded:
            continue
        category, match_terms = _classify_categories(folded)
        if category is None:
            if index not in forced:
                continue
            category = "constraint"
        if (
            index not in forced
            and category == "constraint"
            and _OPERATIONAL_RE.search(folded)
        ):
            continue
        seen_folded.add(folded)
        bounded = cleaned[:_MAX_TEXT_CHARS]
        inv_id = f"I{len(result) + 1}"
        keywords = _extract_keywords(folded)
        components = _extract_components(folded)
        result[inv_id] = Invariant(
            id=inv_id,
            text=bounded,
            category=category,
            keywords=keywords,
            match_terms=match_terms,
            conditions=tuple(
                terms
                for _, pattern, terms in _CATEGORY_PATTERNS
                if terms and pattern.search(folded)
            ),
            components=components,
        )
    return result


def format_invariants_instructions(invariants: Mapping[str, Invariant]) -> str:
    if not invariants:
        return ""
    lines = [
        "Preserve these invariants while editing. Verify relevant invariants with "
        "verbose named passing tests after the last edit (referencing the invariant ID or "
        "covering its behavior), or report partial with any unverified or violated invariant:"
    ]
    for inv in invariants.values():
        lines.append(f"{inv.id} [{inv.category}]: {inv.text}")
    return "\n".join(lines)


def _extract_path(arguments: Mapping[str, object]) -> str | None:
    for key in ("path", "file_path"):
        value = arguments.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return None


def _referenced_ids(text: str) -> set[str]:
    return {f"I{match.group(1)}" for match in _INVARIANT_ID_RE.finditer(text)}


def _matches_invariant_terms(folded_text: str, inv: Invariant) -> bool:
    subtokens = set(_SUBTOKEN_RE.findall(folded_text))
    if inv.match_terms:
        for term in inv.match_terms:
            if "_" in term:
                normalized_term = term.replace("_", " ")
                if term in folded_text or normalized_term in folded_text:
                    return True
            elif any(token.startswith(term) for token in subtokens):
                return True
        return False
    tokens = set(_WORD_RE.findall(folded_text)) | subtokens
    normalized_tokens = tokens | {_keyword_stem(token) for token in tokens}
    credited: set[str] = set()
    for keyword in inv.keywords:
        stem = _keyword_stem(keyword)
        variants = {keyword, stem}
        mapped = _ES_EN_KEYWORDS.get(keyword) or _ES_EN_KEYWORDS.get(stem)
        if mapped:
            variants.add(mapped)
            variants.add(_keyword_stem(mapped))
        if variants & normalized_tokens or (
            mapped is not None and any(token.startswith(mapped) for token in tokens)
        ):
            credited.add(keyword)
    if not credited:
        return False
    # For generic constraint invariants without domain category terms, require
    # stronger lexical overlap to avoid crediting unrelated tests.
    if len(inv.keywords) >= _MIN_GENERIC_OVERLAP:
        return len(credited) >= _MIN_GENERIC_OVERLAP
    return True


def _id_violations(text: str, valid_ids: Iterable[str]) -> set[str]:
    valid = set(valid_ids)
    hits: set[str] = set()
    for match in _ID_VIOLATION_NEAR_RE.finditer(text):
        num = match.group(1) or match.group(2)
        if num is None:
            continue
        inv_id = f"I{num}"
        if inv_id in valid:
            hits.add(inv_id)
    return hits


class InvariantTracker:
    """Track turn-local invariant relevance, check coverage, and violations."""

    def __init__(self, prompt: str, *, cwd: str | Path | None = None) -> None:
        self._cwd = cwd
        self.invariants: dict[str, Invariant] = extract_invariants(prompt)
        self._edited_components: set[str] = set()
        self._edited_tokens: set[str] = set()
        self._has_production_edit = False
        self._check_coverage: dict[str, dict[str, set[int]]] = {}
        self._violated: dict[str, str] = {}

    @property
    def has_invariants(self) -> bool:
        return bool(self.invariants)

    def record(
        self,
        call_id: str,
        name: str,
        arguments: Mapping[str, object],
        output: str,
        *,
        failed: bool,
        passed_check: bool,
        observation: CheckObservation | None = None,
    ) -> None:
        if not self.invariants:
            return
        tool = name.removeprefix("file_system.") if isinstance(name, str) else ""
        if tool in _EDIT_TOOLS:
            if not failed:
                self._record_edit(arguments)
            return
        if tool != "bash":
            return
        command = arguments.get("command", arguments.get("cmd"))
        if observation is None and isinstance(command, str):
            observation = CheckObservation.from_output(command, output)
        if observation is None:
            return
        sample = output[:_MAX_OUTPUT_SAMPLE]
        folded = _fold(sample)
        self._scan_output_violations(call_id, sample, folded, passed_check)
        if not passed_check or not observation.behavioral:
            return
        lines = observation.results.passed
        if observation.kind == CheckKind.SCRIPT:
            lines = tuple(
                line
                for line in sample.splitlines()
                if re.search(r"\b(?:ok|passed|verified|[a-z0-9_]+_ok)\b", line, re.I)
                and not re.search(r"\b(?:not|skipped|ignored|failed)\b", line, re.I)
            )
        covered = self._covered_by_check(lines)
        for key in self._explicit_violation_ids(sample, folded):
            covered.pop(key, None)
        if covered:
            self._check_coverage[call_id] = covered
            for inv_id in covered:
                self._violated.pop(inv_id, None)

    def invalidate(self) -> None:
        self._check_coverage.clear()

    def relevant_ids(self) -> list[str]:
        if not self.invariants or not self._has_production_edit:
            return []
        relevant: list[str] = []
        for inv_id, inv in self.invariants.items():
            if not inv.components or "root" in self._edited_components:
                relevant.append(inv_id)
                continue
            if inv.components & self._edited_components or (
                inv.components & self._edited_tokens
            ):
                relevant.append(inv_id)
        return relevant

    def unverified_ids(self, cited_checks: Iterable[str] | None = None) -> list[str]:
        relevant = self.relevant_ids()
        if not relevant:
            return []
        check_ids = (
            self._check_coverage.keys() if cited_checks is None else cited_checks
        )
        matches: dict[str, set[int]] = {key: set() for key in relevant}
        for check_id in check_ids:
            for key, parts in self._check_coverage.get(check_id, {}).items():
                if key in matches:
                    matches[key].update(parts)
        covered = {
            k
            for k, v in matches.items()
            if len(v) >= max(1, len(self.invariants[k].conditions))
        }
        return [
            inv_id
            for inv_id in relevant
            if inv_id not in covered and inv_id not in self._violated
        ]

    def violated_ids(self) -> list[str]:
        return [inv_id for inv_id in self.invariants if inv_id in self._violated]

    def check_draft(self, text: str) -> list[str]:
        if not self.invariants or not self._has_production_edit or not text:
            return []
        sample = text
        folded = _fold(sample)
        hits = _id_violations(folded, self.invariants.keys())
        # Also detect lowercase/uppercase IDs directly from original text.
        hits.update(_id_violations(sample, self.invariants.keys()))
        if not hits and _DRAFT_NEGATION_RE.search(folded):
            for inv_id in self.relevant_ids():
                inv = self.invariants[inv_id]
                for sentence in _SENTENCE_RE.split(folded):
                    if _DRAFT_NEGATION_RE.search(sentence) and _matches_invariant_terms(
                        sentence, inv
                    ):
                        hits.add(inv_id)
                        break
        return [inv_id for inv_id in self.invariants if inv_id in hits]

    def summary(self, cited_checks: Iterable[str] | None = None) -> InvariantSummary:
        relevant = set(self.relevant_ids())
        unverified = set(self.unverified_ids(cited_checks))
        violated = set(self.violated_ids())
        checks_by_inv: dict[str, list[str]] = {inv_id: [] for inv_id in self.invariants}
        for check_id, covered in self._check_coverage.items():
            for inv_id in covered:
                if inv_id in checks_by_inv and len(checks_by_inv[inv_id]) < _MAX_CHECKS:
                    checks_by_inv[inv_id].append(check_id)
        entries: list[dict[str, object]] = []
        for inv_id, inv in self.invariants.items():
            if inv_id in violated:
                status: InvariantStatus = "violated"
            elif inv_id in unverified:
                status = "unverified"
            elif inv_id in relevant and checks_by_inv[inv_id]:
                status = "verified"
            else:
                status = "pending"
            entry: dict[str, object] = {
                "id": inv_id,
                "text": inv.text,
                "category": inv.category,
                "status": status,
                "evidence_checks": checks_by_inv[inv_id],
            }
            if inv.components:
                entry["components"] = sorted(inv.components)[:_MAX_COMPONENTS]
            if inv_id in self._violated:
                entry["violation"] = self._violated[inv_id]
            entries.append(entry)
        return {
            "invariants": entries,
            "relevant_ids": [
                inv_id for inv_id in self.invariants if inv_id in relevant
            ],
            "unverified_ids": [
                inv_id for inv_id in self.invariants if inv_id in unverified
            ],
            "violated_ids": [
                inv_id for inv_id in self.invariants if inv_id in violated
            ],
        }

    def _record_edit(self, arguments: Mapping[str, object]) -> None:
        self._check_coverage.clear()
        self._violated.clear()
        raw_path = _extract_path(arguments)
        path = normalize_path(raw_path, self._cwd)
        if path is None or is_test_path(path):
            return
        self._has_production_edit = True
        component = classify_component(path, self._cwd)
        if component is not None and len(self._edited_components) < _MAX_COMPONENTS:
            self._edited_components.add(component)
        posix = PurePosixPath(path)
        for part in (*posix.parts[:-1], posix.stem):
            for token in _WORD_RE.findall(part.lower()):
                if (
                    len(token) >= _MIN_PATH_TOKEN_LEN
                    and len(self._edited_tokens) < _MAX_EDITED_TOKENS
                ):
                    self._edited_tokens.add(token)

    def _covered_by_check(self, lines: tuple[str, ...]) -> dict[str, set[int]]:
        # Only successful individual results count. Do not match the command,
        # test directory, skipped siblings or aggregate suite labels.
        names = []
        for line in lines:
            if "::" in line:
                # Everything after the first "::" (class and method); the
                # file path before it must not credit an invariant by name.
                name = line.split("::", 1)[1].replace("::", " ")
            else:
                name = line.rsplit("/", 1)[-1]
            name = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", name)
            names.append(_fold(name).replace("_", " ").replace("-", " "))
        covered: dict[str, set[int]] = {}
        for inv_id in self.relevant_ids():
            inv = self.invariants[inv_id]
            groups = inv.conditions or (inv.match_terms,)
            for index, terms in enumerate(groups):
                condition = replace(inv, match_terms=terms)
                if any(
                    _matches_invariant_terms(name, condition)
                    or (len(groups) == 1 and inv_id in _referenced_ids(name.upper()))
                    for name in names
                ):
                    covered.setdefault(inv_id, set()).add(index)
        return covered

    def _explicit_violation_ids(self, combined: str, folded: str) -> set[str]:
        hits = _id_violations(combined, self.invariants.keys())
        hits.update(_id_violations(folded, self.invariants.keys()))
        if _GENERIC_VIOLATION_RE.search(folded):
            matched = {
                inv_id
                for inv_id in self.invariants
                if _matches_invariant_terms(folded, self.invariants[inv_id])
            }
            hits.update(matched or set(self.relevant_ids() or self.invariants.keys()))
        return hits

    def _scan_output_violations(
        self, call_id: str, combined: str, folded: str, passed_check: bool
    ) -> None:
        hits = self._explicit_violation_ids(combined, folded)
        if hits:
            for inv_id in hits:
                self._violated[inv_id] = f"Reported by check {call_id}"
            return
        if passed_check:
            return
        for inv_id in self.relevant_ids():
            inv = self.invariants[inv_id]
            if inv_id in _referenced_ids(combined) or (
                inv.match_terms and _matches_invariant_terms(folded, inv)
            ):
                self._violated[inv_id] = f"Check {call_id} failed"
