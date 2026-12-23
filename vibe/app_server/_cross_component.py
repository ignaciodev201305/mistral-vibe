"""Deterministic, bounded cross-component impact tracking for a single turn."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path, PurePosixPath
import re
from typing import TypedDict

from vibe.app_server._check_observation import CheckKind, CheckObservation


class CrossComponentSummary(TypedDict):
    multi_component: bool
    edited_components: list[str]
    read_components: list[str]
    test_components: list[str]
    links: list[dict[str, str]]
    contract_signals: list[dict[str, str]]
    unverified_components: list[str]


_EDIT_TOOLS = frozenset({"write_file", "edit", "search_replace"})
_READ_TOOLS = frozenset({"read_file"})

_MAX_PATHS = 64
_MAX_COMPONENTS = 16
_MAX_LINKS = 24
_MAX_SIGNALS = 16
_MAX_PATH_CHARS = 300
_MAX_STEMS_PER_COMPONENT = 24
_MIN_MULTI_COMPONENTS = 2
_MIN_STEM_LEN = 3

_COMPONENT_ALIASES: dict[str, str] = {
    "api": "api",
    "routes": "api",
    "router": "api",
    "routers": "api",
    "endpoints": "api",
    "controllers": "api",
    "rest": "api",
    "graphql": "api",
    "grpc": "api",
    "rpc": "api",
    "service": "services",
    "services": "services",
    "domain": "services",
    "usecases": "services",
    "use_cases": "services",
    "persistence": "persistence",
    "db": "persistence",
    "database": "persistence",
    "repo": "persistence",
    "repos": "persistence",
    "repository": "persistence",
    "repositories": "persistence",
    "storage": "persistence",
    "store": "persistence",
    "migrations": "persistence",
    "migration": "persistence",
    "orm": "persistence",
    "client": "client",
    "clients": "client",
    "sdk": "client",
    "frontend": "client",
    "web": "client",
    "ui": "client",
    "cli": "cli",
    "cli-rust": "cli",
    "cli_rust": "cli",
    "tui": "cli",
    "desktop": "desktop",
    "harness": "harness",
    "core": "core",
    "app_server": "app_server",
    "app-server": "app_server",
    "server": "server",
    "auth": "auth",
    "config": "config",
    "schema": "contracts",
    "schemas": "contracts",
    "contract": "contracts",
    "contracts": "contracts",
    "protocol": "contracts",
    "protocols": "contracts",
    "interface": "contracts",
    "interfaces": "contracts",
    "port": "contracts",
    "ports": "contracts",
    "types": "contracts",
    "models": "contracts",
    "proto": "contracts",
    "openapi": "contracts",
}

_GENERIC_DIRS = frozenset({
    "src",
    "lib",
    "app",
    "pkg",
    "packages",
    "apps",
    "internal",
    "cmd",
    "source",
    "backend",
    "tests",
    "test",
    "__tests__",
    "spec",
    "specs",
    "unit",
    "integration",
    "e2e",
    "backend_contract",
})

_TEST_DIRS = frozenset({"tests", "test", "__tests__", "spec", "specs"})

_CONTRACT_PATH_TOKENS = frozenset({
    "schema",
    "schemas",
    "contract",
    "contracts",
    "protocol",
    "protocols",
    "interface",
    "interfaces",
    "port",
    "ports",
    "types",
    "models",
    "model",
    "dto",
    "dtos",
    "openapi",
    "swagger",
    "graphql",
    "proto",
    "migration",
    "migrations",
    "route",
    "routes",
    "router",
    "routers",
    "endpoint",
    "endpoints",
    "events",
    "event",
    "wire",
    "api",
})

_CONTRACT_SUFFIXES = (
    ".proto",
    ".graphql",
    ".gql",
    ".sql",
    ".openapi.json",
    ".openapi.yaml",
    ".openapi.yml",
)

_CONTRACT_STEM_SUFFIXES = (
    "_port",
    "_schema",
    "_contract",
    "_types",
    "_models",
    "_protocol",
    "_routes",
    "_router",
)

_GENERIC_STEMS = frozenset({
    "__init__",
    "index",
    "main",
    "app",
    "utils",
    "util",
    "helpers",
    "helper",
    "common",
    "config",
    "types",
    "models",
    "schemas",
    "routes",
    "router",
    "views",
    "test",
    "tests",
    "smoke",
    "verify",
    "base",
    "errors",
    "constants",
    "conftest",
})

_ROUTE_RE = re.compile(
    r"(?:@(?:app|router|bp)\.(?:get|post|put|delete|patch|route)\s*\("
    r"|\bpath\s*\("
    r"|\b(?:app|router)\.(?:get|post|put|delete|patch)\s*\()"
)
_DB_RE = re.compile(
    r"(?:\b(?:ALTER|CREATE|DROP)\s+TABLE\b"
    r"|\b(?:Column|ForeignKey|mapped_column)\s*\("
    r"|\bop\.(?:add_column|drop_column|alter_column|create_table)\s*\()",
    re.IGNORECASE,
)
_SCHEMA_RE = re.compile(
    r"(?:\bclass\s+\w+\s*\([^)]*\b(?:BaseModel|TypedDict|Protocol|NamedTuple|StrEnum|Enum)\b"
    r"|\b(?:export\s+)?(?:interface|type)\s+\w+"
    r"|\bmessage\s+\w+\s*\{"
    r"|\bCREATE\s+TYPE\b)"
)
_PY_FUNC_RE = re.compile(r"\bdef\s+([A-Za-z_]\w*)\s*\(([^)]*)\)")
_JS_FUNC_RE = re.compile(r"\bfunction\s+([A-Za-z_$][\w$]*)\s*\(([^)]*)\)")

_PATH_TOKEN_RE = re.compile(r"^[A-Za-z0-9_./:-]+$")
_DRIVE_PREFIX_RE = re.compile(r"^[a-zA-Z]:$")
_BROAD_TARGETS = frozenset({".", "./", "./...", "tests", "tests/", "test", "test/"})
_RUNNER_WORDS = frozenset({
    "uv",
    "poetry",
    "run",
    "python",
    "python3",
    "-m",
    "pytest",
    "vitest",
    "jest",
    "mocha",
    "node",
    "playwright",
    "unittest",
    "cargo",
    "go",
    "npm",
    "yarn",
    "pnpm",
    "bun",
    "make",
    "dotnet",
    "ctest",
    "test",
})
_FLAGS_WITH_VALUE = frozenset({
    "-k",
    "-m",
    "-p",
    "-n",
    "-c",
    "-o",
    "--package",
    "--test",
})
_SCOPING_FLAGS = frozenset({
    "-k",
    "-m",
    "-p",
    "--package",
    "--test",
    "--filter",
    "--run",
})


def _normalize_cwd(cwd: str | Path | None) -> str | None:
    if cwd is None:
        return None
    text = str(cwd).replace("\\", "/").strip().rstrip("/")
    return text or None


def normalize_path(raw: object, cwd: str | Path | None = None) -> str | None:
    if not isinstance(raw, str):
        return None
    text = raw.replace("\\", "/").strip()
    if not text:
        return None
    base = _normalize_cwd(cwd)
    if base is not None:
        if text.rstrip("/") == base:
            return None
        prefix = base + "/"
        if text.startswith(prefix):
            text = text[len(prefix) :]
    while text.startswith("./"):
        text = text[2:]
    normalized = PurePosixPath(text).as_posix()
    if not normalized or normalized == ".":
        return None
    return normalized[:_MAX_PATH_CHARS]


def is_test_path(path: str) -> bool:
    posix = PurePosixPath(path)
    dir_parts = {part.lower() for part in posix.parts[:-1]}
    if dir_parts & _TEST_DIRS:
        return True
    name = posix.name.lower()
    return (
        name == "conftest.py"
        or name.startswith("test_")
        or name.endswith(("_test.py", "_test.go", "_test.rs", "_test.ts", "_test.js"))
        or ".test." in name
        or ".spec." in name
    )


def _stem_component_hint(stem: str) -> str | None:
    cleaned = stem.lower().removeprefix("test_").removesuffix("_test")
    if cleaned in _COMPONENT_ALIASES:
        return _COMPONENT_ALIASES[cleaned]
    for part in cleaned.split("_"):
        if part in _COMPONENT_ALIASES:
            return _COMPONENT_ALIASES[part]
    return None


def classify_component(path: str, cwd: str | Path | None = None) -> str | None:
    normalized = normalize_path(path, cwd)
    if normalized is None:
        return None
    posix = PurePosixPath(normalized)
    dir_parts = [
        part.lower()
        for part in posix.parts[:-1]
        if part not in {"", "/", "."} and not _DRIVE_PREFIX_RE.match(part)
    ]
    for part in dir_parts:
        if part in _COMPONENT_ALIASES:
            return _COMPONENT_ALIASES[part]
    meaningful = [part for part in dir_parts if part not in _GENERIC_DIRS]
    if len(meaningful) > 1 and meaningful[0] in {"crates", "packages", "apps"}:
        return meaningful[1].replace("-", "_")
    if meaningful:
        return meaningful[0].replace("-", "_")
    stem = posix.stem.lower()
    if is_test_path(normalized):
        return _stem_component_hint(stem)
    return _COMPONENT_ALIASES.get(stem, "root")


def _extract_path(arguments: Mapping[str, object]) -> str | None:
    for key in ("path", "file_path"):
        value = arguments.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return None


def _signature_map(text: str) -> dict[str, str]:
    signatures: dict[str, str] = {}
    for pattern in (_PY_FUNC_RE, _JS_FUNC_RE):
        for match in pattern.finditer(text):
            name = match.group(1)
            params = " ".join(match.group(2).split())
            signatures[name] = params
    return signatures


def _detect_contract_kinds(
    tool: str, path: str, arguments: Mapping[str, object]
) -> list[str]:
    kinds: list[str] = []
    posix = PurePosixPath(path)
    lower_path = path.lower()
    stem = posix.stem.lower()
    parts = {part.lower() for part in posix.parts[:-1]}

    if (
        lower_path.endswith(_CONTRACT_SUFFIXES)
        or stem in _CONTRACT_PATH_TOKENS
        or stem.endswith(_CONTRACT_STEM_SUFFIXES)
        or bool(parts & _CONTRACT_PATH_TOKENS)
    ):
        kinds.append("contract_path")

    if tool == "write_file":
        new_text = arguments.get("content")
        old_text = None
    else:
        old_text = arguments.get("old_string")
        new_text = arguments.get("new_string")

    sample = new_text if isinstance(new_text, str) else ""
    if isinstance(old_text, str) and old_text:
        sample = f"{old_text}\n{sample}" if sample else old_text
    sample = sample[:8_000]

    if sample:
        if _ROUTE_RE.search(sample):
            kinds.append("route_or_endpoint")
        if _DB_RE.search(sample):
            kinds.append("db_model_or_migration")
        if _SCHEMA_RE.search(sample):
            kinds.append("schema_or_type")

    if isinstance(old_text, str) and isinstance(new_text, str):
        old_sigs = _signature_map(old_text[:4_000])
        new_sigs = _signature_map(new_text[:4_000])
        if any(
            name in new_sigs and new_sigs[name] != params
            for name, params in old_sigs.items()
        ):
            kinds.append("public_signature")

    return kinds


def _match_check_target(
    token: str,
    known_components: set[str],
    component_stems: Mapping[str, set[str]],
    cwd: str | Path | None,
) -> tuple[set[str], set[str]]:
    target = token.split("::", 1)[0]
    normalized = normalize_path(target, cwd)
    if normalized is None:
        return set(), set()
    posix = PurePosixPath(normalized)
    dir_parts = [
        part.lower()
        for part in posix.parts[:-1]
        if part not in {"", "/", "."} and not _DRIVE_PREFIX_RE.match(part)
    ]
    # Prefer explicit directory classification (e.g. tests/api/test_users.py)
    # so similarly named files in another subsystem do not get false credit.
    if any(
        part in _COMPONENT_ALIASES or part not in _GENERIC_DIRS for part in dir_parts
    ):
        comp = classify_component(normalized, cwd)
        return ({comp} if comp is not None else set()), set()
    lower_norm = normalized.lower().rstrip("/")
    if lower_norm in _COMPONENT_ALIASES:
        return {_COMPONENT_ALIASES[lower_norm]}, set()
    if lower_norm in known_components:
        return {lower_norm}, set()
    stem = posix.stem.lower()
    hint = _stem_component_hint(stem)
    if hint is not None and hint in known_components:
        return {hint}, set()
    cleaned_stem = stem.removeprefix("test_").removesuffix("_test")
    cleaned_parts = set(cleaned_stem.split("_"))
    stem_hits = {
        component
        for component, stems in component_stems.items()
        if cleaned_stem in stems or bool(cleaned_parts & stems)
    }
    return set(), stem_hits


def _match_check_components(
    check: CheckObservation,
    known_components: set[str],
    component_stems: Mapping[str, set[str]],
    cwd: str | Path | None,
) -> set[str] | None:
    """Return covered component names, or None when a test runner ran broadly."""
    if check.kind not in {CheckKind.TEST, CheckKind.SCRIPT}:
        return set()
    tokens = check.tokens
    directory = normalize_path(check.directory, cwd)
    if directory:
        if ".." in PurePosixPath(directory).parts or directory.startswith("/"):
            return set()
        component = classify_component(f"{directory}/__scope__", cwd)
        if component not in known_components:
            return set()
        return {component}
    has_scope = False
    matched: set[str] = set()
    idx = 0
    while idx < len(tokens):
        token = tokens[idx].strip("\"'")
        idx += 1
        if not token:
            continue
        # Python's module switch is not pytest's marker selector.
        if token == "-m" and tokens[idx - 2] in {"python", "python3"}:
            continue
        if token in _SCOPING_FLAGS:
            has_scope = True
            if idx < len(tokens):
                value = tokens[idx].strip("\"'").lower()
                idx += 1
                matched.update(c for c in known_components if c in value)
            continue
        if token in _FLAGS_WITH_VALUE:
            idx += 1
            continue
        if (
            token.startswith("-")
            or token.lower() in _RUNNER_WORDS
            or not _PATH_TOKEN_RE.match(token)
            or token in _BROAD_TARGETS
        ):
            continue
        has_scope = True
        path_hits, stem_hits = _match_check_target(
            token, known_components, component_stems, cwd
        )
        matched.update(path_hits)
        matched.update(stem_hits)

    return matched if has_scope else None


class CrossComponentTracker:
    """Track subsystem touches, contract signals, and post-edit verification."""

    def __init__(self, cwd: str | Path | None = None) -> None:
        self._cwd = cwd
        self._edited_paths: list[str] = []
        self._edited_components: set[str] = set()
        self._read_components: set[str] = set()
        self._test_components: set[str] = set()
        self._contract_components: set[str] = set()
        self._component_stems: dict[str, set[str]] = {}
        self._signals: list[dict[str, str]] = []
        self._seen_signals: set[tuple[str, str, str]] = set()
        self._check_coverage: dict[str, set[str] | None] = {}

    def record(
        self,
        call_id: str,
        name: str,
        arguments: Mapping[str, object],
        *,
        failed: bool,
        passed_check: bool,
        observation: CheckObservation | None = None,
    ) -> None:
        if failed:
            return
        tool = name.removeprefix("file_system.") if isinstance(name, str) else ""
        if tool in _EDIT_TOOLS:
            raw_path = _extract_path(arguments)
            path = normalize_path(raw_path, self._cwd)
            if path is not None:
                self._record_edit(tool, path, arguments)
            return
        if tool in _READ_TOOLS:
            raw_path = _extract_path(arguments)
            path = normalize_path(raw_path, self._cwd)
            if path is not None:
                self._record_read(path)
            return
        if tool == "bash" and passed_check:
            command = arguments.get("command", arguments.get("cmd"))
            if observation is None and isinstance(command, str):
                observation = CheckObservation.from_output(command, "")
            if observation:
                known = self._edited_components | self._read_components
                self._check_coverage[call_id] = _match_check_components(
                    observation, known, self._component_stems, self._cwd
                )

    def invalidate(self) -> None:
        self._check_coverage.clear()

    def unverified_components(
        self, cited_checks: Iterable[str] | None = None
    ) -> list[str]:
        if len(self._edited_components) < _MIN_MULTI_COMPONENTS:
            return []
        check_ids = (
            self._check_coverage.keys() if cited_checks is None else cited_checks
        )
        covered: set[str] = set()
        for check_id in check_ids:
            if check_id not in self._check_coverage:
                continue
            scope = self._check_coverage[check_id]
            if scope is None:
                return []
            covered.update(scope)
        return sorted(self._edited_components - covered)[:_MAX_COMPONENTS]

    def summary(
        self, cited_checks: Iterable[str] | None = None
    ) -> CrossComponentSummary:
        edited = sorted(self._edited_components)[:_MAX_COMPONENTS]
        read = sorted(self._read_components - self._edited_components)[:_MAX_COMPONENTS]
        tests = sorted(self._test_components)[:_MAX_COMPONENTS]
        links = self._build_links(edited, read)
        return {
            "multi_component": len(self._edited_components) >= _MIN_MULTI_COMPONENTS,
            "edited_components": edited,
            "read_components": read,
            "test_components": tests,
            "links": links,
            "contract_signals": list(self._signals),
            "unverified_components": self.unverified_components(cited_checks),
        }

    def _record_edit(
        self, tool: str, path: str, arguments: Mapping[str, object]
    ) -> None:
        self._check_coverage.clear()
        if path not in self._edited_paths and len(self._edited_paths) < _MAX_PATHS:
            self._edited_paths.append(path)
        component = classify_component(path, self._cwd)
        if is_test_path(path):
            if component is not None:
                self._test_components.add(component)
            return
        if component is not None:
            self._edited_components.add(component)
            stem = PurePosixPath(path).stem.lower()
            if len(stem) >= _MIN_STEM_LEN and stem not in _GENERIC_STEMS:
                stems = self._component_stems.setdefault(component, set())
                if len(stems) < _MAX_STEMS_PER_COMPONENT:
                    stems.add(stem)
        for kind in _detect_contract_kinds(tool, path, arguments):
            if component is not None:
                self._contract_components.add(component)
            sig_key = (component or "root", path, kind)
            if sig_key in self._seen_signals or len(self._signals) >= _MAX_SIGNALS:
                continue
            self._seen_signals.add(sig_key)
            self._signals.append({
                "component": sig_key[0],
                "path": sig_key[1],
                "kind": sig_key[2],
            })

    def _record_read(self, path: str) -> None:
        component = classify_component(path, self._cwd)
        if component is None:
            return
        if is_test_path(path):
            self._test_components.add(component)
            return
        self._read_components.add(component)

    def _build_links(
        self, edited: list[str], read_only: list[str]
    ) -> list[dict[str, str]]:
        links: list[dict[str, str]] = []
        seen: set[tuple[str, str, str]] = set()

        def add(source: str, target: str, relation: str) -> None:
            if source == target or len(links) >= _MAX_LINKS:
                return
            key = (source, target, relation)
            if key in seen:
                return
            seen.add(key)
            links.append({"from": source, "to": target, "relation": relation})

        for idx, left in enumerate(edited):
            for right in edited[idx + 1 :]:
                relation = (
                    "contract_boundary"
                    if left in self._contract_components
                    or right in self._contract_components
                    else "co_edited"
                )
                add(left, right, relation)

        for source in edited:
            relation = (
                "contract_boundary"
                if source in self._contract_components
                else "read_coupled"
            )
            for target in read_only:
                add(source, target, relation)

        return links
