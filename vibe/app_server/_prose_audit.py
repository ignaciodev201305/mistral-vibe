"""Content-only detector for residual Spanish prose in public English text.

This module implements the local auditor described in section B of
``benchmark/plan-m9.md`` (first delivery): a deterministic, stdlib-only
analysis of already-read document content. It performs no I/O, executes
nothing found in the audited text, and makes no network calls. Inventory,
coverage accounting, and the final closure decision belong to the caller;
this module only answers, per document text, which lines contain residual
Spanish prose or a region that could not be analysed reliably.

Scope of the first delivery:

* Markdown (``.md``/``.markdown``/``.mdx``), including skill YAML
  frontmatter. Plain text (``.txt``/extensionless) is treated as prose.
* YAML (``.yml``/``.yaml``): values of prose-like keys (``description``,
  ``summary``, ...) are audited at the normal threshold; other string
  values are contracts/literals and are only flagged when a full
  Spanish sentence appears there.
* Examples inside documents: comments in fenced code blocks (for
  recognised comment syntaxes) and HTML comments. Non-comment code,
  commands, inline code spans, link targets, identifiers, and
  flag/assignment values in their literal position are not prose and
  are never translated or flagged.
* Exceptions are position-bound: a contract literal such as a CLI flag
  value is exempt where it appears as a flag value, while the same word
  inside an otherwise Spanish clause still counts. Language names and
  proper-name runs are not evidence. Documents whose path declares a
  locale (``README.es.md``, ``docs/es/...``) are authorised
  translations and yield no findings.

Detection is rule-based lexical scoring over short windows (plan section
B.1/B.3): no single word, accent, or predominant-language heuristic can
flag a line by itself. A line is reported when a sentence/window
concentrates at least two strong Spanish signals, or one strong signal
dominating a very short fragment with no English function words. Shared
cognates (``no``, ``pie``, ``red``, ``solo``, ``total``...) never count.
Unclosed frontmatter, fences, HTML/block comments, and YAML quoted
scalars, plus formats without an adapter, are reported as blocking
uncertainty instead of silence. Reports contain only a line number and
a brief generic reason; audited content is never echoed.

Known limits: standalone files in code/data formats are only scanned
for comments (and otherwise reported unaudited); docstrings, JSON/TOML
string values, templates, and other languages are out of scope for this
first delivery. Rule-based scoring can miss a clause built entirely
from rare vocabulary, and emptiness/truncation of whole files is the
caller's inventory concern.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
import unicodedata

__all__ = ["audit_text"]

_REASON_RESIDUAL = "residual Spanish prose"
_REASON_MIXED = "mixed Spanish clause"
_REASON_COMMENT = "Spanish prose in example comment"
_REASON_UNSUPPORTED = "unsupported format; content not audited"
_REASON_BINARY = "binary content; not audited"

# Spanish function words (accent-folded). Short ambiguous tokens such as
# "era", "son", "todo", and single letters are deliberately excluded:
# they are common English words, so they must never count as evidence.
_STRONG_FUNCTION = frozenset(
    """
    el la los las un una unos unas de del en es se su sus al lo por para con sin
    sobre entre cuando donde como pero este esta estos estas esto ese esa esos
    esas aquel aquella mi tu nuestro nuestra tambien ademas desde hasta siempre
    nunca jamas ahora luego despues antes aqui alli cada otro otra otros otras
    mismo misma muy mas menos ya hay fue fueron ser estar estan ha tenido tiene
    tienen tenemos hace hacen debe deben debemos puede pueden podemos quiere
    quieren necesita necesitan segun porque pues aunque mientras hacia tras bajo
    mediante incluso tampoco quizas bien mal vez veces dentro fuera encima debajo
    delante detras junto cerca lejos sin
    """.split()
)

_STRONG_VERBS = frozenset(
    """
    permite permiten incluye incluyen contiene contienen muestra muestran utiliza
    utilizan usa usan crea crean ejecuta ejecutan verifica verifican existe
    existen significa representa presenta ofrece ofrecen proporciona queda quedan
    llega llegan pasa pasan viene vienen va ver dar decir saber poder deber poner
    traer llevar salir entrar esperar pensar creer sentir parecer resultar servir
    dejar llamar pedir recibir perder usar utilizar ejecutar verificar comprobar
    revisar anadir eliminar crear actualizar guardar mostrar obtener permitir seguir
    completar corregir traducir validar instalar descargar comenzar terminar
    continuar buscar encontrar cambiar indicar definir describir agregar insertar
    reemplazar sustituir configurar establecer conservar mantener evitar asegurar
    confirmar detectar aplicar resolver proporcionar generar realizar explicar
    """.split()
)

_STRONG_CONTENT = frozenset(
    """
    archivo archivos carpeta carpetas directorio directorios usuario usuarios
    contrasena mensaje mensajes codigo documento documentos pagina paginas seccion
    secciones titulo titulos linea lineas ejemplo ejemplos tarea tareas resultado
    resultados cambio cambios prueba pruebas errores nombre nombres valor valores
    opcion opciones guia guias ayuda soporte equipo cuenta datos lista listas tabla
    tablas imagen imagenes enlace enlaces texto textos contenido contenidos palabra
    palabras frase frases objetivo objetivos requisito requisitos alcance cierre
    historial registro registros descripcion descripciones informacion aplicacion
    aplicaciones funcion funciones sistema sistemas servicio servicios desarrollo
    dependencia dependencias entorno ambito politica politicas norma normas regla reglas
    plantilla plantillas encabezado propiedad propiedades parametro parametros detalle
    detalles proceso procesos migracion migraciones configuracion instalacion
    instalaciones documentacion verificacion ejecucion compilacion integracion
    autorizacion navegador correo pantalla pantallas teclado raton ventana ventanas
    boton botones icono iconos fuente fuentes capitulo capitulos parrafo parrafos
    anuncio anuncios aviso avisos nota notas advertencia precaucion seguridad permiso
    permisos acceso accesos clave claves secreto secretos privado privada publico
    publica nuevo nueva nuevos nuevas valido valida util facil dificil necesario
    necesaria importante disponible correcto correcta incorrecto incorrecta completo
    completa siguiente anterior previo previa ultimo ultima eliminado eliminada creado
    creada actualizado agregado modificado definido cerrado abierto listo preparada
    preparado obligatorio obligatoria recomendado permitido prohibido requerido
    posible posibles rapido rapida lento lenta grande pequeno pequena bueno buena
    mejor mejores peor peores claro clara seguro segura cierto cierta verdad familia
    amigo amigos amiga hermano hermana madre padre hijo hija esposo esposa casa casas
    perro gato calle ciudad pais mundo vida tiempo ano anos dia dias semana semanas
    hora horas minuto minutos momento momentos caso casos forma formas parte partes
    punto puntos nivel niveles tipo tipos clase clases grupo grupos centro centros
    negocio negocios empresa empresas trabajo trabajos escuela universidad gobierno
    historia lenguaje idioma idiomas letra letras numero numeros analisis practica
    practicas tecnico tecnica tecnicos enero febrero marzo abril junio julio agosto
    septiembre octubre noviembre diciembre lunes martes miercoles jueves viernes
    sabado domingo uno dos tres cuatro cinco seis siete ocho nueve diez rojo roja
    azul verde amarillo negro negra blanco blanca morado rosado gris hola gracias
    bienvenido bienvenida bienvenidos saludos
    """.split()
)

_STRONG = _STRONG_FUNCTION | _STRONG_VERBS | _STRONG_CONTENT

# Original (accented) forms whose folded spelling collides with English
# ("version" vs "versión") or that are otherwise distinctive only when
# the accent is present. Unaccented spellings of these are not evidence.
_ACCENTED_STRONG = frozenset(
    """
    versión también además según línea líneas código título títulos página páginas
    sección secciones opción opciones útil fácil difícil configuración instalación
    migraciones guía guías número números análisis práctica técnico técnica
    rápido rápida último última válido válida público pública próximo próxima
    está están más interés énfasis
    """.split()
)

# Language names are proper nouns: exempt wherever they appear (language
# selectors, "written in English", ...). They never count as evidence.
_LANGUAGE_NAMES = frozenset(
    """
    espanol ingles frances aleman italiano portugues catalan gallego euskera
    castellano english spanish french german italian portuguese
    """.split()
)

_ENGLISH = frozenset(
    """
    the and a an is are was were be been being to of in on for with by at from as
    it its this that these those you your we our they their will would can could
    should must may might not no or if when then than into over under each all any
    also more most other such only own same so too very just now here there where
    which who whom what why how do does did have has had per via
    """.split()
)

_LOCALES = frozenset(
    """
    es en fr de it pt nl ca eu gl zh ja ko ru ar hi sv da fi no nb nn pl cs tr el
    he id vi th uk ro hu bg hr sr sl et lv lt fa ur
    """.split()
)
_LOCALE_RE = re.compile(r"^([a-z]{2,3})(?:-([a-z]{2,4}))?$")

_MD_EXTS = frozenset({"md", "markdown", "mdx"})
_YAML_EXTS = frozenset({"yaml", "yml"})
_PLAIN_EXTS = frozenset({"txt", ""})

_PROSE_KEYS = frozenset(
    """
    description desc summary details detail help text title subtitle heading label
    caption message prompt instructions instruction note notes comment comments
    example examples content body welcome greeting tooltip placeholder announcement
    warning error errors
    """.split()
)

# fence language / code extension -> (line-comment prefixes, block comments)
_C_LIKE = ("//",)
_CODE_COMMENTS: dict[str, tuple[tuple[str, ...], bool]] = {
    "py": (("#",), False),
    "sh": (("#",), False),
    "bash": (("#",), False),
    "zsh": (("#",), False),
    "rb": (("#",), False),
    "pl": (("#",), False),
    "yaml": (("#",), False),
    "yml": (("#",), False),
    "js": (_C_LIKE, True),
    "ts": (_C_LIKE, True),
    "jsx": (_C_LIKE, True),
    "tsx": (_C_LIKE, True),
    "java": (_C_LIKE, True),
    "c": (_C_LIKE, True),
    "h": (_C_LIKE, True),
    "cc": (_C_LIKE, True),
    "cpp": (_C_LIKE, True),
    "hpp": (_C_LIKE, True),
    "cs": (_C_LIKE, True),
    "go": (_C_LIKE, True),
    "rs": (_C_LIKE, True),
    "swift": (_C_LIKE, True),
    "kt": (_C_LIKE, True),
    "kts": (_C_LIKE, True),
    "scala": (_C_LIKE, True),
    "php": (_C_LIKE, True),
    "sql": (("--",), False),
    "lua": (("--",), False),
    "hs": (("--",), False),
    "tex": (("%",), False),
    "el": ((";",), False),
    "lisp": ((";",), False),
    "clj": ((";",), False),
}
_FENCE_LANGS = {
    "python": "py",
    "py": "py",
    "bash": "bash",
    "sh": "sh",
    "shell": "sh",
    "zsh": "zsh",
    "ruby": "rb",
    "rb": "rb",
    "perl": "pl",
    "javascript": "js",
    "js": "js",
    "typescript": "ts",
    "ts": "ts",
    "jsx": "jsx",
    "tsx": "tsx",
    "java": "java",
    "c++": "cpp",
    "cpp": "cpp",
    "c": "c",
    "csharp": "cs",
    "cs": "cs",
    "go": "go",
    "golang": "go",
    "rust": "rs",
    "rs": "rs",
    "swift": "swift",
    "kotlin": "kt",
    "scala": "scala",
    "php": "php",
    "sql": "sql",
    "lua": "lua",
    "haskell": "hs",
    "tex": "tex",
    "latex": "tex",
    "yaml": "yaml",
    "yml": "yml",
}
_MD_FENCE_LANGS = frozenset({"md", "markdown", "mdx"})
_TOKEN_RE = re.compile(r"[^\W\d_]+", re.UNICODE)
_SENTENCE_RE = re.compile(r"[.!?;:]+(?:\s+|$)")
_WINDOW = 12
_STRICT_HITS = 3
_DEFAULT_HITS = 2
_SHORT_ACRONYM_MAX_LEN = 3
_GERUND_MIN_LEN = 7
_ADVERB_MIN_LEN = 8
_CAPITALIZED_MIN_LEN = 2
_PROPER_RUN_MIN = 2
_MENTION_MAX_WORDS = 2
_MIXED_MIN_ENGLISH = 2
_SHORT_FRAGMENT_MAX_TOKENS = 8
_SHORT_FRAGMENT_MIN_RATIO = 0.25
_INDENTED_CODE_MIN = 4
_EMPTY_PATH_PARTS = frozenset({"", "."})
_GENERIC_COMMENT_PREFIXES = ("#", "//", "--", "%")


def _fold(word: str) -> str:
    decomposed = unicodedata.normalize("NFKD", word)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch)).lower()


def _locale_subtag(part: str) -> bool:
    match = _LOCALE_RE.match(part)
    return bool(match) and match.group(1) in _LOCALES


def _is_localized_path(path: str) -> bool:
    parts = [
        p for p in path.replace("\\", "/").split("/") if p not in _EMPTY_PATH_PARTS
    ]
    if not parts:
        return False
    for part in parts[:-1]:
        if _locale_subtag(part.casefold()):
            return True
    stem = parts[-1].rsplit(".", 1)[0] if "." in parts[-1] else parts[-1]
    if stem.casefold() in _LOCALES:
        return True
    subtags = re.split(r"[._-]", stem)
    return any(
        index > 0 and subtag.casefold() in _LOCALES
        for index, subtag in enumerate(subtags)
    )


def _dest_is_localized(dest: str) -> bool:
    clean = dest.strip().strip("<>")
    if "://" in clean:
        clean = clean.split("://", 1)[1]
        clean = clean.split("/", 1)[1] if "/" in clean else clean
    if _is_localized_path(clean):
        return True
    match = re.search(r"[?&](?:lang|locale|hl)=([a-z]{2})", clean, re.I)
    return bool(match) and match.group(1).casefold() in _LOCALES


def _is_hit(original: str, folded: str) -> bool:
    if original.isupper() and len(original) <= _SHORT_ACRONYM_MAX_LEN:
        return False
    if original.lower() in _ACCENTED_STRONG:
        return True
    if folded in _STRONG:
        return True
    word = original.lower()
    if re.search(r"(?:ción|ciones|cción|cciones)$", word):
        return True
    if len(folded) >= _GERUND_MIN_LEN and (
        folded.endswith("ando") or folded.endswith("iendo")
    ):
        return True
    return len(folded) >= _ADVERB_MIN_LEN and folded.endswith("mente")


def _tokens(text: str) -> list[tuple[str, bool, bool]]:
    found = [
        (match.group(0), _fold(match.group(0))) for match in _TOKEN_RE.finditer(text)
    ]
    found = [(raw, folded) for raw, folded in found if folded not in _LANGUAGE_NAMES]
    tokens: list[tuple[str, bool, bool]] = []
    caps_run: list[int] = []

    def flush() -> None:
        if len(caps_run) >= _PROPER_RUN_MIN and caps_run[0] > 0:
            for index in caps_run:
                folded = tokens[index][0]
                tokens[index] = (folded, False, tokens[index][2])
        caps_run.clear()

    for raw, folded in found:
        is_caps = (
            len(raw) >= _CAPITALIZED_MIN_LEN and raw[0].isupper() and not raw.isupper()
        )
        if is_caps:
            caps_run.append(len(tokens))
        elif caps_run:
            flush()
        tokens.append((folded, _is_hit(raw, folded), folded in _ENGLISH))
    if caps_run:
        flush()
    return tokens


def _clean_sentence(text: str) -> str:
    text = re.sub(r"--[A-Za-z][\w-]*(?:[=\s]+[^\s]+)?", " flag ", text)
    text = re.sub(r"\b[\w][\w.-]*=[^\s]+", " assignment ", text)

    def mention(match: re.Match[str]) -> str:
        return (
            " " if len(match.group(1).split()) <= _MENTION_MAX_WORDS else match.group(0)
        )

    text = re.sub(r"[\"“«]([^\"”»]{1,60})[\"”»]", mention, text)
    kept: list[str] = []
    for token in text.split():
        if any(ch.isdigit() for ch in token):
            continue
        if "_" in token or "/" in token or "\\" in token or "@" in token:
            continue
        core = token.strip(".,;:!?()[]{}<>\"'`*#")
        if "." in core:
            continue
        if re.fullmatch(r"[A-Z][a-z]+(?:[A-Z][a-z]+)+|[a-z]+(?:[A-Z][a-z]+)+", core):
            continue
        kept.append(token)
    return " ".join(kept)


def _analyze_segment(text: str, kind: str, strict: bool) -> str | None:
    for sentence in _SENTENCE_RE.split(text):
        if not sentence.strip():
            continue
        tokens = _tokens(_clean_sentence(sentence))
        if not tokens:
            continue
        threshold = _STRICT_HITS if strict else _DEFAULT_HITS
        total_hits = sum(1 for token in tokens if token[1])
        if not total_hits:
            continue
        total_english = sum(1 for token in tokens if token[2])
        flagged = False
        mixed = False
        for start in range(len(tokens)):
            window = tokens[start : start + _WINDOW]
            if sum(1 for token in window if token[1]) >= threshold:
                flagged = True
                mixed = sum(1 for token in window if token[2]) >= _MIXED_MIN_ENGLISH
                break
        if not flagged and not strict and total_hits == 1:
            # A lone strong token only decides a whole short fragment
            # with no English function words at all ("Gracias.", a
            # Spanish heading). Sentence length, never a window tail,
            # is what counts here.
            flagged = (
                total_english == 0
                and len(tokens) <= _SHORT_FRAGMENT_MAX_TOKENS
                and total_hits / len(tokens) >= _SHORT_FRAGMENT_MIN_RATIO
            )
        if flagged:
            if kind == "comment":
                return _REASON_COMMENT
            return _REASON_MIXED if mixed else _REASON_RESIDUAL
    return None


_REASON_UNCLOSED_FRONTMATTER = "unclosed YAML frontmatter; content not audited"
_REASON_UNCLOSED_FENCE = "unclosed code fence; region not audited"
_REASON_UNCLOSED_HTML = "unclosed HTML comment; region not audited"
_REASON_UNCLOSED_BLOCK = "unclosed block comment; region not audited"
_REASON_UNCLOSED_QUOTE = "unclosed quoted scalar; region not audited"

# A segment is (line, text, kind, strict). ``strict`` segments come from
# YAML positions that hold contracts/literals, so they require a denser
# Spanish signal (a full clause) before they are reported.
_Segment = tuple[int, str, str, bool]


def _is_prose_key(key: str) -> bool:
    folded = _fold(key.strip().strip("\"'"))
    return folded in _PROSE_KEYS or folded.endswith((
        "_description",
        "_text",
        "_message",
        "_help",
        "_summary",
        "_title",
        "_label",
        "_content",
    ))


def _yaml_strip_comment(raw: str) -> str:
    quote = ""
    for index, ch in enumerate(raw):
        if quote:
            if ch == quote:
                quote = ""
            continue
        if ch in "\"'":
            quote = ch
        elif ch == "#" and (index == 0 or raw[index - 1] in " \t"):
            return raw[:index]
    return raw


@dataclass
class _YamlScanner:
    segments: list[_Segment] = field(default_factory=list)
    uncertainties: list[tuple[int, str]] = field(default_factory=list)
    block_indent: int | None = None
    block_strict: bool = True
    quote: tuple[str, bool, int] | None = None
    last_prose: bool | None = None
    last_indent: int = -1
    pending_prose_indent: int | None = None

    def add(self, line: int, text: str, strict: bool, *, comment: bool = False) -> None:
        if text.strip():
            kind = "comment" if comment else "prose"
            self.segments.append((line, text, kind, strict))

    def run(
        self, items: list[tuple[int, str]]
    ) -> tuple[list[_Segment], list[tuple[int, str]]]:
        for lineno, raw in items:
            self._step(lineno, raw)
        if self.quote is not None:
            self.uncertainties.append((self.quote[2], _REASON_UNCLOSED_QUOTE))
        return self.segments, self.uncertainties

    def _step(self, lineno: int, raw: str) -> None:
        if self._in_block(lineno, raw) or self._in_quote(lineno, raw):
            return
        stripped = raw.strip()
        if not stripped or stripped in {"---", "..."} or stripped.startswith("%"):
            return
        if stripped.startswith("#"):
            self.add(lineno, stripped.lstrip("#"), False, comment=True)
            return
        content = _yaml_strip_comment(raw)
        if not content.strip():
            return
        indent = len(raw) - len(raw.lstrip(" "))
        match = re.match(r"^(\s*)(?:-\s+)?([^:\s][^:]*?):(?:\s+(.*))?$", content)
        if match is None:
            self._plain_line(lineno, content, indent)
            return
        self._key_line(lineno, match, indent)

    def _in_block(self, lineno: int, raw: str) -> bool:
        if self.block_indent is None:
            return False
        stripped = raw.strip()
        if not stripped:
            return True
        indent = len(raw) - len(raw.lstrip(" "))
        if indent > self.block_indent:
            self.add(lineno, stripped, self.block_strict)
            return True
        self.block_indent = None
        return False

    def _in_quote(self, lineno: int, raw: str) -> bool:
        if self.quote is None:
            return False
        char, strict, _start = self.quote
        if char in raw:
            self.add(lineno, raw.split(char, 1)[0], strict)
            self.quote = None
        else:
            self.add(lineno, raw, strict)
        return True

    def _plain_line(self, lineno: int, content: str, indent: int) -> None:
        dash = re.match(r"^\s*-\s+(.*)$", content)
        if dash is not None:
            text = dash.group(1).strip()
            if text[:1] in {"|", ">"}:
                self.block_indent = indent
                self.block_strict = self.last_prose is not True
                return
            self.add(lineno, text, self.last_prose is not True)
            return
        if self.last_prose is not None and indent > self.last_indent:
            self.add(lineno, content.strip(), not self.last_prose)
            return
        self.add(lineno, content.strip(), True)

    def _key_line(self, lineno: int, match: re.Match[str], indent: int) -> None:
        prose = _is_prose_key(match.group(2))
        if (
            not prose
            and self.pending_prose_indent is not None
            and indent > self.pending_prose_indent
        ):
            prose = True
        key_indent = len(match.group(1))
        value = (match.group(3) or "").strip()
        self.last_prose = prose
        self.last_indent = key_indent
        self.pending_prose_indent = key_indent if not value and prose else None
        if not value:
            return
        if re.fullmatch(r"[|>][+-]?\d*", value):
            self.block_indent = key_indent
            self.block_strict = not prose
            return
        if value[0] in "\"'":
            self._quoted_value(lineno, value, prose)
            return
        self.add(lineno, value, not prose)

    def _quoted_value(self, lineno: int, value: str, prose: bool) -> None:
        char = value[0]
        rest = value[1:]
        if char in rest:
            self.add(lineno, rest.split(char, 1)[0], not prose)
            return
        self.add(lineno, rest, not prose)
        self.quote = (char, not prose, lineno)


def _yaml_segments(
    items: list[tuple[int, str]],
) -> tuple[list[_Segment], list[tuple[int, str]]]:
    return _YamlScanner().run(items)


_LINK_RE = re.compile(r"!?\[([^\]]*)\]\(([^)]*)\)")


def _link_replacement(match: re.Match[str]) -> str:
    label = match.group(1)
    inside = match.group(2).strip()
    title = ""
    if inside.startswith("<"):
        end = inside.find(">")
        dest = inside[1:end] if end > 0 else inside
        rest = inside[end + 1 :].strip() if end > 0 else ""
    else:
        bits = inside.split(None, 1)
        dest = bits[0] if bits else ""
        rest = bits[1] if len(bits) > 1 else ""
    if rest:
        title = rest.strip().strip("\"'")
    if _dest_is_localized(dest) and _fold(label.strip()) in _LANGUAGE_NAMES:
        label = ""
    return f" {label} {title} "


def _clean_inline(text: str) -> str:
    text = _LINK_RE.sub(_link_replacement, text)
    text = re.sub(r"\[\^[^\]]+\]", " ", text)
    text = re.sub(r"\[([^\]]+)\]\[[^\]]*\]", r" \1 ", text)
    text = re.sub(r"\[([^\]]+)\]", r" \1 ", text)
    attrs = [
        match.group(1) or match.group(2) or ""
        for match in re.finditer(
            r"""(?:alt|title)\s*=\s*(?:"([^"]*)"|'([^']*)')""", text, re.I
        )
    ]
    text = re.sub(r"<[A-Za-z][A-Za-z0-9+.-]*:[^>\s]*>", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"(`+)(.+?)\1", " ", text)
    text = re.sub(r"\\([\\`*{}\[\]()#+\-\.!_>])", r"\1", text)
    text = re.sub(r"&(?:[A-Za-z]+|#\d+);", " ", text)
    return (text + " " + " ".join(attrs)).strip()


def _strip_md_markers(line: str) -> str | None:
    if re.fullmatch(r"\s*([-*_])(?:\s*\1){2,}\s*", line):
        return None
    text = line
    while True:
        stripped = re.sub(r"^\s{0,3}>\s?", "", text)
        if stripped == text:
            break
        text = stripped
    text = re.sub(r"^\s{0,3}#{1,6}\s+", "", text)
    text = re.sub(r"^\s*(?:[-*+]|\d{1,9}[.)])\s+", "", text)
    text = re.sub(r"^\s*\[[ xX]\]\s+", "", text)
    return text


def _normal_line_segments(line: int, raw: str) -> list[_Segment]:
    text = _strip_md_markers(raw)
    if text is None or not text.strip():
        return []
    footnote = re.match(r"^\s{0,3}\[\^[^\]]+\]:\s+(.*)$", text)
    if footnote is not None:
        cleaned = _clean_inline(footnote.group(1))
        return [(line, cleaned, "prose", False)] if cleaned.strip() else []
    reference = re.match(r"^\s{0,3}\[[^\]]+\]:\s*\S+(?:\s+(.*))?$", text)
    if reference is not None:
        rest = (reference.group(1) or "").strip().strip("\"'")
        return [(line, rest, "prose", False)] if rest else []
    if "---" in text and re.fullmatch(r"[\s:|.-]+", text):
        return []
    selector_like = any(
        _dest_is_localized(dest) for dest in re.findall(r"\]\(([^)]*)\)", raw)
    ) or bool(re.search(r"[?&](?:lang|locale|hl)=", raw))

    def finish(cleaned: str) -> list[_Segment]:
        if selector_like:
            cleaned = re.sub(r"\bidioma\b", " ", cleaned, flags=re.I)
        return [(line, cleaned, "prose", False)] if cleaned.strip() else []

    if "|" in text:
        cells = [cell for cell in re.split(r"(?<!\\)\|", text)]
        while cells and not cells[0].strip():
            cells.pop(0)
        while cells and not cells[-1].strip():
            cells.pop()
        segments: list[_Segment] = []
        for cell in cells:
            segments.extend(finish(_clean_inline(cell)))
        return segments
    return finish(_clean_inline(text))


def _blank_strings(line: str) -> str:
    chars = list(line)
    index = 0
    while index < len(line):
        ch = line[index]
        if ch not in "\"'":
            index += 1
            continue
        triple = line[index : index + 3] == ch * 3
        delim = ch * 3 if triple else ch
        end = index + len(delim)
        while end < len(line):
            if line[end] == "\\" and not triple:
                end += 2
                continue
            if line[end : end + len(delim)] == delim:
                end += len(delim)
                break
            end += 1
        for pos in range(index, min(end, len(chars))):
            chars[pos] = " "
        index = end
    return "".join(chars)


def _trailing_comment(line: str, prefixes: tuple[str, ...]) -> str | None:
    blanked = _blank_strings(line)
    best: tuple[int, str] | None = None
    for prefix in prefixes:
        start = 0
        while True:
            index = blanked.find(prefix, start)
            if index < 0:
                break
            if index == 0 or blanked[index - 1] in " \t":
                if best is None or index < best[0]:
                    best = (index, prefix)
                break
            start = index + 1
    if best is None:
        return None
    return line[best[0] + len(best[1]) :]


def _comment_from_code_line(
    line: str, prefixes: tuple[str, ...], block_ok: bool, in_block: bool
) -> tuple[list[str], bool]:
    stripped = line.lstrip()
    if in_block:
        if "*/" in line:
            return [line.split("*/", 1)[0]], False
        return [line], True
    if block_ok and stripped.startswith("/*"):
        rest = stripped[2:]
        if "*/" in rest:
            return [rest.split("*/", 1)[0]], False
        return [rest], True
    for prefix in prefixes:
        if stripped.startswith(prefix):
            return [stripped[len(prefix) :]], False
    trailing = _trailing_comment(line, prefixes)
    return ([trailing] if trailing is not None else []), False


def _code_file_segments(
    items: list[tuple[int, str]], prefixes: tuple[str, ...], block_ok: bool
) -> tuple[list[_Segment], list[tuple[int, str]]]:
    segments: list[_Segment] = []
    uncertainties: list[tuple[int, str]] = []
    in_block = False
    block_start = 0
    for lineno, raw in items:
        texts, new_block = _comment_from_code_line(raw, prefixes, block_ok, in_block)
        if block_ok and new_block and not in_block:
            block_start = lineno
        in_block = new_block
        for text in texts:
            if text.strip():
                segments.append((lineno, text, "comment", False))
    if in_block:
        uncertainties.append((block_start, _REASON_UNCLOSED_BLOCK))
    return segments, uncertainties


@dataclass
class _MarkdownScanner:
    allow_indented_code: bool
    segments: list[_Segment] = field(default_factory=list)
    uncertainties: list[tuple[int, str]] = field(default_factory=list)
    fence: tuple[str, int, str, int] | None = None
    html_start: int | None = None
    block_start: int | None = None
    prev_blank: bool = True
    prev_indented: bool = False

    def run(self, items: list[tuple[int, str]], index: int) -> None:
        for lineno, raw in items[index:]:
            self._step(lineno, raw)
        self._finish()

    def _step(self, lineno: int, raw: str) -> None:
        if self.html_start is not None:
            self._html_line(lineno, raw)
            return
        if self.fence is not None:
            self._fence_line(lineno, raw)
            return
        if self._open_fence(lineno, raw):
            return
        if "<!--" in raw:
            self._open_html(lineno, raw)
            return
        if self._indented_code(lineno, raw):
            return
        self.prev_indented = False
        self.segments.extend(_normal_line_segments(lineno, raw))
        self.prev_blank = not raw.strip()

    def _html_line(self, lineno: int, raw: str) -> None:
        if "-->" in raw:
            text = raw.split("-->", 1)[0]
            self.html_start = None
        else:
            text = raw
        if text.strip():
            self.segments.append((lineno, text, "comment", False))
        self.prev_blank = not raw.strip()
        self.prev_indented = False

    def _fence_line(self, lineno: int, raw: str) -> None:
        if self.fence is None:
            return
        char, length, lang, _start = self.fence
        if re.match(rf"^\s*({re.escape(char)}{{{length},}})\s*$", raw):
            self._close_fence()
            return
        word = lang.split()[0].casefold() if lang.split() else ""
        if word in _MD_FENCE_LANGS:
            self.segments.extend(_normal_line_segments(lineno, raw))
        elif word in _FENCE_LANGS or not word:
            self._fence_comment_line(lineno, raw, word)
        self.prev_blank = False
        self.prev_indented = False

    def _close_fence(self) -> None:
        if self.block_start is not None:
            self.uncertainties.append((self.block_start, _REASON_UNCLOSED_BLOCK))
            self.block_start = None
        self.fence = None
        self.prev_blank = False
        self.prev_indented = False

    def _fence_comment_line(self, lineno: int, raw: str, word: str) -> None:
        ext = _FENCE_LANGS.get(word)
        prefixes, block_ok = (
            _CODE_COMMENTS[ext] if ext else (_GENERIC_COMMENT_PREFIXES, False)
        )
        texts, new_block = _comment_from_code_line(
            raw, prefixes, block_ok, self.block_start is not None
        )
        if block_ok and new_block and self.block_start is None:
            self.block_start = lineno
        if not new_block:
            self.block_start = None
        for text in texts:
            if text.strip():
                self.segments.append((lineno, text, "comment", False))

    def _open_fence(self, lineno: int, raw: str) -> bool:
        match = re.match(r"^\s*(`{3,}|~{3,})(.*)$", raw)
        if match is None:
            return False
        run = match.group(1)
        self.fence = (run[0], len(run), match.group(2).strip(), lineno)
        self.block_start = None
        self.prev_blank = False
        self.prev_indented = False
        return True

    def _open_html(self, lineno: int, raw: str) -> None:
        before, after = raw.split("<!--", 1)
        if before.strip():
            self.segments.extend(_normal_line_segments(lineno, before))
        if "-->" in after:
            comment, rest = after.split("-->", 1)
            if comment.strip():
                self.segments.append((lineno, comment, "comment", False))
            if rest.strip():
                self.segments.extend(_normal_line_segments(lineno, rest))
        else:
            self.html_start = lineno
            if after.strip():
                self.segments.append((lineno, after, "comment", False))
        self.prev_blank = not raw.strip()
        self.prev_indented = False

    def _indented_code(self, lineno: int, raw: str) -> bool:
        expanded = raw.expandtabs(4)
        indent = len(expanded) - len(expanded.lstrip(" "))
        is_list = bool(re.match(r"\s*(?:[-*+]|\d{1,9}[.)])\s+", raw))
        if not (
            self.allow_indented_code
            and indent >= _INDENTED_CODE_MIN
            and not is_list
            and (self.prev_blank or self.prev_indented)
        ):
            return False
        stripped = raw.lstrip()
        for prefix in _GENERIC_COMMENT_PREFIXES:
            if stripped.startswith(prefix):
                text = stripped[len(prefix) :]
                if text.strip():
                    self.segments.append((lineno, text, "comment", False))
                break
        self.prev_indented = True
        self.prev_blank = False
        return True

    def _finish(self) -> None:
        if self.fence is not None:
            self.uncertainties.append((self.fence[3], _REASON_UNCLOSED_FENCE))
            if self.block_start is not None:
                self.uncertainties.append((self.block_start, _REASON_UNCLOSED_BLOCK))
        if self.html_start is not None:
            self.uncertainties.append((self.html_start, _REASON_UNCLOSED_HTML))


def _markdown_segments(
    items: list[tuple[int, str]], *, frontmatter: bool, allow_indented_code: bool
) -> tuple[list[_Segment], list[tuple[int, str]]]:
    scanner = _MarkdownScanner(allow_indented_code=allow_indented_code)
    index = 0
    if frontmatter and items and items[0][1].strip() == "---":
        closing = next(
            (
                pos
                for pos, (_line, raw) in enumerate(items)
                if pos > 0 and raw.strip() in {"---", "..."}
            ),
            None,
        )
        if closing is None:
            head, tail = _yaml_segments(items[1:])
            scanner.segments.extend(head)
            scanner.uncertainties.extend(tail)
            scanner.uncertainties.append((1, _REASON_UNCLOSED_FRONTMATTER))
            return scanner.segments, scanner.uncertainties
        head, tail = _yaml_segments(items[1:closing])
        scanner.segments.extend(head)
        scanner.uncertainties.extend(tail)
        index = closing + 1
    scanner.run(items, index)
    return scanner.segments, scanner.uncertainties


def audit_text(path: str, text: str) -> list[tuple[int, str]]:
    """Audit document ``text`` from ``path`` for residual Spanish prose.

    Returns ``(line, reason)`` pairs sorted by 1-based line, one per line:
    a brief generic reason for confirmed/ambiguous residual Spanish
    prose, or a blocking-uncertainty reason for a region that could not
    be analysed. Reasons never quote audited content. An empty result
    means no Spanish prose was detected in the regions this first
    delivery can analyse; it is not a whole-repository claim (the
    caller owns inventory and closure).
    """
    if not isinstance(path, str) or not isinstance(text, str):
        return [(1, _REASON_UNSUPPORTED)]
    if not text.strip():
        return []
    if "\x00" in text:
        return [(1, _REASON_BINARY)]
    if _is_localized_path(path):
        return []
    base = path.replace("\\", "/").rsplit("/", 1)[-1]
    ext = base.rsplit(".", 1)[1].casefold() if "." in base else ""
    items = [
        (number, line.rstrip("\r"))
        for number, line in enumerate(text.split("\n"), start=1)
    ]
    segments: list[_Segment] = []
    uncertainties: list[tuple[int, str]] = []
    comment_only = False
    if ext in _MD_EXTS:
        segments, uncertainties = _markdown_segments(
            items, frontmatter=True, allow_indented_code=True
        )
    elif ext in _YAML_EXTS:
        segments, uncertainties = _yaml_segments(items)
    elif ext in _PLAIN_EXTS:
        segments, uncertainties = _markdown_segments(
            items, frontmatter=False, allow_indented_code=False
        )
    elif ext in _CODE_COMMENTS:
        comment_only = True
        prefixes, block_ok = _CODE_COMMENTS[ext]
        segments, uncertainties = _code_file_segments(items, prefixes, block_ok)
    else:
        uncertainties.append((1, _REASON_UNSUPPORTED))

    findings: dict[int, str] = {}
    for lineno, segment_text, kind, strict in segments:
        if lineno in findings:
            continue
        reason = _analyze_segment(segment_text, kind, strict)
        if reason is not None:
            findings[lineno] = reason
    merged: dict[int, str] = {}
    for lineno, reason in uncertainties:
        merged.setdefault(lineno, reason)
    merged.update(findings)
    if comment_only and not findings and 1 not in merged:
        # Only comments were auditable; a clean comment scan does not
        # certify the rest of a standalone code file.
        merged[1] = _REASON_UNSUPPORTED
    return [(lineno, merged[lineno]) for lineno in sorted(merged)]
