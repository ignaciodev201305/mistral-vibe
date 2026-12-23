from __future__ import annotations

import pytest

from vibe.app_server._plan_requirements import (
    PLAN_CRITERIA_MAX_COUNT,
    PLAN_CRITERIA_MAX_TEXT_CHARS,
    PLAN_CRITERION_MAX_CHARS,
    PLAN_REFERENCE_MAX_PROMPT_CHARS,
    plan_criteria,
    plan_reference,
)

_CWD = "/repo"


def test_english_implementation_request() -> None:
    prompt = (
        "Implement all three phases of docs/plan-chat/plan.md"
        " (local file, read it first)"
    )

    assert plan_reference(prompt, _CWD) == "docs/plan-chat/plan.md"


def test_spanish_request_with_backticks() -> None:
    prompt = (
        "Implementa todas las fases de `docs/plan-chat/plan.md`"
        " (archivo local, léelo primero)"
    )

    assert plan_reference(prompt, _CWD) == "docs/plan-chat/plan.md"


def test_leading_dot_slash_is_normalized() -> None:
    assert (
        plan_reference("Please implement the plan in ./docs/plan.md", _CWD)
        == "docs/plan.md"
    )


def test_absolute_path_inside_cwd_is_relativized() -> None:
    assert (
        plan_reference("Execute the plan at /repo/docs/plan.md", _CWD) == "docs/plan.md"
    )
    assert (
        plan_reference("Execute the plan at /repo/docs/plan.md", "/repo/")
        == "docs/plan.md"
    )


def test_verb_directly_on_the_path() -> None:
    assert plan_reference("Implement docs/spec.md", _CWD) == "docs/spec.md"


def test_spanish_verb_and_stage_noun() -> None:
    prompt = "Completa todas las etapas del plan en docs/plan.md"

    assert plan_reference(prompt, _CWD) == "docs/plan.md"


def test_backslash_separators_become_posix() -> None:
    prompt = r"Implement the plan in docs\plan-chat\plan.md"

    assert plan_reference(prompt, _CWD) == "docs/plan-chat/plan.md"


def test_quoted_path_with_spaces() -> None:
    prompt = "Implement the phases in 'docs/my plan/plan final.md'"

    assert plan_reference(prompt, _CWD) == "docs/my plan/plan final.md"


def test_repeated_same_path_is_not_ambiguous() -> None:
    prompt = "Implement docs/plan.md — yes, implement docs/plan.md fully"

    assert plan_reference(prompt, _CWD) == "docs/plan.md"


def test_sentence_punctuation_is_stripped() -> None:
    prompt = "Implement all phases (see docs/plan.md)."

    assert plan_reference(prompt, _CWD) == "docs/plan.md"


def test_windows_drive_path_inside_windows_cwd() -> None:
    prompt = r"Implement the plan in C:\repo\docs\plan.md"

    assert plan_reference(prompt, r"C:\repo") == "docs/plan.md"
    assert plan_reference(prompt, _CWD) is None


def test_purely_lexical_no_disk_access() -> None:
    assert (
        plan_reference("Implement docs/plan.md", "/nonexistent/repo") == "docs/plan.md"
    )
    assert plan_reference("Implement docs/plan.md", ".") == "docs/plan.md"
    assert plan_reference("Implement /repo/docs/plan.md", ".") is None


def test_non_implementation_requests_do_not_match() -> None:
    assert plan_reference("Summarize docs/plan.md for me", _CWD) is None
    assert plan_reference("What does docs/plan.md say about retries?", _CWD) is None
    assert plan_reference("Implement the feature in src/foo.py", _CWD) is None
    assert plan_reference("Implement the plan", _CWD) is None


def test_traversal_is_rejected() -> None:
    assert plan_reference("Implement all phases of ../outside/plan.md", _CWD) is None
    assert plan_reference("Implement all phases of docs/../plan.md", _CWD) is None
    assert plan_reference("Implement ~/plan.md", _CWD) is None
    assert plan_reference("Implement ~user/plan.md", _CWD) is None


def test_outside_absolute_and_url_are_rejected() -> None:
    assert plan_reference("Implement all phases of /etc/plan.md", _CWD) is None
    assert (
        plan_reference("Implement the plan at https://example.com/plan.md", _CWD)
        is None
    )


def test_distinct_paths_are_ambiguous() -> None:
    prompt = "Implement the plans in docs/a.md and docs/b.md"

    assert plan_reference(prompt, _CWD) is None


def test_negated_requests_do_not_match() -> None:
    assert plan_reference("Do not implement docs/plan.md yet", _CWD) is None
    assert (
        plan_reference("No implementes el plan de docs/plan.md todavía", _CWD) is None
    )


def test_non_markdown_extension_does_not_match() -> None:
    assert plan_reference("Implement all phases of docs/plan.txt", _CWD) is None


def test_empty_and_overlong_inputs_do_not_match() -> None:
    assert plan_reference("", _CWD) is None
    assert plan_reference("Implement docs/plan.md", "") is None
    long_prompt = "Implement docs/plan.md " + "x" * PLAN_REFERENCE_MAX_PROMPT_CHARS
    assert plan_reference(long_prompt, _CWD) is None
    long_path = f"Implement the plan in docs/{'a' * 1100}.md"
    assert plan_reference(long_path, _CWD) is None


def test_reference_spanish_criteria_table() -> None:
    text = """\
# Pruebas y criterio de entrega

## Secuencia de implementación

1. **Diagnóstico.** Añadir las trazas opcionales y el clasificador.
2. **Cierre.** Incorporar la síntesis bilingüe y la recuperación única.

## Casos obligatorios antes de integrar

| Caso simulado | Resultado comprobable |
| --- | --- |
| Respuesta directa y caso sin evidencia | Un envío si ya hay texto. Una limitación explícita es válida. Ninguna cita inventada. |
| Sexta ronda con lectura necesaria | La séptima petición incluye su resultado y la orden de síntesis. Cero herramientas en el cierre. |
| Seis rondas, cierre vacío y recuperación | Ocho envíos como máximo. Un solo intercambio persistido si se recupera. No se repite ninguna lectura por el reintento. |
| Dos vacíos o herramientas fuera de fase | Fin acotado. Sin acciones nuevas, sin aviso guardado como respuesta ni incorporado a memoria. |
| 400/422 inicial, filtro, JSON inválido y HTTP 500 | Probar por separado. Solo el primer caso activa la alternativa sin herramientas. Cada causa es distinguible. |
| 12 herramientas, plazo, cancelación o cambio de proyecto | Verificar el límite con reloj simulado. Ningún resultado tardío llega a otra sesión. |
| Trazas antiguas, uso ausente y texto truncado | Vista compatible, datos ausentes identificables y salida parcial visible. |

Contar aciertos sustentados sobre todos los intentos, incluidos errores.
"""

    assert plan_criteria(text) == [
        "Respuesta directa y caso sin evidencia — Un envío si ya hay texto. Una limitación explícita es válida. Ninguna cita inventada.",
        "Sexta ronda con lectura necesaria — La séptima petición incluye su resultado y la orden de síntesis. Cero herramientas en el cierre.",
        "Seis rondas, cierre vacío y recuperación — Ocho envíos como máximo. Un solo intercambio persistido si se recupera. No se repite ninguna lectura por el reintento.",
        "Dos vacíos o herramientas fuera de fase — Fin acotado. Sin acciones nuevas, sin aviso guardado como respuesta ni incorporado a memoria.",
        "400/422 inicial, filtro, JSON inválido y HTTP 500 — Probar por separado. Solo el primer caso activa la alternativa sin herramientas. Cada causa es distinguible.",
        "12 herramientas, plazo, cancelación o cambio de proyecto — Verificar el límite con reloj simulado. Ningún resultado tardío llega a otra sesión.",
        "Trazas antiguas, uso ausente y texto truncado — Vista compatible, datos ausentes identificables y salida parcial visible.",
    ]


def test_english_acceptance_table_and_other_tables_skipped() -> None:
    text = """\
## Acceptance criteria

| Case | Expected result |
| --- | --- |
| Login succeeds | Dashboard opens |
| Session expires | Login page is shown |

## Notes

| Item | Detail |
| --- | --- |
| Colour | Blue |
"""

    assert plan_criteria(text) == [
        "Login succeeds — Dashboard opens",
        "Session expires — Login page is shown",
    ]


def test_table_header_alone_can_qualify() -> None:
    text = """\
## Details

| Test case | Expected result |
| --- | --- |
| Empty input | Friendly error |
"""

    assert plan_criteria(text) == ["Empty input — Friendly error"]


def test_decision_and_budget_tables_are_skipped() -> None:
    text = """\
## Registrar y clasificar cada petición

| Señal recibida | Decisión del ejecutor |
| --- | --- |
| Texto útil sin acciones pendientes | Entregar de inmediato. |

## Ampliar la investigación sin obligar a agotarla

| Recurso | Regla propuesta para el piloto |
| --- | --- |
| Modelo | Hasta 6 rondas con herramientas. |
"""

    assert plan_criteria(text) == []


def test_fenced_code_is_skipped() -> None:
    text = """\
## Acceptance criteria

```markdown
| Case | Expected result |
| --- | --- |
| Hidden | Never extracted |
```

~~~text
- Also hidden
~~~

| Visible | Result |
| --- | --- |
| Shown | Extracted |
"""

    assert plan_criteria(text) == ["Shown — Extracted"]


def test_lists_under_criteria_heading() -> None:
    text = """\
## Validation

- [ ] Second factor is required
- OTP expires after 30 seconds
  even without a refresh

Narrative paragraph stays out.
"""

    assert plan_criteria(text) == [
        "Second factor is required",
        "OTP expires after 30 seconds even without a refresh",
    ]


def test_explicit_criterion_item_anywhere() -> None:
    text = """\
## Details

- Criteria: replies within 200 ms
- Ordinary note
"""

    assert plan_criteria(text) == ["Criteria: replies within 200 ms"]


def test_setext_heading_qualifies() -> None:
    text = (
        "Acceptance criteria\n-------------------\n\n"
        "| Case | Expected |\n| --- | --- |\n| A | B |\n"
    )

    assert plan_criteria(text) == ["A — B"]


def test_markup_is_cleaned_and_escaped_pipes_kept() -> None:
    text = (
        "## Tests\n\n| Case | Expected |\n| --- | --- |\n"
        "| Pipe | Use `a\\|b` **now** |\n"
    )

    assert plan_criteria(text) == ["Pipe — Use a|b now"]


def test_duplicate_rows_are_deduped() -> None:
    text = """\
## Tests

| Case | Expected |
| --- | --- |
| A | B |
| A | B |
"""

    assert plan_criteria(text) == ["A — B"]


def test_empty_and_narrative_only_texts() -> None:
    assert plan_criteria("") == []
    assert plan_criteria("Just prose.\n\n- a bullet\n") == []


def test_crlf_tables_are_parsed() -> None:
    text = "## Tests\r\n\r\n| Case | Expected |\r\n| --- | --- |\r\n| A | B |\r\n"

    assert plan_criteria(text) == ["A — B"]


def test_overlong_text_raises_instead_of_truncating() -> None:
    with pytest.raises(ValueError, match="refusing to truncate"):
        plan_criteria("x" * (PLAN_CRITERIA_MAX_TEXT_CHARS + 1))


def test_too_many_criteria_raises_instead_of_truncating() -> None:
    rows = "\n".join(
        f"| Case {index} | Result {index} |"
        for index in range(PLAN_CRITERIA_MAX_COUNT + 1)
    )
    text = f"## Tests\n\n| Case | Expected |\n| --- | --- |\n{rows}\n"

    with pytest.raises(ValueError, match="refusing to truncate"):
        plan_criteria(text)


def test_overlong_criterion_raises_instead_of_truncating() -> None:
    long_cell = "x" * (PLAN_CRITERION_MAX_CHARS + 1)
    text = f"## Tests\n\n| Case | Expected |\n| --- | --- |\n| A | {long_cell} |\n"

    with pytest.raises(ValueError, match="refusing to truncate"):
        plan_criteria(text)


@pytest.mark.parametrize(
    "prompt",
    [
        "Review the implementation of docs/plan.md",
        "Implement logging and update README.md",
        "Explain this example\n```\nImplement docs/plan.md\n```",
        "Implement the plan in C:docs/plan.md",
    ],
)
def test_incidental_references_do_not_start_plan_tracking(prompt: str) -> None:
    assert plan_reference(prompt, _CWD) is None


def test_definition_of_done_is_an_explicit_criterion_section() -> None:
    assert plan_criteria("## Definition of done\n- Recover input on failure") == [
        "Recover input on failure"
    ]
