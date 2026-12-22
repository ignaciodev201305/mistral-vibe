from __future__ import annotations

from vibe.app_server._prose_audit import audit_text


def _lines(path: str, text: str) -> list[int]:
    return [line for line, _reason in audit_text(path, text)]


def test_clean_english_markdown_has_no_findings() -> None:
    text = (
        "# Project\n\n"
        "This file is correct and complete. Run the tests before opening a pull "
        "request, and keep the public prose in English.\n"
    )

    assert audit_text("README.md", text) == []


def test_empty_text_has_no_findings() -> None:
    assert audit_text("README.md", "") == []
    assert audit_text("skills/x/SKILL.md", " \n\n") == []


def test_spanish_last_line_of_skill_is_detected() -> None:
    # The seeded regression: a valid English description prefix must not
    # hide a Spanish sentence appended later in the same skill.
    text = (
        "---\n"
        "name: council\n"
        "description: Review a decision from several perspectives. Use when "
        "the user wants a balanced second opinion on a plan.\n"
        "---\n\n"
        "# Council\n\n"
        "This body is written in English and explains the review process.\n"
        "Esta última línea quedó sin traducir.\n"
    )

    result = audit_text("skills/council/SKILL.md", text)

    assert [line for line, _ in result] == [9]
    assert "última línea" not in result[0][1]


def test_spanish_clause_without_accents_is_detected() -> None:
    text = (
        "Una clausula en espanol sin tildes dentro de un parrafo en ingles "
        "debe detectarse igual.\n"
    )

    assert _lines("README.md", text) == [1]


def test_mixed_spanish_clause_inside_english_sentence() -> None:
    text = (
        "Follow the steps in order. Run this command para validar el "
        "resultado antes de entregar la tarea.\n"
    )

    result = audit_text("docs/guide.md", text)

    assert [line for line, _ in result] == [1]
    assert "validar el resultado" not in result[0][1]


def test_contract_literal_is_preserved_in_its_position() -> None:
    text = (
        "Use `--evidence-outcome confirmado` to record the final state "
        "of the run before closing the task.\n"
    )

    assert audit_text("README.md", text) == []


def test_same_word_in_unauthorized_prose_is_flagged() -> None:
    text = (
        "Use `--evidence-outcome confirmado` for the record, and luego "
        "valida el resultado completo.\n"
    )

    assert _lines("README.md", text) == [1]


def test_flag_value_without_backticks_is_a_contract() -> None:
    text = "Pass --evidence-outcome confirmado to keep the current behaviour.\n"

    assert audit_text("README.md", text) == []


def test_spanish_in_table_cell_alt_text_and_nested_list() -> None:
    text = (
        "# Guide\n\n"
        "| Step | Notes |\n"
        "| --- | --- |\n"
        "| 1 | El archivo se eliminó sin previo aviso |\n\n"
        "![Diagrama del flujo de trabajo](flow.png)\n\n"
        "- Outer item\n"
        "  - Inner item en español sin traducir todavía\n"
    )

    assert _lines("README.md", text) == [5, 7, 10]


def test_spanish_in_code_example_comment() -> None:
    text = (
        "Example:\n\n"
        "```python\n"
        "# Configura el archivo de salida y valida el resultado\n"
        'print("ok")\n'
        "```\n"
    )

    result = audit_text("README.md", text)

    assert [line for line, _ in result] == [4]
    assert "example" in result[0][1].casefold()


def test_non_comment_code_is_a_literal_not_prose() -> None:
    text = (
        "```python\n"
        'message = "El archivo se eliminó sin previo aviso"\n'
        "print(message)\n"
        "```\n"
    )

    assert audit_text("README.md", text) == []


def test_inline_code_span_is_a_literal() -> None:
    text = "The command `el archivo se eliminó ayer` writes one log line.\n"

    assert audit_text("README.md", text) == []


def test_spanish_in_html_comment() -> None:
    text = "Good text.\n<!-- Revisa el archivo antes de entregar el resultado -->\n"

    assert _lines("README.md", text) == [2]


def test_localized_document_is_authorized() -> None:
    text = "Este archivo está completo y validado antes de la entrega.\n"

    assert audit_text("README.es.md", text) == []
    assert audit_text("docs/es/guide.md", text) == []


def test_language_selector_line_is_not_flagged() -> None:
    text = (
        "Idioma: [English](README.md) | [Español](README.es.md)\n\n"
        "This text is correct and complete.\n"
    )

    assert audit_text("README.md", text) == []


def test_shared_words_and_proper_names_do_not_block() -> None:
    text = (
        "The red pie is no solo act. José María reviewed the chart, "
        "and the office in El Paso stays open during the total review.\n"
    )

    assert audit_text("README.md", text) == []


def test_scattered_foreign_words_do_not_block_a_long_sentence() -> None:
    text = (
        "The guide describes how the archivo is named and how the migration "
        "index and the final notes are arranged for readers of this page.\n"
    )

    assert audit_text("README.md", text) == []


def test_short_spanish_fragment_is_detected() -> None:
    assert _lines("README.md", "Gracias.\n") == [1]


def test_skill_frontmatter_description_in_spanish() -> None:
    text = (
        "---\n"
        "name: council\n"
        "description: Revisa el archivo y valida el resultado completo\n"
        "---\n\n"
        "Body in English.\n"
    )

    assert _lines("skills/council/SKILL.md", text) == [3]


def test_yaml_prose_value_and_contract_values() -> None:
    text = (
        "name: council\n"
        "description: Revisa el archivo y valida el resultado\n"
        "outcome: confirmado\n"
        "version: 1.2.3\n"
    )

    assert _lines("config.yaml", text) == [2]


def test_yaml_block_scalar_description() -> None:
    text = (
        "description: |\n"
        "  Revisa el archivo y valida el resultado\n"
        "  antes de entregar la tarea.\n"
        "name: council\n"
    )

    assert _lines("config.yml", text) == [2, 3]


def test_yaml_comment_in_spanish() -> None:
    text = "# Configura el archivo de salida antes de ejecutar\nname: x\n"

    assert _lines("config.yaml", text) == [1]


def test_standalone_code_comment_and_unaudited_clean_file() -> None:
    spanish = "# Configura el archivo de salida\nprint(1)\n"
    clean = "# Set up the output file\nprint(1)\n"

    assert _lines("example.py", spanish) == [1]
    clean_result = audit_text("example.py", clean)
    assert [line for line, _ in clean_result] == [1]
    assert "not audited" in clean_result[0][1]


def test_unclosed_fence_is_blocking_uncertainty() -> None:
    text = "# Title\n\n```python\nprint(1)\n"

    result = audit_text("README.md", text)

    assert [line for line, _ in result] == [3]
    assert "not audited" in result[0][1]


def test_unclosed_frontmatter_is_blocking_uncertainty() -> None:
    text = "---\nname: x\ndescription: Fine text in English here\n\nBody.\n"

    result = audit_text("skills/x/SKILL.md", text)

    assert [line for line, _ in result] == [1]
    assert "not audited" in result[0][1]


def test_unclosed_html_comment_is_blocking_uncertainty() -> None:
    result = audit_text("README.md", "Good text.\n<!-- never closed\n")

    assert [line for line, _ in result] == [2]
    assert "not audited" in result[0][1]


def test_unsupported_format_and_binary_content_are_uncertainty() -> None:
    unsupported = audit_text("data.json", '{"key": "value"}\n')
    binary = audit_text("README.md", "text\x00more text here\n")

    assert [line for line, _ in unsupported] == [1]
    assert "not audited" in unsupported[0][1]
    assert [line for line, _ in binary] == [1]
    assert "not audited" in binary[0][1]


def test_reasons_are_brief_and_never_echo_content() -> None:
    text = "El resultado final se entregó sin revisar el archivo completo.\n"

    result = audit_text("README.md", text)

    assert len(result) == 1
    assert result[0][0] == 1
    assert result[0][1]
    assert "resultado" not in result[0][1]
    assert "archivo" not in result[0][1]
