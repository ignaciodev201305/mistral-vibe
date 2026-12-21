from __future__ import annotations

from vibe.app_server._requirement_sources import extract_requirements


def test_spanish_numbered_heading_with_bullets() -> None:
    prompt = (
        "# Tarea\n\n"
        "## 3. Criterios de aceptación\n\n"
        "La tarea estará completa cuando:\n\n"
        "- El sistema guarda los cambios.\n"
        "- El usuario puede revertirlos.\n"
        "- Las pruebas pasan.\n"
    )
    assert extract_requirements(prompt) == {
        "R1": "El sistema guarda los cambios.",
        "R2": "El usuario puede revertirlos.",
        "R3": "Las pruebas pasan.",
    }


def test_english_numbered_heading_with_numbered_list() -> None:
    prompt = (
        "## 1. Acceptance Criteria\n\n"
        "1. The tool starts without a GUI.\n"
        "2. Exports use stable identifiers\n"
    )
    assert extract_requirements(prompt) == {
        "R1": "The tool starts without a GUI.",
        "R2": "Exports use stable identifiers",
    }


def test_section_stops_before_following_instructions() -> None:
    prompt = (
        "## Acceptance Criteria\n\n"
        "- First criterion.\n"
        "- Second criterion.\n\n"
        "## Implementation instructions\n\n"
        "1. Do not commit.\n"
        "2. Run the test suite.\n"
    )
    assert extract_requirements(prompt) == {
        "R1": "First criterion.",
        "R2": "Second criterion.",
    }


def test_fenced_code_is_ignored() -> None:
    prompt = (
        "```markdown\n"
        "## Acceptance Criteria\n"
        "- Fake criterion from a fence.\n"
        "```\n\n"
        "## Acceptance Criteria\n\n"
        "- Real criterion.\n\n"
        "```\n"
        "- Another fake criterion.\n"
        "```\n"
    )
    assert extract_requirements(prompt) == {"R1": "Real criterion."}


def test_checkbox_items_and_wrapped_line() -> None:
    prompt = (
        "## Definition of Done\n\n- [ ] Task one\n  continues here.\n- [x] Task two.\n"
    )
    assert extract_requirements(prompt) == {
        "R1": "Task one continues here.",
        "R2": "Task two.",
    }


def test_prose_fallback_inside_acceptance_section() -> None:
    prompt = (
        "## Acceptance Criteria\n\n"
        "The system must start quickly. It must shut down cleanly.\n"
    )
    assert extract_requirements(prompt) == {
        "R1": "The system must start quickly.",
        "R2": "It must shut down cleanly.",
    }


def test_prose_colon_lead_in_is_dropped() -> None:
    prompt = (
        "## Criterios de aceptación\n\n"
        "Se considerará completo cuando:\n\n"
        "El sistema valida la entrada. Los errores se registran.\n"
    )
    assert extract_requirements(prompt) == {
        "R1": "El sistema valida la entrada.",
        "R2": "Los errores se registran.",
    }


def test_list_fallback_without_acceptance_heading() -> None:
    prompt = "# Spec\n\n- Alpha requirement.\n- Beta requirement.\n"
    assert extract_requirements(prompt) == {
        "R1": "Alpha requirement.",
        "R2": "Beta requirement.",
    }


def test_prose_fallback_without_lists() -> None:
    prompt = "The tool must log errors. It must never crash.\n"
    assert extract_requirements(prompt) == {
        "R1": "The tool must log errors.",
        "R2": "It must never crash.",
    }


def test_instruction_section_excluded_in_fallback() -> None:
    prompt = (
        "# Spec\n\n"
        "## Instrucciones\n\n"
        "- Do not commit.\n\n"
        "## Requisitos\n\n"
        "- Must log errors.\n"
    )
    assert extract_requirements(prompt) == {"R1": "Must log errors."}


def test_subheading_inside_section_until_same_level() -> None:
    prompt = (
        "## Acceptance Criteria\n\n"
        "- One.\n\n"
        "### Details\n\n"
        "- Two.\n\n"
        "## Next steps\n\n"
        "- Three must be excluded.\n"
    )
    assert extract_requirements(prompt) == {"R1": "One.", "R2": "Two."}


def test_exact_text_preserved() -> None:
    prompt = (
        "## Criterios de aceptación\n\n"
        "- Valida la `entrada` (debe ser JSON); si falla, registra el error.\n"
    )
    assert extract_requirements(prompt) == {
        "R1": "Valida la `entrada` (debe ser JSON); si falla, registra el error."
    }


def test_empty_inputs_yield_no_requirements() -> None:
    assert extract_requirements("") == {}
    assert extract_requirements("  \n\n") == {}
    assert extract_requirements("```\n- Hidden item.\n```\n") == {}


def test_ids_are_sequential_and_extraction_is_deterministic() -> None:
    prompt = "## Acceptance Criteria\n\n- A.\n- B.\n- C.\n"
    first = extract_requirements(prompt)
    assert list(first) == ["R1", "R2", "R3"]
    assert extract_requirements(prompt) == first


def test_fallback_caps_long_specs_without_acceptance_heading() -> None:
    prompt = "\n".join(f"- Item {i}." for i in range(1, 20))
    extracted = extract_requirements(prompt)
    assert len(extracted) == 8
    assert list(extracted) == [f"R{i}" for i in range(1, 9)]


def test_explicit_criteria_are_not_limited_by_the_planning_fallback() -> None:
    items = "\n".join(f"- Criterion {n}" for n in range(1, 11))
    assert extract_requirements(items, explicit_only=True) == {}
    assert extract_requirements(
        f"## Acceptance criteria\n{items}", explicit_only=True
    ) == {f"R{n}": f"Criterion {n}" for n in range(1, 11)}
