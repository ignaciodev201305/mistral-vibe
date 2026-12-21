from __future__ import annotations

from vibe.app_server._task_request import task_request

INSTRUCTIONS = "Follow the system rules.\nObey every applicable instruction."


def _envelope(
    request: str, *, instructions: str = INSTRUCTIONS, folders: str | None = None
) -> str:
    text = (
        "<t3_code_instructions>\n"
        f"{instructions}\n"
        "</t3_code_instructions>\n"
        "<user_request>\n"
        f"{request}\n"
        "</user_request>\n"
    )
    if folders is not None:
        text += f"<workspace_folders>\n{folders}\n</workspace_folders>\n"
    return text


def _handoff(kind: str, summary: str, current: str) -> str:
    return f"Context handoff ({kind}):\n{summary}\nUser message:\n{current}"


def test_plain_prompt_is_returned_unchanged() -> None:
    prompt = "Fix the parser.\n\nIt fails on empty input."

    assert task_request(prompt) == prompt


def test_plain_prompt_whitespace_is_preserved() -> None:
    prompt = "\n  Fix the parser.  \n\n"

    assert task_request(prompt) == prompt


def test_empty_text_is_returned_unchanged() -> None:
    assert task_request("") == ""


def test_plain_prompt_with_user_message_line_is_not_sliced() -> None:
    prompt = "Notes about the format:\nUser message:\nDo the thing.\n"

    assert task_request(prompt) == prompt


def test_plain_prompt_with_context_handoff_prefix_is_not_sliced() -> None:
    prompt = _handoff("full_thread_summary", "Earlier work.", "Now do this.")

    assert task_request(prompt) == prompt


def test_plain_prompt_mentioning_t3_tags_inline_is_unchanged() -> None:
    prompt = "What does a <user_request> section mean in the T3 format?"

    assert task_request(prompt) == prompt


def test_fenced_t3_example_in_plain_prompt_is_not_an_envelope() -> None:
    prompt = (
        "Explain this format:\n\n"
        "```text\n"
        "<t3_code_instructions>\n"
        "Example only.\n"
        "</t3_code_instructions>\n"
        "<user_request>\n"
        "Example request.\n"
        "</user_request>\n"
        "```\n"
    )

    assert task_request(prompt) == prompt


def test_complete_envelope_returns_only_the_trimmed_user_request() -> None:
    text = _envelope(
        "\n\n  Fix the parser.\n\nSecond paragraph.\n\n",
        instructions="## Acceptance Criteria\n- Historical criterion.\n"
        "User message:\nThis line lives in the instructions.",
    )

    assert task_request(text) == "Fix the parser.\n\nSecond paragraph."


def test_envelope_with_workspace_folders_returns_only_the_user_request() -> None:
    text = _envelope(
        "Create the guide.",
        folders="- mistral-vibe (Git repository): /work/mistral-vibe",
    )

    assert task_request(text) == "Create the guide."


def test_blank_lines_between_envelope_blocks_are_accepted() -> None:
    text = (
        "<t3_code_instructions>\n"
        "Be terse.\n"
        "</t3_code_instructions>\n"
        "\n"
        "<user_request>\n"
        "Create the guide.\n"
        "</user_request>\n"
        "\n"
        "<workspace_folders>\n"
        "- /work/mistral-vibe\n"
        "</workspace_folders>\n"
    )

    assert task_request(text) == "Create the guide."


def test_envelope_surrounded_by_blank_lines_returns_the_user_request() -> None:
    text = "\n\n" + _envelope("Create the guide.") + "\n\n"

    assert task_request(text) == "Create the guide."


def test_user_request_internal_formatting_is_preserved() -> None:
    request = "Steps:\n\n  1. Read the file.\n  2. Edit the file.\n\nDone."
    text = _envelope(request)

    assert task_request(text) == request


def test_user_request_with_fenced_code_block_is_preserved() -> None:
    request = 'Run this:\n\n```python\nprint("User message:")\n```'
    text = _envelope(request)

    assert task_request(text) == request


def test_explicit_criteria_in_user_request_are_preserved_verbatim() -> None:
    request = (
        "Create the React guide.\n\n"
        "## Acceptance Criteria\n\n"
        "- The guide exists.\n"
        "- The guide was read back after writing."
    )
    text = _envelope(request)

    assert task_request(text) == request


HISTORICAL_SUMMARY = (
    "Previous task: write the release notes.\n"
    "## Acceptance Criteria\n"
    "- R1: The historical criterion one.\n"
    "- R2: The historical criterion two."
)


def test_full_thread_summary_handoff_returns_only_the_current_message() -> None:
    request = _handoff(
        "full_thread_summary",
        HISTORICAL_SUMMARY,
        "Create the React guide.\n\n"
        "## Acceptance Criteria\n\n"
        "- The guide exists.\n"
        "- The guide was read back after writing.",
    )
    text = _envelope(request)

    assert task_request(text) == (
        "Create the React guide.\n\n"
        "## Acceptance Criteria\n\n"
        "- The guide exists.\n"
        "- The guide was read back after writing."
    )


def test_delta_handoff_returns_only_the_current_message() -> None:
    request = _handoff(
        "delta_since_target_last_seen",
        "Since the last visit: the guide was drafted.",
        "Now fix the heading order.",
    )
    text = _envelope(request, folders="- /work/mistral-vibe")

    assert task_request(text) == "Now fix the heading order."


def test_handoff_current_message_is_trimmed_and_keeps_its_formatting() -> None:
    request = _handoff(
        "full_thread_summary",
        HISTORICAL_SUMMARY,
        "\n\nFirst line.\n\n  Indented detail.\n\n",
    )
    text = _envelope(request)

    assert task_request(text) == "First line.\n\n  Indented detail."


def test_handoff_summary_inline_user_message_mention_is_not_the_separator() -> None:
    summary = 'The last "User message:" asked for this summary.'
    request = _handoff("full_thread_summary", summary, "Create the React guide.")
    text = _envelope(request)

    assert task_request(text) == "Create the React guide."


def test_non_handoff_request_with_user_message_line_is_returned_in_full() -> None:
    request = "Explain this transcript:\n\nUser message:\nHello."
    text = _envelope(request)

    assert task_request(text) == request


def test_unrecognized_handoff_kind_is_ambiguous() -> None:
    request = _handoff("other_summary", "Earlier work.", "Now do this.")
    text = _envelope(request)

    assert task_request(text) == ""


def test_handoff_prefix_not_at_the_start_is_returned_in_full() -> None:
    request = "A short introduction.\n" + _handoff(
        "full_thread_summary", "Earlier work.", "Now do this."
    )
    text = _envelope(request)

    assert task_request(text) == request


def test_handoff_without_user_message_line_returns_empty() -> None:
    request = "Context handoff (full_thread_summary):\nEarlier work only."
    text = _envelope(request)

    assert task_request(text) == ""


def test_handoff_with_two_user_message_lines_returns_empty() -> None:
    request = _handoff(
        "full_thread_summary",
        "Earlier work.\nUser message:\nQuoted earlier message.",
        "Now do this.",
    )
    text = _envelope(request)

    assert task_request(text) == ""


def test_handoff_with_only_an_inline_user_message_returns_empty() -> None:
    request = (
        "Context handoff (full_thread_summary):\n"
        "Earlier work.\n"
        "User message: Now do this."
    )
    text = _envelope(request)

    assert task_request(text) == ""


def test_handoff_with_empty_current_message_returns_empty() -> None:
    request = _handoff("full_thread_summary", "Earlier work.", "\n\n")
    text = _envelope(request)

    assert task_request(text) == ""


def test_envelope_missing_instructions_close_returns_empty() -> None:
    text = (
        "<t3_code_instructions>\n"
        "Be terse.\n"
        "<user_request>\n"
        "Create the guide.\n"
        "</user_request>\n"
    )

    assert task_request(text) == ""


def test_envelope_missing_user_request_close_returns_empty() -> None:
    text = (
        "<t3_code_instructions>\n"
        "Be terse.\n"
        "</t3_code_instructions>\n"
        "<user_request>\n"
        "Create the guide.\n"
    )

    assert task_request(text) == ""


def test_envelope_without_user_request_section_returns_empty() -> None:
    text = (
        "<t3_code_instructions>\n"
        "Be terse.\n"
        "</t3_code_instructions>\n"
        "<workspace_folders>\n"
        "- /work/mistral-vibe\n"
        "</workspace_folders>\n"
    )

    assert task_request(text) == ""


def test_envelope_without_instructions_section_returns_empty() -> None:
    text = "<user_request>\nCreate the guide.\n</user_request>\n"

    assert task_request(text) == ""


def test_envelope_sections_out_of_order_returns_empty() -> None:
    text = (
        "<user_request>\n"
        "Create the guide.\n"
        "</user_request>\n"
        "<t3_code_instructions>\n"
        "Be terse.\n"
        "</t3_code_instructions>\n"
    )

    assert task_request(text) == ""


def test_workspace_folders_before_user_request_returns_empty() -> None:
    text = (
        "<t3_code_instructions>\n"
        "Be terse.\n"
        "</t3_code_instructions>\n"
        "<workspace_folders>\n"
        "- /work/mistral-vibe\n"
        "</workspace_folders>\n"
        "<user_request>\n"
        "Create the guide.\n"
        "</user_request>\n"
    )

    assert task_request(text) == ""


def test_duplicated_user_request_section_returns_empty() -> None:
    text = _envelope("Create the guide.") + (
        "<user_request>\nAnother request.\n</user_request>\n"
    )

    assert task_request(text) == ""


def test_duplicated_instructions_section_returns_empty() -> None:
    text = (
        "<t3_code_instructions>\n"
        "Be terse.\n"
        "</t3_code_instructions>\n"
        "<t3_code_instructions>\n"
        "Be thorough.\n"
        "</t3_code_instructions>\n"
        "<user_request>\n"
        "Create the guide.\n"
        "</user_request>\n"
    )

    assert task_request(text) == ""


def test_duplicated_workspace_folders_section_returns_empty() -> None:
    text = _envelope("Create the guide.", folders="- /work/a") + (
        "<workspace_folders>\n- /work/b\n</workspace_folders>\n"
    )

    assert task_request(text) == ""


def test_opening_tag_sharing_a_line_with_content_returns_empty() -> None:
    text = (
        "<t3_code_instructions> Be terse.\n"
        "</t3_code_instructions>\n"
        "<user_request>\n"
        "Create the guide.\n"
        "</user_request>\n"
    )

    assert task_request(text) == ""


def test_closing_tag_sharing_a_line_with_content_returns_empty() -> None:
    text = (
        "<t3_code_instructions>\n"
        "Be terse.\n"
        "</t3_code_instructions>\n"
        "<user_request>\n"
        "Create the guide.</user_request>\n"
    )

    assert task_request(text) == ""


def test_single_line_envelope_returns_empty() -> None:
    text = (
        "<t3_code_instructions>Be terse.</t3_code_instructions>"
        "<user_request>Create the guide.</user_request>"
    )

    assert task_request(text) == ""


def test_text_after_the_envelope_returns_empty() -> None:
    text = _envelope("Create the guide.") + "An extra line.\n"

    assert task_request(text) == ""


def test_unclosed_workspace_folders_returns_empty() -> None:
    text = _envelope("Create the guide.") + (
        "<workspace_folders>\n- /work/mistral-vibe\n"
    )

    assert task_request(text) == ""


def test_empty_user_request_returns_empty() -> None:
    text = _envelope("\n\n")

    assert task_request(text) == ""
