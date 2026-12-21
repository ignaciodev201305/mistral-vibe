"""Select the current request for verification without rewriting model input."""

from __future__ import annotations

from vibe.app_server._requirement_sources import visible_lines

_HANDOFF_HEADERS = {
    "Context handoff (full_thread_summary):",
    "Context handoff (delta_since_target_last_seen):",
}
_ENVELOPE = (
    "<t3_code_instructions>",
    "</t3_code_instructions>",
    "<user_request>",
    "</user_request>",
)


def task_request(text: str) -> str:
    if not text.lstrip().startswith((_ENVELOPE[0], _ENVELOPE[2])):
        return text

    lines = text.splitlines()
    markers = [
        (i, line.strip())
        for i, line in enumerate(visible_lines(text))
        if line.strip() in _ENVELOPE
    ]
    if tuple(tag for _, tag in markers) != _ENVELOPE:
        return ""

    if any(line.strip() for line in lines[markers[1][0] + 1 : markers[2][0]]):
        return ""
    tail = "\n".join(lines[markers[3][0] + 1 :]).strip()
    for name in ("runtime_info", "pull_request_linking", "workspace_folders"):
        if tail.startswith(f"<{name}>"):
            _, end, tail = tail.partition(f"</{name}>")
            if not end:
                return ""
            tail = tail.strip()
    if tail:
        return ""
    request = "\n".join(lines[markers[2][0] + 1 : markers[3][0]]).strip()
    return _current_message(request)


def _current_message(request: str) -> str:
    if not request.startswith("Context handoff"):
        return request
    if request.partition("\n")[0].strip() not in _HANDOFF_HEADERS:
        return ""
    boundaries = [
        i
        for i, line in enumerate(visible_lines(request))
        if line.strip() == "User message:"
    ]
    if len(boundaries) != 1:
        return ""
    return "\n".join(request.splitlines()[boundaries[0] + 1 :]).strip()
