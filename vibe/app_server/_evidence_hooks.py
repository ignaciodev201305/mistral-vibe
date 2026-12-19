"""Opt-in local session hooks for implementation turns."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from mistralai.vibe.harness._tool_result_text import structured_content_text

import mistralai_vibe_local_harness.protocol as hp
from mistralai_vibe_local_harness.vibe import CompiledHooks, HookContext
from vibe.app_server._evidence_completion import EvidenceCompletion
from vibe.app_server._hook_runner import (
    HOOK_CONTEXT_META_KEY,
    INJECTED_META_KEY,
    OMIT_FROM_CUT_META_KEY,
)
from vibe.app_server._requirement_trace import REQUIREMENTS_BINDING_ID
from vibe.observability.logging import logger

if TYPE_CHECKING:
    from vibe.app_server._review_packet import ReviewPacket

_TOOL = "builtin:evidence_tool"
_FINAL = "builtin:evidence_final"

INSTRUCTIONS = """After implementing changes, distinguish what you implemented from what you verified.
Use the built-in file tools for edits. If permitted, run relevant checks as standalone
bash commands after your last edit. Fix known failures before closing when possible.
Include known counterexamples and missing checks in open, even if the test suite passed.
End your implementation answer with one private JSON line, using only evidence IDs
shown by this turn's bash checks. Example:
<vibe-evidence>{"status":"verified","checks":["ID"],"open":[]}</vibe-evidence>
If blocked, unable to verify, or any issue remains, explain it in your answer and use:
<vibe-evidence>{"status":"partial","checks":[],"open":["unresolved issue"]}</vibe-evidence>
For questions after editing, use partial and name the missing input. Omit the line for ordinary conversation."""


_TRACE_INSTRUCTIONS = """For implementation answers, add a requirements array to the final evidence JSON.
Include one row per ID below. Example row:
{"id":"R1","files":["src/a.py"],"checks":["ID"],"evidence":"test_a PASSED","pending":[]}
Use the exact edited paths and IDs from top-level checks. Quote a distinct complete
stdout line proving each criterion. Use verbose tests when appropriate. Explain the
mapping in your answer. If implementation or verification is incomplete, report partial,
list pending work in the row, and use [] for absent files or checks and "" for absent evidence.
A suite total cannot establish specific behavior. The criteria below quote the request."""


_CROSS_COMPONENT_INSTRUCTIONS = """When edits span multiple subsystems or touch shared contracts, verify each affected
subsystem with passing checks after the last edit (or run a broad suite covering them).
If an affected subsystem cannot be verified, report partial and list it in open."""


def _workspace_cwd(context: HookContext) -> str:
    return str(context.config.workspace.cwd)


class _SessionEvidence:
    """A local session runs one main turn at a time. Never reuse a cancelled turn."""

    def __init__(
        self,
        *,
        adversarial_review: bool,
        cross_component: bool = False,
        invariant_driven: bool = False,
    ) -> None:
        self._adversarial_review = adversarial_review
        self._cross_component = cross_component
        self._invariant_driven = invariant_driven
        self._packet: ReviewPacket | None = None
        self._key: tuple[str, str | None] | None = None
        self._policy = EvidenceCompletion(
            cross_component=cross_component, invariant_driven=invariant_driven
        )

    def _turn(self, context: HookContext) -> EvidenceCompletion:
        key = (context.session_id, context.turn_id)
        if self._key != key:
            self._packet = None
            self._key = key
            self._policy = EvidenceCompletion(
                cross_component=self._cross_component,
                invariant_driven=self._invariant_driven,
                cwd=_workspace_cwd(context),
            )
        return self._policy

    async def start(
        self, event: hp.RustPreAgentTurnHookInput, context: HookContext
    ) -> hp.RustPreAgentTurnHookResult:
        from vibe.app_server._requirement_sources import extract_requirements

        content = list(event.user_content)
        if (
            event.input_kind == "user"
            and context.parent_session_id is None
            and (context.agent is None or context.agent.main)
        ):
            prompt = "\n".join(
                block.text
                for block in content
                if isinstance(block, hp.RustTextContentBlock)
                and not (block.meta or {}).get(HOOK_CONTEXT_META_KEY)
            )
            sources = extract_requirements(prompt)
            cwd = _workspace_cwd(context)
            self._key = (context.session_id, context.turn_id)
            self._policy = EvidenceCompletion(
                requirements=sources,
                cross_component=self._cross_component,
                invariant_driven=self._invariant_driven,
                prompt=prompt,
                cwd=cwd,
            )
            if self._adversarial_review:
                from vibe.app_server._review_packet import ReviewPacket

                self._packet = ReviewPacket(
                    prompt,
                    cross_component=self._cross_component,
                    invariant_driven=self._invariant_driven,
                    cwd=cwd,
                )
            notes: list[str] = []
            if sources:
                criteria = "\n".join(f"{key}: {text}" for key, text in sources.items())
                notes.append(f"{_TRACE_INSTRUCTIONS}\n{criteria}")
            if self._cross_component:
                notes.append(_CROSS_COMPONENT_INSTRUCTIONS)
            if self._invariant_driven:
                from vibe.app_server._invariants import (
                    extract_invariants,
                    format_invariants_instructions,
                )

                invariants = extract_invariants(prompt)
                if invariants:
                    notes.append(format_invariants_instructions(invariants))
            if notes:
                content.append(
                    hp.RustTextContentBlock.model_validate({
                        "text": "\n".join(notes),
                        "_meta": {
                            HOOK_CONTEXT_META_KEY: True,
                            OMIT_FROM_CUT_META_KEY: True,
                        },
                    })
                )
        return hp.RustPreAgentTurnHookResult(
            output=hp.RustPreAgentTurnContinue(user_content=content)
        )

    async def record(
        self, event: hp.RustPostToolCallHookInput, context: HookContext
    ) -> hp.RustPostToolCallHookResult:
        result = event.tool_result
        call = event.tool_call.call
        if context.parent_session_id is None and isinstance(
            call, hp.RustRuntimeBuiltinToolCall
        ):
            result = self._record_builtin(
                context, event.tool_call.call_id, call, result
            )
        return hp.RustPostToolCallHookResult(
            output=hp.RustPostToolCallOutput(tool_result=result)
        )

    def _record_builtin(
        self,
        context: HookContext,
        call_id: str,
        call: hp.RustRuntimeBuiltinToolCall,
        result: hp.RustToolResult,
    ) -> hp.RustToolResult:
        name = call.name.removeprefix("file_system.")
        data = result.structured_content
        failed = isinstance(result, hp.RustToolFailureResult)
        output = ""
        if name == "bash":
            # Bash reports nonzero exits as successful tool executions.
            if isinstance(data, dict):
                failed |= data.get("returncode") != 0 or bool(data.get("timed_out"))
                output = str(data.get("stdout", ""))
            else:
                failed = True

        passed = self._turn(context).record(
            call_id, name, call.arguments, output, failed
        )
        if self._packet is not None and not failed:
            self._packet.record(
                call_id, name, call.arguments, data, result.meta, passed
            )
        if not passed:
            return result

        # Adding content disables the Runtime's structured-only rendering.
        blocks = list(result.content)
        if not blocks:
            blocks.append(hp.RustTextContentBlock(text=structured_content_text(data)))
        blocks.append(hp.RustTextContentBlock(text=f"\nEvidence ID: {call_id}"))
        return result.model_copy(update={"content": blocks})

    async def review(
        self, event: hp.RustCompletionHookInput, context: HookContext
    ) -> hp.RustPostAgentTurnHookResult:
        candidate = event.candidate
        if (
            candidate.finish_reason != "stop"
            or context.parent_session_id is not None
            or (context.agent is not None and not context.agent.main)
        ):
            return _accept()
        text = "".join(
            block.text
            for block in candidate.message.content
            if isinstance(block, hp.RustTextContentBlock)
        )
        policy = self._turn(context)
        decision = policy.evaluate(text)
        if self._packet is not None and decision.reason == "verified":
            from vibe.app_server._adversarial_review import Challenge, review_packet
            from vibe.app_server._evidence_completion import Decision

            packet, self._packet = self._packet, None
            verdict = await review_packet(packet.render(), context)
            if isinstance(verdict, Challenge):
                decision = policy.challenge(verdict.risk, verdict.steps)
            elif verdict is None:
                decision = Decision(
                    "replace",
                    "Partial result. Independent review unavailable.\n\n"
                    + decision.text,
                    "unavailable",
                )
        if decision.action == "accept":
            return _accept()
        logger.info(
            "Evidence completion turn=%s action=%s reason=%s candidate_tokens=%s",
            context.turn_id,
            decision.action,
            decision.reason,
            candidate.usage.total_tokens if candidate.usage else None,
        )
        if decision.action == "retry":
            feedback = hp.RustTextContentBlock.model_validate({
                "text": decision.text,
                "_meta": {INJECTED_META_KEY: True},
            })
            return hp.RustPostAgentTurnHookResult(
                output=hp.RustCompletionHookRetry(feedback=[feedback])
            )
        return hp.RustPostAgentTurnHookResult(
            output=hp.RustCompletionHookAccept(
                acceptance=hp.RustReplaceAssistantContent(
                    content=[hp.RustTextContentBlock(text=decision.text)]
                )
            )
        )


def _accept() -> hp.RustPostAgentTurnHookResult:
    return hp.RustPostAgentTurnHookResult(
        output=hp.RustCompletionHookAccept(acceptance=hp.RustAcceptCandidate())
    )


def with_evidence_hooks(
    hooks: CompiledHooks,
    *,
    trace_requirements: bool = False,
    adversarial_review: bool = False,
    cross_component: bool = False,
    invariant_driven: bool = False,
) -> CompiledHooks:
    session = _SessionEvidence(
        adversarial_review=adversarial_review,
        cross_component=cross_component,
        invariant_driven=invariant_driven,
    )
    order = max((b.order for b in hooks.bindings), default=-1) + 1
    selector = hp.RustAlwaysHookSelector()
    if trace_requirements or invariant_driven:
        binding = hp.RustHarnessHookBinding(
            id=REQUIREMENTS_BINDING_ID,
            point="pre_agent_turn",
            order=order,
            selector=selector,
        )
        hooks = replace(
            hooks,
            bindings=(*hooks.bindings, binding),
            handlers=replace(
                hooks.handlers,
                pre_agent_turn={
                    **hooks.handlers.pre_agent_turn,
                    REQUIREMENTS_BINDING_ID: session.start,
                },
            ),
        )
        order += 1
    # A plain post-agent handler tells Runtime to withhold provisional text
    # until the candidate is accepted, including when the marker is stripped.
    return replace(
        hooks,
        bindings=(
            *hooks.bindings,
            hp.RustHarnessHookBinding(
                id=_TOOL, point="post_tool_call", order=order, selector=selector
            ),
            hp.RustHarnessHookBinding(
                id=_FINAL, point="post_agent_turn", order=order + 1, selector=selector
            ),
        ),
        handlers=replace(
            hooks.handlers,
            post_tool_call={**hooks.handlers.post_tool_call, _TOOL: session.record},
            post_agent_turn={**hooks.handlers.post_agent_turn, _FINAL: session.review},
        ),
    )
