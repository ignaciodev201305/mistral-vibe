from __future__ import annotations

import asyncio
import logging
from pathlib import Path

import pytest

from mistralai_vibe_local_harness.protocol import RustTokenUsage
from mistralai_vibe_local_harness.vibe import (
    HookContext,
    LocalRuntimeAdapterConfig,
    ProviderAuthRequired,
    UtilityReply,
)
from mistralai_vibe_local_harness.vibe.completion_profile import REASONING_LOWEST
from vibe.app_server import _adversarial_review
from vibe.app_server._adversarial_review import Challenge, Clear
from vibe.app_server._evidence_completion import EvidenceCompletion

_USAGE = RustTokenUsage(input_tokens=10, output_tokens=5, total_tokens=15)


def _reply(text: str, *, finish_reason: str = "stop") -> UtilityReply:
    return UtilityReply(text=text, usage=_USAGE, finish_reason=finish_reason)


def _context(tmp_path: Path, **config: object) -> HookContext:
    return HookContext(
        config=LocalRuntimeAdapterConfig.at(cwd=tmp_path, **config), messages=()
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [asyncio.CancelledError, TimeoutError])
async def test_review_preserves_cancellation_and_reports_timeouts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, failure: type[BaseException]
) -> None:
    async def interrupted(messages, *, config, route, credential):
        assert len(messages) == 2
        assert route.model == context.config.active_model.model
        assert route.request_thinking == REASONING_LOWEST
        assert config.retry_max_elapsed_time_s == 0
        assert config.max_tokens <= 4096
        raise failure()

    context = _context(tmp_path)
    monkeypatch.setattr(_adversarial_review, "execute_utility_completion", interrupted)
    if failure is asyncio.CancelledError:
        with pytest.raises(asyncio.CancelledError):
            await _adversarial_review.review_packet("{}", context)
    else:
        assert await _adversarial_review.review_packet("{}", context) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('{"verdict":"clear"}', Clear(verdict="clear")),
        (
            '{"verdict":"challenge","risk":"stale write","steps":"reload and check"}',
            Challenge(
                verdict="challenge", risk="stale write", steps="reload and check"
            ),
        ),
        ('```json\n{"verdict":"clear"}\n```', Clear(verdict="clear")),
        ('```\n{"verdict":"clear"}\n```', Clear(verdict="clear")),
        ('  ```json\n{"verdict":"clear"}\n```  ', Clear(verdict="clear")),
        (
            '```json\n{"verdict":"challenge","risk":"r","steps":"s"}\n```',
            Challenge(verdict="challenge", risk="r", steps="s"),
        ),
        ('```json\r\n{"verdict":"clear"}\r\n```', Clear(verdict="clear")),
        ('prefix ```json\n{"verdict":"clear"}\n```', Clear(verdict="clear")),
        ('```json\n{"verdict":"clear"}\n``` trailing prose', Clear(verdict="clear")),
        (
            'Here is the verdict:\n```json\n{"verdict":"clear"}\n```\nThat is all.',
            Clear(verdict="clear"),
        ),
    ],
)
async def test_review_accepts_plain_and_fenced_json(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    text: str,
    expected: Clear | Challenge,
) -> None:
    async def complete(messages, *, config, route, credential):
        return _reply(text)

    context = _context(tmp_path)
    monkeypatch.setattr(_adversarial_review, "execute_utility_completion", complete)
    result = await _adversarial_review.review_packet("{}", context)
    assert result == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "text",
    [
        'Here is the verdict: {"verdict":"clear"}',
        '{"verdict":"clear"} hope this helps',
        '```json\n{"verdict":"clear"}\n```\n```json\n{"verdict":"clear"}\n```',
        '```json\n{"verdict":"clear"}```',
        '```json\n{"verdict":"clear","extra":1}\n```',
        '```json\n{"verdict":"unknown"}\n```',
        "```json\nnot json\n```",
        "",
        "   ",
    ],
)
async def test_review_rejects_prose_malformed_fences_and_invalid_fields(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, text: str
) -> None:
    async def complete(messages, *, config, route, credential):
        return _reply(text)

    context = _context(tmp_path)
    monkeypatch.setattr(_adversarial_review, "execute_utility_completion", complete)
    assert await _adversarial_review.review_packet("{}", context) is None


@pytest.mark.asyncio
async def test_review_lowers_thinking_and_caps_max_tokens(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    captured: dict[str, object] = {}

    async def complete(messages, *, config, route, credential):
        captured["config"] = config
        captured["route"] = route
        return _reply('{"verdict":"clear"}')

    context = _context(tmp_path, thinking="max", max_tokens=8192)
    monkeypatch.setattr(_adversarial_review, "execute_utility_completion", complete)
    result = await _adversarial_review.review_packet("{}", context)
    assert result == Clear(verdict="clear")

    config = captured["config"]
    route = captured["route"]
    assert isinstance(config, LocalRuntimeAdapterConfig)
    assert config.max_tokens == 4096
    assert config.retry_max_elapsed_time_s == 0
    assert isinstance(route, type(context.config.active_model))
    assert route.model == context.config.active_model.model
    assert route.thinking == "max"
    assert route.request_thinking == REASONING_LOWEST


@pytest.mark.asyncio
async def test_review_logs_finish_reason_when_not_stop(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    async def complete(messages, *, config, route, credential):
        return _reply('{"verdict":"clear"}', finish_reason="length")

    context = _context(tmp_path)
    monkeypatch.setattr(_adversarial_review, "execute_utility_completion", complete)
    with caplog.at_level(logging.WARNING, logger="vibe"):
        assert await _adversarial_review.review_packet("{}", context) is None
    warnings = [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.WARNING
    ]
    assert any("finish_reason=length" in message for message in warnings)


@pytest.mark.asyncio
async def test_review_logs_timeout(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    async def complete(messages, *, config, route, credential):
        raise TimeoutError

    context = _context(tmp_path)
    monkeypatch.setattr(_adversarial_review, "execute_utility_completion", complete)
    with caplog.at_level(logging.WARNING, logger="vibe"):
        assert await _adversarial_review.review_packet("{}", context) is None
    warnings = [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.WARNING
    ]
    assert any("timeout" in message for message in warnings)


@pytest.mark.asyncio
async def test_review_logs_invalid_json(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    async def complete(messages, *, config, route, credential):
        return _reply("not json at all")

    context = _context(tmp_path)
    monkeypatch.setattr(_adversarial_review, "execute_utility_completion", complete)
    with caplog.at_level(logging.WARNING, logger="vibe"):
        assert await _adversarial_review.review_packet("{}", context) is None
    warnings = [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.WARNING
    ]
    assert any("invalid_json" in message for message in warnings)
    assert any("json_invalid" in message for message in warnings)


@pytest.mark.asyncio
async def test_review_logs_auth_required(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    class AuthRequiredCredentials:
        async def resolve(self):
            return ProviderAuthRequired(
                reason="missing", provider="mistral", message="no API key"
            )

        async def reject(self, *, observed_revision: str, reason: str) -> None:
            pass

    context = _context(tmp_path, credentials=AuthRequiredCredentials())
    with caplog.at_level(logging.WARNING, logger="vibe"):
        assert await _adversarial_review.review_packet("{}", context) is None
    warnings = [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.WARNING
    ]
    assert any("auth_required" in message for message in warnings)


@pytest.mark.asyncio
async def test_review_logs_outcome_in_final_info(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    async def complete(messages, *, config, route, credential):
        return _reply("garbage", finish_reason="length")

    context = _context(tmp_path)
    monkeypatch.setattr(_adversarial_review, "execute_utility_completion", complete)
    with caplog.at_level(logging.INFO, logger="vibe"):
        assert await _adversarial_review.review_packet("{}", context) is None
    infos = [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.INFO
    ]
    assert any("outcome=finish_reason=length" in message for message in infos)


def test_challenge_truncates_oversized_risk_and_steps() -> None:
    challenge = Challenge(
        verdict="challenge", risk="  " + "r" * 600 + "  ", steps="s" * 1200
    )
    assert challenge.risk == "r" * 500
    assert challenge.steps == "s" * 1000


@pytest.mark.asyncio
async def test_review_accepts_and_truncates_oversized_challenge_fields(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    long_risk = "r" * 600
    long_steps = "s" * 1200

    async def complete(messages, *, config, route, credential):
        assert config.max_tokens is not None and config.max_tokens <= 4096
        assert route.request_thinking == REASONING_LOWEST
        return _reply(
            '{"verdict":"challenge","risk":"'
            + long_risk
            + '","steps":"'
            + long_steps
            + '"}'
        )

    context = _context(tmp_path)
    monkeypatch.setattr(_adversarial_review, "execute_utility_completion", complete)
    result = await _adversarial_review.review_packet("{}", context)
    assert isinstance(result, Challenge)
    assert result.risk == "r" * 500
    assert result.steps == "s" * 1000


@pytest.mark.asyncio
async def test_review_logs_validation_detail_without_leaking_reply_text(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    async def complete(messages, *, config, route, credential):
        return _reply('{"verdict":"clear","extra":"SECRET_SENTINEL_VALUE"}')

    context = _context(tmp_path)
    monkeypatch.setattr(_adversarial_review, "execute_utility_completion", complete)
    with caplog.at_level(logging.WARNING, logger="vibe"):
        assert await _adversarial_review.review_packet("{}", context) is None
    warnings = [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.WARNING
    ]
    assert any("invalid_json" in message for message in warnings)
    assert any("extra_forbidden" in message for message in warnings)
    assert all("SECRET_SENTINEL_VALUE" not in message for message in warnings)


def test_challenge_uses_the_existing_retry_budget() -> None:
    policy = EvidenceCompletion(requirements={"R1": "Detect changes"})
    policy.record("edit", "write_file", {"path": "a.py"}, "", False)
    assert policy.evaluate("Done").action == "retry"
    result = policy.challenge("stale writes", "save an old revision")
    assert result.action == "replace"
    assert "Partial result" in result.text
    assert "stale writes" in result.text
