from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from mistralai_vibe_local_harness.vibe import HookContext, LocalRuntimeAdapterConfig
from vibe.app_server import _adversarial_review
from vibe.app_server._evidence_completion import EvidenceCompletion


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [asyncio.CancelledError, TimeoutError])
async def test_review_preserves_cancellation_and_reports_timeouts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, failure: type[BaseException]
) -> None:
    async def interrupted(messages, *, config, route, credential):
        assert len(messages) == 2
        assert route == context.config.active_model
        assert config.retry_max_elapsed_time_s == 0
        assert config.max_tokens <= 2048
        raise failure()

    context = HookContext(
        config=LocalRuntimeAdapterConfig.at(cwd=tmp_path), messages=()
    )
    monkeypatch.setattr(_adversarial_review, "execute_utility_completion", interrupted)
    if failure is asyncio.CancelledError:
        with pytest.raises(asyncio.CancelledError):
            await _adversarial_review.review_packet("{}", context)
    else:
        assert await _adversarial_review.review_packet("{}", context) is None


def test_challenge_uses_the_existing_retry_budget() -> None:
    policy = EvidenceCompletion(requirements={"R1": "Detect changes"})
    policy.record("edit", "write_file", {"path": "a.py"}, "", False)
    assert policy.evaluate("Done").action == "retry"
    result = policy.challenge("stale writes", "save an old revision")
    assert result.action == "replace"
    assert "Partial result" in result.text
    assert "stale writes" in result.text
