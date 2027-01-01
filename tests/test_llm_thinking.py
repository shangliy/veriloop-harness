"""Unit tests for opt-in GeminiClient thinkingConfig (reasoning_effort)."""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import patch

import pytest

from veriloop_harness.llm import GeminiClient


class _FakeHTTPResponse:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._raw = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, *args: object) -> None:
        return None


def test_default_omits_thinking_config() -> None:
    captured: list[dict[str, Any]] = []

    def fake_urlopen(req, timeout=0):  # type: ignore[no-untyped-def]
        captured.append(json.loads(req.data.decode("utf-8")))
        return _FakeHTTPResponse({"candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": "ok"}]}}]})

    client = GeminiClient(model="gemini-3.1-flash-lite", api_key="test-key")
    with patch("urllib.request.urlopen", side_effect=fake_urlopen):
        client.complete(system_prompt="sys", messages=[{"role": "user", "content": "hi"}])

    assert "thinkingConfig" not in captured[0]["generationConfig"]


def test_reasoning_effort_sets_thinking_level_uppercase() -> None:
    captured: list[dict[str, Any]] = []

    def fake_urlopen(req, timeout=0):  # type: ignore[no-untyped-def]
        captured.append(json.loads(req.data.decode("utf-8")))
        return _FakeHTTPResponse(
            {
                "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5, "thoughtsTokenCount": 42},
                "candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": "ok"}]}}],
            }
        )

    client = GeminiClient(model="gemini-3.1-flash-lite", api_key="test-key", reasoning_effort="medium")
    with patch("urllib.request.urlopen", side_effect=fake_urlopen):
        resp = client.complete(system_prompt="sys", messages=[{"role": "user", "content": "hi"}])

    assert captured[0]["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "MEDIUM"}
    assert resp.usage.thinking_tokens == 42


def test_invalid_reasoning_effort_fails_closed() -> None:
    with pytest.raises(ValueError, match="Unsupported Gemini reasoning_effort"):
        GeminiClient(model="gemini-3.1-flash-lite", api_key="test-key", reasoning_effort="turbo")
