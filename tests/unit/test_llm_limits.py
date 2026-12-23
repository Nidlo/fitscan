"""Every LLM call is time-bounded, a key cannot fan out many scans a minute,
and Claude is not asked to review the numbers it just produced."""

import asyncio

import pytest

from fitscan.api import dependencies
from fitscan.config import get_settings
from fitscan.llm import anthropic_api_provider
from fitscan.llm.claude_code_provider import ClaudeCodeProvider


@pytest.fixture(autouse=True)
def _fresh_settings(monkeypatch):
    get_settings.cache_clear()
    anthropic_api_provider._anthropic_client.cache_clear()
    yield
    get_settings.cache_clear()
    anthropic_api_provider._anthropic_client.cache_clear()


def test_anthropic_client_has_a_timeout_and_few_retries(monkeypatch):
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "45")
    monkeypatch.setenv("LLM_MAX_RETRIES", "1")
    captured = {}

    class FakeAnthropic:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    import anthropic

    monkeypatch.setattr(anthropic, "Anthropic", FakeAnthropic)

    anthropic_api_provider._anthropic_client("sk-test")

    assert captured["timeout"] == 45.0
    assert captured["max_retries"] == 1


def test_claude_code_call_stops_at_the_timeout(monkeypatch):
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "0.05")

    async def stalled() -> str:
        await asyncio.sleep(5)
        return "late"

    with pytest.raises(TimeoutError):
        ClaudeCodeProvider._run_coro(stalled())


class _FakeRedis:
    def __init__(self, store):
        self._store = store

    def pipeline(self):
        store = self._store
        ops = []

        class Pipe:
            def incr(self, key):
                ops.append(("incr", key))

            def expire(self, key, seconds):
                ops.append(("expire", key))

            def execute(self):
                results = []
                for op, key in ops:
                    if op == "incr":
                        store[key] = store.get(key, 0) + 1
                        results.append(store[key])
                    else:
                        results.append(True)
                return results

        return Pipe()


def test_key_is_limited_per_minute(monkeypatch):
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "3")
    store: dict = {}
    monkeypatch.setattr(
        dependencies, "_rate_limit_redis", lambda _url: _FakeRedis(store)
    )

    results = [dependencies._within_rate_limit("key-a") for _ in range(4)]

    assert results == [True, True, True, False]
    assert dependencies._within_rate_limit("key-b") is True


def test_rate_limit_fails_open_without_redis(monkeypatch):
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "1")

    def broken(_url):
        raise ConnectionError("redis down")

    monkeypatch.setattr(dependencies, "_rate_limit_redis", broken)

    assert dependencies._within_rate_limit("key-a") is True
    assert dependencies._within_rate_limit("key-a") is True
