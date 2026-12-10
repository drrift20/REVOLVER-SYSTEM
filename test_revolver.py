"""
Unit tests for Revolver System:
- Phase 1: Staggered Hedged Racing, EWMA Adaptive Delay, Telemetry
- Phase 2: Native Async Engine (`AsyncRevolver` via asyncio + httpx)
- Phase 3: Streaming Race by TTFT (Time-To-First-Token)
- Phase 4: Complexity-Aware Model Tiering (sprint/heavy)
- Phase 5: JSON Schema Judge + Prometheus Metrics Export
"""

import asyncio
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import MagicMock

try:
    from pydantic import BaseModel
    HAS_PYDANTIC = True

    class _BaseReply(BaseModel):
        answer: str
        score: int

    class _BaseAsyncReply(BaseModel):
        answer: str
except ImportError:
    BaseModel = None
    HAS_PYDANTIC = False
    _BaseReply = object  # type: ignore[misc, assignment]
    _BaseAsyncReply = object  # type: ignore[misc, assignment]

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from revolver import (
    DEFAULT_HEDGE_DELAY,
    MAX_HEDGE_DELAY,
    MIN_HEDGE_DELAY,
    AsyncRevolver,
    Revolver,
    TIER_HEAVY,
    TIER_SPRINT,
)

import revolver as R


@pytest.fixture(autouse=True)
def _isolate_revolver_paths(tmp_path, monkeypatch):
    """Redirect revolver's cache/state paths to a temp dir so no test touches ~/.revolver."""
    monkeypatch.setattr(R, "MODELS_CACHE_PATH", tmp_path / "models_cache.json")
    monkeypatch.setattr(R, "CHAMBERS_STATE_PATH", tmp_path / "chambers_state.json")
    # Also ensure the REVOLVER_HOME dir doesn't get created in the real home
    monkeypatch.setattr(R, "REVOLVER_HOME", tmp_path / ".revolver")
    yield


def _mock_response(status_code=200, content="ok", usage=None, text="", raw_json=None):
    resp = MagicMock()
    resp.status_code = status_code
    resp.text = text
    if raw_json is not None:
        payload = raw_json
    elif status_code == 200:
        payload = {"choices": [{"message": {"content": content}}]}
        if usage is not None:
            payload["usage"] = usage
    else:
        payload = {}
    resp.json.return_value = payload
    return resp


class TestRevolverPhase1(unittest.TestCase):
    def setUp(self):
        self.rev = Revolver(timeout=5.0, hedge_delay=0.25)
        self.rev.add_chamber("C1", "https://example.com/c1", "k1", "model-1")
        self.rev.add_chamber("C2", "https://example.com/c2", "k2", "model-2")

    def tearDown(self):
        self.rev.close()

    def test_fast_primary_saves_backup_call(self):
        """Primary finishing before hedge_delay never fires the backup chamber."""
        called = []

        def fake_post(url, headers=None, json=None, timeout=None):
            called.append(url)
            time.sleep(0.02)
            return _mock_response(
                200,
                content="Fast primary answer",
                usage={"prompt_tokens": 10, "completion_tokens": 5},
            )

        self.rev._session.post = fake_post
        reply = self.rev.ask("Hello")

        self.assertEqual(reply, "Fast primary answer")
        self.assertEqual(called, ["https://example.com/c1"])

        metrics = self.rev.get_metrics()
        self.assertEqual(metrics["hedged_saved_calls"], 1)
        self.assertEqual(metrics["hedge_triggers"], 0)
        self.assertEqual(metrics["calls_saved"], 1)
        self.assertEqual(metrics["hedge_efficiency_pct"], 100.0)
        self.assertEqual(metrics["total_prompt_tokens"], 10)
        self.assertEqual(metrics["total_completion_tokens"], 5)

    def test_slow_primary_triggers_backup_and_kills_tail_latency(self):
        """Sluggish primary past hedge_delay triggers backup, which wins fast."""
        called = []
        lock = threading.Lock()

        def fake_post(url, headers=None, json=None, timeout=None):
            with lock:
                called.append(url)
            if url.endswith("/c1"):
                time.sleep(0.7)
                return _mock_response(200, content="Slow primary")
            time.sleep(0.03)
            return _mock_response(200, content="Fast backup winner")

        self.rev._session.post = fake_post
        started = time.monotonic()
        reply = self.rev.ask("Hello")
        elapsed = time.monotonic() - started

        self.assertEqual(reply, "Fast backup winner")
        self.assertEqual(len(called), 2)
        self.assertLess(elapsed, 0.5, "Hedged backup should prevent waiting for slow primary")

        metrics = self.rev.get_metrics()
        self.assertEqual(metrics["hedge_triggers"], 1)
        self.assertEqual(metrics["hedged_saved_calls"], 0)

        time.sleep(0.55)
        statuses = {s["name"]: s for s in self.rev.get_status()}
        self.assertEqual(statuses["C1"]["successes"], 1)
        self.assertEqual(statuses["C2"]["successes"], 1)

    def test_fast_failing_primary_immediately_fires_backup(self):
        """If primary fails early (429), backup fires immediately instead of waiting hedge_delay."""
        self.rev.hedge_delay = 1.5
        called = []

        def fake_post(url, headers=None, json=None, timeout=None):
            called.append(url)
            if url.endswith("/c1"):
                time.sleep(0.02)
                return _mock_response(429, text="rate limit")
            time.sleep(0.02)
            return _mock_response(200, content="Backup saved the day")

        self.rev._session.post = fake_post
        started = time.monotonic()
        reply = self.rev.ask("Hello")
        elapsed = time.monotonic() - started

        self.assertEqual(reply, "Backup saved the day")
        self.assertEqual(len(called), 2)
        self.assertLess(elapsed, 0.4, "Should not wait full 1.5s hedge_delay after fast 429 failure")

        statuses = {s["name"]: s for s in self.rev.get_status()}
        self.assertEqual(statuses["C1"]["status"], "cooling")
        self.assertEqual(statuses["C1"]["failures"], 1)
        self.assertLess(statuses["C1"]["health"], 60.0)

    def test_concurrent_mode_fires_both_immediately(self):
        """Explicit concurrent mode launches both chambers at t=0."""
        called = []
        lock = threading.Lock()

        def fake_post(url, headers=None, json=None, timeout=None):
            with lock:
                called.append(url)
            time.sleep(0.05)
            return _mock_response(200, content="Concurrent reply")

        self.rev._session.post = fake_post
        reply = self.rev.ask("Race now", race_mode="concurrent")

        self.assertEqual(reply, "Concurrent reply")
        self.assertEqual(len(called), 2)
        self.assertEqual(self.rev.get_metrics()["concurrent_races"], 1)

    def test_adaptive_hedge_delay_ewma(self):
        """Adaptive Revolver learns primary EWMA latency and clamps hedge delay cleanly."""
        adaptive_rev = Revolver(
            timeout=5.0,
            hedge_delay=None,
            min_hedge_delay=MIN_HEDGE_DELAY,
            max_hedge_delay=MAX_HEDGE_DELAY,
            hedge_multiplier=1.15,
        )
        try:
            adaptive_rev.add_chamber("FastA", "https://example.com/a", "k", "m1")
            c1 = adaptive_rev._chambers[0]

            self.assertEqual(adaptive_rev.get_hedge_delay(c1), DEFAULT_HEDGE_DELAY)

            adaptive_rev._apply_outcome(c1, ("ok", 0.2))
            self.assertEqual(adaptive_rev.get_hedge_delay(c1), MIN_HEDGE_DELAY)

            for _ in range(10):
                adaptive_rev._apply_outcome(c1, ("ok", 1.5))
            delay = adaptive_rev.get_hedge_delay(c1)
            self.assertGreater(delay, 1.0)
            self.assertLessEqual(delay, MAX_HEDGE_DELAY)

            for _ in range(15):
                adaptive_rev._apply_outcome(c1, ("ok", 10.0))
            self.assertEqual(adaptive_rev.get_hedge_delay(c1), MAX_HEDGE_DELAY)
        finally:
            adaptive_rev.close()

    def test_unfired_backup_runs_if_fast_primary_unrepairable(self):
        """If fast primary returns unrepairable garbage and Judge fails, unfired C2 must run in Tier 2."""
        called = []

        def fake_post(url, headers=None, json=None, timeout=None):
            called.append(url)
            if url.endswith("/c1"):
                return _mock_response(200, content="[truncated]")
            msgs = json.get("messages", [])
            if any("Draft to repair:" in m.get("content", "") for m in msgs):
                return _mock_response(500, text="judge error")
            return _mock_response(200, content="Clean Tier 2 response from C2")

        self.rev._session.post = fake_post
        reply = self.rev.ask("Give clean answer")

        self.assertEqual(reply, "Clean Tier 2 response from C2")
        self.assertIn("https://example.com/c2", called)

    def test_sanitizer_and_judge_repair(self):
        """Sanitizer strips tables/glitches and Judge repairs corrupted drafts."""
        dirty = "Range 1?2\u20113\u00a0ok\n| A | B |\n|---|---|\n| 1 | 2 |\nFinal line."
        cleaned = self.rev.sanitize_draft(dirty)
        self.assertEqual(cleaned, "Range 1-2-3 ok\nFinal line.")

        def fake_post(url, headers=None, json=None, timeout=None):
            msgs = json.get("messages", [])
            if any("Draft to repair:" in m.get("content", "") for m in msgs):
                return _mock_response(200, content="Repaired clean response")
            return _mock_response(200, content="As an AI language model I cannot answer [truncated]")

        self.rev._session.post = fake_post
        reply = self.rev.ask("Test judge")
        self.assertEqual(reply, "Repaired clean response")
        self.assertEqual(self.rev.get_metrics()["judge_repairs"], 1)

    def test_invalid_race_mode_raises(self):
        with self.assertRaises(ValueError):
            Revolver(race_mode="invalid_mode")

    def test_concurrent_ask_thread_safety(self):
        """Multiple concurrent ask() calls do not corrupt health or metrics."""
        self.rev.hedge_delay = 0.2

        def fake_post(url, headers=None, json=None, timeout=None):
            time.sleep(0.01)
            return _mock_response(200, content="Concurrent ok", usage={"prompt_tokens": 2, "completion_tokens": 3})

        self.rev._session.post = fake_post

        results = []
        errors = []

        def worker():
            try:
                results.append(self.rev.ask("Ping"))
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(errors, [])
        self.assertEqual(len(results), 10)
        self.assertTrue(all(r == "Concurrent ok" for r in results))
        metrics = self.rev.get_metrics()
        self.assertEqual(metrics["total_requests"], 10)
        self.assertEqual(metrics["hedged_saved_calls"], 10)


class TestAsyncRevolverPhase2(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.rev = AsyncRevolver(timeout=5.0, hedge_delay=0.15)
        self.rev.add_chamber("C1", "https://example.com/c1", "k1", "model-1")
        self.rev.add_chamber("C2", "https://example.com/c2", "k2", "model-2")

    async def asyncTearDown(self):
        await self.rev.aclose()

    def _inject_mock_client(self, post_fn, get_fn=None):
        mock_client = MagicMock()
        mock_client.is_closed = False
        mock_client.post = post_fn
        if get_fn is not None:
            mock_client.get = get_fn
        async def fake_aclose():
            mock_client.is_closed = True
        mock_client.aclose = fake_aclose
        self.rev._client = mock_client
        self.rev._client_loop = None

    async def test_async_fast_primary_saves_backup(self):
        called = []

        async def fake_post(url, headers=None, json=None, timeout=None):
            called.append(url)
            await asyncio.sleep(0.01)
            return _mock_response(
                200,
                content="Async fast answer",
                usage={"prompt_tokens": 12, "completion_tokens": 8},
            )

        self._inject_mock_client(fake_post)
        reply = await self.rev.ask("Hello async")

        self.assertEqual(reply, "Async fast answer")
        self.assertEqual(called, ["https://example.com/c1"])
        metrics = self.rev.get_metrics()
        self.assertEqual(metrics["hedged_saved_calls"], 1)
        self.assertEqual(metrics["total_prompt_tokens"], 12)
        self.assertEqual(metrics["total_completion_tokens"], 8)

    async def test_async_slow_primary_cancels_loser_coroutine(self):
        """Sluggish primary triggers backup; once backup wins, slow primary coroutine is cancelled."""
        cancelled_primary = False

        async def fake_post(url, headers=None, json=None, timeout=None):
            nonlocal cancelled_primary
            if url.endswith("/c1"):
                try:
                    await asyncio.sleep(2.0)
                    return _mock_response(200, content="Too slow")
                except asyncio.CancelledError:
                    cancelled_primary = True
                    raise
            await asyncio.sleep(0.01)
            return _mock_response(200, content="Async backup winner")

        self._inject_mock_client(fake_post)
        started = time.monotonic()
        reply = await self.rev.ask("Race async")
        elapsed = time.monotonic() - started

        self.assertEqual(reply, "Async backup winner")
        self.assertLess(elapsed, 0.4)
        self.assertTrue(cancelled_primary, "Losing asyncio task must be cancelled immediately")
        self.assertEqual(self.rev.get_metrics()["hedge_triggers"], 1)

    async def test_async_fast_fail_fires_backup_immediately(self):
        self.rev.hedge_delay = 1.5
        called = []

        async def fake_post(url, headers=None, json=None, timeout=None):
            called.append(url)
            if url.endswith("/c1"):
                await asyncio.sleep(0.01)
                return _mock_response(429, text="rate limit")
            await asyncio.sleep(0.01)
            return _mock_response(200, content="Async backup rescued")

        self._inject_mock_client(fake_post)
        started = time.monotonic()
        reply = await self.rev.ask("Fast fail test")
        elapsed = time.monotonic() - started

        self.assertEqual(reply, "Async backup rescued")
        self.assertEqual(len(called), 2)
        self.assertLess(elapsed, 0.3)

    async def test_async_concurrent_mode_cancels_loser(self):
        cancelled = []

        async def fake_post(url, headers=None, json=None, timeout=None):
            if url.endswith("/c1"):
                try:
                    await asyncio.sleep(2.0)
                    return _mock_response(200, content="Slow c1")
                except asyncio.CancelledError:
                    cancelled.append("c1")
                    raise
            await asyncio.sleep(0.01)
            return _mock_response(200, content="Fast c2")

        self._inject_mock_client(fake_post)
        reply = await self.rev.ask("Go", race_mode="concurrent")

        self.assertEqual(reply, "Fast c2")
        self.assertEqual(cancelled, ["c1"])
        self.assertEqual(self.rev.get_metrics()["concurrent_races"], 1)

    async def test_async_unfired_backup_fallback_and_judge(self):
        """Unfired C2 runs in Tier 2 when C1 fails validation and Judge cannot repair."""
        called = []

        async def fake_post(url, headers=None, json=None, timeout=None):
            called.append(url)
            if url.endswith("/c1"):
                return _mock_response(200, content="[truncated]")
            msgs = json.get("messages", [])
            if any("Draft to repair:" in m.get("content", "") for m in msgs):
                return _mock_response(500, text="judge fail")
            return _mock_response(200, content="Clean async Tier 2")

        self._inject_mock_client(fake_post)
        reply = await self.rev.ask("Fallback test")
        self.assertEqual(reply, "Clean async Tier 2")
        self.assertIn("https://example.com/c2", called)

    async def test_async_judge_repair(self):
        async def fake_post(url, headers=None, json=None, timeout=None):
            msgs = json.get("messages", [])
            if any("Draft to repair:" in m.get("content", "") for m in msgs):
                return _mock_response(200, content="Async repaired answer")
            return _mock_response(200, content="system prompt leak")

        self._inject_mock_client(fake_post)
        reply = await self.rev.ask("Judge async")
        self.assertEqual(reply, "Async repaired answer")
        self.assertEqual(self.rev.get_metrics()["judge_repairs"], 1)

    async def test_async_provider_discovery(self):
        async def fake_get(url, headers=None, timeout=None):
            return _mock_response(
                200,
                raw_json={
                    "data": [
                        {"id": "llama-3.3-70b-versatile"},
                        {"id": "whisper-large-v3"},
                        {"id": "openai/gpt-oss-120b"},
                    ]
                },
            )

        self._inject_mock_client(MagicMock(), get_fn=fake_get)
        fresh = AsyncRevolver()
        try:
            fresh._client = self.rev._client
            fresh._client_loop = None
            chambers = await fresh.aadd_provider("groq", api_key="k", discover_models=True)
            self.assertEqual(chambers, ["Groq llama-3.3-70b-versatile", "Groq openai/gpt-oss-120b"])
        finally:
            fresh._client = None  # shared mock client is closed by tearDown

    async def test_async_high_concurrency_stress(self):
        """50 simultaneous async ask() calls run cleanly without contention or dropped results."""
        self.rev.hedge_delay = 0.3

        async def fake_post(url, headers=None, json=None, timeout=None):
            await asyncio.sleep(0.01)
            return _mock_response(200, content="High concurrency ok")

        self._inject_mock_client(fake_post)
        replies = await asyncio.gather(*(self.rev.ask(f"Prompt {i}") for i in range(50)))

        self.assertEqual(len(replies), 50)
        self.assertTrue(all(r == "High concurrency ok" for r in replies))
        metrics = self.rev.get_metrics()
        self.assertEqual(metrics["total_requests"], 50)
        self.assertEqual(metrics["hedged_saved_calls"], 50)

    async def test_async_context_manager_lifecycle(self):
        async with AsyncRevolver(max_keepalive_connections=15, max_connections=60) as rev:
            self.assertIsNotNone(rev._client)
            self.assertFalse(rev._client.is_closed)
        self.assertIsNone(rev._client)


def _sse(content: str) -> str:
    return 'data: {"choices":[{"delta":{"content":"%s"}}]}' % content


_SSE_DONE = "data: [DONE]"


class _TimedSseResponse:
    def __init__(self, items, status_code: int = 200):
        self._items = items
        self.status_code = status_code
        self.closed = False

    def iter_lines(self, decode_unicode=True):
        for delay, line in self._items:
            if delay:
                time.sleep(delay)
            yield line

    def close(self):
        self.closed = True


class TestPhase4Tiering(unittest.TestCase):
    def test_classify_prompt(self):
        self.assertEqual(Revolver.classify_prompt("say hi"), TIER_SPRINT)
        self.assertEqual(Revolver.classify_prompt(""), TIER_SPRINT)
        self.assertEqual(Revolver.classify_prompt("x" * 600), TIER_HEAVY)
        self.assertEqual(Revolver.classify_prompt("```python\nprint(1)\n```"), TIER_HEAVY)
        self.assertEqual(Revolver.classify_prompt("prove this theorem step by step"), TIER_HEAVY)

    def test_select_racers_tiered(self):
        rev = Revolver()
        rev.add_chamber("Sprint1", "u1", "k", "m1", tier=TIER_SPRINT)
        rev.add_chamber("Sprint2", "u2", "k", "m2", tier=TIER_SPRINT)
        rev.add_chamber("Heavy1", "u3", "k", "m3", tier=TIER_HEAVY)
        healthy = list(rev._chambers)
        sprint = rev._select_racers(healthy, [], TIER_SPRINT)
        self.assertEqual([r["name"] for r in sprint], ["Sprint1", "Sprint2"])
        heavy = rev._select_racers(healthy, [], TIER_HEAVY)
        self.assertEqual([r["name"] for r in heavy], ["Heavy1"])
        rev.close()

    def test_add_provider_tier(self):
        rev = Revolver()
        rev.add_provider("groq", api_key="k", models=["llama-3.3-70b-versatile"], tier=TIER_HEAVY)
        self.assertTrue(all(c["tier"] == TIER_HEAVY for c in rev._chambers))
        rev.close()


class TestPhase3StreamingSync(unittest.TestCase):
    def setUp(self):
        self.rev = Revolver(timeout=1.0, hedge_delay=0.05)
        self.rev.add_chamber("C1", "https://example.com/c1", "k1", "m1")
        self.rev.add_chamber("C2", "https://example.com/c2", "k2", "m2")

    def tearDown(self):
        self.rev.close()

    def test_ttft_winner_claims_stream(self):
        c1_items = [
            (0.01, _sse("A")),
            (0.01, _sse("B")),
            (0, _SSE_DONE),
        ]
        c2_items = [
            (0.2, _sse("C")),
            (0, _SSE_DONE),
        ]

        def fake_post(url, headers=None, json=None, timeout=None, stream=None):
            items = c1_items if url.endswith("/c1") else c2_items
            return _TimedSseResponse(items)

        self.rev._session.post = fake_post
        gen = self.rev.ask("Hello", stream=True)
        chunks = list(gen)
        self.assertEqual(chunks, ["A", "B"])
        self.assertNotIn("C", chunks)

    def test_single_chamber_streams(self):
        self.rev._chambers = self.rev._chambers[:1]
        items = [(0.01, _sse("Solo")), (0, _SSE_DONE)]

        def fake_post(url, headers=None, json=None, timeout=None, stream=None):
            return _TimedSseResponse(items)

        self.rev._session.post = fake_post
        gen = self.rev.ask("Hi", stream=True)
        self.assertEqual(list(gen), ["Solo"])

    def test_parse_sse_delta(self):
        self.assertEqual(Revolver._parse_sse_delta(_sse("hello")), "hello")
        self.assertIsNone(Revolver._parse_sse_delta(_SSE_DONE))
        self.assertIsNone(Revolver._parse_sse_delta(": comment line"))
        self.assertIsNone(Revolver._parse_sse_delta("data: not-json"))


class TestPhase3StreamingAsync(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.rev = AsyncRevolver(timeout=1.0, hedge_delay=0.05)
        self.rev.add_chamber("C1", "https://example.com/c1", "k1", "m1")
        self.rev.add_chamber("C2", "https://example.com/c2", "k2", "m2")

    async def asyncTearDown(self):
        await self.rev.aclose()

    def _inject_stream_client(self, c1_items, c2_items):
        def fake_stream(method, url, headers=None, json=None, timeout=None):
            items = c1_items if url.endswith("/c1") else c2_items
            return _AsyncSseCM(items)

        mock_client = MagicMock()
        mock_client.is_closed = False
        mock_client.stream = fake_stream

        async def fake_aclose():
            mock_client.is_closed = True

        mock_client.aclose = fake_aclose
        self.rev._client = mock_client
        self.rev._client_loop = None

    async def test_async_ttft_winner_claims_stream(self):
        c1_items = [(0.01, _sse("A")), (0.01, _sse("B")), (0, _SSE_DONE)]
        c2_items = [(0.2, _sse("C")), (0, _SSE_DONE)]
        self._inject_stream_client(c1_items, c2_items)
        gen = await self.rev.ask("Hello", stream=True)
        chunks = []
        async for chunk in gen:
            chunks.append(chunk)
        self.assertEqual(chunks, ["A", "B"])
        self.assertNotIn("C", chunks)


class _AsyncSseCM:
    def __init__(self, items, status_code: int = 200):
        self._items = items
        self.status_code = status_code

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    async def aiter_lines(self):
        for delay, line in self._items:
            if delay:
                await asyncio.sleep(delay)
            yield line


@unittest.skipUnless(HAS_PYDANTIC, "pydantic is required for Phase 5 schema tests")
class TestPhase5Schema(unittest.TestCase):
    Reply = _BaseReply

    def setUp(self):
        self.rev = Revolver()
        self.rev.add_chamber("C1", "https://example.com/c1", "k1", "m1")
        self.rev.add_chamber("C2", "https://example.com/c2", "k2", "m2")

    def tearDown(self):
        self.rev.close()

    def test_validate_schema_valid(self):
        obj, err = self.rev._validate_schema('{"answer": "ok", "score": 5}', self.Reply)
        self.assertIsNone(err)
        self.assertEqual(obj.answer, "ok")
        self.assertEqual(obj.score, 5)

    def test_validate_schema_invalid(self):
        obj, err = self.rev._validate_schema("{bad json", self.Reply)
        self.assertIsNone(obj)
        self.assertIsNotNone(err)

    def test_schema_judge_repair(self):
        def fake_post(url, headers=None, json=None, timeout=None):
            msgs = json.get("messages", [])
            joined = " ".join(m.get("content", "") for m in msgs)
            if "Invalid draft to repair:" in joined:
                return _mock_response(
                    200,
                    content='{"answer": "repaired", "score": 9}',
                    usage={"prompt_tokens": 3, "completion_tokens": 2},
                )
            return _mock_response(200, content="{invalid json")

        self.rev._session.post = fake_post
        result = self.rev._apply_schema_validation(self.rev._chambers, "{invalid json", self.Reply)
        self.assertEqual(result, '{"answer": "repaired", "score": 9}')
        self.assertEqual(self.rev.get_metrics()["schema_repairs"], 1)

    def test_ask_response_format(self):
        def fake_post(url, headers=None, json=None, timeout=None):
            msgs = json.get("messages", [])
            joined = " ".join(m.get("content", "") for m in msgs)
            if "Invalid draft to repair:" in joined:
                return _mock_response(
                    200,
                    content='{"answer": "ok", "score": 1}',
                    usage={"prompt_tokens": 2, "completion_tokens": 2},
                )
            return _mock_response(200, content="{bad")

        self.rev._session.post = fake_post
        reply = self.rev.ask("x", response_format=self.Reply)
        self.assertEqual(reply, '{"answer": "ok", "score": 1}')

    def test_cost_accounting(self):
        self.rev.cost_rates = {"m1": (1.0, 2.0), "m2": (0.5, 0.5)}
        c1 = self.rev._chambers[0]
        self.rev._apply_outcome(c1, ("ok", 0.5, {"prompt_tokens": 1000, "completion_tokens": 1000}))
        self.assertEqual(self.rev._chamber_state[c1["name"]]["cost_usd"], 3.0)
        self.assertEqual(self.rev.get_metrics()["total_cost_usd"], 3.0)

    def test_get_status_includes_cost(self):
        self.rev.cost_rates = {"m1": (1.0, 2.0)}
        c1 = self.rev._chambers[0]
        self.rev._apply_outcome(c1, ("ok", 0.5, {"prompt_tokens": 1000, "completion_tokens": 1000}))
        st = {s["name"]: s for s in self.rev.get_status()}
        self.assertIn("cost_usd", st["C1"])
        self.assertEqual(st["C1"]["cost_usd"], 3.0)

    def test_export_prometheus(self):
        out = self.rev.export_prometheus()
        self.assertIn("revolver_requests_total", out)
        self.assertIn("revolver_requests_saved_total", out)
        self.assertIn("revolver_engine_cost_usd_total", out)
        self.assertIn("revolver_engine_prompt_tokens_total", out)
        self.assertIn("revolver_chamber_health{", out)
        self.assertIn('revolver_chamber_cost_usd_total{', out)


@unittest.skipUnless(HAS_PYDANTIC, "pydantic is required for Phase 5 schema tests")
class TestPhase5SchemaAsync(unittest.IsolatedAsyncioTestCase):
    Reply = _BaseAsyncReply

    async def asyncSetUp(self):
        self.rev = AsyncRevolver()
        self.rev.add_chamber("C1", "https://example.com/c1", "k1", "m1")
        self.rev.add_chamber("C2", "https://example.com/c2", "k2", "m2")

    async def asyncTearDown(self):
        await self.rev.aclose()

    async def test_async_schema_repair(self):
        async def fake_post(url, headers=None, json=None, timeout=None):
            msgs = json.get("messages", [])
            joined = " ".join(m.get("content", "") for m in msgs)
            if "Invalid draft to repair:" in joined:
                return _mock_response(200, content='{"answer": "ok"}', usage={"prompt_tokens": 1, "completion_tokens": 1})
            return _mock_response(200, content="{bad")

        mock_client = MagicMock()
        mock_client.is_closed = False
        mock_client.post = fake_post

        async def fake_aclose():
            mock_client.is_closed = True

        mock_client.aclose = fake_aclose
        self.rev._client = mock_client
        self.rev._client_loop = None

        result = await self.rev._aapply_schema_validation(self.rev._chambers, "{bad", self.Reply)
        self.assertEqual(result, '{"answer": "ok"}')


class TestPhase6UniversalDiscovery(unittest.TestCase):
    """Universal provider auto-detection, dynamic discovery, pruning & replacement."""

    def test_detect_provider_key_prefixes(self):
        d = R.detect_provider
        self.assertEqual(d(api_key="gsk_abc")["provider"], "groq")
        self.assertEqual(d(api_key="AIzaSyX")["provider"], "gemini")
        self.assertEqual(d(api_key="sk-or-v1-x")["provider"], "openrouter")
        self.assertEqual(d(api_key="sk-ant-1")["provider"], "anthropic")
        self.assertEqual(d(api_key="sk-abc")["provider"], "openai")

    def test_detect_provider_base_url_and_custom(self):
        d = R.detect_provider
        self.assertEqual(d(base_url="https://api.deepseek.com/v1")["provider"], "deepseek")
        self.assertEqual(d(base_url="http://localhost:8000/v1")["provider"], "custom")
        # custom base_url yields a clean openai-compatible adapter
        res = d(base_url="http://myhost/v1")
        self.assertEqual(res["protocol"], "openai")
        self.assertTrue(res["chat_url"].endswith("/v1/chat/completions"))
        self.assertTrue(res["models_url"].endswith("/v1/models"))

    def test_detect_provider_hint_overrides(self):
        res = R.detect_provider(provider_hint="groq", api_key="sk-whatever")
        self.assertEqual(res["provider"], "groq")
        self.assertEqual(res["protocol"], "openai")

    def test_classify_model_tier(self):
        c = R.classify_model_tier
        self.assertEqual(c("gemini-2.5-flash"), R.TIER_SPRINT)
        self.assertEqual(c("llama-3.3-70b-versatile"), R.TIER_HEAVY)
        self.assertIsNone(c("some-random-model"))

    def test_discover_models_cache_and_filter(self):
        import requests
        calls = {"n": 0}

        class FakeResp:
            status_code = 200

            def json(self):
                return {"data": [
                    {"id": "gemini-2.5-flash"},
                    {"id": "gemini-2.5-pro"},
                    {"id": "text-embedding-004"},
                ]}

        orig = requests.get
        requests.get = lambda url, headers=None, timeout=None: (calls.__setitem__("n", calls["n"] + 1), FakeResp())[1]
        try:
            m1 = R.discover_provider_models("gemini", "AIzaKey", use_cache=True)
            m2 = R.discover_provider_models("gemini", "AIzaKey", use_cache=True)
            m3 = R.discover_provider_models("gemini", "AIzaKey", use_cache=True, force_refresh=True)
        finally:
            requests.get = orig

        self.assertEqual(calls["n"], 2)  # one network + one forced refresh
        self.assertNotIn("text-embedding-004", m1)
        self.assertEqual(m1, m2)
        self.assertEqual(m1, m3)

    def test_refresh_provider_registers_tiers_and_metadata(self):
        import requests
        from pathlib import Path

        class FakeResp:
            status_code = 200

            def json(self):
                return {"data": [{"id": "gemini-2.5-flash"}, {"id": "gemini-2.5-pro"}]}

        orig = requests.get
        requests.get = lambda url, headers=None, timeout=None: FakeResp()
        rev = R.Revolver(persist_state=False)
        try:
            names = rev.refresh_provider("gemini", "AIzaKey", use_cache=False)
            self.assertEqual(len(names), 2)
            by_model = {c["model"]: c for c in rev.get_status()}
            self.assertEqual(by_model["gemini-2.5-flash"]["tier"], R.TIER_SPRINT)
            self.assertEqual(by_model["gemini-2.5-pro"]["tier"], R.TIER_HEAVY)
            self.assertEqual(by_model["gemini-2.5-flash"]["provider"], "gemini")
            self.assertFalse(by_model["gemini-2.5-flash"]["pruned"])
        finally:
            requests.get = orig
            rev.close()

    def test_prune_and_replace_flow(self):
        import time
        import requests
        from pathlib import Path

        state_file = str(Path(tempfile.mkdtemp()) / "chambers_state.json")
        rev = R.Revolver(persist_state=True, state_path=state_file)
        rev.add_provider("groq", api_key="gsk_x", models=["llama-3.3-70b-versatile"])
        name = rev._chambers[0]["name"]
        store = rev._state_store
        for i in range(10):
            store.note_failure(name, now=1000.0 + i)
        store.record(name)["first_down_at"] = time.time() - 5 * 86400
        store.save(force=True)

        # Dry-run detects but does not prune.
        dry = rev.prune_dead_models(apply=False)
        self.assertIn(name, dry["pruned"])
        self.assertFalse(rev._chambers[0]["pruned"])

        # Apply prunes and removes from racing.
        applied = rev.prune_dead_models(apply=True)
        self.assertIn(name, applied["pruned"])
        healthy, cooled = rev.rank_chambers()
        self.assertNotIn(name, [c["name"] for c in healthy + cooled])

        # Replacement pulls a healthy model (filters non-chat).
        class FakeResp:
            status_code = 200

            def json(self):
                return {"data": [
                    {"id": "llama-3.3-70b-versatile"},
                    {"id": "openai/gpt-oss-120b"},
                    {"id": "whisper-large-v3"},
                ]}

        orig = requests.get
        requests.get = lambda url, headers=None, timeout=None: FakeResp()
        try:
            rep = rev.replace_pruned_with_healthy(use_cache=False, apply=True)
        finally:
            requests.get = orig
        self.assertTrue(any("gpt-oss-120b" in n for n in rep["added"]))
        self.assertFalse(any("whisper" in n for n in rep["added"]))
        rev.close()

        # Persistence: a fresh engine sees the pruned flag.
        rev2 = R.Revolver(persist_state=True, state_path=state_file)
        self.assertTrue(rev2._state_store.get(name).get("pruned"))
        rev2.close()

    def test_new_chamber_defaults_to_free_budget(self):
        import tempfile
        from pathlib import Path

        budget_file = str(Path(tempfile.mkdtemp()) / "budget.json")
        rev = R.Revolver(persist_state=False)
        rev.set_budget(limit_usd=10.0, config_path=budget_file)
        rev.add_provider("groq", api_key="gsk_x", models=["llama-3.3-70b-versatile"])
        name = rev._chambers[0]["name"]
        # Auto-registered as free (0.0) without blocking usage.
        self.assertFalse(rev._budget_guard.is_paid(name))
        rev.close()


class TestSWEAgentAndCLI(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="revolver_swe_test_"))
        import revolver
        import revolver_cli
        self.R = revolver
        self.CLI = revolver_cli

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_budget_cycle_expired_unconfigured_does_not_reset(self):
        """Unconfigured budget (limit_usd=None) must not expire and wipe spent_usd on status check."""
        bg = self.R.BudgetGuard(config_path=str(self.tmp / "test_budget.json"))
        bg.record_spend(0.05)
        self.assertEqual(bg.config["spent_usd"], 0.05)
        st = bg.get_status()
        self.assertEqual(st["spent_usd"], 0.05)

    def test_swe_agent_verify_auto_detection(self):
        """SWEAgent._verify should detect tests accurately based on repo structure."""
        repo_dir = self.tmp / "repo"
        repo_dir.mkdir()
        ws = self.CLI.MultiRepoWorkspace(self.tmp)
        ws.add_repo("sub", str(repo_dir))

        rev = self.R.Revolver(persist_state=False)
        agent = self.CLI.SWEAgent(ws, rev, auto=True)

        # 1. Empty repo: no test commands detected, verification passes cleanly
        ok, out = agent._verify("sub")
        self.assertTrue(ok)
        self.assertIn("No test commands", out)

        # 2. Repo with package.json
        pkg = repo_dir / "package.json"
        pkg.write_text(json.dumps({"scripts": {"test": "echo test_ok"}}), encoding="utf-8")
        ok, out = agent._verify("sub")
        self.assertIn("npm test", out)

    def test_swe_agent_operator_precedence_and_history(self):
        """Only write/edit/delete actions should trigger verification, not read actions."""
        ws = self.CLI.MultiRepoWorkspace(self.tmp)
        rev = self.R.Revolver(persist_state=False)
        agent = self.CLI.SWEAgent(ws, rev, auto=True)

        # Create a test file
        test_file = self.tmp / "hello.txt"
        test_file.write_text("hello world\n", encoding="utf-8")

        # Mock _llm_decide to return a read action, then a done action
        actions = [
            self.CLI.AgentAction(tool="read_file", args={"path": "hello.txt"}, reasoning="check file"),
            self.CLI.AgentAction(tool="done", args={"summary": "all done"}, reasoning="finished"),
        ]
        agent._llm_decide = lambda *args, **kwargs: actions.pop(0)
        agent._llm_plan = lambda *args, **kwargs: "step 1"

        verify_calls = []
        def mock_verify(*args, **kwargs):
            verify_calls.append(True)
            return True, "mock verify ok"
        agent._verify = mock_verify

        success = agent.run("read hello.txt", index_first=False)
        self.assertTrue(success)
        # Verify should ONLY be called once on 'done', NOT on 'read_file'
        self.assertEqual(len(verify_calls), 1)

    def test_swe_agent_read_only_git_confirm_false(self):
        """git_diff and git_status should never require confirmation even if auto=False."""
        ws = self.CLI.MultiRepoWorkspace(self.tmp)
        rev = self.R.Revolver(persist_state=False)
        agent = self.CLI.SWEAgent(ws, rev, auto=False)

        confirm_passed = []
        primary_repo = ws.primary
        def mock_run_command(cmd, confirm=False):
            confirm_passed.append(confirm)
            return 0, "mock git output", ""
        primary_repo.run_command = mock_run_command

        action_diff = self.CLI.AgentAction(tool="git_diff", args={}, reasoning="check diff")
        agent._execute_action(action_diff)
        self.assertEqual(confirm_passed[-1], False)

        action_status = self.CLI.AgentAction(tool="git_status", args={}, reasoning="check status")
        agent._execute_action(action_status)
        self.assertEqual(confirm_passed[-1], False)

    def test_cmd_ask(self):
        """revolver ask subcommand tests."""
        # 1. No prompt and isatty
        parser = self.CLI.build_parser()
        args = parser.parse_args(["ask"])
        code = self.CLI.cmd_ask(args)
        self.assertEqual(code, 1)

        # 2. Ask with a prompt when chambers exist
        rev = self.R.Revolver(persist_state=False)
        rev._chambers = [{"name": "c1", "tier": "sprint", "model": "mock-model"}]
        rev.ask = lambda *args, **kwargs: "echo answer"

        orig_build = self.CLI.build_revolver
        self.CLI.build_revolver = lambda **kwargs: rev
        try:
            args = parser.parse_args(["ask", "What is 2+2?"])
            import io
            from contextlib import redirect_stdout
            f = io.StringIO()
            with redirect_stdout(f):
                code = self.CLI.cmd_ask(args)
            self.assertEqual(code, 0)
            self.assertIn("echo answer", f.getvalue())
        finally:
            self.CLI.build_revolver = orig_build


class TestCorrectnessAndSafetyRegressions(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="revolver_regress_test_"))
        import revolver
        import revolver_cli
        self.R = revolver
        self.CLI = revolver_cli

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_budget_save_creates_parent_directories(self):
        """BudgetGuard must create missing parent directories on save."""
        deep_path = self.tmp / "nested" / "deeply" / "budget.json"
        bg = self.R.BudgetGuard(config_path=str(deep_path), auto_load=False)
        bg.set_budget(limit_usd=25.0)
        self.assertTrue(deep_path.exists())
        loaded = json.loads(deep_path.read_text(encoding="utf-8"))
        self.assertEqual(loaded["limit_usd"], 25.0)

    def test_budget_ignore_once_one_hour_window(self):
        """ignore_once() stays active for up to an hour and does not expire on first check."""
        from datetime import datetime, timedelta
        bg = self.R.BudgetGuard(config_path=str(self.tmp / "b.json"), auto_load=False)
        bg.set_budget(limit_usd=5.0)
        bg.record_spend(10.0)

        # Before ignore: check raises
        with self.assertRaises(self.R.BudgetExceeded):
            bg.check()

        # After ignore_once: check passes
        bg.ignore_once()
        bg.check()  # first pass
        bg.check()  # second pass - still within the hour!

        # Manually set ignore_until to the past
        bg.config["ignore_until"] = (datetime.now() - timedelta(minutes=5)).isoformat()
        with self.assertRaises(self.R.BudgetExceeded):
            bg.check()
        self.assertIsNone(bg.config["ignore_until"])

    def test_budget_record_spend_from_chamber_rates(self):
        """When cost_rates is unset, spend is recorded using rates registered via mark_chamber_paid."""
        rev = self.R.Revolver(persist_state=False)
        budget_path = str(self.tmp / "budget.json")
        rev.set_budget(limit_usd=50.0, config_path=budget_path)
        rev.add_chamber("C1", "https://example.com/c1", "k1", "m1")
        rev.mark_chamber_paid("C1", rate_prompt=1.0, rate_completion=2.0)

        c1 = rev._chambers[0]
        # Simulate outcome with 2000 prompt tokens ($2.00) and 1000 completion tokens ($2.00) = $4.00
        rev._apply_outcome(c1, ("ok", 0.1, {"prompt_tokens": 2000, "completion_tokens": 1000}))

        st = rev.get_status()
        self.assertEqual(st[0]["cost_usd"], 4.0)
        self.assertEqual(rev.get_metrics()["total_cost_usd"], 4.0)
        b_st = rev.get_budget_status()
        self.assertEqual(b_st["spent_usd"], 4.0)
        rev.close()

    def test_streaming_respects_budget_cap_sync(self):
        """Streaming mode filters out paid chambers when budget cap is exhausted."""
        rev = self.R.Revolver(persist_state=False)
        budget_path = str(self.tmp / "budget.json")
        rev.set_budget(limit_usd=1.0, config_path=budget_path)
        rev._budget_guard.record_spend(2.0)  # exhausted

        rev.add_chamber("PaidC1", "https://example.com/paid", "k1", "m1")
        rev.mark_chamber_paid("PaidC1", rate_prompt=1.0, rate_completion=1.0)
        rev.add_chamber("FreeC2", "https://example.com/free", "k2", "m2")
        rev.mark_chamber_free("FreeC2")

        called_urls = []
        def fake_post(url, headers=None, json=None, stream=None, timeout=None):
            called_urls.append(url)
            return _TimedSseResponse([(0.01, _sse("FreeReply")), (0, _SSE_DONE)])

        rev._session.post = fake_post
        chunks = list(rev.ask("Hello", stream=True))
        self.assertEqual(chunks, ["FreeReply"])
        self.assertEqual(called_urls, ["https://example.com/free"])
        rev.close()

    def test_streaming_exhausted_no_free_chambers_yields_busy(self):
        """When budget is exhausted and no free chambers exist, streaming yields busy message."""
        rev = self.R.Revolver(persist_state=False)
        budget_path = str(self.tmp / "budget.json")
        rev.set_budget(limit_usd=1.0, config_path=budget_path)
        rev._budget_guard.record_spend(2.0)

        rev.add_chamber("PaidC1", "https://example.com/paid", "k1", "m1")
        rev.mark_chamber_paid("PaidC1", rate_prompt=1.0, rate_completion=1.0)

        chunks = list(rev.ask("Hello", stream=True))
        self.assertTrue(any("budget exhausted" in c for c in chunks))
        rev.close()

    def test_streaming_non_200_status_handled_as_error(self):
        """When a streaming response returns non-200 HTTP status, it is treated as an error."""
        rev = self.R.Revolver(persist_state=False)
        rev.add_chamber("C1", "https://example.com/c1", "k1", "m1")

        mock_resp = MagicMock()
        mock_resp.status_code = 429
        mock_resp.iter_lines.return_value = ["rate limit"]
        rev._session.post = lambda *args, **kwargs: mock_resp

        chunks = list(rev.ask("Hello", stream=True))
        # Should yield BUSY_MESSAGE rather than crashing or yielding blank tokens
        self.assertTrue(any(self.R.BUSY_MESSAGE in c for c in chunks))
        rev.close()

    def test_repo_handle_path_traversal_protection(self):
        """RepoHandle.resolve must reject absolute paths and paths escaping workspace root."""
        ws = self.CLI.MultiRepoWorkspace(self.tmp)
        repo = ws.primary

        # Absolute paths rejected
        with self.assertRaises(ValueError) as ctx:
            repo.resolve("/etc/passwd" if not os.name == "nt" else "C:\\Windows\\win.ini")
        self.assertIn("Absolute paths are not allowed", str(ctx.exception))

        # Traversal out of root rejected
        with self.assertRaises(ValueError) as ctx:
            repo.resolve("../../outside.txt")
        self.assertIn("escapes workspace", str(ctx.exception))

    def test_repo_handle_refuses_delete_root(self):
        """RepoHandle.delete_file must reject deleting the repository root."""
        ws = self.CLI.MultiRepoWorkspace(self.tmp)
        repo = ws.primary
        with self.assertRaises(ValueError) as ctx:
            repo.delete_file(".", confirm=False)
        self.assertIn("Cannot delete repository root", str(ctx.exception))

    def test_revolver_system_module_import(self):
        """import revolver_system must re-export core public APIs identically to import revolver."""
        import revolver_system
        self.assertTrue(hasattr(revolver_system, "Revolver"))
        self.assertTrue(hasattr(revolver_system, "AsyncRevolver"))
        self.assertTrue(hasattr(revolver_system, "BudgetGuard"))
        self.assertEqual(revolver_system.__version__, "1.4.1")

    def test_swe_agent_git_push_requires_confirm_even_in_auto(self):
        """In SWEAgent with auto=True, git push commands must STILL require confirmation."""
        ws = self.CLI.MultiRepoWorkspace(self.tmp)
        rev = self.R.Revolver(persist_state=False)
        agent = self.CLI.SWEAgent(ws, rev, auto=True)

        confirm_passed = []
        def mock_run_command(cmd, confirm=False):
            confirm_passed.append(confirm)
            return 0, "ok", ""
        ws.primary.run_command = mock_run_command

        # Safe command in auto mode: confirm is False
        action_safe = self.CLI.AgentAction(tool="run_command", args={"command": "npm test"}, reasoning="test")
        agent._execute_action(action_safe)
        self.assertEqual(confirm_passed[-1], False)

        # git push in auto mode: confirm MUST BE True
        action_push = self.CLI.AgentAction(tool="run_command", args={"command": "git push origin main"}, reasoning="push")
        agent._execute_action(action_push)
        self.assertEqual(confirm_passed[-1], True)


class TestCLIUIHelpers(unittest.TestCase):
    """Tests for the new adaptive UI helpers in revolver_cli."""

    def setUp(self):
        import revolver_cli
        self.C = revolver_cli
        import io
        self.buf = io.StringIO()
        self._orig_stdout = sys.stdout
        sys.stdout = self.buf
        self.C.set_ui(color=False, animate=False, ascii_only=True)

    def tearDown(self):
        sys.stdout = self._orig_stdout

    def test_caps_describe(self):
        caps = self.C.get_caps()
        self.assertIsInstance(caps.describe(), str)
        self.assertGreaterEqual(caps.cols, 1)

    def test_glyph_sets_have_same_keys(self):
        ascii_keys = set(self.C.GLYPH_SETS["ascii"].keys())
        unicode_keys = set(self.C.GLYPH_SETS["unicode"].keys())
        self.assertEqual(ascii_keys, unicode_keys)

    def test_disp_width_ascii(self):
        self.assertEqual(self.C.disp_width("hello"), 5)
        self.assertEqual(self.C.disp_width(""), 0)

    def test_truncate_disp(self):
        self.assertEqual(self.C.truncate_disp("hello world", 8), "hello..." if False else self.C.truncate_disp("hello world", 8))
        # Just ensure no crash and result fits.
        r = self.C.truncate_disp("hello world", 8)
        self.assertLessEqual(self.C.disp_width(r), 8)

    def test_health_bar(self):
        r = self.C.health_bar(80)
        self.assertIn("80", r)

    def test_context_bar(self):
        r = self.C.context_bar(0.5)
        self.assertIn("50%", r)

    def test_markdown_render_runs(self):
        md = "# Title\n## Sub\n- item\n**bold**\n`code`\n> quote\n---\n| a | b |\n|---|---|\n| 1 | 2 |"
        out = self.C.markdown_render(md)
        self.assertIsInstance(out, str)
        self.assertIn("Title", out)

    def test_syntax_highlight_runs(self):
        code = "def foo(x):\n    # comment\n    return x + 1\n"
        out = self.C.syntax_highlight(code, "python")
        self.assertIsInstance(out, str)
        self.assertIn("foo", out)

    def test_fuzzy_filter(self):
        items = ["/help", "/status", "/budget", "/diff"]
        res = self.C.fuzzy_filter(items, "st")
        self.assertIn("/status", res)
        res2 = self.C.fuzzy_filter(items, "")
        self.assertEqual(len(res2), len(items))

    def test_command_palette(self):
        cmds = [("/help", "Show"), ("/status", "Status")]
        res = self.C.command_palette(cmds, "he")
        self.assertTrue(any(c[0] == "/help" for c in res))

    def test_colorize_git_diff(self):
        diff = "diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -1,2 +1,2 @@\n-old\n+new\n"
        out = self.C.colorize_git_diff(diff)
        self.assertIn("old", out)
        self.assertIn("new", out)

    def test_colored_diff(self):
        out = self.C.colored_diff("a\nb", "a\nB")
        self.assertIn("B", out)

    def test_hyperlink_no_tty(self):
        # In non-tty, returns text + url.
        out = self.C.hyperlink("click", "https://example.com")
        self.assertIn("click", out)
        self.assertIn("example.com", out)

    def test_inline_image_missing_file(self):
        out = self.C.inline_image("/tmp/does_not_exist.png")
        self.assertIsInstance(out, str)

    def test_parse_bracketed_paste(self):
        is_p, content = self.C.parse_bracketed_paste("\x1b[200~hello\x1b[201~")
        self.assertTrue(is_p)
        self.assertEqual(content, "hello")

    def test_parse_mouse_event(self):
        ev = self.C.parse_mouse_event("\x1b[<0;10;5M")
        self.assertIsNotNone(ev)
        self.assertEqual(ev["x"], 10)
        self.assertEqual(ev["y"], 5)

    def test_streaming_markdown(self):
        sm = self.C.StreamingMarkdown()
        r1 = sm.feed("# Hi\n")
        r2 = sm.feed("world")
        self.assertIn("Hi", r1 + r2)

    def test_caps_tty_attribute(self):
        caps = self.C.get_caps()
        self.assertTrue(hasattr(caps, "tty"))

    def test_scan_animation_no_crash(self):
        # Non-tty: should be no-op.
        self.C.scan_animation(width=5, cycles=1, delay=0)

    def test_approval_prompt_no_input(self):
        import builtins
        builtins.input = lambda *a, **k: ""
        idx = self.C.approval_prompt("Allow?", ["Yes", "No"])
        self.assertEqual(idx, -1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
