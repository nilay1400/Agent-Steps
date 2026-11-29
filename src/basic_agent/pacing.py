from __future__ import annotations

import asyncio
import os
import time
from collections import deque
from typing import Any

import openai
from langchain_core.callbacks import AsyncCallbackHandler


# ---------------------------------------------------------------------------
# Pacer — sliding-window throttle on TOKENS (in+out) and REQUESTS
# ---------------------------------------------------------------------------
class Pacer:
    def __init__(
        self,
        tpm: int = 8000,
        rpm: int = 30,
        tpd: int = 200_000,
        rpd: int = 1000,
        safety: float = 0.85,
        reserve: int = 1500,   # pre-call estimate for in+out combined
    ):
        self.tpm_budget = int(tpm * safety)
        self.rpm_budget = int(rpm * safety)
        self.tpd_budget = int(tpd * safety)
        self.rpd_budget = int(rpd * safety)
        self.reserve = reserve

        self._lock = asyncio.Lock()
        self._next_id = 0
        self._reservations: dict[int, tuple[float, int]] = {}
        self._events: deque[tuple[float, int]] = deque()  # (stamp, tokens)
        self._active_runs: set[str] = set()
        self._last_log = 0.0

    def _prune(self, now: float) -> None:
        while self._events and now - self._events[0][0] > 86400:
            self._events.popleft()

    def _stats(self, now: float, window: float) -> tuple[int, int]:
        tokens = 0
        reqs = 0
        for stamp, tok in self._events:
            if now - stamp <= window:
                tokens += tok
                reqs += 1
        return tokens, reqs

    async def acquire_for_run(self, run_id: str | None) -> int | None:
        """Reserve tokens for a model call. Returns a reservation id, or
        None if this run_id is already in flight (dedup)."""
        if run_id is not None:
            if run_id in self._active_runs:
                return None
            self._active_runs.add(run_id)

        while True:
            async with self._lock:
                now = time.monotonic()
                self._prune(now)

                day_tok, day_req = self._stats(now, 86400)
                if day_tok + self.reserve > self.tpd_budget:
                    raise RuntimeError(
                        f"Daily token budget nearly exhausted "
                        f"({day_tok:,}/{self.tpd_budget:,}). "
                        f"Wait until tomorrow or switch to a larger-tier model."
                    )
                if day_req + 1 > self.rpd_budget:
                    raise RuntimeError(
                        f"Daily request budget nearly exhausted "
                        f"({day_req:,}/{self.rpd_budget:,})."
                    )

                min_tok, min_req = self._stats(now, 60)
                reserved_tok = sum(t for _, t in self._reservations.values())
                inflight_req = len(self._reservations)

                tok_ok = min_tok + reserved_tok + self.reserve <= self.tpm_budget
                req_ok = min_req + inflight_req + 1 <= self.rpm_budget
                if tok_ok and req_ok:
                    rid = self._next_id
                    self._next_id += 1
                    self._reservations[rid] = (now, self.reserve)
                    return rid

                stamps = [s for s, _ in self._events if now - s <= 60]
                wait = (60 - (now - min(stamps)) + 0.5) if stamps else 5.0

                if now - self._last_log > 5.0:
                    print(
                        f"  [pace] min {min_tok}+{reserved_tok}/{self.tpm_budget}tok "
                        f"{min_req}+{inflight_req}/{self.rpm_budget}req | "
                        f"day {day_tok}/{self.tpd_budget}tok | "
                        f"sleep {wait:.1f}s"
                    )
                    self._last_log = now
            await asyncio.sleep(wait)

    def release_for_run(
        self, run_id: str | None, rid: int | None, tokens: int | None
    ) -> None:
        if run_id is not None:
            self._active_runs.discard(run_id)
        if rid is None:
            return
        entry = self._reservations.pop(rid, None)
        if entry is None:
            return
        _, reserved = entry
        actual = reserved if tokens is None else max(int(tokens), 0)
        self._events.append((time.monotonic(), actual))


# ---------------------------------------------------------------------------
# Callback — reserves before, records after; tolerates duplicate attachment
# ---------------------------------------------------------------------------
class PacingCallback(AsyncCallbackHandler):
    def __init__(self, pacer: Pacer):
        self.pacer = pacer
        self._rids: dict[str, int | None] = {}

    async def on_chat_model_start(
        self, serialized, messages, *, run_id=None, **kwargs: Any
    ) -> None:
        key = str(run_id) if run_id is not None else None
        rid = await self.pacer.acquire_for_run(key)
        if key is not None:
            self._rids[key] = rid

    async def on_llm_end(self, response, *, run_id=None, **kwargs: Any) -> None:
        key = str(run_id) if run_id is not None else None
        rid = self._rids.pop(key, None) if key is not None else None
        tokens = self._extract_tokens(response)  # None if unknown
        self.pacer.release_for_run(key, rid, tokens)

    async def on_llm_error(self, error, *, run_id=None, **kwargs: Any) -> None:
        key = str(run_id) if run_id is not None else None
        rid = self._rids.pop(key, None) if key is not None else None
        # Failed call: 0 tokens consumed but the request happened
        self.pacer.release_for_run(key, rid, 0)

    @staticmethod
    def _extract_tokens(response) -> int | None:
        llm_out = getattr(response, "llm_output", None) or {}
        usage = llm_out.get("token_usage") or {}
        total = (usage.get("prompt_tokens", 0)
                 + usage.get("completion_tokens", 0))
        if total:
            return total
        if getattr(response, "generations", None):
            for gen_list in response.generations:
                for gen in gen_list:
                    msg = getattr(gen, "message", None)
                    u = getattr(msg, "usage_metadata", None) if msg else None
                    if u:
                        total += u.get("input_tokens", 0) + u.get("output_tokens", 0)
        return total or None


# ---------------------------------------------------------------------------
# Singleton pacer + reset helper (reads env)
# ---------------------------------------------------------------------------
_pacer: Pacer | None = None


def get_pacer() -> Pacer:
    global _pacer
    if _pacer is None:
        _pacer = _build_pacer_from_env()
    return _pacer


def _build_pacer_from_env() -> Pacer:
    return Pacer(
        tpm=int(os.environ.get("GROQ_TPM", "8000")),
        rpm=int(os.environ.get("GROQ_RPM", "30")),
        tpd=int(os.environ.get("GROQ_TPD", "200000")),
        rpd=int(os.environ.get("GROQ_RPD", "1000")),
        safety=float(os.environ.get("GROQ_SAFETY", "0.85")),
        reserve=int(os.environ.get("GROQ_RESERVE", "1500")),
    )


def reset_pacer() -> Pacer:
    global _pacer
    _pacer = _build_pacer_from_env()
    return _pacer


# ---------------------------------------------------------------------------
# Usage accumulator (moved here so research.py has no self-import)
# ---------------------------------------------------------------------------
_USAGE = {"in": 0, "out": 0, "calls": 0}


def track(messages) -> None:
    for m in messages:
        u = getattr(m, "usage_metadata", None)
        if u:
            _USAGE["in"] += u.get("input_tokens", 0)
            _USAGE["out"] += u.get("output_tokens", 0)
            _USAGE["calls"] += 1


def reset_usage() -> None:
    _USAGE.update({"in": 0, "out": 0, "calls": 0})


# ---------------------------------------------------------------------------
# invoke_with_retry — attaches PacingCallback once, handles 429 backoff
# ---------------------------------------------------------------------------
def _retry_after(e: BaseException) -> float | None:
    resp = getattr(e, "response", None)
    if resp is None:
        return None
    try:
        h = getattr(resp, "headers", {}) or {}
        v = h.get("retry-after") or h.get("Retry-After")
        return float(v) if v is not None else None
    except Exception:
        return None


async def invoke_with_retry(
    runnable, payload, config: dict | None = None, attempts: int = 8
):
    pacer = get_pacer()
    cfg = dict(config or {})
    cbs = list(cfg.get("callbacks") or [])
    # Dedupe at the config level too (belt + braces with the run_id dedup)
    if not any(isinstance(cb, PacingCallback) for cb in cbs):
        cbs.append(PacingCallback(pacer))
    cfg["callbacks"] = cbs

    delay = 5.0
    for i in range(attempts):
        try:
            return await runnable.ainvoke(payload, config=cfg)
        except openai.RateLimitError as e:
            if i == attempts - 1:
                raise
            ra = _retry_after(e)
            wait = max(ra if ra is not None else delay, delay)
            print(f"  [429] attempt {i + 1}/{attempts}; waiting {wait:.0f}s")
            await asyncio.sleep(wait)
            delay = min(delay * 2, 60.0)
