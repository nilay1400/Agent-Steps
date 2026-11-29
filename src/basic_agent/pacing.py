# src/basic_agent/pacing.py — extracted verbatim from the Session 3 fix
from __future__ import annotations
import asyncio, time
from collections import deque
import openai

class Pacer:
    def __init__(self, otpm: int = 1000, window: float = 60.0, safety: float = 0.85):
        self.budget = int(otpm * safety)
        self.window = window
        self.events: deque[tuple[float, int]] = deque()
    def _used(self, now):
        while self.events and now - self.events[0][0] > self.window:
            self.events.popleft()
        return sum(t for _, t in self.events)
    async def acquire(self):
        while True:
            now = time.monotonic()
            used = self._used(now)
            if used < self.budget or not self.events:
                return
            wait = self.window - (now - self.events[0][0]) + 0.5
            print(f"  [pace] {used}/{self.budget} output tokens; sleeping {wait:.1f}s")
            await asyncio.sleep(wait)
    def record(self, tokens: int):
        self.events.append((time.monotonic(), tokens))

async def invoke_with_retry(runnable, payload, config, attempts: int = 6):
    delay = 5.0
    for i in range(attempts):
        try:
            return await runnable.ainvoke(payload, config=config)
        except openai.RateLimitError:
            if i == attempts - 1:
                raise
            print(f"  [429] retrying in {delay:.0f}s")
            await asyncio.sleep(delay)
            delay = min(delay * 2, 60.0)
