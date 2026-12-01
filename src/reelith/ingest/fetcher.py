"""HTTP fetching behind a shared politeness limiter.

One limiter per process keeps every request to a host spaced by at least `rate`
seconds plus jitter, regardless of how many tasks are in flight.
"""

from __future__ import annotations

import asyncio
import random
from dataclasses import dataclass, field

import httpx

DEFAULT_RATE = 1.0
USER_AGENT = "reelith/0.0.1 (local personal recommendation agent)"


@dataclass
class RateLimiter:
    """Serializes request starts to at least `rate` seconds apart."""

    rate: float = DEFAULT_RATE
    jitter: float = 0.25
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    _last: float | None = None
    _now: object = None  # injectable clock; defaults to loop time
    _sleep: object = None
    calls: int = 0

    def _time(self) -> float:
        if self._now is not None:
            return float(self._now())
        return asyncio.get_running_loop().time()

    async def _do_sleep(self, delay: float) -> None:
        if self._sleep is not None:
            await self._sleep(delay)
        else:
            await asyncio.sleep(delay)

    async def wait(self) -> None:
        async with self._lock:
            now = self._time()
            # No delay before the very first request.
            if self._last is not None:
                earliest = self._last + self.rate + random.uniform(0, self.jitter)
                delay = earliest - now
                if delay > 0:
                    await self._do_sleep(delay)
                    now = self._time()
            self._last = now
            self.calls += 1


class Fetcher:
    """Async GET with retries and the shared limiter applied before each call."""

    def __init__(
        self,
        *,
        rate: float = DEFAULT_RATE,
        transport: httpx.AsyncBaseTransport | None = None,
        client: httpx.AsyncClient | None = None,
        limiter: RateLimiter | None = None,
        max_retries: int = 2,
    ) -> None:
        self.limiter = limiter or RateLimiter(rate=rate)
        self._client = client
        self._transport = transport
        self._max_retries = max_retries
        self.calls: list[str] = []

    async def __aenter__(self) -> Fetcher:
        if self._client is None:
            self._client = httpx.AsyncClient(
                transport=self._transport,
                headers={"User-Agent": USER_AGENT},
                follow_redirects=True,
                timeout=20.0,
            )
        return self

    async def __aexit__(self, *exc: object) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def get(self, url: str) -> str | None:
        """Return body text, or None when the page does not exist (404)."""
        if self._client is None:
            raise RuntimeError("Fetcher must be used as an async context manager")
        last: Exception | None = None
        for _ in range(self._max_retries + 1):
            await self.limiter.wait()
            self.calls.append(url)
            try:
                resp = await self._client.get(url)
            except httpx.HTTPError as e:  # network flake
                last = e
                continue
            if resp.status_code == 404:
                return None
            if resp.status_code >= 500:
                last = httpx.HTTPStatusError(
                    f"{resp.status_code} for {url}", request=resp.request, response=resp
                )
                continue
            resp.raise_for_status()
            return resp.text
        raise httpx.HTTPError(f"GET {url} failed after retries: {last}")
