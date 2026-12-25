"""Polite, cached access to the public Jolpica-F1 API (Ergast compatible).

Every response is written to disk and never requested again, so a second run is offline.
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from ..settings import write_atomic

BASE_URL = "https://api.jolpi.ca/ergast/f1"
PAGE = 100  # the API's maximum page size
MIN_INTERVAL = 0.35  # seconds between requests: under the published burst limit of 4 per second
HOURLY_LIMIT = 480  # the published sustained limit is 500 per hour
USER_AGENT = "pitwall-season-sim/1.0"
RETRY_CODES = {429, 500, 502, 503, 504}

Fetch = Callable[[str], bytes]


class FetchError(Exception):
    """The API could not be reached or answered nonsense."""


def http_get(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    with urllib.request.urlopen(request, timeout=40) as response:
        body: bytes = response.read()
    return body


class JolpicaClient:
    """Disk-cached, throttled client. ``offline`` refuses to touch the network."""

    def __init__(
        self,
        cache: Path,
        offline: bool = False,
        fetch: Fetch = http_get,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        log: Callable[[str], None] | None = None,
    ) -> None:
        self.cache = cache
        self.offline = offline
        self.fetch = fetch
        self.sleep = sleep
        self.clock = clock
        self.log = log or (lambda _: None)
        self.requests = 0
        self._sent: list[float] = []

    def _path(self, resource: str, offset: int) -> Path:
        slug = re.sub(r"[^a-zA-Z0-9]+", "_", resource).strip("_")
        return self.cache / f"{slug}__{offset}.json"

    def _throttle(self) -> None:
        now = self.clock()
        if self._sent and (wait := self._sent[-1] + MIN_INTERVAL - now) > 0:
            self.sleep(wait)
            now = self.clock()
        self._sent = [t for t in self._sent if now - t < 3600.0]
        if len(self._sent) >= HOURLY_LIMIT:
            wait = 3600.0 - (now - self._sent[0]) + 1.0
            self.log(f"hourly request limit reached, pausing {wait / 60:.0f} min")
            self.sleep(wait)
        self._sent.append(self.clock())

    def _download(self, url: str) -> dict[str, Any]:
        delay = 2.0
        problem = ""
        for _ in range(7):
            self._throttle()
            self.requests += 1
            try:
                data = json.loads(self.fetch(url))
                if isinstance(data, dict) and "MRData" in data:
                    return data
                problem = "unexpected response"
            except urllib.error.HTTPError as exc:
                if exc.code not in RETRY_CODES:
                    raise FetchError(f"{url}: HTTP {exc.code}") from exc
                problem = f"HTTP {exc.code}"
                after = exc.headers.get("Retry-After") if exc.headers else None
                if after and after.isdigit():
                    delay = max(delay, float(after))
            except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError) as exc:
                problem = str(exc)
            self.sleep(delay)
            delay = min(delay * 2, 120.0)
        raise FetchError(f"{url}: gave up after 7 attempts ({problem})")

    def page(self, resource: str, offset: int = 0, refresh: bool = False) -> dict[str, Any]:
        """One page of a resource such as ``2023/results``, from disk when possible."""
        path = self._path(resource, offset)
        if path.is_file() and not refresh:
            try:
                cached: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))["MRData"]
                return cached
            except (json.JSONDecodeError, KeyError, UnicodeDecodeError):
                pass  # a damaged cache entry is simply fetched again
        if self.offline:
            raise FetchError(f"{resource} (offset {offset}) is not cached and the client is offline")
        data = self._download(f"{BASE_URL}/{resource}.json?limit={PAGE}&offset={offset}")
        write_atomic(path, json.dumps(data, separators=(",", ":")))
        result: dict[str, Any] = data["MRData"]
        return result

    def pages(self, resource: str, refresh: bool = False) -> Iterator[dict[str, Any]]:
        offset = 0
        while True:
            data = self.page(resource, offset, refresh)
            yield data
            step = int(data["limit"]) or PAGE
            offset += step
            if offset >= int(data["total"]):
                return
