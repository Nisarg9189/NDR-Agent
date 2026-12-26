"""The TMS client: one shared rate limit, safe retries, all pages, writes that cannot double.

Two rules come from how the sandbox behaves. A read is retried; a write never is, because the TMS
does not dedupe on `Idempotency-Key` and a failed response does not say the write failed. So every
write is handed out as a `ConfirmedWrite`, which reads the shipment before it writes. A 429 is the
exception: the request was turned away, so sending it again is safe.

Errors carry the status and the TMS error code only, never the request or response body, which hold
the customer's address.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import random
import time
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from typing import Any
from urllib.parse import quote

import httpx

from ndr_agent.adapters.write_job import ConfirmedWrite, PermanentWriteError

SANDBOX_URL = "https://d2fx6o52qv8n2b.cloudfront.net"
PER_MINUTE = 30
PER_PAGE = 50
#: Requests per window that the feed and reminders leave free for customers waiting for a reply.
LIVE_RESERVE = 10

Sleep = Callable[[float], Awaitable[None]]


class TmsError(Exception):
    """A TMS call that did not succeed."""


class TmsUnavailable(TmsError):
    """No usable answer after retrying. For a write, it may or may not have been applied."""


class TmsRefused(TmsError, PermanentWriteError):
    """The TMS said no (409 OPTED_OUT, 422 BAD_DATE, 404, 401): retrying cannot help."""

    def __init__(self, status: int, code: str) -> None:
        super().__init__(f"{status} {code}".strip())
        self.status = status
        self.code = code


class RateLimiter:
    """At most `limit` requests in any `window` seconds. One per API key, per process."""

    def __init__(
        self,
        limit: int = PER_MINUTE,
        window: float = 60.0,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Sleep = asyncio.sleep,
    ) -> None:
        self._limit = limit
        self._window = window
        self._clock = clock
        self._sleep = sleep
        self._sent: deque[float] = deque()
        self._paused_until = 0.0

    async def acquire(self, *, reserve: int = 0) -> None:
        """Wait for a slot. `reserve` slots are left for callers that pass a smaller one."""
        await self.room(reserve=reserve)
        self._sent.append(self._clock())

    async def room(self, *, reserve: int = 0) -> None:
        """Wait until there is a slot without taking it, before work that will need several."""
        allowed = max(1, self._limit - reserve)
        while True:
            now = self._clock()
            while self._sent and now - self._sent[0] >= self._window:
                self._sent.popleft()
            if now >= self._paused_until and len(self._sent) < allowed:
                return
            wait = self._paused_until - now
            if len(self._sent) >= allowed:
                oldest_to_leave = self._sent[len(self._sent) - allowed]
                wait = max(wait, oldest_to_leave + self._window - now)
            await self._sleep(wait)

    def pause(self, seconds: float) -> None:
        """The TMS answered 429: send nothing for `seconds`."""
        self._paused_until = max(self._paused_until, self._clock() + seconds)


_LIMITERS: dict[str, RateLimiter] = {}


def limiter_for(api_key: str) -> RateLimiter:
    """Every client of one key shares a limiter, as the TMS counts by key."""
    return _LIMITERS.setdefault(hashlib.sha256(api_key.encode()).hexdigest(), RateLimiter())


class ShipmentWrite(ConfirmedWrite):
    """A write checked against the shipment. Someone who has just read it can pass it to
    `start_from`, which saves the first check's request; every later check reads it again."""

    def __init__(
        self,
        key: str,
        *,
        apply: Callable[[], Awaitable[None]],
        read: Callable[[], Awaitable[dict[str, Any]]],
        applied: Callable[[dict[str, Any]], bool],
        pause: Callable[[int], Awaitable[None]],
    ) -> None:
        self._known: dict[str, Any] | None = None

        async def is_applied() -> bool:
            known, self._known = self._known, None
            return applied(await read() if known is None else known)

        super().__init__(key, apply=apply, is_applied=is_applied, pause=pause)

    def start_from(self, shipment: dict[str, Any]) -> None:
        self._known = shipment


class TmsClient:
    def __init__(
        self,
        api_key: str,
        *,
        base_url: str = SANDBOX_URL,
        transport: httpx.AsyncBaseTransport | None = None,
        limiter: RateLimiter | None = None,
        attempts: int = 5,
        sleep: Sleep = asyncio.sleep,
    ) -> None:
        self._http = httpx.AsyncClient(
            base_url=base_url,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=10.0,
            transport=transport,
        )
        #: Tells two keys apart without holding one.
        self.key_id = hashlib.sha256(api_key.encode()).hexdigest()[:16]
        #: Whether the last request got an answer; `None` before the first one.
        self.reachable: bool | None = None
        #: When `reachable` was last learned, as a Unix time.
        self.checked_at = 0.0
        self._limiter = limiter or limiter_for(api_key)
        self._attempts = attempts
        self._sleep = sleep

    async def aclose(self) -> None:
        await self._http.aclose()

    async def quiet(self) -> None:
        """Wait until customers have room, before work that nobody is waiting for."""
        await self._limiter.room(reserve=LIVE_RESERVE)

    # -- reads --------------------------------------------------------------------------------

    async def open_ndrs(self) -> list[dict[str, Any]]:
        """Every open NDR, all pages. A list that changes while it is paged can skip or repeat
        an entry: repeats are dropped here, and the next poll picks up a skipped one."""
        found: dict[str, dict[str, Any]] = {}
        async for page in self.ndr_pages():
            found.update({ndr["ndr_id"]: ndr for ndr in page})
        return list(found.values())

    async def ndr_pages(self) -> AsyncIterator[list[dict[str, Any]]]:
        """The open NDRs a page at a time, for a caller that acts on each page as it comes."""
        page: int | None = 1
        while page is not None:
            body = await self._request(
                "GET",
                "/v1/ndr",
                params={"status": "open", "page": page, "per_page": PER_PAGE},
                reserve=LIVE_RESERVE,
            )
            yield body["data"]
            page = body["next_page"]

    async def first_ndrs(self) -> list[dict[str, Any]]:
        """The first page of open NDRs: one request."""
        params = {"status": "open", "page": 1, "per_page": PER_PAGE}
        return (await self._request("GET", "/v1/ndr", params=params))["data"]

    async def ndr(self, awb: str) -> dict[str, Any] | None:
        """The NDR for one shipment, open or closed, with the customer and reason."""
        body = await self._request("GET", "/v1/ndr", params={"awb": awb})
        return body["data"][0] if body["data"] else None

    async def shipment(self, awb: str, *, reserve: int = 0) -> dict[str, Any]:
        return await self._request("GET", f"/v1/shipments/{_segment(awb)}", reserve=reserve)

    async def pincode(self, code: str) -> dict[str, Any]:
        """`{"valid": bool, "serviceable": bool}`: check both before taking a new address."""
        return await self._request("GET", f"/v1/pincodes/{_segment(code)}")

    async def create_webhook(self, url: str) -> None:
        await self._request("POST", "/v1/webhooks", body={"url": url})

    # -- writes -------------------------------------------------------------------------------

    def reschedule(self, awb: str, date: str, slot: str, note: str = "") -> ShipmentWrite:
        wanted = {"date": date, "slot": slot}
        return self._write(
            awb,
            "reattempt",
            {**wanted, "note": note} if note else wanted,
            lambda shipment: shipment.get("next_attempt") == wanted,
        )

    def update_address(
        self, awb: str, *, line1: str, city: str, pincode: str, landmark: str = ""
    ) -> ShipmentWrite:
        address = {"line1": line1, "landmark": landmark, "city": city, "pincode": pincode}
        return self._write(
            awb,
            "address",
            address,
            lambda shipment: all(
                # The TMS gives an empty landmark back as null.
                ((shipment.get("address") or {}).get(key) or "") == value
                for key, value in address.items()
            ),
        )

    def switch_to_prepaid(self, awb: str) -> ShipmentWrite:
        """The TMS sends the customer the payment link."""
        return self._write(
            awb,
            "payment-mode",
            {"mode": "prepaid"},
            lambda shipment: str(shipment.get("payment_mode", "")).startswith("PREPAID"),
        )

    def confirm_rto(self, awb: str, reason: str) -> ShipmentWrite:
        return self._write(
            awb,
            "rto",
            {"reason": reason},
            lambda shipment: any(
                entry.get("event") == "RTO_CONFIRMED" for entry in shipment.get("timeline", [])
            ),
        )

    def opt_out(self, awb: str) -> ShipmentWrite:
        """After this the TMS refuses address writes, so save any outcome first."""
        return self._write(awb, "opt-out", {}, lambda shipment: bool(shipment.get("opted_out")))

    def _write(
        self,
        awb: str,
        action: str,
        body: Mapping[str, Any],
        applied: Callable[[dict[str, Any]], bool],
    ) -> ShipmentWrite:
        digest = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:12]
        key = f"{awb}:{action}:{digest}"
        path = f"/v1/shipments/{_segment(awb)}/{action}"

        async def apply() -> None:
            await self._request("POST", path, body=body, headers={"Idempotency-Key": key})

        async def pause(attempt: int) -> None:
            await self._sleep(min(4.0, 0.5 * 2 ** (attempt - 1)))

        return ShipmentWrite(
            key, apply=apply, read=lambda: self.shipment(awb), applied=applied, pause=pause
        )

    # -- the wire -----------------------------------------------------------------------------

    async def _request(
        self,
        method: str,
        path: str,
        *,
        params: Mapping[str, Any] | None = None,
        body: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
        reserve: int = 0,
    ) -> dict[str, Any]:
        failure = ""
        for attempt in range(self._attempts):
            await self._limiter.acquire(reserve=reserve)
            try:
                response = await self._http.request(
                    method, path, params=params, json=body, headers=headers
                )
            except httpx.TransportError as error:
                failure = type(error).__name__
            else:
                if response.status_code == 429:
                    failure = "429"
                    self._limiter.pause(_retry_after(response))
                    continue
                if response.status_code < 500:
                    self.reachable, self.checked_at = True, time.time()
                if response.is_success:
                    try:
                        return response.json()
                    except ValueError:
                        failure = "unreadable response"
                elif response.status_code < 500:
                    raise TmsRefused(response.status_code, _error_code(response))
                else:
                    failure = str(response.status_code)
            if method != "GET":
                break
            if attempt + 1 < self._attempts:
                await self._sleep(min(8.0, 0.5 * 2**attempt) * random.uniform(0.5, 1.0))
        self.reachable, self.checked_at = False, time.time()
        raise TmsUnavailable(f"{method} {path}: {failure}")


def _segment(value: str) -> str:
    """One path segment: an AWB or pincode typed by a customer cannot reach another route."""
    encoded = quote(value, safe="")
    if encoded in ("", ".", ".."):
        raise TmsRefused(404, "NOT_FOUND")
    return encoded


def _retry_after(response: httpx.Response) -> float:
    try:
        return max(0.0, float(response.headers["retry-after"]))
    except (KeyError, ValueError):
        return 60.0


def _error_code(response: httpx.Response) -> str:
    try:
        return str(response.json()["error"]["code"])
    except (ValueError, KeyError, TypeError):
        return ""
