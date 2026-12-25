"""Signing in to the ops console with the team's one email and password.

The browser gets a random pass that runs out, never the password itself. Only a hash of the pass is
stored, so the database gives nobody a way in, and passes survive a restart. A new password ends
every pass given for the old one.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
import time
from collections.abc import Callable, Mapping
from typing import Any

PASSES = ("ndr", "ops_passes")
PASS_SECONDS = 12 * 3600
#: Wrong passwords from one address before it has to wait.
TRIES = 5
WAIT_SECONDS = 300
MIN_PASSWORD = 10


class TooManyTries(Exception):
    pass


class SignIn:
    def __init__(
        self, email: str, password: str, *, clock: Callable[[], float] = time.time
    ) -> None:
        if len(password) < MIN_PASSWORD:
            raise ValueError(f"NDR_OPS_PASSWORD needs at least {MIN_PASSWORD} characters")
        self._email = _plain(email)
        self._password = self._hash(password)
        self._clock = clock
        self._wrong: dict[str, list[float]] = {}

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> SignIn | None:
        email, password = env.get("NDR_OPS_EMAIL", ""), env.get("NDR_OPS_PASSWORD", "")
        return cls(email, password) if email and password else None

    async def enter(self, store: Any, email: str, password: str, *, address: str) -> str | None:
        """A pass, or `None` if the email or password is wrong. `address` is who is trying: tries
        are counted for each, so nobody can lock the team out."""
        since = self._clock() - WAIT_SECONDS
        recent = {a: [t for t in tries if t > since] for a, tries in self._wrong.items()}
        self._wrong = {a: tries for a, tries in recent.items() if tries}
        if len(self._wrong.get(address, ())) >= TRIES:
            raise TooManyTries
        # Both are always compared, so the time taken does not tell which one was wrong.
        known = hmac.compare_digest(_plain(email), self._email)
        if not hmac.compare_digest(self._hash(password), self._password) or not known:
            self._wrong.setdefault(address, []).append(self._clock())
            return None
        self._wrong.pop(address, None)
        given = secrets.token_urlsafe(32)
        until = self._clock() + PASS_SECONDS
        await store.aput(PASSES, _key(given), {"until": until, "for": self._password.hex()})
        return given

    async def allows(self, store: Any, given: str) -> bool:
        item = await store.aget(PASSES, _key(given))
        if item is None:
            return False
        if item.value["until"] > self._clock() and item.value["for"] == self._password.hex():
            return True
        await store.adelete(PASSES, _key(given))
        return False

    async def leave(self, store: Any, given: str) -> None:
        await store.adelete(PASSES, _key(given))

    def _hash(self, password: str) -> bytes:
        """Slow on purpose, as it is stored with each pass."""
        return hashlib.scrypt(password.encode(), salt=self._email, n=2**14, r=8, p=1)


def _plain(email: str) -> bytes:
    return email.strip().lower().encode()


def _key(given: str) -> str:
    return hashlib.sha256(given.encode()).hexdigest()
