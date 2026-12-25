"""Find addresses and landmarks with a small LLM on this machine, to hide them from the remote one.

The model (tested: Qwen3 4B, Apache-2.0) is served by llama.cpp's `llama-server`, and copies out the
private parts of a message as JSON. `NDR_LLM_URL` names that server. It reads the message unmasked,
so it has to be on this machine or the private network, or be a server we run ourselves that is
reached over HTTPS with `NDR_LLM_KEY` (see `deploy/modal_llm.py`).

The model can miscopy. Its words are matched ignoring spaces and punctuation, and if one still is
not in the message, the whole message is hidden. If the server fails or is slow, `backup` answers
instead while the server is woken in the background. A remote server sleeps when idle and holds a
request while it starts, with no status to read, so after `SLEEPS_AFTER` idle seconds it is taken
to be asleep. `wake` starts it before a message comes; a message that comes too soon is held for
`HOLD` seconds, once in each conversation, before the backup answers it.
"""

from __future__ import annotations

import asyncio
import contextvars
import json
import logging
import threading
import time
from collections.abc import Callable
from urllib.parse import urlsplit

import httpx
from langgraph.config import get_config

from ndr_agent.redact import Span, apart, tidy, with_names

_LOGGER = logging.getLogger(__name__)

_SYSTEM = """You find personal location details in one customer message from a delivery chat in India. The message may be in English, Hindi, Hinglish or Tamil.
Copy the parts out EXACTLY as written, character for character. Never translate, fix or add anything.
- address: every house/flat number, building, street, area or colony part. Not the city, not the pincode.
- landmark: every place used to find the address (ATM, temple, school, shop, tank), without the words for "near".
If the message has none, return empty lists."""

_EXAMPLES = (
    (
        "Naya address: House 9, Rose Villa, MG Road, Big Bazaar ke paas, Pune 411001",
        {"address": ["House 9, Rose Villa, MG Road"], "landmark": ["Big Bazaar"]},
    ),
    (
        "घर नंबर 7, नेहरू नगर, डाकघर के सामने",
        {"address": ["घर नंबर 7, नेहरू नगर"], "landmark": ["डाकघर"]},
    ),
    ("kal shaam ko bhejna", {"address": [], "landmark": []}),
)

_PARTS = {"type": "array", "items": {"type": "string"}, "maxItems": 4}
_SCHEMA = {
    "type": "object",
    "properties": {"address": _PARTS, "landmark": _PARTS},
    "required": ["address", "landmark"],
}

_SKIPPED = " \t\n,.;:-।"

#: Seconds a customer's message may wait for the model; awake, it answers in about one.
TIMEOUT = 5
#: Seconds a conversation waits for a sleeping server before the backup answers. From asleep the GPU
#: takes about 7 to 15; whoever sends the message may stop waiting for our reply.
HOLD = 8
#: The idle time after which the remote GPU stops, and stops being billed (deploy/modal_llm.py).
IDLE = 300
#: A little under it: past this, the server is treated as asleep.
SLEEPS_AFTER = IDLE - 10
_CACHED = 4096


#: The conversation a wake-up is for, when it is asked for outside a turn.
_WOKEN_FOR: contextvars.ContextVar[str] = contextvars.ContextVar("woken_for", default="")


def _conversation() -> str:
    """The conversation whose turn is masking; empty outside one."""
    if woken_for := _WOKEN_FOR.get():
        return woken_for
    try:
        return str((get_config().get("configurable") or {}).get("thread_id") or "")
    except RuntimeError:
        return ""


class LlmRedactor:
    """`redactor(text)` gives the spans to hide. It blocks for about a second on a new text, and for
    `TIMEOUT` seconds at most when there is a backup.

    `quick` is for text the customer did not type, where a slow search is not worth its time.
    """

    def __init__(
        self,
        url: str,
        backup: Callable[[str], list[Span]] | None = None,
        *,
        transport: httpx.BaseTransport | None = None,
        key: str = "",
        names: Callable[[str], list[tuple[int, int]]] = lambda _text: [],
    ) -> None:
        parts = urlsplit(url)
        host = parts.hostname or ""
        local = host in ("127.0.0.1", "::1", "localhost") or bool(host and "." not in host)
        if not (local or (host and key and parts.scheme == "https")):
            raise ValueError("NDR_LLM_URL has to be local, or HTTPS with NDR_LLM_KEY")
        self._backup = backup
        #: People, from a small model of their own: asked for them too, this one hid ordinary words.
        self._names = names
        self._remote = not local
        self._answered = float("-inf")
        #: Seconds a remote GPU has been billed for by this process, the idle tail included.
        self.awake_seconds = 0.0
        self._awake_until = float("-inf")
        #: The same seconds, by the conversation whose request added them.
        self.awake_by: dict[str, float] = {}
        #: Seconds the GPU spent answering, without its start-up, its idle time or the network.
        self.worked_seconds = 0.0
        self.worked_by: dict[str, float] = {}
        self._billing = threading.Lock()
        self.quick = backup or (lambda text: tidy(text, []))
        # `trust_env=False`: a proxy from the environment would carry the message elsewhere.
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        self._client = httpx.Client(
            base_url=url,
            headers=headers,
            timeout=TIMEOUT if backup else 20,
            trust_env=False,
            transport=transport,
        )
        self._found: dict[str, list[Span]] = {}
        self._lock = threading.Lock()
        #: Set unless a wake-up is under way.
        self._woken = threading.Event()
        self._woken.set()
        #: When each conversation stops waiting for the server to wake.
        self._held_until: dict[str, float] = {}
        self._missed: set[str] = set()

    def check(self) -> None:
        """Raise if the model server is not answering. A sleeping GPU takes a while to start, and
        answers 503 while it loads the model."""
        since = time.monotonic()
        deadline = time.monotonic() + 180
        response = self._client.get("/health", timeout=180)
        while response.status_code == 503 and time.monotonic() < deadline:
            time.sleep(0.5)
            response = self._client.get("/health", timeout=180)
        response.raise_for_status()
        self._answered = time.monotonic()
        self._bill(since)

    def start(self) -> None:
        """Get ready before the app serves. With a backup this does not wait or fail: a model server
        that is down must not keep the whole app down."""
        if self._backup is None:
            self.warm()
        else:
            self._start_waking()

    def warm(self) -> None:
        """Wait until the model answers, and give it the slow first request, so that no customer
        does. Raise if the server is not there."""
        self.check()
        self._ask("flat 1, MG Road", timeout=180)

    def __call__(self, text: str) -> list[Span]:
        if (found := self._found.get(text)) is not None:
            return found
        if self._backup is not None:
            if self._asleep():
                self._start_waking()
            # Still asleep once the wake-up is over: it failed.
            if (self._asleep() or not self._woken.is_set()) and not self._hold():
                self._missed.add(text)
                return self._backup(text)
        try:
            found = self._find(text)
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as error:
            if self._backup is None:
                raise
            _LOGGER.error("[redact] the local LLM failed; using the backup", exc_info=True)
            if isinstance(error, httpx.HTTPError):
                self._missed.add(text)
            # A bad answer to one text says nothing about the server.
            if isinstance(error, httpx.HTTPError):
                self._start_waking()
            return self._backup(text)
        self._keep(text, found)
        return found

    def wake(self, conversation: str = "") -> None:
        """Start a sleeping GPU in the background, billed to `conversation`; free if it is awake."""
        if self._asleep():
            token = _WOKEN_FOR.set(conversation)
            try:
                self._start_waking()
            finally:
                _WOKEN_FOR.reset(token)

    def _asleep(self) -> bool:
        return self._remote and time.monotonic() - self._answered > SLEEPS_AFTER

    def _hold(self) -> bool:
        """Wait for the wake-up under way; whether the server is now awake."""
        conversation = _conversation()
        if not conversation or _on_event_loop():
            return False
        until = self._held_until.setdefault(conversation, time.monotonic() + HOLD)
        return self._woken.wait(max(0.0, until - time.monotonic())) and not self._asleep()

    def _keep(self, text: str, found: list[Span]) -> None:
        if len(self._found) >= _CACHED:
            self._found.clear()
        self._found[text] = found

    def _bill(self, since: float) -> None:
        """The GPU was up from `since` and stays up `IDLE` seconds after now."""
        if not self._remote:
            return
        with self._billing:
            until = time.monotonic() + IDLE
            added = until - max(self._awake_until, since)
            self.awake_seconds += added
            if conversation := _conversation():
                self.awake_by[conversation] = self.awake_by.get(conversation, 0.0) + added
            self._awake_until = until

    def _work(self, seconds: float) -> None:
        if not self._remote:
            return
        with self._billing:
            self.worked_seconds += seconds
            if conversation := _conversation():
                self.worked_by[conversation] = self.worked_by.get(conversation, 0.0) + seconds

    def _start_waking(self) -> None:
        with self._lock:
            if not self._woken.is_set():
                return
            self._woken.clear()
        # The wake is billed to the conversation that needed it.
        context = contextvars.copy_context()
        threading.Thread(target=context.run, args=(self._wake,), daemon=True).start()

    def _wake(self) -> None:
        """Wait on the server, which starts a sleeping GPU, give it the slow first request, and
        search what the backup answered meanwhile, so that no customer waits for that later."""
        try:
            self.warm()
            self._held_until.clear()  # only now: a broken server costs a conversation one wait
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            _LOGGER.warning("[redact] the local LLM did not wake")
            return
        finally:
            self._woken.set()
        self._search_missed()

    def _search_missed(self) -> None:
        try:
            while self._missed:
                text = self._missed.pop()
                self._keep(text, self._find(text))
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            _LOGGER.warning("[redact] the local LLM could not search a message again")

    def _find(self, text: str) -> list[Span]:
        if not text.strip():
            return []
        found = self._ask(text)
        address: list[Span] = []
        landmarks: list[Span] = []
        for key, kind, spans in (
            ("address", "ADDRESS", address),
            ("landmark", "LANDMARK", landmarks),
        ):
            for words in found[key]:
                at = locate(text, words)
                if at is None:
                    _LOGGER.warning("[redact] the local LLM miscopied; hiding the whole message")
                    return [(0, len(text), "ADDRESS")]
                spans += [(start, end, kind) for start, end in at]

        # A pincode has its own placeholder, so it is cut out of the address first.
        pins = tidy(text, [])
        pieces = address
        for low, high, _kind in pins:
            pieces = [
                (a, b, kind)
                for start, end, kind in pieces
                for a, b in ((start, min(end, low)), (max(start, high), end))
                if b > a and text[a:b].strip(_SKIPPED)
            ]
        spans = tidy(text, pieces)
        for start, end, kind in landmarks:
            if any(k == "ADDRESS" and a < end and start < b for a, b, k in spans):
                spans = apart(text, spans, (start, end))
            elif not any(a < end and start < b for a, b, _ in spans):
                spans.append((start, end, kind))
        return with_names(text, sorted(spans), self._names(text))

    def _ask(self, text: str, *, timeout: float | None = None) -> dict[str, list[str]]:
        messages = [{"role": "system", "content": _SYSTEM}]
        for said, answer in _EXAMPLES:
            messages.append({"role": "user", "content": said})
            messages.append(
                {"role": "assistant", "content": json.dumps(answer, ensure_ascii=False)}
            )
        messages.append({"role": "user", "content": text})
        since = time.monotonic()
        response = self._client.post(
            "/v1/chat/completions",
            json={
                "messages": messages,
                "temperature": 0,
                "max_tokens": 400,
                "chat_template_kwargs": {"enable_thinking": False},
                "response_format": {"type": "json_object", "schema": _SCHEMA},
            },
            timeout=httpx.USE_CLIENT_DEFAULT if timeout is None else timeout,
        )
        response.raise_for_status()
        self._answered = time.monotonic()
        self._bill(since)
        body = response.json()
        if timeout is None:  # else the practice request, which is part of starting up
            took = body.get("timings") or {}  # llama.cpp's own clock
            if "prompt_ms" in took and "predicted_ms" in took:
                self._work((took["prompt_ms"] + took["predicted_ms"]) / 1000)
            else:
                self._work(self._answered - since)
        return json.loads(body["choices"][0]["message"]["content"])


def _on_event_loop() -> bool:
    """Waiting here would stop every other customer."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


def locate(text: str, words: str) -> list[tuple[int, int]] | None:
    """Where `words` are in `text`, ignoring case, spaces and punctuation; None if nowhere."""
    keep = [i for i, c in enumerate(text) if c not in _SKIPPED]
    flat = "".join(text[i].lower()[0] for i in keep)
    want = "".join(c.lower()[0] for c in words if c not in _SKIPPED)
    if len(want) < 2:
        return []  # a character identifies nobody
    spans = []
    at = flat.find(want)
    while at >= 0:
        spans.append((keep[at], keep[at + len(want) - 1] + 1))
        at = flat.find(want, at + len(want))
    return spans or None
