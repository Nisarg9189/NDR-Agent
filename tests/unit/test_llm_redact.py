import json
import threading
import time

import httpx
import pytest

from ndr_agent.llm_redact import LlmRedactor, locate


def _redactor(address=(), landmark=(), *, status=200, backup=None):
    def answer(request: httpx.Request) -> httpx.Response:
        content = json.dumps({"address": list(address), "landmark": list(landmark)})
        return httpx.Response(status, json={"choices": [{"message": {"content": content}}]})

    return LlmRedactor("http://127.0.0.1:8089", backup, transport=httpx.MockTransport(answer))


def _hidden(text, spans):
    return [(text[a:b], kind) for a, b, kind in spans]


def test_an_added_comma_still_finds_the_words():
    text = "என் வீடு 7/2 பாரதி நகர், பக்கத்தில்"
    spans = _redactor(["என் வீடு 7/2, பாரதி நகர்"])(text)
    assert _hidden(text, spans) == [("என் வீடு 7/2 பாரதி நகர்", "ADDRESS")]


def test_words_not_in_the_message_hide_all_of_it():
    text = "Flat 4, Om Residency"
    assert _redactor(["Flat 9, Sai Residency"])(text) == [(0, len(text), "ADDRESS")]


def test_landmark_and_pincode_have_their_own_spans():
    text = "Flat 4, Om Residency, near SBI ATM, 411038"
    spans = _redactor(["Flat 4, Om Residency, near SBI ATM, 411038"], ["SBI ATM"])(text)
    assert _hidden(text, spans) == [
        ("Flat 4, Om Residency", "ADDRESS"),
        ("SBI ATM", "LANDMARK"),
        ("411038", "PINCODE"),
    ]


def test_a_failing_server_uses_the_backup():
    assert _redactor(status=500, backup=lambda _text: [(0, 3, "ADDRESS")])("abcdef") == [
        (0, 3, "ADDRESS")
    ]
    with pytest.raises(httpx.HTTPStatusError):
        _redactor(status=500)("abcdef")


def test_after_a_failure_the_backup_answers_without_waiting():
    asked = []

    woken = threading.Event()

    def slow(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            woken.wait(5)  # still loading
            return httpx.Response(200)
        asked.append(request)
        raise httpx.ReadTimeout("asleep", request=request)

    redactor = LlmRedactor(
        "http://127.0.0.1:8089",
        lambda text: [(0, len(text), "ADDRESS")],
        transport=httpx.MockTransport(slow),
    )
    for text in ("first message", "second message", "first message"):
        assert redactor(text) == [(0, len(text), "ADDRESS")]
    assert len(asked) == 1
    woken.set()


def test_a_remote_server_that_has_slept_is_not_waited_for():
    release = threading.Event()
    asked = []

    def answer(request: httpx.Request) -> httpx.Response:
        asked.append(request.url.path)
        release.wait(5)  # still starting
        return httpx.Response(200)

    redactor = LlmRedactor(
        "https://gpu.example.com",
        lambda text: [(0, len(text), "ADDRESS")],
        key="k",
        transport=httpx.MockTransport(answer),
    )
    assert redactor("flat 7") == [(0, 6, "ADDRESS")]
    assert "/v1/chat/completions" not in asked
    release.set()


def test_a_remote_gpu_is_billed_while_awake_and_until_it_sleeps(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr("time.monotonic", lambda: now[0])
    redactor = LlmRedactor("https://gpu.example.com", key="k")
    redactor._bill(1000.0)
    assert redactor.awake_seconds == 300
    now[0] = 1100.0
    redactor._bill(1099.0)  # still awake: only the extension
    assert redactor.awake_seconds == 400
    now[0] = 5000.0
    redactor._bill(4999.0)  # slept in between
    assert redactor.awake_seconds == 701


def test_a_public_server_is_refused():
    with pytest.raises(ValueError):
        LlmRedactor("https://api.example.com")


def test_a_remote_server_needs_https_and_a_key():
    seen = []

    def answer(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers.get("Authorization"))
        return httpx.Response(200)

    with pytest.raises(ValueError):
        LlmRedactor("http://gpu.example.com", key="k")
    LlmRedactor("https://gpu.example.com", key="k", transport=httpx.MockTransport(answer)).check()
    assert seen == ["Bearer k"]


def test_warming_up_sends_a_first_request():
    asked = []

    def answer(request: httpx.Request) -> httpx.Response:
        asked.append(request.url.path)
        content = json.dumps({"address": [], "landmark": []})
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    LlmRedactor("http://127.0.0.1:8089", transport=httpx.MockTransport(answer)).warm()
    assert asked == ["/health", "/v1/chat/completions"]


def test_locate_finds_every_time():
    assert locate("MG Road, mg road", "MG Road") == [(0, 7), (9, 16)]
    assert locate("MG Road", "Link Road") is None


def test_gpu_time_goes_to_the_conversation_that_added_it(monkeypatch):
    now, chat = [1000.0], ["c1"]
    monkeypatch.setattr("time.monotonic", lambda: now[0])
    monkeypatch.setattr("ndr_agent.llm_redact._conversation", lambda: chat[0])
    redactor = LlmRedactor("https://gpu.example.com", key="k")
    redactor._bill(1000.0)
    now[0], chat[0] = 1100.0, "c2"
    redactor._bill(1100.0)
    assert redactor.awake_by == {"c1": 300, "c2": 100}


class Gpu:
    """A remote server that sleeps until `ready`, then finds one address in everything."""

    def __init__(self) -> None:
        self.ready = threading.Event()
        self.wakes = 0
        self.redactor = LlmRedactor(
            "https://gpu.example.com",
            lambda text: [(0, len(text), "BACKUP")],
            key="k",
            transport=httpx.MockTransport(self._answer),
        )

    def _answer(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            self.wakes += 1
            self.ready.wait(5)
            return httpx.Response(200)
        content = json.dumps({"address": ["Flat 7"], "landmark": []})
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})


@pytest.fixture
def gpu(monkeypatch):
    monkeypatch.setattr("ndr_agent.llm_redact._conversation", lambda: "c1")
    monkeypatch.setattr("ndr_agent.llm_redact.HOLD", 0.3)
    gpu = Gpu()
    yield gpu
    gpu.ready.set()


def test_a_message_waits_for_a_gpu_that_wakes_in_time(gpu):
    threading.Timer(0.05, gpu.ready.set).start()
    assert gpu.redactor("Flat 7, Pune") == [(0, 6, "ADDRESS")]


def test_a_conversation_is_held_once_and_then_the_backup_answers(gpu):
    since = time.monotonic()
    assert gpu.redactor("Flat 7")[0][2] == "BACKUP"
    held = time.monotonic() - since
    assert 0.25 < held < 1
    since = time.monotonic()
    assert gpu.redactor("Flat 7, again")[0][2] == "BACKUP"
    assert time.monotonic() - since < 0.1
    assert gpu.wakes == 1


async def test_nothing_waits_on_the_event_loop(gpu):
    since = time.monotonic()
    assert gpu.redactor("Flat 7")[0][2] == "BACKUP"
    assert time.monotonic() - since < 0.1


def test_waking_early_wakes_once_and_the_message_goes_to_the_model(gpu):
    since = time.monotonic()
    for _ in range(3):
        gpu.redactor.wake("c9")
    assert time.monotonic() - since < 0.1
    gpu.ready.set()
    assert gpu.redactor._woken.wait(2)
    gpu.redactor.wake("c9")  # awake: nothing to do
    assert gpu.wakes == 1
    assert gpu.redactor("Flat 7") == [(0, 6, "ADDRESS")]


def test_an_early_wake_up_is_billed_to_its_conversation():
    gpu = Gpu()
    gpu.ready.set()
    gpu.redactor.wake("c9")
    assert gpu.redactor._woken.wait(2)
    assert gpu.redactor.awake_by["c9"] >= 300


def test_a_gpu_that_fails_to_wake_ends_the_wait(monkeypatch, gpu):
    def refuse():
        raise httpx.ConnectError("no GPU")

    monkeypatch.setattr("ndr_agent.llm_redact.HOLD", 5)
    monkeypatch.setattr(gpu.redactor, "warm", refuse)
    since = time.monotonic()
    assert gpu.redactor("Flat 7")[0][2] == "BACKUP"
    assert time.monotonic() - since < 1


def test_a_person_gets_a_span_but_a_building_s_name_does_not():
    text = "Anita Desai, Flat 4, Anita Residency"
    redactor = _redactor(["Flat 4, Anita Residency"])
    redactor._names = lambda _text: [(0, 5), (6, 11), (21, 26)]
    assert _hidden(text, redactor(text)) == [
        ("Anita Desai", "NAME"),
        ("Flat 4, Anita Residency", "ADDRESS"),
    ]


def test_only_the_calls_count_as_work_and_not_the_practice_one(monkeypatch):
    monkeypatch.setattr("ndr_agent.llm_redact._conversation", lambda: "c1")

    def answer(request: httpx.Request) -> httpx.Response:
        content = json.dumps({"address": [], "landmark": []})
        timings = {"prompt_ms": 100, "predicted_ms": 400}
        body = {"choices": [{"message": {"content": content}}], "timings": timings}
        return httpx.Response(200, json=body)

    redactor = LlmRedactor(
        "https://gpu.example.com", key="k", transport=httpx.MockTransport(answer)
    )
    redactor.warm()
    assert redactor.worked_seconds == 0
    redactor("kal bhejna")
    redactor("kal bhejna")  # remembered, so not asked again
    assert (redactor.worked_seconds, redactor.worked_by) == (0.5, {"c1": 0.5})


def test_a_server_that_is_down_stops_the_start_only_without_a_backup():
    with pytest.raises(httpx.HTTPStatusError):
        _redactor(status=500).start()
    redactor = _redactor(status=500, backup=lambda _text: [(0, 3, "ADDRESS")])
    redactor.start()
    assert redactor("abcdef") == [(0, 3, "ADDRESS")]
