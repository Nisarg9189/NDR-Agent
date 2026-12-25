"""Per-brand settings: the file, what the team saves, and that the agent follows them."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage
from langgraph.store.memory import InMemoryStore

from ndr_agent import brands, messages
from ndr_agent.brands import TOOLS, BrandRules, Brands
from ndr_agent.runtime import open_runtime
from tests.fake_tms import FakeTms
from tests.team import TEAM
from tests.unit.test_api import _call, _model
from tests.unit.test_console import _client

ALL = {"actions": tuple(TOOLS), "languages": ("en", "hi", "hinglish", "ta")}


def _rules(**changes: Any) -> BrandRules:
    return BrandRules(**({"tone": "Calm.", **ALL} | changes))


def test_every_real_brand_has_its_own_tone_and_may_do_everything() -> None:
    _default, by_name = brands.read()
    assert len(by_name) == 10 == len({b.tone for b in by_name.values()})
    assert all(not b.blocked_tools() and len(b.languages) == 4 for b in by_name.values())


@pytest.mark.parametrize(
    "line",
    ['actions = ["refund"]', 'tonne = "Calm."', "languages = []", 'tone = "Offer a 10% discount"'],
)
def test_a_mistake_in_the_file_stops_the_start(tmp_path: Path, line: str) -> None:
    text = brands.PATH.read_text(encoding="utf-8")
    (tmp_path / "brands.toml").write_text(f'{text}\n[brands."New"]\n{line}\n', encoding="utf-8")
    with pytest.raises(ValueError):
        Brands(InMemoryStore(), path=tmp_path / "brands.toml")


async def test_what_the_team_saves_wins_until_it_is_reset() -> None:
    store = InMemoryStore()
    ours = Brands(store)
    before = await ours.rules("boAt")
    await ours.save("BOAT", _rules(actions=("return",)))
    after = await Brands(store).rules("boAt")  # as after a restart
    assert (after.tone, after.actions, bool(after.saved_at)) == ("Calm.", ("return",), True)
    assert (await ours.rules("Plum")).saved_at is None
    assert await ours.reset("boAt") == before


async def _start(runtime: Any, language: str = "en") -> tuple[Any, list[str]]:
    ndr = {
        "ndr_id": "N1",
        "awb": "DLV0001",
        "brand": "Plum",
        "reason_code": "",
        "customer": {"phone": "9000000001", "preferred_language": language},
    }
    return await runtime.start("k", ndr)


async def test_a_blocked_action_is_neither_offered_nor_run() -> None:
    tms = FakeTms()
    model = _model(_call("switch_to_prepaid"), AIMessage("That is not possible here."))
    async with open_runtime(
        model=model, store=InMemoryStore(), transport=tms.transport(), env={}
    ) as runtime:
        await runtime.brands.save("Plum", _rules(actions=("reschedule", "return")))
        chat, _ = await _start(runtime)
        await runtime.reply(chat.id, "I want to pay online please")
    assert tms.writes() == []
    prompt = model.seen[0][0].text
    assert "Calm." in prompt and "You cannot: change the address" in prompt
    assert "switch to online payment" in prompt


async def test_stop_works_whatever_the_brand_allows() -> None:
    tms = FakeTms()
    async with open_runtime(
        model=_model(), store=InMemoryStore(), transport=tms.transport(), env={}
    ) as runtime:
        await runtime.brands.save("Plum", _rules(actions=("return",)))
        chat, _ = await _start(runtime)
        await runtime.reply(chat.id, "STOP")
    assert tms.shipments["DLV0001"]["opted_out"]


async def test_only_the_brands_languages_are_used() -> None:
    model = _model(AIMessage("Which day?"))
    async with open_runtime(
        model=model, store=InMemoryStore(), transport=FakeTms().transport(), env={}
    ) as runtime:
        await runtime.brands.save("Plum", _rules(languages=("en", "hi")))
        chat, first = await _start(runtime, "ta")
        expected = messages.first(
            "en",
            brand="Plum",
            reason_code="",
            options=("reschedule", "address"),
            languages=("en", "hi"),
        )
        assert first == [expected]
        assert "reply Hindi" in first[0] and "Tamil" not in first[0]
        await runtime.reply(chat.id, "நாளை மாலை அனுப்புங்கள்")
        assert (await runtime.conversations.get(chat.id)).language == "en"
    note = model.seen[0][-1].text
    assert "Answer in English" in note and "Tamil" not in note


def test_the_team_edits_a_brand_in_the_console(monkeypatch: pytest.MonkeyPatch) -> None:
    body = {"tone": "Calm.", "actions": ["return"], "languages": ["en"]}
    path = "/api/ops/brands/The%20Souled%20Store"
    with _client(monkeypatch) as client:
        assert client.get("/api/ops/brands").status_code == 401
        assert client.put(path, json=body).status_code == 401
        assert client.put(path, json=body, headers=TEAM).json()["saved_at"]
        shown = {b["name"]: b for b in client.get("/api/ops/brands", headers=TEAM).json()}
        assert shown["The Souled Store"]["actions"] == ["return"]
        for bad in ({"tone": "Offer a refund"}, {"actions": []}, {"languages": ["fr"]}):
            assert client.put(path, json=body | bad, headers=TEAM).status_code == 422
        assert client.put("/api/ops/brands/Nope", json=body, headers=TEAM).status_code == 404
        assert client.delete(path, headers=TEAM).json()["saved_at"] is None
