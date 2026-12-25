"""Hiding addresses from the model. The local model itself is checked only when it is present."""

from __future__ import annotations

import os
from typing import Any

import pytest
from deepagents import create_deep_agent
from langchain_core.messages import AIMessage
from langchain_core.tools import tool

from ndr_agent.middleware import build_middleware
from ndr_agent.redact import AddressRedactor, Span, tidy
from tests.unit.test_api import _call, _model

ADDRESS = "Flat 9, Rose Villa"


def _find(text: str) -> list[Span]:
    start = text.find(ADDRESS)
    return tidy(text, [(start, start + len(ADDRESS), "ADDRESS")] if start >= 0 else [])


async def test_the_model_sees_placeholders_and_the_tool_and_customer_see_the_address() -> None:
    saved: list[dict[str, str]] = []

    @tool
    async def save(line1: str, pincode: str) -> str:
        """Save an address."""
        saved.append({"line1": line1, "pincode": pincode})
        return f"DONE: we deliver to {pincode}."

    model = _model(
        _call("save", line1="[ADDRESS_1]", pincode="[PINCODE_2]"),
        AIMessage("Saved [ADDRESS_1], [PINCODE_2]. [ADDRESS_7]"),
    )
    agent = create_deep_agent(
        model=model,
        tools=[save],
        middleware=build_middleware(["save"], redact=_find),
    )
    result = await agent.ainvoke({"messages": [("user", f"{ADDRESS}, Pune 411038")]})

    seen = " ".join(f"{m.text} {getattr(m, 'tool_calls', '')}" for turn in model.seen for m in turn)
    assert "Rose Villa" not in seen and "411038" not in seen
    assert "[ADDRESS_1], Pune [PINCODE_2]" in seen
    assert saved == [{"line1": ADDRESS, "pincode": "411038"}]
    # A placeholder nothing was hidden under is dropped, never written out.
    assert result["messages"][-1].text == f"Saved {ADDRESS}, 411038. "


async def test_an_address_missed_in_one_sentence_is_still_hidden_there() -> None:
    def find(text: str) -> list[Span]:
        # Finds the address only in the customer's own wording.
        return _find(text) if text.startswith("It is") else []

    model = _model(AIMessage("ok"))
    agent = create_deep_agent(model=model, tools=[], middleware=build_middleware([], redact=find))
    await agent.ainvoke(
        {"messages": [("ai", f"Shall I save {ADDRESS}?"), ("user", f"It is {ADDRESS}")]}
    )
    assert "Rose Villa" not in " ".join(m.text for m in model.seen[0])


@pytest.mark.parametrize(
    ("text", "found", "hidden"),
    [
        ("Sector 21, Pune 411038", [(0, 15, "ADDRESS")], ["Sector 21", "411038"]),
        ("12 MG Road, Indore", [(0, 2, "ADDRESS"), (3, 18, "ADDRESS")], ["12 MG Road"]),
        ("Pune", [(0, 4, "ADDRESS")], []),
        ("Lane 4, पटना, पिनकोड", [(0, 20, "ADDRESS")], ["Lane 4"]),
        ("Pune Road", [(0, 9, "ADDRESS")], ["Pune Road"]),
    ],
)
def test_pieces_are_joined_and_the_city_stays(
    text: str, found: list[Span], hidden: list[str]
) -> None:
    assert [text[a:b] for a, b, _ in tidy(text, found)] == hidden


@pytest.mark.skipif(not os.environ.get("NDR_PII_MODEL"), reason="NDR_PII_MODEL is not set")
@pytest.mark.parametrize(
    "text",
    [
        "Address galat hai. Flat 302, Shanti Apartments, Sector 21, pincode 226010",
        "पता गलत है। Plot 9, Lane 4, Shivaji Colony, पिनकोड 110016",
        "முகவரி தவறு. B-17, Green Park Extension, பின்கோடு 600020",
    ],
)
def test_the_local_model_finds_an_address(text: str) -> None:
    redactor: Any = AddressRedactor(os.environ["NDR_PII_MODEL"])
    hidden = " | ".join(text[a:b] for a, b, _ in redactor(text))
    assert any(word in hidden for word in ("Sector 21", "Lane 4", "Green Park"))
    assert text.split()[-1] in hidden


async def test_the_provider_s_signature_is_sent_back_unchanged() -> None:
    signature = "AbC+411038/9876543210=="
    block = {"type": "text", "text": "ok 411038", "extras": {"signature": signature}}
    model = _model(AIMessage("fine"))
    agent = create_deep_agent(model=model, tools=[], middleware=build_middleware([], redact=_find))

    await agent.ainvoke({"messages": [AIMessage([block]), ("user", "hello")]})

    sent = next(m for m in model.seen[0] if m.type == "ai").content[0]
    assert sent["extras"] == {"signature": signature}
    assert "411038" not in sent["text"]


async def test_a_stray_short_find_does_not_break_other_text() -> None:
    def find(text: str) -> list[Span]:
        spans = [(m, m + 1, "ADDRESS") for m in [text.find("1")] if m >= 0]
        return spans + ([(0, 4, "ADDRESS")] if text.startswith("Road") else [])

    model = _model(AIMessage("ok"))
    agent = create_deep_agent(model=model, tools=[], middleware=build_middleware([], redact=find))

    await agent.ainvoke({"messages": [("user", "Road 1 on 2026-12-31, Roadside")]})

    seen = model.seen[0][-2].text
    assert seen == "[ADDRESS_1] 1 on 2026-12-31, Roadside"


def test_half_a_word_is_widened_to_the_whole_word() -> None:
    text = "B-17, MG Road"

    spans = tidy(text, [(2, 3, "ADDRESS"), (6, 13, "ADDRESS")])

    assert [text[a:b] for a, b, _ in spans] == [text]


def test_marks_around_an_address_are_not_part_of_it() -> None:
    from ndr_agent.middleware.address import _Vault

    vault = _Vault(lambda text: [(text.index("*"), text.index("?") + 1, "ADDRESS")])
    vault.learn("Is it **Flat 2, Baner Road**?")
    assert vault.hide("Flat 2, Baner Road") == "[ADDRESS_1]"
    assert vault.restore({"line1": "[ADDRESS_1]"}) == {"line1": "Flat 2, Baner Road"}


async def test_our_date_note_is_never_taken_for_an_address() -> None:
    """The finder once hid the note, and the model sent it to the customer as their address."""
    asked: list[str] = []

    def find(text: str) -> list[Span]:
        asked.append(text)
        return [(0, len(text), "ADDRESS")] if "Today is" in text else []

    model = _model(AIMessage("Which day?"))
    agent = create_deep_agent(model=model, tools=[], middleware=build_middleware([], redact=find))
    await agent.ainvoke({"messages": [("user", "Sunday please")]})
    assert not any("Today is" in text for text in asked)
    assert any("Today is" in m.text for m in model.seen[0])
