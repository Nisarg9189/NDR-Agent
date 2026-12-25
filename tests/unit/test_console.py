"""The inbox and chat routes: what each shows, who may call it, and taking a chat over."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from ndr_agent.adapters.conversations import Message
from ndr_agent.api import create_app
from ndr_agent.console import _expects_cost, _unsaved
from ndr_agent.rescue import TEAM_RETURNED
from tests.fake_tms import FakeTms
from tests.team import TEAM, TeamClient, set_sign_in
from tests.unit.test_api import _call, _model, _tomorrow


def _client(monkeypatch: pytest.MonkeyPatch, *script: Any) -> TestClient:
    set_sign_in(monkeypatch)
    monkeypatch.setenv("NDR_TMS_KEY", "console")
    return TeamClient(create_app(model=_model(*script), transport=FakeTms().transport()))


def test_the_inbox_needs_the_token(monkeypatch: pytest.MonkeyPatch) -> None:
    with _client(monkeypatch) as client:
        assert client.get("/api/ops/conversations").status_code == 401
        wrong = {"Authorization": "Bearer no"}
        assert client.post("/api/ops/demo", headers=wrong).status_code == 401
        assert client.get("/api/chat/c-unknown").status_code == 404


def test_a_booked_delivery_shows_in_the_chat_and_the_metrics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    script = (
        AIMessage("Tomorrow morning?"),
        _call("reschedule", date_iso=_tomorrow(), slot="morning"),
        AIMessage("Booked."),
    )
    with _client(monkeypatch, *script) as client:
        row = client.post("/api/ops/demo", headers=TEAM).json()
        assert row["state"] == "waiting"
        for text in ("kal subah", "haan"):
            chat = client.post(f"/api/chat/{row['id']}/messages", json={"text": text}).json()
        assert chat["state"] == "booked"
        assert [m["sender"] for m in chat["messages"]] == ["agent", "customer"] * 2 + ["agent"]
        assert "actions" not in chat
        inbox = client.get("/api/ops/conversations", headers=TEAM).json()
    assert inbox["metrics"]["contacted"] == 1
    assert inbox["metrics"]["resolved"] == 1
    assert inbox["metrics"]["rescued_percent"] == 100.0


def test_taking_over_a_booked_delivery_keeps_it_rescued(monkeypatch: pytest.MonkeyPatch) -> None:
    script = (
        AIMessage("Tomorrow morning?"),
        _call("reschedule", date_iso=_tomorrow(), slot="morning"),
        AIMessage("Booked."),
    )
    with _client(monkeypatch, *script) as client:
        row = client.post("/api/ops/demo", headers=TEAM).json()
        for text in ("kal subah", "haan"):
            client.post(f"/api/chat/{row['id']}/messages", json={"text": text})
        client.post(f"/api/ops/conversations/{row['id']}/takeover", headers=TEAM)
        inbox = client.get("/api/ops/conversations", headers=TEAM).json()
    assert inbox["conversations"][0]["state"] == "needs_person"
    assert inbox["metrics"]["resolved"] == 1
    assert inbox["metrics"]["rescued_percent"] == 100.0


def test_after_a_takeover_the_agent_is_silent_and_the_team_answers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _client(monkeypatch) as client:  # no script: a model call would fail the test
        row = client.post("/api/ops/demo", headers=TEAM).json()
        url = f"/api/ops/conversations/{row['id']}"
        early = client.post(f"{url}/messages", json={"text": "hi"}, headers=TEAM)
        assert early.status_code == 409
        taken = client.post(f"{url}/takeover", headers=TEAM).json()
        assert taken["conversation"]["state"] == "needs_person"
        chat = client.post(f"/api/chat/{row['id']}/messages", json={"text": "hello?"}).json()
        assert chat["messages"][-1]["sender"] == "customer"
        sent = client.post(f"{url}/messages", json={"text": "Hi, Asha here"}, headers=TEAM).json()
        assert sent["messages"][-1] == {**sent["messages"][-1], "sender": "ops"}


def test_closing_a_chat_stops_the_agent(monkeypatch: pytest.MonkeyPatch) -> None:
    with _client(monkeypatch) as client:  # no script: a model call would fail the test
        row = client.post("/api/ops/demo", headers=TEAM).json()
        url = f"/api/ops/conversations/{row['id']}"
        closed = client.post(f"{url}/close", headers=TEAM).json()
        assert closed["conversation"]["state"] == "closed"
        chat = client.post(f"/api/chat/{row['id']}/messages", json={"text": "hello?"}).json()
        assert [m["sender"] for m in chat["messages"]] == ["agent", "customer"]
        assert client.post(f"{url}/close").status_code == 401


def test_the_shipment_panel_and_the_tms_light(monkeypatch: pytest.MonkeyPatch) -> None:
    with _client(monkeypatch) as client:
        assert client.get("/api/ops/conversations", headers=TEAM).json()["tms_online"] is None
        row = client.post("/api/ops/demo", headers=TEAM).json()
        inbox = client.get("/api/ops/conversations", headers=TEAM).json()
        assert inbox["tms_online"] is True and inbox["tms_checked_at"] > 0
        assert inbox["metrics"]["cost_per_rescue_inr"] is None
        url = f"/api/ops/conversations/{row['id']}/shipment"
        found = client.get(url, headers=TEAM).json()
        assert found["payment_mode"] == "COD" and found["city"] == "Mumbai"
        assert "old" not in found.values()
        assert client.get(url).status_code == 401


def test_a_free_chat_is_not_mistaken_for_one_whose_cost_was_lost() -> None:
    def said(*lines: tuple[str, str]) -> list[Message]:
        return [Message(seq=i, sender=s, text=t, at="") for i, (s, t) in enumerate(lines, 1)]  # type: ignore[arg-type]

    opening = ("agent", "Hello")
    assert not _expects_cost(said(opening))
    assert not _expects_cost(said(opening, ("customer", "STOP"), ("agent", "Okay")))
    answered = said(opening, ("customer", "kal"), ("agent", "Booked"))
    assert _expects_cost(answered)


def test_an_unconfirmed_change_needs_a_person_until_it_is_saved() -> None:
    def event(label: str, text: str) -> SimpleNamespace:
        return SimpleNamespace(label=label, text=text)

    lost = event("tms.address", "NOT CONFIRMED: the TMS has not shown this change.")
    booked = event("tms.reattempt", "DONE: delivery booked.")
    assert _unsaved([lost, booked])
    assert not _unsaved([lost, booked, event("tms.address", "DONE: the address is updated.")])
    assert _unsaved([event("needs_check", "update_address")])


def test_only_someone_about_to_write_wakes_the_masker(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NDR_EVAL_HOOKS", "1")
    woken: list[str] = []
    with _client(monkeypatch) as client:
        monkeypatch.setattr(
            client.app.state.runtime, "wake_masker", lambda chat="": woken.append(chat)
        )
        body = {"awb": "DLV0001", "tms_api_key": "console"}
        chat = client.post("/api/eval/conversations", json=body).json()["conversation_id"]
        assert woken == [chat]  # the judges' endpoint
        client.get(f"/api/chat/{chat}")  # the page asks this every few seconds
        assert client.post("/api/ops/open").status_code == 401
        assert client.post("/api/chat/c-unknown/open").status_code == 404
        assert woken == [chat]
        assert client.post(f"/api/chat/{chat}/open").status_code == 204
        assert client.post("/api/ops/open", headers=TEAM).status_code == 204
        assert woken == [chat, chat, ""]
        client.post(f"/api/ops/conversations/{chat}/close", headers=TEAM)
        client.post(f"/api/chat/{chat}/open")
        assert len(woken) == 3


def _taken_over(client: TestClient) -> tuple[str, str]:
    row = client.post("/api/ops/demo", headers=TEAM).json()
    url = f"/api/ops/conversations/{row['id']}"
    return row["id"], url


def test_the_team_changes_the_delivery_after_taking_over(monkeypatch: pytest.MonkeyPatch) -> None:
    booking = {"action": "reschedule", "date": _tomorrow(), "slot": "evening"}
    with _client(monkeypatch) as client:  # no script: a model call would fail the test
        _id, url = _taken_over(client)
        assert client.post(f"{url}/change", json=booking).status_code == 401
        early = client.post(f"{url}/change", json=booking, headers=TEAM)
        assert (early.status_code, early.json()["detail"]) == (409, "TAKE_OVER_FIRST")
        client.post(f"{url}/takeover", headers=TEAM)
        for bad in ({"action": "reschedule"}, {"action": "refund"}, {"action": "landmark"}):
            assert client.post(f"{url}/change", json=bad, headers=TEAM).status_code == 422
        late = client.post(f"{url}/change", json=booking | {"date": "2020-01-01"}, headers=TEAM)
        assert late.status_code == 422 and late.json()["detail"].startswith("Offer a day from")
        done = client.post(f"{url}/change", json=booking, headers=TEAM).json()
        assert done["conversation"]["outcome"] == "booked"
        assert done["actions"][-1]["action"] == "tms.reattempt"
        assert done["actions"][-1]["detail"].startswith("DONE by our team")
        told = done["messages"][-1]
        date = "-".join(reversed(_tomorrow().split("-")))
        assert told["sender"] == "ops" and date in told["text"]
        address = {"action": "address", "line1": "Flat 2, MG Road", "city": "Pune"}
        assert client.post(
            f"{url}/change", json=address | {"pincode": "411001"}, headers=TEAM
        ).is_success


def test_the_agent_goes_on_after_the_team(monkeypatch: pytest.MonkeyPatch) -> None:
    with _client(monkeypatch, AIMessage("It comes tomorrow evening.")) as client:
        chat, url = _taken_over(client)
        client.post(f"{url}/takeover", headers=TEAM)
        booking = {"action": "reschedule", "date": _tomorrow(), "slot": "evening"}
        client.post(f"{url}/change", json=booking, headers=TEAM)
        client.post(f"{url}/messages", json={"text": "Booked for you"}, headers=TEAM)
        client.post(f"/api/chat/{chat}/messages", json={"text": "when does it come?"})
        back = client.post(f"{url}/hand-back", headers=TEAM).json()
        # A message that waited is answered at once, knowing what the team did.
        assert back["messages"][-1]["text"] == "It comes tomorrow evening."
        assert back["conversation"]["status"] == "open"
        assert "handed_to_agent" in [a["action"] for a in back["actions"]]
        model = client.app.state.runtime._model  # type: ignore[attr-defined]
        assert f"delivery booked for {_tomorrow()} in the evening" in model.seen[0][0].text


def test_after_a_return_by_the_team_the_agent_is_told_to_offer_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _client(monkeypatch, AIMessage("It is going back.")) as client:
        chat, url = _taken_over(client)
        client.post(f"{url}/takeover", headers=TEAM)
        done = client.post(f"{url}/change", json={"action": "return"}, headers=TEAM).json()
        assert done["conversation"]["outcome"] == "returned"
        assert done["messages"][-1]["sender"] == "ops"  # the customer hears of it
        client.post(f"{url}/hand-back", headers=TEAM)
        client.post(f"/api/chat/{chat}/messages", json={"text": "kitna hua"})
        model = client.app.state.runtime._model  # type: ignore[attr-defined]
        assert TEAM_RETURNED in model.seen[0][0].text
