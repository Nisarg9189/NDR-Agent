from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from langgraph.store.memory import InMemoryStore

from ndr_agent.api import create_app
from ndr_agent.signin import PASS_SECONDS, TRIES, WAIT_SECONDS, SignIn, TooManyTries
from tests.fake_tms import FakeTms
from tests.team import EMAIL, PASSWORD, set_sign_in, sign_in
from tests.unit.test_api import _model

URL = "/api/ops/conversations"


def test_the_password_gives_a_pass_that_signing_out_ends(monkeypatch: pytest.MonkeyPatch) -> None:
    set_sign_in(monkeypatch)
    with TestClient(create_app(model=_model(), transport=FakeTms().transport())) as client:
        for email, password in ((EMAIL, "not-the-password"), ("who@example.com", PASSWORD)):
            body = {"email": email, "password": password}
            assert client.post("/api/ops/sign-in", json=body).json()["detail"] == "WRONG_SIGN_IN"
        given = sign_in(client, email=" Desk@Example.com ")
        assert client.get(URL, headers=given).is_success
        assert client.get(URL).status_code == 401
        # The password is not a pass.
        assert client.get(URL, headers={"Authorization": f"Bearer {PASSWORD}"}).status_code == 401
        assert client.post("/api/ops/sign-out", headers=given).status_code == 204
        assert client.get(URL, headers=given).status_code == 401


def test_without_a_login_there_is_no_console() -> None:
    with TestClient(create_app(model=_model(), transport=FakeTms().transport())) as client:
        assert (
            client.post("/api/ops/sign-in", json={"email": "", "password": ""}).status_code == 404
        )
        assert client.get(URL).status_code == 404


async def test_a_pass_runs_out_and_a_new_password_ends_it() -> None:
    now, store = [1000.0], InMemoryStore()
    signin = SignIn(EMAIL, PASSWORD, clock=lambda: now[0])
    given = await signin.enter(store, EMAIL, PASSWORD, address="a")
    assert given and await signin.allows(store, given)
    assert await SignIn(EMAIL, PASSWORD, clock=lambda: now[0]).allows(store, given)  # a restart
    assert given not in str([item.dict() for item in await store.asearch(("ndr",))])
    now[0] += PASS_SECONDS
    assert not await signin.allows(store, given)
    again = await signin.enter(store, EMAIL, PASSWORD, address="a")
    assert again
    changed = SignIn(EMAIL, "another-password", clock=lambda: now[0])
    assert not await changed.allows(store, again)


async def test_guessing_has_to_wait_but_others_can_sign_in() -> None:
    now, store = [1000.0], InMemoryStore()
    signin = SignIn(EMAIL, PASSWORD, clock=lambda: now[0])
    for _ in range(TRIES):
        assert await signin.enter(store, EMAIL, "guess", address="stranger") is None
    with pytest.raises(TooManyTries):
        await signin.enter(store, EMAIL, PASSWORD, address="stranger")
    assert await signin.enter(store, EMAIL, PASSWORD, address="team")
    now[0] += WAIT_SECONDS
    assert await signin.enter(store, EMAIL, PASSWORD, address="stranger")


def test_a_short_password_is_refused() -> None:
    with pytest.raises(ValueError, match="at least"):
        SignIn(EMAIL, "short")
