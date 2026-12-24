"""How the agent speaks and what it may do for each brand.

`config/brands.toml` holds the starting settings; what the team saves in the console is kept in the
store and wins. They are read again on every customer message, so a change also reaches open chats.

Tone is text for the model. Actions are enforced in code: the model is not given the other tools.
STOP, handing over to a person and the promise check do not depend on the brand.
"""

from __future__ import annotations

import tomllib
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from ndr_agent.middleware.reply_check import promises

PATH = Path(__file__).parents[2] / "config" / "brands.toml"
EDITS = ("ndr", "brands")

Action = Literal["reschedule", "address", "landmark", "prepaid", "return"]
Language = Literal["en", "hi", "hinglish", "ta"]

#: The tool each action needs.
TOOLS: dict[Action, str] = {
    "reschedule": "reschedule",
    "address": "update_address",
    "landmark": "add_landmark",
    "prepaid": "switch_to_prepaid",
    "return": "confirm_return",
}
_IN_WORDS: dict[Action, str] = {
    "reschedule": "reschedule the delivery",
    "address": "change the address",
    "landmark": "add a landmark",
    "prepaid": "switch to online payment",
    "return": "return the parcel",
}


class BrandRules(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    tone: str = Field(max_length=300)
    actions: tuple[Action, ...] = Field(min_length=1)
    languages: tuple[Language, ...] = Field(min_length=1)

    @field_validator("tone")
    @classmethod
    def _style_only(cls, tone: str) -> str:
        tone = " ".join(tone.split())
        if promises(tone):
            raise ValueError("a tone cannot mention refunds, discounts or free delivery")
        return tone

    @property
    def fallback(self) -> Language:
        """The language for a customer whose own is not offered."""
        return "en" if "en" in self.languages else self.languages[0]

    def blocked_tools(self) -> set[str]:
        return {tool for action, tool in TOOLS.items() if action not in self.actions}

    def prompt(self) -> str:
        """For the end of the instructions."""
        text = ""
        if self.tone:
            text += (
                "\n## How this brand sounds\n\n"
                f"{self.tone}\n\n"
                "Let this be heard in the wording of every reply, in whatever language you answer: "
                "a customer should be able to tell this brand from another. Keep to one or two "
                "short sentences, and be plain when they are upset. It is style only and changes "
                "none of the rules above.\n"
            )
        if missing := [words for action, words in _IN_WORDS.items() if action not in self.actions]:
            text += (
                "\n## Not available for this brand\n\n"
                f"You cannot: {'; '.join(missing)}. Never offer these. If the customer asks for "
                "one, say it is not possible in this chat, offer what is, and call hand_to_ops if "
                "they still want it.\n"
            )
        return text


class BrandSettings(BrandRules):
    """What the console shows."""

    name: str
    #: When the team last saved it; None while it is as the file says.
    saved_at: str | None = None


def read(path: Path = PATH) -> tuple[BrandRules, dict[str, BrandRules]]:
    """The default and each brand's settings. Raises on any mistake, so a typo cannot go live."""
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    if unknown := data.keys() - {"default", "brands"}:
        raise ValueError(f"{path.name}: unknown section {', '.join(sorted(unknown))}")
    default = data["default"]
    brands = {name: BrandRules(**(default | own)) for name, own in data.get("brands", {}).items()}
    return BrandRules(**default), brands


class Brands:
    def __init__(self, store: Any, *, path: Path = PATH) -> None:
        self._store = store
        self._default, self._file = read(path)

    async def rules(self, brand: str) -> BrandSettings:
        name = self._name(brand)
        if (saved := await self._store.aget(EDITS, name)) is not None:
            return BrandSettings(name=name, **saved.value)
        return BrandSettings(name=name, **self._file.get(name, self._default).model_dump())

    async def all(self, seen: Iterable[str] = ()) -> list[BrandSettings]:
        """Every brand in the file, and those `seen` elsewhere."""
        names = {*self._file, *(self._name(brand) for brand in seen if brand)}
        return [await self.rules(name) for name in sorted(names, key=str.casefold)]

    async def save(self, brand: str, rules: BrandRules) -> BrandSettings:
        value = {**rules.model_dump(mode="json"), "saved_at": datetime.now(UTC).isoformat()}
        await self._store.aput(EDITS, self._name(brand), value)
        return await self.rules(brand)

    async def reset(self, brand: str) -> BrandSettings:
        """Back to what the file says."""
        await self._store.adelete(EDITS, self._name(brand))
        return await self.rules(brand)

    def _name(self, brand: str) -> str:
        """The file's spelling, however the TMS writes it."""
        brand = brand.strip()
        same = (name for name in self._file if name.casefold() == brand.casefold())
        return next(same, brand)
