"""The lead agent: one Deep Agent that holds the whole conversation with one customer."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from deepagents import create_deep_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool

from ndr_agent.brands import BrandRules
from ndr_agent.harness import events as ev
from ndr_agent.middleware import build_middleware
from ndr_agent.middleware.profile import register_profile
from ndr_agent.redact import Span

DEFAULT_MODEL = "gemini-3.6-flash"
#: Writes the learning notes: about a ninth of the cost, and it never talks to a customer.
LEARNING_MODEL = "gemini-3.5-flash-lite"
INSTRUCTIONS = Path(__file__).with_name("instructions.md")
#: The NDR fields the model is told, with the city. Name, phone and address are left out on purpose.
FACTS = ("brand", "reason_code", "courier_remark", "attempt_no", "payment_mode", "cod_amount")


def gemini(name: str = DEFAULT_MODEL) -> BaseChatModel:
    """Needs `GOOGLE_API_KEY`. The client's own retries are kept low: `model_retry` retries."""
    from langchain_google_genai import ChatGoogleGenerativeAI

    # Low thinking: at the default, one tool call took several seconds of thinking.
    return ChatGoogleGenerativeAI(model=name, max_retries=1, timeout=30, thinking_level="low")


def system_prompt(ndr: Mapping[str, Any]) -> str:
    facts = "\n".join(f"- {key}: {ndr[key]}" for key in FACTS if ndr.get(key) is not None)
    if city := (ndr.get("address") or {}).get("city"):
        facts += f"\n- city: {city}"
    return f"{INSTRUCTIONS.read_text(encoding='utf-8')}\n## This order\n\n{facts}\n"


def build_lead(
    model: BaseChatModel,
    tools: list[BaseTool],
    ndr: Mapping[str, Any],
    *,
    clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    bus: ev.EventBus | None = None,
    redact: Callable[[str], list[Span]] | None = None,
    notes: str = "",
    rules: BrandRules | None = None,
    language: str | None = None,
    follows: bool = False,
    checkpointer: Any | None = None,
) -> Any:
    """`rules` are the brand's; without them everything is allowed. `language` is the chat's, and
    `follows` whether it changes with what the customer writes."""
    register_profile()
    languages = None
    if rules:
        blocked = rules.blocked_tools()
        tools = [tool for tool in tools if tool.name not in blocked]
        notes = rules.prompt() + notes
        languages = sorted(rules.languages, key=lambda language: language != rules.fallback)
    return create_deep_agent(
        model=model,
        tools=tools,
        system_prompt=system_prompt(ndr) + notes,
        checkpointer=checkpointer,
        middleware=build_middleware(
            [tool.name for tool in tools],
            clock=clock,
            bus=bus,
            redact=redact,
            languages=languages,
            opened_in=language,
            follows=follows,
        ),
    )
