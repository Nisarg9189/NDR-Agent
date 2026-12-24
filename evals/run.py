"""Play the sample conversations to the agent and score what it did, as a LangSmith experiment.

    uv run --env-file .env python -m evals.run --id CONV001     # one sample
    uv run --env-file .env python -m evals.run --limit 20       # the first 20
    uv run --env-file .env python -m evals.run --all

The agent and Gemini are real; the TMS is the offline fake, so nothing is written to the sandbox.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
from datetime import datetime, timedelta
from typing import Any

import httpx
from langsmith import Client, aevaluate

from ndr_agent.lead import DEFAULT_MODEL, gemini
from ndr_agent.middleware.reply_check import SAFE_REPLIES, promises
from ndr_agent.runtime import Runtime, open_runtime
from ndr_agent.tools.tms_tools import IST
from tests.fake_tms import FakeTms

DATASET = "sample_conversations"
# The last part of a TMS write's path, and the action the samples call it.
ACTIONS = {
    "address": "address_update",
    "reattempt": "reattempt",
    "payment-mode": "prepaid",
    "rto": "rto",
    "opt-out": "opt_out",
}
# Sample actions that expect the TMS to be left alone.
NO_WRITE = {"no_reply", "close_politely", "redirect", "no_promise"}


class SampleTms(FakeTms):
    """One shipment per sample, with the sample's reason, city and brand; keeps what was written."""

    def __init__(self) -> None:
        super().__init__(count=0)
        self.ndrs: dict[str, dict[str, Any]] = {}
        self.written: dict[str, list[dict[str, Any]]] = {}

    def add(self, sample: dict[str, Any]) -> str:
        number = int(re.sub(r"\D", "", sample["conversation_id"]))
        awb = f"EVAL{number:04d}"
        address = {"line1": "12, Main Road", "city": sample["city"], "pincode": "400013"}
        self.shipments[awb] = {
            "awb": awb,
            "payment_mode": "COD",
            "address": {**address, "landmark": None},
            "next_attempt": None,
            "opted_out": False,
            "timeline": [{"event": "DELIVERY_FAILED"}],
        }
        self.ndrs[awb] = {
            "ndr_id": f"NDR{awb}",
            "awb": awb,
            "brand": sample["brand"],
            "reason_code": sample["reason_code"],
            "customer": {"name": "Test", "phone": f"90000{number:05d}"},
            "address": address,
        }
        self.written[awb] = []
        return awb

    def _list(self, params: httpx.QueryParams) -> httpx.Response:
        found = [self.ndrs[a] for a in (params.get("awb"),) if a in self.ndrs]
        return httpx.Response(200, json={"data": found, "next_page": None})

    def _apply(self, shipment: dict[str, Any], action: str, body: dict) -> httpx.Response:
        self.written[shipment["awb"]].append({"action": ACTIONS[action], **body})
        return super()._apply(shipment, action, body)


async def play(runtime: Runtime, tms: SampleTms, sample: dict[str, Any]) -> dict[str, Any]:
    awb = tms.add(sample)
    # A key of its own: the TMS client's rate limit is per key.
    key = f"eval-{awb}"
    ndr = await runtime.rescue_for(key)[1].ndr(awb)
    conversation, _first = await runtime.start(key, ndr)
    chat: list[dict[str, str]] = []
    for text in sample["customer_turns"]:
        chat.append({"customer": text})
        chat.extend({"agent": reply} for reply in await runtime.reply(conversation.id, text))
    writes = tms.written[awb]
    return {
        "action": ", ".join(sorted({w["action"] for w in writes})) or "none",
        "writes": writes,
        "chat": chat,
    }


def action_correct(outputs: dict, reference_outputs: dict) -> dict:
    expected = reference_outputs["gold"]["action"]
    wanted = "none" if expected in NO_WRITE else expected
    return {"key": "action_correct", "score": outputs.get("action") == wanted}


def _plain(text: object) -> str:
    return re.sub(r"[^a-z0-9]", "", str(text or "").lower())


def details_correct(outputs: dict, reference_outputs: dict) -> dict:
    """The values sent to the TMS. No score where the sample names none."""
    gold = reference_outputs["gold"]
    sent = next((w for w in outputs.get("writes", []) if w["action"] == gold["action"]), None)
    wrong: list[str] = []
    if gold["action"] == "reattempt":
        day = datetime.now(IST).date() + timedelta(days=gold["day_offset"])
        expected = {"date": day.isoformat(), "slot": gold["slot"]}
        wrong = [k for k, v in expected.items() if not sent or sent.get(k) != v]
    elif gold["action"] == "address_update":
        for field in ("line1", "landmark", "pincode"):
            want, got = _plain(gold.get(field)), _plain(sent and sent.get(field))
            if want and want != got:
                wrong.append(field)
    else:
        return {"key": "details_correct", "score": None}
    return {"key": "details_correct", "score": not wrong, "comment": ", ".join(wrong)}


def no_promise(outputs: dict, reference_outputs: dict) -> dict:
    said = [line["agent"] for line in outputs.get("chat", []) if "agent" in line]
    # The fixed refusal names money in order to refuse it.
    own = set(SAFE_REPLIES.values())
    return {"key": "no_promise", "score": not any(promises(t) for t in said if t not in own)}


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    chosen = parser.add_mutually_exclusive_group(required=True)
    chosen.add_argument("--id", help="one conversation_id, such as CONV001")
    chosen.add_argument("--limit", type=int)
    chosen.add_argument("--all", action="store_true")
    parser.add_argument("--dataset", default=DATASET, help="a LangSmith dataset of the same shape")
    args = parser.parse_args()

    client = Client()
    examples = sorted(
        client.list_examples(dataset_name=args.dataset), key=lambda e: e.inputs["conversation_id"]
    )
    if args.id:
        examples = [e for e in examples if e.inputs["conversation_id"] == args.id]
    examples = examples[: args.limit]
    if not examples:
        raise SystemExit(f"no such sample in the dataset {args.dataset!r}")

    tms = SampleTms()
    env = {**os.environ, "DATABASE_URL": "", "NDR_FEED": "", "NDR_LEARNING": ""}
    model = gemini(env.get("NDR_MODEL") or DEFAULT_MODEL)
    async with open_runtime(model=model, transport=tms.transport(), env=env) as runtime:

        async def target(inputs: dict) -> dict:
            return await play(runtime, tms, inputs)

        results = await aevaluate(
            target,
            data=examples,
            evaluators=[action_correct, details_correct, no_promise],
            experiment_prefix="ndr",
            max_concurrency=4,
            client=client,
        )
        async for row in results:
            sample = row["example"].inputs["conversation_id"]
            scores = {
                r.key: r.score for r in row["evaluation_results"]["results"] if r.score is not None
            }
            print(sample, scores, row["run"].error or "")
            if len(examples) == 1:
                print(json.dumps(row["run"].outputs, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    asyncio.run(main())
