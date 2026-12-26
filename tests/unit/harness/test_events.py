from __future__ import annotations

import subprocess
import sys

import pytest

FROZE = """
import asyncio
from ndr_agent.harness import events as ev

async def main():
    bus = ev.EventBus()

    async def heard(event):
        return None

    bus.subscribe(heard)
    bus.publish(ev.Event(ev.SHIPMENT_ACTION, "x", "test"))
    await asyncio.sleep(0)  # the subscriber is done, but not yet forgotten
    await bus.drain()

asyncio.run(main())
"""


def test_waiting_for_a_subscriber_that_just_finished_does_not_freeze() -> None:
    # In a process of its own: a frozen loop cannot be timed out from inside.
    try:
        subprocess.run([sys.executable, "-c", FROZE], check=True, timeout=20)
    except subprocess.TimeoutExpired:
        pytest.fail("the event loop froze")
