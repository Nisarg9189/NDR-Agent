"""Tones: copies of a brand made in parallel, read back, and one merged after a backup."""

import asyncio
import json
import os
import shutil
import time
from pathlib import Path

import pytest

from ndr_agent.harness import events as ev
from ndr_agent.harness.policy import Delivery, decide
from ndr_agent.harness.protocols import ExecResult
from ndr_agent.harness.tones import (
    DEFAULT_CONTEXT,
    Tones,
    TonesError,
    ToneSpec,
    ToneWatch,
    next_ids,
)

BRAND = "/workspace/brands/plum"


class RecordingExec:
    """Records each command and answers with the next scripted output."""

    def __init__(self, *outputs: ExecResult | str) -> None:
        self.commands: list[str] = []
        self._outputs = list(outputs)

    async def execute(self, command: str, *, timeout: int | None = None) -> ExecResult:
        self.commands.append(command)
        answer = self._outputs.pop(0) if self._outputs else ExecResult("")
        return answer if isinstance(answer, ExecResult) else ExecResult(answer)


class LocalExec:
    """Runs each command in a real local shell, so the scripts themselves are what is tested."""

    async def execute(self, command: str, *, timeout: int | None = None) -> ExecResult:
        process = await asyncio.create_subprocess_exec(
            "/bin/sh",
            "-c",
            command,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        output, _ = await asyncio.wait_for(process.communicate(), timeout or 60)
        return ExecResult(output.decode(), process.returncode)


class FakeRunner:
    def __init__(self, fail_on: int | None = None) -> None:
        self.started: list[dict] = []
        self._fail_on = fail_on

    async def start(self, brief, *, effort, label="", wave=None) -> str:
        if self._fail_on is not None and len(self.started) + 1 == self._fail_on:
            raise RuntimeError("Delegation is unavailable in this run")
        self.started.append({"brief": brief, "effort": effort, "label": label, "wave": wave})
        return f"t-{len(self.started)}"

    async def run(self, brief, *, effort, label="", wave=None):  # pragma: no cover - unused
        raise NotImplementedError


# -- commands and briefs ------------------------------------------------------------------------


async def test_prepare_copies_each_tone_without_other_tones_or_drafts():
    sandbox = RecordingExec()
    folders = await Tones(sandbox).prepare(BRAND, ["a", "b"])

    assert folders == [f"{BRAND}/tones/a", f"{BRAND}/tones/b"]
    (script,) = sandbox.commands  # one sandbox call for every tone
    assert "command -v rsync" in script
    assert "rsync -a --delete --delete-excluded --exclude=/tones --exclude=/out" in script
    # Without rsync: `cp -a` of every other top-level entry, into a folder emptied first.
    assert 'rm -rf "$2"' in script and 'cp -a "$entry" "$2"/' in script
    assert "tones|out) continue" in script
    assert 'copy_tree "$brand" "$brand/tones/a"' in script
    assert 'copy_tree "$brand" "$brand/tones/b"' in script


async def test_the_copy_method_can_be_forced():
    for use_rsync, expected in ((True, "HAVE_RSYNC=1"), (False, "HAVE_RSYNC=0")):
        sandbox = RecordingExec()
        await Tones(sandbox, use_rsync=use_rsync).prepare(BRAND, ["a"])
        assert expected in sandbox.commands[0]
        assert "command -v rsync" not in sandbox.commands[0]


@pytest.mark.parametrize("tone_id", ["../x", "_backup-1", ".meta", "a b", "", "a/b"])
async def test_a_tone_id_is_one_safe_folder_name(tone_id):
    sandbox = RecordingExec()
    with pytest.raises(TonesError):
        await Tones(sandbox).prepare(BRAND, [tone_id])
    assert sandbox.commands == []


@pytest.mark.parametrize("brand", ["/", "/workspace", "workspace/brands/x", "/a/../b", "/a/b/"])
async def test_a_brand_is_an_absolute_folder_two_levels_deep(brand):
    sandbox = RecordingExec()
    with pytest.raises(TonesError):
        await Tones(sandbox).prepare(brand, ["a"])
    assert sandbox.commands == []


async def test_each_tone_needs_its_own_id():
    sandbox = RecordingExec()
    for ids in (["a", "a"], []):
        with pytest.raises(TonesError):
            await Tones(sandbox).prepare(BRAND, ids)
    assert sandbox.commands == []


async def test_a_failed_command_raises_with_the_tail_of_its_output():
    sandbox = RecordingExec(ExecResult("rsync: write failed: No space left on device", 23))
    with pytest.raises(TonesError, match="No space left") as raised:
        await Tones(sandbox).prepare(BRAND, ["a"])
    assert "exit 23" in str(raised.value)


async def test_an_unknown_exit_code_counts_only_with_the_scripts_last_marker():
    missing = RecordingExec(ExecResult("partial", None))
    with pytest.raises(TonesError):
        await Tones(missing).prepare(BRAND, ["a", "b"])
    finished = RecordingExec(ExecResult("@@prepared@@ a\n@@prepared@@ b\n", None))
    assert len(await Tones(finished).prepare(BRAND, ["a", "b"])) == 2


def test_the_brief_names_the_folder_the_direction_and_what_to_leave_there():
    tones = Tones(RecordingExec())
    brief = tones.brief_for(ToneSpec("b", "Friendly Hinglish, one question"), BRAND)

    assert "Friendly Hinglish, one question" in brief
    assert f"{BRAND}/tones/b/ is a full copy of the brand folder" in brief
    assert f"{BRAND}/tones/b/out/" in brief
    assert f"{BRAND}/tones/b/tone.json" in brief
    assert '{"id": "b", "direction":' in brief
    assert "everything you" in brief and "change goes in" in brief
    assert DEFAULT_CONTEXT in brief
    shared = tones.brief_for(ToneSpec("b", "x"), BRAND, context="A reminder for COD buyers.")
    assert "A reminder for COD buyers." in shared and DEFAULT_CONTEXT not in shared


def test_a_custom_template_keeps_placeholders_it_does_not_know():
    tones = Tones(RecordingExec())
    brief = tones.brief_for(ToneSpec("c", "formal tone"), BRAND, "{id}: {direction} {unknown}")
    assert brief == "c: formal tone {unknown}"


async def test_start_prepares_once_then_starts_one_helper_per_tone_in_one_wave():
    sandbox, runner = RecordingExec(), FakeRunner()
    specs = [ToneSpec("a", "friendly tone"), ToneSpec("b", "formal tone")]

    started = await Tones(sandbox).start(BRAND, specs, runner, "max")

    assert started == {"a": "t-1", "b": "t-2"}
    (script,) = sandbox.commands
    assert '.meta/a.json"' in script and '"direction": "friendly tone"' in script
    assert [s["effort"] for s in runner.started] == ["max", "max"]
    assert {s["wave"] for s in runner.started} == {"tones plum"}
    assert [s["label"] for s in runner.started] == ["tone a: friendly tone", "tone b: formal tone"]
    assert "friendly tone" in runner.started[0]["brief"]
    assert f"{BRAND}/tones/b/" in runner.started[1]["brief"]


async def test_a_helper_that_cannot_start_names_the_ones_already_running():
    runner = FakeRunner(fail_on=2)
    with pytest.raises(TonesError) as raised:
        await Tones(RecordingExec()).start(BRAND, [ToneSpec("a", "x"), ToneSpec("b", "y")], runner)
    assert raised.value.started == {"a": "t-1"}
    assert "tone b did not start" in str(raised.value)


def test_next_ids_continue_after_the_tones_on_disk():
    assert next_ids(["a", "b"], 2) == ["c", "d"]
    assert next_ids([], 27)[-2:] == ["z", "a2"]
    assert next_ids("abcdefghijklmnopqrstuvwxyz", 2) == ["a2", "b2"]
    assert next_ids(["a"], 0) == []


# -- reading and merging --------------------------------------------------------------------------


async def test_collect_reads_each_tones_json_and_falls_back_to_its_direction():
    written = {
        "id": "a",
        "direction": "Friendly tone",
        "summary": "Short and formal English.",
        "drafts": ["out/draft-1.txt", "/abs/draft-2.txt", 3],
    }
    output = (
        "\n@@tone@@ a\n@@meta@@\n"
        + json.dumps({"id": "a", "direction": "friendly"})
        + "\n@@json@@\n"
        + json.dumps(written, indent=2)
        + "\n\n@@tone@@ b\n@@meta@@\n"
        + json.dumps({"id": "b", "direction": "formal tone"})
        + "\n\n@@tone@@ c\n@@json@@\nnot json\n"
        + "\n@@tone@@ a2\n"
    )
    sandbox = RecordingExec(output)

    results = await Tones(sandbox).collect(BRAND)

    assert [r.id for r in results] == ["a", "b", "c", "a2"]
    a, b, c, a2 = results
    assert a.ready and a.direction == "Friendly tone" and a.summary == "Short and formal English."
    assert a.drafts == [f"{BRAND}/tones/a/out/draft-1.txt", "/abs/draft-2.txt"]
    assert a.dir == f"{BRAND}/tones/a"
    assert not b.ready and b.direction == "formal tone" and b.drafts == []
    assert not c.ready and not a2.ready
    assert "_backup-*) continue" in sandbox.commands[0]


async def test_pick_backs_up_then_merges_and_returns_the_changed_files():
    output = (
        "@@changed@@ ./\n@@changed@@ templates/\n@@changed@@ templates/reminder.txt\n@@changed@@ voice.md\n"
        f"@@backup@@ {BRAND}/tones/_backup-20260927-120000\n"
    )
    sandbox = RecordingExec(output)
    at = 1_790_510_400.0  # 2026-09-27 12:00:00 UTC

    picked = await Tones(sandbox, clock=lambda: at).pick(BRAND, "b")

    assert picked.changed == ["templates/reminder.txt", "voice.md"]
    assert picked.backup == f"{BRAND}/tones/_backup-20260927-120000"
    (script,) = sandbox.commands
    assert script.index('copy_tree "$brand" "$backup"') < script.index("rsync -a -u")
    assert "--exclude=/tone.json --exclude=/tones --exclude=/out" in script
    assert "cmp -s" in script  # the fallback when the sandbox has no rsync


async def test_pick_of_a_missing_tone_raises():
    sandbox = RecordingExec(ExecResult(f"no tone folder at {BRAND}/tones/z", 3))
    with pytest.raises(TonesError, match="no tone folder"):
        await Tones(sandbox).pick(BRAND, "z")


# -- the scripts in a real shell ------------------------------------------------------------------


def _write(path: Path, text: str, mtime: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    os.utime(path, (mtime, mtime))


COPY_METHODS = [
    pytest.param(
        True,
        id="rsync",
        marks=pytest.mark.skipif(shutil.which("rsync") is None, reason="no rsync here"),
    ),
    pytest.param(False, id="cp"),
]


@pytest.mark.parametrize("use_rsync", COPY_METHODS)
async def test_prepare_collect_and_pick_in_a_real_shell(tmp_path, use_rsync):
    brand = tmp_path / "brands" / "plum"
    then = time.time() - 10_000
    _write(brand / "templates" / "reminder.txt", "root v1", then)
    _write(brand / "src" / "tones" / "keep.ts", "a folder named tones, deeper down", then)
    _write(brand / "policy.json", "{}", then)
    _write(brand / ".env.local", "hidden", then)
    _write(brand / "out" / "final.txt", "outreach", then)
    tones = Tones(LocalExec(), use_rsync=use_rsync, clock=lambda: then)

    await tones.start(
        str(brand), [ToneSpec("a", "friendly"), ToneSpec("b", "formal")], FakeRunner()
    )

    a = brand / "tones" / "a"
    assert (a / "templates" / "reminder.txt").read_text() == "root v1"
    assert (a / "src" / "tones" / "keep.ts").exists() and (a / ".env.local").exists()
    assert (a / "out").is_dir() and not any((a / "out").iterdir())
    assert not (a / "tones").exists()

    # The helper makes tone a; meanwhile the lead edits the brand's policy.json.
    _write(a / "templates" / "reminder.txt", "reminder, friendly", then + 100)
    _write(a / "templates" / "first_message.txt", "first message", then + 100)
    _write(a / "policy.json", "{}", then)
    _write(a / "out" / "draft-1.txt", "draft", then + 100)
    tone_json = {
        "id": "a",
        "direction": "friendly",
        "summary": "Type.",
        "drafts": ["out/draft-1.txt"],
    }
    _write(a / "tone.json", json.dumps(tone_json), then + 100)
    _write(brand / "policy.json", '{"lead": "edit"}', then + 200)

    results = await tones.collect(str(brand))
    assert [(r.id, r.ready, r.direction) for r in results] == [
        ("a", True, "friendly"),
        ("b", False, "formal"),
    ]
    assert results[0].drafts == [str(a / "out" / "draft-1.txt")]

    picked = await tones.pick(str(brand), "a")

    assert sorted(picked.changed) == ["templates/first_message.txt", "templates/reminder.txt"]
    assert (brand / "templates" / "reminder.txt").read_text() == "reminder, friendly"
    assert (brand / "templates" / "first_message.txt").read_text() == "first message"
    assert (brand / "policy.json").read_text() == '{"lead": "edit"}'  # newer in the brand
    assert not (brand / "tone.json").exists()
    assert sorted(p.name for p in (brand / "out").iterdir()) == ["final.txt"]
    backup = Path(picked.backup)
    assert backup.parent == brand / "tones" and backup.name.startswith("_backup-")
    assert (backup / "templates" / "reminder.txt").read_text() == "root v1"
    assert not (backup / "out").exists()
    assert [r.id for r in await tones.collect(str(brand))] == ["a", "b"]

    # Preparing a tone again starts it over from the brand as it now is.
    _write(brand / "tones" / "b" / "stray.txt", "left over", then)
    await tones.prepare(str(brand), ["b"])
    assert not (brand / "tones" / "b" / "stray.txt").exists()
    assert (
        brand / "tones" / "b" / "templates" / "first_message.txt"
    ).read_text() == "first message"


# -- hearing the tones end ----------------------------------------------------------------------


def _ended(kind: str, task_id: str, thread: str = "th-1") -> ev.Event:
    return ev.Event(kind, thread, task_id, label="tone", text="report")


def _attention(seen: list[ev.Event]) -> list[ev.Event]:
    return [e for e in seen if e.kind == ev.JOB_ATTENTION]


def _watch(bus: ev.EventBus) -> tuple[ToneWatch, list[ev.Event]]:
    seen: list[ev.Event] = []
    bus.subscribe(seen.append)
    return ToneWatch("th-1", "plum", bus=bus), seen


def test_the_person_is_pinged_once_after_the_last_tone_ends():
    bus = ev.EventBus()
    watch, seen = _watch(bus)
    specs = [ToneSpec("a", "friendly tone"), ToneSpec("b", "formal tone")]
    watch.expect({"a": "t-1", "b": "t-2"}, specs)

    bus.publish(_ended(ev.TASK_DONE, "t-1"))
    bus.publish(ev.Event(ev.TASK_PROGRESS, "th-1", "t-2", text="halfway"))
    bus.publish(_ended(ev.TASK_DONE, "t-2", thread="th-other"))
    bus.publish(_ended(ev.TASK_DONE, "t-9"))
    assert _attention(seen) == [] and watch.pending() == {"b": "t-2"}

    bus.publish(_ended(ev.TASK_FAILED, "t-2"))
    bus.publish(_ended(ev.TASK_DONE, "t-2"))

    (attention,) = _attention(seen)
    assert attention.thread_id == "th-1" and attention.source == watch.id
    assert attention.label == "tones for plum"
    assert attention.text == (
        "The tones for plum are ready to compare: a (friendly tone). Not finished: b (failed). "
        "Pick the one to build on."
    )
    assert attention.data["ping"] is True
    assert [row["status"] for row in attention.data["tones"]] == ["done", "failed"]
    decision = decide(attention)
    assert decision.delivery is Delivery.NOW and decision.ping
    assert watch.fired and not bus.is_subscribed(watch._on_event)


def test_a_tone_that_ends_before_its_id_is_known_is_not_missed():
    bus = ev.EventBus()
    watch, seen = _watch(bus)
    bus.publish(_ended(ev.TASK_DONE, "t-1"))  # a quick helper, before start() returned

    watch.expect({"a": "t-1"}, [ToneSpec("a", "friendly tone")])

    assert len(_attention(seen)) == 1


def test_nothing_to_pick_means_no_ping():
    bus = ev.EventBus()
    watch, seen = _watch(bus)
    watch.expect({"a": "t-1", "b": "t-2"}, [ToneSpec("a", "x"), ToneSpec("b", "y")])
    bus.publish(_ended(ev.TASK_FAILED, "t-1"))
    bus.publish(_ended(ev.TASK_INTERRUPTED, "t-2"))

    assert _attention(seen) == [] and watch.fired
    assert not bus.is_subscribed(watch._on_event)


def test_a_silenced_round_is_tracked_but_pings_nobody():
    bus = ev.EventBus()
    watch, seen = _watch(bus)
    watch.expect({"a": "t-1", "b": "t-2"}, [ToneSpec("a", "x"), ToneSpec("b", "y")])
    bus.publish(_ended(ev.TASK_DONE, "t-1"))

    watch.silence()  # the person picked a already

    assert watch.tone_ids == ["a", "b"] and watch.pending() == {"b": "t-2"}
    bus.publish(_ended(ev.TASK_DONE, "t-2"))
    assert _attention(seen) == [] and watch.fired
    assert not bus.is_subscribed(watch._on_event)


def test_a_watch_with_nothing_started_stops_listening():
    bus = ev.EventBus()
    watch, _ = _watch(bus)
    watch.expect({}, [])
    assert not bus.is_subscribed(watch._on_event)


# -- snapshot branches --------------------------------------------------------------------------
