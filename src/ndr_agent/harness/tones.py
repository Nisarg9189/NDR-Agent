"""Message tone options for a brand: copies of its folder, written in parallel, one picked and merged.

The ops lead picks a tone better than a model does. So a helper writes each option, the options go
side by side, and a person picks.

Each option is a folder, `<brand>/tones/<id>/`: a copy of the brand folder without `tones/` and
`out/`. One helper works there in one direction and writes `tone.json`
(`{id, direction, summary, drafts}`) when it is done. `ToneWatch` hears every option's helper end and
publishes `JOB_ATTENTION` with a ping, so a person picks. `pick` backs the folder up to
`tones/_backup-<ts>/`, then copies the chosen option's files over it, newer wins, so an edit made
while the options ran survives.
"""

from __future__ import annotations

import json
import posixpath
import re
import shlex
import time
import uuid
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ndr_agent.harness import events as ev
from ndr_agent.harness.protocols import HelperRunner, SandboxExec

#: Top-level entries a tone leaves out of its copy, and a pick leaves out of its merge.
EXCLUDED = ("tones", "out")
TONES_DIR = "tones"
TONE_FILE = "tone.json"
#: Where each tone's direction is kept, outside the tone's folder so a pick never merges it.
META_DIR = ".meta"
BACKUP_PREFIX = "_backup-"
#: A tone id: short, one path segment, never `_backup-…` or `.meta`.
TONE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,39}")
#: Terminal task events: how a tone's helper can end.
TASK_ENDS = {
    ev.TASK_DONE: "done",
    ev.TASK_FAILED: "failed",
    ev.TASK_CANCELLED: "cancelled",
    ev.TASK_INTERRUPTED: "interrupted",
}

_PREPARED = "@@prepared@@ "
_TONE = "@@tone@@ "
_META = "@@meta@@"
_JSON = "@@json@@"
_CHANGED = "@@changed@@ "
_BACKUP = "@@backup@@ "

DEFAULT_TEMPLATE = """\
ROLE
You write one tone for the brand folder "{brand}": one tone of voice, shown as a few draft customer
messages, so the ops lead can put the tones side by side and pick one for this brand.

THE JOB
{context}

YOUR DIRECTION (tone {id})
{direction}

WHERE YOU WORK
- {dir}/ is a full copy of the brand folder, made for this tone.
- Other helpers are writing the other tones in the folders beside yours, under {brand_dir}/tones/,
  at the same time, and {brand_dir}/ itself is the brand's current version. So everything you
  change goes in {dir}/.
- If this tone is picked, the files you changed in {dir}/ are copied over the brand folder.
- {dir}/out/ is yours for drafts and stays out of that copy.

DELIVERABLES
1. The message templates, in the brand folder's files under {dir}/.
2. Sample messages for each failure reason, written into {dir}/out/.
3. Last, {tone_json}:
   {{"id": "{id}", "direction": "<the direction, as given>", "summary": "<two or three sentences:
   what this tone does and why it fits>", "drafts": ["<absolute paths, in viewing order>"]}}

Never promise a refund, a discount or free delivery. Use no real customer's name, phone or address.

REPORT
Your final message: the summary, the drafts' paths, and what you would change with more time.
"""

#: What an option's brief says under THE JOB when the lead gives no shared context.
DEFAULT_CONTEXT = (
    "The direction below is the whole ask. The brand folder's own files say who the brand is."
)


class TonesError(RuntimeError):
    """A tone could not be prepared, started, read or merged. The message is safe to show."""

    def __init__(self, message: str, *, started: Mapping[str, str] | None = None) -> None:
        super().__init__(message)
        #: Tones whose helpers did start before the failure (tone id -> task id).
        self.started = dict(started or {})


@dataclass(frozen=True)
class ToneSpec:
    """One tone to make: its id (a folder name) and the creative direction its helper follows."""

    id: str
    direction: str


@dataclass(frozen=True)
class ToneResult:
    """One tone as it stands on disk. `ready` means its helper wrote a readable `tone.json`."""

    id: str
    direction: str
    summary: str
    drafts: list[str]
    dir: str
    ready: bool


@dataclass(frozen=True)
class Picked:
    """A merged tone: the brand files it changed (relative paths) and where the backup is."""

    tone_id: str
    changed: list[str]
    backup: str


def tones_root(brand_dir: str) -> str:
    return posixpath.join(_brand(brand_dir), TONES_DIR)


def tone_dir(brand_dir: str, tone_id: str) -> str:
    return posixpath.join(tones_root(brand_dir), _tone_id(tone_id))


def next_ids(existing: Iterable[str], count: int) -> list[str]:
    """`count` fresh tone ids after the ones on disk: a..z, then a2..z2, and so on.

    Letters read well when a person picks ("b, but warmer"), and a second round continues where the
    first stopped, so every tone in a thread keeps its own letter.
    """
    taken = set(existing)
    found: list[str] = []
    round_ = 1
    while len(found) < count:
        suffix = "" if round_ == 1 else str(round_)
        for letter in "abcdefghijklmnopqrstuvwxyz":
            candidate = f"{letter}{suffix}"
            if candidate not in taken:
                found.append(candidate)
                if len(found) == count:
                    break
        round_ += 1
    return found


def _brand(brand_dir: str) -> str:
    """An absolute, normalized brand path at least two levels deep (never `/` or `/tmp`)."""
    if (
        not brand_dir.startswith("/")
        or posixpath.normpath(brand_dir) != brand_dir
        or len([part for part in brand_dir.split("/") if part]) < 2
        or any(ch in brand_dir for ch in "\x00\n\r")
    ):
        raise TonesError(f"{brand_dir!r} is not a brand folder path.")
    return brand_dir


def _tone_id(tone_id: str) -> str:
    if not TONE_ID.fullmatch(tone_id):
        raise TonesError(
            f"{tone_id!r} is not a tone id: use letters, digits, '-' or '_', starting with a "
            "letter or digit."
        )
    return tone_id


def _tail(output: str, limit: int = 600) -> str:
    text = output.strip()
    return text if len(text) <= limit else "…" + text[-limit:]


def _copy_function(use_rsync: bool | None) -> str:
    """Shell: `copy_tree SRC DEST` makes DEST a fresh copy of SRC without the excluded entries.

    rsync when the sandbox has it (anchored excludes, so a nested `tones/` is still copied); otherwise
    `cp -a` of every other top-level entry into a folder emptied first.
    """
    if use_rsync is None:
        detect = "if command -v rsync >/dev/null 2>&1; then HAVE_RSYNC=1; else HAVE_RSYNC=0; fi"
    else:
        detect = f"HAVE_RSYNC={1 if use_rsync else 0}"
    excludes = " ".join(f"--exclude=/{name}" for name in EXCLUDED)
    names = "|".join(EXCLUDED)
    return f"""{detect}
copy_tree() {{
  if [ "$HAVE_RSYNC" = 1 ]; then
    mkdir -p "$2"
    rsync -a --delete --delete-excluded {excludes} "$1"/ "$2"/
  else
    rm -rf "$2"
    mkdir -p "$2"
    for entry in "$1"/* "$1"/.[!.]* "$1"/..?*; do
      [ -e "$entry" ] || [ -L "$entry" ] || continue
      case "${{entry##*/}}" in {names}) continue ;; esac
      cp -a "$entry" "$2"/
    done
  fi
}}
"""


# The no-rsync merge: every file or link in the tone (not the excluded entries, not tone.json) that
# differs from the brand's copy and is not older than it is copied over, and named.
_MERGE_FALLBACK = """cd "$tone"
find . \\( -path ./tone.json {prunes} \\) -prune -o \\( -type f -o -type l \\) -print |
while IFS= read -r f; do
  rel=${{f#./}}
  dst="$brand/$rel"
  if [ -L "$f" ]; then
    if [ -L "$dst" ] && [ "$(readlink "$f")" = "$(readlink "$dst")" ]; then continue; fi
  elif [ -e "$dst" ] && [ ! -L "$dst" ]; then
    if cmp -s "$f" "$dst"; then continue; fi
    if [ "$dst" -nt "$f" ]; then continue; fi
  fi
  mkdir -p "$(dirname "$dst")"
  rm -f "$dst"
  cp -a "$f" "$dst"
  printf '{changed}%s\\n' "$rel"
done
"""


class _Keep(dict[str, str]):
    """Leaves an unknown `{placeholder}` in a custom template as it is."""

    def __missing__(self, key: str) -> str:
        return "{" + key + "}"


class Tones:
    """Make, read and merge tones in one brand, through a `SandboxExec`.

    `use_rsync` forces the copy method; `None` (the default) uses rsync when the sandbox has it.
    """

    def __init__(
        self,
        sandbox: SandboxExec,
        *,
        use_rsync: bool | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._sandbox = sandbox
        self._use_rsync = use_rsync
        self._clock = clock

    async def _run(self, script: str, *, timeout: int, what: str, ends_with: str = "") -> str:
        """Run a script; a non-zero exit, or an unknown one without the script's last marker,
        is a failure."""
        result = await self._sandbox.execute(script, timeout=timeout)
        output = result.output or ""
        finished = result.exit_code == 0 or (
            result.exit_code is None and (not ends_with or ends_with in output)
        )
        if not finished:
            raise TonesError(f"{what} failed (exit {result.exit_code}): {_tail(output)}")
        return output

    def _prepare_script(
        self, brand_dir: str, tone_ids: Sequence[str], directions: Mapping[str, str]
    ) -> str:
        brand = _brand(brand_dir)
        q = shlex.quote
        lines = [
            "set -eu",
            _copy_function(self._use_rsync),
            f"brand={q(brand)}",
            '[ -d "$brand" ] || { echo "no brand folder at $brand"; exit 3; }',
            f'mkdir -p "$brand/{TONES_DIR}/{META_DIR}"',
        ]
        for tone_id in tone_ids:
            dest = f'"$brand/{TONES_DIR}/{_tone_id(tone_id)}"'
            lines += [
                f'copy_tree "$brand" {dest}',
                f"mkdir -p {dest}/out",
            ]
            if tone_id in directions:
                meta = json.dumps(
                    {"id": tone_id, "direction": directions[tone_id], "at": self._clock()}
                )
                lines.append(
                    f"printf '%s\\n' {q(meta)} > \"$brand/{TONES_DIR}/{META_DIR}/{tone_id}.json\""
                )
            lines.append(f"echo {q(_PREPARED + tone_id)}")
        return "\n".join(lines) + "\n"

    async def prepare(self, brand_dir: str, tone_ids: Sequence[str]) -> list[str]:
        """Copy the brand into `tones/<id>/` for each id (a fresh copy each time) and return the
        folders. One sandbox command for all of them."""
        return await self._prepare(brand_dir, tone_ids, {})

    async def _prepare(
        self, brand_dir: str, tone_ids: Sequence[str], directions: Mapping[str, str]
    ) -> list[str]:
        if not tone_ids or len(set(tone_ids)) != len(tone_ids):
            raise TonesError("Give each tone its own id.")
        script = self._prepare_script(brand_dir, tone_ids, directions)
        await self._run(
            script, timeout=900, what="Preparing the tones", ends_with=_PREPARED + tone_ids[-1]
        )
        return [tone_dir(brand_dir, tone_id) for tone_id in tone_ids]

    def brief_for(
        self,
        spec: ToneSpec,
        brand_dir: str,
        template: str = DEFAULT_TEMPLATE,
        *,
        context: str = "",
    ) -> str:
        """The brief for the helper that makes one tone: its direction, its folder and what it
        leaves there (drafts in `out/`, then `tone.json`)."""
        folder = tone_dir(brand_dir, spec.id)
        values = _Keep(
            id=spec.id,
            direction=spec.direction.strip(),
            dir=folder,
            brand_dir=_brand(brand_dir),
            brand=posixpath.basename(brand_dir),
            tone_json=posixpath.join(folder, TONE_FILE),
            out=posixpath.join(folder, "out"),
            context=context.strip() or DEFAULT_CONTEXT,
        )
        return template.format_map(values)

    async def start(
        self,
        brand_dir: str,
        specs: Sequence[ToneSpec],
        runner: HelperRunner,
        effort: str = "xhigh",
        template: str = DEFAULT_TEMPLATE,
        *,
        context: str = "",
    ) -> dict[str, str]:
        """Prepare every tone, then start one helper per tone, all in one wave. Returns tone id ->
        task id. A helper that cannot start raises `TonesError`, naming those already running."""
        if not specs:
            raise TonesError("Give at least one direction.")
        directions = {spec.id: spec.direction.strip() for spec in specs}
        await self._prepare(brand_dir, [spec.id for spec in specs], directions)
        wave = f"tones {posixpath.basename(brand_dir)}"
        started: dict[str, str] = {}
        for spec in specs:
            brief = self.brief_for(spec, brand_dir, template, context=context)
            label = f"tone {spec.id}: {_short(spec.direction)}"
            try:
                started[spec.id] = await runner.start(brief, effort=effort, label=label, wave=wave)
            except Exception as error:  # reported with what did start
                raise TonesError(
                    f"The helper for tone {spec.id} did not start: {error}", started=started
                ) from error
        return started

    async def collect(self, brand_dir: str) -> list[ToneResult]:
        """Every tone folder in the brand and what its helper left there, sorted by id."""
        root = tones_root(brand_dir)
        script = f"""set -u
cd {shlex.quote(root)} 2>/dev/null || exit 0
for d in */; do
  [ -d "$d" ] || continue
  id=${{d%/}}
  case "$id" in {BACKUP_PREFIX}*) continue ;; esac
  printf '\\n{_TONE}%s\\n' "$id"
  if [ -f "{META_DIR}/$id.json" ]; then printf '{_META}\\n'; cat "{META_DIR}/$id.json"; echo; fi
  if [ -f "$id/{TONE_FILE}" ]; then printf '{_JSON}\\n'; cat "$id/{TONE_FILE}"; echo; fi
done
"""
        output = await self._run(script, timeout=60, what="Reading the tones")
        return _parse_tones(output, root)

    async def pick(self, brand_dir: str, tone_id: str) -> Picked:
        """Merge a tone into the brand: back the brand up to `tones/_backup-<ts>/`, then copy
        the tone's files over it (not `tone.json`, `out/`), skipping any file
        the brand holds a newer version of. Returns the changed files and the backup folder."""
        brand = _brand(brand_dir)
        folder = tone_dir(brand, tone_id)
        stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime(self._clock()))
        backup = posixpath.join(tones_root(brand), f"{BACKUP_PREFIX}{stamp}")
        q = shlex.quote
        skipped = [TONE_FILE, *EXCLUDED]
        excludes = " ".join(f"--exclude=/{name}" for name in skipped)
        prunes = " ".join(f"-o -path ./{name}" for name in EXCLUDED)
        fallback = _MERGE_FALLBACK.format(prunes=prunes, changed=_CHANGED)
        script = f"""set -eu
{_copy_function(self._use_rsync)}
brand={q(brand)}
tone={q(folder)}
backup={q(backup)}
[ -d "$tone" ] || {{ echo "no tone folder at $tone"; exit 3; }}
copy_tree "$brand" "$backup"
if [ "$HAVE_RSYNC" = 1 ]; then
  rsync -a -u --out-format={q(_CHANGED + "%n")} {excludes} "$tone"/ "$brand"/
else
{fallback}fi
echo {q(_BACKUP)}"$backup"
"""
        output = await self._run(
            script, timeout=900, what=f"Merging tone {tone_id}", ends_with=_BACKUP
        )
        changed: list[str] = []
        for line in output.splitlines():
            if line.startswith(_CHANGED):
                name = line[len(_CHANGED) :].strip()
                if name and not name.endswith("/") and name not in changed:
                    changed.append(name)
        return Picked(tone_id=tone_id, changed=changed, backup=backup)


def _short(text: str, limit: int = 48) -> str:
    one_line = " ".join(text.split())
    return one_line if len(one_line) <= limit else one_line[: limit - 1].rstrip() + "…"


def _load(text: str) -> dict[str, Any] | None:
    try:
        value = json.loads(text)
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def _sort_key(tone_id: str) -> tuple[int, str]:
    return (len(tone_id), tone_id)


def _parse_tones(output: str, root: str) -> list[ToneResult]:
    sections: dict[str, dict[str, list[str]]] = {}
    current: list[str] | None = None
    for line in output.splitlines():
        if line.startswith(_TONE):
            tone_id = line[len(_TONE) :].strip()
            sections[tone_id] = {"meta": [], "json": []}
            current = None
        elif line == _META and sections:
            current = sections[next(reversed(sections))]["meta"]
        elif line == _JSON and sections:
            current = sections[next(reversed(sections))]["json"]
        elif current is not None:
            current.append(line)
    results: list[ToneResult] = []
    for tone_id in sorted(sections, key=_sort_key):
        folder = posixpath.join(root, tone_id)
        meta = _load("\n".join(sections[tone_id]["meta"])) or {}
        written = _load("\n".join(sections[tone_id]["json"]))
        drafts: list[str] = []
        summary = ""
        direction = str(meta.get("direction") or "")
        if written is not None:
            summary = str(written.get("summary") or "").strip()
            direction = str(written.get("direction") or direction).strip()
            raw = written.get("drafts")
            for draft in raw if isinstance(raw, list) else []:
                if isinstance(draft, str) and draft.strip():
                    path = draft.strip()
                    drafts.append(path if path.startswith("/") else posixpath.join(folder, path))
        results.append(
            ToneResult(
                id=tone_id,
                direction=direction,
                summary=summary,
                drafts=drafts,
                dir=folder,
                ready=written is not None and bool(summary or drafts),
            )
        )
    return results


# -- hearing the tones end -------------------------------------------------------------------------


class ToneWatch:
    """Hears every tone's helper end, then asks a person to pick.

    Built before the helpers start (a quick one could end first) and told their task ids with
    `expect`; a terminal task event for this thread that lands in between is kept until then. When
    the last one has ended, it publishes `JOB_ATTENTION` with a ping, naming the tones that are
    done and the ones that are not, and stops listening. When no tone is done there is nothing to
    pick, and the lead already heard each failure, so nothing more is published.
    """

    def __init__(self, thread_id: str, brand: str, *, bus: ev.EventBus | None = None) -> None:
        self.thread_id = thread_id
        self.brand = brand
        #: The source of the attention event: this round of tones.
        self.id = f"l-{uuid.uuid4().hex[:6]}"
        self.fired = False
        self._silent = False
        self._bus = bus or ev.BUS
        self._ended: dict[str, ev.Event] = {}
        self._tones: dict[str, ToneSpec] | None = None
        self._tasks: dict[str, str] = {}
        self._unsubscribe: Callable[[], None] | None = self._bus.subscribe(self._on_event)

    @property
    def tone_ids(self) -> list[str]:
        """The tones this round is waiting on or waited on."""
        return list(self._tones or {})

    def silence(self) -> None:
        """Keep tracking the helpers, but ask nobody to pick when they end: someone already did."""
        self._silent = True

    def expect(self, started: Mapping[str, str], specs: Sequence[ToneSpec]) -> None:
        """The tones whose helpers started (tone id -> task id). Fires now if all have ended."""
        by_id = {spec.id: spec for spec in specs}
        self._tasks = {task_id: tone_id for tone_id, task_id in started.items()}
        self._tones = {tone_id: by_id.get(tone_id, ToneSpec(tone_id, "")) for tone_id in started}
        self._ended = {k: v for k, v in self._ended.items() if k in self._tasks}
        if not self._tasks:
            self.close()
            return
        self._check()

    def pending(self) -> dict[str, str]:
        """Tones whose helpers are still running: tone id -> task id."""
        return {
            tone_id: task_id
            for task_id, tone_id in self._tasks.items()
            if task_id not in self._ended
        }

    def close(self) -> None:
        if self._unsubscribe is not None:
            self._unsubscribe()
            self._unsubscribe = None

    def _on_event(self, event: ev.Event) -> None:
        if event.thread_id != self.thread_id or event.kind not in TASK_ENDS:
            return
        if self._tones is not None and event.source not in self._tasks:
            return
        self._ended.setdefault(event.source, event)
        self._check()

    def _check(self) -> None:
        if self._tones is None or self.fired or self.pending():
            return
        self.fired = True
        self.close()
        attention = None if self._silent else self.attention()
        if attention is not None:
            self._bus.publish(attention)

    def attention(self) -> ev.Event | None:
        """The event that asks a person to pick, or None while tones run or when none is done."""
        if self._tones is None or self.pending():
            return None
        rows: list[dict[str, str]] = []
        for task_id, tone_id in self._tasks.items():
            status = TASK_ENDS.get(self._ended[task_id].kind, "ended")
            spec = self._tones[tone_id]
            rows.append(
                {"id": tone_id, "direction": spec.direction, "task_id": task_id, "status": status}
            )
        rows.sort(key=lambda row: _sort_key(row["id"]))
        done = [row for row in rows if row["status"] == "done"]
        if not done:
            return None
        shown = ", ".join(f"{row['id']} ({_short(row['direction'])})" for row in done)
        text = f"The tones for {self.brand} are ready to compare: {shown}."
        missing = [row for row in rows if row["status"] != "done"]
        if missing:
            names = ", ".join(f"{row['id']} ({row['status']})" for row in missing)
            text += f" Not finished: {names}."
        text += " Pick the one to build on."
        return ev.Event(
            ev.JOB_ATTENTION,
            self.thread_id,
            self.id,
            label=f"tones for {self.brand}",
            text=text,
            data={"ping": True, "brand": self.brand, "tones": rows},
        )
