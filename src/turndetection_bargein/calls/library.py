"""The calls the app knows about: the built-in callers, and yours.

Yours live in the `data` folder, one folder per call, and never leave this computer:

    data/calls/<id>/recording.wav    both sides: the caller left, the agent right
                    program.npz      the call taken apart, ready to be made again (a call plan)
                    timeline.json    the call as it was, ready to be drawn
                    call.json        its name, where it came from, how it was read
"""

import json
import os
import re
import shutil
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import numpy as np

from turndetection_bargein.audio import mulaw_decode, mulaw_encode, read_audio, write_wav
from turndetection_bargein.calls.call_plan import CallerLine, CallPlan
from turndetection_bargein.calls.caller_script import CALLERS_FOLDER, load_caller
from turndetection_bargein.calls.importer import THEIR_WAIT_MS, two_sides, understand
from turndetection_bargein.replays import timeline
from turndetection_bargein.replays.replay import Replay
from turndetection_bargein.turn_taking.playback import SpeechPiece


def data_folder() -> Path:
    return Path(os.environ.get("TURNDETECTION_DATA", "data"))


def calls_folder() -> Path:
    return data_folder() / "calls"


@dataclass(frozen=True)
class SavedCall:
    """A real call: what's in call.json."""

    id: str
    name: str
    added: str
    source: str = "recording"  # or "live", for calls our own agent took
    # A recording from somewhere else: how its reply gap splits into waiting and thinking.
    their_wait_ms: float = THEIR_WAIT_MS
    think_ms: float | None = None
    words: bool = False  # written down by the local speech-to-text, which knows only English
    # A live call: the settings it was made with, and whether running it again from its log
    # gave the very same call.
    settings: dict | None = None
    exact: bool | None = None


# ------------------------------------------------------------------ looking things up


def built_in_ids() -> list[str]:
    return [path.stem for path in sorted(CALLERS_FOLDER.glob("*.yaml"))]


def saved_calls() -> list[SavedCall]:
    """Your calls, the latest first."""
    found = [_read_details(path.parent) for path in calls_folder().glob("*/call.json")]
    return sorted(found, key=lambda call: (call.added, call.id), reverse=True)


def details(id: str) -> SavedCall:
    return _read_details(_call_folder(id))


def load_call(id: str) -> CallPlan:
    """Any call, built-in or yours, ready to be replayed."""
    if id in built_in_ids():
        return _load_built_in(id)
    path = _call_folder(id) / "program.npz"
    return _load_saved(path, path.stat().st_mtime_ns, details(id).name)


def original_timeline(id: str) -> dict:
    """One of your calls as it really was, for drawing."""
    return json.loads((_call_folder(id) / "timeline.json").read_text("utf-8"))


def recording_path(id: str) -> Path:
    return _call_folder(id) / "recording.wav"


def _call_folder(id: str) -> Path:
    folder = calls_folder() / id
    if not re.fullmatch(r"[\w-]+", id) or not (folder / "call.json").exists():
        raise KeyError(f"There's no call named {id}")
    return folder


def _read_details(folder: Path) -> SavedCall:
    return SavedCall(**json.loads((folder / "call.json").read_text("utf-8")))


@lru_cache(maxsize=64)
def _load_built_in(id: str) -> CallPlan:
    return load_caller(CALLERS_FOLDER / f"{id}.yaml")


@lru_cache(maxsize=64)
def _load_saved(path: Path, changed: int, name: str) -> CallPlan:
    # `changed` is there so that a call that was read again is loaded again.
    return replace(load_plan(path), id=path.parent.name, name=name)


# ------------------------------------------------------------------ keeping calls


def add_recording(
    path: str | Path,
    name: str = "",
    *,
    agent_channel: int | None = None,
    their_wait_ms: float = THEIR_WAIT_MS,
    think_ms: float | None = None,
    transcriber=None,
) -> SavedCall:
    """Take in a recording from Vapi, Twilio or anywhere else."""
    caller, agent = two_sides(path, agent_channel)
    call = _new(
        name or Path(path).stem,
        their_wait_ms=their_wait_ms,
        think_ms=think_ms,
        words=transcriber is not None,
    )
    _keep_recording(call, caller, agent, transcriber)
    return call


def add_live_call(name: str, call: Replay, exact: bool) -> SavedCall:
    """Keep a call our own agent took. Nothing about it has to be guessed."""
    saved = _new(name, source="live", settings=call.settings.as_dict(), exact=exact, words=True)
    _write(saved, call.caller, call.agent, call.plan, timeline.of_replay(call))
    return saved


def update_call(id: str, *, swap: bool = False, transcriber=None, **changes) -> SavedCall:
    """Rename a call, or read its recording differently. `swap` exchanges the two sides."""
    call = replace(details(id), **changes)
    if call.source == "live" or not (swap or changes.keys() - {"name"}):
        _write_details(call)
        return call
    caller, agent = read_audio(recording_path(id))
    _keep_recording(call, *((agent, caller) if swap else (caller, agent)), transcriber)
    return call


def remove_call(id: str) -> None:
    shutil.rmtree(_call_folder(id))


def _new(name: str, **details) -> SavedCall:
    now = datetime.now()
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:40].strip("-") or "call"
    id = f"{now:%Y%m%d-%H%M%S}-{slug}"
    while (calls_folder() / id).exists():
        id += "-2"
    return SavedCall(id=id, name=name, added=now.isoformat(timespec="seconds"), **details)


def _keep_recording(call: SavedCall, caller: np.ndarray, agent: np.ndarray, transcriber) -> None:
    # Everything that can go wrong with a bad recording goes wrong here, before it's stored.
    found = understand(
        caller,
        agent,
        name=call.name,
        their_wait_ms=call.their_wait_ms,
        think_ms=call.think_ms,
        transcriber=transcriber if call.words else None,
    )
    drawn = timeline.of_recording(caller, agent, found.said, found.replies)
    _write(call, caller, agent, found.plan, drawn)


def _write(
    call: SavedCall, caller: np.ndarray, agent: np.ndarray, plan: CallPlan, drawn: dict
) -> None:
    folder = calls_folder() / call.id
    write_wav(folder / "recording.wav", caller, agent)
    save_plan(folder / "program.npz", plan)
    text = json.dumps(drawn, ensure_ascii=False)
    (folder / "timeline.json").write_text(text, encoding="utf-8")
    _write_details(call)


def _write_details(call: SavedCall) -> None:
    text = json.dumps(asdict(call), indent=2, ensure_ascii=False)
    (calls_folder() / call.id / "call.json").write_text(text, encoding="utf-8")


# ------------------------------------------------------------------ a call plan as a file


def save_plan(path: Path, plan: CallPlan) -> None:
    clips: dict[str, np.ndarray] = {}

    def keep(key: str, audio: np.ndarray) -> None:
        clips[key] = np.frombuffer(mulaw_encode(audio), np.uint8)

    def keep_reply(key: str, reply: tuple[SpeechPiece, ...]) -> list[str]:
        for index, piece in enumerate(reply):
            keep(f"{key}.{index}", piece.audio)
        return [piece.text for piece in reply]

    about = {
        "name": plan.name,
        "source": plan.source,
        "think_ms": plan.think_ms,
        "piece_ms": plan.piece_ms,
        "opening": keep_reply("opening", plan.opening),
        "lines": [],
    }
    for number, line in enumerate(plan.lines):
        keep(f"{number}", line.audio)
        said = {key: value for key, value in vars(line).items() if key not in ("audio", "reply")}
        about["lines"].append({**said, "reply": keep_reply(f"{number}.reply", line.reply)})
    if plan.room is not None:
        keep("room", plan.room)
    np.savez_compressed(path, about=np.array(json.dumps(about)), **clips)


def load_plan(path: Path) -> CallPlan:
    with np.load(path) as stored:
        about = json.loads(str(stored["about"]))
        clips = {key: mulaw_decode(stored[key].tobytes()) for key in stored if key != "about"}

    def reply(key: str, texts: list[str]) -> tuple[SpeechPiece, ...]:
        return tuple(SpeechPiece(clips[f"{key}.{index}"], text) for index, text in enumerate(texts))

    lines = [
        CallerLine(clips[f"{number}"], **{**line, "reply": reply(f"{number}.reply", line["reply"])})
        for number, line in enumerate(about.pop("lines"))
    ]
    opening = reply("opening", about.pop("opening"))
    return CallPlan(lines=lines, opening=opening, room=clips.get("room"), **about)
