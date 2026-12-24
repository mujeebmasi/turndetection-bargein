"""Callers written by hand: a script in YAML, and next to it the audio recorded from it.

    lines:
      - say: "It's, um, [700] four eight one."   # [700]: stops there for 700 ms
        delay: 600                               # after the agent finishes
        reply: ["Thank you.", "It's on its way."]
      - murmur: "Mm-hmm."                        # expects the agent to carry on
        after: 1200                              # into the agent's reply
      - interrupt: "No, the other one!"          # expects it to stop
        after: 900
        reply: ["Sorry, which one?"]
      - noise: cough                             # or: door
        after: 1500

A `delay` below zero starts before the agent has finished. `record_caller.py` records the audio.
"""

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from turndetection_bargein import how_to
from turndetection_bargein.audio import mulaw_decode
from turndetection_bargein.calls.call_plan import CallerLine, CallPlan
from turndetection_bargein.turn_taking.playback import SpeechPiece

CALLERS_FOLDER = Path(__file__).parent / "callers"
NOISES = ("cough", "door")
_KINDS = {"say": "turn", "interrupt": "interruption", "murmur": "backchannel", "noise": "noise"}


class ScriptError(ValueError):
    """The script can't be used. The message says where and why."""


@dataclass(frozen=True)
class ScriptLine:
    kind: str
    text: str
    pauses: tuple[tuple[int, int], ...] = ()  # (after how many words, milliseconds)
    delay_ms: float = 500
    reply: tuple[str, ...] = ()


@dataclass(frozen=True)
class Script:
    id: str
    name: str
    lines: tuple[ScriptLine, ...]
    about: str = ""
    voice: str = "am_michael"
    speed: float = 1.0
    agent_voice: str = "af_bella"
    opening: tuple[str, ...] = ()
    think_ms: float = 600  # a well-built agent: 150 to transcribe, 300 to think, 150 to speak
    extra: dict = field(default_factory=dict)


def read_script(path: str | Path) -> Script:
    path = Path(path)
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise ScriptError(f"{path.name} isn't valid YAML: {error}") from None
    if not isinstance(data, dict) or not data.get("lines"):
        raise ScriptError(f"{path.name} needs a list of lines")
    lines = tuple(_read_line(path, number, line) for number, line in enumerate(data["lines"], 1))
    known = {"name", "about", "voice", "speed", "agent_voice", "think_ms"}
    unknown = data.keys() - known - {"lines", "opening"}
    if unknown:
        raise ScriptError(f"{path.name}: there's no such setting as {', '.join(sorted(unknown))}")
    settings = {key: data[key] for key in known & data.keys()}
    settings.setdefault("name", path.stem.replace("-", " ").capitalize())
    settings["about"] = " ".join(str(settings.get("about", "")).split())
    return Script(id=path.stem, lines=lines, opening=_texts(data.get("opening")), **settings)


def _read_line(path: Path, number: int, data: object) -> ScriptLine:
    where = f"{path.name}, line {number}"
    kinds = [key for key in _KINDS if isinstance(data, dict) and key in data]
    if len(kinds) != 1:
        raise ScriptError(f"{where}: each line needs one of {', '.join(_KINDS)}")
    said, kind = str(data[kinds[0]]), _KINDS[kinds[0]]
    unknown = data.keys() - {kinds[0], "delay", "after", "reply"}
    if unknown:
        raise ScriptError(f"{where}: there's no such setting as {', '.join(sorted(unknown))}")
    if kind == "noise" and said not in NOISES:
        raise ScriptError(f"{where}: the noises are {' and '.join(NOISES)}")
    if kind == "turn" and "after" in data:
        raise ScriptError(f"{where}: a `say` line waits its turn, so it takes `delay`")
    if kind != "turn" and "after" not in data:
        raise ScriptError(f"{where}: say how far into the reply it comes, with `after`")
    reply = _texts(data.get("reply"))
    if bool(reply) != (kind in ("turn", "interruption")):
        needs = "needs a reply" if not reply else "can't have a reply"
        raise ScriptError(f"{where}: a `{kinds[0]}` line {needs}")
    text, pauses = _read_pauses(said)
    delay = data.get("delay", 500) if kind == "turn" else data["after"]
    return ScriptLine(kind, text, pauses, float(delay), reply)


def _texts(value: object) -> tuple[str, ...]:
    if value is None:
        return ()
    return tuple(map(str, value)) if isinstance(value, list) else (str(value),)


def _read_pauses(said: str) -> tuple[str, tuple[tuple[int, int], ...]]:
    words: list[str] = []
    pauses = []
    for part in said.split():
        mark = re.fullmatch(r"\[(\d+)\]", part)
        if mark:
            pauses.append((len(words), int(mark[1])))
        else:
            words.append(part)
    return " ".join(words), tuple(pauses)


# ------------------------------------------------------------------ script + audio = call plan


def audio_path(script_path: str | Path) -> Path:
    return Path(script_path).with_suffix(".npz")


def load_caller(path: str | Path) -> CallPlan:
    """A caller, ready to be replayed."""
    script = read_script(path)
    if not audio_path(path).exists():
        raise ScriptError(f"{script.id} has no audio yet. Run: {how_to(f'record {path}')}")
    with np.load(audio_path(path)) as stored:
        heard = {name: str(stored[name]) for name in stored.files if name.endswith(".heard")}
        clips = {
            name: mulaw_decode(stored[name].tobytes()) for name in stored.files if name not in heard
        }

    def reply(name: str, texts: tuple[str, ...]) -> tuple[SpeechPiece, ...]:
        return tuple(SpeechPiece(clips[f"{name}.{n}"], text) for n, text in enumerate(texts))

    try:
        lines = [
            CallerLine(
                audio=clips[f"{number}"],
                kind=line.kind,
                delay_ms=line.delay_ms,
                text="" if line.kind == "noise" else line.text,
                heard_as=heard.get(f"{number}.heard"),
                reply=reply(f"{number}.reply", line.reply),
            )
            for number, line in enumerate(script.lines)
        ]
        opening = reply("opening", script.opening)
    except KeyError as missing:
        raise ScriptError(
            f"{script.id} has changed since it was recorded ({missing} is missing). "
            f"Run: {how_to(f'record {path}')}"
        ) from None
    return CallPlan(
        name=script.name,
        lines=lines,
        opening=opening,
        think_ms=script.think_ms,
        about=script.about,
        id=script.id,
    )


def load_built_in() -> list[CallPlan]:
    return [load_caller(path) for path in sorted(CALLERS_FOLDER.glob("*.yaml"))]
