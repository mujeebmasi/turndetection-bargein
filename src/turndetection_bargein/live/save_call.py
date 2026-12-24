"""Saves a live call, so that it can be replayed with other settings.

A recording from somewhere else has to be puzzled out (`calls/importer.py`). Here nothing is
guessed. The engine's own log says which words were whose turn, how long each reply took to
prepare, and what the agent would have gone on to say if it hadn't been interrupted.
"""

import numpy as np

from turndetection_bargein.audio import FRAME, FRAME_MS, ms_to_samples
from turndetection_bargein.calls import library
from turndetection_bargein.calls.call_plan import CallerLine, CallPlan
from turndetection_bargein.live.call_log import CallLog
from turndetection_bargein.live.live_call import LiveCall
from turndetection_bargein.replays.replay import Replay
from turndetection_bargein.replays.simulated_caller import SpokenLine
from turndetection_bargein.turn_taking.engine import Engine
from turndetection_bargein.turn_taking.messages import Event, ReplyPart, SoundText
from turndetection_bargein.turn_taking.models import SpeechDetector
from turndetection_bargein.turn_taking.playback import SpeechPiece
from turndetection_bargein.turn_taking.speech_tracker import Sound, SpeechTracker

_LEAD_MS, _TAIL_MS = 120, 80  # kept around each turn, so no word loses its edges
USUAL_THINK_MS = 600


def save_call(call: LiveCall, name: str) -> library.SavedCall | None:
    """Save a finished call. None if nothing was said in it."""
    was = as_replay(call.call_log, call.engine, call.caller_ear.heard(), name)
    if not was.plan.lines:
        return None
    return library.add_live_call(name, was, exact=call.repeats_exactly())


def as_replay(call_log: CallLog, engine: Engine, heard: np.ndarray, name: str) -> Replay:
    """The call as it was, in the same form as a replay of it."""
    log = _Log(call_log, engine)
    spoken = sorted([*_turns(log), *_murmurs(log)], key=lambda said: said.start_ms)
    for index, said in enumerate(spoken):
        said.index = index
    thinking = [said.line.think_ms for said in spoken if said.line.think_ms]
    opening = next(
        (reply_id for reply_id, start in log.started.items() if start.why == "opening"), 0
    )
    plan = CallPlan(
        name=name,
        lines=[said.line for said in spoken],
        opening=tuple(log.pieces.get(opening, ())),
        think_ms=round(float(np.median(thinking))) if thinking else USUAL_THINK_MS,
        source="live",
    )
    return Replay(plan, call_log.settings, log.caller, heard, spoken, engine.events, engine.history)


class _Start:
    def __init__(self, event: Event) -> None:
        self.at_ms, self.why = event.at_ms, event.detail["why"]


class _Log:
    """What the engine was told and what it did, easy to look things up in."""

    def __init__(self, call_log: CallLog, engine: Engine) -> None:
        self.call_log, self.engine = call_log, engine
        silence = np.zeros(0, dtype=np.int16)
        self.caller = np.concatenate(call_log.frames) if call_log.frames else silence
        # By the number of the request each reply was made for:
        self.pieces: dict[int, list[SpeechPiece]] = {}
        self.arrived_ms: dict[int, float] = {}
        for frame, message in call_log.messages:
            if isinstance(message, ReplyPart) and message.piece is not None:
                self.pieces.setdefault(message.reply_id, []).append(message.piece)
                self.arrived_ms.setdefault(message.reply_id, frame * FRAME_MS)
        self.asked = {event.detail["reply_id"]: event for event in self.named("thinking")}
        self.started = {
            event.detail["reply_id"]: _Start(event) for event in self.named("agent_started")
        }
        self.finished_ms = [event.at_ms for event in self.named("agent_finished")]
        # The words of each short sound that were asked for.
        self.words = {m.sound: m.text for _, m in call_log.messages if isinstance(m, SoundText)}

    def named(self, what: str) -> list[Event]:
        return [event for event in self.engine.events if event.what == what]

    def answer_to(self, turn: int) -> int | None:
        """The request whose reply the caller heard. After a cut-in, that's the last one."""
        asks = [
            reply_id for reply_id in self.started if self.asked[reply_id].detail["turn"] == turn
        ]
        return asks[-1] if asks else None

    def clip(self, start_ms: float, end_ms: float) -> tuple[np.ndarray, float, float]:
        """The caller's audio with a little around it, and when that starts and ends."""
        first = max(0, int((start_ms - _LEAD_MS) // FRAME_MS)) * FRAME
        clip = self.caller[first : ms_to_samples(end_ms + _TAIL_MS)]
        clip = np.pad(clip, (0, -len(clip) % FRAME))
        start = first / FRAME * FRAME_MS
        return clip, start, start + len(clip) / FRAME * FRAME_MS


def _turns(log: _Log) -> list[SpokenLine]:
    ended = {event.detail["turn"]: event.detail for event in log.named("turn_ended")}
    words = {said.at_ms: said.text for said in log.engine.history if said.who == "caller"}
    found = []
    for event in log.named("turn_started"):
        number, start_ms = event.detail["turn"], float(event.detail["start_ms"])
        reply_id = log.answer_to(number)
        if number not in ended or reply_id is None:
            continue  # the call ended first, or there was nothing to answer
        clip, start, end = log.clip(start_ms, float(ended[number]["spoke_until_ms"]))
        cut = [i.detail["reply_id"] for i in log.named("interrupted") if i.at_ms == event.at_ms]
        if cut:
            since = log.started[cut[0]].at_ms
        else:
            since = max((at for at in log.finished_ms if at <= event.at_ms), default=0.0)
        arrived = log.arrived_ms.get(reply_id)
        line = CallerLine(
            clip,
            "interruption" if cut else "turn",
            delay_ms=max(start - since, -2000),
            text=words.get(start_ms, ""),
            reply=tuple(log.pieces.get(reply_id, ())),
            think_ms=None if arrived is None else arrived - log.asked[reply_id].at_ms,
        )
        found.append(SpokenLine(line, 0, start, end))
    return found


def _murmurs(log: _Log) -> list[SpokenLine]:
    """Short sounds over the agent that it carried on after."""
    over = {event.detail["sound"] for event in log.named("caller_over_agent")}
    ended = {
        event.detail["turn"]: event.detail["spoke_until_ms"] for event in log.named("turn_ended")
    }
    turns = [
        (event.detail["start_ms"], ended.get(event.detail["turn"], np.inf))
        for event in log.named("turn_started")
    ]
    found = []
    for sound in _sounds(log.call_log):
        started = [start.at_ms for start in log.started.values() if start.at_ms <= sound.start_ms]
        if sound.number not in over or not started:
            continue
        if any(start < sound.end_ms and sound.start_ms < end for start, end in turns):
            continue  # it turned out to be part of a turn
        text = log.words.get(sound.number)
        clip, start, end = log.clip(sound.start_ms, sound.end_ms)
        kind = "backchannel" if text else "noise"
        delay = max(0.0, start - max(started))
        line = CallerLine(clip, kind, delay, text or "", heard_as=text)
        found.append(SpokenLine(line, 0, start, end))
    return found


def _sounds(call_log: CallLog) -> list[Sound]:
    """Every sound the caller made, numbered the way the engine numbered them."""
    tracker = SpeechTracker(SpeechDetector(), call_log.settings.speech_score)
    return [sound for frame in call_log.frames if (sound := tracker.push(frame))]
