"""Turns a call into something the page can draw: who spoke when, and what went wrong where.

The page gets this as JSON. The numbers and the marks come from the same place, so whatever
was counted can also be seen, and heard.
"""

from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass

import numpy as np

from turndetection_bargein.audio import FRAME, FRAME_MS
from turndetection_bargein.calls.measure import Measured, measure
from turndetection_bargein.replays.replay import Replay
from turndetection_bargein.turn_taking.messages import Event

PEAK_MS = 40  # one bar of the waveform


@dataclass(frozen=True)
class Block:
    start_ms: float
    end_ms: float
    text: str = ""
    # The caller: "turn", "interruption", "backchannel", "noise", or "again" when nobody
    # answered. The agent: "reply", "stopped" (interrupted), or "cut-in" (spoke too soon).
    kind: str = "reply"
    line: int = -1  # which of the plan's lines the caller is saying


@dataclass(frozen=True)
class Mark:
    kind: str
    at_ms: float
    text: str
    ms: float = 0.0  # how long it took up to then, if that means anything


def of_replay(result: Replay) -> dict:
    score = result.score
    numbers = {
        "cut_offs": score.cut_offs,
        "turns": score.turns,
        "gap_ms": _mean(score.gaps_ms),
        "false_stops": score.false_stops,
        "murmurs": score.backchannels,
        "stop_ms": _mean(score.stops_ms),
        "missed": score.missed,
        "repeats": score.repeats,
    }
    return _timeline(
        result.caller, result.agent, caller_blocks(result), agent_blocks(result),
        _marks(result), numbers,
    )  # fmt: skip


def of_recording(
    caller: np.ndarray, agent: np.ndarray, said: Sequence[Block], replies: Sequence[Block]
) -> dict:
    """A recording from somewhere else: its numbers are measured from the sound alone."""
    found = measure(caller, agent)
    numbers = {
        "cut_offs": found.cut_turns,
        "turns": found.turns,
        "gap_ms": _mean([gap.ms for gap in found.gaps]),
        "false_stops": len(found.false_stops),
        "murmurs": len(found.murmurs) + len(found.false_stops),
        "stop_ms": _mean([stop.ms for stop in found.stops]),
        "missed": len(found.ignored),
        "repeats": 0,
    }
    return _timeline(caller, agent, said, replies, _measured_marks(found), numbers)


def _timeline(
    caller: np.ndarray, agent: np.ndarray, said: Iterable[Block], replies: Iterable[Block],
    marks: Iterable[Mark], numbers: dict,
) -> dict:  # fmt: skip
    return {
        "length_ms": max(len(caller), len(agent)) / FRAME * FRAME_MS,
        "caller": [asdict(block) for block in said],
        "agent": [asdict(block) for block in replies],
        "marks": [asdict(mark) for mark in sorted(marks, key=lambda mark: mark.at_ms)],
        "peaks": {"caller": peaks(caller), "agent": peaks(agent)},
        "score": numbers,
    }


def peaks(pcm: np.ndarray) -> list[int]:
    """The loudest sample in every 40 ms, on a scale of 0 to 100."""
    size = FRAME * PEAK_MS // FRAME_MS
    padded = np.pad(pcm, (0, -len(pcm) % size)).reshape(-1, size).astype(np.int32)
    return (np.abs(padded).max(axis=1) * 100 // 32768).tolist()


def _mean(values: Sequence[float]) -> float | None:
    return float(np.mean(values)) if len(values) else None


# ------------------------------------------------------------------ who spoke when


def caller_blocks(result: Replay) -> list[Block]:
    return [
        Block(
            said.start_ms,
            said.end_ms,
            said.line.text,
            "again" if said.again else said.line.kind,
            said.index,
        )  # fmt: skip
        for said in result.spoken
    ]


def agent_blocks(result: Replay) -> list[Block]:
    """One block per reply, with the words of it that the caller really heard."""
    delay = result.line.delay_ms
    blocks: list[Block] = []
    started = held = None
    said = iter([said.text for said in result.history if said.who == "agent"])
    for event in result.events:
        at = event.at_ms + delay
        if event.what == "agent_started":
            started, held = at, None
        elif event.what == "agent_held":
            held = at
        elif event.what == "agent_resumed":
            held = None
        elif started is None:
            continue
        elif event.what == "agent_finished":
            blocks.append(Block(started, at, next(said, "")))
            started = None
        elif event.what == "interrupted":
            blocks.append(Block(started, held or at, next(said, ""), "stopped"))
            started = None
        elif event.what == "cut_in":  # wiped from the history: the caller wasn't done
            blocks.append(Block(started, held or at, str(event.detail["heard"]), "cut-in"))
            started = None
    if started is not None:  # the call ended in the middle of it
        blocks.append(Block(started, result.length_ms))
    return blocks


_NOTES = {
    "cut-in": "<- cuts in",
    "stopped": "<- interrupted",
    "interruption": "<- interrupts",
    "again": "<- asks again",
}


def transcript(result: Replay) -> str:
    """The conversation as text, with when each line began and how long each answer took."""
    said = [(block, "caller") for block in caller_blocks(result)]
    said += [(block, "agent") for block in agent_blocks(result)]
    gaps = dict(result.score.answers)
    lines = []
    for block, who in sorted(said, key=lambda item: item[0].start_ms):
        text = block.text or {"noise": "(a noise)", "cut-in": "..."}.get(block.kind, "")
        gap = gaps.get(block.start_ms)
        after = f"  (after {gap:.0f} ms)" if gap is not None else ""
        note = f"  {_NOTES[block.kind]}" if block.kind in _NOTES else ""
        lines.append(f"{block.start_ms / 1000:6.1f}  {who:6}  {text}{after}{note}")
    return "\n".join(lines)


# ------------------------------------------------------------------ moments


def _marks(result: Replay) -> list[Mark]:
    delay = result.line.delay_ms
    marks = [
        Mark("asked-again", said.start_ms, "Nobody answered, so they ask again")
        for said in result.spoken
        if said.again
    ]
    marks += [
        Mark("cut-off", at, "The agent starts before the caller has finished")
        for at in result.score.cut_offs_at
    ]
    for event in result.events:
        at = event.at_ms + delay
        if event.what == "interrupted":
            marks.append(_stop_mark(result, event, at))
        elif event.what == "agent_held":
            marks.append(Mark("paused", at, "The agent goes quiet, to listen"))
        elif event.what == "agent_resumed":
            marks.append(Mark("carried-on", at, "Only a murmur, so the agent carries on"))
    marks += [
        Mark("answered", at, f"Answered after {gap / 1000:.1f} s", gap)
        for at, gap in result.score.answers
    ]
    return marks


def _stop_mark(result: Replay, event: Event, at: float) -> Mark:
    for said in result.spoken:
        if not said.line.wants_reply and said.start_ms < at < said.end_ms + 1500:
            return Mark("false-stop", at, "The agent gives up because of a short sound")
    return Mark("stopped", at, "The agent stops for the caller")


def _measured_marks(found: Measured) -> list[Mark]:
    marks = [
        Mark("cut-off", moment.at_ms, "The agent starts before the caller has finished")
        for moment in found.cut_offs
    ]
    for moment in found.stops:
        text = f"The agent stops after {moment.ms / 1000:.1f} s"
        marks.append(Mark("stopped", moment.at_ms, text, moment.ms))
    for moment in found.ignored:
        marks.append(Mark("ignored", moment.at_ms, "The agent talks over the caller"))
    for moment in found.false_stops:
        text = "The agent gives up because of a short sound"
        marks.append(Mark("false-stop", moment.at_ms, text))
    for moment in found.gaps:
        text = f"Answered after {moment.ms / 1000:.1f} s"
        marks.append(Mark("answered", moment.at_ms, text, moment.ms))
    answered = {moment.at_ms for moment in found.gaps}
    for moment in found.dead_air:
        end = moment.at_ms + moment.ms
        if end not in answered:  # that one is there already, as the gap before a reply
            text = f"{moment.ms / 1000:.1f} s of silence"
            marks.append(Mark("dead-air", end, text, moment.ms))
    return marks
