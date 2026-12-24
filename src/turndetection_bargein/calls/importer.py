"""Turns the recording of a real call into a plan that can be replayed.

The recording needs one channel per side: Vapi's stereo recording, or Twilio's dual-channel
one. From when each side was talking, this works out the caller's turns with their pauses,
what was an interruption and what was only "mm-hm", and which part of the agent's audio
answers what.

Two things can't be recovered: the words the agent would have said if it hadn't been
interrupted, and how much of its delay was waiting and how much was thinking. The second is
asked for, or read from Vapi's file for the call, which has it.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from turndetection_bargein.audio import FRAME, RATE, ms_to_samples, read_audio, rms
from turndetection_bargein.calls.call_plan import CallerLine, CallPlan
from turndetection_bargein.calls.measure import (
    BREATH_MS,
    MURMUR_MS,
    Span,
    replies,
    voices,
    without_echo,
)
from turndetection_bargein.replays.timeline import Block
from turndetection_bargein.turn_taking.engine import EARLY_ANSWER_MS, JUST_STARTED_MS
from turndetection_bargein.turn_taking.playback import SpeechPiece

THEIR_WAIT_MS = 500  # what most platforms wait before answering, unless told otherwise
_LEAD_MS, _TAIL_MS = 120, 80  # kept around each turn, so no word loses its edges


class ImportProblem(ValueError):
    """This recording can't be used. The message says why, and what to do about it."""


@dataclass
class _Turn:
    kind: str
    start_ms: float
    end_ms: float
    delay_ms: float
    replies: list[Span] = field(default_factory=list)


@dataclass(frozen=True)
class Understood:
    """A recording, made sense of: the plan to replay, and who spoke when."""

    plan: CallPlan
    said: tuple[Block, ...]
    replies: tuple[Block, ...]


def two_sides(path: str | Path, agent_channel: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The caller's channel and the agent's."""
    channels = read_audio(path)
    if len(channels) != 2:
        raise ImportProblem(
            f"This recording has {len(channels)} channel. It needs the caller and the agent "
            "on separate ones: the stereo recording on Vapi, or a dual-channel one on Twilio."
        )
    if len(channels[0]) < RATE:
        raise ImportProblem("This recording is shorter than a second.")
    agent = guess_agent(channels) if agent_channel is None else agent_channel
    return channels[1 - agent], channels[agent]


def guess_agent(channels: list[np.ndarray]) -> int:
    """Which channel is the agent? The right one, on both Vapi and Twilio.

    Unless the left one is perfectly silent between words, as a made-up voice is, and the
    right one has a room around it, as a person does.
    """

    def noise_floor(pcm: np.ndarray) -> float:
        whole = pcm[: len(pcm) // FRAME * FRAME].reshape(-1, FRAME).astype(np.float64)
        return float(np.percentile(np.sqrt((whole**2).mean(axis=1)), 20))

    left, right = (noise_floor(channel) for channel in channels)
    return 0 if left < 2 and right > 5 else 1


def vapi_think_ms(call: dict | str) -> float | None:
    """How long Vapi's model and voice took, from its JSON for the call."""
    if isinstance(call, str):
        try:
            call = json.loads(call)
        except json.JSONDecodeError:
            raise ImportProblem("The call details aren't valid JSON.") from None
    if not isinstance(call, dict):
        raise ImportProblem("The call details should be the JSON of one call.")
    metrics = (call.get("artifact") or {}).get("performanceMetrics") or {}
    took = [
        turn["modelLatency"] + turn["voiceLatency"]
        for turn in metrics.get("turnLatencies", [])
        if turn.get("modelLatency") and turn.get("voiceLatency")
    ]
    return float(np.median(took)) if took else None


def understand(
    caller: np.ndarray,
    agent: np.ndarray,
    *,
    name: str,
    id: str = "",
    their_wait_ms: float = THEIR_WAIT_MS,
    think_ms: float | None = None,
    transcriber=None,
    detector=None,
) -> Understood:
    """`transcriber` adds the words, if there is one."""
    agent_spans = voices(agent, detector() if detector else None)
    caller_spans = voices(caller, detector() if detector else None)
    caller_spans = without_echo(caller, caller_spans, agent_spans)
    if not caller_spans:
        raise ImportProblem("There's no voice on the caller's channel. Are the channels swapped?")
    if not agent_spans:
        raise ImportProblem("There's no voice on the agent's channel. Are the channels swapped?")
    said = replies(agent_spans, caller_spans)
    cut_short = {reply for reply in said if _stops_dead(agent, reply)}
    opening, turns = _turns(caller_spans, said, cut_short)
    if not any(turn.replies for turn in turns):
        raise ImportProblem("The agent never answers the caller in this recording.")

    def words(pcm: np.ndarray) -> str:
        return transcriber.text(pcm) if transcriber else ""

    blocks: list[Block] = []

    def reply(spans: list[Span]) -> tuple[SpeechPiece, ...]:
        if not spans:
            return ()
        # One stretch from first word to last, with whatever quiet there was in between.
        start, end = spans[0].start_ms, spans[-1].end_ms
        audio = _cut(agent, start, end)
        text = words(audio)
        cut = spans[-1] in cut_short
        blocks.append(Block(start, end, text, "stopped" if cut else "reply"))
        return (SpeechPiece(audio, text),)

    start_with = reply(opening)
    lines, asked = [], []
    for turn in turns:
        audio = _cut(caller, turn.start_ms, turn.end_ms)
        text = words(audio)
        lines.append(CallerLine(audio, turn.kind, turn.delay_ms, text, reply=reply(turn.replies)))
        start, end = max(0.0, turn.start_ms - _LEAD_MS), turn.end_ms + _TAIL_MS
        asked.append(Block(start, end, text, turn.kind, len(asked)))
    # What's left answers nothing: the agent spoke while a turn was still going on.
    answers = {span for spans in (opening, *(turn.replies for turn in turns)) for span in spans}
    for span in said:
        if span not in answers:
            text = words(_cut(agent, span.start_ms, span.end_ms))
            blocks.append(Block(span.start_ms, span.end_ms, text, "cut-in"))
    blocks.sort(key=lambda block: block.start_ms)
    if think_ms is None:
        gaps = [
            turn.replies[0].start_ms - turn.end_ms
            for turn in turns
            if turn.replies and turn.replies[0].start_ms > turn.end_ms
        ]
        think_ms = max(100.0, float(np.median(gaps)) - their_wait_ms) if gaps else 800.0
    plan = CallPlan(
        name=name,
        id=id or name,
        lines=lines,
        opening=start_with,
        think_ms=round(think_ms),
        source="recording",
        room=_room(caller, caller_spans, agent_spans),
    )
    return Understood(plan, tuple(asked), tuple(blocks))


def _turns(
    caller: list[Span], said: list[Span], cut_short: set[Span]
) -> tuple[list[Span], list[_Turn]]:
    """Who answered whom. Returns the agent's opening words, and the caller's turns."""
    opening = [reply for reply in said if reply.start_ms < caller[0].start_ms]
    turns: list[_Turn] = []
    last_said: _Turn | None = None  # the latest one that wants a reply

    for span in caller:
        during = next((r for r in said if r.start_ms <= span.start_ms < r.end_ms), None)
        since = [
            r for r in said if last_said and last_said.end_ms - 100 <= r.start_ms <= span.start_ms
        ]
        if during is None:
            if last_said and not since:
                last_said.end_ms = span.end_ms  # nobody answered yet: it was only a pause
                continue
            before = [r.end_ms for r in said if r.end_ms <= span.start_ms]
            delay = span.start_ms - max(before, default=0.0)
            last_said = _add(turns, "turn", span, delay)
            continue

        into = span.start_ms - during.start_ms
        left = during.end_ms - span.start_ms
        if last_said and since and since[0] is during and into < JUST_STARTED_MS:
            # The agent cut in. The caller carries on with the same turn.
            last_said.end_ms = span.end_ms
        elif turns and turns[-1].kind != "turn" and span.start_ms - turns[-1].end_ms < BREATH_MS:
            turns[-1].end_ms = span.end_ms
            if turns[-1].kind == "backchannel" and _is_long(turns[-1]):
                turns[-1].kind, last_said = "interruption", turns[-1]
        elif left <= EARLY_ANSWER_MS and span.end_ms > during.end_ms and during not in cut_short:
            last_said = _add(turns, "turn", span, -left)
        elif span.length_ms > MURMUR_MS or left < span.length_ms + 300:
            last_said = _add(turns, "interruption", span, into)
        else:
            _add(turns, "backchannel", span, into)

    asked = [turn for turn in turns if turn.kind in ("turn", "interruption")]
    for index, turn in enumerate(asked):
        until = asked[index + 1].start_ms if index + 1 < len(asked) else np.inf
        turn.replies = [r for r in said if turn.end_ms - 100 <= r.start_ms < until]
    return opening, turns


def _stops_dead(agent: np.ndarray, reply: Span) -> bool:
    """Was the agent stopped in the middle of a word? A voice that finishes fades out."""
    clip = agent[ms_to_samples(reply.start_ms) : ms_to_samples(reply.end_ms + 100)]
    slices = [rms(clip[at : at + 80]) for at in range(0, len(clip), 80)]  # 10 ms each
    usual = float(np.median([level for level in slices if level > 100] or [0]))
    while slices and slices[-1] < 30:
        slices.pop()
    return bool(slices) and float(np.mean(slices[-3:])) > 0.4 * usual


def _is_long(turn: _Turn) -> bool:
    return turn.end_ms - turn.start_ms > MURMUR_MS


def _add(turns: list[_Turn], kind: str, span: Span, delay_ms: float) -> _Turn:
    # The clip starts a little before the first word, so the line does too.
    turns.append(_Turn(kind, span.start_ms, span.end_ms, max(delay_ms - _LEAD_MS, -2000)))
    return turns[-1]


def _cut(pcm: np.ndarray, start_ms: float, end_ms: float) -> np.ndarray:
    clip = pcm[max(0, ms_to_samples(start_ms - _LEAD_MS)) : ms_to_samples(end_ms + _TAIL_MS)]
    return np.pad(clip, (0, -len(clip) % FRAME))


def _room(
    caller: np.ndarray, caller_spans: list[Span], agent_spans: list[Span]
) -> np.ndarray | None:
    """What the caller's side sounds like when nobody is speaking, ready to be looped."""
    busy = sorted([*caller_spans, *agent_spans], key=lambda span: span.start_ms)
    best, free_from = Span(0, 0), 0.0
    for span in [*busy, Span(len(caller) / 8, len(caller) / 8)]:
        quiet = Span(free_from + 200, span.start_ms - 200)
        if quiet.length_ms > best.length_ms:
            best = quiet
        free_from = max(free_from, span.end_ms)
    end_ms = min(best.end_ms, best.start_ms + 3000)
    clip = caller[ms_to_samples(best.start_ms) : ms_to_samples(end_ms)]
    if len(clip) < ms_to_samples(300) or rms(clip) < 2:
        return None
    # Blend the end into the start, so the loop has no click in it.
    blend = ms_to_samples(100)
    ramp = np.linspace(0, 1, blend)
    clip = clip.astype(np.float64)
    clip[:blend] = clip[:blend] * ramp + clip[-blend:] * (1 - ramp)
    clip = clip[:-blend]
    return clip[: len(clip) // FRAME * FRAME].astype(np.int16)
