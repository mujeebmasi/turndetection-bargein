"""The rules that no call may break, however bad the caller or the phone line.

They're checked against the sound itself. Every made-up reply is unique noise, so each frame the
caller heard can be traced to the reply it came from, and to the place in it.
"""

from collections.abc import Iterator
from dataclasses import dataclass
from itertools import pairwise

import numpy as np

from turndetection_bargein.audio import FRAME, FRAME_MS
from turndetection_bargein.replays.replay import Replay
from turndetection_bargein.settings import Settings
from turndetection_bargein.turn_taking.engine import SETTLE_MS, WORDS_WAIT_MS
from turndetection_bargein.turn_taking.playback import SpeechPiece, words_heard
from turndetection_bargein.turn_taking.speech_tracker import MIN_MS


@dataclass(frozen=True)
class Heard:
    """A stretch of one reply that the caller heard, in frames."""

    reply_id: int
    start_ms: float
    end_ms: float
    indexes: list[int]  # which frames of the reply, in the order they were heard


def broken_rules(result: Replay) -> list[str]:
    heard = _trace(result)
    found = []
    for rule in (
        _replies_are_played_in_order,
        _no_sound_while_held_or_after_stopping,
        _memory_is_what_was_heard,
        _never_starts_over_a_voice,
        _answers_are_to_everything_said,
        _one_answer_per_turn,
        _nobody_is_left_waiting,
    ):
        found += [f"{rule.__name__.strip('_')}: {problem}" for problem in rule(result, heard)]
    return found


def _utterances(result: Replay) -> list[tuple[int, float, float]]:
    """(ask, from, to) for each reply that was spoken, in the caller's time."""
    delay = result.line.delay_ms
    spans, reply_id, start = [], 0, 0.0
    for event in result.events:
        if event.what == "agent_started":
            reply_id, start = event.detail["reply_id"], event.at_ms + delay
        elif event.what in ("agent_finished", "interrupted", "cut_in"):
            spans.append((reply_id, start, event.at_ms + delay))
            reply_id = 0
    if reply_id:
        spans.append((reply_id, start, result.length_ms))
    return spans


def _trace(result: Replay) -> list[Heard]:
    """Which frames of which reply came out of the caller's phone."""
    where: dict[bytes, tuple[int, int]] = {}
    replies = [result.plan.opening, *(line.reply for line in result.plan.lines)]
    for number, pieces in enumerate(replies):
        audio = _joined(pieces)
        for index in range(0, len(audio), FRAME):
            where[audio[index : index + FRAME].tobytes()] = (number, index // FRAME)
    heard = []
    for reply_id, start, end in _utterances(result):
        indexes = []
        for at in range(int(start // FRAME_MS), int(end // FRAME_MS)):
            frame = result.agent[at * FRAME : (at + 1) * FRAME]
            if frame.any():
                indexes.append(where[frame.tobytes()][1])
        heard.append(Heard(reply_id, start, end, indexes))
    return heard


def _joined(pieces: tuple[SpeechPiece, ...]) -> np.ndarray:
    """A reply as Playback plays it: every piece filled up to a whole frame."""
    padded = [np.pad(piece.audio, (0, -len(piece.audio) % FRAME)) for piece in pieces]
    return np.concatenate(padded) if padded else np.zeros(0, dtype=np.int16)


def _replies_are_played_in_order(result: Replay, heard: list[Heard]) -> Iterator[str]:
    lossy = result.line.loss > 0
    for part in heard:
        steps = [later - earlier for earlier, later in pairwise([-1, *part.indexes])]
        if any(step < 1 or (step > 1 and not lossy) for step in steps):
            yield f"reply {part.reply_id} was heard as frames {_brief(part.indexes)}"


def _no_sound_while_held_or_after_stopping(result: Replay, heard: list[Heard]) -> Iterator[str]:
    allowed = np.zeros(len(result.agent) // FRAME, dtype=bool)
    for part in heard:
        allowed[int(part.start_ms // FRAME_MS) : int(part.end_ms // FRAME_MS)] = True
    held_at = None
    for event in result.events:
        at = int((event.at_ms + result.line.delay_ms) // FRAME_MS)
        if event.what == "agent_held":
            held_at = at
        elif held_at is not None and event.what in ("agent_resumed", "interrupted", "cut_in"):
            allowed[held_at:at] = False
            held_at = None
    loud = result.agent.reshape(-1, FRAME).any(axis=1)
    for at in np.flatnonzero(loud & ~allowed)[:1]:
        yield f"the agent could be heard at {at * FRAME_MS} ms, when it should have been quiet"


def _memory_is_what_was_heard(result: Replay, heard: list[Heard]) -> Iterator[str]:
    if result.line.loss:
        return  # words lost on the line can't be known about
    spoken = {
        event.detail["reply_id"]: event.what
        for event in result.events
        if event.what in ("agent_finished", "interrupted")
    }
    agent_said = iter([said for said in result.history if said.who == "agent"])
    replies = _reply_by_ask(result)
    for part in heard:
        if part.reply_id not in spoken:
            continue
        left, words = len(part.indexes) * FRAME, []
        for piece in replies[part.reply_id]:
            if left > 0:
                words += words_heard(SpeechPiece(_joined((piece,)), piece.text), left)
            left -= len(_joined((piece,)))
        said = next(agent_said)
        if said.text != " ".join(words):
            yield f'reply {part.reply_id}: it remembers "{said.text}", the caller heard {words}'


def _reply_by_ask(result: Replay) -> dict[int, tuple[SpeechPiece, ...]]:
    """Which reply each spoken ask was, recognised by its first heard frame."""
    first = {}
    for pieces in [result.plan.opening, *(line.reply for line in result.plan.lines)]:
        audio = _joined(pieces)
        if len(audio):
            first[audio[:FRAME].tobytes()] = pieces
    found = {}
    for reply_id, start, _ in _utterances(result):
        at = int(start // FRAME_MS) * FRAME
        found[reply_id] = first.get(result.agent[at : at + FRAME].tobytes(), ())
    return found


def _never_starts_over_a_voice(result: Replay, heard: list[Heard]) -> Iterator[str]:
    delay = result.line.delay_ms
    loud = np.abs(result.caller.reshape(-1, FRAME)).max(axis=1) > 1000
    for event in result.events:
        if event.what == "agent_started":
            now = int((event.at_ms - delay) // FRAME_MS)  # what had reached the agent by then
            if now >= 3 and loud[now - 3 : now].all() and not result.line.loss:
                yield f"it began to speak at {event.at_ms:.0f} ms, over the caller"


def _answers_are_to_everything_said(result: Replay, heard: list[Heard]) -> Iterator[str]:
    """A reply prepared before the caller added something must never be spoken."""
    if result.line.loss:
        return
    delay = result.line.delay_ms
    asked = {event.detail["reply_id"]: event.at_ms for event in result.named("thinking")}
    ends = [
        end + delay
        for said in result.spoken
        for start, end in _bursts(said.line.audio, said.start_ms)
        if end - start >= MIN_MS + 20
    ]
    for event in result.named("agent_started"):
        prepared = asked[event.detail["reply_id"]]
        added = [end for end in ends if prepared + FRAME_MS < end < event.at_ms - 3 * FRAME_MS]
        if event.detail["why"] == "turn" and added:
            yield f"reply {event.detail['reply_id']} missed what was said until {added[-1]:.0f} ms"


def _one_answer_per_turn(result: Replay, heard: list[Heard]) -> Iterator[str]:
    turn_of = {event.detail["reply_id"]: event.detail["turn"] for event in result.named("thinking")}
    finished = [turn_of[event.detail["reply_id"]] for event in result.named("agent_finished")]
    for turn in {number for number in finished if number and finished.count(number) > 1}:
        yield f"turn {turn} was answered {finished.count(turn)} times"


def _nobody_is_left_waiting(result: Replay, heard: list[Heard]) -> Iterator[str]:
    """Everything the caller asks gets a reply, without having to be asked twice.

    Speech over the agent's voice that is too short to interrupt it (by its own settings)
    is allowed to be missed.
    """
    settings, delay = result.settings, result.line.delay_ms
    speaking = [(start, end) for _, start, end in _utterances(result)]
    longest_wait = settings.max_wait_ms if settings.smart_turn else settings.wait_ms
    patience = max(longest_wait, SETTLE_MS + WORDS_WAIT_MS) + result.plan.think_ms
    patience += 2 * delay + 200
    for number, said in enumerate(result.spoken):
        if not said.line.wants_reply:
            continue
        bursts = _bursts(said.line.audio, said.start_ms)
        # The last burst that can't be excused for being short and spoken over.
        due = None
        for start, end in bursts:
            over = any(from_ms < end + 2 * delay + 100 and to_ms > start - 2 * delay - 100
                       for from_ms, to_ms in speaking)  # fmt: skip
            if end - start >= MIN_MS + 20 and (not over or end - start > _hard_to_miss(settings)):
                due = end
        if due is None:
            continue
        latest = said.end_ms + patience
        answered = any(due - 2 * delay <= from_ms <= latest for from_ms, _ in speaking)
        went_on = any(due <= later.start_ms <= latest for later in result.spoken[number + 1 :])
        if not answered and not went_on and latest < result.length_ms:
            yield f"what the caller said at {said.start_ms:.0f} ms was never answered"


def _hard_to_miss(settings: Settings) -> float:
    return max(settings.interrupt_ms, settings.backchannel_ms) + 200


def _bursts(audio: np.ndarray, start_ms: float) -> list[tuple[float, float]]:
    loud = [bool(audio[at : at + FRAME].any()) for at in range(0, len(audio), FRAME)]
    bursts, began = [], None
    for index, is_loud in enumerate([*loud, False]):
        if is_loud and began is None:
            began = index
        elif not is_loud and began is not None:
            bursts.append((start_ms + began * FRAME_MS, start_ms + index * FRAME_MS))
            began = None
    return bursts


def _brief(indexes: list[int]) -> str:
    text = ", ".join(map(str, indexes[:12]))
    return f"{text}..." if len(indexes) > 12 else text
