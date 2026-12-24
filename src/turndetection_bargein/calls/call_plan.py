"""A phone call written down so that it can be made again: who says what, and when.

The caller's side is a list of lines. The agent's side is the reply to each line. Timing is
kept the way people experience it ("half a second after the agent finished", "two seconds
into the agent's answer"), not as clock times. So the call still makes sense when the agent
answers sooner, later, or cuts in.

Plans come from three places: callers written by hand (`caller_script.py`), recordings of real
calls (`importer.py`), and calls that our own agent has taken (`live/save_call.py`).
"""

from dataclasses import dataclass, field, replace

import numpy as np

from turndetection_bargein.turn_taking.playback import SpeechPiece

LINE_KINDS = {
    "turn": "waits for the agent to finish, then speaks",
    "interruption": "talks over the agent and expects it to stop",
    "backchannel": 'says "mm-hm" and expects the agent to carry on',
    "noise": "a cough, a door, a dog: the agent should carry on",
}


@dataclass(frozen=True)
class CallerLine:
    audio: np.ndarray
    kind: str = "turn"
    # For a turn: how long after the agent finishes, below zero for before it does. For the
    # rest: how far into the agent's reply.
    delay_ms: float = 500
    text: str = ""
    # What the agent says to it, in the pieces it arrives in. Empty for backchannels and noise.
    reply: tuple[SpeechPiece, ...] = ()
    think_ms: float | None = None  # how long that reply takes to prepare, if not the usual
    # What speech-to-text makes of the audio, if that's known: a cough can come out as words.
    heard_as: str | None = None

    def __post_init__(self) -> None:
        if self.kind not in LINE_KINDS:
            raise ValueError(f"A line can't be a {self.kind!r}. It can be: {', '.join(LINE_KINDS)}")

    @property
    def wants_reply(self) -> bool:
        return self.kind in ("turn", "interruption")


@dataclass(frozen=True)
class CallPlan:
    name: str
    lines: list[CallerLine]
    opening: tuple[SpeechPiece, ...] = ()
    # From asking for a reply to its first sound: speech-to-text, the language model and the
    # voice, all together.
    think_ms: float = 600
    piece_ms: float = 0  # between one piece of a reply arriving and the next
    about: str = ""
    id: str = ""
    source: str = "written"  # "written", "recording" or "live"
    # What the caller's side sounds like when they aren't speaking: played round and round.
    room: np.ndarray | None = field(default=None, repr=False)

    def thinking_for(self, think_ms: float | None) -> "CallPlan":
        """The same call with a quicker or slower agent. None changes nothing."""
        if think_ms is None:
            return self
        lines = [replace(line, think_ms=None) for line in self.lines]
        return replace(self, think_ms=think_ms, lines=lines)

    def answer_to(self, line: int) -> tuple[SpeechPiece, ...]:
        """What the agent says to a line; -1 is the opening."""
        return self.opening if line < 0 else self.lines[line].reply
