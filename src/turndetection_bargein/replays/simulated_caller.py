"""The caller in a replay: says their lines at the right moments, going by what they hear.

They're assumed to say the same things, with the same hesitations, whatever the agent does.
If it cuts them off, they keep talking. If it never answers, they ask again.
"""

from dataclasses import dataclass

import numpy as np

from turndetection_bargein.audio import FRAME, FRAME_MS, SILENCE, samples_to_ms
from turndetection_bargein.calls.call_plan import CallerLine, CallPlan

PATIENCE_MS = 5000  # the caller asks again after this much silence


@dataclass
class SpokenLine:
    """One line as it was really said in this replay."""

    line: CallerLine
    index: int
    start_ms: float
    end_ms: float
    again: bool = False  # nobody answered, so the caller asked a second time


class SimulatedCaller:
    """Says the plan's lines at the right moments, going by what it hears."""

    def __init__(self, plan: CallPlan) -> None:
        self.plan = plan
        self.lines = plan.lines
        self.spoken: list[SpokenLine] = []
        self.answering = -1  # the line the agent should be replying to; -1 is the opening
        self._next = 0
        self._now: SpokenLine | None = None  # being said at this moment
        self._due_ms: float | None = None if plan.opening else first_line_delay_ms(plan)
        self._reply_from_ms: float | None = None  # when the reply being heard began
        self._reply_to = -2  # the line that reply is to
        self._reply_ms = 0.0  # how long that reply is, if nothing stops it
        self._quiet_since_ms = 0.0
        self._repeats = 0
        self.finished = False

    # What the agent does, as the caller hears it.

    def agent_started(self, now: float) -> None:
        self._reply_from_ms, self._reply_to = now, self.answering
        reply = self.plan.answer_to(self.answering)
        self._reply_ms = samples_to_ms(sum(len(piece.audio) for piece in reply))

    def agent_stopped(self, now: float, finished: bool) -> None:
        self._quiet_since_ms = now
        self._reply_from_ms = None
        # The end of a reply is the caller's cue, unless they've asked something since.
        if finished and self._reply_to == self.answering and self._now is None:
            self._agent_is_done(now)

    def _agent_is_done(self, now: float) -> None:
        self._repeats = 0
        while self._next < len(self.lines) and not self.lines[self._next].wants_reply:
            self._next += 1  # the moment for that "mm-hm" has passed
        if self._next >= len(self.lines):
            self.finished = True
            return
        line = self.lines[self._next]
        self._due_ms = now + (max(0, line.delay_ms) if line.kind == "turn" else 300)

    # Every 20 ms.

    def step(self, now: float, agent_silent: bool) -> np.ndarray:
        """The next frame from the caller's side. `now` is when the frame begins."""
        if self._now is None:
            self._maybe_speak(now, agent_silent)
        if self._now is None:
            return self._room(now)
        audio = self._now.line.audio
        at = round((now - self._now.start_ms) / FRAME_MS) * FRAME
        frame = audio[at : at + FRAME]
        if at + FRAME >= len(audio):
            self._said(now + FRAME_MS)
        return np.pad(frame, (0, FRAME - len(frame))) if len(frame) < FRAME else frame

    def _room(self, now: float) -> np.ndarray:
        room = self.plan.room
        if room is None or len(room) < FRAME:
            return SILENCE
        at = int(now // FRAME_MS) % (len(room) // FRAME) * FRAME
        return room[at : at + FRAME]

    def _maybe_speak(self, now: float, agent_silent: bool) -> None:
        if not agent_silent:
            self._quiet_since_ms = now
        upcoming = self.lines[self._next] if self._next < len(self.lines) else None
        if self._due_ms is not None:
            if now >= self._due_ms:
                self._say(self._next, now)
        elif self._reply_from_ms is not None:
            if not upcoming or self._reply_to != self.answering or agent_silent:
                return
            into = now - self._reply_from_ms
            if upcoming.kind != "turn":
                ready = into >= upcoming.delay_ms
            else:  # someone who answers before the agent has finished
                ready = upcoming.delay_ms < 0 and into >= self._reply_ms + upcoming.delay_ms
            if ready:
                self._say(self._next, now)
        elif now - self._quiet_since_ms >= PATIENCE_MS:
            self._ask_again(now)

    def _say(self, index: int, now: float, again: bool = False) -> None:
        line = self.lines[index]
        length = len(line.audio) / FRAME * FRAME_MS
        self._now = SpokenLine(line, index, now, now + length, again)
        self.spoken.append(self._now)
        self._due_ms = None
        if not again:
            self._next = index + 1
        if line.wants_reply:
            self.answering = index

    def _said(self, now: float) -> None:
        self._now = None
        self._quiet_since_ms = now

    def _ask_again(self, now: float) -> None:
        self._repeats += 1
        self._quiet_since_ms = now
        if self._repeats > 2 or self.answering < 0:
            if self.answering < 0 and self._next < len(self.lines) and self._repeats <= 2:
                self._due_ms = now  # no greeting came: just start talking
            else:
                self.finished = True  # hangs up
            return
        self._say(self.answering, now, again=True)


def first_line_delay_ms(plan: CallPlan) -> float:
    return plan.lines[0].delay_ms if plan.lines else 0.0
