"""Counts how a replay went: turns cut off, how long replies took, and so on."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from turndetection_bargein.audio import samples_to_ms, spoken_part

if TYPE_CHECKING:  # replay.py uses this file, so this one can't really import it back
    from turndetection_bargein.replays.replay import Replay


@dataclass(frozen=True)
class Score:
    """What the caller went through, going by what the call plan knows to be true."""

    cut_offs: int  # turns in which the agent started before the caller had finished
    cut_offs_at: tuple[float, ...]
    turns: int
    answers: tuple[tuple[float, float], ...]  # when, and how long after the caller's last word
    false_stops: int  # the agent gave up its reply because of an "mm-hm" or a cough
    backchannels: int
    stops_ms: tuple[float, ...]  # how long the agent kept talking over an interruption
    missed: int  # interruptions the agent talked straight through
    repeats: int  # the caller had to say it again

    @property
    def gaps_ms(self) -> tuple[float, ...]:
        return tuple(gap for _, gap in self.answers)

    @staticmethod
    def of(result: "Replay") -> "Score":
        delay = result.line.delay_ms
        starts = [event.at_ms + delay for event in result.named("agent_started")]
        stops = [
            event.at_ms + delay
            for event in result.events
            if event.what in ("agent_held", "agent_finished")
        ]
        gave_up = [event.at_ms + delay for event in result.named("interrupted")]
        turns = [said for said in result.spoken if said.line.wants_reply]
        cut_offs = missed = false_stops = 0
        cut_offs_at: list[float] = []
        answers: list[tuple[float, float]] = []
        stop_times: list[float] = []
        for said in turns:
            # Silence at the end of a clip isn't part of what was said.
            speech_end = said.start_ms + samples_to_ms(spoken_part(said.line.audio)[1])
            too_soon = [start for start in starts if said.start_ms < start < speech_end]
            cut_offs += bool(too_soon)
            cut_offs_at += too_soon
            after = [start for start in starts if start >= speech_end]
            following = [later.start_ms for later in turns if later.start_ms > said.start_ms]
            if after and (not following or after[0] < following[0]):
                answers.append((after[0], after[0] - speech_end))
            if said.line.kind == "interruption" and _speaking_at(said.start_ms, starts, stops):
                stopped = [stop for stop in stops if stop > said.start_ms]
                if stopped and stopped[0] <= speech_end + 200:
                    stop_times.append(stopped[0] - said.start_ms)
                else:
                    missed += 1
        for said in result.spoken:
            if not said.line.wants_reply:
                false_stops += any(said.start_ms < at < said.end_ms + 1500 for at in gave_up)
        return Score(
            cut_offs=cut_offs,
            cut_offs_at=tuple(cut_offs_at),
            turns=len(turns),
            answers=tuple(answers),
            false_stops=false_stops,
            backchannels=len(result.spoken) - len(turns),
            stops_ms=tuple(stop_times),
            missed=missed,
            repeats=sum(said.again for said in result.spoken),
        )


def _speaking_at(at: float, starts: list[float], stops: list[float]) -> bool:
    began = [start for start in starts if start <= at]
    return bool(began) and not any(began[-1] < stop <= at for stop in stops)
