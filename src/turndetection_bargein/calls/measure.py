"""Works out how a call went from the sound of its recording, and nothing else.

No transcript, no logs, no knowledge of the platform: only when each side had a voice on the
line. So a Vapi call, a Twilio call and a replay all get the same kind of numbers, and those
can be compared.
"""

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np

from turndetection_bargein.audio import frames, ms_to_samples, rms
from turndetection_bargein.turn_taking.engine import JUST_STARTED_MS
from turndetection_bargein.turn_taking.speech_tracker import SpeechTracker, VoiceDetector

SENTENCE_GAP_MS = 900  # the agent can be this quiet and still be giving the same reply
MURMUR_MS = 700  # a sound over the agent this short is taken for "mm-hm"
BREATH_MS = 300  # two sounds over the agent, this close together, are one
DEAD_AIR_MS = 2000  # nobody speaks for this long: something is wrong


@dataclass(frozen=True)
class Span:
    start_ms: float
    end_ms: float

    @property
    def length_ms(self) -> float:
        return self.end_ms - self.start_ms

    def overlap(self, other: "Span") -> float:
        return max(0.0, min(self.end_ms, other.end_ms) - max(self.start_ms, other.start_ms))


def voices(pcm: np.ndarray, detector: VoiceDetector | None = None) -> list[Span]:
    """When there was a voice on this channel."""
    if detector is None:
        from turndetection_bargein.turn_taking.models import SpeechDetector

        detector = SpeechDetector()
    tracker = SpeechTracker(detector)
    sounds = [sound for frame in frames(pcm) if (sound := tracker.push(frame))]
    return [Span(sound.start_ms, sound.end_ms) for sound in sounds]


def without_echo(caller: np.ndarray, spans: list[Span], agent_spans: list[Span]) -> list[Span]:
    """Leave out the agent's own voice, leaking faintly back through the caller's phone."""

    def loudness(span: Span) -> float:
        return rms(caller[ms_to_samples(span.start_ms) : ms_to_samples(span.end_ms)])

    def covered(span: Span) -> float:
        return sum(span.overlap(other) for other in agent_spans) / max(1.0, span.length_ms)

    alone = [loudness(span) for span in spans if covered(span) < 0.2]
    if not alone:
        return spans
    faint = 0.2 * float(np.median(alone))  # 14 dB below the caller's usual voice
    return [span for span in spans if covered(span) < 0.8 or loudness(span) > faint]


def replies(agent_spans: list[Span], caller_spans: list[Span]) -> list[Span]:
    """The agent's speech, with the pauses between its sentences closed up."""
    joined: list[Span] = []
    for span in agent_spans:
        last = joined[-1] if joined else None
        if last and _same_reply(last, span, caller_spans):
            joined[-1] = replace(last, end_ms=span.end_ms)
        else:
            joined.append(span)
    return joined


def _same_reply(last: Span, span: Span, caller_spans: list[Span]) -> bool:
    for said in caller_spans:
        # A murmur that's still going when the agent resumes isn't what it's answering.
        murmuring = said.length_ms <= MURMUR_MS and said.end_ms > span.start_ms
        if last.end_ms < said.start_ms < span.start_ms and not murmuring:
            return False
    gap = span.start_ms - last.end_ms
    # It may have stopped for a short sound over its voice, and then picked up again. But if
    # that sound came right after it began, it had cut in, and this is another attempt.
    murmur = any(
        last.start_ms + JUST_STARTED_MS <= said.start_ms < last.end_ms < said.end_ms
        and said.length_ms <= MURMUR_MS
        for said in caller_spans
    )
    return gap < (2 * SENTENCE_GAP_MS if murmur else SENTENCE_GAP_MS)


# ------------------------------------------------------------------ the numbers


@dataclass(frozen=True)
class Moment:
    """Something that happened, and how long it took if that means anything."""

    at_ms: float
    ms: float = 0.0


@dataclass(frozen=True)
class Measured:
    length_ms: float
    turns: int
    cut_turns: int  # turns the agent cut into, however many times
    gaps: tuple[Moment, ...]  # from the caller's last word to the agent's first
    cut_offs: tuple[Moment, ...]  # the agent began before the caller had finished
    stops: tuple[Moment, ...]  # interruptions, and how long the agent kept talking
    ignored: tuple[Moment, ...]  # interruptions the agent talked straight through
    murmurs: tuple[Moment, ...]  # short sounds over the agent that it carried on after
    false_stops: tuple[Moment, ...]  # short sounds that made it give up
    dead_air: tuple[Moment, ...]
    both_ms: float  # how long both were talking at once

    def gap(self, percent: float = 50) -> float | None:
        """The reply gap that this share of replies stayed under."""
        found = [moment.ms for moment in self.gaps]
        return float(np.percentile(found, percent)) if found else None

    @property
    def stop_ms(self) -> float | None:
        found = [moment.ms for moment in self.stops]
        return float(np.median(found)) if found else None


def measure(
    caller: np.ndarray, agent: np.ndarray, detector: Callable[[], VoiceDetector] | None = None
) -> Measured:
    agent_spans = voices(agent, detector() if detector else None)
    caller_spans = voices(caller, detector() if detector else None)
    caller_spans = without_echo(caller, caller_spans, agent_spans)
    return measure_spans(caller_spans, agent_spans, max(len(caller), len(agent)) / 8)


def measure_spans(caller: list[Span], agent: list[Span], length_ms: float) -> Measured:
    said = replies(agent, caller)
    turns, cut_in_on = _measure_turns(caller, said)
    sounds = _sounds_over(caller, said, but=cut_in_on)
    return Measured(
        length_ms=length_ms,
        **turns,
        **_measure_sounds_over(sounds, agent),
        dead_air=tuple(_dead_air(caller, agent)),
        both_ms=sum(one.overlap(other) for one in caller for other in agent),
    )


def _measure_turns(caller: list[Span], said: list[Span]) -> tuple[dict, set[Span]]:
    """How long each reply took, and which ones came too soon.

    Also returns what the caller was saying when the agent cut in.
    """
    gaps, cut_offs, cut_in_on = [], [], set()
    turns = cut_turns = 0
    cut = False  # the agent has cut into the turn that's going on
    for index, reply in enumerate(said):
        before = [span for span in caller if span.start_ms < reply.start_ms]
        if not before:
            continue  # the agent opened the call
        last = before[-1]
        talked_over = last.end_ms > reply.start_ms + 100
        spoke_since = not index or last.end_ms > said[index - 1].end_ms
        if not talked_over and not spoke_since and not cut:
            continue  # it's carrying on, or checking in. But if it had backed off, it answers now
        back = [
            span
            for span in caller
            if 0 <= span.start_ms - reply.start_ms < JUST_STARTED_MS and span.length_ms >= 200
        ]
        if talked_over:
            cut_offs.append(Moment(reply.start_ms, last.end_ms - reply.start_ms))
            cut_in_on.add(last)
        elif back:
            cut_offs.append(Moment(reply.start_ms, back[0].start_ms - reply.start_ms))
            cut_in_on.add(back[0])
        else:
            gaps.append(Moment(reply.start_ms, reply.start_ms - last.end_ms))
            turns += 1
            cut_turns += cut
            cut = False
            continue
        # Did it back off, so that the turn went on, or did it push through with its reply?
        cut = reply.end_ms - max(span.end_ms for span in [last, *back]) < JUST_STARTED_MS
        if not cut:
            turns += 1
            cut_turns += 1
    turns += cut
    cut_turns += cut
    counted = {
        "turns": turns,
        "cut_turns": cut_turns,
        "gaps": tuple(gaps),
        "cut_offs": tuple(cut_offs),
    }
    return counted, cut_in_on


def _measure_sounds_over(sounds: list[Span], agent: list[Span]) -> dict:
    """What the agent did when the caller spoke over it: stop, or carry on."""
    stops, ignored, murmurs, false_stops = [], [], [], []
    for sound in sounds:
        quiet_at = _goes_quiet(agent, sound.start_ms)
        took = quiet_at - sound.start_ms
        gave_up = took < sound.length_ms + 600 and not any(
            0 <= span.start_ms - quiet_at < 1500 for span in agent
        )
        if sound.length_ms > MURMUR_MS:
            if took <= sound.length_ms + 300:
                stops.append(Moment(sound.start_ms, took))
            else:
                ignored.append(Moment(sound.start_ms, sound.length_ms))
        elif gave_up:
            false_stops.append(Moment(sound.start_ms, took))
        else:
            murmurs.append(Moment(sound.start_ms, sound.length_ms))

    return {
        "stops": tuple(stops),
        "ignored": tuple(ignored),
        "murmurs": tuple(murmurs),
        "false_stops": tuple(false_stops),
    }


def _sounds_over(caller: list[Span], said: list[Span], but: set[Span]) -> list[Span]:
    """What the caller said while the agent was well into a reply."""
    found: list[Span] = []
    for span in caller:
        if found and span.start_ms - found[-1].end_ms < BREATH_MS:
            found[-1] = replace(found[-1], end_ms=span.end_ms)
            continue
        over = any(
            reply.start_ms + JUST_STARTED_MS <= span.start_ms < reply.end_ms - 200 for reply in said
        )
        if over and span not in but:
            found.append(span)
    return found


def _goes_quiet(agent: list[Span], after_ms: float) -> float:
    """When the agent's voice next stops for more than a breath."""
    talking = [span for span in agent if span.end_ms > after_ms]
    if not talking or talking[0].start_ms > after_ms + 400:
        return after_ms
    end = talking[0].end_ms
    for span in talking[1:]:
        if span.start_ms - end >= 400:
            break
        end = span.end_ms
    return end


def _dead_air(caller: list[Span], agent: list[Span]) -> list[Moment]:
    found, quiet_from = [], None
    for span in sorted([*caller, *agent], key=lambda span: span.start_ms):
        if quiet_from is not None and span.start_ms - quiet_from >= DEAD_AIR_MS:
            found.append(Moment(quiet_from, span.start_ms - quiet_from))
        quiet_from = max(quiet_from or 0.0, span.end_ms)
    return found
