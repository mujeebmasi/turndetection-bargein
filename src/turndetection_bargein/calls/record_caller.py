"""Records the audio for a caller's script, with a computer voice.

A pause in the middle of a sentence is the whole point of most scripts, and it has to sound
like one. Speaking the two halves separately doesn't work: a voice lets the end of each half
fall, as if the sentence were over. So the sentence is spoken whole, the exact spot is found
by listening to it with speech-to-text, and silence is put in there.
"""

from difflib import SequenceMatcher
from functools import cache
from pathlib import Path

import numpy as np

from turndetection_bargein.audio import (
    FRAME,
    RATE,
    ms_to_samples,
    mulaw_decode,
    mulaw_encode,
    rms,
    spoken_part,
)
from turndetection_bargein.calls.caller_script import Script, audio_path, read_script
from turndetection_bargein.speech import Transcriber, Voice

LOUDNESS = 2600  # about -22 dB, an ordinary phone voice
_SLICE = 80  # 10 ms


def record(path: str | Path) -> Path:
    """Record every line of a script. Returns the file the audio went into."""
    script = read_script(path)
    clips = {name: np.frombuffer(mulaw_encode(audio), np.uint8) for name, audio in _clips(script)}
    for number, line in enumerate(script.lines):
        if line.kind != "turn":
            audio = mulaw_decode(clips[f"{number}"].tobytes())
            clips[f"{number}.heard"] = np.array(_transcriber().text(audio))
    np.savez_compressed(audio_path(path), **clips)
    return audio_path(path)


def _clips(script: Script):
    caller = Voice(script.voice, script.speed)
    agent = Voice(script.agent_voice)
    for index, text in enumerate(script.opening):
        yield f"opening.{index}", _trim(_level(agent.say(text)), 120)
    for number, line in enumerate(script.lines):
        if line.kind == "noise":
            yield f"{number}", noise(line.text, caller)
        else:
            spoken = _trim(_level(caller.say(line.text)), 20)
            yield f"{number}", let_in_pauses(spoken, line.text, line.pauses)
        for index, text in enumerate(line.reply):
            # A sentence is followed by a breath before the next one.
            yield f"{number}.reply.{index}", _trim(_level(agent.say(text)), 180)


def _level(pcm: np.ndarray) -> np.ndarray:
    first, last = spoken_part(pcm)
    loudness = rms(pcm[first:last])
    if not loudness:
        return pcm
    return np.clip(pcm * (LOUDNESS / loudness), -32000, 32000).astype(np.int16)


def _trim(pcm: np.ndarray, tail_ms: float) -> np.ndarray:
    first, last = spoken_part(pcm)
    tail = np.zeros(ms_to_samples(tail_ms), dtype=np.int16)
    clip = np.concatenate([pcm[max(0, first - FRAME) : last], tail])
    return np.pad(clip, (0, -len(clip) % FRAME))


# ------------------------------------------------------------------ pauses


@cache
def _transcriber() -> Transcriber:
    return Transcriber()


def let_in_pauses(pcm: np.ndarray, text: str, pauses: tuple[tuple[int, int], ...]) -> np.ndarray:
    """Make the speaker stop after some of the words, for the given number of milliseconds."""
    if not pauses:
        return pcm
    starts = word_starts(text, _transcriber().words(pcm), len(pcm) * 1000 / RATE)
    parts, done = [], 0
    for after, pause_ms in pauses:
        first, last = _gap(pcm, starts[after - 1], starts[after])
        cut = (first + last) // 2
        parts.append(_fade(pcm[done:cut]))
        already = last - first
        parts.append(np.zeros(max(0, ms_to_samples(pause_ms) - already), dtype=np.int16))
        done = cut
    parts.append(_fade(pcm[done:]))
    clip = np.concatenate(parts)
    return np.pad(clip, (0, -len(clip) % FRAME))


def word_starts(text: str, heard: list[tuple[str, float]], length_ms: float) -> list[float]:
    """When each word of the text starts, given what speech-to-text heard and when.

    It mishears some words. Those get a time in between their neighbours, by length.
    """
    words = [_plain(word) for word in text.split()]
    matches = SequenceMatcher(None, words, [_plain(word) for word, _ in heard], autojunk=False)
    known = {
        block.a + offset: heard[block.b + offset][1]
        for block in matches.get_matching_blocks()
        for offset in range(block.size)
    }
    known.setdefault(0, 0.0)
    known[len(words)] = length_ms
    letters = np.cumsum([0, *(len(word) + 1 for word in words)])
    points = sorted(known)
    return list(np.interp(letters, letters[points], [known[point] for point in points]))


def _plain(word: str) -> str:
    return "".join(letter for letter in word.lower() if letter.isalnum())


def _gap(pcm: np.ndarray, before_ms: float, next_ms: float) -> tuple[int, int]:
    """The quiet spot between two words, in samples. Speech-to-text gives times a bit late."""
    first, last = ms_to_samples(before_ms + 60), ms_to_samples(next_ms + 30)
    slices = range(first // _SLICE, max(first // _SLICE + 1, min(last, len(pcm)) // _SLICE))
    loudness = {at: rms(pcm[at * _SLICE : (at + 1) * _SLICE]) for at in slices}
    quiet = [at for at in slices if loudness[at] < LOUDNESS * 0.05]
    if quiet:
        # The last run of quiet before the next word.
        end = quiet[-1]
        start = end
        while start - 1 in loudness and loudness[start - 1] < LOUDNESS * 0.05:
            start -= 1
        return start * _SLICE, (end + 1) * _SLICE
    late = [at for at in slices if at >= slices[-1] - 20]
    softest = min(late, key=loudness.__getitem__) * _SLICE
    return softest, softest


def _fade(pcm: np.ndarray, ms: float = 12) -> np.ndarray:
    pcm = pcm.astype(np.float64)
    length = min(ms_to_samples(ms), len(pcm))
    ramp = np.linspace(0, 1, length)
    pcm[:length] *= ramp
    pcm[len(pcm) - length :] *= ramp[::-1]
    return pcm.astype(np.int16)


# ------------------------------------------------------------------ noises


def noise(kind: str, voice: Voice) -> np.ndarray:
    """A slamming door, or a cough. The cough is half voice, half breath, like a real one,
    and enough like speech to fool a speech detector for a moment."""
    rng = np.random.default_rng(7)
    if kind == "door":
        length = ms_to_samples(420)
        thud = _band(rng.normal(size=length), 40, 400) * np.exp(-np.arange(length) / RATE * 14)
        crack = _band(rng.normal(size=length), 300, 3000) * np.exp(-np.arange(length) / RATE * 60)
        sound = thud / np.abs(thud).max() + 0.5 * crack / np.abs(crack).max()
    else:
        throat = _trim(_level(voice.say("Hough!")), 20).astype(np.float64)
        loudness = np.convolve(np.abs(throat), np.ones(200) / 200, "same")
        breath = _band(rng.normal(size=len(throat)), 300, 3400)
        sound = 0.5 * throat + 0.4 * breath / breath.std() * loudness
    sound = sound / np.abs(sound).max() * 15000
    return np.pad(sound.astype(np.int16), (0, -len(sound) % FRAME))


def _band(signal: np.ndarray, low: float, high: float) -> np.ndarray:
    spectrum = np.fft.rfft(signal)
    hz = np.fft.rfftfreq(len(signal), 1 / RATE)
    spectrum[(hz < low) | (hz > high)] = 0
    return np.fft.irfft(spectrum, len(signal))
