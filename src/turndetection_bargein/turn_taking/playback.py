"""Plays a reply, and knows exactly how much of it the caller has heard.

The far end (Twilio, a browser) plays what it has been sent, in order. A small cushion is kept
waiting there, so that a slow moment on the network isn't heard as a gap. When the caller cuts
in, the cushion is thrown away. So what they heard is what was played, not what was sent.
"""

from dataclasses import dataclass

import numpy as np

from turndetection_bargein.audio import FRAME, ms_to_samples, samples_to_ms, spoken_part

CUSHION_MS = 100  # kept waiting at the far end


@dataclass(frozen=True)
class SpeechPiece:
    """A stretch of speech and its words. A reply arrives as one or more of these."""

    audio: np.ndarray
    text: str = ""


class Playback:
    def __init__(self, cushion_ms: int = CUSHION_MS) -> None:
        self.cushion = ms_to_samples(cushion_ms)
        self.pieces: list[SpeechPiece] = []
        self.complete = False  # no more pieces are coming
        self._audio = np.zeros(0, dtype=np.int16)
        self._sent = 0  # samples given to the far end and not taken back
        self._played = 0  # samples the caller has heard

    def add(self, piece: SpeechPiece) -> None:
        padding = -len(piece.audio) % FRAME
        audio = np.concatenate([piece.audio, np.zeros(padding, dtype=np.int16)])
        self.pieces.append(SpeechPiece(audio, piece.text))
        self._audio = np.concatenate([self._audio, audio])

    @property
    def played_ms(self) -> float:
        return samples_to_ms(self._played)

    @property
    def length_ms(self) -> float:
        return samples_to_ms(len(self._audio))

    @property
    def finished(self) -> bool:
        return self.complete and self._played >= len(self._audio)

    def tick(self) -> np.ndarray | None:
        """Another 20 ms has passed. Returns what the far end played, if anything."""
        if self._played >= self._sent:
            return None
        self._played += FRAME
        return self._audio[self._played - FRAME : self._played]

    def send(self) -> list[np.ndarray]:
        """The frames to send now, to keep the cushion full."""
        frames = []
        while self._sent < len(self._audio) and self._sent - self._played < self.cushion:
            frames.append(self._audio[self._sent : self._sent + FRAME])
            self._sent += FRAME
        return frames

    def take_back(self) -> None:
        """The far end has dropped its cushion: carry on from what was really heard."""
        self._sent = self._played

    def heard_text(self) -> str:
        """The words the caller heard, going by how much of the audio was played."""
        left = self._played
        words: list[str] = []
        for piece in self.pieces:
            if left <= 0:
                break
            words += words_heard(piece, left)
            left -= len(piece.audio)
        return " ".join(words)


def words_heard(piece: SpeechPiece, samples: int) -> list[str]:
    """The words of a piece that were spoken in its first `samples`.

    The voice gives no word timings, so each word gets a share of the spoken part of the
    audio by its length in letters. A word counts once most of it has been heard.
    """
    words = piece.text.split()
    if samples >= len(piece.audio):
        return words
    first, last = spoken_part(piece.audio)
    weights = np.array([len(word) + 1 for word in words], dtype=float)
    if not len(weights) or samples <= first:
        return []
    ends = first + np.cumsum(weights) / weights.sum() * (last - first)
    middles = ends - weights / weights.sum() * (last - first) * 0.4
    return [word for word, middle in zip(words, middles, strict=True) if middle <= samples]
