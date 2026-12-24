import audioop
import subprocess

import numpy as np
import pytest

from turndetection_bargein.audio import (
    FRAME,
    RATE,
    SILENCE,
    AudioError,
    frames,
    ms_to_samples,
    mulaw_decode,
    mulaw_encode,
    over_the_phone,
    read_audio,
    rms,
    write_wav,
)


def tone(ms: float, hz: float = 440, level: int = 8000) -> np.ndarray:
    t = np.arange(ms_to_samples(ms)) / RATE
    return (level * np.sin(2 * np.pi * hz * t)).astype(np.int16)


def test_mulaw_decode_matches_the_reference_for_every_byte():
    every_byte = bytes(range(256))
    reference = np.frombuffer(audioop.ulaw2lin(every_byte, 2), dtype=np.int16)
    assert np.array_equal(mulaw_decode(every_byte), reference)


def test_mulaw_encode_is_as_accurate_as_the_reference_for_every_sample():
    every_sample = np.arange(-32768, 32768, dtype=np.int32).astype(np.int16)
    ours = mulaw_decode(mulaw_encode(every_sample)).astype(np.int32)
    theirs_bytes = audioop.lin2ulaw(every_sample.tobytes(), 2)
    theirs = np.frombuffer(audioop.ulaw2lin(theirs_bytes, 2), dtype=np.int16).astype(np.int32)
    wanted = every_sample.astype(np.int32)
    # Libraries round a few in-between samples to different neighbours; the error must match.
    assert np.abs(ours - wanted).max() <= np.abs(theirs - wanted).max()
    assert (ours == theirs).mean() > 0.98


def test_phone_audio_survives_a_second_trip_unchanged():
    once = over_the_phone(tone(200))
    assert np.array_equal(over_the_phone(once), once)


def test_frames_pads_the_last_one_with_silence():
    pieces = frames(np.ones(FRAME + 1, dtype=np.int16))
    assert [len(piece) for piece in pieces] == [FRAME, FRAME]
    assert pieces[1][0] == 1 and not pieces[1][1:].any()
    assert frames(np.zeros(0, dtype=np.int16)) == []


def test_wav_round_trip_keeps_both_channels_apart(tmp_path):
    caller, agent = tone(500, 300), tone(300, 900)
    write_wav(tmp_path / "call.wav", caller, agent)
    left, right = read_audio(tmp_path / "call.wav")
    assert np.array_equal(left, caller)
    assert np.array_equal(right[: len(agent)], agent) and not right[len(agent) :].any()


def test_reading_converts_other_sample_rates(tmp_path):
    t = np.arange(24000) / 24000
    write_wav(
        tmp_path / "hd.wav", (9000 * np.sin(2 * np.pi * 440 * t)).astype(np.int16), rate=24000
    )
    (channel,) = read_audio(tmp_path / "hd.wav")
    assert abs(len(channel) - RATE) <= 1
    peak = np.argmax(np.abs(np.fft.rfft(channel))) * RATE / len(channel)
    assert abs(peak - 440) < 3


def test_a_missing_or_broken_file_says_what_is_wrong(tmp_path):
    with pytest.raises(AudioError, match="no file"):
        read_audio(tmp_path / "nope.wav")
    (tmp_path / "notes.txt").write_text("this is not audio")
    with pytest.raises(AudioError, match="notes.txt"):
        read_audio(tmp_path / "notes.txt")


def test_without_ffmpeg_it_says_to_install_it(tmp_path, monkeypatch):
    def not_installed(*_, **__):
        raise FileNotFoundError

    monkeypatch.setattr(subprocess, "run", not_installed)
    (tmp_path / "words.wav").write_text("this isn't sound")
    with pytest.raises(AudioError, match="Install ffmpeg"):
        read_audio(tmp_path / "words.wav")


def test_what_ffmpeg_cant_read_is_said_too(tmp_path, monkeypatch):
    failed = subprocess.CompletedProcess([], 1, stdout=b"", stderr=b"Invalid data found")
    monkeypatch.setattr(subprocess, "run", lambda *_, **__: failed)
    (tmp_path / "words.wav").write_text("this isn't sound")
    with pytest.raises(AudioError, match="can't be read as audio: Invalid data found"):
        read_audio(tmp_path / "words.wav")


def test_loudness():
    assert rms(np.full(100, 1000, dtype=np.int16)) == pytest.approx(1000)
    assert rms(SILENCE) == 0
