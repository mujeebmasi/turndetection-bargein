"""The command line: what it says when something is wrong, and that it works when it isn't."""

import os
import signal

import numpy as np
import pytest

from turndetection_bargein.audio import RATE, write_wav
from turndetection_bargein.calls import library
from turndetection_bargein.cli import main
from turndetection_bargein.replays.workers import WorkerPool
from turndetection_bargein.settings import Settings


@pytest.fixture(autouse=True)
def nobody_elses_calls(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TURNDETECTION_DATA", str(tmp_path / "data"))
    for key in ("SID", "TOKEN"):
        monkeypatch.delenv(f"TWILIO_ACCOUNT_{key}", raising=False)
        monkeypatch.delenv(f"TWILIO_AUTH_{key}", raising=False)


@pytest.mark.parametrize(
    "arguments, said",
    [
        (["replay", "nobody"], "There's no call named nobody"),
        (["replay", "../../secrets"], "There's no call named"),
        (["replay", "thinks-aloud", "--wait", "100"], "between 200 and 10000"),
        (["replay", "thinks-aloud", "--loss", "200"], "200 has to be between 0 and 100"),
        (["replay", "thinks-aloud", "--think", "-5"], "-5 has to be between 0 and 20000"),
        (["replay", "thinks-aloud", "--echo", "nan"], "nan has to be between 0 and 100"),
        (["replay", "thinks-aloud", "--delay", "far"], "invalid number value: 'far'"),
        (["tune", "nobody"], "There's no call named nobody"),
        (["tune", "--accept", "400"], "400 has to be between 0 and 100"),
        (["test", "nobody"], "There's no call named nobody"),
        (["stress", "--calls", "0"], "0 has to be between 1 and"),
        (["serve", "--port", "99999"], "99999 has to be between 1 and 65535"),
        (["import", "nothing.wav"], "There's no file at nothing.wav"),
        (["import", "words.wav"], "can't be read as audio"),
        (["import", "empty.wav"], "shorter than a second"),
        (["import", "blip.wav"], "shorter than a second"),
        (["import", "silence.wav"], "no voice on the caller's channel"),
        (["measure", "empty.wav"], "shorter than a second"),
        (["record", "nothing.yaml"], "nothing.yaml"),
    ],
)
def test_mistakes_get_a_sentence(arguments, said, tmp_path, capsys):
    (tmp_path / "words.wav").write_text("this isn't sound")
    for name, length in (("empty", 0), ("blip", 80), ("silence", 3 * RATE)):
        write_wav(tmp_path / f"{name}.wav", *np.zeros((2, length), np.int16))
    try:
        code = main(arguments)
    except SystemExit as refused:  # how argparse says no
        code = refused.code
    assert code == 2
    assert said in capsys.readouterr().err


def test_replaying_a_built_in_caller(tmp_path, capsys):
    assert main(["replay", "number-with-gaps", "--timer", "--wait", "500", "--out", "it.wav"]) == 0
    before = capsys.readouterr().out
    assert main(["replay", "number-with-gaps", "--timer", "--wait", "1150"]) == 0
    after = capsys.readouterr().out
    assert "3 of 5 turns cut off" in before
    assert "0 of 5 turns cut off" in after
    assert (tmp_path / "it.wav").stat().st_size > 20 * 2 * 2 * RATE


def test_a_helper_that_is_stopped_is_replaced():
    """It happened: the memory ran out, and from then on every replay failed."""
    id, settings = library.built_in_ids()[0], Settings(smart_turn=False)
    with WorkerPool(most=1) as workers:
        fine = workers.score_calls([id], settings)
        for helper in workers.pool._processes:
            os.kill(helper, signal.SIGTERM)
        with pytest.raises(Exception, match="process pool"):
            for _ in range(50):
                workers.pool.submit(os.getpid).result(timeout=5)
        assert workers.score_calls([id], settings) == fine
