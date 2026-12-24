"""Which commands and options there are."""

import argparse
import sys
from collections.abc import Callable
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

from turndetection_bargein.audio import AudioError
from turndetection_bargein.calls.caller_script import ScriptError
from turndetection_bargein.calls.importer import ImportProblem
from turndetection_bargein.commands import (
    demo_command,
    import_command,
    measure_command,
    phone_command,
    record_command,
    rehearse_command,
    replay_command,
    serve_command,
    setup_command,
    stress_command,
    test_command,
    tune_command,
)
from turndetection_bargein.processes import full_speed
from turndetection_bargein.replays.workers import OUT_OF_MEMORY
from turndetection_bargein.settings import SettingsError


def main(arguments: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    options = _parser().parse_args(arguments)
    _read_keys()
    full_speed()
    try:
        return options.run(options) or 0
    except BrokenProcessPool:
        print(f"turndetection-bargein: {OUT_OF_MEMORY}", file=sys.stderr)
        return 2
    except (AudioError, ImportProblem, ScriptError, SettingsError, KeyError, RuntimeError) as error:
        print(f"turndetection-bargein: {error.args[0] if error.args else error}", file=sys.stderr)
        return 2
    except OSError as error:
        what = f"{error.strerror}: {error.filename}" if error.filename else str(error)
        print(f"turndetection-bargein: {what}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130


def _read_keys() -> None:
    """Keys can be kept in a .env file next to where the app is run."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        return  # only live calls need keys, and they bring this along
    load_dotenv(Path(".env"))


# ------------------------------------------------------------------ the options


def _number(low: float, high: float) -> Callable[[str], float]:
    return _between(low, high, float, "number")


def _whole(low: int, high: int) -> Callable[[str], int]:
    return _between(low, high, int, "whole number")


def _between(low: float, high: float, read: type, kind: str) -> Callable[[str], float]:
    def check(text: str) -> float:
        value = read(text)
        if not low <= value <= high:
            raise argparse.ArgumentTypeError(f"{text} has to be between {low:g} and {high:g}")
        return value

    check.__name__ = kind  # argparse says "invalid number value" when `read` can't
    return check


MS, PERCENT, PORT = _number(0, 20_000), _number(0, 100), _whole(1, 65_535)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="turndetection-bargein",
        description="Replay a phone call with different settings and hear what would have changed.",
    )
    commands = parser.add_subparsers(required=True, metavar="command")

    def command(name: str, run, help: str) -> argparse.ArgumentParser:
        found = commands.add_parser(name, help=help, description=help)
        found.set_defaults(run=run)
        return found

    # Options that several commands share.
    settings_options = argparse.ArgumentParser(add_help=False)
    think_option = argparse.ArgumentParser(add_help=False)
    think_option.add_argument("--think", type=MS, metavar="MS", help="time to prepare a reply")
    group = settings_options.add_argument_group("settings")
    group.add_argument("--wait", type=int, metavar="MS", help="quiet before answering")
    group.add_argument("--max-wait", type=int, metavar="MS", help="... if they sound unfinished")
    group.add_argument("--finished-score", type=float, metavar="0-1", help="how sure to be")
    group.add_argument("--timer", action="store_true", help="a plain timer, without Smart Turn")
    group.add_argument("--no-head-start", action="store_true", help="think only once they finish")
    group.add_argument("--interrupt", type=int, metavar="MS", help="speech that stops the agent")
    group.add_argument("--murmur", type=int, metavar="MS", help="longest sound taken for mm-hm")

    command("demo", demo_command, "ten difficult callers, before and after tuning")

    replay = command("replay", replay_command, "make a call again with other settings")
    replay.add_argument("call", help="a built-in caller, an imported call, or a script (.yaml)")
    replay.add_argument("--out", metavar="FILE.wav", help="save what it sounded like")
    replay.add_argument(
        "--delay", type=_number(0, 1000), default=0, metavar="MS", help="network delay each way"
    )
    replay.add_argument(
        "--loss", type=PERCENT, default=0, metavar="%", help="audio lost on the way"
    )
    replay.add_argument(
        "--noise", type=_number(0, 5000), default=0, metavar="LEVEL", help="background noise"
    )
    replay.add_argument(
        "--echo", type=PERCENT, default=0, metavar="%", help="a phone on loudspeaker"
    )
    replay._add_container_actions(settings_options)
    replay._add_container_actions(think_option)

    import_ = command("import", import_command, "add the recording of a real call")
    import_.add_argument("file", help="a two-channel recording")
    import_.add_argument("--name")
    import_.add_argument("--agent", choices=["left", "right"], help="which channel is the agent")
    import_.add_argument("--words", action="store_true", help="write down what's said (English)")
    import_.add_argument(
        "--vapi", metavar="CALL.json", help="Vapi's file for the call, for timings"
    )
    import_.add_argument("--their-wait", type=MS, default=500, metavar="MS", help="its old wait")
    import_.add_argument("--think", type=MS, metavar="MS", help="how long its replies took")

    measure = command("measure", measure_command, "how a recorded call went, from its sound alone")
    measure.add_argument("file")
    measure.add_argument("--agent", choices=["left", "right"], help="which channel is the agent")

    tune = command("tune", tune_command, "find the best settings for a set of calls")
    tune.add_argument("calls", nargs="*", help="default: all your calls, or the built-in callers")
    tune.add_argument("--accept", type=PERCENT, default=5, metavar="%", help="cut-offs to accept")
    tune.add_argument("--no-head-start", action="store_true", help="your agent doesn't have one")
    tune._add_container_actions(think_option)
    tune.add_argument("--show", choices=["pipecat", "livekit", "vapi", "retell", "bolna"])

    test = command("test", test_command, "fail if settings got worse, for use in CI")
    test.add_argument("calls", nargs="*")
    test.add_argument("--max-cut-offs", type=PERCENT, default=10, metavar="%")
    test.add_argument("--max-gap", type=MS, default=1500, metavar="MS")
    test.add_argument("--max-false-stops", type=_whole(0, 10**6), default=0, metavar="N")
    test._add_container_actions(settings_options)
    test._add_container_actions(think_option)

    stress = command("stress", stress_command, "thousands of made-up calls that must break no rule")
    stress.add_argument("--calls", type=_whole(1, 10**7), default=1000)
    stress.add_argument("--first", type=_whole(0, 10**12), default=0, metavar="SEED")
    stress.add_argument("--seed", type=_whole(0, 10**12), help="run one call and print everything")

    record = command("record", record_command, "record the audio for a caller's script")
    record.add_argument("scripts", nargs="+", metavar="caller.yaml")

    setup = command("setup", setup_command, "download the speech models for live calls")
    setup.add_argument("--all", action="store_true", help="also the voices for recording callers")

    serve = command("serve", serve_command, "open the dashboard")
    serve.add_argument("--port", type=PORT, default=8080)
    serve.add_argument("--no-browser", action="store_true")

    rehearse = command(
        "rehearse", rehearse_command, "a built-in caller rings the live agent, without a phone"
    )
    rehearse.add_argument("callers", nargs="*", help="default: thinks-aloud")
    rehearse.add_argument("--tunnel", action="store_true", help="go round through the internet")
    rehearse.add_argument("--out", default="", metavar="FOLDER", help="save what each caller heard")
    rehearse.add_argument("--port", type=PORT, default=8091)
    rehearse._add_container_actions(settings_options)

    phone = command("phone", phone_command, "answer real phone calls through Twilio")
    phone.add_argument("--call", metavar="+NUMBER", help="ring this number instead of waiting")
    phone.add_argument("--check", action="store_true", help="try the keys, without ringing anyone")
    phone.add_argument("--port", type=PORT, default=8090)
    phone._add_container_actions(settings_options)
    return parser


if __name__ == "__main__":
    sys.exit(main())
