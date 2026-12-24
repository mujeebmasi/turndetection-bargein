"""The settings, in the words of the platform you use.

Pipecat and LiveKit are built from the same parts as this project, so most settings carry over as
they are. Vapi, Retell and Bolna decide some things their own way; there the result is the
closest setting, and the note says what is different. Names and meanings were checked
against each platform's documentation in December 2026.
"""

import json
from dataclasses import dataclass

from turndetection_bargein.settings import Settings


@dataclass(frozen=True)
class Snippet:
    platform: str
    language: str  # "python" or "json"
    code: str
    exact: bool  # it means the same thing there
    note: str = ""


def snippets(settings: Settings) -> list[Snippet]:
    return [pipecat(settings), livekit(settings), vapi(settings), retell(settings), bolna(settings)]


def _seconds(ms: float) -> float:
    return round(ms / 1000, 2)


def pipecat(s: Settings) -> Snippet:
    voice = (
        f"vad_analyzer = SileroVADAnalyzer(params=VADParams(\n"
        f"    confidence={s.speech_score},\n"
        f"    start_secs={_seconds(s.interrupt_ms)},\n"
        f"    stop_secs={0.2 if s.smart_turn else _seconds(s.wait_ms)},\n"
        f"))"
    )
    if not s.smart_turn:
        return Snippet("Pipecat", "python", voice, True, "stop_secs is the wait.")
    turn = (
        f"stop_strategy = TurnAnalyzerUserTurnStopStrategy(\n"
        f"    turn_analyzer=LocalSmartTurnAnalyzerV3(params=SmartTurnParams(\n"
        f"        stop_secs={_seconds(s.max_wait_ms)},\n"
        f"    ))\n"
        f")"
    )
    note = "The same models as here."
    if s.wait_ms > 200:
        note += (
            " Pipecat answers a finished turn after 0.2 s of quiet, and has no setting for "
            f"the {s.wait_ms} ms used here."
        )
    return Snippet("Pipecat", "python", f"{voice}\n{turn}", s.wait_ms <= 200, note)


def livekit(s: Settings) -> Snippet:
    longest = s.max_wait_ms if s.smart_turn else s.wait_ms
    detector = '"multilingual"' if s.smart_turn else '"vad"'
    code = (
        f"session = AgentSession(\n"
        f"    turn_handling=TurnHandlingOptions(\n"
        f"        turn_detection={detector},\n"
        f'        endpointing={{"min_delay": {_seconds(s.wait_ms)}, '
        f'"max_delay": {_seconds(longest)}}},\n'
        f"        interruption={{\n"
        f'            "min_duration": {_seconds(s.interrupt_ms)},\n'
        f'            "resume_false_interruption": {s.backchannel_ms > 0},\n'
        f"        }},\n"
        f'        preemptive_generation={{"enabled": {s.head_start}}},\n'
        f"    ),\n"
        f")"
    )
    note = ""
    if s.smart_turn:
        note = (
            "The waits mean the same. LiveKit's own turn model decides who has finished, not "
            "Smart Turn, so expect a different share of cut-offs."
        )
    return Snippet("LiveKit", "python", code, not s.smart_turn, note)


def vapi(s: Settings) -> Snippet:
    if s.smart_turn:
        extra = max(0, s.max_wait_ms - s.wait_ms)
        start = {
            "waitSeconds": 0,
            "smartEndpointingPlan": {
                "provider": "livekit",
                "waitFunction": f"{s.wait_ms} + {extra} / (1 + exp(-20 * (x - 0.5)))",
            },
        }
        note = (
            "x is how likely Vapi thinks the caller is to carry on, from 0 to 1. The wait goes "
            f"from {s.wait_ms} to {s.max_wait_ms} ms around the middle. English only, and with "
            "another model than Smart Turn, so expect a different share of cut-offs."
        )
    else:
        wait = _seconds(s.wait_ms)
        start = {
            "waitSeconds": 0,
            "transcriptionEndpointingPlan": {
                "onPunctuationSeconds": wait,
                "onNoPunctuationSeconds": wait,
                "onNumberSeconds": wait,
            },
        }
        note = "Vapi's timer starts at the last transcribed word, so it runs a little late."
    plan = {
        "startSpeakingPlan": start,
        "stopSpeakingPlan": {
            "numWords": 0,
            "voiceSeconds": _seconds(s.interrupt_ms),
            "backoffSeconds": 1,
        },
    }
    return Snippet("Vapi", "json", json.dumps(plan, indent=2), False, note)


def retell(s: Settings) -> Snippet:
    # Both are scales from 0 to 1 with no unit; these are the ends of a sensible range.
    eager = 1 - (min(max(s.wait_ms, 300), 2000) - 300) / 1700
    touchy = 1 - min(s.interrupt_ms, 1000) / 1000
    plan = {
        "responsiveness": round(eager, 2),
        "interruption_sensitivity": round(touchy, 2),
        "enable_backchannel": False,
    }
    note = "Retell's settings are scales from 0 to 1, not times. Treat these as a first guess, "
    note += "make a few calls, and import them here to see where you landed."
    return Snippet("Retell", "json", json.dumps(plan, indent=2), False, note)


def bolna(s: Settings) -> Snippet:
    config = {
        "transcriber": {"endpointing": s.wait_ms},
        "task_config": {
            "incremental_delay": max(100, s.max_wait_ms - s.wait_ms) if s.smart_turn else 100,
            "number_of_words_for_interruption": 1 if s.interrupt_ms < 400 else 2,
        },
    }
    note = (
        "endpointing is the quiet before a transcript is final, and incremental_delay is added "
        "while it isn't. Bolna counts words, not milliseconds, before it can be interrupted."
    )
    return Snippet("Bolna", "json", json.dumps(config, indent=2), False, note)
