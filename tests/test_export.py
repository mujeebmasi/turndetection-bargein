import ast
import json

import pytest

from turndetection_bargein.settings import Settings
from turndetection_bargein.tuning.platforms import snippets

SMART = Settings(wait_ms=600, max_wait_ms=1800, interrupt_ms=250)
TIMER = Settings(smart_turn=False, wait_ms=900)


@pytest.mark.parametrize("settings", [SMART, TIMER, Settings(interrupt_ms=0, wait_ms=200)])
def test_every_snippet_can_be_pasted(settings):
    for snippet in snippets(settings):
        if snippet.language == "python":
            ast.parse(snippet.code)
        else:
            json.loads(snippet.code)


def by_platform(settings):
    return {snippet.platform: snippet for snippet in snippets(settings)}


def test_the_numbers_arrive_where_they_belong():
    found = by_platform(SMART)
    assert '"min_delay": 0.6, "max_delay": 1.8' in found["LiveKit"].code
    assert "stop_secs=1.8" in found["Pipecat"].code and "start_secs=0.25" in found["Pipecat"].code
    vapi = json.loads(found["Vapi"].code)
    assert vapi["stopSpeakingPlan"]["voiceSeconds"] == 0.25
    assert json.loads(found["Bolna"].code)["transcriber"]["endpointing"] == 600


def test_vapis_wait_goes_from_the_short_one_to_the_long_one():
    plan = json.loads(by_platform(SMART)["Vapi"].code)["startSpeakingPlan"]
    function = plan["smartEndpointingPlan"]["waitFunction"]
    from math import exp

    wait = [eval(function, {"exp": exp, "x": x}) for x in (0, 0.3, 0.7, 1)]
    assert 600 <= wait[0] <= wait[1] < 650 and 1750 < wait[2] <= wait[3] <= 1800


def test_a_plain_timer_is_a_plain_timer_everywhere():
    found = by_platform(TIMER)
    assert "stop_secs=0.9" in found["Pipecat"].code and found["Pipecat"].exact
    assert '"min_delay": 0.9, "max_delay": 0.9' in found["LiveKit"].code
    plan = json.loads(found["Vapi"].code)["startSpeakingPlan"]["transcriptionEndpointingPlan"]
    assert set(plan.values()) == {0.9}
