"""Speech-to-text writes every send in the ledger, and sends again after a 5xx only once. No network."""

import json

import httpx
import pytest
import respx

from voice_ai.cost.guard import CostGuard
from voice_ai.providers._http import VendorError
from voice_ai.stt import get_transcriber

from .test_stt import NAMES, VENDORS


@pytest.fixture(params=NAMES)
def ask(request, clip, tmp_path):
    url, good = VENDORS[request.param]

    class Ask:
        answer, waits, cap = good, [], 100.0
        ledger = tmp_path / "cache/ledger.jsonl"

        def __call__(self):
            guard = CostGuard(self.ledger, self.cap)
            stt = get_transcriber(request.param, sleep=self.waits.append, guard=guard)
            return stt.transcribe(clip, "hi-IN")

        def sends(self):
            """(status, cost) of each settled ledger row, in order."""
            rows = {r["id"]: r for r in map(json.loads, self.ledger.read_text().splitlines())}
            return [(r["status"], r["cost_inr"]) for r in rows.values()]

    with respx.mock:
        Ask.route = respx.post(url)
        yield Ask()


def test_a_5xx_is_sent_again_once_and_both_sends_are_charged(ask):
    ask.route.respond(503, json={"error": {"message": "busy"}})
    with pytest.raises(VendorError, match="busy"):
        ask()
    assert ask.route.call_count == 2 and ask.waits == [1.0]
    first, second = ask.sends()
    assert first == second and first[0] == "error" and first[1] > 0


def test_every_send_has_its_ledger_row(ask):
    ask.route.side_effect = [httpx.Response(429), httpx.Response(503), httpx.Response(200, json=ask.answer)]
    ask()
    limited, broken, ok = ask.sends()
    assert limited == ("rejected", 0)
    assert broken[0] == "error" and broken[1] > 0 and ok[0] == "ok" and ok[1] > 0


def test_a_second_send_that_would_pass_the_cap_is_not_made(ask):
    ask.route.respond(503)
    with pytest.raises(VendorError):
        ask()
    one = ask.sends()[0][1]
    ask.ledger.unlink()
    before = ask.route.call_count
    ask.cap = 1.5 * one
    with pytest.raises(VendorError) as e:
        ask()
    assert e.value.code == 503
    assert ask.route.call_count == before + 1 and ask.sends() == [("error", one)]
