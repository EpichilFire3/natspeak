"""An answer that breaks off is paid for, so the judge asks for it again only once."""

import httpx
import pytest

from .test_judge_openrouter import Api, answer, bench, jo  # noqa: F401 - bench is a fixture

BROKEN = {
    "finish reason": lambda: answer("ठी", finish="error", native="OTHER"),
    "error in the choice": lambda: httpx.Response(200, json={"usage": {"cost": 0.0005}, "choices": [
        {"finish_reason": None, "message": {"content": "ठी"}, "error": {"code": 502, "message": "x"}}]}),
}


@pytest.mark.parametrize("broken", BROKEN.values(), ids=BROKEN)
def test_a_broken_off_answer_is_sent_again_once_then_failed(bench, broken):  # noqa: F811
    bench.clips(2)
    api = Api(lambda n, r: broken() if n < 2 else answer("ठीक"))
    assert bench.run(api) == 1
    assert len(api.posts) == 3
    assert [(r["id"], r["status"]) for r in bench.rows(failed=True)] == [("c0", "http_502")]
    assert [r["id"] for r in bench.rows()] == ["c1"]
    assert [x["cost_usd"] for x in bench.ledger()] == [0.0005] * 3


@pytest.mark.parametrize("broken", BROKEN.values(), ids=BROKEN)
def test_the_one_resend_can_still_give_the_transcript(bench, broken):  # noqa: F811
    bench.clips(1)
    assert bench.run(Api(lambda n, r: answer("ठीक") if n else broken())) == 0
    assert bench.rows()[0]["text"] == "ठीक"


def test_a_timeout_and_a_broken_off_answer_share_the_one_resend(bench):  # noqa: F811
    def reply(n, request):
        if n == 0:
            raise httpx.ReadTimeout("slow", request=request)
        return BROKEN["finish reason"]()

    bench.clips(1)
    api = Api(reply)
    assert bench.run(api) == 1 and len(api.posts) == 2


def test_an_upstream_error_in_a_200_is_sent_again_once_then_failed(bench):  # noqa: F811
    bench.clips(2)
    error = {"error": {"code": 502, "message": "upstream"}}
    api = Api(lambda n, r: httpx.Response(200, json=error) if n < 2 else answer("ठीक"))
    assert bench.run(api) == 1
    assert len(api.posts) == 3
    assert [(r["id"], r["status"]) for r in bench.rows(failed=True)] == [("c0", "http_502")]
    assert all(x["cost_usd"] > 0 for x in bench.ledger())  # no bill, so each send counts at the worst case
