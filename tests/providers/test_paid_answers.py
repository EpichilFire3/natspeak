"""What is paid for is kept, and the ledger has a row for every send. No network."""

import base64
import json

import httpx
import pytest
import respx

from natspeak.cache.store import CacheMiss, CacheStore, cached_synth
from natspeak.contracts import SynthRequest
from natspeak.cost.guard import CostGuard
from natspeak.providers import elevenlabs, sarvam
from natspeak.providers.registry import get_provider

VENDORS = {
    "sarvam": ("bulbul:v3", sarvam.URL, lambda wav: {"audios": [wav]}),
    "elevenlabs": ("eleven_v3", elevenlabs.URL.split("{")[0], lambda wav: {"audio_base64": wav}),
}
BAD = {"unexpected": True}


@pytest.fixture(params=VENDORS)
def ask(request, tmp_path, wav_bytes, sleeps):
    """Ask one vendor for the same text through the cache, each time as a new process would."""
    name = request.param
    model, url, shape = VENDORS[name]

    with respx.mock:
        class Ask:
            route = respx.post(url__startswith=url)
            good = shape(base64.b64encode(wav_bytes).decode())
            root = tmp_path / "c"
            waits = sleeps
            cap = 100.0
            outs = 0

            def __call__(self, mode="record"):
                self.outs += 1
                provider = get_provider(name, out_dir=tmp_path / f"out{self.outs}", sleep=sleeps.append)
                guard = CostGuard(self.root / "ledger.jsonl", self.cap)
                wanted = SynthRequest(provider=name, model=model, text="नमस्ते")
                return cached_synth(provider, wanted, CacheStore(self.root, mode), guard)

            def kept(self):
                return list((self.root / name).glob("*.unreadable.json"))

            def sends(self):
                """(status, cost) of each settled ledger row, in order; none may be left reserved."""
                path = self.root / "ledger.jsonl"
                rows = {r["id"]: r for r in map(json.loads, path.read_text().splitlines())}
                return [(r["status"], r["cost_inr"]) for r in rows.values()]

        yield Ask()


def test_an_unreadable_answer_is_kept_and_not_bought_again(ask):
    ask.route.respond(json=BAD)
    first = ask()
    assert (first.status, first.error_code) == ("error", 200)
    [kept] = ask.kept()
    assert json.loads(kept.read_text("utf-8")) == BAD
    [(_, paid)] = ask.sends()
    assert paid > 0

    again = ask()
    assert (again.status, again.error_code) == ("error", 200) and str(kept) in again.error_detail
    assert ask.route.call_count == 1 and ask.sends() == [("error", paid)]
    with pytest.raises(CacheMiss):
        ask("replay")

    # Once the answer can be read, the audio comes from the file, at no new cost.
    kept.write_text(json.dumps(ask.good), "utf-8")
    assert ask().status == "ok" and ask().status == "ok"
    assert ask.route.call_count == 1 and ask.sends() == [("error", paid)] and ask.kept() == []


@pytest.mark.parametrize("how", ["live", "delete"])
def test_an_unreadable_answer_is_bought_again_when_asked(ask, how):
    ask.route.respond(json=BAD)
    ask()
    ask.route.respond(json=ask.good)
    if how == "delete":
        ask.kept()[0].unlink()
    assert ask("live" if how == "live" else "record").status == "ok"
    assert ask.route.call_count == 2 and len(ask.sends()) == 2 and ask.kept() == []


def test_the_answer_is_on_disk_before_it_is_read(ask, monkeypatch):
    ask.route.respond(json=ask.good)

    def killed(*args):
        raise KeyboardInterrupt

    with monkeypatch.context() as m:
        for cls in (sarvam.SarvamProvider, elevenlabs.ElevenLabsProvider):
            m.setattr(cls, "_audio", killed)
        with pytest.raises(KeyboardInterrupt):
            ask()
    assert len(ask.kept()) == 1
    assert ask().status == "ok" and ask.route.call_count == 1


def test_a_5xx_is_sent_again_once_and_both_sends_are_charged(ask):
    ask.route.respond(503)
    r = ask()
    assert (r.status, r.error_code) == ("error", 503)
    assert ask.route.call_count == 2 and ask.waits == [1.0]
    first, second = ask.sends()
    assert first == second and first[0] == "error" and first[1] > 0


def test_every_send_has_its_ledger_row(ask):
    ask.route.side_effect = [httpx.Response(429), httpx.Response(503), httpx.Response(429),
                             httpx.Response(200, json=ask.good)]
    assert ask().status == "ok"
    limited, broken, limited_again, ok = ask.sends()
    assert limited == limited_again == ("rejected", 0)
    assert broken[0] == "error" and ok[0] == "ok" and broken[1] == ok[1] > 0


def test_a_429_is_free_so_it_keeps_its_retries(ask):
    ask.route.respond(429)
    assert ask().status == "rejected"
    assert ask.route.call_count == 4 and ask.sends() == [("rejected", 0)] * 4


def test_a_second_send_that_would_pass_the_cap_is_not_made(ask):
    ask.route.respond(503)
    ask()
    one = ask.sends()[0][1]
    (ask.root / "ledger.jsonl").unlink()
    before = ask.route.call_count
    ask.cap = 1.5 * one
    assert ask().error_code == 503
    assert ask.route.call_count == before + 1 and ask.sends() == [("error", one)]
