"""Two identical requests at the same moment: one pays, the other gets its answer."""

import multiprocessing
import threading
import time

import numpy as np
import pytest

from natspeak.audio import write_wav
from natspeak.cache.store import CacheStore, cached_synth
from natspeak.contracts import SynthRequest, SynthResult, SynthStatus
from natspeak.cost.guard import CostGuard


@pytest.fixture(autouse=True)
def no_settings(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)


class Vendor:
    name, models, adapter_version = "sarvam", ["bulbul:v3"], "7"

    def __init__(self, folder, before=lambda: time.sleep(0.2), status=SynthStatus.ok):
        self.folder, self.before, self.status = folder, before, status

    def estimate_cost(self, req):
        return 0.5

    def synth(self, req):
        with (self.folder / "calls").open("a") as f:
            f.write(f"{req.text}\n")
        self.before()
        if self.status is not SynthStatus.ok:
            return SynthResult(request_hash="", status=self.status, error_detail="timeout")
        path = self.folder / f"{threading.get_ident()}-{time.time_ns()}.wav"
        write_wav(path, np.linspace(-0.5, 0.5, 2400), 24000)
        return SynthResult(request_hash="", audio_path=path, sample_rate=24000, duration_s=0.1)


def ask(vendor, text="नमस्ते", mode="record"):
    store = CacheStore(vendor.folder / "c", mode)
    wanted = SynthRequest(provider="sarvam", model="bulbul:v3", text=text)
    return cached_synth(vendor, wanted, store, CostGuard(vendor.folder / "c/ledger.jsonl"))


def calls(folder):
    return (folder / "calls").read_text("utf-8").splitlines()


def together(make, jobs):
    running = [make(target=ask, args=job) for job in jobs]
    for r in running:
        r.start()
    for r in running:
        r.join(20)
        assert not r.is_alive()


@pytest.mark.parametrize("make", [threading.Thread, multiprocessing.get_context("fork").Process])
def test_identical_requests_pay_once(tmp_path, make):
    vendor = Vendor(tmp_path)
    together(make, [(vendor,)] * 4)
    assert len(calls(tmp_path)) == 1
    assert CostGuard(tmp_path / "c/ledger.jsonl").totals()[0] == 0.5
    assert ask(vendor, mode="replay").status == "ok"
    left = {p.name for p in (tmp_path / "c").iterdir()}
    assert left == {"sarvam", "ledger.jsonl", "ledger.jsonl.lock"}


def test_other_requests_do_not_wait(tmp_path):
    both = threading.Barrier(2, timeout=5)  # passes only if the two calls overlap
    vendor = Vendor(tmp_path, before=both.wait)
    together(threading.Thread, [(vendor, "एक"), (vendor, "दो")])
    assert not both.broken and sorted(calls(tmp_path)) == sorted(["एक", "दो"])


def test_a_failed_call_lets_the_next_one_try(tmp_path):
    vendor = Vendor(tmp_path, status=SynthStatus.error)
    together(threading.Thread, [(vendor,)] * 2)
    assert len(calls(tmp_path)) == 2


def test_live_mode_still_calls_every_time(tmp_path):
    vendor = Vendor(tmp_path)
    ask(vendor, mode="live")
    ask(vendor, mode="live")
    assert len(calls(tmp_path)) == 2
