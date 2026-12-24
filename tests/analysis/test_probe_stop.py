"""The probe stops at an account refusal, and refused calls cost nothing. No network."""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from voice_ai.analysis.probe import StudyGuard, collect, load_plan, ordered_calls, run_probe
from voice_ai.cache.store import CacheStore
from voice_ai.cli import app
from voice_ai.config import Settings
from voice_ai.contracts import SynthResult, SynthStatus
from voice_ai.cost.guard import CostGuard, OverBudget
from voice_ai.providers._http import VendorError
from voice_ai.providers.registry import get_provider

REPO = Path(__file__).resolve().parents[2]
PLAN = REPO / "config" / "probe_plan.yaml"


@pytest.fixture(autouse=True)
def no_keys(monkeypatch, tmp_path):
    monkeypatch.setitem(Settings.model_config, "env_file", None)
    monkeypatch.setenv("KIT_CACHE_DIR", str(tmp_path / "c"))


class Refuses:
    """Refuses every request with `code`."""

    name, models, adapter_version = "sarvam", ["bulbul:v3"], "test"

    def __init__(self, code):
        self.code, self.calls = code, 0

    def estimate_cost(self, req):
        return 0.01

    def synth(self, req):
        self.calls += 1
        return SynthResult(request_hash="", status=SynthStatus.rejected, error_code=self.code,
                           error_detail="No credits available.")


@pytest.fixture
def vendor(monkeypatch):
    def install(code):
        made = Refuses(code)
        monkeypatch.setattr("voice_ai.providers.registry.get_provider", lambda name, **kw: made)
        return made
    return install


@pytest.mark.parametrize("code", [401, 402, 403, 429])
def test_an_account_refusal_stops_the_probe(tmp_path, vendor, code):
    refuses = vendor(code)
    with pytest.raises(RuntimeError, match=f"sarvam answered HTTP {code}: No credits available"):
        run_probe(PLAN, tmp_path / "out", store=CacheStore(tmp_path / "c", "record"))
    assert refuses.calls == 1
    assert CostGuard(tmp_path / "c/ledger.jsonl").totals()[0] == 0
    assert not list((tmp_path / "out").iterdir())  # an earlier run's results are not replaced


def test_the_command_says_why_it_stopped(tmp_path, vendor, monkeypatch):
    refuses = vendor(402)
    monkeypatch.chdir(REPO)  # the plan and the test set live here
    monkeypatch.setenv("KIT_CACHE_MODE", "record")
    result = CliRunner().invoke(app, ["probe", "--yes", "--out", str(tmp_path / "out")])
    assert result.exit_code == 1 and refuses.calls == 1
    assert "error: the probe stopped" in result.output and "HTTP 402" in result.output


def test_a_refused_parameter_does_not_stop_the_probe(tmp_path, vendor):
    refuses = vendor(400)
    summary = run_probe(PLAN, tmp_path / "out", store=CacheStore(tmp_path / "c", "record"), charts=False)
    assert refuses.calls > 1 and summary.csv_path.exists()


def test_the_study_stops_transcribing_at_an_account_refusal(tmp_path):
    class Recogniser:
        calls = 0

        def transcribe(self, path, language):
            self.calls += 1
            raise VendorError("No credits available.", 402)

    calls = [c for c in ordered_calls(load_plan(PLAN).study, "sarvam") if c.section == "value"][:3]
    for c in calls:
        c.request.provider, c.request.model = "synthetic", "synthetic-v1"
    ears, said = Recogniser(), []
    records = collect(calls, {"synthetic": get_provider("synthetic", out_dir=tmp_path)},
                      CacheStore(tmp_path / "c", "replay"), None, ears, log=said.append)
    assert [r["status"] for r in records] == ["ok"] * 3
    assert ears.calls == 1 and any("stop" in s and "402" in s for s in said)


def test_a_call_the_shared_cap_refuses_is_not_logged_as_spent(tmp_path):
    shared = CostGuard(tmp_path / "shared.jsonl", max_spend_inr=1.0)
    guard = StudyGuard(tmp_path / "own.jsonl", shared, {"sarvam": 100.0}, {})
    for _ in range(3):
        with pytest.raises(OverBudget):
            guard.reserve("sarvam", "bulbul:v3", 100, 2.0)
    assert guard.spent().get("sarvam", (0, 0.0)) == (0, 0.0)
    assert guard.own.totals()[0] == shared.totals()[0] == 0
    guard.settle(guard.reserve("sarvam", "bulbul:v3", 10, 0.5), "sarvam", "bulbul:v3", 10, 0.5, "ok")
    assert guard.spent() == {"sarvam": (10, 0.5)}


def test_a_call_the_vendor_refuses_costs_nothing_in_either_ledger(tmp_path):
    from voice_ai.cache.store import cached_synth

    shared = CostGuard(tmp_path / "shared.jsonl")
    guard = StudyGuard(tmp_path / "own.jsonl", shared, {}, {})
    call = ordered_calls(load_plan(PLAN).study, "sarvam")[0]
    cached_synth(Refuses(402), call.request, CacheStore(tmp_path / "c", "record"), guard)
    assert guard.spent() == {"sarvam": (0, 0.0)} and shared.totals()[0] == 0
