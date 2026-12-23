import json
import os
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from voice_ai.audio import read_wav, sha256_file, write_wav
from voice_ai.cache.store import CacheDamaged, CacheMiss, CacheStore, cached_synth, request_hash
from voice_ai.cli import app
from voice_ai.config import Settings, get_settings
from voice_ai.contracts import SynthRequest, SynthResult, SynthStatus, Timing, WordSpan
from voice_ai.cost.guard import CostGuard, LedgerError, OverBudget, estimate_inr, load_prices, waive_caps

SR = 24000
SECRET = "sk-very-secret-value"
runner = CliRunner()


@pytest.fixture(autouse=True)
def clean_env(monkeypatch, tmp_path):
    """No keys, no .env and no real cache: each test starts in an empty folder."""
    for name in ("SARVAM_API_KEY", "ELEVENLABS_API_KEY", "GOOGLE_APPLICATION_CREDENTIALS", "KIT_CACHE_MODE",
                 "KIT_MAX_SPEND_INR", "KIT_MAX_CHARS_SARVAM", "KIT_MAX_CHARS_ELEVENLABS", "KIT_CACHE_DIR"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)


class FakeVendor:
    """Stands in for a vendor adapter; counts its calls."""

    name = "sarvam"
    models = ["bulbul:v3"]
    adapter_version = "7"
    code = 400

    def __init__(self, folder, status=SynthStatus.ok, detail=None):
        self.folder, self.status, self.detail, self.calls = folder, status, detail, 0

    def estimate_cost(self, req):
        return 0.5

    def synth(self, req):
        self.calls += 1
        result = SynthResult(request_hash="", status=self.status, error_detail=self.detail, latency_ms=12)
        if self.status is SynthStatus.ok:
            path = self.folder / "vendor.wav"
            path.parent.mkdir(parents=True, exist_ok=True)
            write_wav(path, np.linspace(-0.5, 0.5, SR), SR)
            raw = self.folder / "vendor.json"
            raw.write_text("{}")
            word = WordSpan(text="नमस्ते", start=0, end=1, char_start=0, char_end=6)
            result.audio_path, result.raw_response_path = path, raw
            result.sample_rate, result.duration_s = SR, 1.0
            result.provider_timing = Timing(source="fake", words=[word])
        elif self.status is SynthStatus.rejected:
            result.error_code = self.code
        return result


def req(text="नमस्ते", **kw):
    return SynthRequest(provider="sarvam", model="bulbul:v3", text=text, **kw)


def test_wav_round_trip_and_atomic_write(tmp_path):
    x = np.array([0.0, 0.25, -1.0, 1.0], np.float32)
    write_wav(tmp_path / "deep" / "a.wav", x, SR)
    y, sr = read_wav(tmp_path / "deep" / "a.wav")
    assert sr == SR and y.dtype == np.float32
    np.testing.assert_array_equal(x, y)
    with pytest.raises(ValueError, match="mono"):
        write_wav(tmp_path / "deep" / "a.wav", np.zeros((2, 2)), SR)
    assert [p.name for p in (tmp_path / "deep").iterdir()] == ["a.wav"]


def test_settings_defaults_and_env(monkeypatch, tmp_path):
    (tmp_path / ".env").write_text(f"SARVAM_API_KEY={SECRET}\nELEVENLABS_API_KEY=\n")
    monkeypatch.setenv("KIT_MAX_SPEND_INR", "5")
    s = get_settings()
    assert s.sarvam_api_key.get_secret_value() == SECRET
    assert s.elevenlabs_api_key is None
    assert (s.kit_cache_mode, s.kit_max_spend_inr, s.kit_max_chars_sarvam) == ("replay", 5, 30_000)
    assert SECRET not in repr(s) and SECRET not in str(s.model_dump())
    assert s.redact(f"bad key {SECRET}!") == "bad key [redacted]!"


def test_hash_covers_every_input_and_ignores_number_spelling():
    base = request_hash(req(params={"a": 1, "b": 2}), "1")
    assert base == request_hash(req(params={"b": 2.0, "a": 1.0}), "1")
    others = [
        request_hash(req("अलग", params={"a": 1, "b": 2}), "1"),
        request_hash(req(params={"a": 1, "b": 2}), "2"),
        request_hash(req(params={"a": 1, "b": 2.5}), "1"),
        request_hash(req(params={"a": 1, "b": 2}, language="mr-IN"), "1"),
        request_hash(req(params={"a": 1, "b": 2}, voice="x"), "1"),
        request_hash(req(params={"a": True, "b": 2}), "1"),
    ]
    assert len({base, *others}) == len(others) + 1


def test_replay_miss_names_the_hash_and_does_not_call(tmp_path):
    vendor = FakeVendor(tmp_path)
    with pytest.raises(CacheMiss, match=request_hash(req(), "7")):
        cached_synth(vendor, req(), CacheStore(tmp_path / "c", "replay"))
    assert vendor.calls == 0


def test_record_then_replay(tmp_path):
    vendor = FakeVendor(tmp_path)
    first = cached_synth(vendor, req(), CacheStore(tmp_path / "c", "record"))
    again = cached_synth(vendor, req(), CacheStore(tmp_path / "c", "record"))
    (tmp_path / "vendor.wav").unlink()
    replayed = cached_synth(vendor, req(), CacheStore(tmp_path / "c", "replay"))
    assert vendor.calls == 1
    assert first == again == replayed
    folder = tmp_path / "c" / "sarvam" / request_hash(req(), "7")
    assert {p.name for p in folder.iterdir()} == {"request.json", "response.json", "audio.wav", "raw.json"}
    assert replayed.provider_timing.audio_sha256 == sha256_file(replayed.audio_path)
    assert [p.name for p in folder.parent.iterdir()] == [folder.name]  # no temporary folders left


def test_cache_can_be_moved(tmp_path):
    cached_synth(FakeVendor(tmp_path), req(), CacheStore(tmp_path / "c", "record"))
    (tmp_path / "c").rename(tmp_path / "moved")
    got = cached_synth(FakeVendor(tmp_path), req(), CacheStore(tmp_path / "moved", "replay"))
    assert got.audio_path.is_relative_to(tmp_path / "moved") and got.audio_path.exists()


def test_live_always_calls_and_replaces(tmp_path):
    vendor, store = FakeVendor(tmp_path), CacheStore(tmp_path / "c", "live")
    cached_synth(vendor, req(), store)
    cached_synth(vendor, req(), store)
    assert vendor.calls == 2
    assert len(list((tmp_path / "c" / "sarvam").iterdir())) == 1


def test_rejected_replays_free_and_redacted(tmp_path, monkeypatch):
    monkeypatch.setenv("SARVAM_API_KEY", SECRET)
    vendor = FakeVendor(tmp_path, SynthStatus.rejected, f"pitch not supported; key {SECRET}")
    cached_synth(vendor, req(), CacheStore(tmp_path / "c", "record"))
    got = cached_synth(vendor, req(), CacheStore(tmp_path / "c", "replay"))
    assert got.status is SynthStatus.rejected and got.error_code == 400
    assert "pitch not supported" in got.error_detail
    assert not any(SECRET in p.read_text() for p in (tmp_path / "c").rglob("*") if p.is_file())
    assert CostGuard(tmp_path / "c" / "ledger.jsonl").totals() == (0.0, {"sarvam": 0})


def test_errors_are_not_cached_but_are_charged(tmp_path):
    vendor, store = FakeVendor(tmp_path, SynthStatus.error, "timeout"), CacheStore(tmp_path / "c", "record")
    for _ in range(2):
        assert cached_synth(vendor, req(), store).status is SynthStatus.error
    assert vendor.calls == 2
    assert CostGuard(tmp_path / "c" / "ledger.jsonl").totals() == (1.0, {"sarvam": 12})


@pytest.mark.parametrize("name, data", [("response.json", b"{"), ("audio.wav", b""), ("audio.wav", None)])
def test_damaged_entry_names_its_folder_and_is_not_rerecorded(tmp_path, name, data):
    vendor, store = FakeVendor(tmp_path), CacheStore(tmp_path / "c", "record")
    folder = cached_synth(vendor, req(), store).audio_path.parent
    (folder / name).write_bytes(data) if data is not None else (folder / name).unlink()
    with pytest.raises(CacheDamaged, match=folder.name):
        cached_synth(vendor, req(), store)
    assert vendor.calls == 1


def test_offline_provider_needs_no_cache_entry(tmp_path):
    vendor = FakeVendor(tmp_path)
    vendor.name = "synthetic"
    assert cached_synth(vendor, req(), CacheStore(tmp_path / "c", "replay")).status is SynthStatus.ok
    assert not (tmp_path / "c").exists()


def test_prices():
    assert estimate_inr("sarvam", "bulbul:v3", 10_000) == pytest.approx(30)
    assert estimate_inr("sarvam", "bulbul:v4-flash", 10_000) == pytest.approx(20)
    rate = load_prices()["usd_inr"]["rate"]
    assert estimate_inr("elevenlabs", "eleven_v3", 1000) == pytest.approx(0.08 * rate)
    assert estimate_inr("synthetic", "any", 10_000) == 0
    with pytest.raises(ValueError, match="no price"):
        estimate_inr("unknown", "m", 1)


def test_guard_blocks_before_the_call_on_the_running_total(tmp_path, monkeypatch):
    monkeypatch.setenv("KIT_MAX_CHARS_SARVAM", "10")
    vendor, store = FakeVendor(tmp_path), CacheStore(tmp_path / "c", "record")
    cached_synth(vendor, req("12345678"), store)
    with pytest.raises(OverBudget, match="11 .*cap 10"):
        cached_synth(vendor, req("abc"), store)
    assert vendor.calls == 1
    cached_synth(vendor, req("ab"), store)  # exactly at the cap is allowed
    with waive_caps():
        cached_synth(vendor, req("abc"), store)
    assert vendor.calls == 3


def test_guard_spend_cap(tmp_path):
    guard = CostGuard(tmp_path / "l.jsonl", max_spend_inr=10)
    guard.record("sarvam", "bulbul:v3", 100, 9.0)
    guard.check("google_chirp", 5, 1.0)
    with pytest.raises(OverBudget, match="INR 10.50"):
        guard.check("google_chirp", 5, 1.5)


def test_doctor_hides_keys(monkeypatch):
    monkeypatch.setenv("SARVAM_API_KEY", SECRET)
    result = runner.invoke(app, ["doctor"])
    assert result.exit_code == 0, result.output
    assert "SARVAM_API_KEY: present" in result.output
    assert "ELEVENLABS_API_KEY: absent" in result.output
    assert SECRET not in result.output


def test_doctor_reports_bad_settings(monkeypatch):
    monkeypatch.setenv("KIT_CACHE_MODE", "sometimes")
    result = runner.invoke(app, ["doctor"])
    assert result.exit_code == 1 and "settings" in result.output


def test_cli_synth_then_check(tmp_path):
    result = runner.invoke(app, ["synth", "नमस्ते दुनिया", "-o", "a.wav", "--param", "pitch=2"])
    assert result.exit_code == 0, result.output
    timing = Timing.model_validate(json.loads((tmp_path / "a.timing.json").read_text()))
    assert [w.text for w in timing.words] == ["नमस्ते", "दुनिया"]
    assert timing.audio_sha256 == sha256_file(tmp_path / "a.wav")
    runner.invoke(app, ["check", "a.wav"])
    assert (tmp_path / "quality.json").exists()


def test_cli_vendor_in_replay_fails_clearly():
    result = runner.invoke(app, ["synth", "नमस्ते", "-p", "sarvam"])
    assert result.exit_code == 1
    assert "no cached response for sarvam" in result.output


def test_cli_sing_help():
    result = runner.invoke(app, ["sing", "--help"])
    assert result.exit_code == 0 and "Sing lyrics to a line of sargam" in result.output


def test_settings_error_does_not_echo_values(monkeypatch):
    monkeypatch.setenv("KIT_MAX_SPEND_INR", SECRET)
    with pytest.raises(ValueError) as e:
        Settings()
    assert SECRET not in str(e.value)


def test_wav_bytes_do_not_depend_on_the_clock(tmp_path):
    x = np.linspace(-1, 1, 1000, dtype=np.float32)
    write_wav(tmp_path / "a.wav", x, SR)
    start = int(time.time())
    while int(time.time()) == start:  # a file timestamp has one-second steps
        time.sleep(0.02)
    write_wav(tmp_path / "b.wav", x, SR)
    assert (tmp_path / "a.wav").read_bytes() == (tmp_path / "b.wav").read_bytes()


@pytest.mark.parametrize("code", [400, 404, 422])
def test_request_refusals_are_cached(tmp_path, code):
    vendor, store = FakeVendor(tmp_path, SynthStatus.rejected, "no"), CacheStore(tmp_path / "c", "record")
    vendor.code = code
    cached_synth(vendor, req(), store)
    assert cached_synth(vendor, req(), store).error_code == code
    assert vendor.calls == 1


@pytest.mark.parametrize("code", [401, 402, 403, 407, 408, 429])
def test_account_refusals_are_not_cached(tmp_path, code):
    vendor, store = FakeVendor(tmp_path, SynthStatus.rejected, "no"), CacheStore(tmp_path / "c", "record")
    vendor.code = code
    assert cached_synth(vendor, req(), store).error_code == code
    cached_synth(vendor, req(), store)
    assert vendor.calls == 2
    with pytest.raises(CacheMiss):
        cached_synth(vendor, req(), CacheStore(tmp_path / "c", "replay"))


def test_missing_key_costs_nothing(tmp_path, monkeypatch):
    monkeypatch.setenv("KIT_CACHE_MODE", "record")
    result = runner.invoke(app, ["synth", "नमस्ते", "-p", "sarvam"])
    assert result.exit_code == 1 and "SARVAM_API_KEY" in result.output
    assert CostGuard(tmp_path / "cache" / "ledger.jsonl").totals() == (0.0, {"sarvam": 0})


def test_cli_align_warp_check(tmp_path):
    text = "नमस्ते दुनिया कैसे हो"

    def run(*args):
        result = runner.invoke(app, list(args))
        assert result.exit_code == 0, result.output
        return result.output

    run("synth", text, "-o", "a.wav")
    run("align", "a.wav", "-t", text, "-o", "al.json", "--textgrid", "a.TextGrid")
    assert "median 0.0 ms" in run("align", "a.wav", "-t", text, "-o", "al.json", "--score", "a.TextGrid")
    (tmp_path / "m.txt").write_text("नमस्ते [pause 600ms] दुनिया कैसे हो")
    run("warp", "a.wav", "--timing", "al.json", "--markup", "m.txt", "-o", "w.wav")
    assert len(json.loads((tmp_path / "w.joins.json").read_text())) == 2
    run("check", "w.wav")
    before, after = (len(read_wav(tmp_path / n)[0]) / SR for n in ("a.wav", "w.wav"))
    assert 0.5 < after - before < 0.65
    bad = runner.invoke(app, ["warp", "a.wav", "--timing", "al.json", "-m", "नमस्ते [pause xx]"])
    assert bad.exit_code == 1 and "at character" in bad.output


def test_cli_saaras_is_refused_in_replay(tmp_path):
    write_wav(tmp_path / "a.wav", np.zeros(SR), SR)
    result = runner.invoke(app, ["align", "a.wav", "-t", "घर", "--aligner", "saaras"])
    assert result.exit_code == 1 and "paid" in result.output


def test_cli_probe_refuses_an_over_cap_plan_up_front(tmp_path, monkeypatch):
    repo = Path(__file__).resolve().parents[2]
    monkeypatch.chdir(repo)  # the plan and test set live here
    monkeypatch.setenv("KIT_CACHE_MODE", "record")
    monkeypatch.setenv("KIT_CACHE_DIR", str(tmp_path / "c"))
    monkeypatch.setenv("KIT_MAX_SPEND_INR", "1")
    monkeypatch.setitem(Settings.model_config, "env_file", None)
    result = runner.invoke(app, ["probe", "--out", str(tmp_path / "p")])
    assert result.exit_code == 1 and "--yes" in result.output
    assert not (tmp_path / "c").exists() and not (tmp_path / "p").exists()


@pytest.mark.parametrize("raw", ["FAKEKEY123 ", "\nFAKEKEY123", "FAKE\nKEY123"])
def test_redact_handles_stray_whitespace_in_a_key(raw):
    s = Settings(_env_file=None, sarvam_api_key=raw)
    for shown in (raw, raw.strip(), repr(raw.encode())):
        assert "KEY123" not in s.redact(f"bad key {shown}!")


def test_concurrent_runs_share_one_cap(tmp_path):
    class Slow(FakeVendor):
        def synth(self, request):
            time.sleep(0.1)
            return super().synth(request)

    vendors, refused = [Slow(tmp_path / str(i)) for i in range(4)], []

    def run(i):
        guard = CostGuard(tmp_path / "c" / "ledger.jsonl", 100, {"sarvam": 10})
        try:
            cached_synth(vendors[i], req(f"abcdefg{i}"), CacheStore(tmp_path / "c", "record"), guard)
        except OverBudget:
            refused.append(i)

    threads = [threading.Thread(target=run, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(refused) == 3 and sum(v.calls for v in vendors) == 1


def test_a_killed_call_still_counts(tmp_path):
    class Killed(FakeVendor):
        def synth(self, request):
            os._exit(9)

    guard = CostGuard(tmp_path / "c" / "ledger.jsonl")
    pid = os.fork()
    if pid == 0:
        cached_synth(Killed(tmp_path), req(), CacheStore(tmp_path / "c", "record"), guard)
    os.waitpid(pid, 0)
    assert guard.totals() == (0.5, {"sarvam": 6})


def test_unwritable_ledger_stops_the_call(tmp_path):
    vendor, ledger = FakeVendor(tmp_path), tmp_path / "c" / "ledger.jsonl"
    ledger.mkdir(parents=True)  # cannot be opened for writing, even by root
    with pytest.raises(OSError):
        cached_synth(vendor, req(), CacheStore(tmp_path / "c", "record"), CostGuard(ledger))
    assert vendor.calls == 0


@pytest.mark.parametrize("cost", ["NaN", "-5", "Infinity", '"1"'])
def test_bad_ledger_amounts_are_refused(tmp_path, cost):
    ledger = tmp_path / "l.jsonl"
    ledger.write_text('\n{"provider": "sarvam", "chars": 1, "cost_inr": ' + cost + "}\n")
    with pytest.raises(LedgerError, match="l.jsonl, line 2"):
        CostGuard(ledger).check("sarvam", 1, 0)
    with pytest.raises(ValueError):
        CostGuard(tmp_path / "new.jsonl").reserve("sarvam", "m", 1, float("nan"))


def test_ledger_without_a_final_newline(tmp_path):
    ledger = tmp_path / "l.jsonl"
    ledger.write_text('{"provider": "sarvam", "chars": 5, "cost_inr": 1}')
    CostGuard(ledger).record("sarvam", "m", 1, 1)
    assert CostGuard(ledger).totals() == (2, {"sarvam": 6})


@pytest.mark.parametrize("detail, spent", [("not sent: bad pitch", 0), ("ConnectError: reset", 0.5)])
def test_only_unsent_errors_are_free(tmp_path, detail, spent):
    cached_synth(FakeVendor(tmp_path, SynthStatus.error, detail), req(), CacheStore(tmp_path / "c", "record"))
    assert CostGuard(tmp_path / "c" / "ledger.jsonl").totals()[0] == spent


def test_estimate_counts_billed_characters_like_the_dry_run(monkeypatch):
    from voice_ai.analysis.probe import run_probe
    from voice_ai.cli import _plan_calls, _totals

    monkeypatch.chdir(Path(__file__).resolve().parents[2])
    plan = Path("config/probe_plan.yaml")
    dry, rows = run_probe(plan, "unused", dry_run=True), _totals([c.request for c in _plan_calls(plan)])
    for name, chars in dry.chars.items():
        assert sum(v[1] for (p, _), v in rows.items() if p == name) == chars
        assert sum(v[2] for (p, _), v in rows.items() if p == name) == pytest.approx(dry.cost_inr[name])


def test_ledger_counts_billed_characters(tmp_path):
    vendor = FakeVendor(tmp_path)
    vendor.billed_chars = lambda request: 50
    cached_synth(vendor, req(), CacheStore(tmp_path / "c", "record"))
    assert CostGuard(tmp_path / "c" / "ledger.jsonl").totals()[1] == {"sarvam": 50}


def test_cli_errors_are_one_line(tmp_path):
    write_wav(tmp_path / "a.wav", np.zeros(SR), SR)
    (tmp_path / "bad.json").write_text('{"words": 3}')
    (tmp_path / "bad.yaml").write_text("a: [")
    for args in (["warp", "a.wav", "--timing", "bad.json", "-m", "घर"], ["estimate", "bad.yaml"],
                 ["align", "a.wav", "-t", " "], ["synth", "घर", "--param", "a=["]):
        result = runner.invoke(app, args)
        assert result.exit_code == 1
        assert result.output.startswith("error: ") and result.output.count("\n") == 1, result.output


def test_align_keeps_the_synth_timings(tmp_path):
    runner.invoke(app, ["synth", "घर", "-o", "a.wav"])
    before = (tmp_path / "a.timing.json").read_bytes()
    assert runner.invoke(app, ["align", "a.wav", "-t", "घर"]).exit_code == 0
    assert (tmp_path / "a.timing.json").read_bytes() == before and (tmp_path / "a.aligned.json").exists()
