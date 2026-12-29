"""Failures and friction of made-up runs, the one-interval rule, the old runs' reports. No calls."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
from pathlib import Path

import pytest

from natspeak.adapt.bench_run import (
    UNSCORED,
    Channel,
    LineCondition,
    RunRow,
    _make_clip,
    load_meta,
    load_rows,
    score_from_transcripts,
    score_panel,
)
from natspeak.adapt.report import Difference, error_difference, interval_result, write_report
from natspeak.analysis import run_measures as M
from natspeak.bench.data import BenchItem
from natspeak.text.entities import match

ROOT = Path(__file__).resolve().parents[2]


def item(uid: str, language: str, marked: str, *spans: tuple[str, str], tags=()) -> BenchItem:
    """`marked` has each value in brackets; `spans` are their kinds and canonical values, in order."""
    text, found = "", []
    for i, part in enumerate(re.split(r"\[(.+?)\]", marked)):
        if i % 2:
            kind, value = spans[i // 2]
            end = len(text) + len(part)
            found.append({"kind": kind, "char_start": len(text), "char_end": end, "value": value})
        text += part
    return BenchItem(id=uid, language=language, text=text, spans=found, tags=list(tags))


# ---------------------------------------------------------------- one transcript at a time

OTP = ("en-IN", "Your OTP is [482193].", "code", "482193")
CALL = ("en-IN", "Call [98765 43210] now.", "phone", "9876543210")
PAY = ("en-IN", "Please pay [₹2,50,000] today.", "amount", "250000")
SMALL = ("en-IN", "Please pay [₹500] today.", "amount", "500")
WAIT = ("en-IN", "It takes [10] minutes.", "quantity", "10")
DUE = ("en-IN", "It is due on [07/02/2027].", "date", "2027-02-07")
AT = ("en-IN", "We open at [7:45 PM].", "time", "19:45")
CODE = ("hi-IN", "आपका कोड [4821] है।", "code", "4821")


@pytest.mark.parametrize("line, text, heard, shows", [
    (CALL, "Call 98765 4321 now.", False, {M.DROPPED}),
    (OTP, "Your OTP is 4821930.", False, {M.ADDED}),
    (OTP, "Your OTP is 428193.", False, {M.SWAPPED}),
    (OTP, "Your OTP is 482793.", False, {M.CHANGED}),
    (OTP, "Your OTP is ready.", False, {M.ABSENT}),
    (OTP, "Your OTP is 777.", False, {M.ABSENT}),  # over half of it wrong: no reading of this value
    (PAY, "Please pay 25,000 rupees today.", False, {M.MAGNITUDE}),
    (PAY, "Please pay two and a half crore rupees today.", False, {M.MAGNITUDE}),
    (PAY, "Please pay 2,70,000 rupees today.", False, {M.OTHER_VALUE}),
    (PAY, "Please pay today.", False, {M.ABSENT}),
    (SMALL, "Please pay 500 dollars today.", False, {M.OTHER_UNIT}),
    (SMALL, "Please pay 500 today.", True, {M.NO_UNIT}),
    (SMALL, "Please pay 500 rupees today.", True, set()),
    (WAIT, "It takes 10 days.", True, {M.OTHER_UNIT}),
    (WAIT, "It takes 10.", True, {M.NO_UNIT}),
    (WAIT, "It takes ten minutes.", True, set()),
    (DUE, "It is due on 2 July 2027.", False, {M.SWAPPED_DATE}),
    (DUE, "It is due on 07/02/2027.", False, {M.NO_MONTH}),
    (DUE, "It is due on 7 February.", False, {M.PART_OF_DATE}),
    (AT, "We open at 7:45.", False, {M.HALF_LOST}),
    (AT, "We open at 7:45 in the morning.", False, {M.HALF_WRONG}),
    (AT, "We open at 8:15 PM.", False, {M.OTHER_VALUE}),
    (CODE, "आपका कोड चार हज़ार आठ सौ इक्कीस है", True, {M.AS_NUMBER}),
    (CODE, "आपका कोड फोर एट टू वन है", True, {M.OTHER_LANGUAGE}),
    (CODE, "आपका कोड चार आठ दो एक है", True, set()),
])  # fmt: skip
def test_each_fault_is_read_from_the_transcript(line, text, heard, shows):
    language, marked, kind, value = line
    u = item("u", language, marked, (kind, value)).model_dump(mode="json")
    assert match(kind, value, text, language, strict=True).found is heard
    assert M.judge_faults(u, 0, text, heard)[0] == shows


def test_figures_cannot_show_how_a_code_was_said():
    u = item("u", CODE[0], CODE[1], CODE[2:]).model_dump(mode="json")
    assert M.judge_faults(u, 0, "आपका कोड 4821 है", True) == (set(), {M.AS_NUMBER, M.OTHER_LANGUAGE})


def test_eighteen_hundred_is_how_1800_is_said_and_no_fault():
    assert M._read_as_number("eighteen hundred four one nine") is False
    assert M._read_as_number("eight hundred four one nine") is True


def test_another_value_of_the_line_is_not_taken_for_this_one():
    u = item("u", "en-IN", "Pay [₹500] in [5] days.", ("amount", "500"), ("quantity", "5"))
    line = u.model_dump(mode="json")
    assert M.judge_faults(line, 0, "Pay in 5 days.", False)[0] == {M.ABSENT}  # not "500 heard as 5"
    assert M.judge_faults(line, 0, "Pay 50 rupees in 5 days.", False)[0] == {M.MAGNITUDE}


@pytest.mark.parametrize("want, got, counts, distance", [
    ("4821", "4821", {}, 0), ("4821", "421", {M.DROPPED: 1}, 1), ("4821", "48217", {M.ADDED: 1}, 1),
    ("4821", "8421", {M.SWAPPED: 1}, 2), ("4821", "4829", {M.CHANGED: 1}, 1),
    ("482193", "42193", {M.DROPPED: 1}, 1), ("AB12", "", {M.DROPPED: 4}, 4),
])  # fmt: skip
def test_the_alignment_names_and_counts_the_edits(want, got, counts, distance):
    found = M.edits(want, got)
    assert {k: n for k, n in found.items() if n} == counts and M._errors(found) == distance


def test_the_first_saying_is_the_one_measured():
    said = "The code is 4829. I repeat, 4821."
    assert M.first_saying("code", "4821", said).chars == "4829"
    assert M.closest_reading("phone", "9876543210", "+91 98765 43210").distance == 0


@pytest.mark.parametrize("test, text, answer", [
    (M.point_in_rupees, "twelve point five rupees", True),
    (M.point_in_rupees, "12.50 रुपये", True),
    (M.point_in_rupees, "बारह रुपये पचास पैसे", False),
    (M.point_in_rupees, "2.5 लाख", None),  # may stand for ढाई लाख
    (M.point_in_rupees, "दो दशमलव पांच लाख रुपए", True),
    (M.clock_word_twice, "दस बजकर तीस मिनट बजे", True),
    (M.clock_word_twice, "दहा वाजून तीस मिनिटे", False),
    (M.clock_word_twice, "10:30", None),
    (M.english_rupees, "सात हजार रुपीज", True),
    (M.english_rupees, "सात हजार रुपये", False),
    (M.english_rupees, "₹7,000", None),
])  # fmt: skip
def test_faults_of_form(test, text, answer):
    assert test(text) is answer


def test_a_fault_needs_two_judges_or_the_only_one_that_can_tell():
    shown = {"a": ({M.DROPPED, M.AS_NUMBER}, set()), "b": ({M.DROPPED}, {M.AS_NUMBER}),
             "c": ({M.CHANGED}, {M.AS_NUMBER})}
    assert M._settle(shown) == ({M.DROPPED, M.AS_NUMBER}, {M.AS_NUMBER})


# ---------------------------------------------------------------- whole made-up runs

PHONE = Channel.phone
JUDGES = ("whisper", "gemini", "voxtral")


def make_run(
    folder: Path, lines: list[BenchItem], said: dict, channels=(PHONE,), *, meta: dict | None = None,
    sent: dict | None = None, seconds: dict | None = None, line: dict | None = None,
    spans: dict | None = None, silent=(),
) -> Path:
    """A run scored by a panel of three. `said[line, version]` is a transcript, or one a judge, or by channel.
    `silent` holds (line, version) with no audio."""
    data = folder / "data"
    data.mkdir(parents=True)
    for language in {u.language for u in lines}:
        mine = [u.model_dump_json() for u in lines if u.language == language]
        (data / f"{language[:2]}.jsonl").write_text("\n".join(mine) + "\n", "utf-8")
    run = folder / "run"
    run.mkdir()
    meta = {"run_id": "r1", "created": "now", "split": "test", "loop_recognisers": [], "style": "v3",
            "synth_channel": "phone", "data": str(data), "line_voices": {}, "line_speeds": False,
            **(meta or {})}
    (run / "run.json").write_text(json.dumps(meta))
    who = {"provider": "acme", "model": "v1", "voice": "by-line" if meta["line_voices"] else "default"}
    rows, clips, traces, answers = [], [], [], {j: [] for j in JUDGES}
    for u in lines:
        for version in M.VERSIONS:
            made = (u.id, version) not in silent
            words = (sent or {}).get((u.id, version), u.text)
            took = (seconds or {}).get(version, 2.0) if made else None
            plan = {"level": int(version == "level1"), "text": words}
            attempt = {"plan": plan, "cost_inr": 0.0, "latency_ms": 0.0, "audio_path": None}
            record = who | {
                "utterance_id": u.id, "condition": version, "language": u.language, "error": None,
                "trace": {"attempts": [attempt], "chosen": 0 if made else None, "stop_reason": "passed"},
                "finished": "audio/x.flac" if made else None, "say_twice": False, "repeat_start_s": None,
                "duration_s": took, "simulated": False, "spans": (spans or {}).get((u.id, version), []),
            } | ({"line": line[u.id]} if line else {})
            traces.append(record)
            for channel in channels:
                clip = _make_clip(record, u, channel)
                rows += [RunRow(run_id="r1", utterance_id=u.id, language=u.language, **who, channel=channel,
                                condition=version, span_index=i, kind=s.kind, handled=True, correct=None,
                                duration_s=took, baseline_duration_s=2.0,
                                error=UNSCORED if made else "rejected: no")
                         for i, s in enumerate(u.spans)]
                if not made:
                    continue
                clips.append(clip)
                text = said[u.id, version]
                text = text[channel.value] if isinstance(text, dict) else text
                for j, t in zip(JUDGES, [text] * 3 if isinstance(text, str) else text, strict=True):
                    if t is not None:
                        answers[j].append({"id": clip["id"], "model": j, "text": t})
    dump = lambda xs: "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in xs)  # noqa: E731
    (run / "rows.jsonl").write_text(dump(r.model_dump(mode="json") for r in rows), "utf-8")
    (run / "clips.jsonl").write_text(dump(clips), "utf-8")
    (run / "traces.jsonl").write_text(dump(traces), "utf-8")
    copies = []
    for j in JUDGES:
        copy = folder / j
        copy.mkdir()
        for f in run.iterdir():
            (copy / f.name).write_bytes(f.read_bytes())
        (copy / "t.jsonl").write_text(dump(answers[j]), "utf-8")
        score_from_transcripts(copy, copy / "t.jsonl", j, strict=True)
        copies.append(copy)
    score_panel(run, copies)
    return run


OTP_RIGHT = "Your OTP is 482193."


def otps(n: int, tags=lambda i: ()) -> list[BenchItem]:
    return [item(f"u{i}", OTP[0], OTP[1], OTP[2:], tags=tags(i)) for i in range(n)]


def test_headline_faults_and_characters_of_a_run(tmp_path):
    bad = "Your OTP is 48219."
    said = {(f"u{i}", v): OTP_RIGHT for i in range(12) for v in M.VERSIONS}
    said["u0", "level0"] = bad  # all three drop a digit
    said["u1", "level0"] = [bad, "Your OTP is 48219.", OTP_RIGHT]  # two of three
    said["u2", "level0"] = [bad, OTP_RIGHT, OTP_RIGHT]  # one of three: heard, with thin agreement
    said["u3", "level0"] = [bad, "Your OTP is 482199.", OTP_RIGHT]  # both wrong, not in the same way
    said["u4", "level0"] = [None, None, OTP_RIGHT]  # two judges gave no answer
    m = M.measure(M.load(make_run(tmp_path, otps(12), said)))
    h = m["headline"]
    assert (h["n"], h["as_written"]["k"], h["natural"]["k"], h["resampled"]) == (12, 4, 0, "line")
    assert h["points"] == pytest.approx(-100 * 4 / 12) and h["hi"] < 0
    assert h["result"] == "natural speech is better"
    f = m["faults"]
    assert f["values"]["level0"] == {"n": 12, "missed": 4}
    assert f["faults"][M.DROPPED]["level0"]["primary"] == 2
    assert f["unsettled"][M.DIGITS_DIFFER]["level0"] == f["unsettled"][M.UNANSWERED]["level0"] == 1
    primary = sum(x["level0"]["primary"] for x in f["faults"].values())
    assert primary + sum(x["level0"] for x in f["unsettled"].values()) == 4  # each missed value once
    assert m["friction"]["agreement"]["level0"]["k"] == 1 and m["friction"]["agreement"]["level0"]["n"] == 8
    c = m["characters"]["code"]["level0"]
    # u0, u1 one character each for the middle judge; u3 one; u4 six, as two judges have none
    assert c["characters"] == 72 and c["middle_judge"] == pytest.approx(100 * 9 / 72)
    assert c["best_judge"] == pytest.approx(100 * 1 / 72)
    assert c["judges"]["whisper"]["errors"] == 4 + 6
    assert m["characters"]["phone"]["available"] is False


def test_sentences_are_resampled_when_every_line_names_one(tmp_path):
    lines = otps(24, lambda i: (f"shape:s{i // 2}", "0:code:digits_6"))
    said = {(u.id, v): OTP_RIGHT for u in lines for v in M.VERSIONS}
    said["u0", "level1"] = "Your OTP is ready."
    asked = {"line_voices": {"en-IN": ["asha", "ravi"]}, "line_speeds": True}
    run = make_run(tmp_path, lines, said, meta=asked,
                   line={u.id: {"voice": "asha" if i < 6 else "ravi", "speed": 0.7 if i % 2 else 1.3}
                         for i, u in enumerate(lines)})
    m = M.measure(M.load(run))
    assert (m["headline"]["resampled"], m["headline"]["units"]) == ("sentence", 12)
    assert m["headline"]["result"] == "within noise"
    s = m["splits"]
    assert s["written format"]["code digits_6"]["n"] == 24
    assert {k: d["n"] for k, d in s["voice"].items()} == {"asha": 6, "ravi": 18}
    assert {k: d["natural"]["k"] for k, d in s["speed"].items()} == {"0.7": 0, "1.3": 1}
    # the same figures, by the same rule, in the run's report
    text = write_report(run, run / "report").read_text("utf-8")
    assert "### Main result" in text and "McNemar" not in text and "sentences]" in text
    h = m["headline"]
    assert f"{h['points']:+.1f} [{h['lo']:+.1f}, {h['hi']:+.1f}] | 12 | within noise" in text
    assert (run / "report" / "main_result.csv").read_text().count("within noise") == 1

    # A line that has changed in the data folder keeps none of its tags.
    path = Path(load_meta(run)["data"]) / "en.jsonl"
    path.write_text(path.read_text("utf-8").replace("Your OTP is 482193.", "Your code is 48219.", 1), "utf-8")
    m = M.measure(M.load(run))
    assert m["lines_with_tags"] == 23 and m["headline"]["resampled"] == "line"


def test_a_run_without_tags_says_what_is_not_available(tmp_path):
    lines = otps(2)
    said = {(u.id, v): OTP_RIGHT for u in lines for v in M.VERSIONS}
    m = M.measure(M.load(make_run(tmp_path, lines, said)))
    for name in ("written format", "voice", "speed"):
        assert m["splits"][name]["available"] is False
    assert m["headline"]["result"].startswith("no verdict")  # two lines are too few to resample
    fr = m["friction"]
    assert [fr[k]["available"] for k in ("rate", "loss", "two_sayings")] == [False] * 3
    text = M.to_markdown(m)
    assert text.count("Not available:") >= 6 and "bad phone: not available" in text


def test_a_line_with_no_audio_counts_as_not_heard(tmp_path):
    lines = otps(3)
    said = {(u.id, v): OTP_RIGHT for u in lines for v in M.VERSIONS}
    m = M.measure(M.load(make_run(tmp_path, lines, said, silent={("u0", "level0"), ("u0", "level1")})))
    assert (m["headline"]["n"], m["headline"]["as_written"]["k"]) == (3, 1)
    assert m["faults"]["unsettled"][M.NO_AUDIO] == {"level0": 1, "level1": 1}
    assert m["friction"]["length"]["every line"]["n"] == 2


def test_a_pilot_run_gets_no_verdict_and_its_wording_is_named(tmp_path):
    lines = otps(12)
    said = {(u.id, v): OTP_RIGHT if v == "level1" else "Your OTP is." for u in lines for v in M.VERSIONS}
    run = M.load(make_run(tmp_path, lines, said))
    run.meta |= {"data": "data/bench", "style": "v1"}
    m = M.measure(run)
    assert m["headline"]["hi"] < 0 and m["headline"]["result"].startswith("no verdict, a pilot run")
    assert "values as words, style v1 0.0% (0/12)" in M.headline_text(m)


def test_names_are_apart_from_the_headline(tmp_path):
    u = item("u0", "en-IN", "Dear [Asha Rao], your OTP is [482193].", ("name", "Asha Rao"), OTP[2:])
    said = {("u0", "level0"): "Dear Ravi Shah, your OTP is 482193.", ("u0", "level1"): u.text}
    m = M.measure(M.load(make_run(tmp_path, [u], said)))
    assert (m["headline"]["n"], m["headline"]["as_written"]["k"]) == (1, 0)
    assert (m["names_and_addresses"]["n"], m["names_and_addresses"]["as_written"]["k"]) == (1, 1)


def test_length_rate_loss_and_the_other_judges_lines(tmp_path):
    lines = otps(2)
    bad = {"wideband": OTP_RIGHT, "phone": OTP_RIGHT, "phone_bad": "Your OTP is 48219."}
    said = {("u0", "level0"): bad, ("u0", "level1"): OTP_RIGHT, ("u1", "level0"): OTP_RIGHT,
            ("u1", "level1"): [OTP_RIGHT, "Your OTP is.", "Your OTP is."]}
    channels = (Channel.wideband, PHONE, LineCondition.phone_bad)
    rates = {(u, v): [{"span_index": 0, "rate": r, "rate_unit": "digits_s", "pause_before_ms": None}]
             for u in ("u0", "u1") for v, r in (("level0", 4.0), ("level1", 2.0))}
    full = make_run(tmp_path, lines, said, channels, seconds={"level0": 2.0, "level1": 3.0}, spans=rates,
                    sent={("u0", "level1"): "Your OTP is, four eight two, one nine three."})
    m = M.measure(M.load(full))
    size = m["friction"]["length"]
    assert size["every line"]["n"] == 2 and size["every line"]["seconds_ratio"] == 1.5
    only = size["lines with every value heard in both versions"]  # u1 was missed in natural speech
    assert (only["n"], only["words_as_written"], only["words_natural"]) == (1, 4, 9)
    assert m["friction"]["rate"] == {"digits_s": {"n": 1, "as_written": 4.0, "natural": 2.0}}
    lost = m["friction"]["loss"]["phone_bad"]
    assert lost["panel"]["level0"]["points"] == 50 == lost["whisper"]["level0"]["points"]
    assert m["friction"]["loss"]["phone"]["panel"]["level0"]["points"] == 0

    # The panel hears the phone line only; two copies of the whole run bring one judge each for the rest.
    phone = tmp_path / "phone"
    phone.mkdir()
    for name in ("run.json", "traces.jsonl"):
        (phone / name).write_bytes((full / name).read_bytes())
    for name in ("rows", "clips"):
        every = (full / f"{name}.jsonl").read_text("utf-8").splitlines()
        kept = [x for x in every if '"channel": "phone",' in x]
        (phone / f"{name}.jsonl").write_text("\n".join(kept) + "\n", "utf-8")
    alone = M.measure(M.load(phone, [tmp_path / "whisper", tmp_path / "gemini"]))
    assert alone["headline"] == m["headline"]
    bad_line = alone["line_conditions"]["phone_bad"]
    assert bad_line["panel"]["available"] is False
    assert {n: d["as_written"]["k"] for n, d in bad_line["judges"].items()} == {"whisper": 1, "gemini": 1}
    assert alone["friction"]["loss"]["phone_bad"]["whisper"]["level0"]["points"] == 50
    assert "panel" not in alone["friction"]["loss"]["phone_bad"]


def test_the_two_sayings_of_a_repeated_value(tmp_path):
    lines = otps(4)
    twice = "Your OTP is, four eight two, one nine three. I repeat, four eight two, one nine three."
    said = {(u.id, "level0"): OTP_RIGHT for u in lines}
    said |= {("u0", "level1"): "Your OTP is 482193. I repeat 482193.",
             ("u1", "level1"): "Your OTP is 482193. I repeat 482198.",
             ("u2", "level1"): "Your OTP is 482193. I repeat.",
             ("u3", "level1"): ["Your OTP is 482193. I repeat 482193.", "Your OTP is 482193 482193.",
                                "Your OTP is 482193. I repeat 482198."]}
    m = M.measure(M.load(make_run(tmp_path, lines, said, sent={(u.id, "level1"): twice for u in lines})))
    s = m["friction"]["two_sayings"]
    assert s["n"] == 4 and s["values"] == {"agree": 1, "differ": 1, "one saying not found": 1,
                                           "judges do not settle it": 1}
    assert s["judges"]["gemini"]["cannot tell"] == 1


def test_two_repeated_values_in_one_line_are_told_apart():
    u = item("u", "en-IN", "Call [98765 43210] about code [4821].", ("phone", "9876543210"), ("code", "4821"))
    line = u.model_dump(mode="json")
    order = M.repeated_spans(line, f"{u.text} I repeat, x. I repeat, y.")
    assert order == [0, 1] and M.repeated_spans(line, u.text) == []
    assert M.repeated_spans(line, f"{u.text} I repeat, x.") is None
    said = "Call 9876543210 about code 4821. I repeat, 9876543210. I repeat, 4829."
    assert M.two_sayings(line, order, said) == {0: "agree", 1: "differ"}


def test_forms_and_unit_faults_of_heard_values_are_counted(tmp_path):
    lines = [item("u0", "hi-IN", "कृपया [₹12.50] दें।", ("amount", "12.50")),
             item("u1", "hi-IN", "दुकान [सुबह 10:30 बजे] खुलेगी।", ("time", "10:30")),
             item("u2", "en-IN", "It takes [10] minutes.", ("quantity", "10"))]
    said = {("u0", "level0"): "कृपया बारह दशमलव पांच शून्य रुपीज दें",
            ("u0", "level1"): "कृपया बारह रुपये पचास पैसे दें",
            ("u1", "level0"): "दुकान सुबह दस बजकर तीस मिनट बजे खुलेगी",
            ("u1", "level1"): "दुकान सुबह दस बजकर तीस मिनट पर खुलेगी",
            ("u2", "level0"): "It takes 10 days.", ("u2", "level1"): "It takes 10 minutes."}
    m = M.measure(M.load(make_run(tmp_path, lines, said)))
    assert m["headline"]["as_written"]["k"] == 0  # all were heard: these are frictions
    for name in ('"point" in rupees', "clock word said twice", 'English "rupees"'):
        form = m["friction"]["forms"][name]
        assert (form["level0"]["n"], form["level0"]["fault"]) == (1, 1), name
        assert (form["level1"]["fault"], form["level1"]["clean"]) == (0, 1), name
    unit = m["faults"]["faults"][M.OTHER_UNIT]
    assert (unit["level0"]["heard"], unit["level0"]["primary"], unit["level1"]["heard"]) == (1, 0, 0)


def test_what_cannot_be_measured_is_refused(tmp_path):
    lines = otps(1)
    run = make_run(tmp_path, lines, {("u0", v): OTP_RIGHT for v in M.VERSIONS})
    other = tmp_path / "whisper" / "run.json"
    other.write_text(other.read_text().replace('"r1"', '"r2"'))
    with pytest.raises(ValueError, match="not a copy"):
        M.load(run, [tmp_path / "whisper"])
    with pytest.raises(ValueError, match="one recogniser"):
        M.load(run, [run])
    path = tmp_path / "gemini" / "rows.jsonl"
    path.write_text(path.read_text("utf-8").replace('"error": null', f'"error": "{UNSCORED}"'), "utf-8")
    with pytest.raises(ValueError, match="not scored"):
        M.load(tmp_path / "gemini")


def test_the_command_writes_both_files(tmp_path, capsys):
    spec = importlib.util.spec_from_file_location("eval_measures", ROOT / "scripts" / "eval_measures.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    run = make_run(tmp_path, otps(1), {("u0", v): OTP_RIGHT for v in M.VERSIONS})
    before = load_rows(run)
    assert script.main([str(run)]) == 0
    assert "n = 1" in capsys.readouterr().out
    assert json.loads((run / "report" / "measures.json").read_text("utf-8"))["headline"]["n"] == 1
    assert (run / "report" / "measures.md").read_text("utf-8").startswith("# Failures and friction: acme v1")
    assert load_rows(run) == before
    assert script.main([str(tmp_path)]) == 1


# ---------------------------------------------------------------- the winning rule, and the old runs


def test_the_interval_alone_decides():
    d = error_difference((f"s{i}", i < 15, False) for i in range(20))
    assert (d.n, d.written, d.natural, d.units, d.points) == (20, 15, 0, 20, -75.0)
    assert interval_result(d) == "natural speech is better"
    assert interval_result(d, "values as words, style v1") == "values as words, style v1 is better"
    assert interval_result(Difference(100, 5, 15, 0.01, 0.2, 40)) == "as written is better"
    assert interval_result(Difference(100, 5, 6, 0.0, 0.03, 40)) == "within noise"  # it touches zero
    assert interval_result(Difference(100, 50, 0, -0.6, -0.4, 9)).startswith("no verdict")


def test_lines_of_one_sentence_widen_the_interval():
    lines = [(i, i < 20) for i in range(80)]
    apart = error_difference((f"line{i}", bad, False) for i, bad in lines)
    together = error_difference((f"sentence{i // 4}", bad, False) for i, bad in lines)
    assert apart.points == together.points and together.hi - together.lo > 1.5 * (apart.hi - apart.lo)


# Digests of every file `write_report` made for the finished runs before the one-interval rule was added,
# without the hand-written notes.md that the report copies in.
OLD_REPORTS = {
    "test-sarvam": "4cc516c72662ea3dd0bddc8fbf4e0bc7cafd982e7156c6292500c68a2923fb9e",
    "test-sarvam-v4flash": "70a11bdb4ddbc9f57cddab951c440faec7105c5adce0a9754cc9b2d75cea302b",
    "test-eleven-v3": "ec6384427e8f6a7f751399013c15a93bd19a32dcf067b26abe766531c48afb31",
    "test-eleven-v4": "8e5479dc003ea9d3e6a20792f2941c246b94b05b6237201a0bac615858b66111",
}


@pytest.mark.parametrize("name", OLD_REPORTS)
def test_the_old_runs_reports_are_unchanged(tmp_path, monkeypatch, name):
    source = ROOT / "out" / "bench" / name
    if not (source / "rows.jsonl").exists():
        pytest.skip("the finished runs are not on this machine")
    monkeypatch.chdir(ROOT)  # run.json names the judges' folders from here
    (tmp_path / "run").mkdir()
    for f in source.iterdir():
        if f.name != "notes.md":
            (tmp_path / "run" / f.name).symlink_to(f)
    write_report(tmp_path / "run", tmp_path / "report")
    digest = hashlib.sha256()
    for f in sorted((tmp_path / "report").iterdir()):
        digest.update(f.name.encode() + b"\0" + f.read_bytes())
    assert digest.hexdigest() == OLD_REPORTS[name]
