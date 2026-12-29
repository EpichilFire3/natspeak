"""The public page: it says what the records say, stands alone, and holds nothing private. No paid call."""

# ruff: noqa: E501

import copy
import importlib.util
import json
import re
from html import unescape
from html.parser import HTMLParser
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SITE, SCRIPT = ROOT / "site/github-page", ROOT / "scripts/build_github_page.py"
spec = importlib.util.spec_from_file_location("build_github_page", SCRIPT)
page = importlib.util.module_from_spec(spec)
spec.loader.exec_module(page)

# The saved lines, read-backs and reports under out/ are not all part of the repo.
SAVED = [page.LINES, page.MORE, page.PAIRS]
RECORDS = SAVED + [ROOT / p for p in (*page.EVALS.values(), page.JUDGE_LOG, page.SARVAM_RESULT, page.ELEVEN_RESULT, page.CARD)]
RECORDS += [page.BENCH / name / "report/matched.csv" for name, *_ in page.RUNS]
HAVE_SAVED = all(p.exists() for p in SAVED)
needs_saved = pytest.mark.skipif(not HAVE_SAVED, reason="needs the saved lines and read-backs under out/")
needs_records = pytest.mark.skipif(not all(p.exists() for p in RECORDS), reason="needs the saved records under out/")
LINES = {x["id"]: x for x in page.all_lines()} if HAVE_SAVED else {}
HEARD = {x["id"]: x["sent"] for x in json.loads(page.LINES.read_text("utf-8"))} if HAVE_SAVED else {}
PAIRS = page.read_pairs() if HAVE_SAVED else {}
HTML = (SITE / "index.html").read_text("utf-8")
WRITTEN = [p for p in SITE.rglob("*") if p.is_file() and p.suffix != ".mp3"]


class Tags(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tags = []

    def handle_starttag(self, tag, attrs):
        self.tags.append((tag, dict(attrs)))


def all_tags():
    parser = Tags()
    parser.feed(HTML)
    return parser.tags


def tags(name):
    return [a for t, a in all_tags() if t == name]


@needs_records
def test_the_page_is_what_the_records_give(tmp_path):
    """A record that changes, or a page edited by hand, shows up here."""
    assert page.build(tmp_path).read_text("utf-8") == HTML
    assert (SITE / ".nojekyll").exists()


def shown():
    return list(page.SHOWN)


@needs_saved
def test_every_pair_on_the_page_has_both_clips_and_differs():
    assert [a["id"] for a in tags("article") if "pair" in a["class"].split()] == shown()
    for k in shown():
        p = PAIRS[k]
        assert p["text"] == p["before"]["text"] == LINES[k]["text"] and p["said"] == p["after"]["text"]
        assert p["before"]["read_back"].strip() and p["before"]["read_back"] != p["after"]["read_back"]
        for side in ("before", "after"):
            assert f'src="{p[side]["clip"]}"' in HTML
    assert all(a["aria-label"] and "controls" in a for a in tags("audio"))


def test_every_tab_has_its_section_and_every_card_one_heading():
    views = [a["id"] for a in tags("div") if a.get("class") == "view"]
    assert views == [k for k, *_ in page.NAV] == re.findall(r'href="#(\w+)"', re.search("<nav.*?</nav>", HTML, re.S).group(0))
    cards = re.findall(r'<article class="card.*?</article>', HTML, re.S)
    assert len(cards) == HTML.count("<article") and all(c.count("<h2>") == 1 for c in cards)
    ids = [a["id"] for t in ("div", "details", "article") for a in tags(t) if "id" in a]
    assert len(ids) == len(set(ids))


def test_small_tabs_name_only_parts_that_exist():
    for key in ("lang", "part", "side"):
        buttons = {a[f"data-{key}"] for a in tags("button") if f"data-{key}" in a}
        parts = {a[f"data-{key}"] for t in ("div", "article") for a in tags(t) if f"data-{key}" in a}
        assert buttons and buttons == parts
    # Without scripts everything is shown: only the controls that need them start hidden.
    assert {t for t, a in all_tags() if "hidden" in a} == {"div", "button"}
    assert all("data-tabs" in a or a.get("class") == "theme" for _, a in all_tags() if "hidden" in a)


def test_the_folder_holds_only_clips_of_shown_pairs():
    clips = {str(c.relative_to(SITE)) for c in SITE.glob("clips/*.mp3")}
    assert {a["src"] for a in tags("audio")} == clips == {f"clips/{k}-{s}.mp3" for k in page.SHOWN for s in ("before", "after")}


@needs_saved
def test_every_language_and_every_faulty_kind_is_covered():
    languages = [LINES[k]["language"][:2] for k in page.SHOWN]
    assert 12 <= len(languages) <= 16 and all(languages.count(x) >= 3 for x in page.LANGS)
    assert {LINES[k]["kind"] for k in page.SHOWN} == {"amount", "date", "time", "code", "quantity"}


@needs_saved
@pytest.mark.skipif(not page.AFTER.is_dir(), reason="site/wording is not built")
def test_a_natural_speech_clip_whose_text_did_not_change_is_the_one_the_listener_heard():
    for k in shown():
        if HEARD.get(k) == PAIRS[k]["said"]:
            (heard,) = page.AFTER.glob(f"{k}-*.mp3")
            assert (SITE / f"clips/{k}-after.mp3").read_bytes() == heard.read_bytes()


@needs_records
def test_every_saved_text_is_what_the_code_says_today(monkeypatch):
    for k, x in LINES.items():
        now = page.say(x["text"], x["language"])
        assert PAIRS[k]["said"] == now and PAIRS[k].get("after", {"text": now})["text"] == now, k
    monkeypatch.setattr(page, "say", lambda text, language: "other words")
    with pytest.raises(SystemExit, match="run --texts"):
        page.load()


@pytest.mark.parametrize("value, said", [
    ("₹1,500", "one and a half thousand rupees"), ("₹1,550", "one thousand five hundred and fifty rupees"),
    ("₹1,500.50", "one thousand five hundred rupees and fifty paise"), ("₹1.2 crore", "one crore twenty lakh rupees"),
    ("₹150", "one hundred and fifty rupees"), ("₹1,250", "one thousand two hundred and fifty rupees"), ("0.5", "zero point five"),
    ("10:30-11:30 AM", "ten thirty to eleven thirty in the morning"), ("AB-12", "A B dash, one two"),
    ("98201-45673", "nine eight two zero one, four five six seven three"),
])  # fmt: skip
def test_what_the_rules_on_the_page_say_is_what_the_code_does(value, said):
    kind = {"AB-12": "Your code is ", "98201-45673": "Call "}.get(value, "It is ")
    assert said in page.say(f"{kind}{value} today.", "en-IN")


def test_every_rule_has_an_example_in_every_language():
    section = re.search(r'<div class="view" id="style">.*?(?=<div class="view")', HTML, re.S).group(0)
    for one in re.findall(r"<article.*?</article>", section, re.S):
        assert set(re.findall(r'data-lang="(\w+)"', one)) == set(page.LANGS)


@needs_saved
def test_a_clip_of_an_older_text_stops_the_build():
    old = PAIRS["hi-w4"] | {"said": "something else"}
    with pytest.raises(SystemExit, match="older text"):
        page.side(old, "after", "")


FONTS = {"https://fonts.googleapis.com", "https://fonts.gstatic.com"}


def test_nothing_but_the_two_fonts_is_fetched_from_outside():
    links = [a.get("href") or a.get("src") for t in ("a", "link", "script", "audio", "img", "source") for a in tags(t)]
    ids = {a["id"] for t in ("div", "details", "section", "article") for a in tags(t) if "id" in a}
    outside = [link for link in links if "//" in link]
    assert len(outside) == 3 and {"/".join(link.split("/")[:3]) for link in outside} == FONTS
    for link in links:
        if link.startswith("#"):
            assert link[1:] in ids
        elif link not in outside:
            assert (SITE / link).is_file(), link
    for path in WRITTEN:
        text = path.read_text("utf-8").replace('xmlns="http://www.w3.org/2000/svg"', "")  # a name, not an address
        for link in outside:
            text = text.replace(link.replace("&", "&amp;"), "")
        assert not re.search(r"(?:https?:)?//[a-z]|@import|url\(", text), path.name


def test_nothing_private_or_out_of_place_is_said():
    """No home path, address or local path. Further words are read from a private file, where there is one."""
    extra = ROOT / "docs/private/page-banned-words.txt"  # one word a line, not part of the repo
    words = extra.read_text("utf-8").split() if extra.exists() else []
    if words:
        words.append(re.escape(Path.home().name))
    for path in [*WRITTEN, SCRIPT]:
        # "Voice agents" means software that talks to callers, and is the only allowed use of that word.
        text = re.sub(r"\bvoice agents?\b", "", path.read_text("utf-8"), flags=re.I)
        if words:
            assert not re.findall(r"\b(?:" + "|".join(words) + r")\w*", text, re.I), path.name
        assert not re.search(r"/home/|/Users/|/mnt/[a-z]/|[A-Za-z]:\\Users|\\\\wsl", text), path.name
        assert not re.search(r"[\w.]+@[\w-]+\.\w", text), path.name
        assert "\u2014" not in text and not re.search("[\U0001f300-\U0001faff]", text), path.name


def visible():
    """Every string a reader can see or a screen reader can say, one space between words."""
    body = re.sub(r"<(script|style)\b.*?</\1>", " ", HTML, flags=re.S)
    said = [a[k] for _, a in all_tags() for k in ("aria-label", "alt", "title", "content", "data-label") if a.get(k)]
    return re.sub(r"\s+", " ", unescape(re.sub(r"<[^>]+>", " ", body)) + " " + " ".join(said))


def small_fractions(text):
    """The counts "N of M" with M under 30."""
    found = re.finditer(r"\b\d+ (?:out )?of (?:the )?(\d[\d,]*)\b", text)
    return [m.group(0) for m in found if int(m.group(1).replace(",", "")) < page.ENOUGH]


def test_the_tabs_have_the_agreed_names_and_there_is_no_limits_tab():
    assert [name for _, name, _ in page.NAV] == ["Overview", "Before/After", "Numbers", "Friction", "Natural speech", "Decisions"]
    headings = re.findall(r"<h1>(.*?)</h1>", HTML)
    assert "Before/After" in headings and "Natural speech" in headings
    assert not re.search(r"before and after<|house.style", HTML + visible(), re.I)
    assert "Limits" not in visible() and visible().count("limits") == 1 and "limits of these results are listed in the project README" in visible()


def test_the_small_fraction_check_finds_what_it_should():
    text = "6 of 6 and 0 of 13 and 62 of the 76, 9 out of 9, 5 of 30, 1 of 1,000"
    assert small_fractions(text) == ["6 of 6", "0 of 13", "9 out of 9"]


def test_a_small_sample_is_never_a_figure_or_a_fraction():
    assert not small_fractions(visible())
    figures = [unescape(re.sub(r"<[^>]+>", " ", f)) for f in re.findall(r'<p class="fig">(.*?)</p>', HTML, re.S)]
    assert figures
    for f in figures:  # each names its sample: "of 1,200 values", "120 lines", "244 requests"
        sizes = re.findall(r"(?:\bof (\d[\d,]*)|(\d[\d,]*) (?:lines|requests))\b", f)
        assert sizes and all(int((a or b).replace(",", "")) >= page.ENOUGH for a, b in sizes), f
    with pytest.raises(SystemExit, match="in words"):
        page.fig("6 of 6", "sentences", 6)
    assert "small probes, not measurements" in visible()


def test_a_persons_listening_is_named_without_a_count():
    text = visible()
    assert not re.search(r"by ear|\blistener\b|dictation|typed right|too fast”|disputed", text, re.I)
    for section in ("overview", "measured", "friction"):
        view = re.search(rf'<div class="view" id="{section}">.*?(?=<div class="view"|</main>)', HTML, re.S).group(0)
        assert view.count(page.LISTENING) == 1
    assert not re.search(r"listening check", text.replace(page.LISTENING, ""), re.I)


@pytest.mark.parametrize("entry, words", [
    ((16, (16, 0, 0), None), "all"), ((23, (19, 4, 0), None), "most"), ((23, (12, 10, 1), None), "about half"),
    ((11, (3, 0, 8), None), "some"), ((19, (2, 17, 0), None), "a few"), ((13, (0, 13, 0), None), "none"),
])  # fmt: skip
def test_a_small_count_in_words(entry, words):
    assert page.how_often(entry) == words


def test_the_readme_holds_the_limits():
    text = (ROOT / "README.md").read_text("utf-8")
    assert text.count("\n## Limits\n") == 1
    limits = text.split("\n## Limits\n")[1].split("\n## ")[0]
    for part in ("one person", "not callers", "10 of 135", "not been benchmarked", "No real calls", "One voice", "Small probes", "40 of the 120"):
        assert part in limits, part


# ---------------------------------------------------------------- the numbers tab and the evaluation of 29 December

DATA = {"evals": {k: json.loads((ROOT / path).read_text("utf-8")) for k, path in page.EVALS.items()}}


def section(name):
    return re.search(rf'<div class="view" id="{name}">.*?(?=<div class="view"|</main>)', HTML, re.S).group(0)


def words_of(html):
    return re.sub(r"\s+", " ", unescape(re.sub(r"<[^>]+>", " ", html)))


def test_the_numbers_tab_rests_on_the_new_evaluation():
    numbers = section("measured")
    assert re.findall(r'data-part="(\w+)">[^<]', numbers) == ["score", "format", "form", "earlier"]
    ids = re.findall(r'<article class="card[^"]*" id="(m-[\w-]+)"', numbers)
    lines = ["m-lines"] if page.other_lines(DATA["evals"]["sarvam"]) else []
    assert ids == ["m-headline", "m-clock", "m-kinds", "m-names", "m-languages", "m-second", "m-speed", *lines, "m-form", "m-cost", "m-earlier"]
    new, old = numbers.split('id="m-earlier"')
    # The earlier benchmark keeps to its own tab.
    assert not re.search(r"bulbul:v3|eleven_v3|as words|read-back|benchmark", words_of(new).replace("Earlier benchmark", ""))
    assert "an earlier wording and not natural speech" in words_of(old)
    text = words_of(section("overview"))
    assert "no difference" in text and "clock times" in text and not re.search("older models|as words|read-back", text, re.I)


@needs_records
def test_every_difference_on_the_numbers_tab_is_in_the_records():
    """Each "D points, 95% interval L to H" is a comparison in a measures file, or one of the two in the judge log."""
    known = set()

    def walk(x):
        if isinstance(x, dict):
            if {"points", "lo", "hi"} <= set(x):
                known.add(page.interval(x))
            for y in x.values():
                walk(y)

    walk(DATA["evals"])
    log = (ROOT / page.JUDGE_LOG).read_text("utf-8")
    known |= {f"{d} points, 95% interval {lo} to {hi}" for d, lo, hi in re.findall(r"([+-][\d.]+) \[([+-][\d.]+),([+-][\d.]+)\]", log)}
    said = re.findall(r"\S+ points, 95% interval \S+ to [+-]?\d+\.\d", words_of(section("measured")))
    assert len(said) > 15 and set(said) <= known


def format_rows(kind):
    """The rows of one "By format" card, tags taken off: [examples, label, values, as written, natural speech, difference]."""
    one = re.search(rf'<article class="card" id="w-{kind}".*?</article>', HTML, re.S).group(0)
    rows = []
    for tr in re.findall(r"<tr><th scope=\"row\">.*?</tr>", one, re.S):
        head = re.search(r"<th.*?</th>", tr, re.S).group(0)
        rows.append([[unescape(x) for x in re.findall(r'<span lang="[\w-]+">(.*?)</span>', head)], words_of(re.search(r"<small>.*?</small>", head).group(0)).strip(),
                     *(words_of(td).strip() for td in re.findall(r"<td.*?</td>", tr, re.S))])
    return rows


# The groups, written here again so that a slip in the page's own list shows.
GROUPS = {
    ("time", 56): ("am_pm", "am_pm_dot", "clock_24"), ("code", 66): ("hyphens_2", "hyphens_4", "mixed_6", "mixed_9", "prefix_digits", "prefix_hyphen"),
    ("code", 32): (("plate_hyphens", "plate_solid", "plate_spaces"), ("long_10", "long_12", "long_14", "long_groups")),
}  # fmt: skip


@pytest.mark.parametrize("kind", ["time", "date", "amount", "phone", "code", "quantity"])
def test_every_figure_by_format_is_in_the_record(kind):
    record = {k.split()[1]: c for k, c in DATA["evals"]["sarvam"]["splits"]["written format"].items() if k.split()[0] == kind}
    counts = lambda tags: (sum(record[t]["n"] for t in tags), *(sum(record[t][v]["k"] for t in tags) for v in ("as_written", "natural")))  # noqa: E731
    allowed = {counts([t]) for t in record}
    for (of, _), tags in GROUPS.items():
        if of == kind:
            allowed |= {counts(g) for g in (tags if isinstance(tags[0], tuple) else (tags,))}
    if kind == "code":
        allowed.add(counts(["digits_4", "digits_3_3", "last_four"]))
    rows = format_rows(kind)
    assert sum(int(x[2]) for x in rows) == DATA["evals"]["sarvam"]["splits"]["kind"][kind]["n"] == 200
    big = [x for x in rows if int(x[2]) >= page.ENOUGH]
    for x in big:
        n, a, b = int(x[2]), *(int(y.split()[0]) for y in x[3:5])
        assert (n, a, b) in allowed, x
        assert [y.split()[1] for y in x[3:5]] == [f"{100 * k / n:.1f}%" for k in (a, b)]
    # Each single format with 30 or more has its own row, unless a group holds it, and the verdict is by its interval.
    for t, c in record.items():
        if c["n"] >= page.ENOUGH and t != "clock_24":
            (row,) = [x for x in big if int(x[2]) == c["n"] and x[3].split()[0] == str(c["as_written"]["k"])]
            assert row[5] == f"{page.outcome(c)} {page.interval(c)}"
    # A small one has words and no digit.
    for x in rows:
        if int(x[2]) < page.ENOUGH:
            assert set(x[3:5]) <= {"none", "a few", "some", "about half", "most", "all"} and x[5] == "few values"


def test_the_examples_by_format_are_in_the_set_under_that_tag():
    lines = [json.loads(x) for lang in page.LANGS for x in (ROOT / page.SET / f"{lang}.jsonl").read_text("utf-8").splitlines()]
    for kind, spec in page.FORMATS.items():
        rows = format_rows(kind)
        assert [x[1] for x in rows] == [label for label, *_ in spec]
        for (examples, *_), (_, tags, _) in zip(rows, spec, strict=True):
            assert examples
            for eg in examples:
                assert any(eg in x["text"] and any(t.endswith(f":{kind}:{tag}") for tag in tags) for x in lines for t in x["tags"]), eg


@pytest.mark.parametrize("path, new", [
    (("time clock_24", "as_written"), {"k": 10}), (("time am_pm",), {"hi": 1}), (("time day_part",), {"hi": -1}), (("date slash",), {"hi": -1}), (("amount round",), {"lo": 1}),
    (("amount paise",), {"hi": -1}), (("phone 5_5",), {"hi": -1}), (("code plate_spaces", "natural"), {"k": 0}), (("quantity whole", "natural"), {"k": 40}), (("quantity whole",), {"n": 124}),
])  # fmt: skip
def test_a_changed_format_stops_the_build(path, new):
    assert "w-time" in page.by_format(DATA)
    with pytest.raises(SystemExit):
        page.by_format(change("sarvam", "splits", "written format", *path, **new))


def test_the_rules_carry_their_measured_result():
    section_ = section("style")
    lines = re.findall(r'<p class="src">Measured, not heard: (.*?) <a href="#w-(\w+)">By format</a>', section_)
    assert [k for _, k in lines] == ["amount", "amount", "date", "time", "phone", "code"]
    splits = DATA["evals"]["sarvam"]["splits"]
    known = {(c["n"], c["as_written"]["k"], c["natural"]["k"], page.outcome(c)) for by in ("kind", "written format") for c in splits[by].values()}
    clock = [splits["written format"][f"time {t}"] for t in GROUPS["time", 56]]
    known.add((sum(c["n"] for c in clock), sum(c["as_written"]["k"] for c in clock), sum(c["natural"]["k"] for c in clock), page.BETTER))
    said = re.findall(r"(\d+) as written and (\d+) in natural speech, of (\d+) [^:]*: ([a-z ]+)\.", " ".join(x for x, _ in lines))
    assert len(said) == 7 and {(int(n), int(a), int(b), v) for a, b, n, v in said} <= known and all(int(n) >= page.ENOUGH for *_, n, _ in said)
    for title in ("A hyphen between two values is “to”", "Any other decimal is “point”"):
        assert page.rule_result(DATA["evals"]["sarvam"], title) == ""


def test_an_interval_that_reaches_zero_is_no_difference():
    assert page.outcome({"lo": -10.2, "hi": 0.0}) == page.outcome({"lo": 0.0, "hi": 3}) == page.SAME == "no difference"
    assert page.outcome({"lo": -2, "hi": -0.1}) == page.BETTER and page.outcome({"lo": 0.1, "hi": 2}) == page.WORSE
    assert page.signed(-0.04) == "0.0" and page.signed(2.5) == "+2.5"
    for row in re.findall(r"<tr>.*?</tr>", section("measured"), re.S):
        if hit := re.search(r"<b>(\D*?)</b><br><small>\S+ points, 95% interval (\S+) to ([+-]?[\d.]+)", row):
            lo, hi = float(hit.group(2)), float(hit.group(3))
            assert hit.group(1) == (page.BETTER if hi < 0 else page.WORSE if lo > 0 else page.SAME)


def change(which, *path, **new):
    d = copy.deepcopy(DATA)
    at = d["evals"][which]
    for key in path:
        at = at[key]
    at.update(new)
    return d


@pytest.mark.parametrize("which, path, new", [
    ("sarvam", ("headline",), {"result": "within noise"}),
    ("sarvam", ("headline",), {"hi": 0.5}),
    ("sarvam", ("names_and_addresses",), {"lo": 0.5}),
    ("sarvam", ("splits", "kind", "date"), {"hi": 0.5}),
    ("sarvam", ("splits", "kind", "amount"), {"lo": 0.5}),
    ("sarvam", ("splits", "kind", "code"), {"hi": -0.5}),
    ("sarvam", ("splits", "language", "en-IN"), {"hi": 0.5}),
    ("sarvam", ("splits", "speed", "0.7"), {"hi": -0.5}),
    ("sarvam", ("splits", "written format", "time clock_24", "natural"), {"k": 29}),
    ("sarvam", ("line_conditions", "phone", "judges", "kaggle-judge:whisper"), {"hi": -0.5}),
    ("eleven", ("headline",), {"hi": -0.5}),
    ("eleven", ("faults", "faults", "day and month swapped", "level1"), {"primary": 2}),
])  # fmt: skip
@needs_records
def test_a_changed_verdict_stops_the_build(which, path, new):
    assert "m-headline" in page.not_heard(DATA)
    with pytest.raises(SystemExit):
        page.not_heard(change(which, *path, **new))


def test_a_fault_of_form_that_comes_back_stops_the_build():
    assert "m-form" in page.how_said(DATA)
    with pytest.raises(SystemExit, match="Rewrite the card"):
        page.how_said(change("sarvam", "friction", "forms", 'English "rupees"', "level1", fault=5))


def test_the_other_lines_get_a_card_once_they_are_scored():
    gone = {"available": False, "reason": "not in the run"}
    none = change("sarvam", "line_conditions", wideband=gone, phone_bad=gone)["evals"]["sarvam"]
    assert page.other_lines(none) == ""
    # As the scorer writes them: no panel, the two free recognisers alone.
    judges = {k: v for k, v in none["line_conditions"]["phone"]["judges"].items() if k.startswith("kaggle")}
    line = {"panel": {"available": False, "reason": "no panel"}, "judges": judges}
    one = page.other_lines(change("sarvam", "line_conditions", wideband=line, phone_bad=gone)["evals"]["sarvam"])
    two = page.other_lines(change("sarvam", "line_conditions", wideband=line, phone_bad=line)["evals"]["sarvam"])
    assert [x.count('<th scope="row">') for x in (one, two)] == [4, 6] and "Bad phone line" in two and "Bad phone line" not in one


def test_it_is_small_enough():
    assert sum(p.stat().st_size for p in SITE.rglob("*") if p.is_file()) < 15_000_000


def test_a_number_that_left_its_record_stops_the_build(tmp_path, monkeypatch):
    (tmp_path / "record.md").write_text("Heard **266** of\n294 values.", "utf-8")
    monkeypatch.setattr(page, "ROOT", tmp_path)
    page.cite("record.md", "Heard 266 of 294")
    with pytest.raises(SystemExit, match="no longer says"):
        page.cite("record.md", "Heard 267 of 294")
    assert page.found("record.md", r"Heard (\d+) of (\d+)") == ("266", "294")
    with pytest.raises(SystemExit, match="no longer says"):
        page.found("record.md", r"Missed (\d+)")


@pytest.mark.parametrize("line, said", [
    ("hi-w1", "दो हज़ार तीन सौ चौरासी रुपये पचहत्तर पैसे"),
    ("mr-w2", "सहा लाख पंचवीस हजार रुपयांचे"),  # an ending written onto the value
    ("en-w5", "nine six two zero seven, four three one five eight"),  # the value ends the sentence and is repeated
    ("hi-w7", "डेढ़ लाख बोरियाँ"),
])  # fmt: skip
@needs_saved
def test_the_words_that_stand_for_the_value(line, said):
    x = LINES[line]
    assert page.spoken(x["text"], x["shown"], HEARD[line]) == said


@needs_saved
def test_clips_that_would_cost_too_much_are_refused(monkeypatch):
    monkeypatch.setattr(page, "CEILING_INR", 0.01)
    with pytest.raises(SystemExit, match="over half"):
        page.make_clips("before", None)
