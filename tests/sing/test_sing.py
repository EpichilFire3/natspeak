from dataclasses import replace

import numpy as np
import pytest
from scipy.signal import butter, sosfiltfilt
from typer.testing import CliRunner

from voice_ai.analysis.measures import f0_track
from voice_ai.cli import app
from voice_ai.contracts import Melody, Note, Timing, WordSpan
from voice_ai.quality.clicks import detect_clicks
from voice_ai.quality.loudness import measure_lufs, true_peak_dbfs
from voice_ai.sing.backing import backing
from voice_ai.sing.render import render
from voice_ai.sing.sargam import SargamError, midi_to_hz, parse_lyrics, parse_sargam
from voice_ai.sing.track import make_track, measure, snap_to_pauses, speak

HINDI = ("SR G P - | PM G R . | PG RG S -", "बारिश आई, चाय बनाओ, गीत सुना~ओ।", "hi-IN")
MARATHI = ("Sg m P - | Pm g R . | m gR S -", "पाऊस आला, मातीचा वास, गोड हा~ तास।", "mr-IN")


@pytest.fixture(scope="module", params=[(HINDI, "robot"), (HINDI, "smooth"), (MARATHI, "robot")],
                ids=["hi-robot", "hi-smooth", "mr-robot"])
def track(request, tmp_path_factory):
    (sargam, lyrics, language), preset = request.param
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("KIT_CACHE_DIR", str(tmp_path_factory.mktemp("cache")))
        return make_track(sargam, lyrics, language, 90, preset=preset), language


def pitches(melody, tonic=57):
    return [None if n.midi is None else n.midi - tonic for n in melody.notes]


# ---------------------------------------------------------------- sargam

def test_letters_octaves_and_bars():
    m = parse_sargam("S r R g | G m M P | d D n N | S' S, .", tonic_midi=57)
    assert pitches(m) == [*range(12), 12, -12, None]
    assert [n.start_beat for n in m.notes] == list(range(15)) and m.tonic_midi == 57


def test_holds_and_shared_beats():
    m = parse_sargam("S - RG S-R", tonic_midi=57)
    assert pitches(m) == [0, 2, 4, 0, 2]
    assert [n.beats for n in m.notes] == pytest.approx([2, 0.5, 0.5, 2 / 3, 1 / 3])
    assert m.total_beats == pytest.approx(4)


@pytest.mark.parametrize("line, says", [
    ("S X", "cannot read 'X'"), ("- S", "no note before"), ("S R | S R G m |", "has 2 beats, not 4"),
    (". .", "no notes"), ("'S", "cannot read"),
])
def test_bad_lines(line, says):
    with pytest.raises(SargamError, match=says):
        parse_sargam(line)


def test_tonic_suits_the_voice():
    for hz in (110, 220):
        m = parse_sargam("S P P P", voice_hz=hz)
        assert m.notes[1].midi == round(69 + 12 * np.log2(hz / 440))


def test_lyrics_map_in_order():
    lyric = parse_lyrics("चाय बना~ओ।", "hi-IN")
    assert lyric.text == "चाय बनाओ।" and lyric.syllables == ["चाय", "ब", "ना", "ओ"]
    assert [n.syllable for n in parse_sargam("S R G m P", lyric).notes] == [0, 1, 2, 2, 3]


def test_count_mismatch_names_both():
    with pytest.raises(SargamError, match="4 syllables but the melody has 3 notes"):
        parse_sargam("S R G", "चाय बनाओ")


def test_lyric_errors():
    with pytest.raises(SargamError, match="over the rest"):
        parse_sargam("S . R", "चाय~")
    with pytest.raises(SargamError, match="in words"):
        parse_lyrics("25 चाय", "hi-IN")
    with pytest.raises(SargamError, match="must follow"):
        parse_lyrics("~चाय", "hi-IN")


# ---------------------------------------------------------------- singing, measured from the audio

def test_on_key_and_on_beat(track):
    checks = track[0].checks
    assert checks["pitch_median_cents"] <= 25 and checks["pitch_worst_note_cents"] <= 25
    assert checks["onset_median_ms"] <= 30 and checks["onset_max_ms"] <= 30
    assert checks["inword_max_ms"] <= 30


def test_the_checks_can_fail(track):
    """The trackers are not told where the notes are: a wrong grid or a wrong key shows in full."""
    t, language = track
    late = measure(replace(t.sung, lead_s=t.sung.lead_s - 0.06), t.melody, t.text, language)
    assert late["onset_median_ms"] == pytest.approx(60, abs=12)
    assert late["inword_median_ms"] == pytest.approx(60, abs=12)
    sharp = t.melody.model_copy(update={"notes": [
        n if n.midi is None else n.model_copy(update={"midi": n.midi + 1}) for n in t.melody.notes]})
    off = measure(t.sung, sharp, t.text, language)
    assert off["pitch_median_cents"] == pytest.approx(100, abs=10)


@pytest.mark.parametrize("line, words", [("S - R G", "आ ओ ई"), ("S R - G", "आज एक आम"), ("S", "आ")])
def test_words_of_one_opening_vowel(tmp_path, monkeypatch, line, words):
    """No vowel can be measured inside such words: that check is empty and the song is still written."""
    monkeypatch.setenv("KIT_CACHE_DIR", str(tmp_path / "cache"))
    out = tmp_path / "x.wav"
    result = CliRunner().invoke(app, ["sing", line, words, "-o", str(out)])
    assert result.exit_code == 0, result.output
    assert out.stat().st_size > 10_000
    assert "inword_median_ms: not measured" in result.output and "inword_count: 0.0" in result.output


@pytest.mark.parametrize("line, tempo", [("S - R . | G P - -", 90), ("S R G P", 30)])
def test_held_notes_are_measured(tmp_path, monkeypatch, line, tempo):
    """Notes far longer than spoken syllables used to throw the tracker off by whole notes."""
    monkeypatch.setenv("KIT_CACHE_DIR", str(tmp_path))
    checks = make_track(line, "चाय बनाओ", tempo_bpm=tempo).checks
    assert checks["onset_median_ms"] <= 30 and checks["onset_max_ms"] <= 60
    assert checks["inword_median_ms"] <= 30 and checks["inword_max_ms"] <= 60


def test_mistakes_are_found_before_paying(monkeypatch):
    monkeypatch.setattr("voice_ai.sing.track.speak", lambda *a: pytest.fail("speech was bought"))
    with pytest.raises(ValueError, match="use robot or smooth"):
        make_track("S R G P", "चाय बनाओ", preset="foo")
    with pytest.raises(SargamError, match="4 syllables"):
        make_track("S R G", "चाय बनाओ")


def test_pauses_leave_the_words():
    """A vendor's character times can give a pause to the letters on either side of it."""
    sr = 16_000
    x = np.concatenate([np.zeros(1600), np.ones(4800), np.zeros(8000), np.ones(4800), np.zeros(1600)])
    x = (x * 0.3 * np.sin(np.arange(len(x)) * 0.1)).astype(np.float32)
    words = [WordSpan(text="अ", char_start=0, char_end=1, start=0.1, end=0.7),
             WordSpan(text="ब", char_start=2, char_end=3, start=0.7, end=1.2)]
    first, second = snap_to_pauses(Timing(words=words, source="t"), x, sr).words
    assert first.end == pytest.approx(0.4, abs=0.01) and second.start == pytest.approx(0.9, abs=0.01)


def test_clean_audio(track):
    t = track[0]
    assert detect_clicks(t.sung.audio, t.sung.sr).passed
    for audio in (t.sung.audio, t.mixed):
        assert np.isfinite(audio).all() and len(audio) == len(t.sung.audio)
        assert measure_lufs(audio, t.sung.sr) == pytest.approx(-16, abs=1)
        assert true_peak_dbfs(audio, t.sung.sr) <= -1
        assert abs(audio[0]) < 1e-3 and abs(audio[-1]) < 1e-3


def test_rest_is_silent_and_timing_matches(track):
    t = track[0]
    sung, m = t.sung, t.melody
    rest = next(n for n in m.notes if n.midi is None)
    a, b = (int((sung.lead_s + m.seconds(x)) * sung.sr) for x in (rest.start_beat, rest.start_beat + 0.5))
    assert np.abs(sung.audio[a:b]).max() < 1e-4
    starts = {}
    for n in m.notes:
        if n.midi is not None:
            starts.setdefault(n.syllable, sung.lead_s + m.seconds(n.start_beat))
    assert [s.nucleus_start for s in sung.timing.syllables] == pytest.approx(list(starts.values()))
    assert all(x.end <= y.start + 1e-6 for x, y in zip(sung.timing.syllables, sung.timing.syllables[1:],
                                                       strict=False))


def test_consonants_keep_their_length(tmp_path, monkeypatch):
    monkeypatch.setenv("KIT_CACHE_DIR", str(tmp_path))
    audio, sr, timing = speak("चाय बनाओ", "hi-IN", "synthetic")
    sung = render(audio, sr, timing, parse_sargam("S R G P", "चाय बनाओ", tempo_bpm=60, voice_hz=130))
    for before, after in zip(timing.syllables, sung.timing.syllables, strict=True):
        assert after.nucleus_start - after.start == pytest.approx(before.nucleus_start - before.start)
        assert after.end - after.nucleus_end == pytest.approx(before.end - before.nucleus_end)


def test_render_refuses_a_wrong_melody(tmp_path, monkeypatch):
    monkeypatch.setenv("KIT_CACHE_DIR", str(tmp_path))
    audio, sr, timing = speak("चाय बनाओ", "hi-IN", "synthetic")
    with pytest.raises(ValueError, match="sings 1 syllables but the audio has 4"):
        render(audio, sr, timing, parse_sargam("S", "चाय"))
    with pytest.raises(ValueError, match="needs a syllable"):
        render(audio, sr, timing, parse_sargam("S R G m"))


# ---------------------------------------------------------------- backing

def test_backing_is_on_the_grid_and_in_key():
    m = Melody(tempo_bpm=100, tonic_midi=57, notes=[Note(start_beat=0, beats=8, midi=57)])
    sr, lead = 24_000, 0.3
    x = backing(m, sr, int(5.5 * sr), lead)
    assert np.abs(x[: int(lead * sr)]).max() == 0
    drums = sosfiltfilt(butter(4, 2000, "highpass", fs=sr, output="sos"), x)  # the bass rings across beats
    for beat in range(8):
        at = int((lead + m.seconds(beat)) * sr)
        before, after = drums[at - 480 : at], drums[at : at + 480]
        assert np.mean(after**2) > 3 * np.mean(before**2)
    # After the kick has died away the first bass note is alone: Sa, two octaves or so below the voice.
    bass = x[int((lead + 0.35) * sr) : int((lead + 0.58) * sr)]
    _, hz = f0_track(bass, sr)
    assert np.median(hz[hz > 0]) == pytest.approx(float(midi_to_hz(45)), rel=0.02)
