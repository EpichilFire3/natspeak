"""Vendor adapters against answers shaped like the documented schemas (docs/vendors/). No network."""

import base64
import io
import json
import sys

import httpx
import numpy as np
import pytest
import respx
import soundfile as sf

from voice_ai.config import get_settings
from voice_ai.contracts import SynthRequest
from voice_ai.providers import elevenlabs, google_chirp, sarvam, sarvam_stt
from voice_ai.providers._http import MissingKey, VendorError
from voice_ai.providers.elevenlabs import ElevenLabsProvider, words_from_alignment
from voice_ai.providers.google_chirp import GoogleChirpProvider, ssml_with_breaks
from voice_ai.providers.registry import get_provider
from voice_ai.providers.sarvam import SarvamProvider
from voice_ai.providers.sarvam_stt import SarvamSTT, SttWord

from .conftest import KEY

TEXT = "नमस्ते, आप कैसे हैं?"
BAD_PITCH = {"error": {"request_id": "r1", "message": "pitch should be between -0.5 and 0.5",
                       "code": "invalid_request_error"}}


def b64(data):
    return base64.b64encode(data).decode()


def sent(route):
    return json.loads(route.calls.last.request.content)


def req(provider="sarvam", model="bulbul:v3", text=TEXT, **kw):
    return SynthRequest(provider=provider, model=model, text=text, **kw)


# --- Sarvam -----------------------------------------------------------------------------------------------


@respx.mock
@pytest.mark.parametrize("model", ["bulbul:v3", "bulbul:v4-flash"])
def test_sarvam_sends_params_unchanged(tmp_path, wav_bytes, model):
    route = respx.post(sarvam.URL).respond(json={"request_id": "r1", "audios": [b64(wav_bytes)]})
    r = SarvamProvider(tmp_path).synth(
        req(model=model, voice="simran", params={"pitch": 9, "loudness": -1, "pace": 1.2})
    )
    assert r.status == "ok" and r.sample_rate == 24_000 and r.duration_s == pytest.approx(0.1)
    assert r.provider_timing is None and r.cost_estimate > 0
    assert sent(route) == {
        "text": TEXT, "language_code": "hi-IN", "model": model, "speaker": "simran", "pitch": 9,
        "loudness": -1, "pace": 1.2, "speech_sample_rate": 24_000, "output_audio_codec": "wav",
    }
    assert route.calls.last.request.headers["api-subscription-key"] == KEY
    assert KEY not in r.raw_response_path.read_text("utf-8")


@respx.mock
def test_sarvam_decodes_raw_pcm_and_joins_parts(tmp_path):
    pcm = np.array([0, 16384, -16384], "<i2").tobytes()
    respx.post(sarvam.URL).respond(json={"request_id": None, "audios": [b64(pcm), b64(pcm)]})
    r = SarvamProvider(tmp_path).synth(req(output_format="pcm", params={"speech_sample_rate": 16_000}))
    assert r.sample_rate == 16_000 and r.duration_s == pytest.approx(6 / 16_000)


@respx.mock
def test_4xx_is_rejected_once_with_the_body_and_no_key(tmp_path, sleeps):
    body = BAD_PITCH | {"echo": KEY}
    route = respx.post(sarvam.URL).respond(400, json=body)
    r = SarvamProvider(tmp_path, sleep=sleeps.append).synth(req(params={"pitch": 9}))
    assert (r.status, r.error_code, r.audio_path) == ("rejected", 400, None)
    assert "pitch should be between" in r.error_detail and KEY not in r.error_detail
    assert route.call_count == 1 and sleeps == []


@respx.mock
def test_429_and_5xx_are_retried_with_backoff(tmp_path, wav_bytes, sleeps):
    route = respx.post(sarvam.URL)
    route.side_effect = [
        httpx.Response(429, headers={"retry-after": "7"}), httpx.Response(503),
        httpx.Response(200, json={"request_id": "r", "audios": [b64(wav_bytes)]}),
    ]
    assert SarvamProvider(tmp_path, sleep=sleeps.append).synth(req()).status == "ok"
    assert sleeps == [7.0, 2.0]


@respx.mock
@pytest.mark.parametrize(
    ("code", "status", "waits"), [(500, "error", [1.0]), (429, "rejected", [1.0, 2.0, 4.0])])
def test_retries_run_out(tmp_path, sleeps, code, status, waits):
    route = respx.post(sarvam.URL).respond(code, json=BAD_PITCH)
    r = SarvamProvider(tmp_path, sleep=sleeps.append).synth(req())
    assert (r.status, r.error_code) == (status, code)
    assert route.call_count == len(waits) + 1 and sleeps == waits


@respx.mock
def test_network_failure_is_an_error_and_not_retried(tmp_path, sleeps):
    route = respx.post(sarvam.URL).mock(side_effect=httpx.ReadTimeout("slow"))
    r = SarvamProvider(tmp_path, sleep=sleeps.append).synth(req())
    assert r.status == "error" and r.error_code is None and "ReadTimeout" in r.error_detail
    assert route.call_count == 1 and sleeps == []


@respx.mock
@pytest.mark.parametrize("body", [{}, {"audios": []}, {"audios": ["!!"]}, {"audios": [b64(b"junk")]}, []])
def test_unreadable_answers_are_errors(tmp_path, body):
    respx.post(sarvam.URL).respond(json=body)
    r = SarvamProvider(tmp_path).synth(req())
    assert r.status == "error" and "could not read the answer" in r.error_detail


@pytest.mark.parametrize(
    ("name", "variable"),
    [("sarvam", "SARVAM_API_KEY"), ("elevenlabs", "ELEVENLABS_API_KEY"),
     ("google_chirp", "GOOGLE_APPLICATION_CREDENTIALS")],
)
def test_missing_key_names_the_variable(monkeypatch, name, variable):
    monkeypatch.delenv(variable, raising=False)
    with pytest.raises(MissingKey, match=variable):
        get_provider(name).synth(req(name, "m"))


PROVIDERS = [
    ("sarvam", "SARVAM_API_KEY"), ("elevenlabs", "ELEVENLABS_API_KEY"), ("google_chirp", None),
]


def echo_key(request):
    h = request.headers
    key = h.get("api-subscription-key") or h.get("xi-api-key") or h["authorization"]
    return httpx.Response(403, json={"error": {"message": f"bad key {key}"}})


def make(name, tmp_path):
    return get_provider(name, out_dir=tmp_path, **({"token": KEY} if name == "google_chirp" else {}))


@respx.mock
@pytest.mark.parametrize("typed", [KEY, KEY + " ", f" {KEY}\n"])
@pytest.mark.parametrize(("name", "variable"), PROVIDERS)
def test_an_echoed_key_is_redacted(monkeypatch, tmp_path, name, variable, typed):
    if variable:
        monkeypatch.setenv(variable, typed)
    respx.post().mock(side_effect=echo_key)
    r = make(name, tmp_path).synth(req(name, "m"))
    assert r.error_code == 403 and KEY not in r.error_detail and "bad key" in r.error_detail


@respx.mock
def test_stt_redacts_a_key_typed_with_a_space(monkeypatch, tmp_path, wav_bytes):
    monkeypatch.setenv("SARVAM_API_KEY", KEY + " ")
    clip = tmp_path / "a.wav"
    clip.write_bytes(wav_bytes)
    respx.post().mock(side_effect=echo_key)
    with pytest.raises(VendorError) as e:
        SarvamSTT().transcribe(clip, "hi-IN")
    assert KEY not in str(e.value) and KEY not in e.value.detail


@respx.mock
@pytest.mark.parametrize("bad", ["abcde\n12345", "abcde 12345", "abcde\x0112345", "“abcde12345”"])
def test_a_malformed_key_is_refused_without_quoting_it(monkeypatch, tmp_path, bad):
    monkeypatch.setenv("SARVAM_API_KEY", bad)
    clip = tmp_path / "a.wav"
    clip.write_bytes(b"x")
    calls = (lambda: SarvamProvider(tmp_path).synth(req()), lambda: SarvamSTT().transcribe(clip, "hi-IN"))
    for call in calls:
        with pytest.raises(MissingKey, match="SARVAM_API_KEY") as e:
            call()
        assert "abcde" not in str(e.value) and "12345" not in str(e.value)


@respx.mock
def test_a_key_in_a_network_error_is_redacted(tmp_path):
    respx.post().mock(side_effect=httpx.ConnectError(f"failed with {KEY}"))
    assert KEY not in SarvamProvider(tmp_path).synth(req()).error_detail


@respx.mock
@pytest.mark.parametrize(
    ("name", "params"),
    [
        ("sarvam", {"pitch": float("nan")}), ("sarvam", {"output_audio_codec": "mulaw"}),
        ("elevenlabs", {"output_format": "ulaw_8000"}), ("elevenlabs", {"voice_settings": 5}),
        ("google_chirp", {"break_ms": "abc"}), ("google_chirp", {"break_ms": float("inf")}),
        ("google_chirp", {"breaks": [[99, 100]]}), ("google_chirp", {"audioEncoding": "PCM"}),
    ],
)
def test_a_parameter_we_cannot_send_is_an_error_not_a_rejection(tmp_path, name, params):
    route = respx.post()
    provider = make(name, tmp_path)
    request = req(name, "m", params=params)
    provider.estimate_cost(request)  # the cache calls this first, so it must not raise either
    r = provider.synth(request)
    assert r.status == "error" and r.error_code is None and "not sent" in r.error_detail
    assert route.call_count == 0


@respx.mock
@pytest.mark.parametrize("at", [2000, 2001, 2002])
def test_sarvam_joins_pieces_of_one_file(tmp_path, wav_bytes, at):
    whole = b64(wav_bytes)
    respx.post(sarvam.URL).respond(json={"audios": [whole[:at], whole[at:]]})
    assert SarvamProvider(tmp_path).synth(req()).duration_s == pytest.approx(0.1)


@respx.mock
def test_sarvam_joins_pieces_that_have_their_own_padding(tmp_path, wav_bytes):
    respx.post(sarvam.URL).respond(json={"audios": [b64(wav_bytes[:1000]), b64(wav_bytes[1000:])]})
    assert SarvamProvider(tmp_path).synth(req()).duration_s == pytest.approx(0.1)


@respx.mock
def test_sarvam_whole_files_must_share_a_sample_rate(tmp_path, wav_bytes):
    other = io.BytesIO()
    sf.write(other, np.zeros(800), 8000, format="WAV")
    route = respx.post(sarvam.URL).respond(json={"audios": [b64(wav_bytes), b64(wav_bytes)]})
    assert SarvamProvider(tmp_path).synth(req()).duration_s == pytest.approx(0.2)
    route.respond(json={"audios": [b64(wav_bytes), b64(other.getvalue())]})
    r = SarvamProvider(tmp_path).synth(req())
    assert r.status == "error" and "different sample rates" in r.error_detail


@respx.mock
def test_an_undecodable_answer_is_still_saved(tmp_path):
    respx.post(sarvam.URL).respond(json={"audios": [b64(b"junk")]})
    r = SarvamProvider(tmp_path).synth(req())
    assert r.status == "error"
    assert json.loads(r.raw_response_path.read_text("utf-8")) == {"audios": [b64(b"junk")]}


# --- Sarvam speech-to-text --------------------------------------------------------------------------------


@respx.mock
def test_stt_words(tmp_path, wav_bytes):
    clip = tmp_path / "a.wav"
    clip.write_bytes(wav_bytes)
    route = respx.post(sarvam_stt.URL).respond(json={
        "request_id": "r", "transcript": "नमस्ते, ठीक है", "language_code": "hi-IN",
        "words": [{"text": "नमस्ते,", "start": 0.1, "end": 0.52}, {"text": "ठीक", "start": None, "end": None},
                  {"text": "है", "start": 0.9, "end": 1.1}],
    })
    assert SarvamSTT().transcribe(clip, "hi-IN") == [SttWord("नमस्ते,", 0.1, 0.52), SttWord("है", 0.9, 1.1)]
    form = route.calls.last.request.content
    for value in (b"saaras:v4", b"hi-IN", b'name="timestamp_granularity"\r\n\r\nword', b'filename="a.wav"'):
        assert value in form


@respx.mock
def test_stt_failure_raises(tmp_path, wav_bytes, sleeps):
    clip = tmp_path / "a.wav"
    clip.write_bytes(wav_bytes)
    respx.post(sarvam_stt.URL).respond(403, json={"error": {"message": f"bad key {KEY}"}})
    with pytest.raises(VendorError) as e:
        SarvamSTT(sleep=sleeps.append).transcribe(clip, "hi-IN")
    assert e.value.code == 403 and KEY not in str(e.value)


# --- ElevenLabs -------------------------------------------------------------------------------------------


def alignment(entries, step=0.1):
    n = len(entries)
    return {
        "characters": list(entries),
        "character_start_times_seconds": [round(i * step, 3) for i in range(n)],
        "character_end_times_seconds": [round((i + 1) * step, 3) for i in range(n)],
    }


@respx.mock
def test_elevenlabs_request_and_timing(tmp_path, wav_bytes):
    url = elevenlabs.URL.format(voice="v1")
    route = respx.post(url__startswith=url).respond(json={
        "audio_base64": b64(wav_bytes), "alignment": alignment(TEXT), "normalized_alignment": None,
    })
    r = ElevenLabsProvider(tmp_path).synth(
        req("elevenlabs", "eleven_v3", voice="v1", params={"speed": 0.8, "seed": 3})
    )
    assert r.status == "ok" and r.provider_timing.audio_sha256
    assert sent(route) == {"text": TEXT, "model_id": "eleven_v3", "language_code": "hi", "seed": 3,
                           "voice_settings": {"speed": 0.8}}
    assert route.calls.last.request.url.params["output_format"] == "wav_24000"
    assert route.calls.last.request.headers["xi-api-key"] == KEY


def test_alignment_offsets_include_marks_and_exclude_punctuation():
    t = words_from_alignment(TEXT, alignment(TEXT))
    assert t.source == "elevenlabs-char" and t.warnings == []
    assert [w.text for w in t.words] == ["नमस्ते", "आप", "कैसे", "हैं"]
    for w in t.words:
        assert TEXT[w.char_start : w.char_end] == w.text
        assert (w.start, w.end) == pytest.approx((w.char_start * 0.1, w.char_end * 0.1))


def test_alignment_entries_may_group_or_split_marks():
    grouped = words_from_alignment("कैसे हैं", alignment(["कै", "से", " ", "हैं"]))
    assert [(w.start, w.end) for w in grouped.words] == [(0.0, 0.2), (0.3, 0.4)]
    split = words_from_alignment("\u095b है", alignment(["\u091c", "\u093c", " ", "ह", "ै"]))
    assert [(w.start, w.end) for w in split.words] == [(0.0, 0.2), (0.3, 0.5)] and split.warnings == []


def test_alignment_with_a_missing_word_is_marked():
    t = words_from_alignment("a bb c", alignment("a  c"))
    assert [w.interpolated for w in t.words] == [False, True, False]
    assert t.words[1].confidence == 0 and t.warnings


def test_alignment_with_uneven_lists_is_refused():
    with pytest.raises(ValueError, match="different lengths"):
        words_from_alignment("ab", alignment("ab") | {"character_end_times_seconds": [0.1]})


def spans(t):
    return {w.text: (round(w.start, 2), round(w.end, 2), w.interpolated) for w in t.words}


def test_alignment_recovers_after_a_long_omission():
    t = words_from_alignment("राम [whispers softly] घर गया", alignment("राम घर गया"))
    got = spans(t)
    assert got["राम"] == (0.0, 0.3, False)
    assert got["घर"] == (0.4, 0.6, False) and got["गया"] == (0.7, 1.0, False)
    assert got["whispers"][2] and got["softly"][2]
    assert 0.3 <= got["whispers"][0] <= got["softly"][0] <= 0.4


def test_alignment_survives_extra_entries():
    t = words_from_alignment("राम आम का काम", alignment("राम xका आम का काम"))
    assert spans(t) == {
        "राम": (0.0, 0.3, False), "आम": (0.8, 1.0, False), "का": (1.1, 1.3, False), "काम": (1.4, 1.7, False),
    }
    assert t.warnings == ["3 alignment entries did not match the text"]


def test_alignment_shares_a_gap_between_unmatched_words():
    got = spans(words_from_alignment("क 22 33 ख", alignment(["क", " ", "zzzz", " ", "ख"])))
    assert got["22"][2] and got["33"][2]
    assert got["क"][1] <= got["22"][0] <= got["22"][1] <= got["33"][0] <= got["33"][1] <= got["ख"][0]


def test_alignment_treats_runs_of_spaces_as_one():
    got = spans(words_from_alignment("राम" + " " * 15 + "घर", alignment("राम घर")))
    assert got == {"राम": (0.0, 0.3, False), "घर": (0.4, 0.6, False)}


@respx.mock
@pytest.mark.parametrize(
    "bad",
    [{"characters": ["a"]}, alignment(TEXT) | {"character_start_times_seconds": []}, "text",
     alignment("न") | {"character_start_times_seconds": [None]}],
)
def test_a_bad_alignment_keeps_the_audio(tmp_path, wav_bytes, bad):
    respx.post().respond(json={"audio_base64": b64(wav_bytes), "alignment": bad})
    r = ElevenLabsProvider(tmp_path).synth(req("elevenlabs", "eleven_v3"))
    assert r.status == "ok" and r.duration_s == pytest.approx(0.1) and r.audio_path.exists()
    assert r.provider_timing is None and "timings are unusable" in r.error_detail
    assert r.raw_response_path.exists()


# --- Google -----------------------------------------------------------------------------------------------


@respx.mock
def test_google_breaks_become_ssml(tmp_path, wav_bytes):
    route = respx.post(google_chirp.URL).respond(json={"audioContent": b64(wav_bytes)})
    text = "घर & बाहर"
    params = {"breaks": [[2, 600]], "pace": 0.9}
    r = GoogleChirpProvider(tmp_path, token="t").synth(
        req("google_chirp", "chirp3-hd", text=text, language="mr-IN", params=params)
    )
    assert r.status == "ok" and r.provider_timing is None
    assert sent(route) == {
        "input": {"ssml": '<speak>घर<break time="600ms"/> &amp; बाहर</speak>'},
        "voice": {"languageCode": "mr-IN", "name": "mr-IN-Chirp3-HD-Leda"},
        "audioConfig": {"audioEncoding": "LINEAR16", "speakingRate": 0.9},
    }
    assert route.calls.last.request.headers["authorization"] == "Bearer t"


@respx.mock
@pytest.mark.parametrize(
    ("text", "params", "ssml"),
    [
        ("हाँ, मैं घर, जाऊँगा", {}, "हाँ, मैं{600} घर, जाऊँगा"),
        ("मैं आज घर जाऊँगा", {}, "मैं आज घर{600} जाऊँगा"),
        ("नमस्ते", {}, "नमस्ते{600}"),
        ("राम, घर", {}, "राम{600}, घर"),
        ("हाँ, मैं घर", {"breaks": [[4, 200]]}, "हाँ,{200} मैं{600} घर"),
    ],
)
def test_google_break_ms_is_one_ssml_break_and_not_a_body_field(tmp_path, wav_bytes, text, params, ssml):
    route = respx.post(google_chirp.URL).respond(json={"audioContent": b64(wav_bytes)})
    request = req("google_chirp", "chirp3-hd", text=text, params={"break_ms": 600, **params})
    assert GoogleChirpProvider(tmp_path, token="t").synth(request).status == "ok"
    for ms in ("600", "200"):
        ssml = ssml.replace(f"{{{ms}}}", f'<break time="{ms}ms"/>')
    body = sent(route)
    assert body["input"] == {"ssml": f"<speak>{ssml}</speak>"}
    assert set(body) == {"input", "voice", "audioConfig"} and "break_ms" not in body["audioConfig"]


def test_google_zero_break_is_still_ssml():
    sent_input = GoogleChirpProvider(token="t")._input(req(text="राम घर", params={"break_ms": 0}))
    assert sent_input == {"ssml": '<speak>राम<break time="0ms"/> घर</speak>'}


def test_google_sign_in_names_the_extra(monkeypatch, tmp_path):
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(tmp_path / "a.json"))
    monkeypatch.setitem(sys.modules, "google", None)
    with pytest.raises(MissingKey, match="uv sync --extra google"):
        GoogleChirpProvider(tmp_path).synth(req("google_chirp", "m"))


def test_google_markup_and_plain_text():
    p = GoogleChirpProvider(token="t")
    assert p._input(req(params={"markup": "हाँ [pause long] जी"})) == {"markup": "हाँ [pause long] जी"}
    assert p._input(req()) == {"text": TEXT}
    pause = '<break time="5ms"/>'
    assert ssml_with_breaks("ab", [(2, 5), (0, 5)]) == f"<speak>{pause}ab{pause}</speak>"


# --- Live -------------------------------------------------------------------------------------------------


@pytest.mark.live
@pytest.mark.parametrize(
    ("name", "model", "variable"),
    [("sarvam", "bulbul:v3", "SARVAM_API_KEY"), ("sarvam", "bulbul:v4-flash", "SARVAM_API_KEY"),
     ("elevenlabs", "eleven_v3", "ELEVENLABS_API_KEY"),
     ("google_chirp", "chirp3-hd", "GOOGLE_APPLICATION_CREDENTIALS")],
)
def test_live_synth(tmp_path, name, model, variable):
    settings = get_settings()
    if settings.kit_cache_mode != "live" or not getattr(settings, variable.lower()):
        pytest.skip(f"needs KIT_CACHE_MODE=live and {variable}")
    r = get_provider(name, out_dir=tmp_path).synth(req(name, model))
    assert r.status == "ok", r.error_detail
    assert r.duration_s > 0.5


def test_a_short_placeholder_key_does_not_damage_audio(monkeypatch):
    from voice_ai.providers._http import redact

    monkeypatch.setenv("ELEVENLABS_API_KEY", "abc")
    monkeypatch.setenv("SARVAM_API_KEY", "a-real-length-key-123")
    body = '{"audio": "xxabcxx", "echo": "a-real-length-key-123"}'
    assert redact(body, min_length=12) == '{"audio": "xxabcxx", "echo": "[redacted]"}'
    assert "abc" not in redact("bad key abc")
