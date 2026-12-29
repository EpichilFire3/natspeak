"""ElevenLabs text-to-speech with character timings. Schema: docs/vendors/elevenlabs.md."""

from __future__ import annotations

import base64
import math
import re
import unicodedata
from collections.abc import Iterable
from difflib import SequenceMatcher
from itertools import accumulate, groupby, pairwise
from urllib.parse import quote

import httpx

from natspeak.config import get_settings
from natspeak.contracts import SynthRequest, Timing, WordSpan

from ._common import words_in
from ._http import HttpProvider, decode_audio, require_key

URL = "https://api.elevenlabs.io/v1/text-to-speech/{voice}/with-timestamps"
DEFAULT_VOICE = "21m00Tcm4TlvDq8ikWAM"  # the voice id used in the API reference's own examples
_FORMAT = {"wav": "wav_24000", "pcm": "pcm_24000", "mp3": "mp3_44100_128"}
_VOICE_SETTINGS = {"stability", "use_speaker_boost", "similarity_boost", "style", "speed", "clone_strength"}


def _flatten(parts: Iterable[str]) -> tuple[str, list[int]]:
    """Join `parts`, decomposed and with runs of white space as one space; also give each character's part."""
    flat, owner = [], []
    for i, part in enumerate(parts):
        for ch in unicodedata.normalize("NFD", part):
            if ch.isspace():
                ch = " "
                if flat and flat[-1] == " ":
                    continue
            flat.append(ch)
            owner.append(i)
    return "".join(flat), owner


def words_from_alignment(text: str, alignment: dict) -> Timing:
    """Turn per-character times into word times, with offsets into `text`.

    The whole alignment is compared with the whole text, so characters missing from either side do not shift
    the words after them. An entry may hold several code points (a letter with its combining marks). A word
    with fewer than half its characters matched is placed between its neighbours and marked `interpolated`.
    """
    chars = alignment["characters"]
    starts = alignment["character_start_times_seconds"]
    ends = alignment["character_end_times_seconds"]
    if not len(chars) == len(starts) == len(ends):
        raise ValueError("the alignment lists have different lengths")
    if not all(math.isfinite(t) for t in (*starts, *ends)):
        raise ValueError("the alignment has times that are not finite")

    flat_text, text_index = _flatten(text)
    flat_chars, entry_index = _flatten(chars)
    times: list[tuple[float, float] | None] = [None] * len(text)
    used = set()
    for a, b, size in SequenceMatcher(None, flat_text, flat_chars, autojunk=False).get_matching_blocks():
        for k in range(size):
            i, entry = text_index[a + k], entry_index[b + k]
            used.add(entry)
            start = max(0.0, starts[entry])
            end = max(start, ends[entry])
            seen = times[i]
            times[i] = (min(seen[0], start), max(seen[1], end)) if seen else (start, end)

    unmatched = sum(1 for i, ch in enumerate(chars) if ch.strip() and i not in used)
    warnings = [f"{unmatched} alignment entries did not match the text"] if unmatched else []
    tokens = words_in(text)
    confidence = [sum(t is not None for t in times[cs:ce]) / (ce - cs) for _, cs, ce in tokens]
    known = [c >= 0.5 for c in confidence]
    for (word, cs, ce), ok in zip(tokens, known, strict=True):
        if not ok:
            times[cs:ce] = [None] * (ce - cs)  # a stray match is no evidence
            warnings.append(f"no timing for {word!r} at {cs}")

    words: list[WordSpan] = []
    clock = 0.0
    for is_known, group in groupby(range(len(tokens)), key=lambda i: known[i]):
        run = [tokens[i] for i in group]
        if is_known:
            spans = []
            for _, cs, ce in run:
                found = [t for t in times[cs:ce] if t]
                start = max(clock, min(t[0] for t in found))
                spans.append((start, max(start, *(t[1] for t in found))))
                clock = start
        else:
            # Share the gap between the known times on either side, by word length.
            lo = max([clock, *(t[1] for t in times[: run[0][1]] if t)])
            after = [t[0] for t in times[run[-1][2] :] if t]
            hi = max(lo, min(after, default=max(ends, default=0.0)))
            total = sum(len(w) for w, _, _ in run)
            edges = [lo + (hi - lo) * n / total for n in accumulate((len(w) for w, _, _ in run), initial=0)]
            spans = list(pairwise(edges))
            clock = spans[-1][0]
        for (word, cs, ce), (start, end) in zip(run, spans, strict=True):
            words.append(WordSpan(
                text=word, char_start=cs, char_end=ce, start=start, end=end,
                confidence=confidence[len(words)], interpolated=not is_known,
            ))
    return Timing(words=words, source="elevenlabs-char", warnings=warnings)


class ElevenLabsProvider(HttpProvider):
    """`params` named in the voice settings (such as `speed`) go there; all others go into the body."""

    name = "elevenlabs"
    models = ["eleven_v3", "eleven_v4", "eleven_v4_turbo"]
    adapter_version = "1"

    def _call(self, req: SynthRequest) -> str:
        key = require_key(get_settings().elevenlabs_api_key, "ELEVENLABS_API_KEY")
        params = dict(req.params)
        fmt = params.pop("output_format", _FORMAT[req.output_format])
        if not re.fullmatch(r"(wav|pcm|mp3)_\d+(_\d+)?", fmt):
            raise ValueError(f"output_format {fmt!r} cannot be decoded here")
        voice_settings = {
            **{k: params.pop(k) for k in list(params) if k in _VOICE_SETTINGS},
            **params.pop("voice_settings", {}),
        }
        language = req.language.split("-")[0]
        body = {"language_code": language, **params, "text": req.text, "model_id": req.model}
        if voice_settings:
            body["voice_settings"] = voice_settings
        voice = DEFAULT_VOICE if req.voice == "default" else req.voice
        return self.http.post(
            httpx.URL(URL.format(voice=quote(voice, safe="")), params={"output_format": fmt}),
            secret=key, json=body, headers={"xi-api-key": key},
        )

    def _audio(self, req, body):
        fmt = req.params.get("output_format", _FORMAT[req.output_format])
        pcm_rate = int(fmt.split("_")[1]) if fmt.startswith("pcm_") else None
        return decode_audio(base64.b64decode(body["audio_base64"], validate=True), pcm_rate)

    def _timing(self, req, body):
        alignment = body.get("alignment")
        return words_from_alignment(req.text, alignment) if alignment else None
