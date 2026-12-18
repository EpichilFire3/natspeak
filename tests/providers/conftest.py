import io

import numpy as np
import pytest
import soundfile as sf

KEY = "test-key-not-real"


@pytest.fixture(autouse=True)
def offline_settings(request, monkeypatch, tmp_path):
    """Fake keys, and no .env from the project folder. Live tests keep the real settings."""
    if request.node.get_closest_marker("live"):
        return
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SARVAM_API_KEY", KEY)
    monkeypatch.setenv("ELEVENLABS_API_KEY", KEY)
    monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)


@pytest.fixture
def sleeps():
    return []


@pytest.fixture
def wav_bytes():
    buf = io.BytesIO()
    sf.write(buf, 0.3 * np.sin(np.arange(2400) / 10), 24_000, format="WAV", subtype="PCM_16")
    return buf.getvalue()
