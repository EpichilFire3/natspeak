import numpy as np
import pytest
import soundfile as sf

KEY = "test-key-not-real"


@pytest.fixture(autouse=True)
def offline_settings(request, monkeypatch, tmp_path):
    """Fake keys, record mode, and no .env from the project folder. Live tests keep the real settings."""
    if request.node.get_closest_marker("live"):
        return
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("KIT_CACHE_MODE", "record")
    for name in ("SARVAM", "GROQ", "GEMINI", "ELEVENLABS"):
        monkeypatch.setenv(f"{name}_API_KEY", KEY)


@pytest.fixture
def clip(tmp_path):
    """Two seconds of tone as a 32-bit float WAV, like our own output files."""
    path = tmp_path / "clip.wav"
    sf.write(path, 0.3 * np.sin(np.arange(32_000) / 10), 16_000, format="WAV", subtype="FLOAT")
    return path
