"""Write one synthetic utterance through every channel preset, to listen to: out/channel/<preset>.wav."""

from dataclasses import replace
from pathlib import Path

import numpy as np

from natspeak.analysis.spans import active_level_dbfs
from natspeak.audio import write_wav
from natspeak.channel import PRESETS, simulate
from natspeak.contracts import SynthRequest
from natspeak.providers.synthetic import SyntheticProvider

OUT = Path(__file__).resolve().parents[1] / "out" / "channel"
TEXT = "आपकी किस्त है, दो हज़ार पाँच सौ रुपये। हमारा नंबर है, नौ आठ, सात छह, पाँच चार।"  # needs_native_review


def bandwidth(spec, sr: int) -> tuple[float, float]:
    """Where white noise sent through the channel's filters comes out less than 6 dB down."""
    x = 0.1 * np.random.default_rng(0).standard_normal(sr * 20)
    y, rate = simulate(x, sr, replace(spec, codec=None, noise="none", snr_db=None, packet_loss=0.0))
    size = 512
    frames = y[: len(y) // size * size].reshape(-1, size) * np.hanning(size)
    power = np.mean(np.abs(np.fft.rfft(frames)) ** 2, axis=0)
    hz = np.fft.rfftfreq(size, 1 / rate)
    passed = hz[power > np.median(power[(hz > 500) & (hz < 3000)]) / 4]
    return passed[0], passed[-1]


def main() -> None:
    r = SyntheticProvider().render(
        SynthRequest(provider="synthetic", model="synthetic-v1", language="hi-IN", text=TEXT)
    )
    write_wav(OUT / "source.wav", r.audio, r.sr)
    print(f"source: {len(r.audio) / r.sr:.2f} s at {r.sr} Hz, active level "
          f"{active_level_dbfs(r.audio, r.sr):.1f} dBFS\n")
    print(f"{'preset':<12} {'rate Hz':>7} {'band Hz':>11} {'SNR asked':>9} {'SNR got':>8} {'speech dBFS':>11}"
          f" {'lost':>6} {'peak':>5}")
    for name, spec in PRESETS.items():
        out, sr = simulate(r.audio, r.sr, spec)
        write_wav(OUT / f"{name}.wav", out, sr)
        clean, _ = simulate(r.audio, r.sr, replace(spec, noise="none", snr_db=None, packet_loss=0.0))
        level = active_level_dbfs(clean, sr)
        asked = got = "-"
        if spec.noise != "none":
            noisy, _ = simulate(r.audio, r.sr, replace(spec, packet_loss=0.0))
            asked = f"{spec.snr_db:.1f}"
            got = f"{level - 10 * np.log10(np.mean((noisy - clean).astype(np.float64) ** 2)):.1f}"
        size = round(0.02 * sr)
        lost = (out[: len(out) // size * size].reshape(-1, size) == 0).all(axis=1).mean()
        lo, hi = bandwidth(spec, r.sr)
        band = f"{lo:.0f}-{hi:.0f}"
        print(f"{name:<12} {sr:>7} {band:>11} {asked:>9} {got:>8} {level:>11.1f} "
              f"{lost:>6.1%} {np.abs(out).max():>5.2f}")
    print(f"\nWritten to {OUT}")


if __name__ == "__main__":
    main()
