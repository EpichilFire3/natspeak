# Licences

voice-ai is GPL-3.0-or-later, because it imports parselmouth, which is GPL-3.0-or-later. Versions and licences below were read from the installed packages on 2026-12-18.

| Package | Version | Licence |
| --- | --- | --- |
| numpy | 2.4.6 | BSD-3-Clause, with parts under 0BSD, MIT, Zlib and CC0 |
| scipy | 1.17.1 | BSD |
| soundfile | 0.14.0 | BSD-3-Clause (bundles libsndfile, LGPL) |
| praat-parselmouth | 0.4.7 | GPL-3.0-or-later |
| pyworld | 0.3.5 | MIT (licence file in the package); it bundles WORLD, which is modified BSD |
| pyloudnorm | 0.2.0 | MIT |
| httpx | 0.29.0 | BSD-3-Clause |
| pydantic, pydantic-settings | 2.14.4, 2.16.4 | MIT |
| typer | 0.29.4 | MIT |
| pyyaml | 6.0.5 | MIT |
| matplotlib | 3.11.2 | Matplotlib licence (PSF-style) |
| setuptools | 80.10.2 | MIT |

Optional `neural` extra (the `mms` aligner only; CPU wheels), versions read on 2026-12-24:

| Package or data | Version | Licence |
| --- | --- | --- |
| torch | 2.16.0+cpu | Apache-2.0 and BSD-style, with other permissive parts (see its metadata) |
| torchaudio | 2.11.1+cpu | BSD-2-Clause |
| uroman | 1.3.1.1 | MIT-style with an acknowledgement clause (quoted below) |
| regex (needed by uroman) | 2026.12.23 | Apache-2.0 and CNRI-Python |
| MMS_FA weights (Meta) | downloaded on first use, 1.2 GB | **CC-BY-NC 4.0: non-commercial only.** Never bundled or redistributed |

The uroman clause: "This project uses the universal romanizer software 'uroman' written by Ulf Hermjakob, USC Information Sciences Institute (2015-2020)". Bibliography: Hermjakob, May and Knight, "Out-of-the-box universal romanization tool uroman", ACL 2018, demo track.

Evaluation audio under `data/eval/`: FLEURS clips (CC BY 4.0) and CMU ARCTIC KSP (free for any use, notice in `data/eval/arctic/COPYING`).

Development only: pytest (MIT), pytest-cov (MIT), hypothesis (MPL-2.0), ruff (MIT), respx (BSD-3-Clause).

Optional programs, called as separate processes: espeak-ng (GPL-3.0-or-later), ffmpeg (LGPL or GPL, depending on how it was built).

Kept out on purpose: madmom (its models are CC BY-NC-SA), Essentia (AGPL), All-In-One, and PyTorch from the default install (it is only in the `neural` extra).
