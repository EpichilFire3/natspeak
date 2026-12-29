"""Which vendor controls exist and which have been shown to work (docs/adapt-design.md, section 6).

The documentation-derived rows are in config/adapt_capabilities.yaml. The live probe writes measured rows to
data/probe/capabilities.json (a JSON list of CapabilityRow); they replace the documented row with the same
(provider, model, voice, need).
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

import yaml

from natspeak.contracts import Verdict

from .models import CapabilityRow, Need

ROOT = Path(__file__).resolve().parents[3]
CONFIG_PATH = ROOT / "config" / "adapt_capabilities.yaml"
PROBE_DIR = ROOT / "data" / "probe"
PROBE_FILE = "capabilities.json"


class Capabilities:
    def __init__(self, rows: Iterable[CapabilityRow] = ()):
        """Later rows replace earlier ones with the same key, keeping a range they do not restate."""
        self._rows: dict[tuple[str, str, str, Need], CapabilityRow] = {}
        for row in rows:
            key = (row.provider, row.model, row.voice, row.need)
            old = self._rows.get(key)
            if old and row.lo is None and row.hi is None:
                row = row.model_copy(update={"lo": old.lo, "hi": old.hi})
            self._rows[key] = row

    @property
    def rows(self) -> list[CapabilityRow]:
        return list(self._rows.values())

    def lookup(self, provider: str, model: str, voice: str, need: Need | str) -> CapabilityRow:
        """Always a row. A verdict measured on the default voice is not carried to another voice."""
        need = Need(need)
        if row := self._rows.get((provider, model, voice, need)):
            return row
        if row := self._rows.get((provider, model, "default", need)):
            return row.model_copy(
                update={"voice": voice, "verdict": Verdict.untested, "languages": [], "probed_on": None}
            )
        return CapabilityRow(
            provider=provider, model=model, voice=voice, need=need, evidence="not in the capability table"
        )


def load_capabilities(probe_dir: Path | str | None = None) -> Capabilities:
    """Documented rows, then the probe's. A missing probe file is normal; a malformed one raises."""
    documented = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))["rows"]
    path = Path(probe_dir if probe_dir is not None else PROBE_DIR) / PROBE_FILE
    measured = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    return Capabilities(CapabilityRow.model_validate(r) for r in [*documented, *measured])
