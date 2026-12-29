"""Prices, estimates, and spend caps over the running total in the ledger."""

from __future__ import annotations

import fcntl
import json
import math
import os
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from ..cache.store import OFFLINE_PROVIDERS
from ..config import Settings, get_settings

_REPO_PRICES = Path(__file__).resolve().parents[3] / "config" / "prices.yaml"
_caps_waived: ContextVar[bool] = ContextVar("caps_waived", default=False)


class OverBudget(RuntimeError):
    """The request would take the running total past a cap."""


class LedgerError(RuntimeError):
    """The ledger cannot be trusted, so nothing may be spent against it."""


def _require_amounts(chars: float, cost_inr: float) -> None:
    for name, value in (("chars", chars), ("cost_inr", cost_inr)):
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise ValueError(f"{name} must be a number, got {value!r}")
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and not negative, got {value}")


def billed_chars(provider: Any, req: Any) -> int:
    """Characters the vendor bills for a request, which can include markup the adapter adds."""
    count = getattr(provider, "billed_chars", None)
    return count(req) if count else len(req.text)


@contextmanager
def waive_caps() -> Iterator[None]:
    """Allow calls past the caps inside this block. Only `--yes` should use it."""
    token = _caps_waived.set(True)
    try:
        yield
    finally:
        _caps_waived.reset(token)


def load_prices(path: str | Path | None = None) -> dict[str, Any]:
    """Read prices.yaml: `path`, else ./config/prices.yaml, else the repository's copy."""
    local = Path("config/prices.yaml")
    chosen = Path(path) if path else local if local.exists() else _REPO_PRICES
    return yaml.safe_load(chosen.read_text("utf-8"))


def estimate_inr(provider: str, model: str, n_chars: int, prices: dict[str, Any] | None = None) -> float:
    """List-price cost in INR. An unknown model uses the provider's default price."""
    if provider in OFFLINE_PROVIDERS:
        return 0.0
    prices = prices or load_prices()
    entry = prices["providers"].get(provider)
    if entry is None:
        raise ValueError(f"no price for provider {provider!r} in prices.yaml; add one before calling it")
    price = entry["models"].get(model, entry["default"])
    rate = {"INR": 1.0, "USD": prices["usd_inr"]["rate"]}[entry["currency"]]
    return n_chars * price["price"] / price["per_chars"] * rate


class CostGuard:
    """Checks a request against the caps and keeps the ledger. Safe with several processes on one ledger."""

    def __init__(
        self,
        ledger_path: str | Path = "cache/ledger.jsonl",
        max_spend_inr: float = 100.0,
        max_chars: dict[str, int] | None = None,
        prices: dict[str, Any] | None = None,
    ):
        self.ledger_path = Path(ledger_path)
        if math.isnan(max_spend_inr):
            raise ValueError("max_spend_inr is not a number")
        self.max_spend_inr = max_spend_inr
        self.max_chars = {"sarvam": 30_000, "elevenlabs": 10_000} if max_chars is None else max_chars
        self.prices = prices or load_prices()

    @classmethod
    def from_settings(
        cls, ledger_path: str | Path | None = None, settings: Settings | None = None
    ) -> CostGuard:
        s = settings or get_settings()
        return cls(
            ledger_path or s.cache_dir / "ledger.jsonl",
            s.kit_max_spend_inr,
            {"sarvam": s.kit_max_chars_sarvam, "elevenlabs": s.kit_max_chars_elevenlabs},
        )

    def estimate(self, provider: str, model: str, n_chars: int) -> float:
        return estimate_inr(provider, model, n_chars, self.prices)

    def totals(self) -> tuple[float, dict[str, int]]:
        """(INR spent, characters per provider) so far."""
        rows: dict[str, tuple[str, int, float]] = {}
        if self.ledger_path.exists():
            for n, line in enumerate(self.ledger_path.read_text("utf-8").splitlines(), 1):
                if line.strip():
                    key, row = self._parse(line, n)
                    rows[key] = row  # a settlement replaces its reservation
        spend, chars = 0.0, {}
        for provider, count, cost in rows.values():
            spend += cost
            chars[provider] = chars.get(provider, 0) + count
        return spend, chars

    def _parse(self, line: str, n: int) -> tuple[str, tuple[str, int, float]]:
        try:
            row = json.loads(line)
            values = row["provider"], row["chars"], row["cost_inr"]
            _require_amounts(*values[1:])
            return row.get("id") or f"line {n}", values
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            raise LedgerError(
                f"{self.ledger_path}, line {n}: bad entry ({type(e).__name__}: {e}); correct it by hand"
            ) from None

    def check(self, provider: str, n_chars: int, cost_inr: float, allow_over: bool = False) -> None:
        """Raise OverBudget if the ledger total plus this request passes a cap."""
        if allow_over or _caps_waived.get():
            return
        spend, chars = self.totals()
        problems = []
        if spend + cost_inr > self.max_spend_inr:
            problems.append(
                f"spend would reach INR {spend + cost_inr:.2f} "
                f"(cap {self.max_spend_inr:.2f}, KIT_MAX_SPEND_INR)"
            )
        cap = self.max_chars.get(provider)
        used = chars.get(provider, 0)
        if cap is not None and used + n_chars > cap:
            problems.append(
                f"{provider} characters would reach {used + n_chars} "
                f"(cap {cap}, KIT_MAX_CHARS_{provider.upper()})"
            )
        if problems:
            raise OverBudget("; ".join(problems) + ". Pass --yes to go ahead anyway.")

    def reserve(
        self, provider: str, model: str, chars: int, cost_inr: float, request_hash: str = ""
    ) -> str:
        """Check the caps and log the spend in one locked step, before the call. Returns an id for settle().

        A reservation that is never settled, say after a crash, goes on counting as spent.
        """
        _require_amounts(chars, cost_inr)
        key = uuid.uuid4().hex
        with self._locked():
            self.check(provider, chars, cost_inr)
            self._append(provider, model, chars, cost_inr, "reserved", request_hash, key)
        return key

    def settle(
        self, key: str, provider: str, model: str, chars: int, cost_inr: float, status: str,
        request_hash: str = "",
    ) -> None:
        """Replace a reservation's amounts with the final ones."""
        _require_amounts(chars, cost_inr)
        with self._locked():
            self._append(provider, model, chars, cost_inr, status, request_hash, key)

    def record(
        self, provider: str, model: str, chars: int, cost_inr: float, status: str = "ok",
        request_hash: str = "",
    ) -> None:
        """Log spend that needs no reservation."""
        self.settle(uuid.uuid4().hex, provider, model, chars, cost_inr, status, request_hash)

    @contextmanager
    def _locked(self) -> Iterator[None]:
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        with open(f"{self.ledger_path}.lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)  # released when the file closes
            yield

    def _append(self, provider, model, chars, cost_inr, status, request_hash, key) -> None:
        row = {
            "time": datetime.now(UTC).isoformat(timespec="seconds"), "id": key,
            "provider": provider, "model": model, "chars": chars, "cost_inr": round(cost_inr, 6),
            "status": status, "request_hash": request_hash,
        }
        with self.ledger_path.open("ab+") as f:
            if f.seek(0, os.SEEK_END):
                f.seek(-1, os.SEEK_END)
                if f.read(1) != b"\n":
                    f.write(b"\n")
            f.write(json.dumps(row).encode() + b"\n")
            f.flush()
            os.fsync(f.fileno())
