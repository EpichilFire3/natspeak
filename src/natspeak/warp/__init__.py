"""Prosody markup and the audio warp that applies it. Backends are imported when asked for."""

from __future__ import annotations

from natspeak.contracts import WarpBackend

from .markup import MarkupError, parse, render

__all__ = ["MarkupError", "get_backend", "parse", "render"]


def get_backend(name: str = "world") -> WarpBackend:
    """`world` (pyworld) or `psola` (Praat)."""
    if name == "world":
        from .world_backend import WorldBackend

        return WorldBackend()
    if name == "psola":
        from .psola_backend import PsolaBackend

        return PsolaBackend()
    raise ValueError(f"unknown warp backend {name!r}; use 'world' or 'psola'")
