"""Speech-to-text behind one interface, with caching and spend caps. Start with `get_transcriber(name)`."""

from .base import Transcriber, Transcript, Word
from .registry import available, get_transcriber

__all__ = ["Transcriber", "Transcript", "Word", "available", "get_transcriber"]
