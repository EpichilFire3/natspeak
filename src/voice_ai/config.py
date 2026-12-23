"""Settings from the environment and `.env`. Keys are SecretStr, so they never print."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

CacheMode = Literal["replay", "record", "live"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", extra="ignore", env_ignore_empty=True, populate_by_name=True,
        hide_input_in_errors=True,
    )

    sarvam_api_key: SecretStr | None = None
    elevenlabs_api_key: SecretStr | None = None
    groq_api_key: SecretStr | None = None
    gemini_api_key: SecretStr | None = None
    google_application_credentials: Path | None = None
    kit_cache_mode: CacheMode = "replay"
    kit_max_spend_inr: float = Field(default=100.0, ge=0, allow_inf_nan=False)
    kit_max_chars_sarvam: int = Field(default=30_000, ge=0)
    kit_max_chars_elevenlabs: int = Field(default=10_000, ge=0)
    cache_dir: Path = Field(
        default=Path("cache"), validation_alias=AliasChoices("KIT_CACHE_DIR", "cache_dir")
    )

    def redact(self, text: str) -> str:
        """Replace any configured key that appears in `text`, with or without stray spaces around it."""
        for secret in (
            self.sarvam_api_key, self.elevenlabs_api_key, self.groq_api_key, self.gemini_api_key
        ):
            raw = secret.get_secret_value() if secret else ""
            # Longest first; the escaped form is what exception messages show for an odd character.
            forms = {raw, raw.strip(), repr(raw)[1:-1], repr(raw.strip())[1:-1]}
            for form in sorted(forms, key=len, reverse=True):
                if form.strip():
                    text = text.replace(form, "[redacted]")
        return text


def get_settings() -> Settings:
    """Read settings afresh, so a changed environment takes effect."""
    return Settings()
