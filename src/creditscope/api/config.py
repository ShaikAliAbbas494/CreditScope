"""Runtime settings, read from environment variables or a local .env file (never committed)."""

from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict

from creditscope.api.constants import PROJECT_ROOT


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=PROJECT_ROOT / ".env", env_file_encoding="utf-8",
                                      extra="ignore")

    api_host: str = "127.0.0.1"   # local only by default
    api_port: int = 8000
    log_level: str = "INFO"
    # Comma-separated browser origins allowed to call the API directly. Empty = no CORS headers
    # (the Vite dev server proxies /api, so local development needs none).
    cors_origins: str = ""

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]
