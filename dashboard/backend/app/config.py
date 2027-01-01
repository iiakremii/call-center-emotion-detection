"""Application settings, loaded from environment / a .env file (pydantic-settings)."""
from pathlib import Path
from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# emotion_detection root = dashboard/backend/app/config.py → parents[3]
_PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    # Database — Postgres for submission; SQLite works for local dev (portable models).
    database_url: str = "sqlite:///./dashboard.db"

    # Auth
    jwt_secret: str = "change-me"
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 720
    admin_username: str = "admin"
    admin_password: str = "admin123"

    # Integration
    ollama_host: str = "http://localhost:11434"
    cors_origins: str = "http://localhost:5173"

    # LLM provider for the narrative/XAI layer (NOT the RF classifier). The Paramètres toggle
    # picks the provider; the keys live here (from .env) and are pushed into the pipeline's env.
    llm_model: str = ""                   # optional generic model id override
    # Per-provider model overrides (take precedence over llm_model for their provider):
    ollama_model: str = ""
    openrouter_model: str = ""
    groq_model: str = ""
    cerebras_model: str = ""
    gemini_api_key: str = ""
    openrouter_api_key: str = ""
    groq_api_key: str = ""                # free tier — https://console.groq.com/keys
    cerebras_api_key: str = ""            # free tier — https://cloud.cerebras.ai

    # Paths to the existing ML pipeline + audio pool
    project_root: str = str(_PROJECT_ROOT)
    scripts_dir: str = str(_PROJECT_ROOT / "scripts")
    audio_pool_dir: str = str(_PROJECT_ROOT / "data" / "raw_calls")

    model_config = SettingsConfigDict(
        env_file=str(Path(__file__).resolve().parents[1] / ".env"),
        extra="ignore",
    )

    @field_validator("audio_pool_dir", mode="before")
    @classmethod
    def _audio_pool_default(cls, v):
        # `.env.example` ships `AUDIO_POOL_DIR=` (empty) — pydantic would take that empty string
        # literally and override the default to "", breaking the call simulator. Coerce blank back
        # to the default pool so a copied .env "just works".
        if not v or not str(v).strip():
            return str(_PROJECT_ROOT / "data" / "raw_calls")
        return v

    @property
    def cors_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


settings = Settings()
