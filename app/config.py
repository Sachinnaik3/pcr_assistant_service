from pathlib import Path
from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # Environment ("dev" | "staging" | "production")
    app_env: str = "dev"

    # Primary Gemini API Key
    google_api_key: str = Field(
        validation_alias=AliasChoices("google_api_key", "gemini_api_key")
    )

    # OpenRouter Fallback (optional)
    openrouter_api_key: str | None = None
    openrouter_vlm_model: str = "google/gemini-2.5-flash"

    # Confluence (optional until we add the Confluence module)
    confluence_base_url: str | None = None
    confluence_email: str | None = None
    confluence_api_token: str | None = None

    # Models
    vlm_model: str = "gemini-3.8-flash"
    embedding_model: str = "text-embedding-004"
    embedding_dim: int = 768

    # Local Storage Paths
    base_dir: Path = Path(__file__).resolve().parent.parent
    raw_dir: Path = base_dir / "data" / "raw"
    parsed_dir: Path = base_dir / "data" / "parsed"
    images_dir: Path = base_dir / "data" / "images"
    qdrant_dir: Path = base_dir / "data" / "qdrant_db"
    collection_name: str = "project_knowledge_base"

    # Cloud Vector DB (Qdrant Cloud — leave blank to use local disk data/qdrant_db)
    qdrant_url: str | None = None
    qdrant_api_key: str | None = None

    # Cloud Asset Storage (Google Cloud Storage — leave blank to use local data/images)
    gcs_bucket_name: str | None = None

    # Environment ("dev" | "staging" | "production")
    app_env: str = "dev"

    # Optional API Key to protect endpoints (if None, auth is disabled locally)
    app_api_key: str | None = None


    # Observability & Evals (Langfuse)
    langfuse_public_key: str | None = None
    langfuse_secret_key: str | None = None
    langfuse_base_url: str = "http://127.0.0.1:3000"

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    def ensure_dirs(self) -> None:
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.parsed_dir.mkdir(parents=True, exist_ok=True)
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self.qdrant_dir.mkdir(parents=True, exist_ok=True)


settings = Settings()
settings.ensure_dirs()
