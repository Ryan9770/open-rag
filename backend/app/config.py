"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv

LLMProviderName = Literal["demo", "openai", "gemini"]
EmbedProviderName = Literal["demo", "openai", "gemini", "local"]

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
_VALID_LLM_PROVIDERS: set[str] = {"demo", "openai", "gemini"}
_VALID_EMBED_PROVIDERS: set[str] = {"demo", "openai", "gemini", "local"}


def _parse_provider(name: str, default: str, allowed: set[str]) -> str:
    raw = os.environ.get(name, default).strip().lower()
    if raw not in allowed:
        raise ValueError(f"{name} must be one of {sorted(allowed)}, got {raw!r}")
    return raw


def _parse_csv(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(",") if item.strip()]


@dataclass(slots=True)
class Settings:
    """Runtime settings for OpenRAG."""

    llm_provider: LLMProviderName = "demo"
    embedding_provider: EmbedProviderName = "demo"

    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    openai_chat_model: str = "gpt-4o-mini"
    openai_embed_model: str = "text-embedding-3-small"

    gemini_api_key: str = ""
    gemini_chat_model: str = "gemini-3.8-flash"
    gemini_embed_model: str = "gemini-embedding-001"

    local_embed_model: str = "intfloat/multilingual-e5-small"
    local_embed_device: str = "auto"

    data_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data")
    db_path: Path | None = None

    max_upload_bytes: int = 20 * 1024 * 1024
    chunk_size: int = 900
    chunk_overlap: int = 150

    default_top_k: int = 6
    rrf_k: int = 60
    min_vector_score: float = 0.15

    app_api_key: str = ""
    cors_origins: list[str] = field(
        default_factory=lambda: ["http://127.0.0.1:5173", "http://localhost:5173"]
    )
    frontend_dist: Path = field(default_factory=lambda: PROJECT_ROOT / "frontend" / "dist")

    def __post_init__(self) -> None:
        self.data_dir = Path(self.data_dir)
        if self.db_path is None:
            self.db_path = self.data_dir / "open_rag.db"
        else:
            self.db_path = Path(self.db_path)
        self.frontend_dist = Path(self.frontend_dist)

    @property
    def active_llm_model(self) -> str:
        if self.llm_provider == "openai":
            return self.openai_chat_model
        if self.llm_provider == "gemini":
            return self.gemini_chat_model
        return "demo-extractive"

    @property
    def active_embed_model(self) -> str:
        if self.embedding_provider == "openai":
            return self.openai_embed_model
        if self.embedding_provider == "gemini":
            return self.gemini_embed_model
        if self.embedding_provider == "local":
            return self.local_embed_model
        return "hash-256"

    @classmethod
    def from_env(cls, env_file: str | Path | None = None) -> Settings:
        """Load settings from optional `.env` file and process environment."""
        if env_file is not None:
            load_dotenv(env_file, override=False)
        else:
            load_dotenv(PROJECT_ROOT / ".env", override=False)
            load_dotenv(override=False)

        data_raw = os.environ.get("DATA_DIR", "").strip()
        data_dir = Path(data_raw) if data_raw else PROJECT_ROOT / "data"
        db_raw = os.environ.get("DB_PATH", "").strip()
        db_path = Path(db_raw) if db_raw else data_dir / "open_rag.db"
        dist_raw = os.environ.get("FRONTEND_DIST", "").strip()
        frontend_dist = Path(dist_raw) if dist_raw else PROJECT_ROOT / "frontend" / "dist"

        return cls(
            llm_provider=_parse_provider("LLM_PROVIDER", "demo", _VALID_LLM_PROVIDERS),  # type: ignore[arg-type]
            embedding_provider=_parse_provider("EMBEDDING_PROVIDER", "demo", _VALID_EMBED_PROVIDERS),  # type: ignore[arg-type]
            openai_api_key=os.environ.get("OPENAI_API_KEY", "").strip(),
            openai_base_url=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").strip().rstrip("/"),
            openai_chat_model=os.environ.get("OPENAI_CHAT_MODEL", "gpt-4o-mini").strip(),
            openai_embed_model=os.environ.get("OPENAI_EMBED_MODEL", "text-embedding-3-small").strip(),
            gemini_api_key=os.environ.get("GEMINI_API_KEY", "").strip(),
            gemini_chat_model=os.environ.get("GEMINI_CHAT_MODEL", "gemini-3.8-flash").strip(),
            gemini_embed_model=os.environ.get("GEMINI_EMBED_MODEL", "gemini-embedding-001").strip(),
            local_embed_model=os.environ.get("LOCAL_EMBED_MODEL", "intfloat/multilingual-e5-small").strip(),
            local_embed_device=os.environ.get("LOCAL_EMBED_DEVICE", "auto").strip(),
            data_dir=data_dir,
            db_path=db_path,
            max_upload_bytes=int(os.environ.get("MAX_UPLOAD_BYTES", str(20 * 1024 * 1024))),
            chunk_size=int(os.environ.get("CHUNK_SIZE", "900")),
            chunk_overlap=int(os.environ.get("CHUNK_OVERLAP", "150")),
            default_top_k=int(os.environ.get("SEARCH_TOP_K", "6")),
            rrf_k=int(os.environ.get("RRF_K", "60")),
            min_vector_score=float(os.environ.get("MIN_VECTOR_SCORE", "0.15")),
            app_api_key=os.environ.get("APP_API_KEY", "").strip(),
            cors_origins=_parse_csv(
                os.environ.get("CORS_ORIGINS", "http://127.0.0.1:5173,http://localhost:5173")
            ),
            frontend_dist=frontend_dist,
        )
