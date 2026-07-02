from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    openai_api_key: str = Field(default="none")
    embedding_model: str = Field(default="text-embedding-3-small")
    embedding_dimensions: int = Field(default=384)
    llm_model: str = Field(default="gpt-4o-mini")
    llm_max_tokens: int = Field(default=1024, ge=1, le=4096)
    llm_temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    chroma_persist_dir: str = Field(default="./data/chroma_db")
    chroma_collection_name: str = Field(default="vehicle_docs")
    retrieval_top_k: int = Field(default=5, ge=1, le=20)
    api_title: str = Field(default="Vehicle Service Assistant API")
    api_version: str = Field(default="0.1.0")
    debug: bool = Field(default=False)
    cors_origins: list[str] = Field(default=["http://localhost:3000"])
    log_level: str = Field(default="INFO")
    groq_api_key: str = Field(default="")
    groq_model: str = Field(default="llama3-8b-8192")
    gemini_api_key: str = Field(default="none")
    gemini_model: str = Field(default="gemini-1.5-flash")

    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, v: str) -> str:
        allowed = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        upper = v.upper()
        if upper not in allowed:
            raise ValueError(f"log_level must be one of {allowed}")
        return upper


settings = Settings()
