from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    openai_api_key: str = ""
    database_url: str = "postgresql://mcp:mcp@localhost:5432/mcp"
    redis_url: str = "redis://localhost:6379/0"
    mock_base_url: str = "http://localhost:9000"

    embed_model: str = "text-embedding-3-small"
    planner_model: str = "gpt-4o"
    enrich_model: str = "gpt-4o-mini"

    top_k: int = 15
    # RRF fused-score scale (~1/60 per matching signal), not cosine.
    conf_abs_min: float = 0.012
    conf_margin_min: float = 0.0

    max_replans: int = 2
    max_steps: int = 8


settings = Settings()
