from pydantic import BaseModel
from pydantic_settings import BaseSettings, SettingsConfigDict

from uuid import uuid4


class AppConfig(BaseModel):
    """Application related configurations."""

    service_name: str
    instance_id: str = str(uuid4())
    port: int
    version: str
    tenancy: str


class EmbeddingServiceConfig(BaseSettings):
    """Wrapper class contaning all configurations needed to run embedding service."""
    model_config = SettingsConfigDict(env_file_encoding="utf-8")

    app_config: AppConfig
    model_cache_dir: str
    model_version: str
    device: str
    
