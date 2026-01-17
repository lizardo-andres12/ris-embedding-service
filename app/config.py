from pydantic_settings import BaseSettings, SettingsConfigDict
from torch.cuda import is_available

from uuid import uuid4


class EmbeddingServiceConfig(BaseSettings):
    """Wrapper class contaning all configurations needed to run embedding service."""

    model_config = SettingsConfigDict(env_file='.env', env_file_encoding='utf-8', case_sensitive=False)

    service_name: str
    instance_id: str = str(uuid4())
    port: int
    version: str
    TENANCY: str

    model_cache_dir: str
    model_version: str
    device: str = 'cuda' if is_available() else 'cpu'
    
