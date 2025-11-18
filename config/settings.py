"""
Configuration settings for the Inclusive Knowledge Hub.
"""
from pydantic_settings import BaseSettings
from pydantic import Field
from typing import Optional


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # Qdrant Configuration
    qdrant_host: str = Field(default="localhost", env="QDRANT_HOST")
    qdrant_port: int = Field(default=6333, env="QDRANT_PORT")
    qdrant_api_key: Optional[str] = Field(default=None, env="QDRANT_API_KEY")

    # Collection names
    documents_collection: str = "documents"
    images_collection: str = "images"
    code_collection: str = "code"
    audio_collection: str = "audio"
    video_collection: str = "video"
    memory_collection: str = "agent_memory"

    # Embedding model settings
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dimension: int = 384

    # Multimodal embedding models
    image_embedding_model: str = "clip-ViT-B-32"
    code_embedding_model: str = "microsoft/codebert-base"

    # AI Provider settings
    openai_api_key: Optional[str] = Field(default=None, env="OPENAI_API_KEY")
    anthropic_api_key: Optional[str] = Field(default=None, env="ANTHROPIC_API_KEY")

    # Agent settings
    agent_model: str = "gpt-4-turbo-preview"
    max_memory_items: int = 100
    recommendation_limit: int = 10

    # API settings
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    # File processing
    max_file_size_mb: int = 100
    supported_image_formats: list = [".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp"]
    supported_audio_formats: list = [".mp3", ".wav", ".flac", ".ogg", ".m4a"]
    supported_video_formats: list = [".mp4", ".avi", ".mov", ".mkv", ".webm"]
    supported_document_formats: list = [".pdf", ".docx", ".txt", ".md", ".xlsx"]
    supported_code_formats: list = [".py", ".js", ".ts", ".java", ".cpp", ".c", ".go", ".rs", ".rb"]

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


# Global settings instance
settings = Settings()
