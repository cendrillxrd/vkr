from pydantic_settings import BaseSettings
from functools import lru_cache
import os
from datetime import timedelta


class Settings(BaseSettings):
    # Database
    DATABASE_URL: str = "sqlite:///./regression_app.db"

    # Security
    SECRET_KEY: str = "your-secret-key-change-in-production-1234567890"
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60
    REFRESH_TOKEN_EXPIRE_DAYS: int = 7

    # File upload
    MAX_UPLOAD_SIZE: int = 100 * 1024 * 1024  # 100 MB
    ALLOWED_EXTENSIONS: str = ".csv,.xlsx,.xls"
    UPLOAD_DIR: str = "data_uploads"
    MODELS_DIR: str = "trained_models"

    # Application
    APP_NAME: str = "Regression Analysis Automation"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = False

    class Config:
        env_file = ".env"
        env_file_encoding = 'utf-8'


@lru_cache()
def get_settings():
    return Settings()


settings = get_settings()