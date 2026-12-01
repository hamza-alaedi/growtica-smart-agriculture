"""
Smart Agriculture Chatbot - Logging Configuration
نظام الزراعة الذكية - إعدادات السجلات
"""

import sys
from pathlib import Path
from loguru import logger

from src.core.config import settings


def setup_logging():
    """Configure loguru logger for the application"""
    
    # Remove default handler
    logger.remove()
    
    # Console handler with colors
    log_format = (
        "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
        "<level>{level: <8}</level> | "
        "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | "
        "<level>{message}</level>"
    )
    
    logger.add(
        sys.stdout,
        format=log_format,
        level="DEBUG" if settings.DEBUG else "INFO",
        colorize=True
    )
    
    # File handler for errors
    log_dir = settings.BASE_DIR / "logs"
    log_dir.mkdir(exist_ok=True)
    
    logger.add(
        log_dir / "error.log",
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} | {message}",
        level="ERROR",
        rotation="10 MB",
        retention="30 days",
        compression="zip"
    )
    
    # File handler for all logs
    logger.add(
        log_dir / "app.log",
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} | {message}",
        level="DEBUG" if settings.DEBUG else "INFO",
        rotation="50 MB",
        retention="7 days",
        compression="zip"
    )
    
    logger.info(f"🌱 {settings.APP_NAME_AR} - Logging initialized")
    return logger


# Initialize logger
setup_logging()
