"""
Smart Agriculture Chatbot - Configuration
نظام الزراعة الذكية - الإعدادات
"""

from pathlib import Path
from typing import Optional
from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    """Application settings - loaded from environment variables"""
    
    # === Application ===
    APP_NAME: str = "Smart Agriculture Chatbot"
    APP_NAME_AR: str = "مساعد الزراعة الذكية"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = False
    
    # === Paths ===
    BASE_DIR: Path = Path(__file__).parent.parent.parent
    DATA_DIR: Path = BASE_DIR / "data"
    KNOWLEDGE_BASE_DIR: Path = DATA_DIR / "knowledge_base"
    PROMPTS_DIR: Path = DATA_DIR / "prompts"
    
    # === LLM Configuration (Groq - Free Tier) ===
    GROQ_API_KEY: str = Field(default="", description="Groq API Key")
    LLM_MODEL: str = "llama-3.3-70b-versatile"  # Best Arabic support
    LLM_TEMPERATURE: float = 0.7
    LLM_MAX_TOKENS: int = 2048
    
    # === Fallback LLM (OpenAI - Optional) ===
    OPENAI_API_KEY: Optional[str] = None
    OPENAI_MODEL: str = "gpt-4o-mini"
    
    # === Embedding Model (Local - Works on GTX 1650) ===
    EMBEDDING_MODEL: str = "intfloat/multilingual-e5-base"
    EMBEDDING_DEVICE: str = "cuda"  # or "cpu" if no GPU
    EMBEDDING_DIMENSION: int = 768
    
    # === ChromaDB Configuration ===
    CHROMA_PERSIST_DIR: Path = DATA_DIR / "chroma_db"
    CHROMA_COLLECTION_NAME: str = "agriculture_knowledge_ar"
    
    # === RAG Configuration ===
    RAG_TOP_K: int = 5  # Number of chunks to retrieve
    RAG_CHUNK_SIZE: int = 500  # Characters per chunk
    RAG_CHUNK_OVERLAP: int = 100
    RAG_MIN_RELEVANCE_SCORE: float = 0.5
    
    # === Conversation ===
    MAX_CONVERSATION_HISTORY: int = 10  # Messages to keep in context
    SESSION_TIMEOUT_MINUTES: int = 30
    
    # === AI Tools Configuration ===
    # These should match your existing backend endpoints
    AI_TOOLS_BASE_URL: str = "http://localhost:8000"
    PLANT_ID_ENDPOINT: str = "/api/v1/plant/identify"
    DISEASE_DETECT_ENDPOINT: str = "/api/v1/plant/disease"
    TOXIC_DETECT_ENDPOINT: str = "/api/v1/plant/toxic"
    LIFE_ANALYZER_ENDPOINT: str = "/api/v1/plant/analyze"
    
    # === Sensor Thresholds (for Life Analyzer context) ===
    SENSOR_THRESHOLDS: dict = {
        "temperature": {"min": 15, "max": 35, "unit": "°C"},
        "humidity": {"min": 30, "max": 80, "unit": "%"},
        "soil_moisture": {"min": 20, "max": 80, "unit": "%"},
        "light": {"min": 200, "max": 10000, "unit": "lux"},
        "ph": {"min": 5.5, "max": 7.5, "unit": "pH"}
    }
    
    # === API Configuration ===
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8001  # Different from main backend
    CORS_ORIGINS: list = ["*"]  # Adjust for production
    
    # === Mock Mode (for testing without backend) ===
    MOCK_AI_TOOLS: bool = True  # Set to False when backend is ready
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"


# Global settings instance
settings = Settings()


# === Language Configuration ===
SUPPORTED_LANGUAGES = {
    "ar": {
        "name": "العربية",
        "code": "ar",
        "direction": "rtl"
    },
    "en": {
        "name": "English", 
        "code": "en",
        "direction": "ltr"
    }
}

DEFAULT_LANGUAGE = "ar"


# === Error Messages (Arabic) ===
ERROR_MESSAGES = {
    "ar": {
        "general_error": "عذراً، حدث خطأ. يرجى المحاولة مرة أخرى.",
        "no_image": "يرجى إرفاق صورة للنبات.",
        "invalid_image": "الصورة غير صالحة. يرجى إرفاق صورة بصيغة JPG أو PNG.",
        "no_plant_found": "لم أتمكن من التعرف على النبات. يرجى إرسال صورة أوضح.",
        "no_context": "يرجى تقديم المزيد من المعلومات حول سؤالك.",
        "sensor_error": "لم أتمكن من قراءة بيانات المستشعرات.",
        "api_error": "حدث خطأ في الاتصال بالخدمة.",
        "rate_limit": "تم تجاوز الحد المسموح من الطلبات. يرجى الانتظار قليلاً."
    }
}


# === Tool Descriptions (for LLM) ===
TOOL_DESCRIPTIONS = {
    "plant_identifier": {
        "name_ar": "التعرف على النبات",
        "description_ar": "يتعرف على اسم النبات من الصورة",
        "trigger_words": ["ما هذا النبات", "تعرف على", "ما اسم", "حدد النبات"]
    },
    "disease_detector": {
        "name_ar": "كشف الأمراض",
        "description_ar": "يكشف أمراض النبات من صورة الأوراق",
        "trigger_words": ["مرض", "مشكلة", "أصفر", "بقع", "ذبول", "علاج"]
    },
    "toxic_detector": {
        "name_ar": "كشف السمية",
        "description_ar": "يحدد إذا كان النبات ساماً أم آمناً",
        "trigger_words": ["سام", "خطر", "أطفال", "حيوانات", "آمن", "سمية"]
    },
    "life_analyzer": {
        "name_ar": "تحليل صحة النبات",
        "description_ar": "يحلل صحة النبات بناءً على قراءات المستشعرات",
        "trigger_words": ["صحة", "حالة", "مستشعر", "درجة حرارة", "رطوبة", "تربة"]
    }
}
