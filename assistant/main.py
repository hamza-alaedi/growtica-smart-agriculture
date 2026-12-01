from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from loguru import logger

from src.core.config import settings
from src.api.routes import router


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager"""
    logger.info("=" * 50)
    logger.info("🌱 مساعد الزراعة الذكية ")
    logger.info(f"   Version: {settings.APP_VERSION}")
    logger.info("=" * 50)
    
    try:
        from src.agent import orchestrator
        from src.rag import knowledge_base
        
        if orchestrator.groq_client:
            logger.info("✅ LLM Ready (Groq)")
        else:
            logger.warning("⚠️ LLM not configured")
        
        logger.info(f"📚 Knowledge Base: {knowledge_base.document_count} documents")
        
        logger.info("=" * 50)
        logger.info("✅ APPLICATION READY!")
        logger.info("🌐 Open: http://127.0.0.1:8001/chat")
        logger.info("📖 API Docs: http://127.0.0.1:8001/docs")
        logger.info("=" * 50)
        
    except Exception as e:
        logger.error(f"❌ Startup error: {e}")
        raise
    
    yield
    
    logger.info("👋 Shutting down...")


# Create FastAPI app
app = FastAPI(
    title="مساعد الزراعة الذكية",
    description="""
# 🌱 مساعد الزراعة الذكية - نسخة المحادثة

مساعد زراعي ذكي باللغة العربية

## نقطة النهاية
- `POST /api/v1/chat` - المحادثة
    """,
    version=settings.APP_VERSION,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url=None  # Disable redoc for simplicity
)


# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include router
app.include_router(router)

# Static files
static_path = Path(__file__).parent / "static"
if static_path.exists():
    app.mount("/static", StaticFiles(directory=str(static_path)), name="static")


@app.get("/chat",  include_in_schema=False)
async def chat_ui():
    """واجهة المحادثة"""
    chat_file = Path(__file__).parent / "static" / "chat.html"
    if chat_file.exists():
        return FileResponse(chat_file)
    return {"error": "Chat UI not found"}


@app.get("/", include_in_schema=False)
async def root():
    """الصفحة الرئيسية"""
    return {
        "name": "مساعد الزراعة الذكية",
        "version": settings.APP_VERSION,
        "chat_ui": "/chat",
        "api": "/api/v1/chat"
    }


if __name__ == "__main__":
    import uvicorn
    print("\n" + "="*50)
    print("🌱 Starting Smart Agriculture Chatbot...")
    print("   Wait for 'Application startup complete'")
    print("   Then open: http://127.0.0.1:8001/chat")
    print("="*50 + "\n")
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8001,
        reload=False  # Disabled for stability
    )
