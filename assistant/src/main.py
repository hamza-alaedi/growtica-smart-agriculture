"""
Smart Agriculture Chatbot - Main Application
نظام الزراعة الذكية - التطبيق الرئيسي

FastAPI application entry point.
"""

from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from loguru import logger

from src.core.config import settings
from src.api.routes import router


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan events
    أحداث دورة حياة التطبيق
    """
    # Startup
    logger.info(f"🌱 Starting {settings.APP_NAME_AR} v{settings.APP_VERSION}")
    logger.info(f"   API running on http://{settings.API_HOST}:{settings.API_PORT}")
    
    # Initialize components (they auto-initialize on import, but log status)
    from src.ai_tools import tool_manager
    from src.rag import knowledge_base
    from src.conversation import session_manager
    
    logger.info(f"   🔧 Tools: {len(tool_manager.available_tools)} available")
    logger.info(f"   📚 Knowledge Base: {knowledge_base.document_count} documents")
    logger.info(f"   💬 Session Manager: ready")
    
    # Check if knowledge base needs loading
    if knowledge_base.document_count == 0:
        logger.warning("   ⚠️ Knowledge base is empty! Run: python -m scripts.load_knowledge")
    
    yield
    
    # Shutdown
    logger.info(f"👋 Shutting down {settings.APP_NAME_AR}")
    session_manager.cleanup_expired_sessions()


# Create FastAPI app
app = FastAPI(
    title=settings.APP_NAME,
    description="مساعد زراعي ذكي للعناية بالنباتات - Smart Agriculture Chatbot",
    version=settings.APP_VERSION,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API routes
app.include_router(router)


# Root endpoint
@app.get("/")
async def root():
    """
    Root endpoint with API info
    نقطة الجذر مع معلومات API
    """
    return {
        "name": settings.APP_NAME,
        "name_ar": settings.APP_NAME_AR,
        "version": settings.APP_VERSION,
        "description": "مساعد زراعي ذكي للعناية بالنباتات",
        "docs": "/docs",
        "health": "/api/v1/health"
    }


# Global exception handler
@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Handle uncaught exceptions"""
    logger.exception(f"Unhandled exception: {exc}")
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal server error",
            "message_ar": "حدث خطأ داخلي في الخادم",
            "detail": str(exc) if settings.DEBUG else None
        }
    )


# Run with uvicorn
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "src.main:app",
        host=settings.API_HOST,
        port=settings.API_PORT,
        reload=settings.DEBUG
    )
