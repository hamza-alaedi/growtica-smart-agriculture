"""
Smart Agriculture Chatbot - API Routes (Chat Only)
نظام الزراعة الذكية - مسارات API (المحادثة فقط)

Simplified version with only chat functionality.
"""

from typing import Optional
from fastapi import APIRouter, HTTPException
from loguru import logger

from src.core.config import settings
from src.api.schemas import (
    ChatRequest,
    ChatResponse,
    HealthCheckResponse,
    ToolResultSchema,
    KnowledgeChunkSchema
)
from src.agent import orchestrator
from src.conversation import session_manager


# Create router
router = APIRouter(prefix="/api/v1", tags=["chatbot"])


# ============ Health Check ============

@router.get("/health", response_model=HealthCheckResponse)
async def health_check():
    """
    Health check endpoint
    فحص صحة الخدمة
    """
    return HealthCheckResponse(
        status="healthy",
        version=settings.APP_VERSION,
        components={
            "chat": "ready",
            "llm": "ready" if orchestrator.groq_client else "not_configured"
        }
    )


# ============ Chat Endpoint ============

@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Main chat endpoint
    نقطة المحادثة الرئيسية
    
    أرسل رسالتك وسأساعدك في رعاية نباتاتك! 🌱
    """
    try:
        # Get or create session
        session = session_manager.get_or_create_session(
            session_id=request.session_id,
            user_id=request.user_id
        )
        
        # Add user context if provided
        if request.user_role:
            session.set_context("user_role", request.user_role)
        if request.plant_name:
            session.set_context("current_plant", request.plant_name)
        
        # Process message
        response = await orchestrator.process_message(
            message=request.message,
            image=request.image,
            sensor_data=request.sensor_data.model_dump() if request.sensor_data else None,
            conversation_history=session.get_history(),
            user_context=session.context
        )
        
        # Save to session
        session.add_user_message(
            content=request.message,
            image=request.image,
            sensor_data=request.sensor_data.model_dump() if request.sensor_data else None
        )
        session.add_assistant_message(content=response.content)
        
        # Build response
        tool_results = None
        if response.tool_results:
            tool_results = [
                ToolResultSchema(
                    status=r.status.value,
                    tool_name=r.tool_name,
                    tool_name_ar=r.tool_name_ar,
                    message_ar=r.message_ar,
                    data=r.data,
                    confidence=r.confidence,
                    error=r.error
                )
                for r in response.tool_results
            ]
        
        knowledge_chunks = None
        if response.retrieval_result and response.retrieval_result.chunks:
            knowledge_chunks = [
                KnowledgeChunkSchema(
                    id=c.id,
                    content=c.content,
                    score=c.score,
                    metadata=c.metadata
                )
                for c in response.retrieval_result.chunks
            ]
        
        return ChatResponse(
            content=response.content,
            session_id=session.session_id,
            tool_results=tool_results,
            knowledge_chunks=knowledge_chunks,
            intent=response.intent,
            confidence=response.confidence
        )
        
    except Exception as e:
        logger.exception(f"Chat error: {e}")
        raise HTTPException(
            status_code=500,
            detail={
                "error": str(e),
                "message_ar": "حدث خطأ في معالجة الرسالة"
            }
        )
