"""
Smart Agriculture Chatbot - Session Manager
نظام الزراعة الذكية - مدير الجلسات

Manages conversation sessions and context.
"""

from typing import Dict, List, Optional, Any
from datetime import datetime, timedelta
from dataclasses import dataclass, field
import uuid
from loguru import logger

from src.core.config import settings
from src.agent.orchestrator import Message, MessageRole


@dataclass
class ConversationSession:
    """
    Represents a conversation session
    يمثل جلسة محادثة
    """
    session_id: str
    user_id: Optional[str] = None
    messages: List[Message] = field(default_factory=list)
    context: Dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    
    def add_message(self, message: Message):
        """Add a message to the session"""
        self.messages.append(message)
        self.updated_at = datetime.now()
    
    def add_user_message(self, content: str, **kwargs):
        """Add a user message"""
        self.add_message(Message(
            role=MessageRole.USER,
            content=content,
            **kwargs
        ))
    
    def add_assistant_message(self, content: str, **kwargs):
        """Add an assistant message"""
        self.add_message(Message(
            role=MessageRole.ASSISTANT,
            content=content,
            **kwargs
        ))
    
    def get_history(self, max_messages: int = None) -> List[Message]:
        """Get conversation history"""
        max_messages = max_messages or settings.MAX_CONVERSATION_HISTORY
        return self.messages[-max_messages:]
    
    def set_context(self, key: str, value: Any):
        """Set session context"""
        self.context[key] = value
        self.updated_at = datetime.now()
    
    def get_context(self, key: str, default: Any = None) -> Any:
        """Get session context"""
        return self.context.get(key, default)
    
    def is_expired(self) -> bool:
        """Check if session has expired"""
        timeout = timedelta(minutes=settings.SESSION_TIMEOUT_MINUTES)
        return datetime.now() - self.updated_at > timeout
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            "session_id": self.session_id,
            "user_id": self.user_id,
            "message_count": len(self.messages),
            "context": self.context,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat()
        }


class SessionManager:
    """
    Manages conversation sessions
    يدير جلسات المحادثة
    
    In-memory storage for simplicity.
    For production, use Redis or database.
    """
    
    def __init__(self):
        """Initialize session storage"""
        self._sessions: Dict[str, ConversationSession] = {}
        logger.info("📋 SessionManager initialized")
    
    def create_session(
        self,
        user_id: Optional[str] = None,
        initial_context: Optional[Dict[str, Any]] = None
    ) -> ConversationSession:
        """
        Create a new conversation session
        إنشاء جلسة محادثة جديدة
        """
        session_id = str(uuid.uuid4())
        session = ConversationSession(
            session_id=session_id,
            user_id=user_id,
            context=initial_context or {}
        )
        self._sessions[session_id] = session
        logger.debug(f"Created session: {session_id}")
        return session
    
    def get_session(self, session_id: str) -> Optional[ConversationSession]:
        """
        Get an existing session
        الحصول على جلسة موجودة
        """
        session = self._sessions.get(session_id)
        
        if session and session.is_expired():
            logger.debug(f"Session expired: {session_id}")
            self.delete_session(session_id)
            return None
        
        return session
    
    def get_or_create_session(
        self,
        session_id: Optional[str] = None,
        user_id: Optional[str] = None
    ) -> ConversationSession:
        """
        Get existing session or create new one
        الحصول على جلسة موجودة أو إنشاء جديدة
        """
        if session_id:
            session = self.get_session(session_id)
            if session:
                return session
        
        return self.create_session(user_id=user_id)
    
    def delete_session(self, session_id: str) -> bool:
        """Delete a session"""
        if session_id in self._sessions:
            del self._sessions[session_id]
            logger.debug(f"Deleted session: {session_id}")
            return True
        return False
    
    def cleanup_expired_sessions(self):
        """Remove all expired sessions"""
        expired = [
            sid for sid, session in self._sessions.items()
            if session.is_expired()
        ]
        for sid in expired:
            self.delete_session(sid)
        
        if expired:
            logger.info(f"Cleaned up {len(expired)} expired sessions")
    
    @property
    def active_session_count(self) -> int:
        """Get count of active sessions"""
        return len(self._sessions)
    
    def get_all_sessions(self) -> List[Dict[str, Any]]:
        """Get summary of all sessions"""
        return [session.to_dict() for session in self._sessions.values()]


# Singleton instance
session_manager = SessionManager()
