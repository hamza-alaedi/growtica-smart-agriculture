"""
Smart Agriculture Chatbot - API Schemas
نظام الزراعة الذكية - مخططات API

Pydantic models for request/response validation.
"""

from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field
from datetime import datetime


# ============ Request Schemas ============

class SensorDataSchema(BaseModel):
    """Sensor readings from IoT kit"""
    temperature: Optional[float] = Field(None, description="Temperature in °C")
    humidity: Optional[float] = Field(None, description="Air humidity %")
    soil_moisture: Optional[float] = Field(None, description="Soil moisture %")
    light: Optional[float] = Field(None, description="Light intensity in lux")
    ph: Optional[float] = Field(None, description="Soil pH level")
    
    class Config:
        json_schema_extra = {
            "example": {
                "temperature": 25.5,
                "humidity": 65,
                "soil_moisture": 45,
                "light": 5000,
                "ph": 6.5
            }
        }


class ChatRequest(BaseModel):
    """Chat message request"""
    message: str = Field(..., min_length=1, description="User message in Arabic")
    session_id: Optional[str] = Field(None, description="Session ID for context")
    image: Optional[str] = Field(None, description="Base64 encoded image")
    sensor_data: Optional[SensorDataSchema] = Field(None, description="Sensor readings")
    user_id: Optional[str] = Field(None, description="User identifier")
    user_role: Optional[str] = Field(None, description="User role (farmer/home_user/supplier)")
    plant_name: Optional[str] = Field(None, description="Known plant name for context")
    format_response: bool = Field(False, description="Return formatted text instead of markdown")
    
    class Config:
        json_schema_extra = {
            "example": {
                "message": "كيف أعتني بنبات الطماطم؟",
                "session_id": None,
                "user_role": "home_user"
            }
        }


class ToolRequest(BaseModel):
    """Direct tool execution request"""
    tool_name: str = Field(..., description="Tool to execute")
    image: Optional[str] = Field(None, description="Base64 encoded image")
    sensor_data: Optional[SensorDataSchema] = Field(None, description="Sensor readings")
    plant_name: Optional[str] = Field(None, description="Plant name if known")
    
    class Config:
        json_schema_extra = {
            "example": {
                "tool_name": "plant_identifier",
                "image": "<base64_encoded_image>"
            }
        }


class KnowledgeSearchRequest(BaseModel):
    """Knowledge base search request"""
    query: str = Field(..., min_length=1, description="Search query in Arabic")
    category: Optional[str] = Field(None, description="Category filter")
    plant_name: Optional[str] = Field(None, description="Plant name filter")
    top_k: Optional[int] = Field(5, ge=1, le=20, description="Number of results")
    
    class Config:
        json_schema_extra = {
            "example": {
                "query": "كيفية علاج البياض الدقيقي",
                "category": "diseases",
                "top_k": 5
            }
        }


# ============ Response Schemas ============

class ToolResultSchema(BaseModel):
    """Result from an AI tool"""
    status: str
    tool_name: str
    tool_name_ar: str
    message_ar: str
    data: Optional[Dict[str, Any]] = None
    confidence: Optional[float] = None
    error: Optional[str] = None


class KnowledgeChunkSchema(BaseModel):
    """A piece of retrieved knowledge"""
    id: str
    content: str
    score: float
    metadata: Dict[str, Any]


class ChatResponse(BaseModel):
    """Chat response"""
    content: str = Field(..., description="Response message in Arabic")
    session_id: str = Field(..., description="Session ID for follow-up")
    tool_results: Optional[List[ToolResultSchema]] = Field(None, description="Tool execution results")
    knowledge_chunks: Optional[List[KnowledgeChunkSchema]] = Field(None, description="Retrieved knowledge")
    intent: Optional[str] = Field(None, description="Detected intent")
    confidence: float = Field(1.0, description="Response confidence")
    timestamp: datetime = Field(default_factory=datetime.now)
    
    class Config:
        json_schema_extra = {
            "example": {
                "content": "الطماطم تحتاج للري كل 2-3 أيام...",
                "session_id": "abc123",
                "intent": "plant_care",
                "confidence": 0.95
            }
        }


class ToolResponse(BaseModel):
    """Direct tool execution response"""
    success: bool
    result: ToolResultSchema
    timestamp: datetime = Field(default_factory=datetime.now)


class SearchResponse(BaseModel):
    """Knowledge search response"""
    query: str
    results: List[KnowledgeChunkSchema]
    total_found: int
    timestamp: datetime = Field(default_factory=datetime.now)


class HealthCheckResponse(BaseModel):
    """Health check response"""
    status: str
    version: str
    components: Dict[str, str]
    timestamp: datetime = Field(default_factory=datetime.now)


class SessionInfo(BaseModel):
    """Session information"""
    session_id: str
    user_id: Optional[str]
    message_count: int
    context: Dict[str, Any]
    created_at: datetime
    updated_at: datetime


class ErrorResponse(BaseModel):
    """Error response"""
    error: str
    message_ar: str
    details: Optional[Dict[str, Any]] = None
    timestamp: datetime = Field(default_factory=datetime.now)
