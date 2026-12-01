"""
Smart Agriculture Chatbot - Base Tool Class
نظام الزراعة الذكية - الفئة الأساسية للأدوات

This module defines the abstract base class for all AI tools.
All tools (Plant ID, Disease Detection, etc.) inherit from this class.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Union
from dataclasses import dataclass, field
from enum import Enum
import base64
from pathlib import Path

from loguru import logger


class ToolStatus(str, Enum):
    """Tool execution status"""
    SUCCESS = "success"
    ERROR = "error"
    PENDING = "pending"
    NOT_AVAILABLE = "not_available"


@dataclass
class ToolResult:
    """
    Standardized result from any AI tool
    نتيجة موحدة من أي أداة ذكاء اصطناعي
    """
    status: ToolStatus
    tool_name: str
    tool_name_ar: str
    data: Optional[Dict[str, Any]] = None
    message_ar: str = ""
    message_en: str = ""
    confidence: Optional[float] = None
    raw_response: Optional[Any] = None
    error: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization"""
        return {
            "status": self.status.value,
            "tool_name": self.tool_name,
            "tool_name_ar": self.tool_name_ar,
            "data": self.data,
            "message_ar": self.message_ar,
            "message_en": self.message_en,
            "confidence": self.confidence,
            "error": self.error,
            "metadata": self.metadata
        }
    
    def get_summary_ar(self) -> str:
        """Get Arabic summary for LLM context"""
        if self.status == ToolStatus.SUCCESS:
            return f"✅ {self.tool_name_ar}: {self.message_ar}"
        elif self.status == ToolStatus.ERROR:
            return f"❌ {self.tool_name_ar}: خطأ - {self.error}"
        else:
            return f"⏳ {self.tool_name_ar}: {self.message_ar}"


class BaseTool(ABC):
    """
    Abstract base class for all AI tools
    الفئة الأساسية المجردة لجميع أدوات الذكاء الاصطناعي
    
    All AI tools must inherit from this class and implement:
    - name: Tool identifier
    - name_ar: Arabic name
    - description_ar: Arabic description
    - execute(): Main execution method
    """
    
    def __init__(self):
        self._is_available = True
        logger.info(f"🔧 Initialized tool: {self.name} ({self.name_ar})")
    
    @property
    @abstractmethod
    def name(self) -> str:
        """Tool identifier (English)"""
        pass
    
    @property
    @abstractmethod
    def name_ar(self) -> str:
        """Tool name in Arabic"""
        pass
    
    @property
    @abstractmethod
    def description_ar(self) -> str:
        """Tool description in Arabic for the LLM"""
        pass
    
    @property
    def is_available(self) -> bool:
        """Check if tool is currently available"""
        return self._is_available
    
    @abstractmethod
    async def execute(self, **kwargs) -> ToolResult:
        """
        Execute the tool with given parameters
        تنفيذ الأداة مع المعاملات المحددة
        
        Must be implemented by each tool.
        """
        pass
    
    def get_tool_schema(self) -> Dict[str, Any]:
        """
        Get tool schema for LLM function calling
        الحصول على مخطط الأداة لاستدعاء دوال النموذج اللغوي
        """
        return {
            "name": self.name,
            "name_ar": self.name_ar,
            "description": self.description_ar,
            "is_available": self.is_available
        }
    
    @staticmethod
    def encode_image(image_path: Union[str, Path]) -> str:
        """Encode image to base64"""
        with open(image_path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")
    
    @staticmethod
    def decode_image(base64_string: str) -> bytes:
        """Decode base64 to image bytes"""
        return base64.b64decode(base64_string)
    
    def _create_success_result(
        self,
        data: Dict[str, Any],
        message_ar: str,
        confidence: Optional[float] = None,
        **kwargs
    ) -> ToolResult:
        """Helper to create successful result"""
        return ToolResult(
            status=ToolStatus.SUCCESS,
            tool_name=self.name,
            tool_name_ar=self.name_ar,
            data=data,
            message_ar=message_ar,
            message_en=kwargs.get("message_en", ""),
            confidence=confidence,
            metadata=kwargs.get("metadata", {})
        )
    
    def _create_error_result(self, error: str, message_ar: str = "") -> ToolResult:
        """Helper to create error result"""
        return ToolResult(
            status=ToolStatus.ERROR,
            tool_name=self.name,
            tool_name_ar=self.name_ar,
            error=error,
            message_ar=message_ar or f"حدث خطأ في {self.name_ar}"
        )


@dataclass
class SensorData:
    """
    Sensor data structure from IoT kit
    هيكل بيانات المستشعرات من مجموعة إنترنت الأشياء
    """
    temperature: Optional[float] = None  # درجة الحرارة (°C)
    humidity: Optional[float] = None     # الرطوبة (%)
    soil_moisture: Optional[float] = None  # رطوبة التربة (%)
    light: Optional[float] = None        # الإضاءة (lux)
    ph: Optional[float] = None           # درجة الحموضة
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary, excluding None values"""
        return {k: v for k, v in {
            "temperature": self.temperature,
            "humidity": self.humidity,
            "soil_moisture": self.soil_moisture,
            "light": self.light,
            "ph": self.ph
        }.items() if v is not None}
    
    def get_summary_ar(self) -> str:
        """Get Arabic summary of sensor readings"""
        parts = []
        if self.temperature is not None:
            parts.append(f"درجة الحرارة: {self.temperature}°C")
        if self.humidity is not None:
            parts.append(f"الرطوبة: {self.humidity}%")
        if self.soil_moisture is not None:
            parts.append(f"رطوبة التربة: {self.soil_moisture}%")
        if self.light is not None:
            parts.append(f"الإضاءة: {self.light} لوكس")
        if self.ph is not None:
            parts.append(f"الحموضة: {self.ph}")
        
        return " | ".join(parts) if parts else "لا توجد قراءات متاحة"
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SensorData":
        """Create from dictionary"""
        return cls(
            temperature=data.get("temperature"),
            humidity=data.get("humidity"),
            soil_moisture=data.get("soil_moisture"),
            light=data.get("light"),
            ph=data.get("ph")
        )
