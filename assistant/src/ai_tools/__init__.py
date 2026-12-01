"""
Smart Agriculture Chatbot - AI Tools Module
نظام الزراعة الذكية - وحدة أدوات الذكاء الاصطناعي
"""

from src.ai_tools.base_tool import BaseTool, ToolResult, ToolStatus, SensorData
from src.ai_tools.plant_identifier import plant_identifier, PlantIdentifierTool
from src.ai_tools.disease_detector import disease_detector, DiseaseDetectorTool
from src.ai_tools.toxic_detector import toxic_detector, ToxicDetectorTool
from src.ai_tools.life_analyzer import life_analyzer, LifeAnalyzerTool
from src.ai_tools.tool_manager import tool_manager, ToolManager

__all__ = [
    # Base classes
    "BaseTool",
    "ToolResult",
    "ToolStatus",
    "SensorData",
    
    # Tool classes
    "PlantIdentifierTool",
    "DiseaseDetectorTool",
    "ToxicDetectorTool",
    "LifeAnalyzerTool",
    
    # Singleton instances
    "plant_identifier",
    "disease_detector",
    "toxic_detector",
    "life_analyzer",
    
    # Manager
    "ToolManager",
    "tool_manager"
]
