"""
Smart Agriculture Chatbot - Toxic Detector Tool
نظام الزراعة الذكية - أداة كشف السمية

Wraps the Plant Toxicity Detection AI core.
NOTE: This feature is still in development - output format may change.
"""

from typing import Optional, Union, Dict, Any
from pathlib import Path
from enum import Enum
import httpx
from loguru import logger

from src.core.config import settings
from src.ai_tools.base_tool import BaseTool, ToolResult, ToolStatus


class ToxicityLevel(str, Enum):
    """
    Toxicity classification levels
    مستويات تصنيف السمية
    
    NOTE: Adjust these based on your final model output
    """
    SAFE = "safe"                    # آمن
    LOW_TOXICITY = "low"             # سمية منخفضة
    MODERATE_TOXICITY = "moderate"   # سمية متوسطة
    HIGH_TOXICITY = "high"           # سمية عالية
    UNKNOWN = "unknown"              # غير محدد


class ToxicDetectorTool(BaseTool):
    """
    Plant Toxicity Detection Tool
    أداة كشف سمية النبات
    
    Input: Image of a plant
    Output: Toxicity status (format may vary - see NOTE)
    
    NOTE: This tool is still under development.
    Output may be:
    - Binary: toxic/not toxic
    - Multi-class: safe/low/moderate/high toxicity
    - With target info: toxic to humans/pets/children
    """
    
    @property
    def name(self) -> str:
        return "toxic_detector"
    
    @property
    def name_ar(self) -> str:
        return "كشف السمية"
    
    @property
    def description_ar(self) -> str:
        return "يحدد مستوى سمية النبات وخطورته على الإنسان والحيوانات الأليفة"
    
    # Toxicity level translations
    TOXICITY_TRANSLATIONS = {
        ToxicityLevel.SAFE: "آمن",
        ToxicityLevel.LOW_TOXICITY: "سمية منخفضة",
        ToxicityLevel.MODERATE_TOXICITY: "سمية متوسطة",
        ToxicityLevel.HIGH_TOXICITY: "سمية عالية",
        ToxicityLevel.UNKNOWN: "غير محدد"
    }
    
    # Warning messages based on toxicity
    TOXICITY_WARNINGS = {
        ToxicityLevel.SAFE: "هذا النبات آمن للإنسان والحيوانات الأليفة",
        ToxicityLevel.LOW_TOXICITY: "⚠️ قد يسبب تهيجاً خفيفاً - يُنصح بإبعاده عن الأطفال الصغار",
        ToxicityLevel.MODERATE_TOXICITY: "⚠️ سام بشكل متوسط - يجب إبعاده عن الأطفال والحيوانات",
        ToxicityLevel.HIGH_TOXICITY: "🚨 شديد السمية - خطر على الإنسان والحيوانات!",
        ToxicityLevel.UNKNOWN: "لم نتمكن من تحديد مستوى السمية"
    }
    
    async def execute(
        self,
        image: Optional[Union[str, bytes]] = None,
        image_path: Optional[Union[str, Path]] = None,
        plant_name: Optional[str] = None,
        **kwargs
    ) -> ToolResult:
        """
        Detect plant toxicity from image
        كشف سمية النبات من الصورة
        
        Args:
            image: Base64 encoded image or raw bytes
            image_path: Path to image file
            plant_name: Optional plant name (if already identified)
            
        Returns:
            ToolResult with toxicity data
            
        NOTE: Output format is flexible and may include:
            - is_toxic: bool
            - toxicity_level: ToxicityLevel
            - toxic_to: List[str] (humans, pets, children)
            - confidence: float
        """
        try:
            # Prepare image data
            if image_path:
                image_data = self.encode_image(image_path)
            elif isinstance(image, bytes):
                import base64
                image_data = base64.b64encode(image).decode("utf-8")
            elif isinstance(image, str):
                image_data = image
            else:
                return self._create_error_result(
                    error="No image provided",
                    message_ar="يرجى إرفاق صورة للنبات لفحص السمية"
                )
            
            # MOCK MODE - Return sample data for testing
            if settings.MOCK_AI_TOOLS:
                import random
                # 70% safe, 30% toxic
                is_safe = random.random() > 0.3
                
                if is_safe:
                    return self._create_success_result(
                        data={
                            "is_toxic": False,
                            "toxicity_level": "safe",
                            "toxicity_level_ar": "آمن",
                            "confidence": random.uniform(0.85, 0.95),
                            "warning_ar": "هذا النبات آمن للإنسان والحيوانات الأليفة",
                            "mock_mode": True
                        },
                        message_ar="النبات آمن وغير سام (وضع الاختبار)",
                        confidence=random.uniform(0.85, 0.95),
                        metadata={"source": "mock_data"}
                    )
                else:
                    levels = [
                        (ToxicityLevel.LOW_TOXICITY, "سمية منخفضة"),
                        (ToxicityLevel.MODERATE_TOXICITY, "سمية متوسطة"),
                        (ToxicityLevel.HIGH_TOXICITY, "سمية عالية"),
                    ]
                    level, level_ar = random.choice(levels)
                    return self._create_success_result(
                        data={
                            "is_toxic": True,
                            "toxicity_level": level.value,
                            "toxicity_level_ar": level_ar,
                            "confidence": random.uniform(0.75, 0.90),
                            "warning_ar": self.TOXICITY_WARNINGS.get(level, ""),
                            "mock_mode": True
                        },
                        message_ar=f"تحذير: {level_ar} (وضع الاختبار)",
                        confidence=random.uniform(0.75, 0.90),
                        metadata={"source": "mock_data"}
                    )
            
            # Prepare request payload
            payload = {"image": image_data}
            if plant_name:
                payload["plant_name"] = plant_name
            
            # Call existing backend API
            async with httpx.AsyncClient(timeout=30.0) as client:
                response = await client.post(
                    f"{settings.AI_TOOLS_BASE_URL}{settings.TOXIC_DETECT_ENDPOINT}",
                    json=payload,
                    headers={"Content-Type": "application/json"}
                )
                
                if response.status_code == 200:
                    result = response.json()
                    return self._parse_response(result, plant_name)
                    
                elif response.status_code == 501:
                    # Feature not implemented yet
                    logger.warning("Toxic detection feature not yet available")
                    return self._create_error_result(
                        error="Feature not available",
                        message_ar="ميزة كشف السمية قيد التطوير وستكون متاحة قريباً"
                    )
                else:
                    logger.error(f"Toxic Detection API error: {response.status_code}")
                    return self._create_error_result(
                        error=f"API Error: {response.status_code}",
                        message_ar="حدث خطأ في كشف السمية"
                    )
                    
        except httpx.TimeoutException:
            logger.error("Toxic Detection API timeout")
            return self._create_error_result(
                error="Timeout",
                message_ar="انتهت مهلة الاتصال. يرجى المحاولة مرة أخرى"
            )
        except httpx.ConnectError:
            # If API is not available (feature not ready)
            logger.warning("Toxic Detection API not reachable - feature may not be ready")
            return self._create_not_available_result()
        except Exception as e:
            logger.exception(f"Toxic detection error: {e}")
            return self._create_error_result(
                error=str(e),
                message_ar="حدث خطأ غير متوقع في كشف السمية"
            )
    
    def _parse_response(self, result: Dict[str, Any], plant_name: Optional[str]) -> ToolResult:
        """
        Parse API response - handles multiple output formats
        تحليل استجابة API - يتعامل مع صيغ إخراج متعددة
        
        NOTE: Adjust this method based on your final model output format
        """
        # Try to extract toxicity info in multiple ways
        # to handle different output formats
        
        # Format 1: Binary (is_toxic: bool)
        if "is_toxic" in result:
            is_toxic = result["is_toxic"]
            toxicity_level = ToxicityLevel.HIGH_TOXICITY if is_toxic else ToxicityLevel.SAFE
            
        # Format 2: Toxicity level string
        elif "toxicity_level" in result:
            level_str = result["toxicity_level"].lower()
            toxicity_level = self._parse_toxicity_level(level_str)
            is_toxic = toxicity_level != ToxicityLevel.SAFE
            
        # Format 3: Prediction/class name
        elif "prediction" in result or "class" in result:
            pred = result.get("prediction", result.get("class", "unknown"))
            is_toxic = "toxic" in pred.lower()
            toxicity_level = ToxicityLevel.HIGH_TOXICITY if is_toxic else ToxicityLevel.SAFE
            
        # Format 4: Score/probability
        elif "score" in result or "probability" in result:
            score = result.get("score", result.get("probability", 0.5))
            is_toxic = score > 0.5
            toxicity_level = self._score_to_level(score)
            
        else:
            # Unknown format
            toxicity_level = ToxicityLevel.UNKNOWN
            is_toxic = None
        
        # Extract additional info
        confidence = result.get("confidence", result.get("score", 0.0))
        toxic_to = result.get("toxic_to", [])  # e.g., ["humans", "pets", "children"]
        symptoms = result.get("symptoms", [])
        
        # Build response data
        data = {
            "is_toxic": is_toxic,
            "toxicity_level": toxicity_level.value,
            "toxicity_level_ar": self.TOXICITY_TRANSLATIONS.get(toxicity_level, "غير محدد"),
            "confidence": confidence,
            "toxic_to": toxic_to,
            "symptoms": symptoms,
            "warning_ar": self.TOXICITY_WARNINGS.get(toxicity_level, ""),
            "raw_result": result
        }
        
        return self._create_success_result(
            data=data,
            message_ar=self._format_result_message(toxicity_level, plant_name),
            confidence=confidence,
            metadata={
                "source": "toxic_detection_model",
                "plant_name": plant_name
            }
        )
    
    def _parse_toxicity_level(self, level_str: str) -> ToxicityLevel:
        """Parse toxicity level from string"""
        level_map = {
            "safe": ToxicityLevel.SAFE,
            "non-toxic": ToxicityLevel.SAFE,
            "nontoxic": ToxicityLevel.SAFE,
            "low": ToxicityLevel.LOW_TOXICITY,
            "mild": ToxicityLevel.LOW_TOXICITY,
            "moderate": ToxicityLevel.MODERATE_TOXICITY,
            "medium": ToxicityLevel.MODERATE_TOXICITY,
            "high": ToxicityLevel.HIGH_TOXICITY,
            "severe": ToxicityLevel.HIGH_TOXICITY,
            "toxic": ToxicityLevel.HIGH_TOXICITY,
            "dangerous": ToxicityLevel.HIGH_TOXICITY
        }
        return level_map.get(level_str.lower(), ToxicityLevel.UNKNOWN)
    
    def _score_to_level(self, score: float) -> ToxicityLevel:
        """Convert toxicity score to level"""
        if score < 0.3:
            return ToxicityLevel.SAFE
        elif score < 0.5:
            return ToxicityLevel.LOW_TOXICITY
        elif score < 0.7:
            return ToxicityLevel.MODERATE_TOXICITY
        else:
            return ToxicityLevel.HIGH_TOXICITY
    
    def _format_result_message(
        self,
        toxicity_level: ToxicityLevel,
        plant_name: Optional[str]
    ) -> str:
        """Format Arabic result message"""
        plant_text = f"نبات {plant_name}" if plant_name else "هذا النبات"
        level_ar = self.TOXICITY_TRANSLATIONS.get(toxicity_level, "غير محدد")
        
        if toxicity_level == ToxicityLevel.SAFE:
            return f"{plant_text} آمن وغير سام"
        elif toxicity_level == ToxicityLevel.UNKNOWN:
            return f"لم نتمكن من تحديد مستوى سمية {plant_text}"
        else:
            return f"{plant_text}: {level_ar}"
    
    def _create_not_available_result(self) -> ToolResult:
        """Create result for when feature is not available"""
        return ToolResult(
            status=ToolStatus.NOT_AVAILABLE,
            tool_name=self.name,
            tool_name_ar=self.name_ar,
            message_ar="ميزة كشف السمية قيد التطوير",
            error="Feature not yet implemented"
        )


# Singleton instance
toxic_detector = ToxicDetectorTool()
