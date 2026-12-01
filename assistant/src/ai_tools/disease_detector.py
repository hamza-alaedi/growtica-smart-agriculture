"""
Smart Agriculture Chatbot - Disease Detector Tool
نظام الزراعة الذكية - أداة كشف الأمراض

Wraps the existing Plant Disease Detection AI core.
"""

from typing import Optional, Union, List, Dict, Any
from pathlib import Path
import httpx
from loguru import logger

from src.core.config import settings
from src.ai_tools.base_tool import BaseTool, ToolResult, ToolStatus


class DiseaseDetectorTool(BaseTool):
    """
    Plant Disease Detection Tool
    أداة كشف أمراض النبات
    
    Input: Image of plant leaves/stems showing symptoms
    Output: Disease name, confidence, and treatment suggestions
    """
    
    @property
    def name(self) -> str:
        return "disease_detector"
    
    @property
    def name_ar(self) -> str:
        return "كشف الأمراض"
    
    @property
    def description_ar(self) -> str:
        return "يكشف أمراض النبات من صورة الأوراق أو السيقان ويقدم اقتراحات للعلاج"
    
    # Common plant diseases with Arabic translations
    DISEASE_TRANSLATIONS = {
        "healthy": "سليم",
        "powdery_mildew": "البياض الدقيقي",
        "leaf_spot": "تبقع الأوراق",
        "rust": "الصدأ",
        "blight": "اللفحة",
        "mosaic_virus": "فيروس الموزاييك",
        "bacterial_spot": "التبقع البكتيري",
        "anthracnose": "الأنثراكنوز",
        "downy_mildew": "البياض الزغبي",
        "root_rot": "عفن الجذور",
        "fusarium_wilt": "ذبول الفيوزاريوم",
        "septoria_leaf_spot": "تبقع السبتوريا",
        "early_blight": "اللفحة المبكرة",
        "late_blight": "اللفحة المتأخرة",
        "yellow_leaf_curl": "تجعد الأوراق الأصفر",
        "target_spot": "البقعة الهدفية"
    }
    
    async def execute(
        self,
        image: Optional[Union[str, bytes]] = None,
        image_path: Optional[Union[str, Path]] = None,
        plant_name: Optional[str] = None,
        **kwargs
    ) -> ToolResult:
        """
        Detect disease from plant image
        كشف المرض من صورة النبات
        
        Args:
            image: Base64 encoded image or raw bytes
            image_path: Path to image file
            plant_name: Optional plant name for better diagnosis
            
        Returns:
            ToolResult with disease detection data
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
                    message_ar="يرجى إرفاق صورة تظهر أعراض المرض"
                )
            
            # MOCK MODE - Return sample data for testing
            if settings.MOCK_AI_TOOLS:
                import random
                # 60% chance healthy, 40% chance disease
                is_healthy = random.random() > 0.4
                
                if is_healthy:
                    return self._create_success_result(
                        data={
                            "disease_name": "healthy",
                            "disease_name_ar": "سليم",
                            "confidence": random.uniform(0.85, 0.95),
                            "is_healthy": True,
                            "mock_mode": True
                        },
                        message_ar="النبات يبدو سليماً ولا توجد علامات مرضية واضحة (وضع الاختبار)",
                        confidence=random.uniform(0.85, 0.95),
                        metadata={"source": "mock_data"}
                    )
                else:
                    mock_diseases = [
                        {"name": "powdery_mildew", "name_ar": "البياض الدقيقي"},
                        {"name": "leaf_spot", "name_ar": "تبقع الأوراق"},
                        {"name": "rust", "name_ar": "الصدأ"},
                        {"name": "blight", "name_ar": "اللفحة"},
                    ]
                    disease = random.choice(mock_diseases)
                    conf = random.uniform(0.7, 0.92)
                    return self._create_success_result(
                        data={
                            "disease_name": disease["name"],
                            "disease_name_ar": disease["name_ar"],
                            "confidence": conf,
                            "is_healthy": False,
                            "severity": "moderate",
                            "mock_mode": True
                        },
                        message_ar=f"تم الكشف عن: {disease['name_ar']} (وضع الاختبار)",
                        confidence=conf,
                        metadata={"source": "mock_data", "plant_name": plant_name}
                    )
            
            # Prepare request payload
            payload = {"image": image_data}
            if plant_name:
                payload["plant_name"] = plant_name
            
            # Call existing backend API
            async with httpx.AsyncClient(timeout=30.0) as client:
                response = await client.post(
                    f"{settings.AI_TOOLS_BASE_URL}{settings.DISEASE_DETECT_ENDPOINT}",
                    json=payload,
                    headers={"Content-Type": "application/json"}
                )
                
                if response.status_code == 200:
                    result = response.json()
                    
                    # Extract data from your backend response
                    disease_name = result.get("disease", result.get("name", "غير معروف"))
                    disease_name_ar = self._translate_disease(disease_name)
                    confidence = result.get("confidence", result.get("score", 0.0))
                    is_healthy = disease_name.lower() == "healthy" or confidence < 0.3
                    
                    # Get additional info if available
                    treatments = result.get("treatments", [])
                    severity = result.get("severity", "unknown")
                    
                    return self._create_success_result(
                        data={
                            "disease_name": disease_name,
                            "disease_name_ar": disease_name_ar,
                            "confidence": confidence,
                            "is_healthy": is_healthy,
                            "severity": severity,
                            "treatments": treatments,
                            "raw_result": result
                        },
                        message_ar=self._format_result_message(
                            disease_name_ar, confidence, is_healthy
                        ),
                        confidence=confidence,
                        metadata={
                            "source": "disease_detection_model",
                            "plant_name": plant_name
                        }
                    )
                else:
                    logger.error(f"Disease Detection API error: {response.status_code}")
                    return self._create_error_result(
                        error=f"API Error: {response.status_code}",
                        message_ar="حدث خطأ في كشف المرض"
                    )
                    
        except httpx.TimeoutException:
            logger.error("Disease Detection API timeout")
            return self._create_error_result(
                error="Timeout",
                message_ar="انتهت مهلة الاتصال. يرجى المحاولة مرة أخرى"
            )
        except Exception as e:
            logger.exception(f"Disease detection error: {e}")
            return self._create_error_result(
                error=str(e),
                message_ar="حدث خطأ غير متوقع في كشف المرض"
            )
    
    def _translate_disease(self, disease_name: str) -> str:
        """Translate disease name to Arabic"""
        # Normalize the name
        normalized = disease_name.lower().replace(" ", "_").replace("-", "_")
        return self.DISEASE_TRANSLATIONS.get(normalized, disease_name)
    
    def _format_result_message(
        self,
        disease_ar: str,
        confidence: float,
        is_healthy: bool
    ) -> str:
        """Format Arabic result message"""
        if is_healthy:
            return "النبات يبدو سليماً ولا توجد علامات مرضية واضحة"
        
        confidence_text = ""
        if confidence >= 0.9:
            confidence_text = "بثقة عالية جداً"
        elif confidence >= 0.7:
            confidence_text = "بثقة عالية"
        elif confidence >= 0.5:
            confidence_text = "بثقة متوسطة"
        else:
            confidence_text = "بثقة منخفضة"
        
        return f"تم الكشف عن: {disease_ar} ({confidence_text} - {confidence*100:.1f}%)"
    
    def get_treatment_prompt(self, disease_name_ar: str, plant_name: str = None) -> str:
        """
        Generate prompt for getting treatment from RAG/LLM
        توليد سؤال للحصول على العلاج من قاعدة المعرفة
        """
        plant_context = f" في نبات {plant_name}" if plant_name else ""
        return f"ما هو علاج مرض {disease_name_ar}{plant_context}؟"


# Singleton instance
disease_detector = DiseaseDetectorTool()
