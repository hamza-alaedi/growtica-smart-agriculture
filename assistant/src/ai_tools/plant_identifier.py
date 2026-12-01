"""
Smart Agriculture Chatbot - Plant Identifier Tool
نظام الزراعة الذكية - أداة التعرف على النبات

Wraps the existing Plant Identification AI core.
"""

from typing import Optional, Union
from pathlib import Path
import httpx
from loguru import logger

from src.core.config import settings
from src.ai_tools.base_tool import BaseTool, ToolResult, ToolStatus


class PlantIdentifierTool(BaseTool):
    """
    Plant Identification Tool
    أداة التعرف على النبات
    
    Input: Image of a plant
    Output: Plant name, scientific name, and basic info
    """
    
    @property
    def name(self) -> str:
        return "plant_identifier"
    
    @property
    def name_ar(self) -> str:
        return "التعرف على النبات"
    
    @property
    def description_ar(self) -> str:
        return "يتعرف على اسم النبات من صورته ويقدم معلومات أساسية عنه"
    
    async def execute(
        self,
        image: Optional[Union[str, bytes]] = None,
        image_path: Optional[Union[str, Path]] = None,
        **kwargs
    ) -> ToolResult:
        """
        Identify plant from image
        التعرف على النبات من الصورة
        
        Args:
            image: Base64 encoded image or raw bytes
            image_path: Path to image file
            
        Returns:
            ToolResult with plant identification data
        """
        try:
            # Prepare image data
            if image_path:
                image_data = self.encode_image(image_path)
            elif isinstance(image, bytes):
                import base64
                image_data = base64.b64encode(image).decode("utf-8")
            elif isinstance(image, str):
                image_data = image  # Already base64
            else:
                return self._create_error_result(
                    error="No image provided",
                    message_ar="يرجى إرفاق صورة للنبات"
                )
            
            # MOCK MODE - Return sample data for testing
            if settings.MOCK_AI_TOOLS:
                import random
                mock_plants = [
                    {"name": "Tomato", "name_ar": "طماطم", "scientific": "Solanum lycopersicum"},
                    {"name": "Basil", "name_ar": "ريحان", "scientific": "Ocimum basilicum"},
                    {"name": "Mint", "name_ar": "نعناع", "scientific": "Mentha"},
                    {"name": "Rose", "name_ar": "ورد", "scientific": "Rosa"},
                    {"name": "Cucumber", "name_ar": "خيار", "scientific": "Cucumis sativus"},
                ]
                plant = random.choice(mock_plants)
                return self._create_success_result(
                    data={
                        "plant_name": plant["name"],
                        "plant_name_ar": plant["name_ar"],
                        "scientific_name": plant["scientific"],
                        "confidence": random.uniform(0.85, 0.98),
                        "mock_mode": True
                    },
                    message_ar=f"تم التعرف على النبات: {plant['name_ar']} (وضع الاختبار)",
                    confidence=random.uniform(0.85, 0.98),
                    metadata={"source": "mock_data"}
                )
            
            # Call existing backend API
            async with httpx.AsyncClient(timeout=30.0) as client:
                response = await client.post(
                    f"{settings.AI_TOOLS_BASE_URL}{settings.PLANT_ID_ENDPOINT}",
                    json={"image": image_data},
                    headers={"Content-Type": "application/json"}
                )
                
                if response.status_code == 200:
                    result = response.json()
                    
                    # Extract data from your backend response
                    # Adjust field names based on your actual API response
                    plant_name = result.get("name", result.get("plant_name", "غير معروف"))
                    plant_name_ar = result.get("name_ar", plant_name)
                    scientific_name = result.get("scientific_name", "")
                    confidence = result.get("confidence", result.get("score", 0.0))
                    
                    return self._create_success_result(
                        data={
                            "plant_name": plant_name,
                            "plant_name_ar": plant_name_ar,
                            "scientific_name": scientific_name,
                            "confidence": confidence,
                            "raw_result": result
                        },
                        message_ar=f"تم التعرف على النبات: {plant_name_ar}",
                        confidence=confidence,
                        metadata={"source": "plant_id_model"}
                    )
                else:
                    logger.error(f"Plant ID API error: {response.status_code}")
                    return self._create_error_result(
                        error=f"API Error: {response.status_code}",
                        message_ar="حدث خطأ في التعرف على النبات"
                    )
                    
        except httpx.TimeoutException:
            logger.error("Plant ID API timeout")
            return self._create_error_result(
                error="Timeout",
                message_ar="انتهت مهلة الاتصال. يرجى المحاولة مرة أخرى"
            )
        except Exception as e:
            logger.exception(f"Plant identification error: {e}")
            return self._create_error_result(
                error=str(e),
                message_ar="حدث خطأ غير متوقع"
            )
    
    async def execute_local(
        self,
        image: Union[str, bytes],
        model=None
    ) -> ToolResult:
        """
        Execute locally using the model directly (alternative to API call)
        التنفيذ محلياً باستخدام النموذج مباشرة
        
        Use this if you want to call the model directly instead of through API.
        Implement based on your model's interface.
        """
        # This is a placeholder - implement based on your actual model
        # Example:
        # prediction = model.predict(image)
        # return self._create_success_result(...)
        
        return self._create_error_result(
            error="Local execution not implemented",
            message_ar="التنفيذ المحلي غير متاح حالياً"
        )


# Singleton instance
plant_identifier = PlantIdentifierTool()
