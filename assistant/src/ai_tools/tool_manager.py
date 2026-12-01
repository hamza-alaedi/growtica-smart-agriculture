"""
Smart Agriculture Chatbot - Tool Manager
نظام الزراعة الذكية - مدير الأدوات

Orchestrates all AI tools and provides a unified interface.
"""

from typing import Dict, List, Optional, Any, Union
from pathlib import Path
from loguru import logger

from src.ai_tools.base_tool import BaseTool, ToolResult, ToolStatus, SensorData
from src.ai_tools.plant_identifier import plant_identifier, PlantIdentifierTool
from src.ai_tools.disease_detector import disease_detector, DiseaseDetectorTool
from src.ai_tools.toxic_detector import toxic_detector, ToxicDetectorTool
from src.ai_tools.life_analyzer import life_analyzer, LifeAnalyzerTool


class ToolManager:
    """
    Manages all AI tools and provides unified execution interface
    يدير جميع أدوات الذكاء الاصطناعي ويوفر واجهة تنفيذ موحدة
    """
    
    def __init__(self):
        """Initialize with all available tools"""
        self._tools: Dict[str, BaseTool] = {
            "plant_identifier": plant_identifier,
            "disease_detector": disease_detector,
            "toxic_detector": toxic_detector,
            "life_analyzer": life_analyzer
        }
        logger.info(f"🔧 ToolManager initialized with {len(self._tools)} tools")
    
    @property
    def available_tools(self) -> List[str]:
        """Get list of available tool names"""
        return [name for name, tool in self._tools.items() if tool.is_available]
    
    @property
    def all_tools(self) -> Dict[str, BaseTool]:
        """Get all registered tools"""
        return self._tools
    
    def get_tool(self, tool_name: str) -> Optional[BaseTool]:
        """Get a specific tool by name"""
        return self._tools.get(tool_name)
    
    def get_tools_schema(self) -> List[Dict[str, Any]]:
        """
        Get schema for all tools (for LLM function calling)
        الحصول على مخطط جميع الأدوات (لاستدعاء دوال النموذج اللغوي)
        """
        return [tool.get_tool_schema() for tool in self._tools.values()]
    
    def get_tools_description_ar(self) -> str:
        """
        Get Arabic description of all tools for system prompt
        الحصول على وصف عربي لجميع الأدوات للسياق
        """
        descriptions = []
        for name, tool in self._tools.items():
            status = "متاح ✅" if tool.is_available else "غير متاح ❌"
            descriptions.append(f"- {tool.name_ar} ({name}): {tool.description_ar} [{status}]")
        return "\n".join(descriptions)
    
    async def execute_tool(
        self,
        tool_name: str,
        **kwargs
    ) -> ToolResult:
        """
        Execute a specific tool
        تنفيذ أداة محددة
        
        Args:
            tool_name: Name of the tool to execute
            **kwargs: Arguments to pass to the tool
            
        Returns:
            ToolResult from the executed tool
        """
        tool = self._tools.get(tool_name)
        if not tool:
            logger.error(f"Tool not found: {tool_name}")
            return ToolResult(
                status=ToolStatus.ERROR,
                tool_name=tool_name,
                tool_name_ar=tool_name,
                error=f"Tool '{tool_name}' not found",
                message_ar=f"الأداة '{tool_name}' غير موجودة"
            )
        
        if not tool.is_available:
            logger.warning(f"Tool not available: {tool_name}")
            return ToolResult(
                status=ToolStatus.NOT_AVAILABLE,
                tool_name=tool.name,
                tool_name_ar=tool.name_ar,
                error="Tool not available",
                message_ar=f"الأداة {tool.name_ar} غير متاحة حالياً"
            )
        
        logger.info(f"Executing tool: {tool_name}")
        return await tool.execute(**kwargs)
    
    async def identify_plant(
        self,
        image: Optional[Union[str, bytes]] = None,
        image_path: Optional[Union[str, Path]] = None
    ) -> ToolResult:
        """
        Convenience method for plant identification
        طريقة مختصرة للتعرف على النبات
        """
        return await self.execute_tool(
            "plant_identifier",
            image=image,
            image_path=image_path
        )
    
    async def detect_disease(
        self,
        image: Optional[Union[str, bytes]] = None,
        image_path: Optional[Union[str, Path]] = None,
        plant_name: Optional[str] = None
    ) -> ToolResult:
        """
        Convenience method for disease detection
        طريقة مختصرة لكشف الأمراض
        """
        return await self.execute_tool(
            "disease_detector",
            image=image,
            image_path=image_path,
            plant_name=plant_name
        )
    
    async def check_toxicity(
        self,
        image: Optional[Union[str, bytes]] = None,
        image_path: Optional[Union[str, Path]] = None,
        plant_name: Optional[str] = None
    ) -> ToolResult:
        """
        Convenience method for toxicity check
        طريقة مختصرة لفحص السمية
        """
        return await self.execute_tool(
            "toxic_detector",
            image=image,
            image_path=image_path,
            plant_name=plant_name
        )
    
    async def analyze_health(
        self,
        sensor_data: Optional[SensorData] = None,
        sensors_dict: Optional[Dict[str, float]] = None,
        plant_name: Optional[str] = None
    ) -> ToolResult:
        """
        Convenience method for health analysis
        طريقة مختصرة لتحليل الصحة
        """
        return await self.execute_tool(
            "life_analyzer",
            sensor_data=sensor_data,
            sensors_dict=sensors_dict,
            plant_name=plant_name
        )
    
    async def full_analysis(
        self,
        image: Optional[Union[str, bytes]] = None,
        sensor_data: Optional[SensorData] = None,
        check_toxicity: bool = False
    ) -> Dict[str, ToolResult]:
        """
        Perform full plant analysis (ID + Disease + optionally Toxicity + Health)
        تحليل شامل للنبات
        
        Args:
            image: Plant image
            sensor_data: Sensor readings
            check_toxicity: Whether to check toxicity
            
        Returns:
            Dictionary of results from each tool
        """
        results: Dict[str, ToolResult] = {}
        plant_name = None
        
        # Step 1: Identify plant
        if image:
            results["plant_identifier"] = await self.identify_plant(image=image)
            if results["plant_identifier"].status == ToolStatus.SUCCESS:
                plant_name = results["plant_identifier"].data.get("plant_name_ar")
                
                # Step 2: Check for diseases
                results["disease_detector"] = await self.detect_disease(
                    image=image,
                    plant_name=plant_name
                )
                
                # Step 3: Check toxicity (optional)
                if check_toxicity:
                    results["toxic_detector"] = await self.check_toxicity(
                        image=image,
                        plant_name=plant_name
                    )
        
        # Step 4: Analyze health from sensors
        if sensor_data:
            results["life_analyzer"] = await self.analyze_health(
                sensor_data=sensor_data,
                plant_name=plant_name
            )
        
        return results
    
    def format_results_for_llm(self, results: Dict[str, ToolResult]) -> str:
        """
        Format tool results for LLM context
        تنسيق نتائج الأدوات لسياق النموذج اللغوي
        """
        formatted_parts = ["## نتائج تحليل الأدوات:"]
        
        for tool_name, result in results.items():
            formatted_parts.append(f"\n### {result.tool_name_ar}")
            formatted_parts.append(result.get_summary_ar())
            
            if result.status == ToolStatus.SUCCESS and result.data:
                # Add relevant details
                if tool_name == "plant_identifier":
                    formatted_parts.append(f"- الاسم: {result.data.get('plant_name_ar', 'غير معروف')}")
                    if result.data.get('scientific_name'):
                        formatted_parts.append(f"- الاسم العلمي: {result.data.get('scientific_name')}")
                
                elif tool_name == "disease_detector":
                    if result.data.get("is_healthy"):
                        formatted_parts.append("- الحالة: سليم")
                    else:
                        formatted_parts.append(f"- المرض: {result.data.get('disease_name_ar', 'غير معروف')}")
                
                elif tool_name == "life_analyzer":
                    formatted_parts.append(f"- الحالة: {result.data.get('health_status_ar', 'غير محدد')}")
                    if result.data.get("recommendations"):
                        formatted_parts.append("- التوصيات:")
                        for rec in result.data["recommendations"][:3]:
                            formatted_parts.append(f"  • {rec}")
        
        return "\n".join(formatted_parts)


# Global singleton instance
tool_manager = ToolManager()
