"""
Smart Agriculture Chatbot - Life Analyzer Tool
نظام الزراعة الذكية - أداة تحليل صحة النبات

Analyzes plant health based on IoT sensor readings.
"""

from typing import Optional, Dict, Any, List
from enum import Enum
import httpx
from loguru import logger

from src.core.config import settings
from src.ai_tools.base_tool import BaseTool, ToolResult, ToolStatus, SensorData


class HealthStatus(str, Enum):
    """
    Plant health status classification
    تصنيف حالة صحة النبات
    """
    HEALTHY = "healthy"           # صحي
    WARNING = "warning"           # يحتاج انتباه (متوسط)
    CRITICAL = "critical"         # حرج / غير صحي
    UNKNOWN = "unknown"           # غير محدد


class LifeAnalyzerTool(BaseTool):
    """
    Plant Life/Health Analyzer Tool
    أداة تحليل حياة/صحة النبات
    
    Input: Sensor values (temperature, humidity, soil moisture, light, pH)
    Output: Health status with recommendations
    """
    
    @property
    def name(self) -> str:
        return "life_analyzer"
    
    @property
    def name_ar(self) -> str:
        return "تحليل صحة النبات"
    
    @property
    def description_ar(self) -> str:
        return "يحلل صحة النبات بناءً على قراءات المستشعرات ويقدم توصيات للعناية"
    
    # Health status translations
    STATUS_TRANSLATIONS = {
        HealthStatus.HEALTHY: "صحي ✅",
        HealthStatus.WARNING: "يحتاج انتباه ⚠️",
        HealthStatus.CRITICAL: "حالة حرجة 🚨",
        HealthStatus.UNKNOWN: "غير محدد"
    }
    
    # Sensor parameter names in Arabic
    SENSOR_NAMES_AR = {
        "temperature": "درجة الحرارة",
        "humidity": "الرطوبة الجوية",
        "soil_moisture": "رطوبة التربة",
        "light": "الإضاءة",
        "ph": "درجة الحموضة"
    }
    
    async def execute(
        self,
        sensor_data: Optional[SensorData] = None,
        sensors_dict: Optional[Dict[str, float]] = None,
        plant_name: Optional[str] = None,
        **kwargs
    ) -> ToolResult:
        """
        Analyze plant health from sensor readings
        تحليل صحة النبات من قراءات المستشعرات
        
        Args:
            sensor_data: SensorData object with readings
            sensors_dict: Alternative - dict with sensor values
            plant_name: Plant name for plant-specific analysis
            
        Returns:
            ToolResult with health analysis
        """
        try:
            # Prepare sensor data
            if sensors_dict:
                sensor_data = SensorData.from_dict(sensors_dict)
            
            if not sensor_data:
                return self._create_error_result(
                    error="No sensor data provided",
                    message_ar="يرجى تقديم قراءات المستشعرات للتحليل"
                )
            
            # Validate we have at least some readings
            sensor_dict = sensor_data.to_dict()
            if not sensor_dict:
                return self._create_error_result(
                    error="Empty sensor data",
                    message_ar="لا توجد قراءات صالحة من المستشعرات"
                )
            
            # MOCK MODE - Use local analysis (works without backend)
            if settings.MOCK_AI_TOOLS:
                logger.info("Using mock/local analysis for life analyzer")
                result = self._local_analysis(sensor_data, plant_name)
                result.data["mock_mode"] = True
                return result
            
            # Prepare request payload
            payload = {
                "sensors": sensor_dict
            }
            if plant_name:
                payload["plant_name"] = plant_name
            
            # Call existing backend API
            async with httpx.AsyncClient(timeout=30.0) as client:
                response = await client.post(
                    f"{settings.AI_TOOLS_BASE_URL}{settings.LIFE_ANALYZER_ENDPOINT}",
                    json=payload,
                    headers={"Content-Type": "application/json"}
                )
                
                if response.status_code == 200:
                    result = response.json()
                    return self._parse_response(result, sensor_data, plant_name)
                else:
                    logger.error(f"Life Analyzer API error: {response.status_code}")
                    # Fallback to local analysis if API fails
                    return self._local_analysis(sensor_data, plant_name)
                    
        except httpx.ConnectError:
            logger.warning("Life Analyzer API not reachable - using local analysis")
            return self._local_analysis(sensor_data, plant_name)
        except httpx.TimeoutException:
            logger.error("Life Analyzer API timeout")
            return self._local_analysis(sensor_data, plant_name)
        except Exception as e:
            logger.exception(f"Life analyzer error: {e}")
            return self._create_error_result(
                error=str(e),
                message_ar="حدث خطأ في تحليل صحة النبات"
            )
    
    def _parse_response(
        self,
        result: Dict[str, Any],
        sensor_data: SensorData,
        plant_name: Optional[str]
    ) -> ToolResult:
        """Parse API response"""
        # Extract health status
        status_str = result.get("status", result.get("health_status", "unknown"))
        health_status = self._parse_health_status(status_str)
        
        # Extract additional data
        issues = result.get("issues", [])
        recommendations = result.get("recommendations", [])
        confidence = result.get("confidence", 0.8)
        
        # Build data
        data = {
            "health_status": health_status.value,
            "health_status_ar": self.STATUS_TRANSLATIONS.get(health_status, "غير محدد"),
            "sensor_readings": sensor_data.to_dict(),
            "sensor_summary_ar": sensor_data.get_summary_ar(),
            "issues": issues,
            "recommendations": recommendations,
            "confidence": confidence,
            "raw_result": result
        }
        
        return self._create_success_result(
            data=data,
            message_ar=self._format_result_message(health_status, issues, plant_name),
            confidence=confidence,
            metadata={
                "source": "life_analyzer_model",
                "plant_name": plant_name,
                "sensor_count": len(sensor_data.to_dict())
            }
        )
    
    def _local_analysis(
        self,
        sensor_data: SensorData,
        plant_name: Optional[str]
    ) -> ToolResult:
        """
        Perform local analysis using thresholds
        التحليل المحلي باستخدام القيم المرجعية
        
        Fallback when API is unavailable
        """
        issues: List[Dict[str, Any]] = []
        recommendations: List[str] = []
        thresholds = settings.SENSOR_THRESHOLDS
        
        # Check each sensor against thresholds
        if sensor_data.temperature is not None:
            temp_th = thresholds["temperature"]
            if sensor_data.temperature < temp_th["min"]:
                issues.append({
                    "sensor": "temperature",
                    "sensor_ar": "درجة الحرارة",
                    "status": "low",
                    "status_ar": "منخفضة",
                    "value": sensor_data.temperature,
                    "threshold": f"{temp_th['min']}-{temp_th['max']}{temp_th['unit']}"
                })
                recommendations.append("زيادة درجة الحرارة المحيطة بالنبات")
            elif sensor_data.temperature > temp_th["max"]:
                issues.append({
                    "sensor": "temperature",
                    "sensor_ar": "درجة الحرارة",
                    "status": "high",
                    "status_ar": "مرتفعة",
                    "value": sensor_data.temperature,
                    "threshold": f"{temp_th['min']}-{temp_th['max']}{temp_th['unit']}"
                })
                recommendations.append("نقل النبات لمكان أبرد أو توفير تهوية")
        
        if sensor_data.humidity is not None:
            hum_th = thresholds["humidity"]
            if sensor_data.humidity < hum_th["min"]:
                issues.append({
                    "sensor": "humidity",
                    "sensor_ar": "الرطوبة الجوية",
                    "status": "low",
                    "status_ar": "منخفضة",
                    "value": sensor_data.humidity,
                    "threshold": f"{hum_th['min']}-{hum_th['max']}{hum_th['unit']}"
                })
                recommendations.append("رش الأوراق بالماء أو استخدام مرطب هواء")
            elif sensor_data.humidity > hum_th["max"]:
                issues.append({
                    "sensor": "humidity",
                    "sensor_ar": "الرطوبة الجوية",
                    "status": "high",
                    "status_ar": "مرتفعة",
                    "value": sensor_data.humidity,
                    "threshold": f"{hum_th['min']}-{hum_th['max']}{hum_th['unit']}"
                })
                recommendations.append("تحسين التهوية لتقليل الرطوبة")
        
        if sensor_data.soil_moisture is not None:
            soil_th = thresholds["soil_moisture"]
            if sensor_data.soil_moisture < soil_th["min"]:
                issues.append({
                    "sensor": "soil_moisture",
                    "sensor_ar": "رطوبة التربة",
                    "status": "low",
                    "status_ar": "منخفضة",
                    "value": sensor_data.soil_moisture,
                    "threshold": f"{soil_th['min']}-{soil_th['max']}{soil_th['unit']}"
                })
                recommendations.append("ري النبات فوراً - التربة جافة جداً")
            elif sensor_data.soil_moisture > soil_th["max"]:
                issues.append({
                    "sensor": "soil_moisture",
                    "sensor_ar": "رطوبة التربة",
                    "status": "high",
                    "status_ar": "مرتفعة",
                    "value": sensor_data.soil_moisture,
                    "threshold": f"{soil_th['min']}-{soil_th['max']}{soil_th['unit']}"
                })
                recommendations.append("تقليل الري - احذر من تعفن الجذور")
        
        if sensor_data.light is not None:
            light_th = thresholds["light"]
            if sensor_data.light < light_th["min"]:
                issues.append({
                    "sensor": "light",
                    "sensor_ar": "الإضاءة",
                    "status": "low",
                    "status_ar": "منخفضة",
                    "value": sensor_data.light,
                    "threshold": f"{light_th['min']}-{light_th['max']}{light_th['unit']}"
                })
                recommendations.append("نقل النبات لمكان أكثر إضاءة")
            elif sensor_data.light > light_th["max"]:
                issues.append({
                    "sensor": "light",
                    "sensor_ar": "الإضاءة",
                    "status": "high",
                    "status_ar": "مرتفعة",
                    "value": sensor_data.light,
                    "threshold": f"{light_th['min']}-{light_th['max']}{light_th['unit']}"
                })
                recommendations.append("حماية النبات من أشعة الشمس المباشرة")
        
        if sensor_data.ph is not None:
            ph_th = thresholds["ph"]
            if sensor_data.ph < ph_th["min"]:
                issues.append({
                    "sensor": "ph",
                    "sensor_ar": "درجة الحموضة",
                    "status": "low",
                    "status_ar": "حمضية",
                    "value": sensor_data.ph,
                    "threshold": f"{ph_th['min']}-{ph_th['max']}"
                })
                recommendations.append("إضافة جير لرفع حموضة التربة")
            elif sensor_data.ph > ph_th["max"]:
                issues.append({
                    "sensor": "ph",
                    "sensor_ar": "درجة الحموضة",
                    "status": "high",
                    "status_ar": "قلوية",
                    "value": sensor_data.ph,
                    "threshold": f"{ph_th['min']}-{ph_th['max']}"
                })
                recommendations.append("إضافة كبريت لخفض حموضة التربة")
        
        # Determine overall health status
        if len(issues) == 0:
            health_status = HealthStatus.HEALTHY
        elif len(issues) <= 2:
            health_status = HealthStatus.WARNING
        else:
            health_status = HealthStatus.CRITICAL
        
        # Build result
        data = {
            "health_status": health_status.value,
            "health_status_ar": self.STATUS_TRANSLATIONS.get(health_status, "غير محدد"),
            "sensor_readings": sensor_data.to_dict(),
            "sensor_summary_ar": sensor_data.get_summary_ar(),
            "issues": issues,
            "issues_count": len(issues),
            "recommendations": recommendations,
            "confidence": 0.75,  # Lower confidence for local analysis
            "analysis_type": "local"
        }
        
        return self._create_success_result(
            data=data,
            message_ar=self._format_result_message(health_status, issues, plant_name),
            confidence=0.75,
            metadata={
                "source": "local_threshold_analysis",
                "plant_name": plant_name,
                "sensor_count": len(sensor_data.to_dict())
            }
        )
    
    def _parse_health_status(self, status_str: str) -> HealthStatus:
        """Parse health status from string"""
        status_map = {
            "healthy": HealthStatus.HEALTHY,
            "good": HealthStatus.HEALTHY,
            "صحي": HealthStatus.HEALTHY,
            "warning": HealthStatus.WARNING,
            "moderate": HealthStatus.WARNING,
            "attention": HealthStatus.WARNING,
            "يحتاج انتباه": HealthStatus.WARNING,
            "متوسط": HealthStatus.WARNING,
            "critical": HealthStatus.CRITICAL,
            "unhealthy": HealthStatus.CRITICAL,
            "bad": HealthStatus.CRITICAL,
            "danger": HealthStatus.CRITICAL,
            "غير صحي": HealthStatus.CRITICAL,
            "حرج": HealthStatus.CRITICAL
        }
        return status_map.get(status_str.lower(), HealthStatus.UNKNOWN)
    
    def _format_result_message(
        self,
        health_status: HealthStatus,
        issues: List[Dict],
        plant_name: Optional[str]
    ) -> str:
        """Format Arabic result message"""
        plant_text = f"نبات {plant_name}" if plant_name else "النبات"
        status_ar = self.STATUS_TRANSLATIONS.get(health_status, "غير محدد")
        
        if health_status == HealthStatus.HEALTHY:
            return f"حالة {plant_text}: {status_ar} - جميع القراءات ضمن المعدل الطبيعي"
        elif health_status == HealthStatus.WARNING:
            issue_names = [i.get("sensor_ar", "") for i in issues[:2]]
            return f"حالة {plant_text}: {status_ar} - مشاكل في: {', '.join(issue_names)}"
        elif health_status == HealthStatus.CRITICAL:
            return f"حالة {plant_text}: {status_ar} - يحتاج تدخل فوري!"
        else:
            return f"لم نتمكن من تحديد حالة {plant_text}"


# Singleton instance
life_analyzer = LifeAnalyzerTool()
