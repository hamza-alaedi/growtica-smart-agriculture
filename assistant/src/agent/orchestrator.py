"""
Smart Agriculture Chatbot - Orchestrator
نظام الزراعة الذكية - المنسق

The brain of the chatbot - orchestrates tools, RAG, and LLM.
"""

import json
import random
from typing import Dict, Any, Optional, List, Union
from dataclasses import dataclass, field
from enum import Enum
from groq import AsyncGroq
from loguru import logger

from src.core.config import settings
from src.ai_tools import tool_manager, ToolResult, ToolStatus, SensorData
from src.rag import retriever, RetrievalResult
from src.agent.prompts import (
    SYSTEM_PROMPT_AR,
    GREETING_RESPONSES,
    ERROR_RESPONSES,
    FALLBACK_RESPONSE
)


class MessageRole(str, Enum):
    """Message roles"""
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"


@dataclass
class Message:
    """
    Chat message
    رسالة المحادثة
    """
    role: MessageRole
    content: str
    image: Optional[str] = None  # Base64 encoded image
    sensor_data: Optional[Dict[str, float]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "role": self.role.value,
            "content": self.content,
            "has_image": self.image is not None,
            "has_sensors": self.sensor_data is not None
        }


@dataclass
class ChatResponse:
    """
    Response from the chatbot
    استجابة الروبوت
    """
    content: str
    tool_results: List[ToolResult] = field(default_factory=list)
    retrieval_result: Optional[RetrievalResult] = None
    intent: Optional[str] = None
    confidence: float = 1.0
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "content": self.content,
            "tool_results": [t.to_dict() for t in self.tool_results],
            "retrieval": self.retrieval_result.to_dict() if self.retrieval_result else None,
            "intent": self.intent,
            "confidence": self.confidence,
            "metadata": self.metadata
        }


class Orchestrator:
    """
    Main orchestrator for the chatbot
    المنسق الرئيسي للروبوت
    
    Manages:
    - Intent detection
    - Tool execution
    - RAG retrieval
    - Response generation
    """
    
    def __init__(self):
        """Initialize orchestrator"""
        self.groq_client: Optional[AsyncGroq] = None
        self._initialize_llm()
        logger.info("🧠 Orchestrator initialized")
    
    def _initialize_llm(self):
        """Initialize Groq client"""
        if settings.GROQ_API_KEY:
            self.groq_client = AsyncGroq(api_key=settings.GROQ_API_KEY)
            logger.info(f"✅ Groq client initialized (model: {settings.LLM_MODEL})")
        else:
            logger.warning("⚠️ GROQ_API_KEY not set - LLM features limited")
    
    async def process_message(
        self,
        message: str,
        image: Optional[Union[str, bytes]] = None,
        sensor_data: Optional[Dict[str, float]] = None,
        conversation_history: Optional[List[Message]] = None,
        user_context: Optional[Dict[str, Any]] = None
    ) -> ChatResponse:
        """
        Process a user message and generate response
        معالجة رسالة المستخدم وتوليد الاستجابة
        
        Args:
            message: User message text
            image: Optional image (base64 or bytes)
            sensor_data: Optional sensor readings
            conversation_history: Previous messages
            user_context: Additional context (user role, plant name, etc.)
            
        Returns:
            ChatResponse with answer and metadata
        """
        try:
            # 1. Check for simple greetings
            if self._is_greeting(message):
                return ChatResponse(
                    content=random.choice(GREETING_RESPONSES),
                    intent="greeting"
                )
            
            # 2. Detect intent and required tools
            intent_info = await self._detect_intent(
                message=message,
                has_image=image is not None,
                has_sensors=sensor_data is not None
            )
            
            # 3. Execute required tools
            tool_results = await self._execute_tools(
                intent_info=intent_info,
                message=message,
                image=image,
                sensor_data=sensor_data
            )
            
            # 4. Retrieve relevant knowledge
            retrieval_result = await self._retrieve_knowledge(
                message=message,
                intent_info=intent_info,
                tool_results=tool_results
            )
            
            # 5. Generate response
            response_content = await self._generate_response(
                message=message,
                tool_results=tool_results,
                retrieval_result=retrieval_result,
                conversation_history=conversation_history,
                user_context=user_context
            )
            
            return ChatResponse(
                content=response_content,
                tool_results=tool_results,
                retrieval_result=retrieval_result,
                intent=intent_info.get("intent"),
                confidence=intent_info.get("confidence", 1.0),
                metadata={
                    "entities": intent_info.get("entities", {}),
                    "tools_used": intent_info.get("tools_needed", [])
                }
            )
            
        except Exception as e:
            logger.exception(f"Error processing message: {e}")
            return ChatResponse(
                content=ERROR_RESPONSES["general"],
                confidence=0.0,
                metadata={"error": str(e)}
            )
    
    def _is_greeting(self, message: str) -> bool:
        """Check if message is a simple greeting"""
        greetings = [
            "مرحبا", "مرحباً", "أهلا", "أهلاً", "السلام عليكم",
            "صباح الخير", "مساء الخير", "هاي", "هلا", "كيف حالك",
            "hi", "hello", "hey"
        ]
        message_lower = message.strip().lower()
        return any(g in message_lower for g in greetings) and len(message.split()) < 5
    
    async def _detect_intent(
        self,
        message: str,
        has_image: bool,
        has_sensors: bool
    ) -> Dict[str, Any]:
        """
        Detect user intent using LLM or rules
        كشف نية المستخدم
        """
        # Rule-based intent detection for common cases
        message_lower = message.lower()
        
        intent_info = {
            "intent": "general_question",
            "entities": {
                "plant_name": None,
                "disease_name": None,
                "has_image": has_image,
                "has_sensors": has_sensors
            },
            "tools_needed": [],
            "confidence": 0.8
        }
        
        # Check for image-related intents
        if has_image:
            if any(word in message_lower for word in ["مرض", "مشكلة", "علاج", "أصفر", "بقع", "ذبول"]):
                intent_info["intent"] = "disease_detection"
                intent_info["tools_needed"] = ["plant_identifier", "disease_detector"]
            elif any(word in message_lower for word in ["سام", "سمية", "خطر", "أطفال", "حيوانات"]):
                intent_info["intent"] = "toxicity_check"
                intent_info["tools_needed"] = ["plant_identifier", "toxic_detector"]
            else:
                intent_info["intent"] = "plant_identification"
                intent_info["tools_needed"] = ["plant_identifier"]
        
        # Check for sensor-related intents
        if has_sensors:
            intent_info["intent"] = "health_analysis"
            intent_info["tools_needed"].append("life_analyzer")
        
        # Check for specific plant questions
        if any(word in message_lower for word in ["ري", "سقي", "ماء", "كم مرة"]):
            intent_info["intent"] = "plant_care"
            intent_info["entities"]["topic"] = "watering"
        elif any(word in message_lower for word in ["سماد", "تسميد", "غذاء"]):
            intent_info["intent"] = "plant_care"
            intent_info["entities"]["topic"] = "fertilizer"
        elif any(word in message_lower for word in ["ضوء", "شمس", "إضاءة"]):
            intent_info["intent"] = "plant_care"
            intent_info["entities"]["topic"] = "light"
        
        return intent_info
    
    async def _execute_tools(
        self,
        intent_info: Dict[str, Any],
        message: str,
        image: Optional[Union[str, bytes]],
        sensor_data: Optional[Dict[str, float]]
    ) -> List[ToolResult]:
        """
        Execute required AI tools
        تنفيذ أدوات الذكاء الاصطناعي المطلوبة
        """
        results: List[ToolResult] = []
        tools_needed = intent_info.get("tools_needed", [])
        
        plant_name = None
        
        for tool_name in tools_needed:
            try:
                if tool_name == "plant_identifier" and image:
                    result = await tool_manager.identify_plant(image=image)
                    results.append(result)
                    if result.status == ToolStatus.SUCCESS:
                        plant_name = result.data.get("plant_name_ar")
                
                elif tool_name == "disease_detector" and image:
                    result = await tool_manager.detect_disease(
                        image=image,
                        plant_name=plant_name
                    )
                    results.append(result)
                
                elif tool_name == "toxic_detector" and image:
                    result = await tool_manager.check_toxicity(
                        image=image,
                        plant_name=plant_name
                    )
                    results.append(result)
                
                elif tool_name == "life_analyzer" and sensor_data:
                    result = await tool_manager.analyze_health(
                        sensors_dict=sensor_data,
                        plant_name=plant_name
                    )
                    results.append(result)
                    
            except Exception as e:
                logger.error(f"Tool execution error ({tool_name}): {e}")
                continue
        
        return results
    
    async def _retrieve_knowledge(
        self,
        message: str,
        intent_info: Dict[str, Any],
        tool_results: List[ToolResult]
    ) -> Optional[RetrievalResult]:
        """
        Retrieve relevant knowledge from RAG
        استرجاع المعرفة ذات الصلة
        """
        try:
            # Build search query from message and tool results
            search_query = message
            
            # Add plant name from tool results if available
            plant_name = None
            disease_name = None
            
            for result in tool_results:
                if result.status == ToolStatus.SUCCESS and result.data:
                    if "plant_name_ar" in result.data:
                        plant_name = result.data["plant_name_ar"]
                    if "disease_name_ar" in result.data:
                        disease_name = result.data["disease_name_ar"]
            
            # Customize search based on intent
            intent = intent_info.get("intent")
            
            if intent == "disease_detection" and disease_name:
                return retriever.retrieve_for_disease(
                    disease_name=disease_name,
                    plant_name=plant_name
                )
            elif intent == "toxicity_check" and plant_name:
                return retriever.retrieve_toxicity_info(plant_name=plant_name)
            elif intent == "health_analysis":
                # Get care guides for sensor issues
                return retriever.retrieve(
                    query=f"{search_query} {plant_name or ''}".strip(),
                    category="care_guides"
                )
            else:
                # General search
                return retriever.retrieve(
                    query=search_query,
                    plant_name=plant_name
                )
                
        except Exception as e:
            logger.error(f"Retrieval error: {e}")
            return None
    
    async def _generate_response(
        self,
        message: str,
        tool_results: List[ToolResult],
        retrieval_result: Optional[RetrievalResult],
        conversation_history: Optional[List[Message]],
        user_context: Optional[Dict[str, Any]]
    ) -> str:
        """
        Generate final response using LLM with enhanced memory
        توليد الاستجابة النهائية باستخدام النموذج اللغوي مع ذاكرة محسّنة
        """
        # If no Groq client, use simple response
        if not self.groq_client:
            return self._generate_simple_response(
                tool_results=tool_results,
                retrieval_result=retrieval_result
            )
        
        try:
            # Build system prompt with context
            tools_description = tool_manager.get_tools_description_ar()
            
            context = ""
            if retrieval_result and retrieval_result.chunks:
                context = retrieval_result.context_text
            else:
                context = "لا توجد معلومات محددة في قاعدة المعرفة."
            
            tool_results_text = ""
            if tool_results:
                tool_results_text = tool_manager.format_results_for_llm(
                    {r.tool_name: r for r in tool_results}
                )
            
            # Enhanced conversation history with context extraction
            history_text = ""
            mentioned_plants = []
            mentioned_topics = []
            
            if conversation_history:
                history_parts = []
                for msg in conversation_history[-settings.MAX_CONVERSATION_HISTORY:]:
                    role = "المستخدم" if msg.role == MessageRole.USER else "المساعد"
                    history_parts.append(f"{role}: {msg.content[:300]}...")
                    
                    # Extract mentioned plants for context
                    content_lower = msg.content.lower()
                    common_plants = ["طماطم", "ياسمين", "ريحان", "نعناع", "ليلك", "ورد", "صبار"]
                    for plant in common_plants:
                        if plant in msg.content and plant not in mentioned_plants:
                            mentioned_plants.append(plant)
                
                history_text = "\n".join(history_parts)
                
                # Add summary of mentioned plants
                if mentioned_plants:
                    history_text += f"\n\n📌 النباتات المذكورة في المحادثة: {', '.join(mentioned_plants)}"
            
            system_prompt = SYSTEM_PROMPT_AR.format(
                tools_description=tools_description,
                context=context,
                tool_results=tool_results_text or "لا توجد نتائج أدوات.",
                conversation_history=history_text or "هذه بداية المحادثة."
            )
            
            # Build messages with conversation history for multi-turn
            messages = [{"role": "system", "content": system_prompt}]
            
            # Add recent conversation turns for better context
            if conversation_history and len(conversation_history) > 0:
                # Add last few exchanges
                for msg in conversation_history[-4:]:  # Last 4 messages
                    role = "user" if msg.role == MessageRole.USER else "assistant"
                    messages.append({
                        "role": role,
                        "content": msg.content[:500]  # Truncate to save tokens
                    })
            
            # Add current user message
            messages.append({"role": "user", "content": message})
            
            # Call Groq API with conversation context
            response = await self.groq_client.chat.completions.create(
                model=settings.LLM_MODEL,
                messages=messages,
                temperature=settings.LLM_TEMPERATURE,
                max_tokens=settings.LLM_MAX_TOKENS
            )
            
            return response.choices[0].message.content
            
        except Exception as e:
            logger.error(f"LLM generation error: {e}")
            return self._generate_simple_response(
                tool_results=tool_results,
                retrieval_result=retrieval_result
            )
    
    def _generate_simple_response(
        self,
        tool_results: List[ToolResult],
        retrieval_result: Optional[RetrievalResult]
    ) -> str:
        """
        Generate simple response without LLM (fallback)
        توليد استجابة بسيطة بدون النموذج اللغوي
        """
        response_parts = []
        
        # Add tool results
        for result in tool_results:
            if result.status == ToolStatus.SUCCESS:
                response_parts.append(result.message_ar)
        
        # Add knowledge if available
        if retrieval_result and retrieval_result.chunks:
            response_parts.append("\n📚 معلومات إضافية:")
            for chunk in retrieval_result.chunks[:2]:
                response_parts.append(f"- {chunk.content[:200]}...")
        
        if response_parts:
            return "\n".join(response_parts)
        else:
            return FALLBACK_RESPONSE


# Singleton instance
orchestrator = Orchestrator()
