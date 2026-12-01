"""
Smart Agriculture Chatbot - Retriever Module
نظام الزراعة الذكية - وحدة الاسترجاع

High-level retrieval interface for the chatbot.
"""

from typing import List, Dict, Any, Optional
from dataclasses import dataclass
from loguru import logger

from src.core.config import settings
from src.rag.knowledge_base import knowledge_base, KnowledgeChunk


@dataclass
class RetrievalResult:
    """
    Result from knowledge retrieval
    نتيجة استرجاع المعرفة
    """
    query: str
    chunks: List[KnowledgeChunk]
    total_found: int
    context_text: str  # Formatted context for LLM
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "query": self.query,
            "chunks": [c.to_dict() for c in self.chunks],
            "total_found": self.total_found,
            "context_text": self.context_text
        }


class Retriever:
    """
    High-level retriever for the chatbot
    مسترجع عالي المستوى للروبوت الدردشة
    """
    
    def __init__(self):
        """Initialize retriever with knowledge base"""
        self.kb = knowledge_base
        logger.info("🔍 Retriever initialized")
    
    def retrieve(
        self,
        query: str,
        top_k: int = None,
        category: Optional[str] = None,
        plant_name: Optional[str] = None,
        include_scores: bool = True
    ) -> RetrievalResult:
        """
        Retrieve relevant knowledge for a query
        استرجاع المعرفة ذات الصلة لاستعلام
        
        Args:
            query: User query (Arabic)
            top_k: Number of results
            category: Filter by category (plants, diseases, care_guides, toxicity)
            plant_name: Filter by plant name
            include_scores: Include relevance scores in output
            
        Returns:
            RetrievalResult with chunks and formatted context
        """
        top_k = top_k or settings.RAG_TOP_K
        
        # Build filter
        filter_metadata = None
        if category or plant_name:
            filter_metadata = {}
            if category:
                filter_metadata["category"] = category
            if plant_name:
                filter_metadata["plant_name"] = plant_name
        
        # Search knowledge base
        chunks = self.kb.search(
            query=query,
            top_k=top_k,
            filter_metadata=filter_metadata
        )
        
        # Format context for LLM
        context_text = self._format_context(chunks, include_scores)
        
        return RetrievalResult(
            query=query,
            chunks=chunks,
            total_found=len(chunks),
            context_text=context_text
        )
    
    def retrieve_for_plant(
        self,
        plant_name: str,
        question_type: Optional[str] = None,
        top_k: int = None
    ) -> RetrievalResult:
        """
        Retrieve knowledge for a specific plant
        استرجاع المعرفة لنبات محدد
        
        Args:
            plant_name: Plant name (Arabic)
            question_type: Type of question (watering, disease, care, etc.)
            top_k: Number of results
        """
        # Build query based on question type
        if question_type:
            query = f"{plant_name} {question_type}"
        else:
            query = plant_name
        
        return self.retrieve(
            query=query,
            top_k=top_k,
            plant_name=plant_name
        )
    
    def retrieve_for_disease(
        self,
        disease_name: str,
        plant_name: Optional[str] = None,
        top_k: int = None
    ) -> RetrievalResult:
        """
        Retrieve knowledge for a disease
        استرجاع المعرفة لمرض
        """
        query = f"مرض {disease_name}"
        if plant_name:
            query = f"{query} في {plant_name}"
        
        return self.retrieve(
            query=query,
            top_k=top_k,
            category="diseases"
        )
    
    def retrieve_for_sensor_issue(
        self,
        issue_type: str,
        plant_name: Optional[str] = None,
        top_k: int = None
    ) -> RetrievalResult:
        """
        Retrieve knowledge for sensor-related issues
        استرجاع المعرفة لمشاكل المستشعرات
        
        Args:
            issue_type: Type of issue (temperature_high, humidity_low, etc.)
            plant_name: Optional plant name
        """
        # Map issue types to Arabic queries
        issue_queries = {
            "temperature_high": "ارتفاع درجة الحرارة",
            "temperature_low": "انخفاض درجة الحرارة",
            "humidity_high": "ارتفاع الرطوبة",
            "humidity_low": "انخفاض الرطوبة",
            "soil_moisture_high": "زيادة رطوبة التربة الري الزائد",
            "soil_moisture_low": "جفاف التربة قلة الري",
            "light_high": "زيادة الإضاءة أشعة الشمس",
            "light_low": "قلة الإضاءة الظل"
        }
        
        query = issue_queries.get(issue_type, issue_type)
        if plant_name:
            query = f"{query} {plant_name}"
        
        return self.retrieve(
            query=query,
            top_k=top_k,
            category="care_guides"
        )
    
    def retrieve_toxicity_info(
        self,
        plant_name: str,
        top_k: int = None
    ) -> RetrievalResult:
        """
        Retrieve toxicity information for a plant
        استرجاع معلومات السمية لنبات
        """
        query = f"سمية {plant_name} خطورة أمان"
        
        return self.retrieve(
            query=query,
            top_k=top_k,
            category="toxicity"
        )
    
    def _format_context(
        self,
        chunks: List[KnowledgeChunk],
        include_scores: bool = True
    ) -> str:
        """
        Format retrieved chunks as context for LLM
        تنسيق الأجزاء المسترجعة كسياق للنموذج اللغوي
        """
        if not chunks:
            return "لم يتم العثور على معلومات ذات صلة في قاعدة المعرفة."
        
        context_parts = ["## المعلومات المتاحة من قاعدة المعرفة:\n"]
        
        for i, chunk in enumerate(chunks, 1):
            # Format each chunk
            source = chunk.metadata.get("plant_name", "")
            field = chunk.metadata.get("field", "")
            
            if include_scores:
                score_pct = chunk.score * 100
                context_parts.append(f"### [{i}] {source} - {field} (ملاءمة: {score_pct:.0f}%)")
            else:
                context_parts.append(f"### [{i}] {source}")
            
            context_parts.append(chunk.content)
            context_parts.append("")  # Empty line between chunks
        
        return "\n".join(context_parts)
    
    def get_all_plant_names(self) -> List[str]:
        """
        Get list of all plant names in knowledge base
        الحصول على قائمة بجميع أسماء النباتات
        """
        # This would need a separate index or metadata query
        # For now, return empty list - implement based on your needs
        return []
    
    def is_ready(self) -> bool:
        """Check if retriever is ready (has documents)"""
        return self.kb.document_count > 0


# Singleton instance
retriever = Retriever()
