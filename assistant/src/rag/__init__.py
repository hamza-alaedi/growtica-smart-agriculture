"""
Smart Agriculture Chatbot - RAG Module
نظام الزراعة الذكية - وحدة RAG

Retrieval-Augmented Generation for plant knowledge.
"""

from src.rag.embeddings import embedding_manager, get_embeddings, get_query_embedding
from src.rag.knowledge_base import knowledge_base, KnowledgeChunk, KnowledgeBaseManager
from src.rag.retriever import retriever, Retriever, RetrievalResult

__all__ = [
    # Embeddings
    "embedding_manager",
    "get_embeddings",
    "get_query_embedding",
    
    # Knowledge Base
    "knowledge_base",
    "KnowledgeChunk",
    "KnowledgeBaseManager",
    
    # Retriever
    "retriever",
    "Retriever",
    "RetrievalResult"
]
