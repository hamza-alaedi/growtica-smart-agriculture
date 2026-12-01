"""
Smart Agriculture Chatbot - Embeddings Module
نظام الزراعة الذكية - وحدة التضمينات

Handles text embeddings for RAG using multilingual models.
Optimized for Arabic language and GTX 1650 (4GB VRAM).
"""

from typing import List, Union, Optional
import torch
from sentence_transformers import SentenceTransformer
from loguru import logger

from src.core.config import settings


class EmbeddingManager:
    """
    Manages text embeddings for RAG system
    يدير تضمينات النصوص لنظام RAG
    
    Uses multilingual-e5-base for Arabic support.
    Optimized for low VRAM usage.
    """
    
    _instance: Optional["EmbeddingManager"] = None
    _model: Optional[SentenceTransformer] = None
    
    def __new__(cls):
        """Singleton pattern to avoid loading model multiple times"""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self):
        """Initialize embedding model (loads on first use)"""
        if self._model is None:
            self._load_model()
    
    def _load_model(self):
        """Load the embedding model"""
        try:
            logger.info(f"Loading embedding model: {settings.EMBEDDING_MODEL}")
            
            # Determine device
            if settings.EMBEDDING_DEVICE == "cuda" and torch.cuda.is_available():
                device = "cuda"
                logger.info(f"Using GPU: {torch.cuda.get_device_name(0)}")
            else:
                device = "cpu"
                logger.info("Using CPU for embeddings")
            
            # Load model with optimizations for low VRAM
            self._model = SentenceTransformer(
                settings.EMBEDDING_MODEL,
                device=device
            )
            
            # Set to evaluation mode and half precision for memory efficiency
            self._model.eval()
            if device == "cuda":
                # Use half precision on GPU to save VRAM
                self._model.half()
            
            logger.info(f"✅ Embedding model loaded successfully on {device}")
            
        except Exception as e:
            logger.error(f"Failed to load embedding model: {e}")
            logger.warning("Falling back to CPU...")
            self._model = SentenceTransformer(
                settings.EMBEDDING_MODEL,
                device="cpu"
            )
    
    @property
    def model(self) -> SentenceTransformer:
        """Get the embedding model"""
        if self._model is None:
            self._load_model()
        return self._model
    
    @property
    def dimension(self) -> int:
        """Get embedding dimension"""
        return settings.EMBEDDING_DIMENSION
    
    def encode(
        self,
        texts: Union[str, List[str]],
        batch_size: int = 32,
        show_progress: bool = False,
        normalize: bool = True
    ) -> List[List[float]]:
        """
        Encode texts to embeddings
        تحويل النصوص إلى تضمينات
        
        Args:
            texts: Single text or list of texts
            batch_size: Batch size for encoding
            show_progress: Show progress bar
            normalize: Normalize embeddings (recommended for similarity search)
            
        Returns:
            List of embedding vectors
        """
        if isinstance(texts, str):
            texts = [texts]
        
        # Add query prefix for e5 models (improves retrieval)
        # For queries: "query: <text>"
        # For passages: "passage: <text>"
        # But for simplicity, we'll use the same prefix
        processed_texts = texts
        
        try:
            with torch.no_grad():
                embeddings = self.model.encode(
                    processed_texts,
                    batch_size=batch_size,
                    show_progress_bar=show_progress,
                    normalize_embeddings=normalize,
                    convert_to_numpy=True
                )
            
            return embeddings.tolist()
            
        except Exception as e:
            logger.error(f"Embedding error: {e}")
            raise
    
    def encode_query(self, query: str) -> List[float]:
        """
        Encode a search query
        تشفير استعلام البحث
        
        Uses 'query:' prefix for e5 models
        """
        # E5 models expect "query: " prefix for queries
        prefixed_query = f"query: {query}"
        embeddings = self.encode([prefixed_query], normalize=True)
        return embeddings[0]
    
    def encode_documents(
        self,
        documents: List[str],
        batch_size: int = 32,
        show_progress: bool = True
    ) -> List[List[float]]:
        """
        Encode documents for indexing
        تشفير المستندات للفهرسة
        
        Uses 'passage:' prefix for e5 models
        """
        # E5 models expect "passage: " prefix for documents
        prefixed_docs = [f"passage: {doc}" for doc in documents]
        return self.encode(
            prefixed_docs,
            batch_size=batch_size,
            show_progress=show_progress,
            normalize=True
        )
    
    def similarity(
        self,
        embedding1: List[float],
        embedding2: List[float]
    ) -> float:
        """
        Calculate cosine similarity between two embeddings
        حساب تشابه الجيب تمام بين تضمينين
        """
        import numpy as np
        
        vec1 = np.array(embedding1)
        vec2 = np.array(embedding2)
        
        # Cosine similarity for normalized vectors is just dot product
        return float(np.dot(vec1, vec2))
    
    def get_memory_usage(self) -> dict:
        """Get GPU memory usage"""
        if torch.cuda.is_available():
            return {
                "allocated_mb": torch.cuda.memory_allocated() / 1024**2,
                "reserved_mb": torch.cuda.memory_reserved() / 1024**2,
                "max_allocated_mb": torch.cuda.max_memory_allocated() / 1024**2
            }
        return {"device": "cpu"}


# Singleton instance
embedding_manager = EmbeddingManager()


def get_embeddings(texts: Union[str, List[str]]) -> List[List[float]]:
    """Convenience function for getting embeddings"""
    return embedding_manager.encode(texts)


def get_query_embedding(query: str) -> List[float]:
    """Convenience function for query embedding"""
    return embedding_manager.encode_query(query)
