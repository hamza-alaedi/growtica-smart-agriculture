"""
Smart Agriculture Chatbot - Knowledge Base Manager
نظام الزراعة الذكية - مدير قاعدة المعرفة

Manages the vector database for plant knowledge using ChromaDB.
"""

import json
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import chromadb
from chromadb.config import Settings as ChromaSettings
from loguru import logger

from src.core.config import settings
from src.rag.embeddings import embedding_manager


@dataclass
class KnowledgeChunk:
    """
    A chunk of knowledge from the knowledge base
    جزء من المعرفة من قاعدة المعرفة
    """
    id: str
    content: str
    content_ar: str
    metadata: Dict[str, Any]
    score: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "content": self.content,
            "content_ar": self.content_ar,
            "metadata": self.metadata,
            "score": self.score
        }


class KnowledgeBaseManager:
    """
    Manages the agricultural knowledge base using ChromaDB
    يدير قاعدة المعرفة الزراعية باستخدام ChromaDB
    """
    
    def __init__(self):
        """Initialize ChromaDB client and collection"""
        self._client: Optional[chromadb.PersistentClient] = None
        self._collection = None
        self._initialize_db()
    
    def _initialize_db(self):
        """Initialize ChromaDB"""
        try:
            # Ensure persist directory exists
            settings.CHROMA_PERSIST_DIR.mkdir(parents=True, exist_ok=True)
            
            # Initialize persistent client
            self._client = chromadb.PersistentClient(
                path=str(settings.CHROMA_PERSIST_DIR),
                settings=ChromaSettings(
                    anonymized_telemetry=False,
                    allow_reset=True
                )
            )
            
            # Get or create collection
            self._collection = self._client.get_or_create_collection(
                name=settings.CHROMA_COLLECTION_NAME,
                metadata={
                    "description": "Arabic agricultural knowledge base",
                    "language": "ar",
                    "hnsw:space": "cosine"  # Use cosine similarity
                }
            )
            
            logger.info(f"✅ ChromaDB initialized. Collection: {settings.CHROMA_COLLECTION_NAME}")
            logger.info(f"   Documents in collection: {self._collection.count()}")
            
        except Exception as e:
            logger.error(f"Failed to initialize ChromaDB: {e}")
            raise
    
    @property
    def collection(self):
        """Get the ChromaDB collection"""
        return self._collection
    
    @property
    def document_count(self) -> int:
        """Get number of documents in collection"""
        return self._collection.count()
    
    def add_document(
        self,
        doc_id: str,
        content: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> bool:
        """
        Add a single document to the knowledge base
        إضافة مستند واحد إلى قاعدة المعرفة
        
        Args:
            doc_id: Unique document ID
            content: Document content (Arabic text)
            metadata: Optional metadata (category, plant_name, etc.)
            
        Returns:
            True if successful
        """
        try:
            # Generate embedding
            embedding = embedding_manager.encode_documents([content])[0]
            
            # Add to collection
            self._collection.add(
                ids=[doc_id],
                embeddings=[embedding],
                documents=[content],
                metadatas=[metadata or {}]
            )
            
            logger.debug(f"Added document: {doc_id}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to add document {doc_id}: {e}")
            return False
    
    def add_documents_batch(
        self,
        documents: List[Dict[str, Any]],
        batch_size: int = 100
    ) -> int:
        """
        Add multiple documents in batches
        إضافة مستندات متعددة على دفعات
        
        Args:
            documents: List of dicts with 'id', 'content', 'metadata'
            batch_size: Number of documents per batch
            
        Returns:
            Number of documents added
        """
        added = 0
        
        for i in range(0, len(documents), batch_size):
            batch = documents[i:i + batch_size]
            
            try:
                ids = [doc["id"] for doc in batch]
                contents = [doc["content"] for doc in batch]
                metadatas = [doc.get("metadata", {}) for doc in batch]
                
                # Generate embeddings
                embeddings = embedding_manager.encode_documents(
                    contents,
                    show_progress=False
                )
                
                # Add to collection
                self._collection.add(
                    ids=ids,
                    embeddings=embeddings,
                    documents=contents,
                    metadatas=metadatas
                )
                
                added += len(batch)
                logger.info(f"Added batch {i//batch_size + 1}: {len(batch)} documents")
                
            except Exception as e:
                logger.error(f"Failed to add batch: {e}")
                continue
        
        return added
    
    def search(
        self,
        query: str,
        top_k: int = None,
        filter_metadata: Optional[Dict[str, Any]] = None,
        min_score: float = None
    ) -> List[KnowledgeChunk]:
        """
        Search the knowledge base
        البحث في قاعدة المعرفة
        
        Args:
            query: Search query (Arabic text)
            top_k: Number of results to return
            filter_metadata: Optional metadata filter
            min_score: Minimum relevance score (0-1)
            
        Returns:
            List of KnowledgeChunk results
        """
        top_k = top_k or settings.RAG_TOP_K
        min_score = min_score or settings.RAG_MIN_RELEVANCE_SCORE
        
        try:
            # Generate query embedding
            query_embedding = embedding_manager.encode_query(query)
            
            # Search in ChromaDB
            results = self._collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                where=filter_metadata,
                include=["documents", "metadatas", "distances"]
            )
            
            # Convert to KnowledgeChunk objects
            chunks = []
            
            if results["ids"] and results["ids"][0]:
                for i, doc_id in enumerate(results["ids"][0]):
                    # ChromaDB returns distances, convert to similarity score
                    # For cosine distance: similarity = 1 - distance
                    distance = results["distances"][0][i] if results["distances"] else 0
                    score = 1 - distance  # Convert distance to similarity
                    
                    # Filter by minimum score
                    if score < min_score:
                        continue
                    
                    content = results["documents"][0][i] if results["documents"] else ""
                    metadata = results["metadatas"][0][i] if results["metadatas"] else {}
                    
                    chunk = KnowledgeChunk(
                        id=doc_id,
                        content=content,
                        content_ar=content,  # Already Arabic
                        metadata=metadata,
                        score=score
                    )
                    chunks.append(chunk)
            
            logger.debug(f"Search query: '{query[:50]}...' -> {len(chunks)} results")
            return chunks
            
        except Exception as e:
            logger.error(f"Search error: {e}")
            return []
    
    def search_by_category(
        self,
        query: str,
        category: str,
        top_k: int = None
    ) -> List[KnowledgeChunk]:
        """
        Search within a specific category
        البحث ضمن فئة محددة
        
        Categories: plants, diseases, care_guides, toxicity
        """
        return self.search(
            query=query,
            top_k=top_k,
            filter_metadata={"category": category}
        )
    
    def search_by_plant(
        self,
        query: str,
        plant_name: str,
        top_k: int = None
    ) -> List[KnowledgeChunk]:
        """
        Search for a specific plant
        البحث عن نبات محدد
        """
        return self.search(
            query=query,
            top_k=top_k,
            filter_metadata={"plant_name": plant_name}
        )
    
    def get_document(self, doc_id: str) -> Optional[KnowledgeChunk]:
        """Get a specific document by ID"""
        try:
            result = self._collection.get(
                ids=[doc_id],
                include=["documents", "metadatas"]
            )
            
            if result["ids"]:
                return KnowledgeChunk(
                    id=result["ids"][0],
                    content=result["documents"][0] if result["documents"] else "",
                    content_ar=result["documents"][0] if result["documents"] else "",
                    metadata=result["metadatas"][0] if result["metadatas"] else {}
                )
            return None
            
        except Exception as e:
            logger.error(f"Failed to get document {doc_id}: {e}")
            return None
    
    def delete_document(self, doc_id: str) -> bool:
        """Delete a document by ID"""
        try:
            self._collection.delete(ids=[doc_id])
            return True
        except Exception as e:
            logger.error(f"Failed to delete document {doc_id}: {e}")
            return False
    
    def clear_collection(self) -> bool:
        """Clear all documents from collection"""
        try:
            self._client.delete_collection(settings.CHROMA_COLLECTION_NAME)
            self._collection = self._client.create_collection(
                name=settings.CHROMA_COLLECTION_NAME,
                metadata={"description": "Arabic agricultural knowledge base"}
            )
            logger.warning("Collection cleared!")
            return True
        except Exception as e:
            logger.error(f"Failed to clear collection: {e}")
            return False
    
    def load_from_json_files(self, knowledge_dir: Path = None) -> int:
        """
        Load knowledge from JSON files
        تحميل المعرفة من ملفات JSON
        
        Expected structure:
        knowledge_base/
        ├── plants/
        │   ├── tomato.json
        │   └── ...
        ├── diseases/
        │   └── ...
        └── ...
        
        Returns:
            Number of documents loaded
        """
        knowledge_dir = knowledge_dir or settings.KNOWLEDGE_BASE_DIR
        
        if not knowledge_dir.exists():
            logger.warning(f"Knowledge directory not found: {knowledge_dir}")
            return 0
        
        documents = []
        
        # Process each category directory
        for category_dir in knowledge_dir.iterdir():
            if not category_dir.is_dir():
                continue
            
            category = category_dir.name
            logger.info(f"Processing category: {category}")
            
            # Process JSON files in category
            for json_file in category_dir.glob("*.json"):
                try:
                    with open(json_file, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    
                    # Create chunks from the data
                    chunks = self._create_chunks_from_data(data, category, json_file.stem)
                    documents.extend(chunks)
                    
                except Exception as e:
                    logger.error(f"Failed to load {json_file}: {e}")
                    continue
        
        if documents:
            added = self.add_documents_batch(documents)
            logger.info(f"✅ Loaded {added} documents from knowledge base")
            return added
        
        return 0
    
    def _create_chunks_from_data(
        self,
        data: Dict[str, Any],
        category: str,
        source_file: str
    ) -> List[Dict[str, Any]]:
        """
        Create searchable chunks from JSON data
        إنشاء أجزاء قابلة للبحث من بيانات JSON
        """
        chunks = []
        
        # Get common metadata
        plant_name = data.get("name_ar", data.get("name", source_file))
        base_metadata = {
            "category": category,
            "source_file": source_file,
            "plant_name": plant_name
        }
        
        # Create chunk for each important field
        chunk_id = 0
        
        # Description chunk
        if "description_ar" in data:
            chunks.append({
                "id": f"{category}_{source_file}_desc_{chunk_id}",
                "content": f"{plant_name}: {data['description_ar']}",
                "metadata": {**base_metadata, "field": "description"}
            })
            chunk_id += 1
        
        # Watering info
        if "watering_ar" in data:
            chunks.append({
                "id": f"{category}_{source_file}_water_{chunk_id}",
                "content": f"ري {plant_name}: {data['watering_ar']}",
                "metadata": {**base_metadata, "field": "watering"}
            })
            chunk_id += 1
        
        # Optimal conditions
        if "optimal_conditions" in data:
            conditions = data["optimal_conditions"]
            cond_text = f"الظروف المثالية ل{plant_name}: "
            cond_parts = []
            
            if "temperature_min" in conditions and "temperature_max" in conditions:
                cond_parts.append(f"درجة الحرارة {conditions['temperature_min']}-{conditions['temperature_max']}°C")
            if "humidity_min" in conditions and "humidity_max" in conditions:
                cond_parts.append(f"الرطوبة {conditions['humidity_min']}-{conditions['humidity_max']}%")
            if "soil_moisture_min" in conditions:
                cond_parts.append(f"رطوبة التربة {conditions['soil_moisture_min']}-{conditions.get('soil_moisture_max', 100)}%")
            
            if cond_parts:
                chunks.append({
                    "id": f"{category}_{source_file}_cond_{chunk_id}",
                    "content": cond_text + "، ".join(cond_parts),
                    "metadata": {**base_metadata, "field": "conditions"}
                })
                chunk_id += 1
        
        # Fertilizer info
        if "fertilizer_ar" in data:
            chunks.append({
                "id": f"{category}_{source_file}_fert_{chunk_id}",
                "content": f"تسميد {plant_name}: {data['fertilizer_ar']}",
                "metadata": {**base_metadata, "field": "fertilizer"}
            })
            chunk_id += 1
        
        # Disease-specific content
        if category == "diseases":
            if "symptoms_ar" in data:
                chunks.append({
                    "id": f"{category}_{source_file}_symp_{chunk_id}",
                    "content": f"أعراض {plant_name}: {data['symptoms_ar']}",
                    "metadata": {**base_metadata, "field": "symptoms"}
                })
                chunk_id += 1
            
            if "treatment_ar" in data:
                chunks.append({
                    "id": f"{category}_{source_file}_treat_{chunk_id}",
                    "content": f"علاج {plant_name}: {data['treatment_ar']}",
                    "metadata": {**base_metadata, "field": "treatment"}
                })
                chunk_id += 1
        
        # Toxicity-specific content
        if category == "toxicity":
            if "toxicity_info_ar" in data:
                chunks.append({
                    "id": f"{category}_{source_file}_tox_{chunk_id}",
                    "content": f"معلومات سمية {plant_name}: {data['toxicity_info_ar']}",
                    "metadata": {**base_metadata, "field": "toxicity_info"}
                })
                chunk_id += 1
        
        # Add any custom fields with _ar suffix
        for key, value in data.items():
            if key.endswith("_ar") and key not in [
                "name_ar", "description_ar", "watering_ar", 
                "fertilizer_ar", "symptoms_ar", "treatment_ar",
                "toxicity_info_ar"
            ]:
                field_name = key.replace("_ar", "")
                chunks.append({
                    "id": f"{category}_{source_file}_{field_name}_{chunk_id}",
                    "content": f"{plant_name} - {field_name}: {value}",
                    "metadata": {**base_metadata, "field": field_name}
                })
                chunk_id += 1
        
        return chunks


# Singleton instance
knowledge_base = KnowledgeBaseManager()
