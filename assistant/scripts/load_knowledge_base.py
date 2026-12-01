#!/usr/bin/env python3
"""
Knowledge Base Loader Script
سكريبت تحميل قاعدة المعرفة

Usage: python scripts/load_knowledge_base.py
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from loguru import logger
from src.core.config import settings
from src.rag.knowledge_base import knowledge_base


def main():
    """Load knowledge base from JSON files"""
    logger.info("=" * 50)
    logger.info("📚 Knowledge Base Loader")
    logger.info("=" * 50)
    
    # Check current state
    current_count = knowledge_base.document_count
    logger.info(f"Current documents in database: {current_count}")
    
    # Ask for confirmation if there are existing documents
    if current_count > 0:
        response = input(f"\n⚠️ Found {current_count} existing documents. Clear and reload? (y/n): ")
        if response.lower() == 'y':
            knowledge_base.clear_collection()
            logger.info("Cleared existing documents")
        else:
            logger.info("Adding to existing documents...")
    
    # Load from JSON files
    logger.info(f"\n📁 Loading from: {settings.KNOWLEDGE_BASE_DIR}")
    
    added = knowledge_base.load_from_json_files()
    
    logger.info("=" * 50)
    logger.info(f"✅ Loaded {added} documents")
    logger.info(f"Total documents now: {knowledge_base.document_count}")
    logger.info("=" * 50)
    
    # Test a search
    logger.info("\n🔍 Testing search...")
    from src.rag.retriever import retriever
    
    test_queries = [
        "كيف أسقي الطماطم",
        "علاج البياض الدقيقي",
        "ظروف زراعة الريحان"
    ]
    
    for query in test_queries:
        result = retriever.retrieve(query, top_k=2)
        logger.info(f"\nQuery: {query}")
        logger.info(f"Found: {result.total_found} results")
        for chunk in result.chunks[:2]:
            logger.info(f"  - [{chunk.score:.2f}] {chunk.content[:100]}...")


if __name__ == "__main__":
    main()
