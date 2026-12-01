#!/usr/bin/env python
"""
Script to load knowledge base from JSON files
سكريبت لتحميل قاعدة المعرفة من ملفات JSON

Usage:
    python -m scripts.load_knowledge
    python -m scripts.load_knowledge --clear  # Clear existing data first
"""

import sys
import argparse
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from loguru import logger
from src.core.config import settings
from src.rag.knowledge_base import knowledge_base


def main():
    parser = argparse.ArgumentParser(
        description="تحميل قاعدة المعرفة من ملفات JSON"
    )
    parser.add_argument(
        "--clear",
        action="store_true",
        help="مسح البيانات الموجودة قبل التحميل"
    )
    parser.add_argument(
        "--path",
        type=str,
        default=None,
        help="مسار مجلد قاعدة المعرفة"
    )
    
    args = parser.parse_args()
    
    logger.info("🌱 بدء تحميل قاعدة المعرفة...")
    
    # Clear if requested
    if args.clear:
        logger.warning("⚠️ مسح البيانات الموجودة...")
        knowledge_base.clear_collection()
    
    # Load from path
    knowledge_path = Path(args.path) if args.path else settings.KNOWLEDGE_BASE_DIR
    
    if not knowledge_path.exists():
        logger.error(f"❌ المجلد غير موجود: {knowledge_path}")
        logger.info("💡 أنشئ مجلد knowledge_base مع ملفات JSON")
        return 1
    
    # Load documents
    count = knowledge_base.load_from_json_files(knowledge_path)
    
    if count > 0:
        logger.info(f"✅ تم تحميل {count} مستند بنجاح!")
        logger.info(f"   إجمالي المستندات: {knowledge_base.document_count}")
    else:
        logger.warning("⚠️ لم يتم تحميل أي مستندات. تأكد من وجود ملفات JSON.")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
