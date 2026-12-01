#!/usr/bin/env python
"""
Test script for the chatbot
سكريبت اختبار الروبوت

Usage:
    python -m scripts.test_chatbot
"""

import sys
import asyncio
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from loguru import logger


async def test_components():
    """Test all components"""
    
    print("\n" + "="*50)
    print("🧪 اختبار مكونات نظام الزراعة الذكية")
    print("="*50 + "\n")
    
    # Test 1: Configuration
    print("1️⃣ اختبار الإعدادات...")
    try:
        from src.core.config import settings
        print(f"   ✅ اسم التطبيق: {settings.APP_NAME_AR}")
        print(f"   ✅ الإصدار: {settings.APP_VERSION}")
        print(f"   ✅ نموذج LLM: {settings.LLM_MODEL}")
    except Exception as e:
        print(f"   ❌ خطأ: {e}")
        return False
    
    # Test 2: Tools
    print("\n2️⃣ اختبار الأدوات...")
    try:
        from src.ai_tools import tool_manager
        tools = tool_manager.available_tools
        print(f"   ✅ الأدوات المتاحة: {len(tools)}")
        for tool in tools:
            t = tool_manager.get_tool(tool)
            print(f"      - {t.name_ar} ({t.name})")
    except Exception as e:
        print(f"   ❌ خطأ: {e}")
        return False
    
    # Test 3: Knowledge Base
    print("\n3️⃣ اختبار قاعدة المعرفة...")
    try:
        from src.rag import knowledge_base
        count = knowledge_base.document_count
        print(f"   ✅ عدد المستندات: {count}")
        if count == 0:
            print("   ⚠️ قاعدة المعرفة فارغة! شغّل: python -m scripts.load_knowledge")
    except Exception as e:
        print(f"   ❌ خطأ: {e}")
        return False
    
    # Test 4: Embeddings (may take time first run)
    print("\n4️⃣ اختبار نموذج التضمينات...")
    try:
        from src.rag.embeddings import embedding_manager
        test_text = "كيف أعتني بنبات الطماطم؟"
        embedding = embedding_manager.encode_query(test_text)
        print(f"   ✅ حجم التضمين: {len(embedding)}")
        print(f"   ✅ الجهاز: {embedding_manager.model.device}")
    except Exception as e:
        print(f"   ❌ خطأ: {e}")
        return False
    
    # Test 5: RAG Retrieval
    print("\n5️⃣ اختبار الاسترجاع (RAG)...")
    try:
        from src.rag import retriever
        if retriever.is_ready():
            result = retriever.retrieve("كيف أسقي الطماطم؟")
            print(f"   ✅ عدد النتائج: {result.total_found}")
            if result.chunks:
                print(f"   ✅ أفضل نتيجة: {result.chunks[0].content[:50]}...")
        else:
            print("   ⚠️ قاعدة المعرفة فارغة - تخطي اختبار الاسترجاع")
    except Exception as e:
        print(f"   ❌ خطأ: {e}")
        return False
    
    # Test 6: Orchestrator
    print("\n6️⃣ اختبار المنسق...")
    try:
        from src.agent import orchestrator
        response = await orchestrator.process_message("مرحبا")
        print(f"   ✅ الاستجابة: {response.content[:50]}...")
        print(f"   ✅ النية: {response.intent}")
    except Exception as e:
        print(f"   ❌ خطأ: {e}")
        return False
    
    # Test 7: Session Manager
    print("\n7️⃣ اختبار مدير الجلسات...")
    try:
        from src.conversation import session_manager
        session = session_manager.create_session()
        print(f"   ✅ معرف الجلسة: {session.session_id[:8]}...")
        session_manager.delete_session(session.session_id)
        print(f"   ✅ تم إنشاء وحذف جلسة بنجاح")
    except Exception as e:
        print(f"   ❌ خطأ: {e}")
        return False
    
    print("\n" + "="*50)
    print("✅ جميع الاختبارات نجحت!")
    print("="*50 + "\n")
    
    return True


async def test_chat():
    """Interactive chat test"""
    from src.agent import orchestrator
    from src.conversation import session_manager
    
    print("\n" + "="*50)
    print("💬 وضع المحادثة التفاعلية")
    print("   اكتب 'خروج' للإنهاء")
    print("="*50 + "\n")
    
    session = session_manager.create_session()
    
    while True:
        try:
            user_input = input("أنت: ").strip()
            
            if user_input.lower() in ["خروج", "exit", "quit"]:
                print("\n👋 مع السلامة!")
                break
            
            if not user_input:
                continue
            
            response = await orchestrator.process_message(
                message=user_input,
                conversation_history=session.get_history()
            )
            
            session.add_user_message(user_input)
            session.add_assistant_message(response.content)
            
            print(f"\n🌱 المساعد: {response.content}\n")
            
        except KeyboardInterrupt:
            print("\n\n👋 مع السلامة!")
            break
        except Exception as e:
            print(f"\n❌ خطأ: {e}\n")


async def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="اختبار نظام الزراعة الذكية")
    parser.add_argument("--chat", action="store_true", help="وضع المحادثة التفاعلية")
    args = parser.parse_args()
    
    if args.chat:
        await test_chat()
    else:
        success = await test_components()
        if not success:
            sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
