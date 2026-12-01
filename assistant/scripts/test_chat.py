#!/usr/bin/env python3
"""
Interactive Chatbot Test Script
سكريبت اختبار تفاعلي للروبوت

Usage: python scripts/test_chat.py
"""

import sys
import asyncio
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from loguru import logger


async def main():
    """Interactive chat test"""
    print("=" * 60)
    print("🌱 مساعد الزراعة الذكية - وضع الاختبار")
    print("Smart Agriculture Chatbot - Test Mode")
    print("=" * 60)
    print()
    print("Commands:")
    print("  /quit or /exit - Exit the chat")
    print("  /clear - Clear conversation history")
    print("  /status - Show system status")
    print("  /sensor <temp> <humidity> <soil> - Add sensor data")
    print()
    print("اكتب رسالتك بالعربية وسأساعدك في رعاية نباتاتك!")
    print("-" * 60)
    
    # Import after path setup
    from src.agent import orchestrator
    from src.conversation import session_manager
    
    # Create session
    session = session_manager.create_session(user_id="test_user")
    print(f"Session ID: {session.session_id}")
    print()
    
    sensor_data = None
    
    while True:
        try:
            # Get user input
            user_input = input("👤 أنت: ").strip()
            
            if not user_input:
                continue
            
            # Handle commands
            if user_input.lower() in ["/quit", "/exit", "خروج"]:
                print("\n👋 مع السلامة!")
                break
            
            elif user_input.lower() == "/clear":
                session = session_manager.create_session(user_id="test_user")
                print("🗑️ تم مسح سجل المحادثة")
                continue
            
            elif user_input.lower() == "/status":
                print("\n📊 System Status:")
                print(f"  - LLM: {'✅ Ready' if orchestrator.groq_client else '❌ Not configured'}")
                print(f"  - Session messages: {len(session.messages)}")
                print(f"  - Current sensor data: {sensor_data}")
                print()
                continue
            
            elif user_input.lower().startswith("/sensor"):
                parts = user_input.split()
                if len(parts) >= 4:
                    try:
                        sensor_data = {
                            "temperature": float(parts[1]),
                            "humidity": float(parts[2]),
                            "soil_moisture": float(parts[3])
                        }
                        if len(parts) >= 5:
                            sensor_data["light"] = float(parts[4])
                        print(f"✅ Sensor data set: {sensor_data}")
                    except ValueError:
                        print("❌ Invalid sensor values. Use: /sensor <temp> <humidity> <soil> [light]")
                else:
                    print("Usage: /sensor <temp> <humidity> <soil_moisture> [light]")
                continue
            
            # Process message
            print("\n🤖 مساعد الزراعة: ", end="", flush=True)
            
            response = await orchestrator.process_message(
                message=user_input,
                sensor_data=sensor_data,
                conversation_history=session.get_history(),
                user_context=session.context
            )
            
            # Display response
            print(response.content)
            
            # Show tool results if any
            if response.tool_results:
                print("\n📌 نتائج الأدوات:")
                for result in response.tool_results:
                    print(f"  - {result.tool_name_ar}: {result.message_ar}")
            
            # Update session
            session.add_user_message(content=user_input, sensor_data=sensor_data)
            session.add_assistant_message(content=response.content)
            
            # Clear sensor data after use
            sensor_data = None
            
            print()
            
        except KeyboardInterrupt:
            print("\n\n👋 مع السلامة!")
            break
        except Exception as e:
            logger.exception(f"Error: {e}")
            print(f"\n❌ خطأ: {e}")
            print()


if __name__ == "__main__":
    asyncio.run(main())
