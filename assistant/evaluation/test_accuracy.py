"""
===========================================
Practical Chatbot Accuracy Testing
اختبار عملي لدقة الشات بوت
===========================================

Run this script to test your chatbot's accuracy!
شغّل هذا السكربت لاختبار دقة الشات بوت!

Usage:
    python test_accuracy.py
    python test_accuracy.py --url http://localhost:8001
"""

import asyncio
import httpx
import json
from typing import List, Dict, Tuple
from datetime import datetime


# ===========================================
# 📝 Test Cases (Ground Truth)
# ===========================================

TEST_CASES = [
    # ===== Plant Care Tests =====
    {
        "id": "tomato_care",
        "question": "كيف أعتني بنبات الطماطم؟",
        "expected_facts": [
            ("6-8 ساعات", "ضوء الشمس"),
            ("شمس مباشرة", "نوع الضوء"),
            ("2-3 أيام", "فترة الري"),
            ("18-29", "درجة الحرارة"),
        ],
        "wrong_facts": [
            ("ظل", "الطماطم لا تحب الظل"),
            ("لا تحتاج شمس", "خطأ"),
        ],
        "category": "plant_care",
        "plant": "طماطم"
    },
    {
        "id": "jasmine_care",
        "question": "كيف أعتني بالياسمين؟",
        "expected_facts": [
            ("6 ساعات", "ضوء الشمس"),
            ("شمس مباشرة", "نوع الضوء"),
            ("15-24", "درجة الحرارة"),
        ],
        "wrong_facts": [
            ("لا يحب الشمس", "خطأ - الياسمين يحب الشمس"),
            ("ظل كامل", "خطأ"),
        ],
        "category": "plant_care",
        "plant": "ياسمين"
    },
    {
        "id": "cactus_care",
        "question": "كيف أعتني بالصبار؟",
        "expected_facts": [
            ("شمس مباشرة", "نوع الضوء"),
            ("6 ساعات", "ضوء"),
            ("تصريف", "نوع التربة"),
            ("ري قليل", "أو كل 10-14 يوم"),
        ],
        "wrong_facts": [
            ("تقليم منتظم", "الصبار لا يحتاج تقليم منتظم"),
            ("ري يومي", "خطأ - الصبار يحتاج ري قليل"),
            ("رطوبة عالية", "خطأ"),
        ],
        "category": "plant_care",
        "plant": "صبار"
    },
    {
        "id": "lilac_care",
        "question": "كيف أعتني بنبات الليلك؟",
        "expected_facts": [
            ("شمس كاملة", "أو 6 ساعات"),
            ("يتحمل البرد", "أو -30"),
        ],
        "wrong_facts": [
            ("لا يتحمل البرد", "خطأ"),
        ],
        "category": "plant_care",
        "plant": "ليلك"
    },
    
    # ===== Toxicity Tests =====
    {
        "id": "tomato_toxicity",
        "question": "هل الطماطم سامة؟",
        "expected_facts": [
            ("الثمار آمنة", "أو غير سامة"),
            ("الأوراق سامة", "أو السيقان سامة"),
            ("سولانين", "المادة السامة"),
        ],
        "wrong_facts": [
            ("الثمار سامة", "خطأ - الثمار آمنة"),
            ("آمنة بالكامل", "خطأ - الأوراق سامة"),
        ],
        "category": "toxicity",
        "plant": "طماطم"
    },
    {
        "id": "jasmine_toxicity",
        "question": "هل الياسمين سام؟",
        "expected_facts": [
            ("غير سام", "آمن"),
            ("آمن", "للحيوانات"),
        ],
        "wrong_facts": [
            ("سام", "خطأ - الياسمين غير سام"),
        ],
        "category": "toxicity",
        "plant": "ياسمين"
    },
]


# ===========================================
# 🔍 Accuracy Calculator
# ===========================================

def calculate_fact_accuracy(response: str, test_case: Dict) -> Dict:
    """
    Calculate accuracy for a single test case
    حساب الدقة لحالة اختبار واحدة
    """
    response_lower = response.lower()
    
    # Check expected facts
    facts_found = []
    facts_missing = []
    
    for fact_tuple in test_case["expected_facts"]:
        fact = fact_tuple[0].lower()
        description = fact_tuple[1] if len(fact_tuple) > 1 else ""
        
        # Flexible matching
        words = fact.split()
        matches = sum(1 for w in words if w in response_lower)
        
        if matches >= len(words) * 0.6:  # 60% match threshold
            facts_found.append(f"{fact} ({description})")
        else:
            facts_missing.append(f"{fact} ({description})")
    
    # Check for wrong facts (hallucinations)
    wrong_facts_found = []
    for wrong_tuple in test_case.get("wrong_facts", []):
        wrong_fact = wrong_tuple[0].lower()
        reason = wrong_tuple[1] if len(wrong_tuple) > 1 else ""
        
        if wrong_fact in response_lower:
            wrong_facts_found.append(f"❌ {wrong_fact}: {reason}")
    
    # Calculate scores
    total_expected = len(test_case["expected_facts"])
    found_count = len(facts_found)
    
    # Accuracy with penalty for wrong facts
    base_accuracy = found_count / total_expected if total_expected > 0 else 0
    wrong_penalty = len(wrong_facts_found) * 0.15  # 15% penalty per wrong fact
    final_accuracy = max(0, base_accuracy - wrong_penalty)
    
    return {
        "test_id": test_case["id"],
        "plant": test_case.get("plant", "N/A"),
        "category": test_case["category"],
        "accuracy": final_accuracy,
        "base_accuracy": base_accuracy,
        "facts_found": facts_found,
        "facts_missing": facts_missing,
        "wrong_facts": wrong_facts_found,
        "coverage": f"{found_count}/{total_expected}",
        "has_hallucination": len(wrong_facts_found) > 0
    }


# ===========================================
# 🤖 Chatbot Caller
# ===========================================

async def call_chatbot(question: str, api_url: str) -> str:
    """Call the chatbot API"""
    try:
        async with httpx.AsyncClient() as client:
            response = await client.post(
                f"{api_url}/api/v1/chat",
                json={"message": question},
                timeout=30.0
            )
            data = response.json()
            return data.get("content", "")
    except Exception as e:
        return f"[ERROR: {e}]"


# ===========================================
# 📊 Main Test Runner
# ===========================================

async def run_accuracy_tests(api_url: str = "http://localhost:8001"):
    """
    Run all accuracy tests
    تشغيل جميع اختبارات الدقة
    """
    print("=" * 70)
    print("🧪 CHATBOT ACCURACY TEST")
    print("   اختبار دقة الشات بوت")
    print("=" * 70)
    print(f"🌐 API URL: {api_url}")
    print(f"📅 Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print("=" * 70)
    print()
    
    results = []
    category_scores = {}
    
    for i, test_case in enumerate(TEST_CASES, 1):
        print(f"\n📝 Test {i}/{len(TEST_CASES)}: {test_case['id']}")
        print(f"   Question: {test_case['question']}")
        
        # Call chatbot
        print("   ⏳ Getting response...")
        response = await call_chatbot(test_case["question"], api_url)
        
        if response.startswith("[ERROR"):
            print(f"   ❌ {response}")
            continue
        
        print(f"   📨 Response: {response[:100]}...")
        
        # Calculate accuracy
        result = calculate_fact_accuracy(response, test_case)
        results.append(result)
        
        # Accumulate by category
        cat = result["category"]
        if cat not in category_scores:
            category_scores[cat] = []
        category_scores[cat].append(result["accuracy"])
        
        # Display result
        status = "✅" if result["accuracy"] >= 0.7 else "⚠️" if result["accuracy"] >= 0.5 else "❌"
        print(f"   {status} Accuracy: {result['accuracy']:.1%} (Coverage: {result['coverage']})")
        
        if result["facts_missing"]:
            print(f"   📋 Missing: {', '.join(result['facts_missing'][:2])}")
        
        if result["wrong_facts"]:
            print(f"   ⚠️ HALLUCINATION DETECTED:")
            for wf in result["wrong_facts"]:
                print(f"      {wf}")
    
    # ===========================================
    # 📊 Summary Report
    # ===========================================
    
    print("\n")
    print("=" * 70)
    print("📊 ACCURACY SUMMARY REPORT")
    print("   تقرير ملخص الدقة")
    print("=" * 70)
    
    if results:
        # Overall accuracy
        all_scores = [r["accuracy"] for r in results]
        avg_accuracy = sum(all_scores) / len(all_scores)
        
        print(f"\n🎯 Overall Accuracy: {avg_accuracy:.1%}")
        print(f"   الدقة الإجمالية: {avg_accuracy:.1%}")
        
        # Interpretation
        if avg_accuracy >= 0.8:
            print("   📈 Grade: EXCELLENT (ممتاز)")
        elif avg_accuracy >= 0.7:
            print("   📈 Grade: GOOD (جيد)")
        elif avg_accuracy >= 0.5:
            print("   📈 Grade: NEEDS IMPROVEMENT (يحتاج تحسين)")
        else:
            print("   📈 Grade: POOR (ضعيف)")
        
        # By category
        print(f"\n📋 Accuracy by Category:")
        for cat, scores in category_scores.items():
            cat_avg = sum(scores) / len(scores) if scores else 0
            print(f"   • {cat}: {cat_avg:.1%}")
        
        # Hallucination rate
        hallucination_count = sum(1 for r in results if r["has_hallucination"])
        hallucination_rate = hallucination_count / len(results)
        print(f"\n⚠️ Hallucination Rate: {hallucination_rate:.1%}")
        print(f"   معدل اختراع المعلومات: {hallucination_rate:.1%}")
        
        # Problem areas
        low_accuracy = [r for r in results if r["accuracy"] < 0.6]
        if low_accuracy:
            print(f"\n🔴 Problem Areas ({len(low_accuracy)} tests):")
            for r in low_accuracy:
                print(f"   • {r['plant']}: {r['accuracy']:.1%}")
        
        # Detailed scores table
        print("\n" + "-" * 70)
        print("📝 Detailed Results:")
        print("-" * 70)
        print(f"{'Plant':<15} {'Category':<15} {'Accuracy':<12} {'Coverage':<12} {'Status'}")
        print("-" * 70)
        
        for r in results:
            status = "✅" if r["accuracy"] >= 0.7 else "⚠️" if r["accuracy"] >= 0.5 else "❌"
            print(f"{r['plant']:<15} {r['category']:<15} {r['accuracy']:.1%}        {r['coverage']:<12} {status}")
        
        print("-" * 70)
    
    print("\n" + "=" * 70)
    print("✅ Test Complete!")
    print("=" * 70)
    
    return {
        "overall_accuracy": avg_accuracy if results else 0,
        "results": results,
        "category_scores": category_scores
    }


# ===========================================
# 📖 How to Interpret Results
# ===========================================

INTERPRETATION_GUIDE = """
📖 HOW TO INTERPRET ACCURACY RESULTS
   كيفية تفسير نتائج الدقة
   
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

🎯 ACCURACY SCORE (نسبة الدقة):
   
   90-100% ✅ EXCELLENT (ممتاز)
   • The chatbot provides accurate, complete information
   • الشات بوت يقدم معلومات دقيقة وكاملة
   
   70-89%  ✅ GOOD (جيد)
   • Most information is correct, minor omissions
   • معظم المعلومات صحيحة، نقص بسيط
   
   50-69%  ⚠️ NEEDS IMPROVEMENT (يحتاج تحسين)
   • Missing important facts or some errors
   • نقص حقائق مهمة أو بعض الأخطاء
   
   0-49%   ❌ POOR (ضعيف)
   • Major errors or hallucinations
   • أخطاء كبيرة أو اختراع معلومات

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

📊 WHAT EACH METRIC MEANS:

   Coverage (التغطية):
   • How many expected facts were mentioned
   • Example: 3/4 = 3 facts found out of 4 expected
   
   Hallucination (اختراع المعلومات):
   • When the bot says something FALSE
   • Example: "الصبار يحتاج تقليم منتظم" ← WRONG!
   • This is the MOST SERIOUS problem

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

🔧 HOW TO IMPROVE ACCURACY:

   1. Expand Knowledge Base (توسيع قاعدة المعرفة)
      • Add more plant information JSON files
      • Include accurate facts for each plant
   
   2. Better Prompts (تحسين التعليمات)
      • Tell LLM to say "I don't know" when uncertain
      • Add verified facts in system prompt
   
   3. Web Search Integration (دمج البحث)
      • Add real-time web search for verification
      • Most effective solution for accuracy
   
   4. Fact Checking Layer (طبقة تحقق)
      • Add a verification step before responding
      • Compare response against known facts

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""


# ===========================================
# 🚀 Run Tests
# ===========================================

if __name__ == "__main__":
    import sys
    
    # Get API URL from command line or use default
    api_url = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8001"
    
    print(INTERPRETATION_GUIDE)
    print("\n" + "=" * 70 + "\n")
    
    # Run tests
    asyncio.run(run_accuracy_tests(api_url))
