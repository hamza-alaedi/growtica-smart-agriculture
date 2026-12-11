"""
===========================================
Chatbot Accuracy Evaluation System
نظام تقييم دقة الشات بوت
===========================================

This module provides multiple methods to measure chatbot accuracy:
1. Retrieval Accuracy - How well RAG finds relevant information
2. Factual Accuracy - Comparing responses against ground truth
3. Response Quality - Using LLM-as-judge
4. Automated Metrics - BLEU, ROUGE, Semantic Similarity
5. User Feedback Analysis
"""

import json
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime
import numpy as np
from collections import defaultdict


# ===========================================
# 📦 Data Models
# ===========================================

@dataclass
class TestCase:
    """
    A single test case for evaluation
    حالة اختبار واحدة للتقييم
    """
    question: str                          # السؤال
    expected_answer: str                   # الإجابة المتوقعة (Ground Truth)
    expected_facts: List[str]              # الحقائق التي يجب أن تكون موجودة
    category: str = "general"              # التصنيف (plant_care, disease, toxicity)
    plant_name: Optional[str] = None       # اسم النبات
    difficulty: str = "medium"             # easy, medium, hard
    
    def to_dict(self) -> Dict:
        return {
            "question": self.question,
            "expected_answer": self.expected_answer,
            "expected_facts": self.expected_facts,
            "category": self.category,
            "plant_name": self.plant_name,
            "difficulty": self.difficulty
        }


@dataclass
class EvaluationResult:
    """
    Result of evaluating a single response
    نتيجة تقييم إجابة واحدة
    """
    question: str
    chatbot_response: str
    expected_answer: str
    
    # Scores (0.0 to 1.0)
    factual_accuracy: float = 0.0      # دقة الحقائق
    retrieval_accuracy: float = 0.0    # دقة الاسترجاع
    semantic_similarity: float = 0.0   # التشابه الدلالي
    completeness: float = 0.0          # الاكتمال
    
    # Details
    facts_found: List[str] = field(default_factory=list)
    facts_missing: List[str] = field(default_factory=list)
    facts_wrong: List[str] = field(default_factory=list)
    
    # Overall
    overall_score: float = 0.0
    
    def to_dict(self) -> Dict:
        return {
            "question": self.question,
            "factual_accuracy": self.factual_accuracy,
            "retrieval_accuracy": self.retrieval_accuracy,
            "semantic_similarity": self.semantic_similarity,
            "completeness": self.completeness,
            "overall_score": self.overall_score,
            "facts_found": self.facts_found,
            "facts_missing": self.facts_missing,
            "facts_wrong": self.facts_wrong
        }


# ===========================================
# 📝 Test Dataset
# ===========================================

# Ground Truth Dataset - الإجابات الصحيحة المعروفة
GROUND_TRUTH_DATASET = [
    # === Tomato (طماطم) ===
    TestCase(
        question="كيف أعتني بنبات الطماطم؟",
        expected_answer="الطماطم تحتاج 6-8 ساعات شمس مباشرة، ري كل 2-3 أيام، درجة حرارة 18-29°C",
        expected_facts=[
            "6-8 ساعات شمس",
            "ري كل 2-3 أيام",
            "درجة حرارة 18-29",
            "شمس مباشرة"
        ],
        category="plant_care",
        plant_name="طماطم"
    ),
    TestCase(
        question="هل الطماطم سامة؟",
        expected_answer="ثمار الطماطم آمنة للأكل، لكن الأوراق والسيقان سامة لاحتوائها على مادة السولانين",
        expected_facts=[
            "الثمار آمنة",
            "الأوراق سامة",
            "السيقان سامة",
            "سولانين"
        ],
        category="toxicity",
        plant_name="طماطم"
    ),
    
    # === Jasmine (ياسمين) ===
    TestCase(
        question="كيف أعتني بالياسمين؟",
        expected_answer="الياسمين يحتاج 6+ ساعات شمس مباشرة، درجة حرارة 15-24°C، ري منتظم مع ترك التربة تجف",
        expected_facts=[
            "6 ساعات شمس",
            "شمس مباشرة",
            "15-24 درجة",
            "ري منتظم"
        ],
        category="plant_care",
        plant_name="ياسمين"
    ),
    TestCase(
        question="هل الياسمين سام؟",
        expected_answer="الياسمين غير سام للإنسان والحيوانات الأليفة، والأزهار صالحة للأكل",
        expected_facts=[
            "غير سام",
            "آمن للحيوانات",
            "الأزهار صالحة للأكل"
        ],
        category="toxicity",
        plant_name="ياسمين"
    ),
    
    # === Cactus (صبار) ===
    TestCase(
        question="كيف أعتني بالصبار؟",
        expected_answer="الصبار يحتاج شمس مباشرة 6+ ساعات، ري كل 10-14 يوم صيفاً و4-6 أسابيع شتاءً، تربة جيدة التصريف",
        expected_facts=[
            "شمس مباشرة",
            "6 ساعات",
            "ري قليل",
            "تربة جيدة التصريف"
        ],
        category="plant_care",
        plant_name="صبار"
    ),
    TestCase(
        question="هل يحتاج الصبار تقليم منتظم؟",
        expected_answer="لا، الصبار لا يحتاج تقليم منتظم. فقط إزالة الأجزاء التالفة أو الميتة عند الحاجة",
        expected_facts=[
            "لا يحتاج تقليم منتظم",
            "إزالة التالف فقط"
        ],
        category="plant_care",
        plant_name="صبار"
    ),
    
    # === Lilac (ليلك) ===
    TestCase(
        question="ما هي متطلبات نبات الليلك؟",
        expected_answer="الليلك يحتاج شمس كاملة 6+ ساعات، يتحمل البرد الشديد حتى -30°C، ري أسبوعي",
        expected_facts=[
            "شمس كاملة",
            "6 ساعات",
            "يتحمل البرد",
            "-30"
        ],
        category="plant_care",
        plant_name="ليلك"
    ),
    
    # === Diseases (أمراض) ===
    TestCase(
        question="ما هو البياض الدقيقي وكيف أعالجه؟",
        expected_answer="البياض الدقيقي مرض فطري يظهر كطبقة بيضاء على الأوراق. العلاج: تحسين التهوية، تقليل الرطوبة، استخدام مبيد فطري",
        expected_facts=[
            "مرض فطري",
            "طبقة بيضاء",
            "تحسين التهوية",
            "مبيد فطري"
        ],
        category="disease",
        plant_name=None
    ),
]


# ===========================================
# 🔍 Accuracy Calculators
# ===========================================

class FactualAccuracyCalculator:
    """
    Method 1: Factual Accuracy
    الطريقة 1: دقة الحقائق
    
    يقارن الحقائق في الإجابة مع الحقائق المتوقعة
    """
    
    @staticmethod
    def calculate(
        response: str,
        expected_facts: List[str],
        strict: bool = False
    ) -> Tuple[float, List[str], List[str], List[str]]:
        """
        Calculate factual accuracy
        
        Args:
            response: إجابة الشات بوت
            expected_facts: الحقائق المتوقعة
            strict: مطابقة صارمة أم مرنة
            
        Returns:
            (accuracy_score, facts_found, facts_missing, facts_wrong)
        """
        response_lower = response.lower()
        
        facts_found = []
        facts_missing = []
        
        for fact in expected_facts:
            fact_lower = fact.lower()
            
            # Check if fact exists in response
            if strict:
                # Exact match
                found = fact_lower in response_lower
            else:
                # Flexible match - check for key parts
                parts = fact_lower.split()
                # At least 70% of words should match
                matches = sum(1 for part in parts if part in response_lower)
                found = matches / len(parts) >= 0.7
            
            if found:
                facts_found.append(fact)
            else:
                facts_missing.append(fact)
        
        # Calculate accuracy
        if len(expected_facts) == 0:
            accuracy = 1.0
        else:
            accuracy = len(facts_found) / len(expected_facts)
        
        # Detect wrong facts (simplified - in production, use NLI model)
        facts_wrong = []  # Would need NLI model to detect contradictions
        
        return accuracy, facts_found, facts_missing, facts_wrong
    
    @staticmethod
    def calculate_with_penalties(
        response: str,
        expected_facts: List[str],
        wrong_facts: List[str] = None
    ) -> float:
        """
        Calculate with penalties for wrong information
        
        Wrong facts have higher penalty than missing facts
        """
        accuracy, found, missing, _ = FactualAccuracyCalculator.calculate(
            response, expected_facts
        )
        
        # Penalty for wrong facts (if detected)
        if wrong_facts:
            wrong_penalty = len(wrong_facts) * 0.2  # 20% penalty per wrong fact
            accuracy = max(0, accuracy - wrong_penalty)
        
        return accuracy


class SemanticSimilarityCalculator:
    """
    Method 2: Semantic Similarity
    الطريقة 2: التشابه الدلالي
    
    يقارن معنى الإجابة مع الإجابة المتوقعة
    """
    
    def __init__(self, embedding_model=None):
        """Initialize with embedding model"""
        self.model = embedding_model
        self._load_model()
    
    def _load_model(self):
        """Load sentence transformer model"""
        try:
            from sentence_transformers import SentenceTransformer
            if self.model is None:
                self.model = SentenceTransformer('intfloat/multilingual-e5-base')
        except ImportError:
            print("⚠️ sentence-transformers not installed")
            self.model = None
    
    def calculate(self, response: str, expected: str) -> float:
        """
        Calculate semantic similarity using embeddings
        
        Returns:
            Similarity score 0.0 to 1.0
        """
        if self.model is None:
            return 0.0
        
        try:
            # Encode both texts
            embeddings = self.model.encode([response, expected])
            
            # Calculate cosine similarity
            similarity = np.dot(embeddings[0], embeddings[1]) / (
                np.linalg.norm(embeddings[0]) * np.linalg.norm(embeddings[1])
            )
            
            # Normalize to 0-1 range (cosine similarity can be -1 to 1)
            return float((similarity + 1) / 2)
            
        except Exception as e:
            print(f"Similarity calculation error: {e}")
            return 0.0
    
    def calculate_batch(
        self,
        responses: List[str],
        expected: List[str]
    ) -> List[float]:
        """Calculate similarity for multiple pairs"""
        return [
            self.calculate(r, e)
            for r, e in zip(responses, expected)
        ]


class RetrievalAccuracyCalculator:
    """
    Method 3: Retrieval Accuracy
    الطريقة 3: دقة الاسترجاع
    
    يقيس جودة نتائج البحث في قاعدة المعرفة
    """
    
    @staticmethod
    def calculate_precision_at_k(
        retrieved_docs: List[str],
        relevant_docs: List[str],
        k: int = 5
    ) -> float:
        """
        Precision@K: What fraction of retrieved docs are relevant?
        
        Precision@K = (Relevant docs in top K) / K
        """
        top_k = retrieved_docs[:k]
        relevant_count = sum(1 for doc in top_k if doc in relevant_docs)
        return relevant_count / k
    
    @staticmethod
    def calculate_recall_at_k(
        retrieved_docs: List[str],
        relevant_docs: List[str],
        k: int = 5
    ) -> float:
        """
        Recall@K: What fraction of relevant docs were retrieved?
        
        Recall@K = (Relevant docs in top K) / (Total relevant docs)
        """
        if len(relevant_docs) == 0:
            return 1.0
        
        top_k = retrieved_docs[:k]
        relevant_count = sum(1 for doc in top_k if doc in relevant_docs)
        return relevant_count / len(relevant_docs)
    
    @staticmethod
    def calculate_mrr(
        retrieved_docs: List[str],
        relevant_docs: List[str]
    ) -> float:
        """
        Mean Reciprocal Rank: How high is the first relevant result?
        
        MRR = 1 / (rank of first relevant doc)
        """
        for i, doc in enumerate(retrieved_docs, 1):
            if doc in relevant_docs:
                return 1.0 / i
        return 0.0
    
    @staticmethod
    def calculate_ndcg(
        retrieved_docs: List[str],
        relevance_scores: Dict[str, float],
        k: int = 5
    ) -> float:
        """
        Normalized Discounted Cumulative Gain
        
        Measures ranking quality considering relevance levels
        """
        # DCG
        dcg = 0.0
        for i, doc in enumerate(retrieved_docs[:k], 1):
            rel = relevance_scores.get(doc, 0)
            dcg += rel / np.log2(i + 1)
        
        # Ideal DCG
        ideal_rels = sorted(relevance_scores.values(), reverse=True)[:k]
        idcg = sum(rel / np.log2(i + 2) for i, rel in enumerate(ideal_rels))
        
        if idcg == 0:
            return 0.0
        
        return dcg / idcg


class LLMAsJudge:
    """
    Method 4: LLM-as-Judge
    الطريقة 4: استخدام LLM كحَكَم
    
    يستخدم نموذج لغوي آخر لتقييم جودة الإجابة
    """
    
    EVALUATION_PROMPT = """قيّم إجابة الشات بوت التالية:

السؤال: {question}

الإجابة المتوقعة (الصحيحة): {expected}

إجابة الشات بوت: {response}

قيّم الإجابة من 0 إلى 10 حسب المعايير التالية:
1. الدقة (هل المعلومات صحيحة؟)
2. الاكتمال (هل غطت كل النقاط المهمة؟)
3. الوضوح (هل الإجابة مفهومة؟)
4. عدم الاختراع (هل هناك معلومات خاطئة أو مخترعة؟)

أجب بصيغة JSON فقط:
{{
    "accuracy_score": 0-10,
    "completeness_score": 0-10,
    "clarity_score": 0-10,
    "hallucination_detected": true/false,
    "hallucinated_facts": ["..."],
    "missing_facts": ["..."],
    "overall_score": 0-10,
    "explanation": "..."
}}"""

    def __init__(self, groq_client=None):
        self.client = groq_client
    
    async def evaluate(
        self,
        question: str,
        response: str,
        expected: str
    ) -> Dict[str, Any]:
        """
        Use LLM to evaluate response quality
        """
        if self.client is None:
            return {"error": "No LLM client configured"}
        
        prompt = self.EVALUATION_PROMPT.format(
            question=question,
            expected=expected,
            response=response
        )
        
        try:
            result = await self.client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1  # Low temperature for consistent evaluation
            )
            
            # Parse JSON response
            content = result.choices[0].message.content
            return json.loads(content)
            
        except Exception as e:
            return {"error": str(e)}


# ===========================================
# 📊 Comprehensive Evaluator
# ===========================================

class ChatbotEvaluator:
    """
    Comprehensive chatbot evaluation system
    نظام تقييم شامل للشات بوت
    
    Combines multiple accuracy metrics
    """
    
    def __init__(self, chatbot_api_url: str = "http://localhost:8001/api/v1"):
        self.api_url = chatbot_api_url
        self.factual_calc = FactualAccuracyCalculator()
        self.semantic_calc = SemanticSimilarityCalculator()
        self.retrieval_calc = RetrievalAccuracyCalculator()
        self.results: List[EvaluationResult] = []
    
    async def evaluate_single(
        self,
        test_case: TestCase,
        chatbot_response: str
    ) -> EvaluationResult:
        """
        Evaluate a single test case
        تقييم حالة اختبار واحدة
        """
        # 1. Factual Accuracy
        factual_score, found, missing, wrong = self.factual_calc.calculate(
            chatbot_response,
            test_case.expected_facts
        )
        
        # 2. Semantic Similarity
        semantic_score = self.semantic_calc.calculate(
            chatbot_response,
            test_case.expected_answer
        )
        
        # 3. Completeness (based on facts coverage)
        completeness = len(found) / max(len(test_case.expected_facts), 1)
        
        # 4. Overall Score (weighted average)
        overall = (
            factual_score * 0.4 +      # 40% weight for facts
            semantic_score * 0.3 +     # 30% weight for meaning
            completeness * 0.3         # 30% weight for completeness
        )
        
        result = EvaluationResult(
            question=test_case.question,
            chatbot_response=chatbot_response,
            expected_answer=test_case.expected_answer,
            factual_accuracy=factual_score,
            semantic_similarity=semantic_score,
            completeness=completeness,
            overall_score=overall,
            facts_found=found,
            facts_missing=missing,
            facts_wrong=wrong
        )
        
        self.results.append(result)
        return result
    
    async def evaluate_dataset(
        self,
        test_cases: List[TestCase] = None,
        get_response_func=None
    ) -> Dict[str, Any]:
        """
        Evaluate entire test dataset
        تقييم مجموعة البيانات كاملة
        
        Args:
            test_cases: List of test cases (uses default if None)
            get_response_func: Function to get chatbot response
            
        Returns:
            Comprehensive evaluation report
        """
        if test_cases is None:
            test_cases = GROUND_TRUTH_DATASET
        
        self.results = []
        category_scores = defaultdict(list)
        
        for test_case in test_cases:
            # Get chatbot response
            if get_response_func:
                response = await get_response_func(test_case.question)
            else:
                response = await self._call_chatbot(test_case.question)
            
            # Evaluate
            result = await self.evaluate_single(test_case, response)
            category_scores[test_case.category].append(result.overall_score)
        
        # Calculate aggregate metrics
        all_scores = [r.overall_score for r in self.results]
        
        report = {
            "timestamp": datetime.now().isoformat(),
            "total_tests": len(self.results),
            
            # Overall Metrics
            "overall_accuracy": np.mean(all_scores),
            "accuracy_std": np.std(all_scores),
            "min_accuracy": np.min(all_scores),
            "max_accuracy": np.max(all_scores),
            
            # By Category
            "category_accuracy": {
                cat: np.mean(scores)
                for cat, scores in category_scores.items()
            },
            
            # Component Metrics
            "factual_accuracy_avg": np.mean([r.factual_accuracy for r in self.results]),
            "semantic_similarity_avg": np.mean([r.semantic_similarity for r in self.results]),
            "completeness_avg": np.mean([r.completeness for r in self.results]),
            
            # Problem Areas
            "low_accuracy_questions": [
                {"question": r.question, "score": r.overall_score}
                for r in self.results if r.overall_score < 0.6
            ],
            
            # Detailed Results
            "detailed_results": [r.to_dict() for r in self.results]
        }
        
        return report
    
    async def _call_chatbot(self, question: str) -> str:
        """Call chatbot API"""
        import httpx
        
        try:
            async with httpx.AsyncClient() as client:
                response = await client.post(
                    f"{self.api_url}/chat",
                    json={"message": question},
                    timeout=30.0
                )
                data = response.json()
                return data.get("content", "")
        except Exception as e:
            return f"Error: {e}"
    
    def generate_report(self) -> str:
        """Generate human-readable report"""
        if not self.results:
            return "No evaluation results available."
        
        report = []
        report.append("=" * 60)
        report.append("📊 CHATBOT ACCURACY EVALUATION REPORT")
        report.append("=" * 60)
        report.append("")
        
        # Overall Stats
        scores = [r.overall_score for r in self.results]
        report.append(f"📈 Overall Accuracy: {np.mean(scores):.1%}")
        report.append(f"   Standard Deviation: {np.std(scores):.1%}")
        report.append(f"   Min: {np.min(scores):.1%} | Max: {np.max(scores):.1%}")
        report.append("")
        
        # Component Breakdown
        report.append("📋 Component Breakdown:")
        report.append(f"   Factual Accuracy: {np.mean([r.factual_accuracy for r in self.results]):.1%}")
        report.append(f"   Semantic Similarity: {np.mean([r.semantic_similarity for r in self.results]):.1%}")
        report.append(f"   Completeness: {np.mean([r.completeness for r in self.results]):.1%}")
        report.append("")
        
        # Detailed Results
        report.append("📝 Detailed Results:")
        report.append("-" * 60)
        
        for i, r in enumerate(self.results, 1):
            status = "✅" if r.overall_score >= 0.7 else "⚠️" if r.overall_score >= 0.5 else "❌"
            report.append(f"\n{i}. {status} {r.question[:50]}...")
            report.append(f"   Score: {r.overall_score:.1%}")
            report.append(f"   Facts Found: {len(r.facts_found)}/{len(r.facts_found) + len(r.facts_missing)}")
            if r.facts_missing:
                report.append(f"   Missing: {', '.join(r.facts_missing[:3])}")
        
        report.append("")
        report.append("=" * 60)
        
        return "\n".join(report)


# ===========================================
# 🧪 Quick Test Function
# ===========================================

def quick_accuracy_test(response: str, expected_facts: List[str]) -> Dict:
    """
    Quick accuracy test for a single response
    اختبار سريع لدقة إجابة واحدة
    
    Usage:
        result = quick_accuracy_test(
            response="الطماطم تحتاج 6 ساعات شمس وري منتظم",
            expected_facts=["6 ساعات شمس", "ري منتظم", "18-29 درجة"]
        )
        print(f"Accuracy: {result['accuracy']:.1%}")
    """
    accuracy, found, missing, wrong = FactualAccuracyCalculator.calculate(
        response, expected_facts
    )
    
    return {
        "accuracy": accuracy,
        "facts_found": found,
        "facts_missing": missing,
        "total_expected": len(expected_facts),
        "coverage": f"{len(found)}/{len(expected_facts)}"
    }


# ===========================================
# 📊 Example Usage
# ===========================================

if __name__ == "__main__":
    # Example: Quick test
    print("🧪 Quick Accuracy Test Example")
    print("-" * 40)
    
    # Simulated chatbot response
    chatbot_response = """
    الطماطم من النباتات سهلة الزراعة!
    تحتاج إلى 6-8 ساعات من الشمس المباشرة يومياً.
    قم بريها كل 2-3 أيام في الصيف.
    درجة الحرارة المثالية هي 20-25 درجة مئوية.
    """
    
    expected_facts = [
        "6-8 ساعات شمس",
        "ري كل 2-3 أيام",
        "درجة حرارة 18-29",
        "شمس مباشرة"
    ]
    
    result = quick_accuracy_test(chatbot_response, expected_facts)
    
    print(f"Response: {chatbot_response[:100]}...")
    print(f"\nAccuracy: {result['accuracy']:.1%}")
    print(f"Coverage: {result['coverage']}")
    print(f"Found: {result['facts_found']}")
    print(f"Missing: {result['facts_missing']}")
