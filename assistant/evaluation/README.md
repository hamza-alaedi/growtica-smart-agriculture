# 📊 How to Calculate Chatbot Accuracy
# كيفية حساب دقة الشات بوت

## 🎯 Overview - نظرة عامة

There are **4 main methods** to measure chatbot accuracy:

```
┌─────────────────────────────────────────────────────────────────────┐
│                   CHATBOT ACCURACY METHODS                          │
│                   طرق قياس دقة الشات بوت                            │
├─────────────────────────────────────────────────────────────────────┤
│                                                                      │
│   1️⃣ FACTUAL ACCURACY         →  Are the facts correct?            │
│      دقة الحقائق                   هل الحقائق صحيحة؟                │
│                                                                      │
│   2️⃣ SEMANTIC SIMILARITY      →  Is the meaning similar?           │
│      التشابه الدلالي               هل المعنى متشابه؟                │
│                                                                      │
│   3️⃣ RETRIEVAL ACCURACY       →  Did RAG find the right info?      │
│      دقة الاسترجاع                 هل وجد RAG المعلومات الصحيحة؟    │
│                                                                      │
│   4️⃣ LLM-AS-JUDGE             →  Does another AI think it's good?  │
│      تقييم بواسطة AI آخر          هل AI آخر يعتقد أنها جيدة؟       │
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 1️⃣ Factual Accuracy (دقة الحقائق)

### What is it?
Compare the chatbot's response against **known correct facts** (Ground Truth).

### How it works:

```
┌─────────────────────────────────────────────────────────────────────┐
│                                                                      │
│   Question: "كيف أعتني بالطماطم؟"                                   │
│                                                                      │
│   Expected Facts (الحقائق المتوقعة):                                │
│   ┌───────────────────────────────────────────────────────┐         │
│   │ ✓ 6-8 ساعات شمس                                       │         │
│   │ ✓ شمس مباشرة                                          │         │
│   │ ✓ ري كل 2-3 أيام                                      │         │
│   │ ✓ درجة حرارة 18-29°C                                  │         │
│   └───────────────────────────────────────────────────────┘         │
│                                                                      │
│   Chatbot Response:                                                  │
│   "الطماطم تحتاج 6 ساعات شمس مباشرة، وري كل 3 أيام"                │
│                                                                      │
│   Evaluation:                                                        │
│   ┌───────────────────────────────────────────────────────┐         │
│   │ ✅ 6-8 ساعات شمس      → FOUND                         │         │
│   │ ✅ شمس مباشرة         → FOUND                         │         │
│   │ ✅ ري كل 2-3 أيام     → FOUND                         │         │
│   │ ❌ درجة حرارة 18-29   → MISSING                       │         │
│   └───────────────────────────────────────────────────────┘         │
│                                                                      │
│   Accuracy = Found / Total = 3/4 = 75%                              │
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘
```

### Formula:

```
                    Number of Correct Facts Found
Factual Accuracy = ────────────────────────────────
                    Total Expected Facts

With Hallucination Penalty:
Accuracy = Base Accuracy - (Wrong Facts × 0.15)
```

### Code Example:

```python
def calculate_factual_accuracy(response: str, expected_facts: List[str]) -> float:
    """
    Calculate factual accuracy
    
    Args:
        response: Chatbot's answer
        expected_facts: List of facts that should be in the answer
    
    Returns:
        Accuracy score 0.0 to 1.0
    """
    response_lower = response.lower()
    found = 0
    
    for fact in expected_facts:
        if fact.lower() in response_lower:
            found += 1
    
    accuracy = found / len(expected_facts) if expected_facts else 0
    return accuracy

# Example
response = "الطماطم تحتاج 6 ساعات شمس مباشرة، وري كل 3 أيام"
facts = ["6 ساعات شمس", "شمس مباشرة", "ري كل 2-3 أيام", "18-29 درجة"]

accuracy = calculate_factual_accuracy(response, facts)
print(f"Accuracy: {accuracy:.1%}")  # Output: Accuracy: 75.0%
```

---

## 2️⃣ Semantic Similarity (التشابه الدلالي)

### What is it?
Measure how **similar in meaning** the response is to the expected answer, even if the words are different.

### How it works:

```
┌─────────────────────────────────────────────────────────────────────┐
│                                                                      │
│   Expected: "الطماطم تحتاج 6-8 ساعات شمس مباشرة"                    │
│                           ↓                                          │
│                    [Embedding Model]                                 │
│                           ↓                                          │
│              Vector: [0.12, 0.45, 0.78, ...]                        │
│                                                                      │
│   Response:  "البندورة تحب ضوء الشمس المباشر 6 ساعات"               │
│                           ↓                                          │
│                    [Embedding Model]                                 │
│                           ↓                                          │
│              Vector: [0.13, 0.44, 0.76, ...]                        │
│                                                                      │
│                           ↓                                          │
│              Cosine Similarity = 0.92 (92%)                         │
│                                                                      │
│   ✅ High similarity despite different words!                        │
│      (طماطم = بندورة, تحتاج = تحب)                                  │
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘
```

### Formula:

```
                              A · B
Cosine Similarity = ────────────────────────
                     ||A|| × ||B||

Where:
  A = Embedding vector of expected answer
  B = Embedding vector of chatbot response
```

### Code Example:

```python
from sentence_transformers import SentenceTransformer
import numpy as np

def calculate_semantic_similarity(response: str, expected: str) -> float:
    """
    Calculate semantic similarity using embeddings
    """
    model = SentenceTransformer('intfloat/multilingual-e5-base')
    
    # Convert to vectors
    embeddings = model.encode([response, expected])
    
    # Calculate cosine similarity
    similarity = np.dot(embeddings[0], embeddings[1]) / (
        np.linalg.norm(embeddings[0]) * np.linalg.norm(embeddings[1])
    )
    
    return float(similarity)

# Example
expected = "الطماطم تحتاج 6-8 ساعات شمس مباشرة"
response = "البندورة تحب ضوء الشمس المباشر 6 ساعات"

similarity = calculate_semantic_similarity(response, expected)
print(f"Similarity: {similarity:.1%}")  # Output: ~92%
```

---

## 3️⃣ Retrieval Accuracy (دقة الاسترجاع - RAG)

### What is it?
Measure how well the RAG system **retrieves relevant information** from the knowledge base.

### Metrics:

```
┌─────────────────────────────────────────────────────────────────────┐
│                                                                      │
│   Query: "كيف أعتني بالطماطم"                                       │
│                                                                      │
│   Retrieved Documents (ما تم استرجاعه):                             │
│   ┌───────────────────────────────────────────────────────┐         │
│   │ 1. "الطماطم تحتاج شمس مباشرة..."        ✅ Relevant   │         │
│   │ 2. "ري الطماطم كل 2-3 أيام..."          ✅ Relevant   │         │
│   │ 3. "الفراولة تحتاج..."                   ❌ Not Relevant│         │
│   │ 4. "أمراض الطماطم..."                   ⚠️ Partial    │         │
│   │ 5. "زراعة الخيار..."                    ❌ Not Relevant│         │
│   └───────────────────────────────────────────────────────┘         │
│                                                                      │
│   Relevant Documents (الوثائق ذات الصلة الفعلية):                   │
│   • معلومات عن ري الطماطم                                           │
│   • معلومات عن ضوء الطماطم                                          │
│   • معلومات عن درجة حرارة الطماطم                                    │
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘

METRICS:

┌─────────────────────────────────────────────────────────────────────┐
│                                                                      │
│   Precision@K = Relevant in top K / K                               │
│   Example: 2 relevant in top 5 → Precision@5 = 2/5 = 40%            │
│                                                                      │
│   Recall@K = Relevant in top K / Total Relevant                     │
│   Example: 2 found / 3 total → Recall@5 = 2/3 = 67%                 │
│                                                                      │
│   MRR = 1 / Rank of first relevant                                  │
│   Example: First relevant at position 1 → MRR = 1/1 = 100%          │
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘
```

### Code Example:

```python
def precision_at_k(retrieved: List[str], relevant: List[str], k: int = 5) -> float:
    """What fraction of retrieved docs are relevant?"""
    top_k = retrieved[:k]
    relevant_count = sum(1 for doc in top_k if doc in relevant)
    return relevant_count / k

def recall_at_k(retrieved: List[str], relevant: List[str], k: int = 5) -> float:
    """What fraction of relevant docs were retrieved?"""
    top_k = retrieved[:k]
    relevant_count = sum(1 for doc in top_k if doc in relevant)
    return relevant_count / len(relevant) if relevant else 0

def mrr(retrieved: List[str], relevant: List[str]) -> float:
    """Mean Reciprocal Rank - how high is first relevant result?"""
    for i, doc in enumerate(retrieved, 1):
        if doc in relevant:
            return 1.0 / i
    return 0.0
```

---

## 4️⃣ LLM-as-Judge (تقييم بواسطة AI آخر)

### What is it?
Use **another AI model** to evaluate the quality of responses.

### How it works:

```
┌─────────────────────────────────────────────────────────────────────┐
│                                                                      │
│   Send to Judge LLM:                                                 │
│   ┌───────────────────────────────────────────────────────┐         │
│   │                                                       │         │
│   │   Question: "كيف أعتني بالطماطم؟"                     │         │
│   │                                                       │         │
│   │   Expected Answer: "الطماطم تحتاج 6-8 ساعات شمس..."   │         │
│   │                                                       │         │
│   │   Chatbot Response: "الطماطم تحب الظل..."            │         │
│   │                                                       │         │
│   │   Please evaluate:                                    │         │
│   │   - Accuracy (0-10)                                   │         │
│   │   - Completeness (0-10)                               │         │
│   │   - Hallucination detected? (yes/no)                  │         │
│   │                                                       │         │
│   └───────────────────────────────────────────────────────┘         │
│                           ↓                                          │
│                    [Judge LLM]                                       │
│                           ↓                                          │
│   ┌───────────────────────────────────────────────────────┐         │
│   │   {                                                   │         │
│   │     "accuracy_score": 2,                              │         │
│   │     "completeness_score": 3,                          │         │
│   │     "hallucination_detected": true,                   │         │
│   │     "hallucinated_facts": ["الطماطم تحب الظل"],       │         │
│   │     "explanation": "خطأ - الطماطم تحتاج شمس مباشرة"   │         │
│   │   }                                                   │         │
│   └───────────────────────────────────────────────────────┘         │
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘
```

### Code Example:

```python
async def llm_judge_evaluate(question: str, response: str, expected: str) -> dict:
    """Use LLM to evaluate response quality"""
    
    prompt = f"""
    قيّم إجابة الشات بوت:
    
    السؤال: {question}
    الإجابة المتوقعة: {expected}
    إجابة الشات بوت: {response}
    
    أجب بـ JSON:
    {{
        "accuracy_score": 0-10,
        "hallucination_detected": true/false,
        "explanation": "..."
    }}
    """
    
    result = await groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}]
    )
    
    return json.loads(result.choices[0].message.content)
```

---

## 📊 Combined Accuracy Score

### Best Practice: Combine multiple metrics

```
┌─────────────────────────────────────────────────────────────────────┐
│                                                                      │
│   OVERALL ACCURACY = Weighted Average                               │
│                                                                      │
│   ┌─────────────────────────────────────────────────────────────┐   │
│   │                                                             │   │
│   │   Factual Accuracy      × 0.40  (40% weight)                │   │
│   │   + Semantic Similarity × 0.30  (30% weight)                │   │
│   │   + Completeness        × 0.20  (20% weight)                │   │
│   │   + No Hallucination    × 0.10  (10% weight)                │   │
│   │   ─────────────────────────────────────────                 │   │
│   │   = OVERALL SCORE                                           │   │
│   │                                                             │   │
│   └─────────────────────────────────────────────────────────────┘   │
│                                                                      │
│   Example:                                                           │
│   Factual: 75% × 0.40 = 0.30                                        │
│   Semantic: 92% × 0.30 = 0.276                                      │
│   Complete: 80% × 0.20 = 0.16                                       │
│   No Halluc: 100% × 0.10 = 0.10                                     │
│   ──────────────────────────                                        │
│   OVERALL = 83.6%                                                   │
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 🎯 Accuracy Interpretation Guide

```
┌─────────────────────────────────────────────────────────────────────┐
│                                                                      │
│   90-100%  ✅ EXCELLENT (ممتاز)                                      │
│   • Ready for production                                             │
│   • جاهز للاستخدام                                                   │
│                                                                      │
│   70-89%   ✅ GOOD (جيد)                                             │
│   • Usable with minor improvements needed                           │
│   • قابل للاستخدام مع تحسينات بسيطة                                 │
│                                                                      │
│   50-69%   ⚠️ NEEDS IMPROVEMENT (يحتاج تحسين)                        │
│   • Expand knowledge base                                            │
│   • Improve prompts                                                  │
│   • وسّع قاعدة المعرفة وحسّن التعليمات                               │
│                                                                      │
│   0-49%    ❌ POOR (ضعيف)                                            │
│   • Major rework needed                                              │
│   • Check for hallucinations                                         │
│   • يحتاج إعادة بناء                                                 │
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 🔧 How to Improve Accuracy

| Problem | Solution |
|---------|----------|
| Low Factual Accuracy | Expand knowledge base with correct facts |
| Hallucinations | Add "say I don't know" instructions |
| Low Retrieval | Improve embeddings, add more documents |
| Missing Facts | Add web search for real-time info |

---

## 📁 Files in This Package

| File | Description |
|------|-------------|
| `evaluation_system.py` | Complete accuracy calculation classes |
| `test_accuracy.py` | Runnable test script |
| `README.md` | This documentation |

## 🚀 How to Run Tests

```bash
# Make sure chatbot is running
python main.py

# In another terminal, run tests
python test_accuracy.py http://localhost:8001
```
