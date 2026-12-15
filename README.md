# Growtica — AI for smart agriculture

**Case study** · university graduation project · Oct 2025 – Jan 2026 · graded **96/100**, among the best projects of
the year · team project — I led all the AI components

Growtica helps home growers and farmers look after their plants in Arabic: photograph a plant to find out **what it
is, whether it is sick, and whether it is dangerous**, read what its sensors say, and ask an assistant that answers
from a curated agricultural knowledge base.

---

## The AI components

| Component | What it does | Result (project report) |
|---|---|---|
| **Plant-disease detection** | identifies the disease from a leaf photo across 38 classes; EfficientNet-B4 with a CLIP zero-shot filter that rejects photos that are not plants; experiments in PyTorch and TensorFlow | **92.54%** accuracy on real-world photos, **+35%** over the baseline; trained on **125K+** images |
| **Toxic-plant classifier** | a two-stage model: a plant-type network, then a toxicity decision on top of its outputs | **87.53%** accuracy, **94.41%** AUC, with **85% fewer parameters** than the full model |
| **Arabic plant-care assistant** | routes each question to the right tool (keyword-based intent rules) and answers from a knowledge base with retrieval-augmented generation | **75%** factual accuracy over **500+** knowledge documents |
| **Plant-life analysis** | turns sensor readings (temperature, humidity, soil moisture, light, pH) into care advice | rule-based thresholds |

## How it works

```mermaid
flowchart LR
  APP[Mobile app] --> API[Assistant API<br/>FastAPI]
  API --> AG[Router<br/>keyword intent → tool]
  AG --> T1[Plant identification]
  AG --> T2[Disease detection<br/>EfficientNet-B4 + CLIP filter]
  AG --> T3[Toxic-plant classifier<br/>two-stage]
  AG --> T4[Plant-life analysis<br/>sensor thresholds]
  AG --> RAG[Retrieval<br/>multilingual-e5 + ChromaDB]
  RAG --> LLM[Llama 3.3 70B<br/>Arabic answer]
  T1 & T2 & T3 & T4 --> LLM
  LLM --> API
```

### The toxic-plant classifier (code in this repository)
1. A plant-type network (EfficientNetV2 backbone, 300 × 300 input) outputs class probabilities for 10 species and a
   256-dimensional embedding of the photo.
2. A logistic-regression head reads those 266 numbers and decides **toxic / not toxic**, with a tuned decision
   threshold (0.49).

Splitting "what plant is it" from "is it dangerous" keeps the toxicity decision small, fast and easy to recalibrate:
the threshold can move towards caution without retraining the vision model.

### The assistant (code in this repository)
- **FastAPI** service with sessions and conversation history.
- **Tool routing:** keyword rules detect the user's intent and call the right tool — identification, disease, toxicity, sensor analysis —
  then lets the language model explain the result in Arabic.
- **RAG:** knowledge documents (plants, care guides, diseases, toxicity) are chunked (500 characters, 100 overlap),
  embedded with `intfloat/multilingual-e5-base` and stored in ChromaDB; the top 5 chunks above a relevance score of
  0.5 are given to **Llama 3.3 70B** (served through the Groq API), which answers in Arabic.
- A web chat page and a Dart client example for the mobile app.

## Repository

| Folder | What |
|---|---|
| [`assistant/`](assistant) | the Arabic plant-care assistant (FastAPI, tool routing, RAG), with an accuracy evaluation system in [`assistant/evaluation/`](assistant/evaluation). Copy `.env.example` to `.env` and add a Groq API key. With `MOCK_AI_TOOLS=true` the image tools return sample answers, so the assistant runs without the vision services. |
| [`plant-disease-detection/`](plant-disease-detection) | the disease model: four training experiments (baseline → merged real-world data → PlantDoc fine-tune → robustness), each with its notebooks and results, plus the deployment notebook (CLIP gate + EfficientNet-B4). |
| [`toxic-plant-classifier/`](toxic-plant-classifier) | inference notebook, class list, toxicity head and threshold, and [`experiments/`](toxic-plant-classifier/experiments): the six experiments that led to the final two-stage model. The plant-type model (`toxic-plant-type-model.keras`, 149 MB) is attached to the repository's **Releases**. |

Datasets and trained weights are not stored in git; each folder's README links the public datasets.

```bash
cd assistant
pip install -r requirements.txt
cp .env.example .env          # add GROQ_API_KEY
python scripts/load_knowledge_base.py
python main.py                # http://localhost:8001
```

---

Hamza Alaedi · [LinkedIn](https://www.linkedin.com/in/hamza-alaedi) · [GitHub](https://github.com/hamza-alaedi)
