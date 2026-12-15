# 🌱 Smart Agriculture Chatbot
# مساعد الزراعة الذكية

<div dir="rtl">

مساعد زراعي ذكي باللغة العربية يساعد المزارعين ومحبي النباتات في رعاية نباتاتهم.

</div>

## ✨ Features | الميزات

| Feature | الميزة | Description |
|---------|--------|-------------|
| 🌿 Plant ID | التعرف على النباتات | Identify plants from images |
| 🔬 Disease Detection | كشف الأمراض | Detect plant diseases from leaf images |
| ☠️ Toxicity Check | فحص السمية | Check if plants are toxic |
| 📊 Health Analysis | تحليل الصحة | Analyze plant health from sensor data |
| 💬 Arabic Chat | محادثة عربية | Natural Arabic conversation |
| 📚 Knowledge Base | قاعدة المعرفة | RAG-powered plant information |

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                      Flutter App                             │
└─────────────────────┬───────────────────────────────────────┘
                      │ HTTP/WebSocket
┌─────────────────────▼───────────────────────────────────────┐
│                   Chatbot API (FastAPI)                      │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────┐  │
│  │ Orchestrator│──│   RAG       │──│  Session Manager    │  │
│  └──────┬──────┘  └──────┬──────┘  └─────────────────────┘  │
│         │                │                                   │
│  ┌──────▼──────┐  ┌──────▼──────┐                           │
│  │ Tool Manager│  │  ChromaDB   │                           │
│  └──────┬──────┘  └─────────────┘                           │
└─────────┼───────────────────────────────────────────────────┘
          │
┌─────────▼───────────────────────────────────────────────────┐
│              Your Existing Backend (AI Cores)                │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────────┐    │
│  │ Plant ID │ │ Disease  │ │  Toxic   │ │Life Analyzer │    │
│  └──────────┘ └──────────┘ └──────────┘ └──────────────┘    │
└─────────────────────────────────────────────────────────────┘
          │
┌─────────▼───────────────────────────────────────────────────┐
│                    Groq API (Free LLM)                       │
│                   Llama 3.3 70B Versatile                    │
└─────────────────────────────────────────────────────────────┘
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
cd smart_agriculture_chatbot
pip install -r requirements.txt
```

### 2. Configure Environment

```bash
# Copy example env file
cp .env.example .env

# Edit .env and add your Groq API key
# Get free key from: https://console.groq.com/keys
nano .env
```

### 3. Load Knowledge Base

```bash
python scripts/load_knowledge_base.py
```

### 4. Run the Server

```bash
# Development mode
uvicorn main:app --reload --host 0.0.0.0 --port 8001

# Or using Python directly
python main.py
```

### 5. Test the API

Open http://localhost:8001/docs for Swagger UI

Or test with curl:
```bash
curl -X POST http://localhost:8001/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "كيف أعتني بنبات الطماطم؟"}'
```

## 📁 Project Structure

```
smart_agriculture_chatbot/
├── main.py                 # Application entry point
├── requirements.txt        # Python dependencies
├── .env.example           # Environment template
├── src/
│   ├── core/              # Configuration & logging
│   ├── ai_tools/          # AI tool wrappers
│   │   ├── base_tool.py   # Base tool class
│   │   ├── plant_identifier.py
│   │   ├── disease_detector.py
│   │   ├── toxic_detector.py
│   │   ├── life_analyzer.py
│   │   └── tool_manager.py
│   ├── rag/               # RAG system
│   │   ├── embeddings.py  # Text embeddings
│   │   ├── knowledge_base.py  # ChromaDB
│   │   └── retriever.py   # Search interface
│   ├── agent/             # intent routing + RAG answers
│   │   ├── orchestrator.py  # Main logic
│   │   └── prompts.py     # Arabic prompts
│   ├── conversation/      # Session management
│   └── api/               # FastAPI routes
├── data/
│   └── knowledge_base/    # Plant knowledge JSON files
│       ├── plants/
│       ├── diseases/
│       ├── care_guides/
│       └── toxicity/
├── scripts/
│   ├── load_knowledge_base.py
│   └── test_chat.py
└── tests/
```

## 🔧 Configuration

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `GROQ_API_KEY` | Groq API key (required) | - |
| `LLM_MODEL` | LLM model name | `llama-3.3-70b-versatile` |
| `EMBEDDING_MODEL` | Embedding model | `intfloat/multilingual-e5-base` |
| `EMBEDDING_DEVICE` | `cuda` or `cpu` | `cuda` |
| `AI_TOOLS_BASE_URL` | Your backend URL | `http://localhost:8000` |

### Backend API Endpoints

Configure these to match your existing backend:

```env
AI_TOOLS_BASE_URL=http://localhost:8000
PLANT_ID_ENDPOINT=/api/v1/plant/identify
DISEASE_DETECT_ENDPOINT=/api/v1/plant/disease
TOXIC_DETECT_ENDPOINT=/api/v1/plant/toxic
LIFE_ANALYZER_ENDPOINT=/api/v1/plant/analyze
```

## 📡 API Endpoints

### Chat

```http
POST /api/v1/chat
```

Request:
```json
{
  "message": "ما اسم هذا النبات؟",
  "image": "<base64_image>",
  "sensor_data": {
    "temperature": 25.5,
    "humidity": 65,
    "soil_moisture": 45
  },
  "session_id": "optional-session-id"
}
```

Response:
```json
{
  "content": "هذا نبات الطماطم! ...",
  "session_id": "abc123",
  "tool_results": [...],
  "knowledge_chunks": [...],
  "intent": "plant_identification"
}
```

### Direct Tool Execution

```http
POST /api/v1/tools/execute
```

### Knowledge Search

```http
POST /api/v1/knowledge/search
```

## 🔌 Flutter Integration

```dart
class ChatbotService {
  final String baseUrl = 'http://your-server:8001/api/v1';
  String? sessionId;
  
  Future<ChatResponse> sendMessage(String message, {String? imageBase64}) async {
    final response = await http.post(
      Uri.parse('$baseUrl/chat'),
      headers: {'Content-Type': 'application/json'},
      body: jsonEncode({
        'message': message,
        'session_id': sessionId,
        'image': imageBase64,
      }),
    );
    
    final data = jsonDecode(response.body);
    sessionId = data['session_id'];
    return ChatResponse.fromJson(data);
  }
}
```

## 📚 Adding Knowledge

### JSON Format for Plants

```json
{
  "name_ar": "طماطم",
  "name_en": "Tomato",
  "scientific_name": "Solanum lycopersicum",
  "description_ar": "وصف النبات...",
  "optimal_conditions": {
    "temperature_min": 18,
    "temperature_max": 29,
    "humidity_min": 50,
    "humidity_max": 70,
    "soil_moisture_min": 40,
    "soil_moisture_max": 60
  },
  "watering_ar": "تعليمات الري...",
  "fertilizer_ar": "تعليمات التسميد...",
  "common_diseases_ar": ["البياض الدقيقي", "..."]
}
```

### Reload Knowledge Base

```bash
python scripts/load_knowledge_base.py
```

## 🧪 Testing

```bash
# Interactive test
python scripts/test_chat.py

# Run pytest
pytest tests/
```

## 📊 Hardware Requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| GPU | GTX 1650 (4GB) | RTX 4050 (6GB) |
| RAM | 8GB | 16GB |
| Storage | 2GB | 5GB |

The system is optimized for **GTX 1650** with:
- Local embeddings (~400MB VRAM)
- Cloud LLM (Groq - no local GPU needed)
- Your existing AI models

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Add your changes
4. Submit a pull request

## 📄 License

MIT License

---

<div dir="rtl">

## 🙏 شكر خاص

تم تطوير هذا النظام كمشروع تخرج في جامعة العربية الدولية - كلية هندسة المعلوماتية

</div>
