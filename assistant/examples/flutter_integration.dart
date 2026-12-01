/// Smart Agriculture Chatbot - Flutter Integration Example
/// مثال التكامل مع تطبيق Flutter
///
/// Add this to your Flutter project to integrate the chatbot.
/// أضف هذا لمشروع Flutter للتكامل مع الروبوت.

import 'dart:convert';
import 'dart:io';
import 'package:http/http.dart' as http;

// =============================================================================
// Models
// =============================================================================

class SensorData {
  final double? temperature;
  final double? humidity;
  final double? soilMoisture;
  final double? light;
  final double? ph;

  SensorData({
    this.temperature,
    this.humidity,
    this.soilMoisture,
    this.light,
    this.ph,
  });

  Map<String, dynamic> toJson() {
    final map = <String, dynamic>{};
    if (temperature != null) map['temperature'] = temperature;
    if (humidity != null) map['humidity'] = humidity;
    if (soilMoisture != null) map['soil_moisture'] = soilMoisture;
    if (light != null) map['light'] = light;
    if (ph != null) map['ph'] = ph;
    return map;
  }
}

class ToolResult {
  final String status;
  final String toolName;
  final String toolNameAr;
  final String messageAr;
  final Map<String, dynamic>? data;
  final double? confidence;
  final String? error;

  ToolResult({
    required this.status,
    required this.toolName,
    required this.toolNameAr,
    required this.messageAr,
    this.data,
    this.confidence,
    this.error,
  });

  factory ToolResult.fromJson(Map<String, dynamic> json) {
    return ToolResult(
      status: json['status'],
      toolName: json['tool_name'],
      toolNameAr: json['tool_name_ar'],
      messageAr: json['message_ar'],
      data: json['data'],
      confidence: json['confidence']?.toDouble(),
      error: json['error'],
    );
  }

  bool get isSuccess => status == 'success';
}

class ChatResponse {
  final String content;
  final String sessionId;
  final List<ToolResult>? toolResults;
  final String? intent;
  final double confidence;
  final DateTime timestamp;

  ChatResponse({
    required this.content,
    required this.sessionId,
    this.toolResults,
    this.intent,
    required this.confidence,
    required this.timestamp,
  });

  factory ChatResponse.fromJson(Map<String, dynamic> json) {
    return ChatResponse(
      content: json['content'],
      sessionId: json['session_id'],
      toolResults: json['tool_results'] != null
          ? (json['tool_results'] as List)
              .map((e) => ToolResult.fromJson(e))
              .toList()
          : null,
      intent: json['intent'],
      confidence: (json['confidence'] ?? 1.0).toDouble(),
      timestamp: DateTime.parse(json['timestamp'] ?? DateTime.now().toIso8601String()),
    );
  }

  /// Get plant name if identified
  String? get identifiedPlant {
    final plantResult = toolResults?.firstWhere(
      (r) => r.toolName == 'plant_identifier' && r.isSuccess,
      orElse: () => ToolResult(
        status: '',
        toolName: '',
        toolNameAr: '',
        messageAr: '',
      ),
    );
    return plantResult?.data?['plant_name_ar'];
  }

  /// Get disease name if detected
  String? get detectedDisease {
    final diseaseResult = toolResults?.firstWhere(
      (r) => r.toolName == 'disease_detector' && r.isSuccess,
      orElse: () => ToolResult(
        status: '',
        toolName: '',
        toolNameAr: '',
        messageAr: '',
      ),
    );
    if (diseaseResult?.data?['is_healthy'] == true) {
      return null;
    }
    return diseaseResult?.data?['disease_name_ar'];
  }

  /// Check if plant is healthy
  bool get isPlantHealthy {
    final diseaseResult = toolResults?.firstWhere(
      (r) => r.toolName == 'disease_detector' && r.isSuccess,
      orElse: () => ToolResult(
        status: '',
        toolName: '',
        toolNameAr: '',
        messageAr: '',
      ),
    );
    return diseaseResult?.data?['is_healthy'] ?? false;
  }
}

// =============================================================================
// Service
// =============================================================================

class ChatbotService {
  final String baseUrl;
  String? _sessionId;
  
  ChatbotService({required this.baseUrl});
  
  /// Current session ID
  String? get sessionId => _sessionId;
  
  /// Send a text message
  Future<ChatResponse> sendMessage(
    String message, {
    String? imageBase64,
    SensorData? sensorData,
    String? userRole,
    String? plantName,
  }) async {
    final body = <String, dynamic>{
      'message': message,
    };
    
    if (_sessionId != null) {
      body['session_id'] = _sessionId;
    }
    if (imageBase64 != null) {
      body['image'] = imageBase64;
    }
    if (sensorData != null) {
      body['sensor_data'] = sensorData.toJson();
    }
    if (userRole != null) {
      body['user_role'] = userRole;
    }
    if (plantName != null) {
      body['plant_name'] = plantName;
    }
    
    final response = await http.post(
      Uri.parse('$baseUrl/api/v1/chat'),
      headers: {'Content-Type': 'application/json'},
      body: jsonEncode(body),
    );
    
    if (response.statusCode != 200) {
      throw ChatbotException(
        'API Error: ${response.statusCode}',
        'حدث خطأ في الاتصال بالخدمة',
      );
    }
    
    final data = jsonDecode(response.body);
    final chatResponse = ChatResponse.fromJson(data);
    
    // Save session ID for future messages
    _sessionId = chatResponse.sessionId;
    
    return chatResponse;
  }
  
  /// Send a message with an image file
  Future<ChatResponse> sendMessageWithImage(
    String message,
    File imageFile, {
    SensorData? sensorData,
  }) async {
    final bytes = await imageFile.readAsBytes();
    final base64Image = base64Encode(bytes);
    
    return sendMessage(
      message,
      imageBase64: base64Image,
      sensorData: sensorData,
    );
  }
  
  /// Identify a plant from image
  Future<ChatResponse> identifyPlant(File imageFile) async {
    return sendMessageWithImage(
      'ما اسم هذا النبات؟',
      imageFile,
    );
  }
  
  /// Check plant disease from image
  Future<ChatResponse> checkDisease(File imageFile, {String? plantName}) async {
    final message = plantName != null
        ? 'هل يوجد مرض في نبات $plantName؟'
        : 'هل يوجد مرض في هذا النبات؟';
    
    return sendMessageWithImage(message, imageFile);
  }
  
  /// Check plant toxicity
  Future<ChatResponse> checkToxicity(File imageFile) async {
    return sendMessageWithImage(
      'هل هذا النبات سام؟',
      imageFile,
    );
  }
  
  /// Analyze plant health from sensors
  Future<ChatResponse> analyzeHealth(
    SensorData sensorData, {
    String? plantName,
  }) async {
    final message = plantName != null
        ? 'كيف حال نبات $plantName بناءً على هذه القراءات؟'
        : 'كيف حال النبات بناءً على هذه القراءات؟';
    
    return sendMessage(
      message,
      sensorData: sensorData,
      plantName: plantName,
    );
  }
  
  /// Execute a specific tool directly
  Future<ToolResult> executeTool(
    String toolName, {
    String? imageBase64,
    SensorData? sensorData,
    String? plantName,
  }) async {
    final body = <String, dynamic>{
      'tool_name': toolName,
    };
    
    if (imageBase64 != null) body['image'] = imageBase64;
    if (sensorData != null) body['sensor_data'] = sensorData.toJson();
    if (plantName != null) body['plant_name'] = plantName;
    
    final response = await http.post(
      Uri.parse('$baseUrl/api/v1/tools/execute'),
      headers: {'Content-Type': 'application/json'},
      body: jsonEncode(body),
    );
    
    if (response.statusCode != 200) {
      throw ChatbotException(
        'Tool execution failed',
        'حدث خطأ في تنفيذ الأداة',
      );
    }
    
    final data = jsonDecode(response.body);
    return ToolResult.fromJson(data['result']);
  }
  
  /// Search knowledge base
  Future<List<Map<String, dynamic>>> searchKnowledge(
    String query, {
    String? category,
    int topK = 5,
  }) async {
    final body = <String, dynamic>{
      'query': query,
      'top_k': topK,
    };
    
    if (category != null) body['category'] = category;
    
    final response = await http.post(
      Uri.parse('$baseUrl/api/v1/knowledge/search'),
      headers: {'Content-Type': 'application/json'},
      body: jsonEncode(body),
    );
    
    if (response.statusCode != 200) {
      throw ChatbotException(
        'Search failed',
        'حدث خطأ في البحث',
      );
    }
    
    final data = jsonDecode(response.body);
    return List<Map<String, dynamic>>.from(data['results']);
  }
  
  /// Clear current session
  Future<void> clearSession() async {
    if (_sessionId != null) {
      await http.delete(
        Uri.parse('$baseUrl/api/v1/sessions/$_sessionId'),
      );
      _sessionId = null;
    }
  }
  
  /// Check API health
  Future<bool> checkHealth() async {
    try {
      final response = await http.get(
        Uri.parse('$baseUrl/api/v1/health'),
      );
      return response.statusCode == 200;
    } catch (e) {
      return false;
    }
  }
}

class ChatbotException implements Exception {
  final String message;
  final String messageAr;
  
  ChatbotException(this.message, this.messageAr);
  
  @override
  String toString() => messageAr;
}

// =============================================================================
// Usage Example
// =============================================================================

/*

// Initialize the service
final chatbot = ChatbotService(baseUrl: 'http://your-server:8001');

// Send a text message
final response = await chatbot.sendMessage('كيف أعتني بنبات الطماطم؟');
print(response.content);

// Identify a plant from camera
final imageFile = await pickImage(); // Your image picker
final plantResponse = await chatbot.identifyPlant(imageFile);
print('Plant: ${plantResponse.identifiedPlant}');
print('Response: ${plantResponse.content}');

// Check for diseases
final diseaseResponse = await chatbot.checkDisease(imageFile);
if (diseaseResponse.isPlantHealthy) {
  print('النبات سليم!');
} else {
  print('تم اكتشاف: ${diseaseResponse.detectedDisease}');
}

// Analyze sensor data
final sensors = SensorData(
  temperature: 25.5,
  humidity: 65,
  soilMoisture: 45,
);
final healthResponse = await chatbot.analyzeHealth(sensors, plantName: 'طماطم');
print(healthResponse.content);

// Clear session when done
await chatbot.clearSession();

*/
