package com.medical.service;

import com.medical.model.Prediction;
import com.medical.repository.PredictionRepository;
import lombok.RequiredArgsConstructor;
import lombok.extern.slf4j.Slf4j;
import org.springframework.data.domain.Page;
import org.springframework.data.domain.PageRequest;
import org.springframework.data.domain.Sort;
import org.springframework.scheduling.annotation.Async;
import org.springframework.stereotype.Service;
import org.springframework.web.multipart.MultipartFile;

import java.io.*;
import java.net.*;
import java.net.http.*;
import java.nio.charset.StandardCharsets;
import java.time.LocalDateTime;
import java.util.*;
import java.util.concurrent.*;

@Service
@RequiredArgsConstructor
@Slf4j
public class MedicalImagingService {

    private final PredictionRepository predictionRepository;
    private static final String PYTHON_API = System.getenv()
            .getOrDefault("PYTHON_API_URL", "http://localhost:8000");

    // ── Predict from uploaded file ──────────────────────────────
    public Map<String, Object> predict(MultipartFile file, String modelName, String device)
            throws Exception {

        log.info("Running inference on file={} model={} device={}",
                file.getOriginalFilename(), modelName, device);

        // Convert to base64
        byte[] bytes  = file.getBytes();
        String b64    = Base64.getEncoder().encodeToString(bytes);
        String mime   = Objects.requireNonNullElse(file.getContentType(), "image/jpeg");
        String dataUri = "data:" + mime + ";base64," + b64;

        // Call Python API
        String body = """
            {"image_base64": "%s", "model_name": "%s", "device": "%s"}
            """.formatted(dataUri, modelName, device);

        Map<String, Object> result = callPythonApi("/predict/base64", body);

        // Persist
        Prediction pred = Prediction.builder()
                .filename(Objects.requireNonNullElse(file.getOriginalFilename(), "upload"))
                .predictedLabel(String.valueOf(result.getOrDefault("predicted_label", "unknown")))
                .predictedClass(toInt(result.getOrDefault("predicted_class", 0)))
                .confidence(toDouble(result.getOrDefault("confidence", 0.0)))
                .riskLevel(String.valueOf(result.getOrDefault("risk_level", "unknown")))
                .probabilities(String.valueOf(result.getOrDefault("probabilities", "[]")))
                .inferenceMs(toDouble(result.getOrDefault("inference_time_ms", 0.0)))
                .device(String.valueOf(result.getOrDefault("device", device)))
                .modelName(modelName)
                .build();

        predictionRepository.save(pred);
        result.put("_db_id", pred.getId());
        return result;
    }

    // ── Prediction history ──────────────────────────────────────
    public Map<String, Object> getHistory(int page, int size) {
        Page<Prediction> pageResult = predictionRepository.findAllByOrderByCreatedAtDesc(
                PageRequest.of(page, size, Sort.by("createdAt").descending())
        );
        return Map.of(
                "total",   pageResult.getTotalElements(),
                "pages",   pageResult.getTotalPages(),
                "page",    page,
                "size",    size,
                "items",   pageResult.getContent()
        );
    }

    // ── Statistics ──────────────────────────────────────────────
    public Map<String, Object> getStats() {
        long total   = predictionRepository.count();
        long today   = predictionRepository.countByCreatedAtAfter(LocalDateTime.now().withHour(0));
        Double cpuMs = predictionRepository.avgInferenceMsByDevice("cpu");
        Double gpuMs = predictionRepository.avgInferenceMsByDevice("cuda");

        return Map.of(
                "total_predictions", total,
                "today_predictions", today,
                "avg_cpu_ms",        cpuMs == null ? 0.0 : cpuMs,
                "avg_gpu_ms",        gpuMs == null ? 0.0 : gpuMs,
                "risk_breakdown",    predictionRepository.countByRiskLevel()
        );
    }

    // ── Call Python FastAPI ─────────────────────────────────────
    @SuppressWarnings("unchecked")
    private Map<String, Object> callPythonApi(String endpoint, String jsonBody)
            throws Exception {
        HttpClient client = HttpClient.newBuilder()
                .connectTimeout(java.time.Duration.ofSeconds(10))
                .build();

        HttpRequest req = HttpRequest.newBuilder()
                .uri(URI.create(PYTHON_API + endpoint))
                .header("Content-Type", "application/json")
                .POST(HttpRequest.BodyPublishers.ofString(jsonBody))
                .timeout(java.time.Duration.ofSeconds(60))
                .build();

        HttpResponse<String> resp = client.send(req, HttpResponse.BodyHandlers.ofString());

        if (resp.statusCode() != 200) {
            throw new RuntimeException("Python API error " + resp.statusCode() + ": " + resp.body());
        }

        // Basic JSON parse (without external JSON library)
        return parseJsonMap(resp.body());
    }

    // Very lightweight JSON → Map parser (avoids extra deps)
    @SuppressWarnings("unchecked")
    private Map<String, Object> parseJsonMap(String json) {
        try {
            // Use javax.json if available, else return raw
            Map<String, Object> map = new LinkedHashMap<>();
            // Simple extraction of key numeric/string values
            extractField(json, "predicted_label", map);
            extractField(json, "confidence",       map);
            extractField(json, "risk_level",       map);
            extractField(json, "inference_time_ms",map);
            extractField(json, "device",           map);
            extractField(json, "predicted_class",  map);
            map.put("_raw", json);
            return map;
        } catch (Exception e) {
            return Map.of("_raw", json);
        }
    }

    private void extractField(String json, String key, Map<String, Object> out) {
        String pattern = "\"" + key + "\"";
        int idx = json.indexOf(pattern);
        if (idx < 0) return;
        int colon = json.indexOf(':', idx + pattern.length());
        if (colon < 0) return;
        int start = colon + 1;
        while (start < json.length() && Character.isWhitespace(json.charAt(start))) start++;
        if (start >= json.length()) return;
        if (json.charAt(start) == '"') {
            int end = json.indexOf('"', start + 1);
            if (end > start) out.put(key, json.substring(start + 1, end));
        } else {
            int end = start;
            while (end < json.length() && json.charAt(end) != ',' && json.charAt(end) != '}') end++;
            try {
                out.put(key, Double.parseDouble(json.substring(start, end).trim()));
            } catch (NumberFormatException ignored) {}
        }
    }

    private static double toDouble(Object o) {
        if (o instanceof Number n) return n.doubleValue();
        try { return Double.parseDouble(String.valueOf(o)); } catch (Exception e) { return 0.0; }
    }

    private static int toInt(Object o) {
        if (o instanceof Number n) return n.intValue();
        try { return Integer.parseInt(String.valueOf(o)); } catch (Exception e) { return 0; }
    }
}
