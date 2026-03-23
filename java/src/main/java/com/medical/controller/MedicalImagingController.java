package com.medical.controller;

import com.medical.service.MedicalImagingService;
import lombok.RequiredArgsConstructor;
import org.springframework.http.*;
import org.springframework.web.bind.annotation.*;
import org.springframework.web.multipart.MultipartFile;

import java.util.Map;

/**
 * AI Medical Imaging — REST Controller
 * =====================================
 * Base URL: http://localhost:8080
 */
@RestController
@RequestMapping("/api")
@RequiredArgsConstructor
@CrossOrigin(origins = "*")
public class MedicalImagingController {

    private final MedicalImagingService service;

    // ── Health ──────────────────────────────────────────────────
    @GetMapping("/health")
    public Map<String, Object> health() {
        return Map.of(
                "status",  "ok",
                "service", "AI Medical Imaging Java Backend",
                "version", "1.0.0"
        );
    }

    // ── Predict from multipart file ─────────────────────────────
    @PostMapping(value = "/predict", consumes = MediaType.MULTIPART_FORM_DATA_VALUE)
    public ResponseEntity<Map<String, Object>> predict(
            @RequestPart("file")  MultipartFile file,
            @RequestParam(defaultValue = "resnet") String model,
            @RequestParam(defaultValue = "cpu")    String device
    ) {
        try {
            Map<String, Object> result = service.predict(file, model, device);
            return ResponseEntity.ok(result);
        } catch (Exception e) {
            return ResponseEntity.status(HttpStatus.INTERNAL_SERVER_ERROR)
                    .body(Map.of("error", e.getMessage()));
        }
    }

    // ── Prediction history ──────────────────────────────────────
    @GetMapping("/history")
    public Map<String, Object> history(
            @RequestParam(defaultValue = "0")  int page,
            @RequestParam(defaultValue = "20") int size
    ) {
        return service.getHistory(page, size);
    }

    // ── Statistics ──────────────────────────────────────────────
    @GetMapping("/stats")
    public Map<String, Object> stats() {
        return service.getStats();
    }
}
