package com.medical.model;

import jakarta.persistence.*;
import jakarta.validation.constraints.*;
import lombok.*;
import java.time.LocalDateTime;

// ── Prediction Entity ────────────────────────────────────────────
@Entity
@Table(name = "predictions")
@Data
@NoArgsConstructor
@AllArgsConstructor
@Builder
public class Prediction {

    @Id
    @GeneratedValue(strategy = GenerationType.IDENTITY)
    private Long id;

    @Column(nullable = false)
    private String filename;

    @Column(name = "predicted_label", nullable = false)
    private String predictedLabel;

    @Column(name = "predicted_class", nullable = false)
    private Integer predictedClass;

    @Column(nullable = false)
    @DecimalMin("0.0") @DecimalMax("1.0")
    private Double confidence;

    @Column(name = "risk_level", nullable = false)
    private String riskLevel;

    @Column(columnDefinition = "TEXT")
    private String probabilities;

    @Column(name = "inference_ms")
    private Double inferenceMs;

    @Column(name = "memory_mb")
    private Double memoryMb;

    @Column(nullable = false)
    @Builder.Default
    private String device = "cpu";

    @Column(name = "model_name")
    @Builder.Default
    private String modelName = "resnet";

    @Column(name = "created_at", nullable = false)
    @Builder.Default
    private LocalDateTime createdAt = LocalDateTime.now();
}

// ── BenchmarkRun Entity ──────────────────────────────────────────
@Entity
@Table(name = "benchmark_runs")
@Data
@NoArgsConstructor
@AllArgsConstructor
@Builder
class BenchmarkRun {

    @Id
    @GeneratedValue(strategy = GenerationType.IDENTITY)
    private Long id;

    @Column(nullable = false, unique = true)
    private String runUuid;

    @Column(name = "model_name")
    @Builder.Default
    private String modelName = "resnet";

    @Column(columnDefinition = "TEXT")
    private String batchSizes;

    @Column(nullable = false)
    @Builder.Default
    private String status = "running";

    @Column(name = "started_at")
    @Builder.Default
    private LocalDateTime startedAt = LocalDateTime.now();

    @Column(name = "completed_at")
    private LocalDateTime completedAt;

    @Column(name = "error_message")
    private String errorMessage;
}
