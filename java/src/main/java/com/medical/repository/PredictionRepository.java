package com.medical.repository;

import com.medical.model.Prediction;
import org.springframework.data.domain.Page;
import org.springframework.data.domain.Pageable;
import org.springframework.data.jpa.repository.JpaRepository;
import org.springframework.data.jpa.repository.Query;
import org.springframework.stereotype.Repository;

import java.time.LocalDateTime;
import java.util.List;
import java.util.Map;

@Repository
public interface PredictionRepository extends JpaRepository<Prediction, Long> {

    Page<Prediction> findAllByOrderByCreatedAtDesc(Pageable pageable);

    List<Prediction> findByRiskLevel(String riskLevel);

    List<Prediction> findByCreatedAtBetween(LocalDateTime from, LocalDateTime to);

    @Query("SELECT p.riskLevel as riskLevel, COUNT(p) as count FROM Prediction p GROUP BY p.riskLevel")
    List<Map<String, Object>> countByRiskLevel();

    @Query("SELECT AVG(p.inferenceMs) FROM Prediction p WHERE p.device = :device")
    Double avgInferenceMsByDevice(String device);

    long countByCreatedAtAfter(LocalDateTime since);
}
