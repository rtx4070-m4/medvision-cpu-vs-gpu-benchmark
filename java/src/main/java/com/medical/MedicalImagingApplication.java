package com.medical;

import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;
import org.springframework.scheduling.annotation.EnableAsync;

/**
 * AI Medical Imaging — Spring Boot Backend
 * =========================================
 * Run: mvn spring-boot:run
 * Build JAR: mvn package -DskipTests
 *            java -jar target/ai-medical-imaging-1.0.0.jar
 */
@SpringBootApplication
@EnableAsync
public class MedicalImagingApplication {
    public static void main(String[] args) {
        SpringApplication.run(MedicalImagingApplication.class, args);
    }
}
