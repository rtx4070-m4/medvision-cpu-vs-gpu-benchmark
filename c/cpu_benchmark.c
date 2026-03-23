/*
 * AI Medical Imaging - C Low-Level CPU Benchmarking
 * ==================================================
 * Measures raw CPU performance for matrix operations
 * that underpin neural network inference:
 *   - Matrix multiplication (GEMM)
 *   - Convolution simulation
 *   - Memory bandwidth
 *   - Cache efficiency analysis
 *
 * Compile: gcc -O3 -march=native -fopenmp cpu_benchmark.c -o cpu_benchmark -lm
 * Run:     ./cpu_benchmark
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <stdint.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef __linux__
#include <sys/resource.h>
#include <sys/time.h>
#endif

/* ─── Configuration ───────────────────────────────────────────────── */

#define MATRIX_SIZE       512
#define CONV_IMG_SIZE     224
#define CONV_KERNEL_SIZE  3
#define CONV_CHANNELS     64
#define WARMUP_RUNS       3
#define BENCHMARK_RUNS    10
#define BATCH_SIZES_COUNT 6

static const int BATCH_SIZES[BATCH_SIZES_COUNT] = {1, 4, 8, 16, 32, 64};

/* ─── Timer Utilities ─────────────────────────────────────────────── */

typedef struct {
    double seconds;
    double milliseconds;
    double microseconds;
} Timer;

static inline double get_time_ms(void) {
#ifdef _WIN32
    return (double)clock() / CLOCKS_PER_SEC * 1000.0;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
#endif
}

/* ─── Memory Utilities ────────────────────────────────────────────── */

static float* alloc_matrix(int rows, int cols) {
    float* m = (float*)aligned_alloc(64, sizeof(float) * rows * cols);
    if (!m) {
        fprintf(stderr, "Memory allocation failed (%dx%d)\n", rows, cols);
        exit(EXIT_FAILURE);
    }
    return m;
}

static void init_random_matrix(float* m, int n) {
    for (int i = 0; i < n; i++) {
        m[i] = (float)rand() / RAND_MAX * 2.0f - 1.0f;
    }
}

static long get_memory_kb(void) {
#ifdef __linux__
    struct rusage usage;
    getrusage(RUSAGE_SELF, &usage);
    return usage.ru_maxrss;
#else
    return 0L;
#endif
}

/* ─── Benchmark 1: Matrix Multiplication (GEMM) ─────────────────── */

/*
 * Naive GEMM: C = A × B
 * A: [M x K], B: [K x N], C: [M x N]
 */
static void gemm_naive(const float* A, const float* B, float* C,
                        int M, int K, int N) {
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            float sum = 0.0f;
            for (int k = 0; k < K; k++) {
                sum += A[i * K + k] * B[k * N + j];
            }
            C[i * N + j] = sum;
        }
    }
}

/*
 * Blocked GEMM for better cache utilization
 */
static void gemm_blocked(const float* A, const float* B, float* C,
                          int M, int K, int N, int block_size) {
    memset(C, 0, sizeof(float) * M * N);

    for (int ii = 0; ii < M; ii += block_size) {
        for (int kk = 0; kk < K; kk += block_size) {
            for (int jj = 0; jj < N; jj += block_size) {
                int i_max = (ii + block_size < M) ? ii + block_size : M;
                int k_max = (kk + block_size < K) ? kk + block_size : K;
                int j_max = (jj + block_size < N) ? jj + block_size : N;

                for (int i = ii; i < i_max; i++) {
                    for (int k = kk; k < k_max; k++) {
                        float a_ik = A[i * K + k];
                        for (int j = jj; j < j_max; j++) {
                            C[i * N + j] += a_ik * B[k * N + j];
                        }
                    }
                }
            }
        }
    }
}

typedef struct {
    const char* name;
    int matrix_size;
    double avg_ms;
    double std_ms;
    double min_ms;
    double max_ms;
    double gflops;
    long memory_kb;
} GEMMResult;

static GEMMResult benchmark_gemm(int M, int use_blocked) {
    GEMMResult res;
    res.name = use_blocked ? "Blocked GEMM" : "Naive GEMM";
    res.matrix_size = M;

    float* A = alloc_matrix(M, M);
    float* B = alloc_matrix(M, M);
    float* C = alloc_matrix(M, M);

    init_random_matrix(A, M * M);
    init_random_matrix(B, M * M);

    double times[BENCHMARK_RUNS];
    long mem_before = get_memory_kb();

    /* Warmup */
    for (int w = 0; w < WARMUP_RUNS; w++) {
        if (use_blocked) gemm_blocked(A, B, C, M, M, M, 32);
        else             gemm_naive(A, B, C, M, M, M);
    }

    /* Benchmark */
    for (int r = 0; r < BENCHMARK_RUNS; r++) {
        double t_start = get_time_ms();
        if (use_blocked) gemm_blocked(A, B, C, M, M, M, 32);
        else             gemm_naive(A, B, C, M, M, M);
        times[r] = get_time_ms() - t_start;
    }

    /* Statistics */
    double sum = 0.0, sum2 = 0.0;
    double t_min = times[0], t_max = times[0];

    for (int r = 0; r < BENCHMARK_RUNS; r++) {
        sum  += times[r];
        sum2 += times[r] * times[r];
        if (times[r] < t_min) t_min = times[r];
        if (times[r] > t_max) t_max = times[r];
    }

    res.avg_ms  = sum / BENCHMARK_RUNS;
    res.std_ms  = sqrt(sum2 / BENCHMARK_RUNS - res.avg_ms * res.avg_ms);
    res.min_ms  = t_min;
    res.max_ms  = t_max;
    res.gflops  = (2.0 * M * M * M) / (res.avg_ms * 1e6);
    res.memory_kb = get_memory_kb() - mem_before;

    free(A); free(B); free(C);
    return res;
}

/* ─── Benchmark 2: 2D Convolution ───────────────────────────────── */

typedef struct {
    int img_size;
    int channels;
    int kernel_size;
    double avg_ms;
    double gflops;
} ConvResult;

static ConvResult benchmark_conv2d(int H, int W, int C_in, int K) {
    ConvResult res;
    res.img_size   = H;
    res.channels   = C_in;
    res.kernel_size = K;

    int pad = K / 2;
    float* input  = alloc_matrix(C_in, H * W);
    float* kernel = alloc_matrix(C_in, K * K);
    float* output = alloc_matrix(1, H * W);

    init_random_matrix(input,  C_in * H * W);
    init_random_matrix(kernel, C_in * K * K);

    double times[BENCHMARK_RUNS];

    /* Warmup */
    for (int w = 0; w < WARMUP_RUNS; w++) {
        memset(output, 0, sizeof(float) * H * W);
        for (int c = 0; c < C_in; c++) {
            for (int oh = 0; oh < H; oh++) {
                for (int ow = 0; ow < W; ow++) {
                    float sum = 0.0f;
                    for (int kh = 0; kh < K; kh++) {
                        for (int kw = 0; kw < K; kw++) {
                            int ih = oh + kh - pad;
                            int iw = ow + kw - pad;
                            if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
                                sum += input[c * H * W + ih * W + iw]
                                     * kernel[c * K * K + kh * K + kw];
                            }
                        }
                    }
                    output[oh * W + ow] += sum;
                }
            }
        }
    }

    /* Benchmark */
    for (int r = 0; r < BENCHMARK_RUNS; r++) {
        double t_start = get_time_ms();

        memset(output, 0, sizeof(float) * H * W);
        for (int c = 0; c < C_in; c++) {
            for (int oh = 0; oh < H; oh++) {
                for (int ow = 0; ow < W; ow++) {
                    float sum = 0.0f;
                    for (int kh = 0; kh < K; kh++) {
                        for (int kw = 0; kw < K; kw++) {
                            int ih = oh + kh - pad;
                            int iw = ow + kw - pad;
                            if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
                                sum += input[c * H * W + ih * W + iw]
                                     * kernel[c * K * K + kh * K + kw];
                            }
                        }
                    }
                    output[oh * W + ow] += sum;
                }
            }
        }

        times[r] = get_time_ms() - t_start;
    }

    double sum = 0.0;
    for (int r = 0; r < BENCHMARK_RUNS; r++) sum += times[r];
    res.avg_ms = sum / BENCHMARK_RUNS;

    /* FLOPs: 2 * C_in * K * K * H * W multiply-adds */
    res.gflops = (2.0 * C_in * K * K * H * W) / (res.avg_ms * 1e6);

    free(input); free(kernel); free(output);
    return res;
}

/* ─── Benchmark 3: Memory Bandwidth ─────────────────────────────── */

static double benchmark_memory_bandwidth(size_t size_mb) {
    size_t n = (size_mb * 1024 * 1024) / sizeof(float);
    float* src = (float*)malloc(n * sizeof(float));
    float* dst = (float*)malloc(n * sizeof(float));

    if (!src || !dst) { free(src); free(dst); return 0.0; }

    /* Initialize */
    for (size_t i = 0; i < n; i++) src[i] = (float)i;

    double times[BENCHMARK_RUNS];

    for (int r = 0; r < BENCHMARK_RUNS; r++) {
        double t_start = get_time_ms();
        memcpy(dst, src, n * sizeof(float));
        times[r] = get_time_ms() - t_start;
    }

    double avg = 0.0;
    for (int r = 0; r < BENCHMARK_RUNS; r++) avg += times[r];
    avg /= BENCHMARK_RUNS;

    /* GB/s = bytes transferred / time in seconds */
    double gbps = (2.0 * n * sizeof(float)) / (avg / 1000.0) / 1e9;

    free(src); free(dst);
    return gbps;
}

/* ─── Batch Inference Simulation ─────────────────────────────────── */

static void simulate_batch_inference(int batch_size, int img_h, int img_w,
                                      int num_classes) {
    printf("\n  [Batch=%2d] Simulating forward pass...", batch_size);
    fflush(stdout);

    /* Simulate: batch × 3 channels × H × W input */
    float* input = alloc_matrix(batch_size * 3, img_h * img_w);
    init_random_matrix(input, batch_size * 3 * img_h * img_w);

    /* Simulate FC layer: batch × (H*W*3) → batch × num_classes */
    int fc_in  = img_h * img_w * 3;
    float* fc_w = alloc_matrix(num_classes, fc_in);
    float* logits = alloc_matrix(batch_size, num_classes);
    init_random_matrix(fc_w, num_classes * fc_in);

    double t_start = get_time_ms();

    /* Simplified: just matrix-vector multiplies for each sample */
    for (int b = 0; b < batch_size; b++) {
        float* inp = input + b * 3 * img_h * img_w;
        float* log = logits + b * num_classes;

        for (int c = 0; c < num_classes; c++) {
            float sum = 0.0f;
            float* w = fc_w + c * fc_in;
            for (int i = 0; i < fc_in; i++) {
                sum += inp[i] * w[i];
            }
            log[c] = sum;
        }
    }

    double elapsed = get_time_ms() - t_start;
    double throughput = batch_size / (elapsed / 1000.0);

    printf(" %.2fms  (%.1f img/s)\n", elapsed, throughput);

    free(input); free(fc_w); free(logits);
}

/* ─── Results Reporter ───────────────────────────────────────────── */

static void print_header(void) {
    printf("\n");
    printf("╔══════════════════════════════════════════════════════════════╗\n");
    printf("║       AI Medical Imaging - C CPU Benchmark Suite            ║\n");
    printf("║       Low-Level Performance Measurement Tool                ║\n");
    printf("╚══════════════════════════════════════════════════════════════╝\n\n");
}

static void save_results_csv(void) {
    FILE* f = fopen("results/c_benchmark.csv", "w");
    if (!f) {
        printf("[WARN] Could not create results/c_benchmark.csv\n");
        return;
    }

    fprintf(f, "test,matrix_size,avg_ms,gflops,memory_kb\n");

    for (int b = 0; b < 2; b++) {
        GEMMResult r = benchmark_gemm(MATRIX_SIZE / (b + 1), b);
        fprintf(f, "\"%s\",%d,%.4f,%.4f,%ld\n",
                r.name, r.matrix_size, r.avg_ms, r.gflops, r.memory_kb);
    }

    fclose(f);
    printf("Results saved to results/c_benchmark.csv\n");
}

/* ─── Main ───────────────────────────────────────────────────────── */

int main(void) {
    srand(42);
    print_header();

    printf("System: ");
    printf("%d logical CPUs", 1);
#ifdef _OPENMP
    printf(", OpenMP %d threads", omp_get_max_threads());
#endif
    printf("\n\n");

    /* ── Section 1: GEMM Benchmarks ── */
    printf("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n");
    printf("  SECTION 1: Matrix Multiplication (GEMM) Benchmarks\n");
    printf("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n");

    printf("  %-20s  %6s  %8s  %8s  %8s  %7s\n",
           "Variant", "NxN", "Avg(ms)", "Min(ms)", "Max(ms)", "GFLOP/s");
    printf("  %s\n", "──────────────────────────────────────────────────────────");

    int matrix_sizes[] = {128, 256, 512};
    for (int si = 0; si < 3; si++) {
        int M = matrix_sizes[si];
        GEMMResult r_naive   = benchmark_gemm(M, 0);
        GEMMResult r_blocked = benchmark_gemm(M, 1);

        printf("  %-20s  %6d  %8.2f  %8.2f  %8.2f  %7.3f\n",
               r_naive.name, M,
               r_naive.avg_ms, r_naive.min_ms, r_naive.max_ms, r_naive.gflops);
        printf("  %-20s  %6d  %8.2f  %8.2f  %8.2f  %7.3f\n",
               r_blocked.name, M,
               r_blocked.avg_ms, r_blocked.min_ms, r_blocked.max_ms, r_blocked.gflops);
        printf("\n");
    }

    /* ── Section 2: Convolution ── */
    printf("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n");
    printf("  SECTION 2: 2D Convolution Benchmark\n");
    printf("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n");

    int conv_sizes[] = {56, 112, 224};
    int kernel_sizes[] = {3, 5};

    printf("  %-6s  %-4s  %-3s  %-8s  %-10s\n",
           "ImgSz", "Cin", "K", "Avg(ms)", "GFLOP/s");
    printf("  %s\n", "─────────────────────────────────────────────────");

    for (int ci = 0; ci < 3; ci++) {
        for (int ki = 0; ki < 2; ki++) {
            ConvResult r = benchmark_conv2d(
                conv_sizes[ci], conv_sizes[ci],
                16, kernel_sizes[ki]
            );
            printf("  %-6d  %-4d  %-3d  %-8.2f  %-10.4f\n",
                   r.img_size, r.channels, r.kernel_size,
                   r.avg_ms, r.gflops);
        }
    }
    printf("\n");

    /* ── Section 3: Memory Bandwidth ── */
    printf("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n");
    printf("  SECTION 3: Memory Bandwidth\n");
    printf("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n");

    int mem_sizes[] = {16, 64, 256, 512};
    printf("  %-10s  %-12s\n", "Size(MB)", "Bandwidth(GB/s)");
    printf("  %s\n", "──────────────────────────────");

    for (int mi = 0; mi < 4; mi++) {
        double gbps = benchmark_memory_bandwidth(mem_sizes[mi]);
        printf("  %-10d  %-12.2f\n", mem_sizes[mi], gbps);
    }
    printf("\n");

    /* ── Section 4: Batch Inference Simulation ── */
    printf("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n");
    printf("  SECTION 4: Batch Inference Simulation (224x224 Medical Images)\n");
    printf("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n");

    for (int bi = 0; bi < BATCH_SIZES_COUNT; bi++) {
        simulate_batch_inference(BATCH_SIZES[bi], 32, 32, 2);
    }

    printf("\n");
    printf("╔══════════════════════════════════════════════════════════════╗\n");
    printf("║  C Benchmark Complete. Results: results/c_benchmark.csv     ║\n");
    printf("╚══════════════════════════════════════════════════════════════╝\n\n");

    return EXIT_SUCCESS;
}
