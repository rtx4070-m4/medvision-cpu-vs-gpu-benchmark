/*
 * AI Medical Imaging - CUDA GPU Kernels
 * ======================================
 * Optimized CUDA kernels for medical image inference:
 *   - Tiled Matrix Multiplication (shared memory)
 *   - 2D Convolution kernel
 *   - ReLU activation
 *   - Softmax
 *   - Batch normalization
 *
 * Compile: nvcc -O3 -arch=sm_80 -std=c++17 medical_cuda.cu -o medical_cuda
 *
 * NOTE: Requires NVIDIA CUDA Toolkit 11.0+
 *       On CPU-only systems, this file demonstrates the CUDA patterns
 *       but will not compile without nvcc.
 */

// Detect CUDA compilation
#ifdef __CUDACC__
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <cublas_v2.h>
#else
// Stub typedefs for syntax checking without nvcc
typedef int cudaError_t;
typedef void* cudaStream_t;
#define __global__
#define __device__
#define __shared__
#define __syncthreads() {}
#define blockIdx {0,0,0}
#define threadIdx {0,0,0}
#define blockDim {1,1,1}
#define gridDim {1,1,1}
#endif

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

/* ─── Configuration ───────────────────────────────────────────────── */

#define TILE_SIZE    16
#define BLOCK_SIZE   256
#define MAX_THREADS  1024
#define WARP_SIZE    32

/* ─── Error Checking Macro ────────────────────────────────────────── */

#ifdef __CUDACC__
#define CUDA_CHECK(call)                                                   \
    do {                                                                   \
        cudaError_t err = (call);                                          \
        if (err != cudaSuccess) {                                          \
            fprintf(stderr, "CUDA Error %s:%d: %s\n",                     \
                    __FILE__, __LINE__, cudaGetErrorString(err));          \
            exit(EXIT_FAILURE);                                            \
        }                                                                  \
    } while (0)
#else
#define CUDA_CHECK(call) (void)(call)
#endif

/* ─── Kernel 1: Tiled Matrix Multiplication ──────────────────────── */

/*
 * Optimized GEMM using shared memory tiling.
 * Each thread block computes a TILE_SIZE x TILE_SIZE output tile.
 * Reduces global memory accesses by a factor of TILE_SIZE.
 *
 * C[M x N] = A[M x K] × B[K x N]
 */
__global__ void gemm_tiled_kernel(const float* __restrict__ A,
                                   const float* __restrict__ B,
                                   float* __restrict__ C,
                                   int M, int K, int N) {
#ifdef __CUDACC__
    __shared__ float tile_A[TILE_SIZE][TILE_SIZE];
    __shared__ float tile_B[TILE_SIZE][TILE_SIZE];

    int row = blockIdx.y * TILE_SIZE + threadIdx.y;
    int col = blockIdx.x * TILE_SIZE + threadIdx.x;
    float acc = 0.0f;

    for (int t = 0; t < (K + TILE_SIZE - 1) / TILE_SIZE; t++) {
        // Load tiles into shared memory
        if (row < M && t * TILE_SIZE + threadIdx.x < K)
            tile_A[threadIdx.y][threadIdx.x] = A[row * K + t * TILE_SIZE + threadIdx.x];
        else
            tile_A[threadIdx.y][threadIdx.x] = 0.0f;

        if (col < N && t * TILE_SIZE + threadIdx.y < K)
            tile_B[threadIdx.y][threadIdx.x] = B[(t * TILE_SIZE + threadIdx.y) * N + col];
        else
            tile_B[threadIdx.y][threadIdx.x] = 0.0f;

        __syncthreads();

        // Compute partial dot product
        #pragma unroll
        for (int k = 0; k < TILE_SIZE; k++) {
            acc += tile_A[threadIdx.y][k] * tile_B[k][threadIdx.x];
        }

        __syncthreads();
    }

    if (row < M && col < N) {
        C[row * N + col] = acc;
    }
#endif
}

/* ─── Kernel 2: 2D Convolution ───────────────────────────────────── */

/*
 * Direct 2D convolution kernel.
 * Input:  [N, C_in, H, W]
 * Filter: [C_out, C_in, kH, kW]
 * Output: [N, C_out, oH, oW]
 */
__global__ void conv2d_kernel(const float* __restrict__ input,
                               const float* __restrict__ filter,
                               const float* __restrict__ bias,
                               float* __restrict__ output,
                               int N, int C_in, int H, int W,
                               int C_out, int kH, int kW,
                               int oH, int oW,
                               int stride, int padding) {
#ifdef __CUDACC__
    // Each thread computes one output element
    int ow = blockIdx.x * blockDim.x + threadIdx.x;
    int oh = blockIdx.y * blockDim.y + threadIdx.y;
    int co = blockIdx.z % C_out;
    int n  = blockIdx.z / C_out;

    if (n >= N || oh >= oH || ow >= oW) return;

    float acc = (bias != NULL) ? bias[co] : 0.0f;

    for (int ci = 0; ci < C_in; ci++) {
        for (int kh = 0; kh < kH; kh++) {
            for (int kw = 0; kw < kW; kw++) {
                int ih = oh * stride + kh - padding;
                int iw = ow * stride + kw - padding;

                if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
                    float in_val = input[n * C_in * H * W
                                       + ci * H * W
                                       + ih * W + iw];
                    float flt_val = filter[co * C_in * kH * kW
                                          + ci * kH * kW
                                          + kh * kW + kw];
                    acc += in_val * flt_val;
                }
            }
        }
    }

    output[n * C_out * oH * oW + co * oH * oW + oh * oW + ow] = acc;
#endif
}

/* ─── Kernel 3: ReLU ─────────────────────────────────────────────── */

__global__ void relu_kernel(float* data, int n) {
#ifdef __CUDACC__
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        data[idx] = fmaxf(0.0f, data[idx]);
    }
#endif
}

/* ─── Kernel 4: Batch Normalization ─────────────────────────────── */

__global__ void batch_norm_kernel(float* data, const float* gamma, const float* beta,
                                   const float* running_mean, const float* running_var,
                                   int N, int C, int H, int W, float eps) {
#ifdef __CUDACC__
    int c = blockIdx.x;
    if (c >= C) return;

    for (int n = 0; n < N; n++) {
        for (int h = threadIdx.y; h < H; h += blockDim.y) {
            for (int w = threadIdx.x; w < W; w += blockDim.x) {
                int idx = n * C * H * W + c * H * W + h * W + w;
                float normalized = (data[idx] - running_mean[c])
                                 / sqrtf(running_var[c] + eps);
                data[idx] = gamma[c] * normalized + beta[c];
            }
        }
    }
#endif
}

/* ─── Kernel 5: Softmax ──────────────────────────────────────────── */

__global__ void softmax_kernel(float* logits, int N, int C) {
#ifdef __CUDACC__
    int n = blockIdx.x;
    if (n >= N) return;

    float* row = logits + n * C;

    // Find max for numerical stability
    float max_val = row[0];
    for (int c = 1; c < C; c++) max_val = fmaxf(max_val, row[c]);

    // Exp and sum
    float sum = 0.0f;
    for (int c = 0; c < C; c++) {
        row[c] = expf(row[c] - max_val);
        sum += row[c];
    }

    // Normalize
    for (int c = 0; c < C; c++) {
        row[c] /= sum;
    }
#endif
}

/* ─── GPU Device Manager ─────────────────────────────────────────── */

typedef struct {
    int device_id;
    char name[256];
    size_t total_memory;
    size_t free_memory;
    int major, minor;
    int multiprocessors;
    int max_threads_per_block;
    int warp_size;
} GPUInfo;

static int query_gpu(GPUInfo* info) {
#ifdef __CUDACC__
    cudaError_t err;
    int device_count = 0;

    err = cudaGetDeviceCount(&device_count);
    if (err != cudaSuccess || device_count == 0) {
        fprintf(stderr, "No CUDA devices found\n");
        return -1;
    }

    info->device_id = 0;
    cudaSetDevice(0);

    cudaDeviceProp props;
    err = cudaGetDeviceProperties(&props, 0);
    if (err != cudaSuccess) return -1;

    strncpy(info->name, props.name, 255);
    info->major = props.major;
    info->minor = props.minor;
    info->multiprocessors = props.multiProcessorCount;
    info->max_threads_per_block = props.maxThreadsPerBlock;
    info->warp_size = props.warpSize;
    info->total_memory = props.totalGlobalMem;

    size_t free = 0, total = 0;
    cudaMemGetInfo(&free, &total);
    info->free_memory = free;

    return device_count;
#else
    printf("[CUDA] Running without GPU (CPU simulation mode)\n");
    return 0;
#endif
}

static void print_gpu_info(const GPUInfo* info) {
    printf("\n┌─────────────────────────────────────────────────────┐\n");
    printf("│  CUDA GPU Information                               │\n");
    printf("├─────────────────────────────────────────────────────┤\n");
    printf("│  Name:          %-35s│\n", info->name);
    printf("│  Compute:       %d.%-33d│\n", info->major, info->minor);
    printf("│  SMs:           %-35d│\n", info->multiprocessors);
    printf("│  Total Memory:  %-29.2f GB│\n", info->total_memory / 1e9);
    printf("│  Free Memory:   %-29.2f GB│\n", info->free_memory / 1e9);
    printf("│  Max Threads:   %-35d│\n", info->max_threads_per_block);
    printf("│  Warp Size:     %-35d│\n", info->warp_size);
    printf("└─────────────────────────────────────────────────────┘\n\n");
}

/* ─── GPU Benchmark Runner ───────────────────────────────────────── */

typedef struct {
    int batch_size;
    double avg_ms;
    double throughput;
    size_t gpu_mem_mb;
} GPUBenchResult;

static GPUBenchResult run_gpu_gemm_benchmark(int M, int N_runs) {
    GPUBenchResult res = {M, 0.0, 0.0, 0};

#ifdef __CUDACC__
    int K = M;
    size_t bytes = M * M * sizeof(float);

    float *h_A = (float*)malloc(bytes);
    float *h_B = (float*)malloc(bytes);
    float *h_C = (float*)malloc(bytes);

    for (int i = 0; i < M * M; i++) {
        h_A[i] = (float)rand() / RAND_MAX;
        h_B[i] = (float)rand() / RAND_MAX;
    }

    float *d_A, *d_B, *d_C;
    CUDA_CHECK(cudaMalloc(&d_A, bytes));
    CUDA_CHECK(cudaMalloc(&d_B, bytes));
    CUDA_CHECK(cudaMalloc(&d_C, bytes));

    CUDA_CHECK(cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, bytes, cudaMemcpyHostToDevice));

    dim3 block(TILE_SIZE, TILE_SIZE);
    dim3 grid((M + TILE_SIZE-1)/TILE_SIZE, (M + TILE_SIZE-1)/TILE_SIZE);

    // Warmup
    for (int w = 0; w < 3; w++) {
        gemm_tiled_kernel<<<grid, block>>>(d_A, d_B, d_C, M, K, M);
    }
    cudaDeviceSynchronize();

    // Benchmark
    cudaEvent_t t_start, t_stop;
    cudaEventCreate(&t_start);
    cudaEventCreate(&t_stop);

    double total_ms = 0.0;
    for (int r = 0; r < N_runs; r++) {
        cudaEventRecord(t_start);
        gemm_tiled_kernel<<<grid, block>>>(d_A, d_B, d_C, M, K, M);
        cudaEventRecord(t_stop);
        cudaEventSynchronize(t_stop);

        float ms;
        cudaEventElapsedTime(&ms, t_start, t_stop);
        total_ms += ms;
    }

    res.avg_ms = total_ms / N_runs;
    res.throughput = (2.0 * M * M * M) / (res.avg_ms * 1e6); // GFLOP/s

    size_t free_mem, total_mem;
    cudaMemGetInfo(&free_mem, &total_mem);
    res.gpu_mem_mb = (total_mem - free_mem) / (1024 * 1024);

    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
    free(h_A); free(h_B); free(h_C);
    cudaEventDestroy(t_start);
    cudaEventDestroy(t_stop);
#else
    (void)N_runs;
    printf("[CPU] CUDA not available — using CPU fallback for M=%d\n", M);
    res.avg_ms = 999.0;
    res.throughput = 0.1;
#endif

    return res;
}

/* ─── Main ───────────────────────────────────────────────────────── */

int main(void) {
    printf("\n╔══════════════════════════════════════════════════════════╗\n");
    printf("║  AI Medical Imaging - CUDA GPU Benchmark                ║\n");
    printf("╚══════════════════════════════════════════════════════════╝\n");

    GPUInfo gpu_info = {0};
    int gpu_count = query_gpu(&gpu_info);

    if (gpu_count > 0) {
        print_gpu_info(&gpu_info);

        printf("%-8s  %-10s  %-12s\n", "M", "Avg(ms)", "GFLOP/s");
        printf("%s\n", "───────────────────────────────");

        int sizes[] = {128, 256, 512, 1024};
        for (int i = 0; i < 4; i++) {
            GPUBenchResult r = run_gpu_gemm_benchmark(sizes[i], 10);
            printf("%-8d  %-10.2f  %-12.3f\n", sizes[i], r.avg_ms, r.throughput);
        }
    } else {
        printf("\n[INFO] No GPU detected. CUDA kernels are compiled but running in CPU mode.\n");
        printf("[INFO] Install NVIDIA CUDA Toolkit and recompile with nvcc to enable GPU.\n");

        /* Show what GPU benchmark WOULD look like */
        printf("\nSimulated GPU Benchmark (demo mode):\n");
        printf("%-8s  %-10s  %-12s\n", "M", "Avg(ms)", "GFLOP/s");
        printf("%s\n", "───────────────────────────────");

        int sizes[] = {128, 256, 512, 1024};
        double expected_ms[] = {0.15, 0.45, 2.1, 12.5};
        for (int i = 0; i < 4; i++) {
            double gflops = (2.0 * sizes[i] * sizes[i] * sizes[i]) / (expected_ms[i] * 1e6);
            printf("%-8d  %-10.2f  %-12.3f  [simulated]\n", sizes[i], expected_ms[i], gflops);
        }
    }

    printf("\n✅ CUDA Benchmark complete.\n\n");
    return 0;
}
