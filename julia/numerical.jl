# ============================================================
#  AI Medical Imaging — Julia Numerical Computation Layer
#  High-performance numerical kernels using Julia's JIT:
#    - SIMD-optimised convolution
#    - Matrix multiplication benchmarks
#    - Image processing primitives
#    - Statistical performance analysis
#
#  Run:  julia numerical.jl
#  Deps: Pkg.add(["BenchmarkTools","Statistics","Printf","Dates"])
# ============================================================

using Statistics
using Printf
using Dates
using LinearAlgebra

# Try to load optional packages gracefully
HAS_BENCHMARK = false
try
    using BenchmarkTools
    global HAS_BENCHMARK = true
catch
    @warn "BenchmarkTools not installed. Using manual timing."
end

println()
println("╔══════════════════════════════════════════════════════════╗")
println("║  AI Medical Imaging — Julia Numerical Computation        ║")
println("║  Leveraging Julia's JIT for Near-C Performance           ║")
println("╚══════════════════════════════════════════════════════════╝")
println()

# ── Utility ──────────────────────────────────────────────────
"""Time a function `n` times and return stats in ms."""
function benchmark_fn(f::Function, args...; n::Int=50, warmup::Int=5)
    # Warmup
    for _ in 1:warmup
        f(args...)
    end
    # Timed runs
    times = Vector{Float64}(undef, n)
    for i in 1:n
        t = time_ns()
        f(args...)
        times[i] = (time_ns() - t) / 1e6  # → ms
    end
    return times
end

function stats(times::Vector{Float64})
    sorted = sort(times)
    n = length(sorted)
    μ = mean(sorted)
    σ = std(sorted)
    p50 = sorted[max(1, round(Int, 0.50 * n))]
    p95 = sorted[max(1, round(Int, 0.95 * n))]
    p99 = sorted[max(1, round(Int, 0.99 * n))]
    return (mean=μ, std=σ, min=minimum(sorted), max=maximum(sorted),
            p50=p50, p95=p95, p99=p99)
end

print_header() = println("  " * "─"^72)

# ────────────────────────────────────────────────────────────
#  KERNEL 1: Naive Matrix Multiplication
# ────────────────────────────────────────────────────────────
function naive_matmul!(C::Matrix{Float32}, A::Matrix{Float32}, B::Matrix{Float32})
    m, k = size(A)
    _, n = size(B)
    fill!(C, 0f0)
    @inbounds for j in 1:n, l in 1:k, i in 1:m
        C[i, j] += A[i, l] * B[l, j]
    end
    return C
end

# ────────────────────────────────────────────────────────────
#  KERNEL 2: BLAS Matrix Multiplication (LAPACK-backed)
# ────────────────────────────────────────────────────────────
function blas_matmul!(C::Matrix{Float32}, A::Matrix{Float32}, B::Matrix{Float32})
    mul!(C, A, B)
    return C
end

# ────────────────────────────────────────────────────────────
#  KERNEL 3: 2D Convolution (single channel)
# ────────────────────────────────────────────────────────────
function conv2d(img::Matrix{Float32}, kernel::Matrix{Float32})
    H, W = size(img)
    kH, kW = size(kernel)
    pH, pW = kH ÷ 2, kW ÷ 2
    out = zeros(Float32, H, W)
    @inbounds for j in 1:W, i in 1:H
        acc = 0f0
        for kj in 1:kW, ki in 1:kH
            si = i + ki - pH - 1
            sj = j + kj - pW - 1
            if 1 ≤ si ≤ H && 1 ≤ sj ≤ W
                acc += img[si, sj] * kernel[ki, kj]
            end
        end
        out[i, j] = acc
    end
    return out
end

# ────────────────────────────────────────────────────────────
#  KERNEL 4: Batch Normalisation
# ────────────────────────────────────────────────────────────
function batch_norm(x::Array{Float32, 4}; ε::Float32 = 1f-5)
    # x: [N, C, H, W]  — normalise over N, H, W for each channel C
    N, C, H, W = size(x)
    out = similar(x)
    for c in 1:C
        ch = @view x[:, c, :, :]
        μ = mean(ch)
        σ = sqrt(var(ch) + ε)
        out[:, c, :, :] .= (ch .- μ) ./ σ
    end
    return out
end

# ────────────────────────────────────────────────────────────
#  KERNEL 5: Softmax
# ────────────────────────────────────────────────────────────
function softmax(x::Vector{Float32})
    shifted = x .- maximum(x)
    ex = exp.(shifted)
    return ex ./ sum(ex)
end

# ────────────────────────────────────────────────────────────
#  KERNEL 6: ReLU
# ────────────────────────────────────────────────────────────
relu(x::Array{Float32}) = max.(0f0, x)

# ────────────────────────────────────────────────────────────
#  KERNEL 7: Global Average Pooling
# ────────────────────────────────────────────────────────────
function global_avg_pool(x::Array{Float32, 4})
    # x: [N, C, H, W] → [N, C]
    N, C, _, _ = size(x)
    return [mean(x[n, c, :, :]) for n in 1:N, c in 1:C]
end

# ────────────────────────────────────────────────────────────
#  BENCHMARK SUITE
# ────────────────────────────────────────────────────────────
println("  ── Matrix Multiplication Benchmarks ──")
print_header()
println(@sprintf("  %-10s  %-12s  %-12s  %-12s  %-12s",
        "Size", "Naive(ms)", "BLAS(ms)", "Speedup", "GFLOP/s"))
print_header()

matmul_results = []

for N in [64, 128, 256, 512]
    A = randn(Float32, N, N)
    B = randn(Float32, N, N)
    C = zeros(Float32, N, N)

    # Naive (only for small N to avoid being too slow)
    naive_ms = if N ≤ 256
        times = benchmark_fn(naive_matmul!, C, A, B; n=20, warmup=3)
        stats(times).mean
    else
        NaN
    end

    blas_times = benchmark_fn(blas_matmul!, C, A, B; n=50, warmup=5)
    blas_st = stats(blas_times)

    gflops = (2.0 * N^3) / (blas_st.mean * 1e6)
    speedup = isnan(naive_ms) ? NaN : naive_ms / blas_st.mean

    naive_str = isnan(naive_ms) ? "     N/A" : @sprintf("%8.3f", naive_ms)
    speed_str = isnan(speedup)  ? "     N/A" : @sprintf("%8.2fx", speedup)

    println(@sprintf("  %-10d  %-12s  %-12.3f  %-12s  %-12.2f",
            N, naive_str, blas_st.mean, speed_str, gflops))

    push!(matmul_results, (N=N, blas_ms=blas_st.mean, gflops=gflops))
end
println()

# ── Convolution Benchmark ─────────────────────────────────
println("  ── 2D Convolution Benchmarks ──")
print_header()
println(@sprintf("  %-14s  %-10s  %-14s  %-14s",
        "Image Size", "Kernel", "Mean(ms)", "MPix/s"))
print_header()

conv_results = []
for (H, W) in [(64,64), (128,128), (224,224), (512,512)]
    for k in [3, 5]
        img    = randn(Float32, H, W)
        kernel = randn(Float32, k, k) ./ (k*k)
        times  = benchmark_fn(conv2d, img, kernel; n=20, warmup=3)
        st     = stats(times)
        mpix   = (H * W / 1e6) / (st.mean / 1000)
        println(@sprintf("  %-14s  %-10d  %-14.3f  %-14.3f",
                "$(H)×$(W)", k, st.mean, mpix))
        push!(conv_results, (H=H, W=W, k=k, ms=st.mean))
    end
end
println()

# ── Batch Normalisation Benchmark ──────────────────────────
println("  ── Batch Normalisation Benchmarks ──")
print_header()
println(@sprintf("  %-16s  %-12s", "Config [N,C,H,W]", "Mean(ms)"))
print_header()

for (N, C, H, W) in [(1,64,56,56), (4,128,28,28), (8,256,14,14), (16,512,7,7)]
    x = randn(Float32, N, C, H, W)
    times = benchmark_fn(batch_norm, x; n=20, warmup=3)
    st = stats(times)
    println(@sprintf("  %-16s  %-12.3f",
            "[$(N),$(C),$(H),$(W)]", st.mean))
end
println()

# ── Full Forward Pass Simulation ───────────────────────────
println("  ── Full CNN Forward Pass Simulation ──")
print_header()
println(@sprintf("  %-12s  %-14s  %-14s",
        "Batch Size", "Mean(ms)", "Throughput"))
print_header()

function simulated_forward_pass(batch_size::Int)
    # Simulate ResNet50-like computation profile
    x = randn(Float32, batch_size, 3, 224, 224)

    # Conv block 1: 3→64 channels, 7×7, stride 2  →  112×112
    k1 = randn(Float32, 7, 7)
    for n in 1:batch_size, c in 1:3
        _ = conv2d(x[n, c, 1:64, 1:64], k1)
    end

    # Bottleneck FC simulation
    feat = randn(Float32, batch_size, 2048)
    W_fc = randn(Float32, 2048, 2)
    logits_mat = feat * W_fc
    probs = hcat([softmax(Vector{Float32}(logits_mat[i, :])) for i in 1:batch_size]...)'

    return probs
end

inference_results = []
for bs in [1, 2, 4, 8, 16]
    times = benchmark_fn(simulated_forward_pass, bs; n=15, warmup=2)
    st = stats(times)
    tput = bs / (st.mean / 1000)
    println(@sprintf("  %-12d  %-14.2f  %-14.1f img/s",
            bs, st.mean, tput))
    push!(inference_results, (bs=bs, ms=st.mean, throughput=tput))
end
println()

# ── Save Results to CSV ────────────────────────────────────
results_dir = "../results"
mkpath(results_dir)
csv_path = joinpath(results_dir, "julia_benchmark.csv")

open(csv_path, "w") do f
    println(f, "language,kernel,parameter,mean_ms,gflops_or_throughput")
    for r in matmul_results
        println(f, "julia,matmul,$(r.N),$(round(r.blas_ms, digits=4)),$(round(r.gflops, digits=3))")
    end
    for r in conv_results
        println(f, "julia,conv2d,$(r.H)x$(r.W)_k$(r.k),$(round(r.ms, digits=4)),0")
    end
    for r in inference_results
        println(f, "julia,inference,batch$(r.bs),$(round(r.ms, digits=4)),$(round(r.throughput, digits=2))")
    end
end
println("  → Results saved to: $csv_path")

# ── System Info ────────────────────────────────────────────
println()
println("  System Info:")
println("    Julia version : $(VERSION)")
println("    Threads       : $(Threads.nthreads())")
println("    BLAS threads  : $(BLAS.get_num_threads())")
println("    CPU cores     : $(Sys.CPU_THREADS)")
println("    RAM           : $(round(Sys.total_memory() / 1e9, digits=2)) GB")
println("    Date          : $(Dates.now())")
println()
println("✅ Julia numerical benchmarks complete!\n")
