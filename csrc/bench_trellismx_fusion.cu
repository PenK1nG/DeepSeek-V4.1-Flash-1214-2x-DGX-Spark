// SPDX-License-Identifier: Apache-2.0
// Standalone sm_121a GB10 parity verifier + fusion microbenchmark for `csrc/fused_hadamard_mxfp8.cu`:
//   1. Verifies exact numerical parity vs FP32 reference SwiGLU(±10) * rw -> suh -> H128 -> MXFP8
//      for both Row-Major and Blackwell 128x4 SfAtom layouts across K=5120, I=1152 (TP=2), I=2304.
//   2. Benchmarks fused vs unfused latency & effective GB/s across M = 6, 48, 96, 192, 384, 768, 2048, 4096
//      (both eager and CUDA-Graph replay, cold-L2 & warm-L2!).

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "fused_hadamard_mxfp8.h"

#define CUDA_CHECK(call)                                                                     \
    do {                                                                                     \
        cudaError_t _e = (call);                                                             \
        if (_e != cudaSuccess) {                                                             \
            std::fprintf(stderr, "CUDA ERROR %s:%d: %s (%d)\n", __FILE__, __LINE__,          \
                         cudaGetErrorString(_e), static_cast<int>(_e));                      \
            std::exit(1);                                                                    \
        }                                                                                    \
    } while (0)

namespace {

inline uint32_t sf_atom_index(uint32_t m, uint32_t k_sf, uint32_t k_sf_cols) {
    uint32_t nc = (k_sf_cols + 3u) / 4u;
    uint32_t tile_id = (m / 128u) * nc + (k_sf / 4u);
    uint32_t r = m & 127u;
    uint32_t atom_off = (r & 31u) * 16u + (r >> 5) * 4u + (k_sf & 3u);
    return tile_id * 512u + atom_off;
}

void fwht_cpu(float* x, uint32_t N) {
    for (uint32_t len = 1; len < N; len <<= 1) {
        for (uint32_t i = 0; i < N; i += (len << 1)) {
            for (uint32_t j = 0; j < len; ++j) {
                float a = x[i + j];
                float b = x[i + j + len];
                x[i + j] = a + b;
                x[i + j + len] = a - b;
            }
        }
    }
    const float scale = 1.0f / std::sqrt(static_cast<float>(N));
    for (uint32_t i = 0; i < N; ++i) x[i] *= scale;
}

void fwht128_cpu(float* x) { fwht_cpu(x, 128u); }

float fp8_e4m3_to_float_cpu(uint8_t b) {
    __nv_fp8_e4m3 v;
    v.__x = b;
    return static_cast<float>(v);
}

float ue8m0_to_float_cpu(uint8_t u) {
    uint32_t bits = static_cast<uint32_t>(u) << 23;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
}

uint8_t compute_ue8m0_cpu(float amax, float clamp_min) {
    float clamped = std::max(amax, clamp_min);
    float sf = clamped * (1.0f / 448.0f);
    if (sf <= 0.0f) return 127u;
    uint32_t bits = 0;
    std::memcpy(&bits, &sf, sizeof(uint32_t));
    uint32_t u = ((bits - 1u) >> 23) + 1u;
    if (u < 1u) u = 1u;
    if (u > 254u) u = 254u;
    return static_cast<uint8_t>(u);
}

void verify_parity() {
    std::printf("==========================================================================\n");
    std::printf("1. Numerical Parity Verification vs FP32 Reference (SwiGLU + H128 + MXFP8)\n");
    std::printf("==========================================================================\n");

    std::mt19937 rng(1214);
    std::normal_distribution<float> norm(0.0f, 3.0f);  // wide enough to trigger ±10 clamp frequently!

    // Test both w13 (K=5120) and w2 (I=1152 TP=2, I=2304 full) with non-multiple-of-128 M=37
    const uint32_t M = 37;
    const uint32_t E = 8;

    auto run_swiglu_check = [&](uint32_t I, int sf_layout, bool use_suh, bool round_bf16) {
        std::vector<__nv_bfloat16> h_gu(static_cast<size_t>(M) * 2u * I);
        std::vector<float> h_rw(M);
        std::vector<int32_t> h_exp(M);
        std::vector<int32_t> h_ord(M);
        std::vector<float> h_suh(static_cast<size_t>(E) * I);

        for (auto& v : h_gu) v = __float2bfloat16_rn(norm(rng));
        for (uint32_t m = 0; m < M; ++m) {
            h_rw[m] = 0.25f + 0.05f * (m % 7);
            h_exp[m] = static_cast<int32_t>(m % E);
            h_ord[m] = (m == 13 || m == 29) ? -1 : static_cast<int32_t>(m);  // test padded rows!
        }
        for (auto& s : h_suh) s = (rng() & 1u) ? 1.0f : -1.0f;

        // Allocate GPU buffers
        __nv_bfloat16* d_gu = nullptr;
        float* d_rw = nullptr;
        float* d_suh = nullptr;
        int32_t* d_exp = nullptr;
        int32_t* d_ord = nullptr;
        uint8_t* d_fp8 = nullptr;
        uint8_t* d_sf = nullptr;

        const size_t sf_bytes = (sf_layout == DS41_SF_LAYOUT_SFATOM)
            ? static_cast<size_t>((M + 127u) / 128u) * (I / 128u) * 512ull
            : static_cast<size_t>(M) * (I / 32u);

        CUDA_CHECK(cudaMalloc(&d_gu, h_gu.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_rw, M * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_suh, h_suh.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_exp, M * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_ord, M * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_fp8, static_cast<size_t>(M) * I));
        CUDA_CHECK(cudaMalloc(&d_sf, sf_bytes));

        CUDA_CHECK(cudaMemcpy(d_gu, h_gu.data(), h_gu.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_rw, h_rw.data(), M * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_suh, h_suh.data(), h_suh.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_exp, h_exp.data(), M * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ord, h_ord.data(), M * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_fp8, 0x5A, static_cast<size_t>(M) * I));
        CUDA_CHECK(cudaMemset(d_sf, 0x00, sf_bytes));

        int rc = ds41_fused_swiglu_hadamard128_mxfp8(
            d_gu, d_rw, use_suh ? d_suh : nullptr, use_suh ? d_exp : nullptr, d_ord,
            d_fp8, d_sf, M, I, 10.0f, 1e-4f, round_bf16 ? 1 : 0, sf_layout, nullptr);
        CUDA_CHECK(static_cast<cudaError_t>(rc));
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<uint8_t> h_fp8(static_cast<size_t>(M) * I);
        std::vector<uint8_t> h_sf(sf_bytes);
        CUDA_CHECK(cudaMemcpy(h_fp8.data(), d_fp8, h_fp8.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_sf.data(), d_sf, sf_bytes, cudaMemcpyDeviceToHost));

        // Exact FP32 reference check
        double sum_sq_err = 0.0, sum_sq_ref = 0.0;
        uint32_t sf_mismatches = 0;
        uint32_t fp8_exact_mismatches = 0;
        std::vector<float> ref_row(I);

        for (uint32_t m = 0; m < M; ++m) {
            if (h_ord[m] < 0) {
                // Verify skipped padding row was NOT touched
                if (h_fp8[static_cast<size_t>(m) * I] != 0x5A) {
                    std::fprintf(stderr, "[FAIL] Skipped padding row %u was modified!\n", m);
                    std::exit(1);
                }
                continue;
            }
            for (uint32_t c = 0; c < I; ++c) {
                float g = __bfloat162float(h_gu[static_cast<size_t>(m) * 2u * I + c]);
                float u = __bfloat162float(h_gu[static_cast<size_t>(m) * 2u * I + I + c]);
                g = (g > 10.0f) ? 10.0f : g;
                u = std::max(-10.0f, std::min(10.0f, u));
                float v = (g / (1.0f + std::exp(-g))) * u * h_rw[m];
                if (round_bf16) v = __bfloat162float(__float2bfloat16_rn(v));
                if (use_suh) v *= h_suh[static_cast<size_t>(h_exp[m]) * I + c];
                ref_row[c] = v;
            }
            for (uint32_t b = 0; b < I; b += 128) fwht128_cpu(&ref_row[b]);

            for (uint32_t g32 = 0; g32 < I / 32u; ++g32) {
                float amax = 0.0f;
                for (uint32_t k = 0; k < 32; ++k) amax = std::max(amax, std::fabs(ref_row[g32 * 32 + k]));
                uint8_t ref_u = compute_ue8m0_cpu(amax, 1e-4f);
                uint8_t got_u = (sf_layout == DS41_SF_LAYOUT_SFATOM)
                    ? h_sf[sf_atom_index(m, g32, I / 32u)]
                    : h_sf[static_cast<size_t>(m) * (I / 32u) + g32];
                if (got_u != ref_u) sf_mismatches++;

                float scale = ue8m0_to_float_cpu(got_u);
                float inv_ref = ue8m0_to_float_cpu(static_cast<uint8_t>(254u - ref_u));
                for (uint32_t k = 0; k < 32; ++k) {
                    uint8_t got_q = h_fp8[static_cast<size_t>(m) * I + g32 * 32 + k];
                    uint8_t ref_q = static_cast<uint8_t>(
                        __nv_cvt_float_to_fp8(ref_row[g32 * 32 + k] * inv_ref, __NV_SATFINITE, __NV_E4M3));
                    if (got_q != ref_q) fp8_exact_mismatches++;
                    float deq = fp8_e4m3_to_float_cpu(got_q) * scale;
                    double diff = static_cast<double>(deq) - static_cast<double>(ref_row[g32 * 32 + k]);
                    sum_sq_err += diff * diff;
                    sum_sq_ref += static_cast<double>(ref_row[g32 * 32 + k]) * ref_row[g32 * 32 + k];
                }
            }
        }
        double rel_l2 = std::sqrt(sum_sq_err / std::max(sum_sq_ref, 1e-12));
        double sqnr_db = 10.0 * std::log10(std::max(sum_sq_ref, 1e-12) / std::max(sum_sq_err, 1e-18));
        // FP8 E4M3 quantization itself has ~28-30 dB SQNR; exact FP8 byte mismatch vs CPU FP32 should be 0 (or <=1 ULP tie)
        if (sf_mismatches > 0 || fp8_exact_mismatches > 5) {
            std::fprintf(stderr, "[FAIL] I=%u layout=%d suh=%d: sf_mm=%u fp8_mm=%u\n",
                         I, sf_layout, use_suh ? 1 : 0, sf_mismatches, fp8_exact_mismatches);
            std::exit(1);
        }
        std::printf("  [PASS] SwiGLU+H128+MXFP8 I=%4u layout=%-8s suh=%d bf16=%d | sf_mm=%u fp8_mm=%u | MXFP8 SQNR=%.2f dB (relL2=%.4f)\n",
                    I, sf_layout == 1 ? "SfAtom" : "RowMajor", use_suh ? 1 : 0, round_bf16 ? 1 : 0,
                    sf_mismatches, fp8_exact_mismatches, sqnr_db, rel_l2);

        CUDA_CHECK(cudaFree(d_gu));
        CUDA_CHECK(cudaFree(d_rw));
        CUDA_CHECK(cudaFree(d_suh));
        CUDA_CHECK(cudaFree(d_exp));
        CUDA_CHECK(cudaFree(d_ord));
        CUDA_CHECK(cudaFree(d_fp8));
        CUDA_CHECK(cudaFree(d_sf));
    };

    run_swiglu_check(1152, DS41_SF_LAYOUT_ROW_MAJOR, false, false);
    run_swiglu_check(1152, DS41_SF_LAYOUT_SFATOM, true, false);
    run_swiglu_check(2304, DS41_SF_LAYOUT_ROW_MAJOR, true, true);
    run_swiglu_check(2304, DS41_SF_LAYOUT_SFATOM, true, false);

    // Also verify w13 prologue (H128 -> MXFP8, K=5120) in both layouts
    for (int layout : {DS41_SF_LAYOUT_ROW_MAJOR, DS41_SF_LAYOUT_SFATOM}) {
        const uint32_t K = 5120;
        std::vector<__nv_bfloat16> h_x(static_cast<size_t>(M) * K);
        std::vector<float> h_suh(K);
        for (auto& v : h_x) v = __float2bfloat16_rn(norm(rng));
        for (auto& s : h_suh) s = (rng() & 1u) ? 1.0f : -1.0f;

        const size_t sf_bytes = (layout == DS41_SF_LAYOUT_SFATOM)
            ? static_cast<size_t>((M + 127u) / 128u) * (K / 128u) * 512ull
            : static_cast<size_t>(M) * (K / 32u);

        __nv_bfloat16* d_x = nullptr;
        float* d_suh = nullptr;
        uint8_t* d_fp8 = nullptr;
        uint8_t* d_sf = nullptr;
        CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_suh, K * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_fp8, static_cast<size_t>(M) * K));
        CUDA_CHECK(cudaMalloc(&d_sf, sf_bytes));
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_suh, h_suh.data(), K * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_sf, 0, sf_bytes));

        int rc = ds41_fused_hadamard128_mxfp8(d_x, d_suh, nullptr, nullptr, d_fp8, d_sf, M, K, 1e-4f, layout, nullptr);
        CUDA_CHECK(static_cast<cudaError_t>(rc));
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<uint8_t> h_fp8(static_cast<size_t>(M) * K);
        std::vector<uint8_t> h_sf(sf_bytes);
        CUDA_CHECK(cudaMemcpy(h_fp8.data(), d_fp8, h_fp8.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_sf.data(), d_sf, sf_bytes, cudaMemcpyDeviceToHost));

        uint32_t sf_mm = 0, fp8_mm = 0;
        std::vector<float> ref_row(K);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t c = 0; c < K; ++c) ref_row[c] = __bfloat162float(h_x[static_cast<size_t>(m) * K + c]) * h_suh[c];
            for (uint32_t b = 0; b < K; b += 128) fwht128_cpu(&ref_row[b]);
            for (uint32_t g32 = 0; g32 < K / 32u; ++g32) {
                float amax = 0.0f;
                for (uint32_t k = 0; k < 32; ++k) amax = std::max(amax, std::fabs(ref_row[g32 * 32 + k]));
                uint8_t ref_u = compute_ue8m0_cpu(amax, 1e-4f);
                uint8_t got_u = (layout == DS41_SF_LAYOUT_SFATOM)
                    ? h_sf[sf_atom_index(m, g32, K / 32u)]
                    : h_sf[static_cast<size_t>(m) * (K / 32u) + g32];
                if (got_u != ref_u) sf_mm++;
                float inv_ref = ue8m0_to_float_cpu(static_cast<uint8_t>(254u - ref_u));
                for (uint32_t k = 0; k < 32; ++k) {
                    uint8_t got_q = h_fp8[static_cast<size_t>(m) * K + g32 * 32 + k];
                    uint8_t ref_q = static_cast<uint8_t>(
                        __nv_cvt_float_to_fp8(ref_row[g32 * 32 + k] * inv_ref, __NV_SATFINITE, __NV_E4M3));
                    if (got_q != ref_q) fp8_mm++;
                }
            }
        }
        if (sf_mm > 0 || fp8_mm > 5) {
            std::fprintf(stderr, "[FAIL] w13 H128+MXFP8 layout=%d: sf_mm=%u fp8_mm=%u\n", layout, sf_mm, fp8_mm);
            std::exit(1);
        }
        std::printf("  [PASS] w13 H128+MXFP8    K=%4u layout=%-8s suh=1        | sf_mm=%u fp8_mm=%u\n",
                    K, layout == 1 ? "SfAtom" : "RowMajor", sf_mm, fp8_mm);

        CUDA_CHECK(cudaFree(d_x));
        CUDA_CHECK(cudaFree(d_suh));
        CUDA_CHECK(cudaFree(d_fp8));
        CUDA_CHECK(cudaFree(d_sf));
    }

    // Also verify b12x P8 outer H512 -> MXFP8 (K=5120, SfAtom)
    {
        const uint32_t K = 5120;
        std::vector<__nv_bfloat16> h_x(static_cast<size_t>(M) * K);
        std::vector<float> h_suh(K);
        for (auto& v : h_x) v = __float2bfloat16_rn(norm(rng));
        for (auto& s : h_suh) s = (rng() & 1u) ? 1.0f : -1.0f;

        const size_t sf_bytes = static_cast<size_t>((M + 127u) / 128u) * (K / 128u) * 512ull;
        __nv_bfloat16* d_x = nullptr;
        float* d_suh = nullptr;
        uint8_t* d_fp8 = nullptr;
        uint8_t* d_sf = nullptr;
        CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_suh, K * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_fp8, static_cast<size_t>(M) * K));
        CUDA_CHECK(cudaMalloc(&d_sf, sf_bytes));
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_suh, h_suh.data(), K * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_sf, 0, sf_bytes));

        int rc = ds41_fused_hadamard512_mxfp8(d_x, d_suh, nullptr, nullptr, nullptr, d_fp8, d_sf, M, K, 1e-4f, DS41_SF_LAYOUT_SFATOM, nullptr);
        CUDA_CHECK(static_cast<cudaError_t>(rc));
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<uint8_t> h_fp8(static_cast<size_t>(M) * K);
        std::vector<uint8_t> h_sf(sf_bytes);
        CUDA_CHECK(cudaMemcpy(h_fp8.data(), d_fp8, h_fp8.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_sf.data(), d_sf, sf_bytes, cudaMemcpyDeviceToHost));

        uint32_t sf_mm = 0, fp8_mm = 0;
        std::vector<float> ref_row(K);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t c = 0; c < K; ++c) ref_row[c] = __bfloat162float(h_x[static_cast<size_t>(m) * K + c]) * h_suh[c];
            for (uint32_t b = 0; b < K; b += 512) fwht_cpu(&ref_row[b], 512u);
            for (uint32_t g32 = 0; g32 < K / 32u; ++g32) {
                float amax = 0.0f;
                for (uint32_t k = 0; k < 32; ++k) amax = std::max(amax, std::fabs(ref_row[g32 * 32 + k]));
                uint8_t ref_u = compute_ue8m0_cpu(amax, 1e-4f);
                uint8_t got_u = h_sf[sf_atom_index(m, g32, K / 32u)];
                if (got_u != ref_u) sf_mm++;
                float inv_ref = ue8m0_to_float_cpu(static_cast<uint8_t>(254u - ref_u));
                for (uint32_t k = 0; k < 32; ++k) {
                    uint8_t got_q = h_fp8[static_cast<size_t>(m) * K + g32 * 32 + k];
                    uint8_t ref_q = static_cast<uint8_t>(
                        __nv_cvt_float_to_fp8(ref_row[g32 * 32 + k] * inv_ref, __NV_SATFINITE, __NV_E4M3));
                    if (got_q != ref_q) fp8_mm++;
                }
            }
        }
        if (sf_mm > 0 || fp8_mm > 5) {
            std::fprintf(stderr, "[FAIL] w13 H512+MXFP8: sf_mm=%u fp8_mm=%u\n", sf_mm, fp8_mm);
            std::exit(1);
        }
        std::printf("  [PASS] w13 H512+MXFP8    K=%4u layout=SfAtom   suh=1        | sf_mm=%u fp8_mm=%u\n",
                    K, sf_mm, fp8_mm);
        CUDA_CHECK(cudaFree(d_x));
        CUDA_CHECK(cudaFree(d_suh));
        CUDA_CHECK(cudaFree(d_fp8));
        CUDA_CHECK(cudaFree(d_sf));
    }
}

template <typename Fn>
double bench_us(Fn&& fn, cudaStream_t stream, uint8_t* d_l2_flush, size_t l2_bytes, bool flush_l2, int iters = 80) {
    for (int i = 0; i < 15; ++i) fn();
    CUDA_CHECK(cudaStreamSynchronize(stream));

    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));

    std::vector<double> ts;
    ts.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        if (flush_l2) {
            CUDA_CHECK(cudaMemsetAsync(d_l2_flush, i & 0xFF, l2_bytes, stream));
        }
        CUDA_CHECK(cudaEventRecord(e0, stream));
        fn();
        CUDA_CHECK(cudaEventRecord(e1, stream));
        CUDA_CHECK(cudaEventSynchronize(e1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        ts.push_back(static_cast<double>(ms) * 1000.0);
    }
    CUDA_CHECK(cudaEventDestroy(e0));
    CUDA_CHECK(cudaEventDestroy(e1));
    std::sort(ts.begin(), ts.end());
    return ts[ts.size() / 2];
}

void run_benchmarks() {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("\n==========================================================================\n");
    std::printf("2. GB10 sm_121a Fusion Microbenchmarks (%s, %d SMs, %.1f MiB L2)\n",
                prop.name, prop.multiProcessorCount, prop.l2CacheSize / (1024.0 * 1024.0));
    std::printf("==========================================================================\n");

    constexpr uint32_t kMaxM = 4096;
    constexpr uint32_t kK5120 = 5120;
    constexpr uint32_t kI2304 = 2304;
    constexpr uint32_t kI1152 = 1152;
    constexpr size_t kL2Flush = 64ull * 1024 * 1024;

    __nv_bfloat16* d_in = nullptr;
    __nv_bfloat16* d_mid1 = nullptr;
    __nv_bfloat16* d_mid2 = nullptr;
    float* d_rw = nullptr;
    float* d_suh = nullptr;
    uint8_t* d_fp8 = nullptr;
    uint8_t* d_sf = nullptr;
    uint8_t* d_l2_flush = nullptr;

    CUDA_CHECK(cudaMalloc(&d_in, static_cast<size_t>(kMaxM) * kK5120 * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_mid1, static_cast<size_t>(kMaxM) * kK5120 * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_mid2, static_cast<size_t>(kMaxM) * kK5120 * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_rw, kMaxM * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_suh, kK5120 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_fp8, static_cast<size_t>(kMaxM) * kK5120));
    CUDA_CHECK(cudaMalloc(&d_sf, static_cast<size_t>((kMaxM + 127) / 128) * (kK5120 / 128) * 512ull));
    CUDA_CHECK(cudaMalloc(&d_l2_flush, kL2Flush));

    CUDA_CHECK(cudaMemset(d_in, 0x3C, static_cast<size_t>(kMaxM) * kK5120 * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemset(d_rw, 0x3F, kMaxM * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_suh, 0x3F, kK5120 * sizeof(float)));

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    const uint32_t ms[] = {6, 48, 96, 192, 384, 768, 2048, 4096};

    // ---- 2A. w13 prologue: x[M, 5120] -> H128 -> MXFP8 (SfAtom) ----
    std::printf("\n[A] w13 Prologue (K=5120, SfAtom): Fused H128+MXFP8 vs Unfused (H128->BF16 + MXFP8) [Cold-L2]\n");
    std::printf("%-6s | %-12s | %-12s | %-10s | %-12s | %-10s\n",
                "M", "Fused (us)", "Unfused (us)", "Speedup", "Fused GB/s", "Graph (us)");
    std::printf("-------+--------------+--------------+------------+--------------+-----------\n");
    for (uint32_t M : ms) {
        double t_fused = bench_us([&]() {
            ds41_fused_hadamard128_mxfp8(d_in, d_suh, nullptr, nullptr, d_fp8, d_sf, M, kK5120, 1e-4f, DS41_SF_LAYOUT_SFATOM, stream);
        }, stream, d_l2_flush, kL2Flush, true);

        double t_unfused = bench_us([&]() {
            ds41_unfused_hadamard128_bf16(d_in, d_suh, d_mid1, M, kK5120, stream);
            ds41_unfused_mxfp8_cast(d_mid1, d_fp8, d_sf, M, kK5120, 1e-4f, DS41_SF_LAYOUT_SFATOM, stream);
        }, stream, d_l2_flush, kL2Flush, true);

        // CUDA Graph replay timing (warm-L2 steady-state graph dispatch)
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        ds41_fused_hadamard128_mxfp8(d_in, d_suh, nullptr, nullptr, d_fp8, d_sf, M, kK5120, 1e-4f, DS41_SF_LAYOUT_SFATOM, stream);
        CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        double t_graph = bench_us([&]() { CUDA_CHECK(cudaGraphLaunch(exec, stream)); }, stream, d_l2_flush, kL2Flush, false);
        CUDA_CHECK(cudaGraphExecDestroy(exec));
        CUDA_CHECK(cudaGraphDestroy(graph));

        // Bytes moved by fused: read BF16 (2*M*K) + write FP8 (M*K) + write SF (M*K/32)
        double bytes = static_cast<double>(M) * kK5120 * (2.0 + 1.0 + 1.0 / 32.0);
        double gbs = (bytes / 1e9) / (t_fused * 1e-6);
        std::printf("%-6u | %12.1f | %12.1f | %9.2fx | %12.1f | %10.1f\n",
                    M, t_fused, t_unfused, t_unfused / t_fused, gbs, t_graph);
    }

    // ---- 2A2. b12x P8 Outer w13 prologue: x[M, 5120] -> H512 -> MXFP8 (SfAtom) ----
    std::printf("\n[A2] b12x P8 Outer (K=5120, SfAtom): Fused H512+MXFP8 vs Unfused (H512->BF16 + MXFP8) [Cold-L2]\n");
    std::printf("%-6s | %-12s | %-12s | %-10s | %-12s\n",
                "M", "Fused (us)", "Unfused (us)", "Speedup", "Fused GB/s");
    std::printf("-------+--------------+--------------+------------+-------------\n");
    for (uint32_t M : ms) {
        double t_fused = bench_us([&]() {
            ds41_fused_hadamard512_mxfp8(d_in, d_suh, nullptr, nullptr, nullptr, d_fp8, d_sf, M, kK5120, 1e-4f, DS41_SF_LAYOUT_SFATOM, stream);
        }, stream, d_l2_flush, kL2Flush, true);

        double t_unfused = bench_us([&]() {
            ds41_unfused_hadamard512_bf16(d_in, d_suh, nullptr, d_mid1, M, kK5120, stream);
            ds41_unfused_mxfp8_cast(d_mid1, d_fp8, d_sf, M, kK5120, 1e-4f, DS41_SF_LAYOUT_SFATOM, stream);
        }, stream, d_l2_flush, kL2Flush, true);

        double bytes = static_cast<double>(M) * kK5120 * (2.0 + 1.0 + 1.0 / 32.0);
        double gbs = (bytes / 1e9) / (t_fused * 1e-6);
        std::printf("%-6u | %12.1f | %12.1f | %9.2fx | %12.1f\n",
                    M, t_fused, t_unfused, t_unfused / t_fused, gbs);
    }

    // ---- 2B. w2 prologue: gate_up[M, 2*I] -> SwiGLU(±10)*rw -> H128 -> MXFP8 (BOTH I=1152 TP=2 and I=2304 full) ----
    for (uint32_t I : {kI1152, kI2304}) {
        std::printf("\n[B] w2 Prologue (I=%u, gate_up=[M,%u], SfAtom): Fused SwiGLU+H128+MXFP8 vs Unfused (3-stage & 2-stage) [Cold-L2]\n",
                    I, 2u * I);
        std::printf("%-6s | %-11s | %-11s | %-11s | %-10s | %-10s | %-10s\n",
                    "M", "Fused (us)", "2-Stg (us)", "3-Stg (us)", "vs 2-Stg", "vs 3-Stg", "Fused GB/s");
        std::printf("-------+-------------+-------------+-------------+------------+------------+-----------\n");
        for (uint32_t M : ms) {
            double t_fused = bench_us([&]() {
                ds41_fused_swiglu_hadamard128_mxfp8(
                    d_in, d_rw, d_suh, nullptr, nullptr, d_fp8, d_sf, M, I, 10.0f, 1e-4f, 0, DS41_SF_LAYOUT_SFATOM, stream);
            }, stream, d_l2_flush, kL2Flush, true);

            // 2-stage baseline: separate SwiGLU->BF16 + H128->MXFP8 (or moe_swiglu_cast + H128)
            double t_2stg = bench_us([&]() {
                ds41_unfused_swiglu_bf16(d_in, d_rw, d_mid1, M, I, 10.0f, stream);
                ds41_fused_hadamard128_mxfp8(d_mid1, d_suh, nullptr, nullptr, d_fp8, d_sf, M, I, 1e-4f, DS41_SF_LAYOUT_SFATOM, stream);
            }, stream, d_l2_flush, kL2Flush, true);

            // 3-stage naive baseline: SwiGLU->BF16 + H128->BF16 + MXFP8 cast
            double t_3stg = bench_us([&]() {
                ds41_unfused_swiglu_bf16(d_in, d_rw, d_mid1, M, I, 10.0f, stream);
                ds41_unfused_hadamard128_bf16(d_mid1, d_suh, d_mid2, M, I, stream);
                ds41_unfused_mxfp8_cast(d_mid2, d_fp8, d_sf, M, I, 1e-4f, DS41_SF_LAYOUT_SFATOM, stream);
            }, stream, d_l2_flush, kL2Flush, true);

            // Bytes moved by fused: read gate_up BF16 (4*M*I) + write FP8 (M*I) + write SF (M*I/32)
            double bytes = static_cast<double>(M) * I * (4.0 + 1.0 + 1.0 / 32.0);
            double gbs = (bytes / 1e9) / (t_fused * 1e-6);
            std::printf("%-6u | %11.1f | %11.1f | %11.1f | %9.2fx | %9.2fx | %10.1f\n",
                        M, t_fused, t_2stg, t_3stg, t_2stg / t_fused, t_3stg / t_fused, gbs);
        }
    }

    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_mid1));
    CUDA_CHECK(cudaFree(d_mid2));
    CUDA_CHECK(cudaFree(d_rw));
    CUDA_CHECK(cudaFree(d_suh));
    CUDA_CHECK(cudaFree(d_fp8));
    CUDA_CHECK(cudaFree(d_sf));
    CUDA_CHECK(cudaFree(d_l2_flush));
}

}  // namespace

int main() {
    verify_parity();
    run_benchmarks();
    std::printf("\nALL FUSED HADAMARD+SWIGLU+MXFP8 VERIFICATIONS & BENCHMARKS PASSED!\n");
    return 0;
}
