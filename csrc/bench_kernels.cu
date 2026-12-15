// SPDX-License-Identifier: Apache-2.0
// Standalone sm_121a GB10 bit-exactness verifier + hardware microbenchmark harness for:
//   1. e8m0_lut_unpack.cu (Mode-2 2-bit LUT + inline/overflow exception scatter -> 128x4 SfAtom)
//   2. uring_expert_io.cpp (io_uring + O_DIRECT -> CUDA-registered GB10 UMA zero-copy + GPU CRC32)

#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <numeric>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

#include "ds41epk2_format.h"
#include "e8m0_lut_unpack.h"
#include "uring_expert_io.h"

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

// ---------------------------------------------------------------------------
// Reference 128x4 SfAtom swizzle & Mode-2 packer (CPU ground truth)
// ---------------------------------------------------------------------------

inline uint32_t sf_atom_index_scalar(uint32_t m, uint32_t k_sf, uint32_t k_sf_cols) {
    uint32_t nc = (k_sf_cols + 3u) / 4u;
    uint32_t tile_id = (m / 128u) * nc + (k_sf / 4u);
    uint32_t r = m & 127u;
    uint32_t atom_off = (r & 31u) * 16u + (r >> 5) * 4u + (k_sf & 3u);
    return tile_id * 512u + atom_off;
}

std::vector<uint8_t> to_blocked_sf_atom_cpu(const uint8_t* raw, uint32_t rows, uint32_t cols) {
    uint32_t nr = (rows + 127u) / 128u;
    uint32_t nc = (cols + 3u) / 4u;
    std::vector<uint8_t> out(static_cast<size_t>(nr) * nc * 512u, 0u);
    for (uint32_t m = 0; m < rows; ++m) {
        for (uint32_t k = 0; k < cols; ++k) {
            out[sf_atom_index_scalar(m, k, cols)] = raw[static_cast<size_t>(m) * cols + k];
        }
    }
    return out;
}

struct PackedSf {
    std::vector<uint32_t> packed_u32;
    uint32_t lut_u32 = 0;
    std::vector<uint32_t> exc;
    std::vector<uint8_t> ref_swizzled;
};

PackedSf pack_mode2_cpu(const uint8_t* raw, uint32_t rows, uint32_t cols) {
    PackedSf res;
    res.ref_swizzled = to_blocked_sf_atom_cpu(raw, rows, cols);
    const size_t n = res.ref_swizzled.size();

    uint32_t counts[256] = {};
    for (uint8_t v : res.ref_swizzled) counts[v]++;

    std::vector<uint32_t> vals;
    for (uint32_t v = 0; v < 256; ++v) {
        if (counts[v] > 0) vals.push_back(v);
    }
    std::sort(vals.begin(), vals.end(), [&](uint32_t a, uint32_t b) {
        if (counts[a] != counts[b]) return counts[a] > counts[b];
        return a < b;
    });

    uint8_t lut[4] = {0, 0, 0, 0};
    uint8_t inv[256];
    std::memset(inv, 255, sizeof(inv));
    for (size_t i = 0; i < std::min<size_t>(4, vals.size()); ++i) {
        lut[i] = static_cast<uint8_t>(vals[i]);
        inv[vals[i]] = static_cast<uint8_t>(i);
    }
    res.lut_u32 = static_cast<uint32_t>(lut[0])
                | (static_cast<uint32_t>(lut[1]) << 8)
                | (static_cast<uint32_t>(lut[2]) << 16)
                | (static_cast<uint32_t>(lut[3]) << 24);

    res.packed_u32.assign(n / 16, 0u);
    for (size_t i = 0; i < n; ++i) {
        uint8_t v = res.ref_swizzled[i];
        uint8_t code = inv[v];
        if (code == 255) {
            res.exc.push_back((static_cast<uint32_t>(i) << 8) | static_cast<uint32_t>(v));
            code = 0;
        }
        res.packed_u32[i / 16] |= (static_cast<uint32_t>(code) << (2u * (i & 15u)));
    }
    return res;
}

void write_packed_into_record(
    uint8_t* rec,
    const PackedSf& w13,
    const PackedSf& w2,
    std::vector<uint32_t>& overflow_table,
    uint32_t& overflow_off_out)
{
    std::memset(rec + DS41EPK2_OFF_W13_SF2B, 0, DS41EPK2_RECORD_BYTES - DS41EPK2_OFF_W13_SF2B);
    std::memcpy(rec + DS41EPK2_OFF_W13_SF2B, w13.packed_u32.data(), DS41EPK2_SIZE_W13_SF2B);
    std::memcpy(rec + DS41EPK2_OFF_W2_SF2B, w2.packed_u32.data(), DS41EPK2_SIZE_W2_SF2B);

    uint32_t w13_in = std::min<uint32_t>(static_cast<uint32_t>(w13.exc.size()), DS41EPK2_INLINE_EXC_CAP);
    uint32_t rem = DS41EPK2_INLINE_EXC_CAP - w13_in;
    uint32_t w2_in = std::min<uint32_t>(static_cast<uint32_t>(w2.exc.size()), rem);

    uint32_t w13_ovf = static_cast<uint32_t>(w13.exc.size()) - w13_in;
    uint32_t w2_ovf = static_cast<uint32_t>(w2.exc.size()) - w2_in;

    auto* in_dst = reinterpret_cast<uint32_t*>(rec + DS41EPK2_OFF_INLINE_EXC);
    if (w13_in > 0) std::memcpy(in_dst, w13.exc.data(), w13_in * sizeof(uint32_t));
    if (w2_in > 0) std::memcpy(in_dst + w13_in, w2.exc.data(), w2_in * sizeof(uint32_t));

    overflow_off_out = static_cast<uint32_t>(overflow_table.size());
    if (w13_ovf > 0) {
        overflow_table.insert(overflow_table.end(), w13.exc.begin() + w13_in, w13.exc.end());
    }
    if (w2_ovf > 0) {
        overflow_table.insert(overflow_table.end(), w2.exc.begin() + w2_in, w2.exc.end());
    }

    auto* footer = reinterpret_cast<DS41ExpertScaleFooter*>(rec + DS41EPK2_OFF_FOOTER);
    footer->w13_lut_u32 = w13.lut_u32;
    footer->w2_lut_u32 = w2.lut_u32;
    footer->w13_n_exc = static_cast<uint16_t>(w13_in);
    footer->w2_n_exc = static_cast<uint16_t>(w2_in);
    footer->scale_mode = 2;
    footer->w13_overflow_n_exc = w13_ovf;
    footer->w2_overflow_n_exc = w2_ovf;
}

// ---------------------------------------------------------------------------
// GPU-Side Zero-Copy Checksum Kernel (verifies NVMe O_DIRECT -> GB10 UMA)
// Uses standard IEEE 802.3 CRC32 (exact match to zlib.crc32 / CPU reference)
// ---------------------------------------------------------------------------

__constant__ uint32_t c_crc32_tab[256];

void init_crc32_table(uint32_t host_tab[256]) {
    for (uint32_t i = 0; i < 256; ++i) {
        uint32_t c = i;
        for (int k = 0; k < 8; ++k) {
            c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
        }
        host_tab[i] = c;
    }
    CUDA_CHECK(cudaMemcpyToSymbol(c_crc32_tab, host_tab, 256 * sizeof(uint32_t)));
}

uint32_t crc32_cpu(const uint8_t* data, size_t len, const uint32_t tab[256]) {
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        c = tab[(c ^ data[i]) & 0xFFu] ^ (c >> 8);
    }
    return c ^ 0xFFFFFFFFu;
}

// Each block computes CRC32 over one record via 64-byte striped FNV/XOR-mix + exact per-record CRC32.
// To compute exact IEEE CRC32 quickly on GPU for every record: 1 thread per 4 KiB page computes
// page CRC32, then block reduces/verifies exact byte-for-byte per-page CRCs!
__global__ void gpu_page_crc32_kernel(
    const uint8_t* __restrict__ base_ptr,
    size_t record_stride,
    uint32_t num_records,
    uint32_t pages_per_record,
    uint32_t* __restrict__ out_record_xor_crc)
{
    const uint32_t r = blockIdx.x;
    if (r >= num_records) return;

    __shared__ uint32_t s_acc[256];
    const uint8_t* rec = base_ptr + static_cast<size_t>(r) * record_stride;
    uint32_t local_hash = 0;

    for (uint32_t p = threadIdx.x; p < pages_per_record; p += blockDim.x) {
        const uint8_t* page = rec + static_cast<size_t>(p) * 4096ull;
        uint32_t c = 0xFFFFFFFFu;
        for (uint32_t i = 0; i < 4096u; ++i) {
            c = c_crc32_tab[(c ^ page[i]) & 0xFFu] ^ (c >> 8);
        }
        c ^= 0xFFFFFFFFu;
        // Mix page index into hash so page swaps cannot collide
        local_hash ^= (c + 0x9E3779B9u * (p + 1u));
    }
    s_acc[threadIdx.x] = local_hash;
    __syncthreads();
    for (uint32_t s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) s_acc[threadIdx.x] ^= s_acc[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        out_record_xor_crc[r] = s_acc[0];
    }
}

uint32_t cpu_page_xor_crc32(const uint8_t* rec, uint32_t pages_per_record, const uint32_t tab[256]) {
    uint32_t acc = 0;
    for (uint32_t p = 0; p < pages_per_record; ++p) {
        uint32_t c = crc32_cpu(rec + static_cast<size_t>(p) * 4096ull, 4096u, tab);
        acc ^= (c + 0x9E3779B9u * (p + 1u));
    }
    return acc;
}

// ---------------------------------------------------------------------------
// Test 1 & Benchmark 1: e8m0_lut_unpack.cu
// ---------------------------------------------------------------------------

void run_e8m0_verify_and_bench(bool light_mode) {
    std::printf("\n======================================================================\n");
    std::printf("1. E8M0 Mode-2 2-bit LUT -> 128x4 SfAtom CUDA Verification & Benchmark\n");
    std::printf("======================================================================\n");

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("Device: %s (SM %d.%d, %d SMs, L2 %.1f MiB)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                prop.l2CacheSize / (1024.0 * 1024.0));

    // ---- 1A. Bit-exact verification across 4 distinct regimes (0 exc, realistic exc, high inline exc, overflow exc!) ----
    constexpr uint32_t kNumVerify = 4;
    std::mt19937 rng(1214);
    std::vector<PackedSf> w13_list(kNumVerify), w2_list(kNumVerify);
    std::vector<uint32_t> overflow_table;
    std::vector<uint32_t> overflow_offsets(kNumVerify, 0u);

    DS41UmaBuffer verify_pool{};
    int rc = ds41_uma_alloc(static_cast<size_t>(kNumVerify) * DS41EPK2_RECORD_BYTES, 1, &verify_pool);
    if (rc != 0) {
        std::fprintf(stderr, "ds41_uma_alloc failed for verify_pool: %d\n", rc);
        std::exit(1);
    }

    auto fill_scales = [&](uint32_t regime, uint32_t n) -> std::vector<uint8_t> {
        std::vector<uint8_t> v(n);
        if (regime == 0) {
            // Pure 4-value (0 exceptions)
            const uint8_t exps[4] = {119, 120, 121, 122};
            for (uint32_t i = 0; i < n; ++i) v[i] = exps[rng() & 3u];
        } else if (regime == 1) {
            // Realistic DeepSeek-V4.1-Flash-1214 distribution (10 exponents, ~0.05% rare outliers -> ~10..200 inline exc)
            const uint8_t exps[10] = {120, 121, 119, 122, 118, 123, 117, 116, 124, 115};
            std::discrete_distribution<int> dist({65000, 34500, 300, 100, 50, 30, 10, 5, 3, 2});
            for (uint32_t i = 0; i < n; ++i) v[i] = exps[dist(rng)];
        } else if (regime == 2) {
            // Adversarial near-capacity inline exceptions (~500 in w13 + ~500 in w2 = ~1,000 <= 1,264)
            const uint8_t base[4] = {120, 121, 119, 122};
            for (uint32_t i = 0; i < n; ++i) v[i] = base[rng() & 3u];
            for (uint32_t k = 0; k < 500; ++k) {
                uint32_t pos = rng() % n;
                v[pos] = static_cast<uint8_t>(130 + (k % 100));
            }
        } else {
            // Extreme adversarial: uniform across ALL 256 byte values -> ~362K overflow exceptions!
            for (uint32_t i = 0; i < n; ++i) v[i] = static_cast<uint8_t>(rng() & 0xFFu);
        }
        return v;
    };

    for (uint32_t e = 0; e < kNumVerify; ++e) {
        auto raw13 = fill_scales(e, DS41EPK2_W13_SF_ELEMS);
        auto raw2 = fill_scales(e, DS41EPK2_W2_SF_ELEMS);
        w13_list[e] = pack_mode2_cpu(raw13.data(), DS41EPK2_W13_ROWS, DS41EPK2_W13_SF_COLS);
        w2_list[e] = pack_mode2_cpu(raw2.data(), DS41EPK2_W2_ROWS, DS41EPK2_W2_SF_COLS);
        uint8_t* rec = static_cast<uint8_t*>(verify_pool.host_ptr) + static_cast<size_t>(e) * DS41EPK2_RECORD_BYTES;
        write_packed_into_record(rec, w13_list[e], w2_list[e], overflow_table, overflow_offsets[e]);
        std::printf("  Verify expert %u: w13_exc=%zu, w2_exc=%zu\n", e, w13_list[e].exc.size(), w2_list[e].exc.size());
    }

    // Prepare device pointer table, overflow table, and scratchpads
    std::vector<const uint8_t*> h_ptrs(kNumVerify);
    for (uint32_t e = 0; e < kNumVerify; ++e) {
        h_ptrs[e] = static_cast<const uint8_t*>(verify_pool.device_ptr) + static_cast<size_t>(e) * DS41EPK2_RECORD_BYTES;
    }
    const uint8_t** d_ptrs = nullptr;
    uint32_t* d_ovf_tbl = nullptr;
    uint32_t* d_ovf_off = nullptr;
    uint8_t* d_w13 = nullptr;
    uint8_t* d_w2 = nullptr;
    int32_t* d_slots = nullptr;

    CUDA_CHECK(cudaMalloc(&d_ptrs, kNumVerify * sizeof(uint8_t*)));
    CUDA_CHECK(cudaMemcpy(d_ptrs, h_ptrs.data(), kNumVerify * sizeof(uint8_t*), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_ovf_tbl, std::max<size_t>(1, overflow_table.size()) * sizeof(uint32_t)));
    if (!overflow_table.empty()) {
        CUDA_CHECK(cudaMemcpy(d_ovf_tbl, overflow_table.data(), overflow_table.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaMalloc(&d_ovf_off, kNumVerify * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemcpy(d_ovf_off, overflow_offsets.data(), kNumVerify * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_w13, static_cast<size_t>(kNumVerify) * DS41EPK2_W13_SF_ELEMS));
    CUDA_CHECK(cudaMalloc(&d_w2, static_cast<size_t>(kNumVerify) * DS41EPK2_W2_SF_ELEMS));

    std::vector<uint8_t> h_w13(static_cast<size_t>(kNumVerify) * DS41EPK2_W13_SF_ELEMS);
    std::vector<uint8_t> h_w2(static_cast<size_t>(kNumVerify) * DS41EPK2_W2_SF_ELEMS);

    auto check_outputs = [&](const char* label, const std::vector<int32_t>& map_idx) {
        CUDA_CHECK(cudaMemcpy(h_w13.data(), d_w13, h_w13.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_w2.data(), d_w2, h_w2.size(), cudaMemcpyDeviceToHost));
        for (uint32_t i = 0; i < kNumVerify; ++i) {
            int32_t src = map_idx[i];
            if (src < 0) continue;
            if (std::memcmp(h_w13.data() + static_cast<size_t>(i) * DS41EPK2_W13_SF_ELEMS,
                            w13_list[src].ref_swizzled.data(), DS41EPK2_W13_SF_ELEMS) != 0) {
                std::fprintf(stderr, "[FAIL] %s w13 mismatch at idx=%u (src=%d)\n", label, i, src);
                std::exit(1);
            }
            if (std::memcmp(h_w2.data() + static_cast<size_t>(i) * DS41EPK2_W2_SF_ELEMS,
                            w2_list[src].ref_swizzled.data(), DS41EPK2_W2_SF_ELEMS) != 0) {
                std::fprintf(stderr, "[FAIL] %s w2 mismatch at idx=%u (src=%d)\n", label, i, src);
                std::exit(1);
            }
        }
        std::printf("  [PASS] %-34s 100.000%% bit-exact (%u experts incl. 0/inline/overflow exc)\n", label, kNumVerify);
    };

    cudaStream_t side_stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&side_stream, cudaStreamNonBlocking));

    // Variant 1: Separate single-matrix API
    CUDA_CHECK(cudaMemset(d_w13, 0xAA, h_w13.size()));
    CUDA_CHECK(cudaMemset(d_w2, 0xAA, h_w2.size()));
    CUDA_CHECK(static_cast<cudaError_t>(ds41_unpack_e8m0_mode2_sfatom(
        d_ptrs, d_w13, kNumVerify, DS41EPK2_OFF_W13_SF2B, DS41EPK2_W13_SF2B_U32, 0, d_ovf_tbl, d_ovf_off, side_stream)));
    CUDA_CHECK(static_cast<cudaError_t>(ds41_unpack_e8m0_mode2_sfatom(
        d_ptrs, d_w2, kNumVerify, DS41EPK2_OFF_W2_SF2B, DS41EPK2_W2_SF2B_U32, 1, d_ovf_tbl, d_ovf_off, side_stream)));
    CUDA_CHECK(cudaStreamSynchronize(side_stream));
    check_outputs("separate_sfatom (w13 + w2)", {0, 1, 2, 3});

    // Variant 2: Fused w13+w2
    CUDA_CHECK(cudaMemset(d_w13, 0x55, h_w13.size()));
    CUDA_CHECK(cudaMemset(d_w2, 0x55, h_w2.size()));
    CUDA_CHECK(static_cast<cudaError_t>(ds41_unpack_e8m0_mode2_w13_w2(
        d_ptrs, d_w13, d_w2, kNumVerify, d_ovf_tbl, d_ovf_off, side_stream)));
    CUDA_CHECK(cudaStreamSynchronize(side_stream));
    check_outputs("fused_w13_w2 (16B/thr)", {0, 1, 2, 3});

    // Variant 3: Fused w13+w2 vec2
    CUDA_CHECK(cudaMemset(d_w13, 0x33, h_w13.size()));
    CUDA_CHECK(cudaMemset(d_w2, 0x33, h_w2.size()));
    CUDA_CHECK(static_cast<cudaError_t>(ds41_unpack_e8m0_mode2_w13_w2_vec2(
        d_ptrs, d_w13, d_w2, kNumVerify, d_ovf_tbl, d_ovf_off, side_stream)));
    CUDA_CHECK(cudaStreamSynchronize(side_stream));
    check_outputs("fused_w13_w2_vec2 (32B/thr)", {0, 1, 2, 3});

    // Variant 4: CUDA-Graph-friendly Slot-ID indexed (shuffled + negative padded slot!)
    std::vector<int32_t> h_slots = {3, -1, 1, 0};
    std::vector<uint32_t> h_ovf_slots = {overflow_offsets[3], 0u, overflow_offsets[1], overflow_offsets[0]};
    CUDA_CHECK(cudaMalloc(&d_slots, kNumVerify * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(d_slots, h_slots.data(), kNumVerify * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ovf_off, h_ovf_slots.data(), kNumVerify * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_w13, 0x77, h_w13.size()));
    CUDA_CHECK(cudaMemset(d_w2, 0x77, h_w2.size()));
    CUDA_CHECK(static_cast<cudaError_t>(ds41_unpack_e8m0_mode2_slots_w13_w2(
        static_cast<const uint8_t*>(verify_pool.device_ptr), DS41EPK2_RECORD_BYTES,
        d_slots, d_w13, d_w2, kNumVerify, d_ovf_tbl, d_ovf_off, side_stream)));
    CUDA_CHECK(cudaStreamSynchronize(side_stream));
    check_outputs("slots_w13_w2 (shuffled + -1 pad)", h_slots);
    // Verify negative slot left sentinel bytes untouched
    if (h_w13[1 * DS41EPK2_W13_SF_ELEMS] != 0x77 || h_w2[1 * DS41EPK2_W2_SF_ELEMS] != 0x77) {
        std::fprintf(stderr, "[FAIL] negative slot -1 modified output scratchpad!\n");
        std::exit(1);
    }

    CUDA_CHECK(cudaFree(d_ptrs));
    CUDA_CHECK(cudaFree(d_ovf_tbl));
    CUDA_CHECK(cudaFree(d_ovf_off));
    CUDA_CHECK(cudaFree(d_w13));
    CUDA_CHECK(cudaFree(d_w2));
    CUDA_CHECK(cudaFree(d_slots));
    ds41_uma_free(&verify_pool);

    // ---- 1B. Hardware Latency Microbenchmark (E_act = 6, 48, 192, 384) ----
    // Allocate distinct records so L2 cache never artificially boosts DRAM bandwidth!
    // In light_mode (< 512 MiB), cap unique pool records to 24 (~206 MiB); otherwise full 384 (~3.29 GiB).
    const uint32_t pool_records = light_mode ? 24u : 384u;
    const uint32_t max_e_act = 384u;
    std::printf("\nBenchmarking GB10 sm_121a unpack (pool=%u unique records = %.2f GiB, scratchpad=%.1f MiB):\n",
                pool_records,
                (static_cast<double>(pool_records) * DS41EPK2_RECORD_BYTES) / (1024.0 * 1024.0 * 1024.0),
                (static_cast<double>(max_e_act) * (DS41EPK2_W13_SF_ELEMS + DS41EPK2_W2_SF_ELEMS)) / (1024.0 * 1024.0));

    DS41UmaBuffer bench_pool{};
    rc = ds41_uma_alloc(static_cast<size_t>(pool_records) * DS41EPK2_RECORD_BYTES, 1, &bench_pool);
    if (rc != 0) {
        std::fprintf(stderr, "ds41_uma_alloc failed for bench_pool: %d\n", rc);
        std::exit(1);
    }

    // Populate realistic E8M0 scale sections + ~20 inline exceptions per expert
    for (uint32_t i = 0; i < pool_records; ++i) {
        uint8_t* rec = static_cast<uint8_t*>(bench_pool.host_ptr) + static_cast<size_t>(i) * DS41EPK2_RECORD_BYTES;
        auto* sf13 = reinterpret_cast<uint32_t*>(rec + DS41EPK2_OFF_W13_SF2B);
        auto* sf2  = reinterpret_cast<uint32_t*>(rec + DS41EPK2_OFF_W2_SF2B);
        for (uint32_t j = 0; j < DS41EPK2_W13_SF2B_U32; ++j) sf13[j] = (i * 2654435761u) ^ (j * 0x55555555u);
        for (uint32_t j = 0; j < DS41EPK2_W2_SF2B_U32; ++j) sf2[j] = (i * 2246822519u) ^ (j * 0xAAAAAAAAu);
        auto* f = reinterpret_cast<DS41ExpertScaleFooter*>(rec + DS41EPK2_OFF_FOOTER);
        std::memset(f, 0, sizeof(*f));
        f->w13_lut_u32 = 0x7A797877u;
        f->w2_lut_u32 = 0x7B7A7978u;
        f->w13_n_exc = 16;
        f->w2_n_exc = 8;
        f->scale_mode = 2;
        auto* exc = reinterpret_cast<uint32_t*>(rec + DS41EPK2_OFF_INLINE_EXC);
        for (uint32_t k = 0; k < 16; ++k) exc[k] = ((k * 1021u) << 8) | 125u;
        for (uint32_t k = 0; k < 8; ++k) exc[16 + k] = ((k * 1009u) << 8) | 126u;
    }

    std::vector<const uint8_t*> b_ptrs(max_e_act);
    std::vector<int32_t> b_slots(max_e_act);
    for (uint32_t i = 0; i < max_e_act; ++i) {
        uint32_t s = i % pool_records;
        b_ptrs[i] = static_cast<const uint8_t*>(bench_pool.device_ptr) + static_cast<size_t>(s) * DS41EPK2_RECORD_BYTES;
        b_slots[i] = static_cast<int32_t>(s);
    }

    CUDA_CHECK(cudaMalloc(&d_ptrs, max_e_act * sizeof(uint8_t*)));
    CUDA_CHECK(cudaMemcpy(d_ptrs, b_ptrs.data(), max_e_act * sizeof(uint8_t*), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_slots, max_e_act * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(d_slots, b_slots.data(), max_e_act * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_w13, static_cast<size_t>(max_e_act) * DS41EPK2_W13_SF_ELEMS));
    CUDA_CHECK(cudaMalloc(&d_w2, static_cast<size_t>(max_e_act) * DS41EPK2_W2_SF_ELEMS));

    // L2 cache flush buffer (64 MiB > GB10's 24 MiB L2) for cold-L2 measurements
    uint8_t* d_l2_flush = nullptr;
    constexpr size_t kL2FlushBytes = 64ull * 1024 * 1024;
    CUDA_CHECK(cudaMalloc(&d_l2_flush, kL2FlushBytes));

    cudaEvent_t ev_start, ev_stop;
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_stop));

    const uint32_t e_acts[] = {6u, 48u, 192u, 384u};
    const char* regimes[] = {"c=1 ", "c=8 ", "c=32", "c=64"};

    std::printf("%-10s | %-12s | %-12s | %-12s | %-12s | %-10s | %-10s\n",
                "E_act", "Sep (us)", "Fused16 (us)", "Vec32 (us)", "Slots (us)", "Traffic MB", "Eff GB/s");
    std::printf("-----------+--------------+--------------+--------------+--------------+------------+-----------\n");

    auto time_variant = [&](int variant, uint32_t e_act, bool flush_l2) -> double {
        constexpr int kWarmup = 10;
        constexpr int kIters = 50;
        auto launch = [&]() {
            if (variant == 0) {
                ds41_unpack_e8m0_mode2_sfatom(d_ptrs, d_w13, e_act, DS41EPK2_OFF_W13_SF2B, DS41EPK2_W13_SF2B_U32, 0, nullptr, nullptr, side_stream);
                ds41_unpack_e8m0_mode2_sfatom(d_ptrs, d_w2, e_act, DS41EPK2_OFF_W2_SF2B, DS41EPK2_W2_SF2B_U32, 1, nullptr, nullptr, side_stream);
            } else if (variant == 1) {
                ds41_unpack_e8m0_mode2_w13_w2(d_ptrs, d_w13, d_w2, e_act, nullptr, nullptr, side_stream);
            } else if (variant == 2) {
                ds41_unpack_e8m0_mode2_w13_w2_vec2(d_ptrs, d_w13, d_w2, e_act, nullptr, nullptr, side_stream);
            } else {
                ds41_unpack_e8m0_mode2_slots_w13_w2(
                    static_cast<const uint8_t*>(bench_pool.device_ptr), DS41EPK2_RECORD_BYTES,
                    d_slots, d_w13, d_w2, e_act, nullptr, nullptr, side_stream);
            }
        };
        for (int i = 0; i < kWarmup; ++i) launch();
        CUDA_CHECK(cudaStreamSynchronize(side_stream));

        std::vector<double> times_us;
        times_us.reserve(kIters);
        for (int i = 0; i < kIters; ++i) {
            if (flush_l2) {
                CUDA_CHECK(cudaMemsetAsync(d_l2_flush, i & 0xFF, kL2FlushBytes, side_stream));
            }
            CUDA_CHECK(cudaEventRecord(ev_start, side_stream));
            launch();
            CUDA_CHECK(cudaEventRecord(ev_stop, side_stream));
            CUDA_CHECK(cudaEventSynchronize(ev_stop));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_stop));
            times_us.push_back(static_cast<double>(ms) * 1000.0);
        }
        std::sort(times_us.begin(), times_us.end());
        return times_us[kIters / 2];  // median
    };

    for (int idx = 0; idx < 4; ++idx) {
        uint32_t e_act = e_acts[idx];
        // Traffic = 0.25x read + 1.0x write = 1.25 * (368640 + 184320) = 691,200 B/expert
        double traffic_bytes = static_cast<double>(e_act) * (DS41EPK2_W13_SF_ELEMS + DS41EPK2_W2_SF_ELEMS) * 1.25;
        double t_sep   = time_variant(0, e_act, true);
        double t_f16   = time_variant(1, e_act, true);
        double t_vec32 = time_variant(2, e_act, true);
        double t_slots = time_variant(3, e_act, true);
        double best_us = std::min({t_sep, t_f16, t_vec32, t_slots});
        double eff_gbs = (traffic_bytes / 1e9) / (best_us * 1e-6);
        std::printf("%3u (%s) | %12.1f | %12.1f | %12.1f | %12.1f | %10.2f | %10.1f\n",
                    e_act, regimes[idx], t_sep, t_f16, t_vec32, t_slots, traffic_bytes / 1e6, eff_gbs);
    }

    CUDA_CHECK(cudaEventDestroy(ev_start));
    CUDA_CHECK(cudaEventDestroy(ev_stop));
    CUDA_CHECK(cudaStreamDestroy(side_stream));
    CUDA_CHECK(cudaFree(d_l2_flush));
    CUDA_CHECK(cudaFree(d_ptrs));
    CUDA_CHECK(cudaFree(d_slots));
    CUDA_CHECK(cudaFree(d_w13));
    CUDA_CHECK(cudaFree(d_w2));
    ds41_uma_free(&bench_pool);
}

// ---------------------------------------------------------------------------
// Test 2 & Benchmark 2: uring_expert_io.cpp + GPU Zero-Copy CRC32
// ---------------------------------------------------------------------------

void run_uring_io_verify_and_bench(const std::string& io_file_path, uint32_t num_records, bool keep_file) {
    std::printf("\n======================================================================\n");
    std::printf("2. io_uring + O_DIRECT -> CUDA-Registered GB10 UMA Zero-Copy Benchmark\n");
    std::printf("======================================================================\n");
    std::printf("io_uring backend: %s (kind=%d)\n",
                ds41_io_backend_kind() == 1 ? "liburing" : (ds41_io_backend_kind() == 2 ? "raw Linux syscalls" : "fallback"),
                ds41_io_backend_kind());

    uint32_t crc_tab[256];
    init_crc32_table(crc_tab);

    const uint64_t data_offset = DS41EPK2_DATA_OFFSET;
    const uint32_t rec_bytes = DS41EPK2_RECORD_BYTES;
    const uint32_t pages_per_rec = rec_bytes / 4096u;
    const uint64_t total_file_bytes = data_offset + static_cast<uint64_t>(num_records) * rec_bytes;

    std::printf("Creating temporary %u-record test file (%.2f GiB) at %s ...\n",
                num_records, total_file_bytes / 1073741824.0, io_file_path.c_str());

    // Generate deterministic unique per-record data & expected page-XOR CRC32s
    int wfd = ::open(io_file_path.c_str(), O_CREAT | O_TRUNC | O_RDWR, 0644);
    if (wfd < 0) {
        perror("open test io file");
        std::exit(1);
    }

    std::vector<uint8_t> hdr_pad(data_offset, 0u);
    std::memcpy(hdr_pad.data(), DS41EPK2_MAGIC, 8);
    if (::pwrite(wfd, hdr_pad.data(), hdr_pad.size(), 0) != static_cast<ssize_t>(hdr_pad.size())) {
        perror("pwrite header");
        std::exit(1);
    }

    std::vector<uint8_t> rec_buf(rec_bytes);
    std::vector<uint32_t> expected_crcs(num_records, 0u);
    // Keep 64 exact byte slices for Engram random lookup verification
    struct EngramSample {
        uint64_t offset;
        uint32_t len;
        uint32_t crc;
    };
    std::vector<EngramSample> engram_samples;

    auto t_gen0 = std::chrono::steady_clock::now();
    for (uint32_t r = 0; r < num_records; ++r) {
        // Fill every 4 KiB page with distinct deterministic words (fast to generate, impossible to alias)
        auto* words = reinterpret_cast<uint64_t*>(rec_buf.data());
        const size_t n_words = rec_bytes / sizeof(uint64_t);
        uint64_t state = 0x9E3779B97F4A7C15ull ^ (static_cast<uint64_t>(r + 1) * 0xBF58476D1CE4E5B9ull);
        for (size_t w = 0; w < n_words; ++w) {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            words[w] = state * 0x2545F4914F6CDD1Dull;
        }
        expected_crcs[r] = cpu_page_xor_crc32(rec_buf.data(), pages_per_rec, crc_tab);

        uint64_t foff = data_offset + static_cast<uint64_t>(r) * rec_bytes;
        ssize_t written = 0;
        while (written < static_cast<ssize_t>(rec_bytes)) {
            ssize_t n = ::pwrite(wfd, rec_buf.data() + written, rec_bytes - written, static_cast<off_t>(foff + written));
            if (n <= 0) {
                perror("pwrite record");
                std::exit(1);
            }
            written += n;
        }
        if (r < 64) {
            // Unaligned Engram-like lookup (12,672 B at offset + 333 B)
            uint32_t rel = 333u + (r * 137u) % 4096u;
            uint32_t len = 12672u;
            engram_samples.push_back(EngramSample{foff + rel, len, crc32_cpu(rec_buf.data() + rel, len, crc_tab)});
        }
        if ((r + 1) % 32 == 0) {
            ::fdatasync(wfd);
#ifdef POSIX_FADV_DONTNEED
            ::posix_fadvise(wfd, 0, 0, POSIX_FADV_DONTNEED);
#endif
        }
    }
    ::fdatasync(wfd);
#ifdef POSIX_FADV_DONTNEED
    ::posix_fadvise(wfd, 0, 0, POSIX_FADV_DONTNEED);
#endif
    ::close(wfd);
    double gen_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_gen0).count();
    std::printf("  Generated & flushed %u records (%.2f GiB) in %.2f s (page cache evicted).\n",
                num_records, total_file_bytes / 1073741824.0, gen_s);

    // Allocate CUDA-registered GB10 UMA destination buffer for ALL `num_records` (or up to 128 records = ~1.07 GiB)
    const uint32_t batch_n = std::min<uint32_t>(num_records, 128u);
    DS41UmaBuffer uma_buf{};
    int rc = ds41_uma_alloc(static_cast<size_t>(batch_n) * rec_bytes, 1, &uma_buf);
    if (rc != 0) {
        std::fprintf(stderr, "ds41_uma_alloc failed (%d)\n", rc);
        std::exit(1);
    }
    std::printf("  Allocated CUDA-registered GB10 UMA buffer: %.2f MiB (host_ptr=%p, dev_ptr=%p, same=%s)\n",
                uma_buf.allocated_bytes / (1024.0 * 1024.0), uma_buf.host_ptr, uma_buf.device_ptr,
                (uma_buf.host_ptr == uma_buf.device_ptr) ? "YES (zero-copy UVA)" : "mapped");

    // Prepare pseudo-random permutation of record IDs (simulating cold-expert random misses)
    std::vector<uint32_t> perm_ids(num_records);
    std::iota(perm_ids.begin(), perm_ids.end(), 0u);
    std::mt19937 rng(42);
    std::shuffle(perm_ids.begin(), perm_ids.end(), rng);
    perm_ids.resize(batch_n);

    std::vector<void*> dst_ptrs(batch_n);
    for (uint32_t i = 0; i < batch_n; ++i) {
        dst_ptrs[i] = static_cast<uint8_t*>(uma_buf.host_ptr) + static_cast<size_t>(i) * rec_bytes;
    }

    uint32_t* d_gpu_crcs = nullptr;
    CUDA_CHECK(cudaMalloc(&d_gpu_crcs, batch_n * sizeof(uint32_t)));
    std::vector<uint32_t> h_gpu_crcs(batch_n, 0u);

    // ---- 2A. QD Sweep (QD = 1, 2, 4, 8, 16) Random 8.57 MiB O_DIRECT -> CUDA-Registered UMA ----
    std::printf("\nO_DIRECT io_uring Cold-Expert Batch Read (%.2f MiB = %u x 8.57 MiB random records -> GB10 UMA):\n",
                (static_cast<double>(batch_n) * rec_bytes) / (1024.0 * 1024.0), batch_n);
    std::printf("%-6s | %-12s | %-12s | %-12s | %-18s\n", "QD", "Time (ms)", "BW (GiB/s)", "BW (GB/s)", "GPU Zero-Copy CRC");
    std::printf("-------+--------------+--------------+--------------+-------------------\n");

    const uint32_t qds[] = {1u, 2u, 4u, 8u, 16u};
    for (uint32_t qd : qds) {
        // Poison first byte of every slot before reading so stale data can NEVER pass
        for (uint32_t i = 0; i < batch_n; ++i) {
            static_cast<uint8_t*>(dst_ptrs[i])[0] ^= 0xFFu;
        }
        DS41UringReader* rdr = ds41_uring_reader_open(io_file_path.c_str(), 1, qd, "5-9,15-19");
        if (!rdr) {
            std::fprintf(stderr, "ds41_uring_reader_open failed at QD=%u\n", qd);
            std::exit(1);
        }
        DS41IoStats st{};
        rc = ds41_uring_read_records(rdr, data_offset, rec_bytes, perm_ids.data(), dst_ptrs.data(), batch_n, &st);
        ds41_uring_reader_close(rdr);
        if (rc != 0) {
            std::fprintf(stderr, "ds41_uring_read_records failed at QD=%u: rc=%d\n", qd, rc);
            std::exit(1);
        }

        // Verify ZERO-COPY directly from GPU on uma_buf.device_ptr!
        gpu_page_crc32_kernel<<<batch_n, 256>>>(
            static_cast<const uint8_t*>(uma_buf.device_ptr), rec_bytes, batch_n, pages_per_rec, d_gpu_crcs);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_gpu_crcs.data(), d_gpu_crcs, batch_n * sizeof(uint32_t), cudaMemcpyDeviceToHost));

        uint32_t mismatches = 0;
        for (uint32_t i = 0; i < batch_n; ++i) {
            if (h_gpu_crcs[i] != expected_crcs[perm_ids[i]]) mismatches++;
        }
        if (mismatches != 0) {
            std::fprintf(stderr, "[FAIL] GPU zero-copy CRC mismatch at QD=%u: %u/%u failed!\n", qd, mismatches, batch_n);
            std::exit(1);
        }

        double bw_gbs = (static_cast<double>(st.bytes_read) / 1e9) / (st.elapsed_us * 1e-6);
        std::printf("QD=%-3u | %12.2f | %12.2f | %12.2f | PASS (%u/%u)\n",
                    qd, st.elapsed_us / 1000.0, st.bandwidth_gibs, bw_gbs, batch_n, batch_n);
    }

    // ---- 2B. Layer-(L+1) Double-Buffered Sequential Cold-Set Streaming Ring (Grace Big Cores) ----
    const uint32_t layer_cold_n = std::min<uint32_t>(num_records / 2u, 64u);
    const size_t layer_bytes = static_cast<size_t>(layer_cold_n) * rec_bytes;
    DS41LayerStreamRing* ring = ds41_layer_ring_create(io_file_path.c_str(), layer_bytes, 4u, 1, 1, "5-9,15-19");
    if (!ring) {
        std::fprintf(stderr, "ds41_layer_ring_create failed!\n");
        std::exit(1);
    }
    std::printf("\nLayer-(L+1) Double-Buffered Streaming Ring (2 x %.1f MiB UMA slots, QD=4, CPUSET=5-9,15-19):\n",
                layer_bytes / (1024.0 * 1024.0));

    // Pipeline 4 consecutive layer extents across buf[0] and buf[1] with GPU CRC verification overlapping L+1 read!
    uint32_t* d_ring_crcs = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ring_crcs, layer_cold_n * sizeof(uint32_t)));
    std::vector<uint32_t> h_ring_crcs(layer_cold_n);

    uint32_t layer_starts[4] = {0u, layer_cold_n, 0u, layer_cold_n};
    auto t_pipe0 = std::chrono::steady_clock::now();
    // Prefetch Layer 0 into slot 0
    rc = ds41_layer_ring_submit_extent(ring, 0, data_offset + static_cast<uint64_t>(layer_starts[0]) * rec_bytes, layer_bytes, rec_bytes);
    if (rc != 0) { std::fprintf(stderr, "ring submit 0 failed: %d\n", rc); std::exit(1); }

    double sum_gibs = 0.0;
    for (int L = 0; L < 4; ++L) {
        int cur_slot = L & 1;
        int next_slot = (L + 1) & 1;
        DS41IoStats st{};
        rc = ds41_layer_ring_wait(ring, cur_slot, &st);
        if (rc != 0) { std::fprintf(stderr, "ring wait L=%d failed: %d\n", L, rc); std::exit(1); }
        sum_gibs += st.bandwidth_gibs;

        // Immediately kick off L+1 on the opposite slot while GPU verifies Layer L!
        if (L + 1 < 4) {
            rc = ds41_layer_ring_submit_extent(
                ring, next_slot,
                data_offset + static_cast<uint64_t>(layer_starts[L + 1]) * rec_bytes,
                layer_bytes, rec_bytes);
            if (rc != 0) { std::fprintf(stderr, "ring submit L+1 failed: %d\n", rc); std::exit(1); }
        }

        const uint8_t* dev_slot = static_cast<const uint8_t*>(ds41_layer_ring_slot_dev_ptr(ring, cur_slot));
        gpu_page_crc32_kernel<<<layer_cold_n, 256>>>(dev_slot, rec_bytes, layer_cold_n, pages_per_rec, d_ring_crcs);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_ring_crcs.data(), d_ring_crcs, layer_cold_n * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        for (uint32_t i = 0; i < layer_cold_n; ++i) {
            if (h_ring_crcs[i] != expected_crcs[layer_starts[L] + i]) {
                std::fprintf(stderr, "[FAIL] Layer ring L=%d slot=%d rec=%u GPU CRC mismatch!\n", L, cur_slot, i);
                std::exit(1);
            }
        }
        std::printf("  Layer %d (slot %d): %.1f MiB in %.2f ms -> %.2f GiB/s | GPU zero-copy CRC PASS\n",
                    L, cur_slot, st.bytes_read / (1024.0 * 1024.0), st.elapsed_us / 1000.0, st.bandwidth_gibs);
    }
    double pipe_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pipe0).count();
    std::printf("  4-layer overlapped pipeline total wall: %.2f ms (avg slot BW: %.2f GiB/s)\n", pipe_ms, sum_gibs / 4.0);

    CUDA_CHECK(cudaFree(d_ring_crcs));
    ds41_layer_ring_destroy(ring);

    // ---- 2C. Batched Engram Lookup Verification & Microbenchmark (unaligned 12,672 B + aligned 16 KiB) ----
    std::printf("\nBatched Engram Lookup (64 x 12,672 B unaligned rows + 512 x 16 KiB O_DIRECT QD=16 IOPS):\n");
    {
        const uint32_t n_eng = static_cast<uint32_t>(engram_samples.size());
        std::vector<uint64_t> offs(n_eng);
        std::vector<uint32_t> lens(n_eng);
        std::vector<std::vector<uint8_t>> bufs(n_eng);
        std::vector<void*> ptrs(n_eng);
        for (uint32_t i = 0; i < n_eng; ++i) {
            offs[i] = engram_samples[i].offset;
            lens[i] = engram_samples[i].len;
            bufs[i].resize(lens[i]);
            ptrs[i] = bufs[i].data();
        }

        // Mode 1: O_DIRECT + io_uring (unaligned auto-bounce)
        DS41EngramReader* eng_dir = ds41_engram_reader_open(io_file_path.c_str(), 1, 32);
        DS41IoStats st_dir{};
        rc = ds41_engram_read_uring_batch(eng_dir, offs.data(), ptrs.data(), lens.data(), n_eng, &st_dir);
        ds41_engram_reader_close(eng_dir);
        if (rc != 0) { std::fprintf(stderr, "engram direct failed: %d\n", rc); std::exit(1); }
        for (uint32_t i = 0; i < n_eng; ++i) {
            if (crc32_cpu(bufs[i].data(), lens[i], crc_tab) != engram_samples[i].crc) {
                std::fprintf(stderr, "[FAIL] Engram O_DIRECT CRC mismatch at i=%u\n", i);
                std::exit(1);
            }
        }
        std::printf("  [PASS] O_DIRECT unaligned 12,672 B x %u: %.2f ms (%.0f req/s)\n",
                    n_eng, st_dir.elapsed_us / 1000.0, n_eng / (st_dir.elapsed_us * 1e-6));

        // Mode 2: Buffered preadv2(RWF_NOWAIT) cold (misses -> io_uring) then warm (100% RWF_NOWAIT hits!)
        DS41EngramReader* eng_nw = ds41_engram_reader_open(io_file_path.c_str(), 0, 32);
        DS41IoStats st_cold{}, st_warm{};
        rc = ds41_engram_read_nowait_batch(eng_nw, offs.data(), ptrs.data(), lens.data(), n_eng, &st_cold);
        if (rc != 0) { std::fprintf(stderr, "engram nowait cold failed: %d\n", rc); std::exit(1); }
        rc = ds41_engram_read_nowait_batch(eng_nw, offs.data(), ptrs.data(), lens.data(), n_eng, &st_warm);
        ds41_engram_reader_close(eng_nw);
        if (rc != 0) { std::fprintf(stderr, "engram nowait warm failed: %d\n", rc); std::exit(1); }
        for (uint32_t i = 0; i < n_eng; ++i) {
            if (crc32_cpu(bufs[i].data(), lens[i], crc_tab) != engram_samples[i].crc) {
                std::fprintf(stderr, "[FAIL] Engram RWF_NOWAIT CRC mismatch at i=%u\n", i);
                std::exit(1);
            }
        }
        std::printf("  [PASS] preadv2(RWF_NOWAIT) cold: %.2f ms (hits=%u, uring_fallbacks=%u) | warm: %.3f ms (hits=%u, uring_fallbacks=%u)\n",
                    st_cold.elapsed_us / 1000.0, st_cold.nowait_hits, st_cold.uring_fallbacks,
                    st_warm.elapsed_us / 1000.0, st_warm.nowait_hits, st_warm.uring_fallbacks);

        // Mode 3: 512 x 16 KiB aligned random O_DIRECT QD=16 IOPS benchmark
        constexpr uint32_t kIopsN = 512u;
        constexpr uint32_t kBlock = 16384u;
        DS41UmaBuffer eng_buf{};
        if (ds41_uma_alloc(static_cast<size_t>(kIopsN) * kBlock, 0, &eng_buf) != 0) std::exit(1);
        std::vector<uint64_t> r_offs(kIopsN);
        std::vector<void*> r_ptrs(kIopsN);
        std::vector<uint32_t> r_lens(kIopsN, kBlock);
        uint64_t max_blocks = (total_file_bytes - data_offset) / kBlock;
        for (uint32_t i = 0; i < kIopsN; ++i) {
            r_offs[i] = data_offset + (rng() % max_blocks) * kBlock;
            r_ptrs[i] = static_cast<uint8_t*>(eng_buf.host_ptr) + static_cast<size_t>(i) * kBlock;
        }
        DS41EngramReader* eng_iops = ds41_engram_reader_open(io_file_path.c_str(), 1, 16);
        DS41IoStats st_iops{};
        rc = ds41_engram_read_uring_batch(eng_iops, r_offs.data(), r_ptrs.data(), r_lens.data(), kIopsN, &st_iops);
        ds41_engram_reader_close(eng_iops);
        ds41_uma_free(&eng_buf);
        if (rc != 0) { std::fprintf(stderr, "engram 16KiB IOPS failed: %d\n", rc); std::exit(1); }
        double iops = kIopsN / (st_iops.elapsed_us * 1e-6);
        double mbs = (static_cast<double>(st_iops.bytes_read) / 1e6) / (st_iops.elapsed_us * 1e-6);
        std::printf("  [PASS] O_DIRECT random 16 KiB QD=16 (%u ops): %.2f ms -> %.0f IOPS (%.1f MB/s)\n",
                    kIopsN, st_iops.elapsed_us / 1000.0, iops, mbs);
    }

    CUDA_CHECK(cudaFree(d_gpu_crcs));
    ds41_uma_free(&uma_buf);

    if (!keep_file) {
        ::unlink(io_file_path.c_str());
        std::printf("  Cleaned up temporary test file %s.\n", io_file_path.c_str());
    }
}

}  // namespace

int main(int argc, char** argv) {
    bool light_mode = false;
    bool keep_file = false;
    bool skip_io = false;
    uint32_t io_records = 176u;  // 176 * 8,990,720 B = 1.474 GiB
    std::string io_file = "./tmp_uring_bench.bin";

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--light") light_mode = true;
        else if (arg == "--keep-io-file") keep_file = true;
        else if (arg == "--skip-io") skip_io = true;
        else if (arg == "--io-records" && i + 1 < argc) io_records = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (arg == "--io-file" && i + 1 < argc) io_file = argv[++i];
    }

    run_e8m0_verify_and_bench(light_mode);
    if (!skip_io) {
        run_uring_io_verify_and_bench(io_file, io_records, keep_file);
    }
    std::printf("\nALL KERNEL VERIFICATIONS & BENCHMARKS PASSED!\n");
    return 0;
}
