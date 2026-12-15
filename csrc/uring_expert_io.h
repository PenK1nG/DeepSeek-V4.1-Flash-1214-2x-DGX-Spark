// SPDX-License-Identifier: Apache-2.0
// Public C/C++ API for io_uring + O_DIRECT + CUDA-registered GB10 UMA zero-copy expert & Engram I/O.

#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct DS41UmaBuffer {
    void*    host_ptr;          // 64 KiB-aligned host virtual address (valid for O_DIRECT)
    void*    device_ptr;        // CUDA device pointer (equals host_ptr on GB10 UMA when registered)
    size_t   requested_bytes;   // caller-requested byte size
    size_t   allocated_bytes;   // 4 KiB-rounded actual allocation size
    int      cuda_registered;   // 1 if cudaHostRegister succeeded, 0 otherwise
} DS41UmaBuffer;

typedef struct DS41IoStats {
    uint64_t bytes_read;
    double   elapsed_us;
    double   bandwidth_gibs;    // GiB/s (bytes / 2^30 / sec)
    uint32_t requests_done;
    uint32_t nowait_hits;       // Engram preadv2(RWF_NOWAIT) cache hits
    uint32_t uring_fallbacks;   // Engram io_uring fallbacks / direct reads
    int      status;            // 0 on success, negative errno on failure
} DS41IoStats;

// Opaque handles
typedef struct DS41UringReader DS41UringReader;
typedef struct DS41LayerStreamRing DS41LayerStreamRing;
typedef struct DS41EngramReader DS41EngramReader;

// Returns 1 if compiled with liburing, 2 if using raw Linux io_uring syscalls, 0 if unsupported OS.
int ds41_io_backend_kind(void);

// Pin calling thread to a Linux CPU set specification such as "5-9,15-19" (Grace Cortex-X925 big cores).
// Returns number of CPUs enabled in the affinity mask, or negative errno on failure.
int ds41_pin_thread_cpuset(const char* cpuset_spec);

// Allocate a 64 KiB-aligned, 4 KiB-rounded UMA buffer suitable for O_DIRECT NVMe DMA + zero-copy GPU access.
//   register_cuda = 0: host-only
//   register_cuda = 1: register via cudaHostRegister(Portable|Mapped) (returns error if CUDA unavailable/fails)
// Returns 0 on success, negative errno or positive CUDA error code on failure.
int ds41_uma_alloc(size_t nbytes, int register_cuda, DS41UmaBuffer* out_buf);
void ds41_uma_free(DS41UmaBuffer* buf);

// ---------------------------------------------------------------------------
// 1. On-demand cold-expert batch reader (O_DIRECT + io_uring sliding-window QD)
// ---------------------------------------------------------------------------

// Open a DS41EPK2 (or arbitrary binary) file for high-throughput io_uring reads.
//   direct: 1 = O_DIRECT (recommended on GB10), 0 = buffered
//   qd:     optimal NVMe queue depth (recommended 4 on DGX Spark Gen5 NVMe; range 1..128)
DS41UringReader* ds41_uring_reader_open(const char* path, int direct, uint32_t qd, const char* cpuset_spec);
void ds41_uring_reader_close(DS41UringReader* reader);

// Execute a batch of `count` reads using sliding-window QD.
// Each item i reads `lengths[i]` bytes from `file_offsets[i]` into `dst_ptrs[i]`.
// In O_DIRECT mode, every offset, length, and dst_ptr must be 4096-byte aligned.
int ds41_uring_read_batch(
    DS41UringReader* reader,
    const uint64_t* file_offsets,
    void* const* dst_ptrs,
    const uint32_t* lengths,
    uint32_t count,
    DS41IoStats* stats_out);

// Convenience batch read for uniform-size DS41EPK2 records into contiguous or strided slots.
int ds41_uring_read_records(
    DS41UringReader* reader,
    uint64_t data_offset,
    uint32_t record_bytes,
    const uint32_t* phys_record_ids,
    void* const* dst_ptrs,
    uint32_t count,
    DS41IoStats* stats_out);

// ---------------------------------------------------------------------------
// 2. Layer-(L+1) double-buffered sequential cold-set streaming ring (buf[L & 1])
// ---------------------------------------------------------------------------

// Create a double-buffered async streaming ring backed by a dedicated Grace big-core I/O thread.
//   max_bytes_per_slot: byte capacity of each of the 2 staging slots (buf[0], buf[1])
//   qd:                 io_uring sliding-window queue depth (default 4)
//   direct:             1 = O_DIRECT, 0 = buffered
//   register_cuda:      1 = CUDA-register both UMA staging buffers for zero-copy GPU access
//   cpuset_spec:        optional CPU affinity for I/O thread (e.g. "5-9,15-19", NULL = unpinned)
DS41LayerStreamRing* ds41_layer_ring_create(
    const char* path,
    size_t max_bytes_per_slot,
    uint32_t qd,
    int direct,
    int register_cuda,
    const char* cpuset_spec);

void ds41_layer_ring_destroy(DS41LayerStreamRing* ring);

void* ds41_layer_ring_slot_host_ptr(DS41LayerStreamRing* ring, int slot);
void* ds41_layer_ring_slot_dev_ptr(DS41LayerStreamRing* ring, int slot);
size_t ds41_layer_ring_slot_capacity(DS41LayerStreamRing* ring);

// Non-blocking submit of ONE contiguous cold-set extent [file_offset, file_offset + total_bytes)
// into slot (layer_id & 1), sliced into `chunk_bytes` (0 = default 8,990,720 B) at optimal QD.
int ds41_layer_ring_submit_extent(
    DS41LayerStreamRing* ring,
    int slot,
    uint64_t file_offset,
    size_t total_bytes,
    uint32_t chunk_bytes);

// Non-blocking submit of `count` arbitrary record offsets (each `record_bytes`) packed contiguously
// into slot buffer [0 .. count * record_bytes).
int ds41_layer_ring_submit_records(
    DS41LayerStreamRing* ring,
    int slot,
    const uint64_t* file_offsets,
    uint32_t count,
    uint32_t record_bytes);

// Poll slot completion without blocking: returns 1 if done/idle, 0 if in-flight, <0 on error.
int ds41_layer_ring_poll(DS41LayerStreamRing* ring, int slot);

// Block until `slot` finishes and populate optional `stats_out`. Returns 0 on success.
int ds41_layer_ring_wait(DS41LayerStreamRing* ring, int slot, DS41IoStats* stats_out);

// ---------------------------------------------------------------------------
// 3. Batched Engram lookup reader (preadv2(RWF_NOWAIT) + io_uring batch)
// ---------------------------------------------------------------------------

// Open an Engram table shard/file for batched small random row lookups.
//   direct: 1 = O_DIRECT (auto-aligns unaligned rows via aligned bounce buffers), 0 = buffered + RWF_NOWAIT
//   qd:     batch queue depth (recommended 16..64)
DS41EngramReader* ds41_engram_reader_open(const char* path, int direct, uint32_t qd);
void ds41_engram_reader_close(DS41EngramReader* reader);

// Hybrid preadv2(RWF_NOWAIT) fast path + io_uring batch fallback for cache misses.
// Works for arbitrary (even non-4 KiB-aligned) row offsets and sizes (e.g. 512 B .. 16 KiB).
int ds41_engram_read_nowait_batch(
    DS41EngramReader* reader,
    const uint64_t* file_offsets,
    void* const* dst_ptrs,
    const uint32_t* lengths,
    uint32_t count,
    DS41IoStats* stats_out);

// Pure io_uring batched lookup (supports both O_DIRECT with automatic 4 KiB alignment and buffered).
int ds41_engram_read_uring_batch(
    DS41EngramReader* reader,
    const uint64_t* file_offsets,
    void* const* dst_ptrs,
    const uint32_t* lengths,
    uint32_t count,
    DS41IoStats* stats_out);

#ifdef __cplusplus
}  // extern "C"
#endif
