// SPDX-License-Identifier: Apache-2.0
// Public C/C++ API for DS41KVS1 Persistent Content-Addressed NVMe 500K KV Block Store.
//
// Design:
//   - Content-addressed by 32-byte SHA-256 block hash keys.
//   - Single pre-allocated 4 KiB-aligned circular LRU ring file on PCIe Gen5 NVMe (`O_DIRECT`
//     + zero-dependency raw Linux `io_uring` / `liburing` + `POSIX_FADV_DONTNEED`), paired with
//     an atomically persisted `.idx` index file (`DS41KVI1`) so 500K KV workspaces survive
//     container restarts with < 5 ms index reload.
//   - Automatic GB10 UMA pointer handling via dynamic `libcudart` (`cudaPointerGetAttributes`):
//       * 4 KiB-aligned host / `cudaHostRegister` UMA buffers -> true zero-copy `O_DIRECT` DMA.
//       * `cudaMalloc` device pointers or unaligned sizes (e.g. 8,704 B / 17,408 B Indexer K) ->
//         pipelined 64 KiB-aligned `cudaHostRegister` pinned bounce pool + `cudaMemcpyAsync`
//         overlapped with `io_uring` NVMe DMA (>= 10 GiB/s, < 45-60 ms for 524K / 450.5 MiB KV!).
//   - Hardware-accelerated CRC32C verification on every read to prevent silent torn/corrupt blocks.

#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define DS41_KV_KEY_BYTES 32u

typedef struct DS41KvStore DS41KvStore;

typedef struct DS41KvConfig {
    const char* ring_path;       // Path to NVMe ring backing file (index persisted at "<ring_path>.idx")
    uint64_t    capacity_bytes;  // Ring capacity in bytes (rounded down to block_align; e.g. 128-512 GiB)
    uint32_t    queue_depth;     // io_uring sliding-window QD (recommended 16..64; default 32)
    uint32_t    block_align;     // Allocation alignment in bytes (power of two >= 4096; default 4096)
    uint32_t    bounce_mib;      // Pinned UMA bounce pool size in MiB (default 64; min 8)
    int         direct;          // 1 = O_DIRECT (recommended on ext4/xfs NVMe), 0 = buffered + fadvise
    int         verify_crc;      // 1 = verify CRC32C on reads (recommended), 0 = skip CRC check
    int         register_cuda;   // 1 = cudaHostRegister bounce pool for GPU DMA overlap, 0 = host-only
    const char* cpuset_spec;     // Optional I/O worker CPU affinity (e.g. "5-9,15-19"), NULL = unpinned
} DS41KvConfig;

typedef struct DS41KvSegment {
    uint64_t ptr;                // Host or CUDA device pointer cast to uint64_t
    uint32_t size_bytes;         // Exact payload byte length of this segment
    uint32_t _pad;
} DS41KvSegment;

typedef struct DS41KvCompletion {
    uint64_t job_id;             // Monotonic job ID returned by submit_*
    uint64_t bytes_transferred;  // Total payload bytes written or read across the batch
    double   elapsed_us;         // Wall-clock execution time of the job on the I/O worker
    int32_t  status;             // 0 on full success, negative errno on I/O error, -EBADMSG on CRC fail, -ENOENT on miss
    uint32_t items_ok;           // Number of keys in the batch that succeeded
    uint32_t items_total;        // Total number of keys requested in the batch
    uint32_t _pad;
} DS41KvCompletion;

typedef struct DS41KvStats {
    uint64_t capacity_bytes;
    uint64_t used_bytes;         // Sum of aligned_bytes of currently live entries
    uint64_t write_cursor;       // Current circular ring append cursor
    uint64_t num_entries;        // Number of live SHA-256 entries indexed
    uint64_t writes_ok;
    uint64_t reads_ok;
    uint64_t read_misses;
    uint64_t crc_errors;
    uint64_t evictions;
    uint64_t bytes_written;
    uint64_t bytes_read;
    uint64_t zero_copy_ops;      // Ops that bypassed bounce buffer via direct aligned O_DIRECT DMA
    uint64_t bounce_ops;         // Ops serviced via pinned UMA bounce buffer (cudaMalloc / unaligned / multi-seg)
    double   last_write_gibs;
    double   last_read_gibs;
    int32_t  backend_kind;       // 1 = liburing, 2 = raw Linux io_uring, 3 = POSIX pread/pwrite fallback
    int32_t  direct_active;      // 1 if O_DIRECT succeeded on ring_path, 0 if fell back to buffered
    int32_t  cuda_active;        // 1 if CUDA runtime loaded & bounce pool registered
    int32_t  _pad;
} DS41KvStats;

typedef struct DS41KvUmaBuffer {
    void*  host_ptr;
    void*  device_ptr;
    size_t requested_bytes;
    size_t allocated_bytes;
    int    cuda_registered;
} DS41KvUmaBuffer;

// Allocate / free a 64 KiB-aligned, 4 KiB-rounded UMA buffer (usable for zero-copy O_DIRECT tests).
int  ds41_kv_uma_alloc(size_t nbytes, int register_cuda, DS41KvUmaBuffer* out_buf);
void ds41_kv_uma_free(DS41KvUmaBuffer* buf);

// Compute hardware-accelerated CRC32C (Castagnoli) over [data, data + len).
uint32_t ds41_kv_crc32c(const void* data, size_t len);

// Open or create a persistent NVMe KV store. Reloads "<ring_path>.idx" if valid & matching capacity.
// Returns NULL on error (and sets errno).
DS41KvStore* ds41_kv_store_open(const DS41KvConfig* cfg);

// Flush all pending jobs, persist index atomically, and close the store.
void ds41_kv_store_close(DS41KvStore* store);

// Persist the in-memory content-addressed index atomically to "<ring_path>.idx".
// Returns 0 on success, negative errno on error.
int ds41_kv_store_sync_index(DS41KvStore* store);

// Query key membership (keys_flat is `count * 32` contiguous bytes; out_present is `count` uint8s).
void ds41_kv_store_contains_batch(
    DS41KvStore* store,
    const uint8_t* keys_flat,
    uint32_t count,
    uint8_t* out_present);

// Submit a single-segment-per-key batch write or read (matches vLLM OffloadingWorker flat ops).
//   keys_flat: `count * 32` bytes (32-byte SHA-256 key per item)
//   ptrs:      `count` host or CUDA device pointers (as uint64_t)
//   sizes:     `count` exact payload byte sizes
// Returns positive job_id (> 0) on success, or 0 on invalid arguments / closed store.
uint64_t ds41_kv_store_submit_write_batch(
    DS41KvStore* store,
    const uint8_t* keys_flat,
    const uint64_t* ptrs,
    const uint32_t* sizes,
    uint32_t count);

uint64_t ds41_kv_store_submit_read_batch(
    DS41KvStore* store,
    const uint8_t* keys_flat,
    const uint64_t* ptrs,
    const uint32_t* sizes,
    uint32_t count);

// Submit a multi-segment (scatter-gather) batch write or read:
//   keys_flat:       `count * 32` bytes
//   seg_offsets:     `count + 1` prefix-sum indices into `segments` (item i owns segments[seg_offsets[i]..seg_offsets[i+1]])
//   segments:        flattened array of DS41KvSegment(ptr, size_bytes)
// Coalesces all segments of key i into ONE contiguous 4 KiB-aligned NVMe extent!
uint64_t ds41_kv_store_submit_write_vbatch(
    DS41KvStore* store,
    const uint8_t* keys_flat,
    const uint32_t* seg_offsets,
    const DS41KvSegment* segments,
    uint32_t count);

uint64_t ds41_kv_store_submit_read_vbatch(
    DS41KvStore* store,
    const uint8_t* keys_flat,
    const uint32_t* seg_offsets,
    const DS41KvSegment* segments,
    uint32_t count);

// Drain up to `max_out` completed jobs without blocking. Returns number of completions written.
uint32_t ds41_kv_store_poll_completions(
    DS41KvStore* store,
    DS41KvCompletion* out,
    uint32_t max_out);

// Block until `job_id` completes and write its completion record into `out` (removing it from the queue).
// Returns 0 on success, -ENOENT if job_id is unknown / already drained by poll_completions.
int ds41_kv_store_wait_job(
    DS41KvStore* store,
    uint64_t job_id,
    DS41KvCompletion* out);

// Snapshot live store statistics.
void ds41_kv_store_get_stats(DS41KvStore* store, DS41KvStats* out_stats);

#ifdef __cplusplus
}  // extern "C"
#endif
