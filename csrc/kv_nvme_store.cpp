// SPDX-License-Identifier: Apache-2.0
// DS41KVS1: Persistent Content-Addressed PCIe Gen5 NVMe 500K KV Block Store.
//
// Features:
//   - Zero-dependency raw Linux io_uring (IORING_OP_READ / IORING_OP_WRITE) with explicit
//     ARM64 acquire/release barriers, optional liburing auto-detect, and POSIX pread/pwrite
//     fallback for macOS CPU tests.
//   - O_DIRECT circular 4 KiB-aligned ring file + atomic crash-safe `.idx` index persistence.
//   - Auto-detection of CUDA device vs host/UMA pointers via dynamic libcudart:
//       * 4 KiB-aligned host / cudaHostRegister UMA pointers -> true zero-copy O_DIRECT DMA
//       * cudaMalloc device pointers / unaligned sizes / multi-segment FileOp blocks ->
//         double-buffered 64 KiB-aligned pinned UMA bounce pool + cudaMemcpyAsync overlap
//   - Castagnoli CRC32C verification (ARMv8+ hardware __crc32cd when available, slice-by-8 fallback).
//   - Dedicated Grace big-core-pinnable async I/O worker thread.

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "kv_nvme_store.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <dlfcn.h>
#include <fcntl.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <time.h>
#include <unistd.h>

#if defined(__linux__)
#include <linux/errqueue.h>
#include <netinet/in.h>
#include <sched.h>
#include <sys/syscall.h>
#if defined(DS41_HAVE_LIBURING) && DS41_HAVE_LIBURING
#include <liburing.h>
#else
#include <linux/io_uring.h>
#endif
#endif

#if defined(__ARM_FEATURE_CRC32)
#include <arm_acle.h>
#endif

namespace {

constexpr size_t kUmaAlignBytes = 65536;
constexpr uint32_t kMinBlockAlign = 4096;
constexpr uint32_t kDefaultQueueDepth = 32;
constexpr uint32_t kDefaultBounceMiB = 64;

constexpr char kIdxMagic[8] = {'D', 'S', '4', '1', 'K', 'V', 'I', '1'};
constexpr uint32_t kIdxVersion = 1;

inline uint64_t align_up_u64(uint64_t v, uint64_t a) {
    return (v + a - 1) & ~(a - 1);
}

inline uint64_t align_down_u64(uint64_t v, uint64_t a) {
    return v & ~(a - 1);
}

inline size_t align_up_sz(size_t v, size_t a) {
    return (v + a - 1) & ~(a - 1);
}

inline double elapsed_us_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
}

// ---------------------------------------------------------------------------
// Castagnoli CRC32C (0x82F63B78): ARMv8+ HW intrinsic OR slice-by-8 fallback
// ---------------------------------------------------------------------------

struct Crc32cTables {
    uint32_t t[8][256];
    Crc32cTables() {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) {
                c = (c & 1u) ? (0x82F63B78u ^ (c >> 1)) : (c >> 1);
            }
            t[0][i] = c;
        }
        for (int s = 1; s < 8; ++s) {
            for (uint32_t i = 0; i < 256; ++i) {
                uint32_t prev = t[s - 1][i];
                t[s][i] = (prev >> 8) ^ t[0][prev & 0xFFu];
            }
        }
    }
};

inline uint32_t crc32c_update(uint32_t crc, const void* data, size_t len) {
    const auto* p = static_cast<const uint8_t*>(data);
#if defined(__ARM_FEATURE_CRC32)
    while (len >= 8 && (reinterpret_cast<uintptr_t>(p) & 7u) != 0) {
        crc = __crc32cb(crc, *p++);
        len--;
    }
    while (len >= 8) {
        uint64_t v;
        std::memcpy(&v, p, 8);
        crc = __crc32cd(crc, v);
        p += 8;
        len -= 8;
    }
    while (len >= 4) {
        uint32_t v;
        std::memcpy(&v, p, 4);
        crc = __crc32cw(crc, v);
        p += 4;
        len -= 4;
    }
    while (len > 0) {
        crc = __crc32cb(crc, *p++);
        len--;
    }
    return crc;
#else
    static const Crc32cTables tbl;
    while (len >= 8) {
        uint32_t lo, hi;
        std::memcpy(&lo, p, 4);
        std::memcpy(&hi, p + 4, 4);
        lo ^= crc;
        crc = tbl.t[7][lo & 0xFFu] ^
              tbl.t[6][(lo >> 8) & 0xFFu] ^
              tbl.t[5][(lo >> 16) & 0xFFu] ^
              tbl.t[4][(lo >> 24) & 0xFFu] ^
              tbl.t[3][hi & 0xFFu] ^
              tbl.t[2][(hi >> 8) & 0xFFu] ^
              tbl.t[1][(hi >> 16) & 0xFFu] ^
              tbl.t[0][(hi >> 24) & 0xFFu];
        p += 8;
        len -= 8;
    }
    while (len > 0) {
        crc = (crc >> 8) ^ tbl.t[0][(crc ^ *p++) & 0xFFu];
        len--;
    }
    return crc;
#endif
}

inline uint32_t crc32c_compute(const void* data, size_t len) {
    return ~crc32c_update(0xFFFFFFFFu, data, len);
}

// ---------------------------------------------------------------------------
// Dynamic CUDA Runtime API Loader (zero hard link dependency)
// ---------------------------------------------------------------------------

struct CudaPointerAttrV10 {
    int     type;          // 0=Unregistered, 1=Host, 2=Device, 3=Managed
    int     device;
    void*   devicePointer;
    void*   hostPointer;
    uint8_t _reserved[128]; // Future-proof against CUDA 13/14/15 struct growth
};

constexpr unsigned int kCudaHostRegisterPortable = 0x01u;
constexpr unsigned int kCudaHostRegisterMapped   = 0x02u;
constexpr unsigned int kCudaStreamNonBlocking    = 0x01u;
constexpr int          kCudaMemcpyHostToDevice   = 1;
constexpr int          kCudaMemcpyDeviceToHost   = 2;

struct CudaApi {
    using FnHostRegister    = int (*)(void*, size_t, unsigned int);
    using FnHostUnregister  = int (*)(void*);
    using FnHostGetDevPtr   = int (*)(void**, void*, unsigned int);
    using FnPtrGetAttrs     = int (*)(CudaPointerAttrV10*, const void*);
    using FnMemcpyAsync     = int (*)(void*, const void*, size_t, int, void*);
    using FnStreamCreateFlg = int (*)(void**, unsigned int);
    using FnStreamSync      = int (*)(void*);
    using FnStreamDestroy   = int (*)(void*);
    using FnGetLastError    = int (*)();
    using FnGetDevice       = int (*)(int*);
    using FnSetDevice       = int (*)(int);
    using FnGetDeviceCount  = int (*)(int*);

    void*             handle           = nullptr;
    FnHostRegister    host_register    = nullptr;
    FnHostUnregister  host_unregister  = nullptr;
    FnHostGetDevPtr   host_get_dev     = nullptr;
    FnPtrGetAttrs     ptr_get_attrs    = nullptr;
    FnMemcpyAsync     memcpy_async     = nullptr;
    FnStreamCreateFlg stream_create    = nullptr;
    FnStreamSync      stream_sync      = nullptr;
    FnStreamDestroy   stream_destroy   = nullptr;
    FnGetLastError    get_last_error   = nullptr;
    FnGetDevice       get_device       = nullptr;
    FnSetDevice       set_device       = nullptr;
    FnGetDeviceCount  get_device_count = nullptr;
    bool              loaded           = false;

    static CudaApi& get() {
        static CudaApi inst;
        return inst;
    }

    // Classify pointer under CUDA runtime:
    //   1 -> CUDA device or managed pointer (must use cudaMemcpyAsync via pinned bounce)
    //   0 -> plain host or CUDA-registered host pointer
    //  -1 -> CUDA runtime / pointer attribute error (MUST fail closed, never std::memcpy)
    int classify_ptr(const void* p) const {
        if (!p || !loaded || !ptr_get_attrs) return 0;
        CudaPointerAttrV10 attr{};
        int rc = ptr_get_attrs(&attr, p);
        if (rc != 0) {
            if (get_last_error) (void)get_last_error();
            return -1;
        }
        return (attr.type == 2 || attr.type == 3) ? 1 : 0;
    }

    // Detect GPU presence for fail-closed store open when register_cuda=1:
    //   1 -> active GPU device present
    //   0 -> CPU-only environment (no GPU hardware / driver)
    //  -1 -> GPU device node present or CUDA runtime returned an unexpected error
    int detect_gpu_presence() const {
        if (loaded && get_device_count) {
            int count = 0;
            int rc = get_device_count(&count);
            if (rc == 0) {
                return (count > 0) ? 1 : 0;
            }
            // 100 = cudaErrorNoDevice, 35 = cudaErrorInsufficientDriver
            if (rc == 100 || rc == 35) {
                if (get_last_error) (void)get_last_error();
                return 0;
            }
            if (get_last_error) (void)get_last_error();
            return -1;
        }
#if defined(__linux__)
        if (::access("/dev/nvidia0", F_OK) == 0) {
            return -1;
        }
#endif
        return 0;
    }

private:
    bool try_load_from(void* h) {
        auto r1 = reinterpret_cast<FnHostRegister>(dlsym(h, "cudaHostRegister"));
        auto r2 = reinterpret_cast<FnHostUnregister>(dlsym(h, "cudaHostUnregister"));
        auto r3 = reinterpret_cast<FnHostGetDevPtr>(dlsym(h, "cudaHostGetDevicePointer"));
        auto r4 = reinterpret_cast<FnPtrGetAttrs>(dlsym(h, "cudaPointerGetAttributes"));
        auto r5 = reinterpret_cast<FnMemcpyAsync>(dlsym(h, "cudaMemcpyAsync"));
        auto r6 = reinterpret_cast<FnStreamCreateFlg>(dlsym(h, "cudaStreamCreateWithFlags"));
        auto r7 = reinterpret_cast<FnStreamSync>(dlsym(h, "cudaStreamSynchronize"));
        auto r8 = reinterpret_cast<FnStreamDestroy>(dlsym(h, "cudaStreamDestroy"));
        auto r9 = reinterpret_cast<FnGetLastError>(dlsym(h, "cudaGetLastError"));
        auto r10 = reinterpret_cast<FnGetDevice>(dlsym(h, "cudaGetDevice"));
        auto r11 = reinterpret_cast<FnSetDevice>(dlsym(h, "cudaSetDevice"));
        auto r12 = reinterpret_cast<FnGetDeviceCount>(dlsym(h, "cudaGetDeviceCount"));
        if (r1 && r2 && r3 && r4 && r5 && r6 && r7 && r8) {
            host_register    = r1;
            host_unregister  = r2;
            host_get_dev     = r3;
            ptr_get_attrs    = r4;
            memcpy_async     = r5;
            stream_create    = r6;
            stream_sync      = r7;
            stream_destroy   = r8;
            get_last_error   = r9;
            get_device       = r10;
            set_device       = r11;
            get_device_count = r12;
            loaded = true;
            return true;
        }
        return false;
    }

    CudaApi() {
        if (try_load_from(RTLD_DEFAULT)) return;
        const char* candidates[] = {
            "libcudart.so",
            "libcudart.so.13",
            "libcudart.so.12",
            "/usr/local/cuda/lib64/libcudart.so",
            "/usr/local/cuda-13.0/lib64/libcudart.so",
        };
        for (const char* lib : candidates) {
            void* h = dlopen(lib, RTLD_LAZY | RTLD_LOCAL);
            if (!h) continue;
            if (try_load_from(h)) {
                handle = h;
                return;
            }
            dlclose(h);
        }
    }
};

// ---------------------------------------------------------------------------
// CPU Affinity Helper (Grace Cortex-X925 pinning)
// ---------------------------------------------------------------------------

int pin_calling_thread(const char* spec) {
#if defined(__linux__)
    if (!spec || !spec[0]) return 0;
    cpu_set_t mask;
    CPU_ZERO(&mask);
    int n_enabled = 0;
    const char* p = spec;
    while (*p) {
        while (*p == ' ' || *p == ',' || *p == '\t') ++p;
        if (!*p) break;
        char* end1 = nullptr;
        long lo = std::strtol(p, &end1, 10);
        if (end1 == p || lo < 0 || lo >= CPU_SETSIZE) return -EINVAL;
        long hi = lo;
        p = end1;
        if (*p == '-') {
            ++p;
            char* end2 = nullptr;
            hi = std::strtol(p, &end2, 10);
            if (end2 == p || hi < lo || hi >= CPU_SETSIZE) return -EINVAL;
            p = end2;
        }
        for (long c = lo; c <= hi; ++c) {
            CPU_SET(static_cast<int>(c), &mask);
            n_enabled++;
        }
    }
    if (n_enabled == 0) return -EINVAL;
    int rc = pthread_setaffinity_np(pthread_self(), sizeof(mask), &mask);
    return (rc == 0) ? n_enabled : -rc;
#else
    (void)spec;
    return 0;
#endif
}

// ---------------------------------------------------------------------------
// io_uring Read/Write Engine (liburing OR raw syscalls OR POSIX fallback)
// ---------------------------------------------------------------------------

struct RwOpState {
    uint64_t file_offset;
    uint8_t* buf;
    uint32_t remaining;
    uint32_t done;
};

#if defined(__linux__)

#if defined(DS41_HAVE_LIBURING) && DS41_HAVE_LIBURING

class UringRwBackend {
public:
    static constexpr int32_t kKind = 1;
    ~UringRwBackend() { close(); }

    int init(uint32_t qd) {
        uint32_t entries = 1;
        while (entries < std::max<uint32_t>(qd * 2u, 16u)) entries <<= 1;
        int rc = io_uring_queue_init(entries, &ring_, 0);
        if (rc < 0) return rc;
        initialized_ = true;
        return 0;
    }

    void close() {
        if (initialized_) {
            io_uring_queue_exit(&ring_);
            initialized_ = false;
        }
        aborted_inflight_ = false;
    }

    bool aborted_inflight() const { return aborted_inflight_; }

    int run_ops(int fd, std::vector<RwOpState>& ops, uint32_t max_qd, bool is_write, uint64_t* bytes_out) {
        const size_t total = ops.size();
        if (total == 0) {
            if (bytes_out) *bytes_out = 0;
            return 0;
        }
        size_t next_idx = 0;
        uint32_t in_flight = 0;
        uint64_t bytes_done = 0;
        int first_err = 0;

        auto enqueue_one = [&](size_t idx) -> bool {
            struct io_uring_sqe* sqe = io_uring_get_sqe(&ring_);
            if (!sqe) return false;
            auto& r = ops[idx];
            if (is_write) {
                io_uring_prep_write(sqe, fd, r.buf, r.remaining, r.file_offset);
            } else {
                io_uring_prep_read(sqe, fd, r.buf, r.remaining, r.file_offset);
            }
            io_uring_sqe_set_data64(sqe, static_cast<uint64_t>(idx));
            in_flight++;
            return true;
        };

        while (next_idx < total && in_flight < max_qd) {
            if (!enqueue_one(next_idx)) break;
            next_idx++;
        }

        while (in_flight > 0) {
            int rc = io_uring_submit_and_wait(&ring_, 1);
            if (rc < 0) {
                if (rc == -EINTR) continue;
                aborted_inflight_ = true;
                return rc;
            }
            unsigned head = 0;
            unsigned count = 0;
            struct io_uring_cqe* cqe = nullptr;
            std::vector<size_t> retries;
            io_uring_for_each_cqe(&ring_, head, cqe) {
                count++;
                in_flight--;
                size_t idx = static_cast<size_t>(io_uring_cqe_get_data64(cqe));
                int res = cqe->res;
                if (res < 0) {
                    if (first_err == 0) first_err = res;
                } else if (res == 0) {
                    if (first_err == 0) first_err = -EIO;
                } else {
                    auto& r = ops[idx];
                    r.buf += res;
                    r.file_offset += static_cast<uint64_t>(res);
                    r.remaining -= static_cast<uint32_t>(res);
                    r.done += static_cast<uint32_t>(res);
                    bytes_done += static_cast<uint64_t>(res);
                    if (r.remaining > 0) retries.push_back(idx);
                }
            }
            io_uring_cq_advance(&ring_, count);
            if (first_err == 0) {
                for (size_t idx : retries) {
                    if (!enqueue_one(idx)) {
                        int s = io_uring_submit(&ring_);
                        if (s < 0 && s != -EINTR) {
                            if (in_flight > 0) aborted_inflight_ = true;
                            return s;
                        }
                        enqueue_one(idx);
                    }
                }
                while (next_idx < total && in_flight < max_qd) {
                    if (!enqueue_one(next_idx)) break;
                    next_idx++;
                }
            }
        }
        if (bytes_out) *bytes_out = bytes_done;
        return first_err;
    }

private:
    struct io_uring ring_{};
    bool initialized_ = false;
    bool aborted_inflight_ = false;
};

#else  // Raw Linux io_uring syscalls (zero external dependencies)

class UringRwBackend {
public:
    static constexpr int32_t kKind = 2;
    ~UringRwBackend() { close(); }

    int init(uint32_t qd) {
        uint32_t entries = 1;
        while (entries < std::max<uint32_t>(qd * 2u, 16u)) entries <<= 1;

        struct io_uring_params p;
        std::memset(&p, 0, sizeof(p));
        int fd = static_cast<int>(syscall(__NR_io_uring_setup, entries, &p));
        if (fd < 0) return -errno;
        ring_fd_ = fd;

        sring_sz_ = p.sq_off.array + p.sq_entries * sizeof(uint32_t);
        cring_sz_ = p.cq_off.cqes + p.cq_entries * sizeof(struct io_uring_cqe);
        single_mmap_ = (p.features & IORING_FEAT_SINGLE_MMAP) != 0;
        if (single_mmap_) {
            if (cring_sz_ > sring_sz_) sring_sz_ = cring_sz_;
            cring_sz_ = sring_sz_;
        }

        sq_ptr_ = mmap(nullptr, sring_sz_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd_, IORING_OFF_SQ_RING);
        if (sq_ptr_ == MAP_FAILED) {
            int err = -errno;
            sq_ptr_ = nullptr;
            close();
            return err;
        }
        if (single_mmap_) {
            cq_ptr_ = sq_ptr_;
        } else {
            cq_ptr_ = mmap(nullptr, cring_sz_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd_, IORING_OFF_CQ_RING);
            if (cq_ptr_ == MAP_FAILED) {
                int err = -errno;
                cq_ptr_ = nullptr;
                close();
                return err;
            }
        }

        sqes_sz_ = p.sq_entries * sizeof(struct io_uring_sqe);
        sqes_ = static_cast<struct io_uring_sqe*>(
            mmap(nullptr, sqes_sz_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd_, IORING_OFF_SQES));
        if (sqes_ == MAP_FAILED) {
            int err = -errno;
            sqes_ = nullptr;
            close();
            return err;
        }

        auto* sq_b = static_cast<uint8_t*>(sq_ptr_);
        auto* cq_b = static_cast<uint8_t*>(cq_ptr_);
        sq_head_ = reinterpret_cast<uint32_t*>(sq_b + p.sq_off.head);
        sq_tail_ = reinterpret_cast<uint32_t*>(sq_b + p.sq_off.tail);
        sq_mask_ = *reinterpret_cast<uint32_t*>(sq_b + p.sq_off.ring_mask);
        sq_entries_ = *reinterpret_cast<uint32_t*>(sq_b + p.sq_off.ring_entries);
        sq_array_ = reinterpret_cast<uint32_t*>(sq_b + p.sq_off.array);

        cq_head_ = reinterpret_cast<uint32_t*>(cq_b + p.cq_off.head);
        cq_tail_ = reinterpret_cast<uint32_t*>(cq_b + p.cq_off.tail);
        cq_mask_ = *reinterpret_cast<uint32_t*>(cq_b + p.cq_off.ring_mask);
        cqes_ = reinterpret_cast<struct io_uring_cqe*>(cq_b + p.cq_off.cqes);

        sq_tail_cached_ = *sq_tail_;
        return 0;
    }

    void close() {
        if (sqes_) { munmap(sqes_, sqes_sz_); sqes_ = nullptr; }
        if (cq_ptr_ && !single_mmap_) { munmap(cq_ptr_, cring_sz_); }
        cq_ptr_ = nullptr;
        if (sq_ptr_) { munmap(sq_ptr_, sring_sz_); sq_ptr_ = nullptr; }
        if (ring_fd_ >= 0) { ::close(ring_fd_); ring_fd_ = -1; }
        aborted_inflight_ = false;
    }

    bool aborted_inflight() const { return aborted_inflight_; }

    int run_ops(int fd, std::vector<RwOpState>& ops, uint32_t max_qd, bool is_write, uint64_t* bytes_out) {
        const size_t total = ops.size();
        if (total == 0) {
            if (bytes_out) *bytes_out = 0;
            return 0;
        }
        size_t next_idx = 0;
        uint32_t in_flight = 0;
        uint32_t pending_submit = 0;
        uint64_t bytes_done = 0;
        int first_err = 0;

        auto enqueue_one = [&](size_t idx) -> bool {
            uint32_t head = __atomic_load_n(sq_head_, __ATOMIC_ACQUIRE);
            if (sq_tail_cached_ - head >= sq_entries_) return false;
            uint32_t slot = sq_tail_cached_ & sq_mask_;
            struct io_uring_sqe* sqe = &sqes_[slot];
            std::memset(sqe, 0, sizeof(*sqe));
            auto& r = ops[idx];
            sqe->opcode    = is_write ? IORING_OP_WRITE : IORING_OP_READ;
            sqe->fd        = fd;
            sqe->off       = r.file_offset;
            sqe->addr      = reinterpret_cast<uint64_t>(r.buf);
            sqe->len       = r.remaining;
            sqe->user_data = static_cast<uint64_t>(idx);
            sq_array_[slot] = slot;
            sq_tail_cached_++;
            pending_submit++;
            in_flight++;
            return true;
        };

        auto flush_enter = [&](uint32_t min_complete) -> int {
            if (pending_submit > 0) {
                __atomic_store_n(sq_tail_, sq_tail_cached_, __ATOMIC_RELEASE);
            }
            unsigned flags = (min_complete > 0) ? IORING_ENTER_GETEVENTS : 0u;
            int rc = static_cast<int>(
                syscall(__NR_io_uring_enter, ring_fd_, pending_submit, min_complete, flags, nullptr, 0));
            if (rc < 0) return -errno;
            if (static_cast<uint32_t>(rc) <= pending_submit) {
                pending_submit -= static_cast<uint32_t>(rc);
            } else {
                pending_submit = 0;
            }
            return rc;
        };

        while (next_idx < total && in_flight < max_qd) {
            if (!enqueue_one(next_idx)) break;
            next_idx++;
        }

        while (in_flight > 0) {
            int rc = flush_enter(1);
            if (rc < 0) {
                if (rc == -EINTR) continue;
                aborted_inflight_ = true;
                return rc;
            }
            uint32_t cq_head = *cq_head_;
            uint32_t cq_tail = __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE);
            std::vector<size_t> retries;
            while (cq_head != cq_tail) {
                struct io_uring_cqe* cqe = &cqes_[cq_head & cq_mask_];
                size_t idx = static_cast<size_t>(cqe->user_data);
                int res = cqe->res;
                cq_head++;
                in_flight--;
                if (res < 0) {
                    if (first_err == 0) first_err = res;
                } else if (res == 0) {
                    if (first_err == 0) first_err = -EIO;
                } else {
                    auto& r = ops[idx];
                    r.buf += res;
                    r.file_offset += static_cast<uint64_t>(res);
                    r.remaining -= static_cast<uint32_t>(res);
                    r.done += static_cast<uint32_t>(res);
                    bytes_done += static_cast<uint64_t>(res);
                    if (r.remaining > 0) retries.push_back(idx);
                }
            }
            __atomic_store_n(cq_head_, cq_head, __ATOMIC_RELEASE);

            if (first_err == 0) {
                for (size_t idx : retries) {
                    if (!enqueue_one(idx)) {
                        int s = flush_enter(0);
                        if (s < 0 && s != -EINTR) {
                            if (in_flight > 0) aborted_inflight_ = true;
                            return s;
                        }
                        enqueue_one(idx);
                    }
                }
                while (next_idx < total && in_flight < max_qd) {
                    if (!enqueue_one(next_idx)) break;
                    next_idx++;
                }
            }
        }
        if (bytes_out) *bytes_out = bytes_done;
        return first_err;
    }

private:
    int ring_fd_ = -1;
    bool single_mmap_ = false;
    void* sq_ptr_ = nullptr;
    void* cq_ptr_ = nullptr;
    size_t sring_sz_ = 0;
    size_t cring_sz_ = 0;
    struct io_uring_sqe* sqes_ = nullptr;
    size_t sqes_sz_ = 0;
    uint32_t* sq_head_ = nullptr;
    uint32_t* sq_tail_ = nullptr;
    uint32_t sq_mask_ = 0;
    uint32_t sq_entries_ = 0;
    uint32_t* sq_array_ = nullptr;
    uint32_t sq_tail_cached_ = 0;
    uint32_t* cq_head_ = nullptr;
    uint32_t* cq_tail_ = nullptr;
    uint32_t cq_mask_ = 0;
    struct io_uring_cqe* cqes_ = nullptr;
    bool aborted_inflight_ = false;
};

#endif  // DS41_HAVE_LIBURING

#else  // Non-Linux (macOS CPU testing fallback via pread/pwrite)

class UringRwBackend {
public:
    static constexpr int32_t kKind = 3;
    int init(uint32_t) { return 0; }
    void close() {}
    bool aborted_inflight() const { return false; }
    int run_ops(int fd, std::vector<RwOpState>& ops, uint32_t, bool is_write, uint64_t* bytes_out) {
        uint64_t bytes_done = 0;
        for (auto& r : ops) {
            while (r.remaining > 0) {
                ssize_t n = is_write
                    ? ::pwrite(fd, r.buf, r.remaining, static_cast<off_t>(r.file_offset))
                    : ::pread(fd, r.buf, r.remaining, static_cast<off_t>(r.file_offset));
                if (n < 0) {
                    if (errno == EINTR) continue;
                    return -errno;
                }
                if (n == 0) return -EIO;
                r.buf += n;
                r.file_offset += static_cast<uint64_t>(n);
                r.remaining -= static_cast<uint32_t>(n);
                r.done += static_cast<uint32_t>(n);
                bytes_done += static_cast<uint64_t>(n);
            }
        }
        if (bytes_out) *bytes_out = bytes_done;
        return 0;
    }
};

#endif

// ---------------------------------------------------------------------------
// Key & Index Persistence Structures
// ---------------------------------------------------------------------------

struct Key256 {
    std::array<uint8_t, DS41_KV_KEY_BYTES> bytes;
    bool operator==(const Key256& o) const noexcept { return bytes == o.bytes; }
};

struct Key256Hash {
    size_t operator()(const Key256& k) const noexcept {
        // Keys are already SHA-256 digests; top 64 bits have full entropy.
        uint64_t v = 0;
        std::memcpy(&v, k.bytes.data(), sizeof(v));
        return static_cast<size_t>(v);
    }
};

struct IndexEntry {
    uint64_t offset        = 0;
    uint32_t payload_bytes = 0;
    uint32_t aligned_bytes = 0;
    uint32_t crc32c        = 0;
    uint32_t flags         = 0;
    uint64_t lru_seq       = 0;
};

#pragma pack(push, 1)
struct PersistedIdxHeader {
    char     magic[8];
    uint32_t version;
    uint32_t block_align;
    uint64_t capacity_bytes;
    uint64_t write_cursor;
    uint64_t generation;
    uint64_t num_entries;
    uint32_t table_crc32c;
    uint32_t header_crc32c;
    uint8_t  reserved[8];
};

struct PersistedIdxRecord {
    uint8_t  key[DS41_KV_KEY_BYTES];
    uint64_t offset;
    uint32_t payload_bytes;
    uint32_t aligned_bytes;
    uint32_t crc32c;
    uint32_t flags;
    uint64_t lru_seq;
};
#pragma pack(pop)

static_assert(sizeof(PersistedIdxHeader) == 64, "PersistedIdxHeader must be 64 bytes");
static_assert(sizeof(PersistedIdxRecord) == 64, "PersistedIdxRecord must be 64 bytes");

struct PendingItem {
    Key256 key;
    uint32_t seg_begin = 0;
    uint32_t seg_count = 0;
    uint32_t total_bytes = 0;
};

struct PendingJob {
    uint64_t job_id = 0;
    bool     is_write = false;
    std::vector<PendingItem>   items;
    std::vector<DS41KvSegment> segments;
};

inline bool write_all_fd(int fd, const void* buf, size_t len) {
    const auto* p = static_cast<const uint8_t*>(buf);
    while (len > 0) {
        ssize_t n = ::write(fd, p, len);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        p += n;
        len -= static_cast<size_t>(n);
    }
    return true;
}

inline bool read_all_fd(int fd, void* buf, size_t len) {
    auto* p = static_cast<uint8_t*>(buf);
    while (len > 0) {
        ssize_t n = ::read(fd, p, len);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        p += n;
        len -= static_cast<size_t>(n);
    }
    return true;
}

}  // namespace

// ---------------------------------------------------------------------------
// Store Implementation
// ---------------------------------------------------------------------------

namespace {

inline bool env_flag_enabled(const char* name, bool default_val = false) noexcept {
    const char* v = std::getenv(name);
    if (!v || !v[0]) return default_val;
    if (std::strcmp(v, "0") == 0 ||
        strcasecmp(v, "false") == 0 ||
        strcasecmp(v, "no") == 0 ||
        strcasecmp(v, "off") == 0) {
        return false;
    }
    return true;
}

inline uint64_t monotonic_now_ns() noexcept {
    struct timespec ts{};
#if defined(CLOCK_MONOTONIC)
    if (::clock_gettime(CLOCK_MONOTONIC, &ts) == 0) {
        return static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL +
               static_cast<uint64_t>(ts.tv_nsec);
    }
#endif
    auto now = std::chrono::steady_clock::now().time_since_epoch();
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(now).count());
}

inline uint64_t read_self_pid_ns_inum() noexcept {
#if defined(__linux__)
    struct stat st{};
    if (::stat("/proc/self/ns/pid", &st) == 0) {
        return static_cast<uint64_t>(st.st_ino);
    }
#endif
    return 0ULL;
}

inline uint64_t read_proc_starttime_ticks(int32_t pid) noexcept {
    if (pid <= 0) return 0ULL;
#if defined(__linux__)
    char path[64];
    std::snprintf(path, sizeof(path), "/proc/%d/stat", static_cast<int>(pid));
    int fd = ::open(path, O_RDONLY);
    if (fd < 0) return 0ULL;
    char buf[1024];
    ssize_t n = ::read(fd, buf, sizeof(buf) - 1);
    ::close(fd);
    if (n <= 0) return 0ULL;
    buf[n] = '\0';
    // comm field is enclosed in parentheses and may contain spaces/parens; find last ')'
    const char* rp = std::strrchr(buf, ')');
    if (!rp || !rp[1]) return 0ULL;
    const char* p = rp + 1;
    // Field 3 starts after ')'; starttime is field 22 (20th token after ')')
    for (int field = 3; field <= 22; ++field) {
        while (*p == ' ' || *p == '\t') ++p;
        if (!*p) return 0ULL;
        if (field == 22) {
            char* endp = nullptr;
            unsigned long long ticks = std::strtoull(p, &endp, 10);
            return (endp != p) ? static_cast<uint64_t>(ticks) : 0ULL;
        }
        while (*p && *p != ' ' && *p != '\t') ++p;
    }
    return 0ULL;
#else
    return static_cast<uint64_t>(pid) * 0x9E3779B97F4A7C15ULL;
#endif
}

constexpr size_t   kQosPageBytes          = 4096u;
constexpr uint32_t kQosMagicVer           = 5u;
constexpr uint32_t kQosMaxSlots           = 16u;
constexpr uint32_t kQosReservedTier0Slots = 4u;   // Slots [12..15] reserved strictly for Tier-0 Critical Readers (#546 P1-15)
constexpr int      kQosOverflowLeaseToken = 0x40000000;
constexpr uint32_t kQosSlotFree           = 0u;
constexpr uint32_t kQosSlotClaiming       = 1u;
constexpr uint32_t kQosSlotActive         = 2u;
constexpr uint64_t kQosDefaultLeaseNs     = 2000000000ULL;  // 2.0 s
constexpr uint64_t kQosHoldoverNs         = 1000000ULL;     // 1.0 ms post-drain holdover
constexpr uint32_t kQosGenMask            = 0x00FFFFFFu;    // 24-bit generation paired across ctrl & hb_gen (#546 P1-14)
constexpr uint64_t kQosHbMsMask           = 0x000000FFFFFFFFFFULL;  // 40-bit monotonic ms (~34.8 years)
constexpr uint32_t kQosOvEpochMask        = 0xFFFFu;                // 16-bit nonzero overflow epoch (#558 #9)
constexpr uint32_t kQosOvCountMax         = 0x0FFFu;                // 12-bit saturating overflow count (4095)
constexpr uint64_t kQosOvMsMask           = 0x0000000FFFFFFFFFULL;  // 36-bit monotonic overflow ms (~795 days)

std::mutex g_qos_slowpath_mu;

class QosScopedSlowpathLock {
public:
    explicit QosScopedSlowpathLock(int fd) noexcept
        : proc_lk_(g_qos_slowpath_mu), fd_(fd), locked_(false) {
        if (fd_ >= 0) {
            for (;;) {
                if (::flock(fd_, LOCK_EX) == 0) {
                    locked_ = true;
                    break;
                }
                if (errno == EINTR) continue;
                break;
            }
        }
    }
    ~QosScopedSlowpathLock() {
        if (locked_ && fd_ >= 0) {
            (void)::flock(fd_, LOCK_UN);
        }
    }
    bool locked() const noexcept { return locked_; }
    QosScopedSlowpathLock(const QosScopedSlowpathLock&) = delete;
    QosScopedSlowpathLock& operator=(const QosScopedSlowpathLock&) = delete;

private:
    std::unique_lock<std::mutex> proc_lk_;
    int  fd_ = -1;
    bool locked_ = false;
};

inline uint64_t monotonic_now_ms_from_ns(uint64_t now_ns) noexcept {
    uint64_t ms = now_ns / 1000000ULL;
    return (ms == 0ULL) ? 1ULL : (ms & kQosHbMsMask);
}

inline uint64_t qos_ov_now_ms_from_ns(uint64_t now_ns) noexcept {
    uint64_t ms = (now_ns / 1000000ULL) & kQosOvMsMask;
    return (ms == 0ULL) ? 1ULL : ms;
}

// Coupled 64-bit slot control word (#546 P1-14 + #558 #8):
//   [59:58] = 2-bit QoS tier (0=CriticalRead, 1=PeerStream, 2=BgWrite)
//   [57:34] = 24-bit nonzero slot generation
//   [33:32] = 2-bit slot state (Free=0, Claiming=1, Active=2)
//   [31:0]  = 32-bit inflight_ops
inline constexpr uint64_t qos_make_ctrl(
    uint32_t state,
    uint32_t gen,
    uint32_t inflight,
    uint32_t tier = 0u) noexcept {
    return (static_cast<uint64_t>(tier & 0x3u) << 58u) |
           (static_cast<uint64_t>(gen & kQosGenMask) << 34u) |
           (static_cast<uint64_t>(state & 0x3u) << 32u) |
           static_cast<uint64_t>(inflight);
}

inline constexpr uint32_t qos_ctrl_tier(uint64_t ctrl) noexcept {
    return static_cast<uint32_t>((ctrl >> 58u) & 0x3u);
}

inline constexpr uint32_t qos_ctrl_state(uint64_t ctrl) noexcept {
    return static_cast<uint32_t>((ctrl >> 32u) & 0x3u);
}

inline constexpr uint32_t qos_ctrl_gen(uint64_t ctrl) noexcept {
    return static_cast<uint32_t>((ctrl >> 34u) & kQosGenMask);
}

inline constexpr uint32_t qos_ctrl_inflight(uint64_t ctrl) noexcept {
    return static_cast<uint32_t>(ctrl & 0xFFFFFFFFULL);
}

inline constexpr uint64_t qos_make_hb(uint32_t gen, uint64_t hb_ms) noexcept {
    return (static_cast<uint64_t>(gen & kQosGenMask) << 40u) |
           ((hb_ms == 0ULL ? 1ULL : hb_ms) & kQosHbMsMask);
}

inline constexpr uint32_t qos_hb_gen(uint64_t hb_word) noexcept {
    return static_cast<uint32_t>((hb_word >> 40u) & kQosGenMask);
}

inline constexpr uint64_t qos_hb_ms(uint64_t hb_word) noexcept {
    return hb_word & kQosHbMsMask;
}

inline constexpr uint32_t qos_next_nonzero_gen(uint32_t prev_gen) noexcept {
    uint32_t nxt = (prev_gen + 1u) & kQosGenMask;
    return (nxt == 0u) ? 1u : nxt;
}

inline constexpr bool qos_is_expected_pred_gen(uint32_t hb_g, uint32_t target_gen) noexcept {
    if (target_gen == 1u) {
        return (hb_g == 0u || hb_g == kQosGenMask);
    }
    return hb_g == (target_gen - 1u);
}

inline bool qos_publish_gen_heartbeat(
    const uint64_t* ctrl_word_ptr,
    uint64_t expected_ctrl,
    uint64_t* hb_word_ptr,
    uint32_t expected_gen,
    uint64_t now_ms) noexcept {
    uint64_t cur = __atomic_load_n(hb_word_ptr, __ATOMIC_ACQUIRE);
    while (qos_hb_gen(cur) == expected_gen) {
        if (__atomic_load_n(ctrl_word_ptr, __ATOMIC_ACQUIRE) != expected_ctrl) {
            return false;
        }
        const uint64_t eff_ms = std::max<uint64_t>(now_ms, qos_hb_ms(cur));
        const uint64_t des = qos_make_hb(expected_gen, eff_ms);
        if (cur == des ||
            __atomic_compare_exchange_n(
                hb_word_ptr, &cur, des, true, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
            return (__atomic_load_n(ctrl_word_ptr, __ATOMIC_ACQUIRE) == expected_ctrl);
        }
    }
    return false;
}

// Single-word atomic 64-bit overflow word (#553 P1-15 + #558 #9):
//   [63:48] = 16-bit nonzero epoch (bumped atomically on every lease-expiry reclaim)
//   [47:36] = 12-bit active overflow count in current epoch (0..4095)
//   [35:0]  = 36-bit monotonic last_active_ms (~795 days; published in the SAME CAS as count!)
inline constexpr uint64_t qos_make_overflow(
    uint32_t epoch,
    uint32_t count,
    uint64_t last_ms) noexcept {
    const uint32_t eff_ep =
        ((epoch & kQosOvEpochMask) == 0u) ? 1u : (epoch & kQosOvEpochMask);
    const uint32_t eff_cnt = (count > kQosOvCountMax) ? kQosOvCountMax : count;
    const uint64_t masked_ms = last_ms & kQosOvMsMask;
    const uint64_t eff_ms = (eff_cnt > 0u && masked_ms == 0ULL) ? 1ULL : masked_ms;
    return (static_cast<uint64_t>(eff_ep) << 48u) |
           (static_cast<uint64_t>(eff_cnt) << 36u) |
           eff_ms;
}

inline constexpr uint32_t qos_ov_epoch(uint64_t word) noexcept {
    const uint32_t ep = static_cast<uint32_t>((word >> 48u) & kQosOvEpochMask);
    return (ep == 0u) ? 1u : ep;
}

inline constexpr uint32_t qos_ov_count(uint64_t word) noexcept {
    return static_cast<uint32_t>((word >> 36u) & kQosOvCountMax);
}

inline constexpr uint64_t qos_ov_ms(uint64_t word) noexcept {
    return word & kQosOvMsMask;
}

inline constexpr uint32_t qos_next_nonzero_epoch16(uint32_t prev_ep) noexcept {
    const uint32_t nxt = (prev_ep + 1u) & kQosOvEpochMask;
    return (nxt == 0u) ? 1u : nxt;
}

// Rejects over-capacity admission (`cnt + delta > kQosOvCountMax`) with `false` instead of
// saturating/clamping so active holds are NEVER lost on exit (#562 #9)!
inline bool qos_overflow_enter_atomic(
    uint64_t* ov_word,
    uint32_t delta,
    uint64_t now_ms,
    uint32_t* out_epoch) noexcept {
    if (delta == 0u || delta > kQosOvCountMax) {
        return false;
    }
    const uint64_t cur_ms =
        ((now_ms & kQosOvMsMask) == 0ULL) ? 1ULL : (now_ms & kQosOvMsMask);
    uint64_t cur = __atomic_load_n(ov_word, __ATOMIC_ACQUIRE);
    for (;;) {
        const uint32_t ep = qos_ov_epoch(cur);
        const uint32_t cnt = qos_ov_count(cur);
        if (cnt >= kQosOvCountMax || delta > (kQosOvCountMax - cnt)) {
            return false;
        }
        const uint32_t nxt_cnt = cnt + delta;
        const uint64_t prev_ms = (cnt > 0u) ? qos_ov_ms(cur) : 0ULL;
        const uint64_t eff_ms = std::max<uint64_t>(cur_ms, prev_ms);
        const uint64_t des = qos_make_overflow(ep, nxt_cnt, eff_ms);
        if (__atomic_compare_exchange_n(
                ov_word, &cur, des, true, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
            if (out_epoch) *out_epoch = ep;
            return true;
        }
    }
}

inline void qos_overflow_heartbeat_atomic(
    uint64_t* ov_word,
    uint32_t expected_epoch,
    uint64_t now_ms) noexcept {
    if (expected_epoch == 0u) return;
    const uint64_t cur_ms =
        ((now_ms & kQosOvMsMask) == 0ULL) ? 1ULL : (now_ms & kQosOvMsMask);
    uint64_t cur = __atomic_load_n(ov_word, __ATOMIC_ACQUIRE);
    while (qos_ov_epoch(cur) == expected_epoch) {
        const uint32_t cnt = qos_ov_count(cur);
        if (cnt == 0u) return;
        const uint64_t eff_ms = std::max<uint64_t>(cur_ms, qos_ov_ms(cur));
        const uint64_t des = qos_make_overflow(expected_epoch, cnt, eff_ms);
        if (cur == des ||
            __atomic_compare_exchange_n(
                ov_word, &cur, des, true, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
            return;
        }
    }
}

// Decrements overflow count ONLY if `ov_word`'s epoch STILL equals `expected_epoch`,
// updating `(count, last_active_ms)` together in one 64-bit CAS (#553 P1-15 + #558 #9).
inline std::pair<bool, uint32_t> qos_overflow_exit_if_epoch(
    uint64_t* ov_word,
    uint32_t expected_epoch,
    uint32_t delta,
    uint64_t now_ms) noexcept {
    if (expected_epoch == 0u || delta == 0u) {
        return {false, qos_ov_count(__atomic_load_n(ov_word, __ATOMIC_ACQUIRE))};
    }
    const uint64_t cur_ms =
        ((now_ms & kQosOvMsMask) == 0ULL) ? 1ULL : (now_ms & kQosOvMsMask);
    uint64_t cur = __atomic_load_n(ov_word, __ATOMIC_ACQUIRE);
    while (qos_ov_epoch(cur) == expected_epoch) {
        const uint32_t cnt = qos_ov_count(cur);
        if (cnt == 0u) {
            return {false, 0u};
        }
        const uint32_t nxt_cnt = (cnt > delta) ? (cnt - delta) : 0u;
        const uint64_t eff_ms =
            (nxt_cnt == 0u) ? 0ULL : std::max<uint64_t>(cur_ms, qos_ov_ms(cur));
        const uint64_t des = qos_make_overflow(expected_epoch, nxt_cnt, eff_ms);
        if (__atomic_compare_exchange_n(
                ov_word, &cur, des, true, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
            return {true, nxt_cnt};
        }
    }
    return {false, qos_ov_count(cur)};
}

struct alignas(64) DS41NvmeQosHeaderRaw {
    char     magic[8];  // "DS41QOS5"
    uint32_t version;
    uint32_t num_slots;
    uint64_t stale_reclaims_total;
    uint64_t tier0_last_drain_ns;
    uint64_t tier1_last_drain_ns;
    uint64_t tier2_throttled_waves;
    uint32_t last_tier2_write_qd;
    uint32_t _pad0;
    uint64_t tier0_overflow_inflight;  // Shared atomic overflow hold for >=17th critical readers (#546 P1-15)
    uint64_t tier0_overflow_last_ns;
    uint64_t tier1_overflow_inflight;
    uint64_t tier1_overflow_last_ns;
    uint8_t  _pad[160];
};

struct alignas(64) DS41NvmeQosSlotRaw {
    uint64_t ctrl;              // Atomic 64-bit [57:34]=gen(24b), [33:32]=state(2b), [31:0]=inflight_ops (#546 P1-14)
    uint32_t tier;
    uint32_t _reserved0;
    int32_t  owner_pid;
    uint32_t owner_tid_hash;
    uint64_t pid_ns_inum;
    uint64_t proc_start_ticks;
    uint64_t hb_gen;            // Atomic 64-bit [63:40]=gen(24b), [39:0]=heartbeat_ms(40b) (#546 P1-14)
    uint64_t last_active_ns;
    uint64_t reclaim_count;
    uint8_t  _pad[56];
};

static_assert(sizeof(DS41NvmeQosHeaderRaw) == 256, "QoS header must be 256 B");
static_assert(sizeof(DS41NvmeQosSlotRaw) == 128, "QoS slot must be 128 B");
static_assert(sizeof(DS41NvmeQosHeaderRaw) + kQosMaxSlots * sizeof(DS41NvmeQosSlotRaw) <= kQosPageBytes,
              "QoS table must fit in single 4096 B page");

struct DS41NvmeQosPage {
    DS41NvmeQosHeaderRaw hdr;
    DS41NvmeQosSlotRaw   slots[kQosMaxSlots];
};

inline bool qos_slot_owner_is_dead_or_stale(
    const DS41NvmeQosSlotRaw& slot,
    int32_t owner_pid,
    uint64_t owner_ns,
    uint64_t owner_ticks,
    uint64_t hb_ms,
    uint32_t inflight,
    uint64_t my_pid_ns,
    uint64_t now_ms,
    uint64_t lease_timeout_ms) noexcept {
    if (owner_pid <= 0) return true;
    // Fast-path same-PID-namespace process death / PID-reuse check (0 ms lag on SIGKILL!)
    const bool same_ns = (my_pid_ns == 0ULL && owner_ns == 0ULL) ||
                         (my_pid_ns != 0ULL && owner_ns == my_pid_ns);
    if (same_ns) {
        if (::kill(static_cast<pid_t>(owner_pid), 0) != 0 && errno == ESRCH) {
            return true;
        }
#if defined(__linux__)
        if (owner_ticks != 0ULL) {
            uint64_t live_ticks = read_proc_starttime_ticks(owner_pid);
            if (live_ticks == 0ULL || live_ticks != owner_ticks) {
                return true;
            }
        }
#else
        (void)owner_ticks;
#endif
    }
    // Cross-PID-namespace (or hung/SIGSTOPped owner) monotonic heartbeat lease check:
    // active inflight slots expire after `lease_timeout_ms`; idle slots expire after 15x lease.
    const uint64_t eff_timeout_ms = (inflight > 0u) ? lease_timeout_ms : (lease_timeout_ms * 15ULL);
    if (hb_ms > 0ULL && now_ms > hb_ms && (now_ms - hb_ms) > eff_timeout_ms) {
        return true;
    }
    (void)slot;
    return false;
}

inline uint32_t qos_scan_and_reclaim(
    DS41NvmeQosPage* page,
    uint64_t my_pid_ns,
    uint64_t lease_timeout_ns,
    uint32_t* out_active_slots,
    uint32_t* out_t0,
    uint32_t* out_t1,
    uint32_t* out_t2) noexcept {
    uint32_t reclaimed = 0u;
    uint32_t active = 0u;
    uint32_t t0 = 0u;
    uint32_t t1 = 0u;
    uint32_t t2 = 0u;
    const uint64_t now_ns = monotonic_now_ns();
    const uint64_t now_ms = monotonic_now_ms_from_ns(now_ns);
    const uint64_t lease_ms = std::max<uint64_t>(1ULL, (lease_timeout_ns + 999999ULL) / 1000000ULL);

    for (uint32_t i = 0; i < kQosMaxSlots; ++i) {
        DS41NvmeQosSlotRaw& sl = page->slots[i];
        uint64_t ctrl_snap = __atomic_load_n(&sl.ctrl, __ATOMIC_ACQUIRE);
        const uint32_t st  = qos_ctrl_state(ctrl_snap);
        const uint32_t gen = qos_ctrl_gen(ctrl_snap);
        const uint32_t inf = qos_ctrl_inflight(ctrl_snap);
        if (st == kQosSlotClaiming) {
            uint64_t hb_c = __atomic_load_n(&sl.hb_gen, __ATOMIC_ACQUIRE);
            if (__atomic_load_n(&sl.ctrl, __ATOMIC_ACQUIRE) != ctrl_snap) {
                continue;
            }
            if (qos_hb_gen(hb_c) != gen) {
                // P1-14 (#553): Permit ONLY the exact expected predecessor generation AND
                // revalidate the exact `ctrl_snap` word before CASing `hb_gen`! Because no
                // slot ever exits `Claiming(gen)` while `qos_hb_gen(hb_gen)` is still at
                // `pred(gen)`, `hb_c` cannot match if the slot moved on to a newer owner.
                if (!qos_is_expected_pred_gen(qos_hb_gen(hb_c), gen)) {
                    continue;
                }
                if (__atomic_load_n(&sl.ctrl, __ATOMIC_ACQUIRE) != ctrl_snap) {
                    continue;
                }
                const uint64_t init_hb = qos_make_hb(gen, now_ms);
                (void)__atomic_compare_exchange_n(
                    &sl.hb_gen, &hb_c, init_hb, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE);
                continue;
            }
            const uint64_t claim_ms = qos_hb_ms(hb_c);
            if (claim_ms > 0ULL && now_ms > claim_ms && (now_ms - claim_ms) > lease_ms) {
                uint64_t expected_c = ctrl_snap;
                const uint32_t next_gc = qos_next_nonzero_gen(gen);
                const uint64_t reclaim_claiming = qos_make_ctrl(kQosSlotClaiming, next_gc, 0u);
                if (__atomic_compare_exchange_n(
                        &sl.ctrl, &expected_c, reclaim_claiming, false,
                        __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
                    // Advance `hb_gen` from exact predecessor `gen` -> `next_gc` BEFORE publishing `Free(next_gc)`!
                    uint64_t exp_hb_c = hb_c;
                    while (qos_hb_gen(exp_hb_c) == gen &&
                           __atomic_load_n(&sl.ctrl, __ATOMIC_ACQUIRE) == reclaim_claiming) {
                        if (__atomic_compare_exchange_n(
                                &sl.hb_gen, &exp_hb_c, qos_make_hb(next_gc, now_ms), true,
                                __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
                            break;
                        }
                    }
                    if (qos_hb_gen(__atomic_load_n(&sl.hb_gen, __ATOMIC_ACQUIRE)) == next_gc) {
                        uint64_t exp_rc = reclaim_claiming;
                        if (__atomic_compare_exchange_n(
                                &sl.ctrl, &exp_rc, qos_make_ctrl(kQosSlotFree, next_gc, 0u), false,
                                __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
                            __atomic_fetch_add(&page->hdr.stale_reclaims_total, 1ULL, __ATOMIC_RELAXED);
                            reclaimed++;
                        }
                    }
                }
            }
            continue;
        }
        if (st != kQosSlotActive) continue;

        const int32_t  opid    = __atomic_load_n(&sl.owner_pid, __ATOMIC_RELAXED);
        const uint64_t ons     = __atomic_load_n(&sl.pid_ns_inum, __ATOMIC_RELAXED);
        const uint64_t oticks  = __atomic_load_n(&sl.proc_start_ticks, __ATOMIC_RELAXED);
        const uint64_t hb_snap = __atomic_load_n(&sl.hb_gen, __ATOMIC_ACQUIRE);
        const uint32_t tier    = qos_ctrl_tier(ctrl_snap);

        // Generation-pair `ctrl` and `hb_gen` BEFORE evaluating staleness (#546/#553 P1-14):
        if (__atomic_load_n(&sl.ctrl, __ATOMIC_ACQUIRE) != ctrl_snap ||
            qos_hb_gen(hb_snap) != gen) {
            continue;
        }
        const uint64_t hb_verified = __atomic_load_n(&sl.hb_gen, __ATOMIC_ACQUIRE);
        if (qos_hb_gen(hb_verified) != gen ||
            __atomic_load_n(&sl.ctrl, __ATOMIC_ACQUIRE) != ctrl_snap) {
            continue;
        }

        if (qos_slot_owner_is_dead_or_stale(
                sl, opid, ons, oticks, qos_hb_ms(hb_verified), inf, my_pid_ns, now_ms, lease_ms)) {
            uint64_t expected_a = ctrl_snap;
            const uint32_t next_g = qos_next_nonzero_gen(gen);
            const uint64_t claiming_ctrl = qos_make_ctrl(kQosSlotClaiming, next_g, 0u);
            if (__atomic_compare_exchange_n(
                    &sl.ctrl, &expected_a, claiming_ctrl, false,
                    __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
                uint64_t exp_hb = hb_verified;
                while (qos_hb_gen(exp_hb) == gen &&
                       __atomic_load_n(&sl.ctrl, __ATOMIC_ACQUIRE) == claiming_ctrl) {
                    if (__atomic_compare_exchange_n(
                            &sl.hb_gen, &exp_hb, qos_make_hb(next_g, now_ms), true,
                            __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
                        break;
                    }
                }
                __atomic_store_n(&sl.owner_pid, 0, __ATOMIC_RELAXED);
                __atomic_fetch_add(&sl.reclaim_count, 1ULL, __ATOMIC_RELAXED);
                __atomic_fetch_add(&page->hdr.stale_reclaims_total, 1ULL, __ATOMIC_RELAXED);
                if (qos_hb_gen(__atomic_load_n(&sl.hb_gen, __ATOMIC_ACQUIRE)) == next_g) {
                    uint64_t exp_claim = claiming_ctrl;
                    (void)__atomic_compare_exchange_n(
                        &sl.ctrl, &exp_claim, qos_make_ctrl(kQosSlotFree, next_g, 0u), false,
                        __ATOMIC_ACQ_REL, __ATOMIC_RELAXED);
                }
                reclaimed++;
                continue;
            }
            continue;
        }

        active++;
        if (tier == DS41_NVME_QOS_TIER0_CRITICAL_READ) {
            t0 += inf;
        } else if (tier == DS41_NVME_QOS_TIER1_PEER_STREAM) {
            t1 += inf;
        } else {
            t2 += inf;
        }
    }

    // Fold in single-word `[epoch:16 | count:12 | ms:36]` overflow-hold counters (#546/#553 P1-15 + #558 #9)
    const uint64_t ov_now_ms = qos_ov_now_ms_from_ns(now_ns);
    uint64_t ov0 = __atomic_load_n(&page->hdr.tier0_overflow_inflight, __ATOMIC_ACQUIRE);
    uint32_t ov0_cnt = qos_ov_count(ov0);
    if (ov0_cnt > 0u) {
        const uint64_t ov0_ms = qos_ov_ms(ov0);
        if (ov0_ms > 0ULL && ov_now_ms > ov0_ms && (ov_now_ms - ov0_ms) > lease_ms) {
            uint64_t exp_ov0 = ov0;
            const uint32_t next_ep0 = qos_next_nonzero_epoch16(qos_ov_epoch(ov0));
            if (__atomic_compare_exchange_n(
                    &page->hdr.tier0_overflow_inflight, &exp_ov0,
                    qos_make_overflow(next_ep0, 0u, 0ULL), false,
                    __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
                __atomic_fetch_add(&page->hdr.stale_reclaims_total, 1ULL, __ATOMIC_RELAXED);
                reclaimed++;
                ov0_cnt = 0u;
            } else {
                ov0_cnt = qos_ov_count(exp_ov0);
            }
        }
        t0 += ov0_cnt;
    }

    uint64_t ov1 = __atomic_load_n(&page->hdr.tier1_overflow_inflight, __ATOMIC_ACQUIRE);
    uint32_t ov1_cnt = qos_ov_count(ov1);
    if (ov1_cnt > 0u) {
        const uint64_t ov1_ms = qos_ov_ms(ov1);
        if (ov1_ms > 0ULL && ov_now_ms > ov1_ms && (ov_now_ms - ov1_ms) > lease_ms) {
            uint64_t exp_ov1 = ov1;
            const uint32_t next_ep1 = qos_next_nonzero_epoch16(qos_ov_epoch(ov1));
            if (__atomic_compare_exchange_n(
                    &page->hdr.tier1_overflow_inflight, &exp_ov1,
                    qos_make_overflow(next_ep1, 0u, 0ULL), false,
                    __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
                __atomic_fetch_add(&page->hdr.stale_reclaims_total, 1ULL, __ATOMIC_RELAXED);
                reclaimed++;
                ov1_cnt = 0u;
            } else {
                ov1_cnt = qos_ov_count(exp_ov1);
            }
        }
        t1 += ov1_cnt;
    }

    if (out_active_slots) *out_active_slots = active;
    if (out_t0) *out_t0 = t0;
    if (out_t1) *out_t1 = t1;
    if (out_t2) *out_t2 = t2;
    return reclaimed;
}

}  // namespace

struct DS41NvmeQosHandle {
    std::string      path;
    int              qos_fd = -1;
    DS41NvmeQosPage* page = nullptr;
    uint32_t         tier = DS41_NVME_QOS_TIER2_BG_WRITE;
    uint32_t         slot_idx = UINT32_MAX;
    uint32_t         my_gen = 0u;
    uint32_t         overflow_inflight = 0u;
    uint32_t         overflow_epoch = 0u;
    int32_t          my_pid = 0;
    uint64_t         my_pid_ns = 0ULL;
    uint64_t         my_start_ticks = 0ULL;
    uint64_t         lease_timeout_ns = kQosDefaultLeaseNs;
};

namespace {

DS41NvmeQosPage* map_or_init_qos_page(const char* qos_path, int* out_fd = nullptr) noexcept {
    if (out_fd) *out_fd = -1;
    if (!qos_path || !qos_path[0]) return nullptr;
    int fd = ::open(qos_path, O_RDWR | O_CREAT, 0666);
    if (fd < 0) return nullptr;

    // Cross-process / cross-container serialized page initialization via flock (#538 P1-14):
    // guarantees ftruncate + header/slot initialization completes atomically before any peer
    // observes the page, and NEVER overwrites a claimed version word back to zero!
    while (::flock(fd, LOCK_EX) != 0) {
        if (errno == EINTR) continue;
        int saved = errno;
        ::close(fd);
        errno = saved;
        return nullptr;
    }

    struct stat sb{};
    if (::fstat(fd, &sb) != 0) {
        int saved = errno;
        (void)::flock(fd, LOCK_UN);
        ::close(fd);
        errno = saved;
        return nullptr;
    }
    if (static_cast<size_t>(sb.st_size) < kQosPageBytes) {
        if (::ftruncate(fd, static_cast<off_t>(kQosPageBytes)) != 0) {
            int saved = errno;
            (void)::flock(fd, LOCK_UN);
            ::close(fd);
            errno = saved;
            return nullptr;
        }
    }
    void* mem = ::mmap(nullptr, kQosPageBytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (mem == MAP_FAILED || !mem) {
        int saved = errno;
        (void)::flock(fd, LOCK_UN);
        ::close(fd);
        errno = saved;
        return nullptr;
    }
    auto* page = static_cast<DS41NvmeQosPage*>(mem);

    const uint32_t ver = __atomic_load_n(&page->hdr.version, __ATOMIC_ACQUIRE);
    if (ver != kQosMagicVer ||
        std::memcmp(page->hdr.magic, "DS41QOS5", 8) != 0 ||
        page->hdr.num_slots != kQosMaxSlots) {
        std::memset(page->slots, 0, sizeof(page->slots));
        page->hdr.num_slots               = kQosMaxSlots;
        page->hdr.stale_reclaims_total    = 0ULL;
        page->hdr.tier0_last_drain_ns     = 0ULL;
        page->hdr.tier1_last_drain_ns     = 0ULL;
        page->hdr.tier2_throttled_waves   = 0ULL;
        page->hdr.last_tier2_write_qd     = 0u;
        page->hdr._pad0                   = 0u;
        page->hdr.tier0_overflow_inflight = qos_make_overflow(1u, 0u, 0ULL);
        page->hdr.tier0_overflow_last_ns  = 0ULL;
        page->hdr.tier1_overflow_inflight = qos_make_overflow(1u, 0u, 0ULL);
        page->hdr.tier1_overflow_last_ns  = 0ULL;
        std::memset(page->hdr._pad, 0, sizeof(page->hdr._pad));
        std::memcpy(page->hdr.magic, "DS41QOS5", 8);
        __atomic_store_n(&page->hdr.version, kQosMagicVer, __ATOMIC_RELEASE);
    }

    (void)::flock(fd, LOCK_UN);
    if (out_fd) {
        *out_fd = fd;
    } else {
        ::close(fd);
    }
    return page;
}

// Caller MUST hold `QosScopedSlowpathLock(h->qos_fd)` (#558 #8)!
bool claim_qos_slot_locked(DS41NvmeQosHandle* h, uint32_t initial_inflight = 0u) noexcept {
    if (!h || !h->page) return false;
    (void)qos_scan_and_reclaim(
        h->page, h->my_pid_ns, h->lease_timeout_ns, nullptr, nullptr, nullptr, nullptr);
    const uint64_t now_ns = monotonic_now_ns();
    const uint64_t now_ms = monotonic_now_ms_from_ns(now_ns);
    const uint32_t tid_h = static_cast<uint32_t>(
        std::hash<std::thread::id>{}(std::this_thread::get_id()));
    // P1-15 (#546): Reserve `kQosReservedTier0Slots` (`[12..15]`) exclusively for Tier-0 Critical Readers!
    const uint32_t slot_limit =
        (h->tier == DS41_NVME_QOS_TIER0_CRITICAL_READ)
            ? kQosMaxSlots
            : (kQosMaxSlots - kQosReservedTier0Slots);

    for (uint32_t i = 0; i < slot_limit; ++i) {
        DS41NvmeQosSlotRaw& sl = h->page->slots[i];
        uint64_t ctrl_cur = __atomic_load_n(&sl.ctrl, __ATOMIC_ACQUIRE);
        if (qos_ctrl_state(ctrl_cur) != kQosSlotFree) continue;
        const uint32_t prev_gen = qos_ctrl_gen(ctrl_cur);
        const uint32_t new_gen = qos_next_nonzero_gen(prev_gen);
        const uint64_t claiming_ctrl = qos_make_ctrl(kQosSlotClaiming, new_gen, 0u, h->tier);
        if (__atomic_compare_exchange_n(
                &sl.ctrl, &ctrl_cur, claiming_ctrl, false,
                __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
            // Publish `(new_gen, now_ms)` into `hb_gen` FIRST via CAS while verifying exact
            // `ctrl == claiming_ctrl` AND permitting ONLY expected predecessor `prev_gen` (#553 P1-14)!
            uint64_t hb_prev = __atomic_load_n(&sl.hb_gen, __ATOMIC_ACQUIRE);
            while (qos_hb_gen(hb_prev) != new_gen) {
                if (__atomic_load_n(&sl.ctrl, __ATOMIC_ACQUIRE) != claiming_ctrl) {
                    break;
                }
                if (qos_hb_gen(hb_prev) != prev_gen &&
                    !qos_is_expected_pred_gen(qos_hb_gen(hb_prev), new_gen)) {
                    break;
                }
                if (__atomic_compare_exchange_n(
                        &sl.hb_gen, &hb_prev, qos_make_hb(new_gen, now_ms), true,
                        __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
                    break;
                }
            }
            if (__atomic_load_n(&sl.ctrl, __ATOMIC_ACQUIRE) != claiming_ctrl ||
                qos_hb_gen(__atomic_load_n(&sl.hb_gen, __ATOMIC_ACQUIRE)) != new_gen) {
                continue;
            }
            __atomic_store_n(&sl.tier, h->tier, __ATOMIC_RELAXED);
            __atomic_store_n(&sl.owner_pid, h->my_pid, __ATOMIC_RELAXED);
            __atomic_store_n(&sl.owner_tid_hash, tid_h, __ATOMIC_RELAXED);
            __atomic_store_n(&sl.pid_ns_inum, h->my_pid_ns, __ATOMIC_RELAXED);
            __atomic_store_n(&sl.proc_start_ticks, h->my_start_ticks, __ATOMIC_RELAXED);
            __atomic_store_n(&sl.last_active_ns, now_ns, __ATOMIC_RELAXED);
            if (!qos_publish_gen_heartbeat(
                    &sl.ctrl,
                    claiming_ctrl,
                    &sl.hb_gen,
                    new_gen,
                    monotonic_now_ms_from_ns(monotonic_now_ns()))) {
                continue;
            }

            uint64_t exp_claim = claiming_ctrl;
            const uint64_t active_ctrl =
                qos_make_ctrl(kQosSlotActive, new_gen, initial_inflight, h->tier);
            if (__atomic_compare_exchange_n(
                    &sl.ctrl, &exp_claim, active_ctrl, false,
                    __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
                h->slot_idx = i;
                h->my_gen = new_gen;
                return true;
            }
        }
    }
    h->slot_idx = UINT32_MAX;
    h->my_gen = 0u;
    return false;
}

}  // namespace

struct DS41KvStore {
    std::string ring_path;
    std::string idx_path;
    std::string cpuset_spec;
    uint64_t    capacity_bytes = 0;
    uint32_t    queue_depth    = kDefaultQueueDepth;
    uint32_t    block_align    = kMinBlockAlign;
    size_t      bounce_half_bytes = 0;
    int         verify_crc     = 1;
    int         direct_active  = 0;
    int         cuda_active    = 0;
    int         cuda_device    = -1;

    int            fd = -1;
    UringRwBackend uring;
    bool           uring_fallback_posix = false;

    // Double-buffered 64 KiB-aligned pinned UMA bounce pool for cudaMalloc / unaligned / multi-seg
    DS41KvUmaBuffer bounce[2]{};
    void*           cuda_stream = nullptr;
    bool               qos_enabled      = false;
    DS41NvmeQosHandle* qos_read_handle  = nullptr;
    DS41NvmeQosHandle* qos_write_handle = nullptr;
    uint32_t           qos_cur_write_qd = 16u;
    uint32_t           qos_quiet_streak = 0u;

    // Index state guarded by index_mu; index file write/fsync/rename serialized by
    // idx_io_mu so disk I/O NEVER blocks concurrent contains/read/write index_mu ops.
    // Lock ordering invariant: ALWAYS acquire idx_io_mu BEFORE index_mu.
    std::mutex idx_io_mu;
    std::mutex index_mu;
    std::unordered_map<Key256, IndexEntry, Key256Hash> index;
    std::map<uint64_t, Key256> offset_to_key;
    uint64_t write_cursor = 0;
    uint64_t used_bytes   = 0;
    uint64_t generation   = 1;
    uint64_t lru_clock    = 1;

    // Telemetry counters (atomics / stats_mu)
    std::atomic<uint64_t> writes_ok{0};
    std::atomic<uint64_t> reads_ok{0};
    std::atomic<uint64_t> read_misses{0};
    std::atomic<uint64_t> crc_errors{0};
    std::atomic<uint64_t> evictions{0};
    std::atomic<uint64_t> bytes_written{0};
    std::atomic<uint64_t> bytes_read{0};
    std::atomic<uint64_t> zero_copy_ops{0};
    std::atomic<uint64_t> bounce_ops{0};
    std::atomic<double>   last_write_gibs{0.0};
    std::atomic<double>   last_read_gibs{0.0};

    // Async worker queue + completion queue
    std::mutex                   q_mu;
    std::condition_variable      q_cv;
    std::deque<PendingJob>       pending_q;
    std::unordered_set<uint64_t> active_jobs;
    std::atomic<uint64_t>        next_job_id{1};
    bool                         stop_requested = false;

    std::mutex                   comp_mu;
    std::condition_variable      comp_cv;
    std::deque<DS41KvCompletion> comp_q;

    std::thread worker;

    // ----- Index Persistence -----
    bool load_index_unlocked() {
        int ifd = ::open(idx_path.c_str(), O_RDONLY);
        if (ifd < 0) return false;
        PersistedIdxHeader hdr{};
        bool ok = read_all_fd(ifd, &hdr, sizeof(hdr));
        if (!ok || std::memcmp(hdr.magic, kIdxMagic, 8) != 0 ||
            hdr.version != kIdxVersion ||
            hdr.block_align != block_align ||
            hdr.capacity_bytes != capacity_bytes) {
            ::close(ifd);
            return false;
        }
        PersistedIdxHeader hdr_check = hdr;
        hdr_check.header_crc32c = 0;
        if (crc32c_compute(&hdr_check, sizeof(hdr_check)) != hdr.header_crc32c) {
            ::close(ifd);
            return false;
        }
        if (hdr.num_entries > (capacity_bytes / block_align) + 1) {
            ::close(ifd);
            return false;
        }
        std::vector<PersistedIdxRecord> recs(static_cast<size_t>(hdr.num_entries));
        if (!recs.empty()) {
            if (!read_all_fd(ifd, recs.data(), recs.size() * sizeof(PersistedIdxRecord))) {
                ::close(ifd);
                return false;
            }
            if (crc32c_compute(recs.data(), recs.size() * sizeof(PersistedIdxRecord)) != hdr.table_crc32c) {
                ::close(ifd);
                return false;
            }
        }
        ::close(ifd);

        index.clear();
        offset_to_key.clear();
        used_bytes = 0;
        uint64_t max_lru = 1;
        for (const auto& r : recs) {
            if ((r.offset % block_align) != 0 || (r.aligned_bytes % block_align) != 0 ||
                r.aligned_bytes < r.payload_bytes ||
                r.offset + r.aligned_bytes > capacity_bytes) {
                index.clear();
                offset_to_key.clear();
                used_bytes = 0;
                return false;
            }
            Key256 k{};
            std::memcpy(k.bytes.data(), r.key, DS41_KV_KEY_BYTES);
            IndexEntry e;
            e.offset        = r.offset;
            e.payload_bytes = r.payload_bytes;
            e.aligned_bytes = r.aligned_bytes;
            e.crc32c        = r.crc32c;
            e.flags         = r.flags;
            e.lru_seq       = r.lru_seq;
            index[k] = e;
            offset_to_key[e.offset] = k;
            used_bytes += e.aligned_bytes;
            if (e.lru_seq > max_lru) max_lru = e.lru_seq;
        }
        write_cursor = (hdr.write_cursor < capacity_bytes && (hdr.write_cursor % block_align) == 0)
                           ? hdr.write_cursor
                           : 0;
        generation = hdr.generation + 1;
        lru_clock  = max_lru + 1;
        return true;
    }

    int save_index_unlocked_io() {
        std::lock_guard<std::mutex> io_lk(idx_io_mu);
        std::vector<PersistedIdxRecord> recs;
        uint64_t snap_write_cursor = 0;
        uint64_t snap_generation   = 0;
        {
            std::lock_guard<std::mutex> lk(index_mu);
            recs.reserve(index.size());
            for (const auto& kv : index) {
                PersistedIdxRecord r{};
                std::memcpy(r.key, kv.first.bytes.data(), DS41_KV_KEY_BYTES);
                r.offset        = kv.second.offset;
                r.payload_bytes = kv.second.payload_bytes;
                r.aligned_bytes = kv.second.aligned_bytes;
                r.crc32c        = kv.second.crc32c;
                r.flags         = kv.second.flags;
                r.lru_seq       = kv.second.lru_seq;
                recs.push_back(r);
            }
            snap_write_cursor = write_cursor;
            snap_generation   = generation;
        }
        // index_mu is now RELEASED before sorting, CRC32C, write(), fsync(), and rename().
        // Sort ascending by 32B SHA-256 key so mmap readers (`kvpeer_v062` / `DS41KvRoIndex`)
        // can binary-search directly in-place with zero heap allocation (reserved[0] = 1).
        std::sort(recs.begin(), recs.end(), [](const PersistedIdxRecord& a, const PersistedIdxRecord& b) {
            return std::memcmp(a.key, b.key, DS41_KV_KEY_BYTES) < 0;
        });

        PersistedIdxHeader hdr{};
        std::memcpy(hdr.magic, kIdxMagic, 8);
        hdr.version        = kIdxVersion;
        hdr.block_align    = block_align;
        hdr.capacity_bytes = capacity_bytes;
        hdr.write_cursor   = snap_write_cursor;
        hdr.generation     = snap_generation;
        hdr.num_entries    = static_cast<uint64_t>(recs.size());
        hdr.reserved[0]    = 1u;  // kIdxFlagSorted
        hdr.table_crc32c   = recs.empty() ? 0u : crc32c_compute(recs.data(), recs.size() * sizeof(PersistedIdxRecord));
        hdr.header_crc32c  = 0;
        hdr.header_crc32c  = crc32c_compute(&hdr, sizeof(hdr));

        std::string tmp_path = idx_path + ".tmp";
        int ifd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (ifd < 0) return -errno;
        bool ok = write_all_fd(ifd, &hdr, sizeof(hdr));
        if (ok && !recs.empty()) {
            ok = write_all_fd(ifd, recs.data(), recs.size() * sizeof(PersistedIdxRecord));
        }
        if (ok && ::fsync(ifd) != 0) ok = false;
        int saved_err = ok ? 0 : -errno;
        ::close(ifd);
        if (!ok) {
            ::unlink(tmp_path.c_str());
            return saved_err ? saved_err : -EIO;
        }
        if (::rename(tmp_path.c_str(), idx_path.c_str()) != 0) {
            int err = -errno;
            ::unlink(tmp_path.c_str());
            return err;
        }
        return 0;
    }

    // ----- Ring Space Reservation (caller holds index_mu) -----
    uint64_t allocate_ring_extent_locked(uint32_t aligned_len, const Key256& incoming_key) {
        if (write_cursor + aligned_len > capacity_bytes) {
            write_cursor = 0;
        }
        const uint64_t start = write_cursor;
        const uint64_t end   = start + aligned_len;

        // Evict any live entries overlapping [start, end)
        auto it = offset_to_key.lower_bound(start);
        if (it != offset_to_key.begin()) {
            auto prev_it = std::prev(it);
            auto prev_e = index.find(prev_it->second);
            if (prev_e != index.end() && prev_it->first + prev_e->second.aligned_bytes > start) {
                used_bytes -= prev_e->second.aligned_bytes;
                index.erase(prev_e);
                offset_to_key.erase(prev_it);
                evictions.fetch_add(1, std::memory_order_relaxed);
            }
        }
        while (it != offset_to_key.end() && it->first < end) {
            auto e = index.find(it->second);
            if (e != index.end()) {
                used_bytes -= e->second.aligned_bytes;
                index.erase(e);
            }
            it = offset_to_key.erase(it);
            evictions.fetch_add(1, std::memory_order_relaxed);
        }

        // Remove any prior copy of incoming_key at another offset (idempotent overwrite)
        auto dup = index.find(incoming_key);
        if (dup != index.end()) {
            offset_to_key.erase(dup->second.offset);
            used_bytes -= dup->second.aligned_bytes;
            index.erase(dup);
        }

        write_cursor = (end >= capacity_bytes) ? 0 : end;
        return start;
    }

    // ----- Run io_uring or POSIX fallback -----
    int run_disk_ops_qd(std::vector<RwOpState>& ops, uint32_t eff_qd, bool is_write, uint64_t* bytes_out) {
        const uint32_t qd = std::max<uint32_t>(1u, std::min<uint32_t>(eff_qd, queue_depth));
        if (!uring_fallback_posix) {
            int rc = uring.run_ops(fd, ops, qd, is_write, bytes_out);
            if (rc < 0 && uring.aborted_inflight()) {
                // Closing the io_uring fd synchronously cancels/drains any kernel SQEs
                // so bounce buffers are never referenced after run_disk_ops returns.
                uring.close();
                if (uring.init(queue_depth) != 0) {
                    uring_fallback_posix = true;
                }
            }
            return rc;
        }
        uint64_t total = 0;
        for (auto& r : ops) {
            while (r.remaining > 0) {
                ssize_t n = is_write
                    ? ::pwrite(fd, r.buf, r.remaining, static_cast<off_t>(r.file_offset))
                    : ::pread(fd, r.buf, r.remaining, static_cast<off_t>(r.file_offset));
                if (n < 0) {
                    if (errno == EINTR) continue;
                    return -errno;
                }
                if (n == 0) return -EIO;
                r.buf += n;
                r.file_offset += static_cast<uint64_t>(n);
                r.remaining -= static_cast<uint32_t>(n);
                r.done += static_cast<uint32_t>(n);
                total += static_cast<uint64_t>(n);
            }
        }
        if (bytes_out) *bytes_out = total;
        return 0;
    }

    int run_disk_ops(std::vector<RwOpState>& ops, bool is_write, uint64_t* bytes_out) {
        return run_disk_ops_qd(ops, queue_depth, is_write, bytes_out);
    }

    void drop_page_cache_range(uint64_t offset, uint64_t len) {
#if defined(__linux__)
        if (!direct_active && len > 0) {
            (void)::posix_fadvise(fd, static_cast<off_t>(offset), static_cast<off_t>(len), POSIX_FADV_DONTNEED);
        }
#else
        (void)offset;
        (void)len;
#endif
    }

    // ----- Execute Write Job -----
    DS41KvCompletion execute_write_job(const PendingJob& job) {
        auto t0 = std::chrono::steady_clock::now();
        DS41KvCompletion comp{};
        comp.job_id      = job.job_id;
        comp.items_total = static_cast<uint32_t>(job.items.size());
        auto& cuda = CudaApi::get();

        uint64_t total_payload = 0;
        uint32_t items_ok = 0;
        int first_err = 0;

        size_t i = 0;
        int cur_buf = 0;
        while (i < job.items.size() && first_err == 0) {
            uint8_t* bounce_base = static_cast<uint8_t*>(bounce[cur_buf].host_ptr);
            size_t bounce_used = 0;
            bool need_cuda_sync = false;

            struct WaveEntry {
                size_t   item_idx;
                uint64_t file_offset;
                uint32_t payload_bytes;
                uint32_t aligned_bytes;
                uint8_t* io_buf;
                uint32_t crc;
                bool     used_bounce;
            };
            std::vector<WaveEntry> wave;
            std::vector<RwOpState> disk_ops;

            while (i < job.items.size()) {
                const auto& it = job.items[i];
                if (it.total_bytes == 0 || it.seg_count == 0) {
                    first_err = -EINVAL;
                    break;
                }
                const uint32_t aligned_len = static_cast<uint32_t>(align_up_u64(it.total_bytes, block_align));
                if (aligned_len > capacity_bytes) {
                    first_err = -ENOSPC;
                    break;
                }

                // Determine if eligible for zero-copy O_DIRECT DMA
                bool can_zc = false;
                uint8_t* zc_ptr = nullptr;
                if (it.seg_count == 1) {
                    const auto& seg = job.segments[it.seg_begin];
                    auto* raw_p = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(seg.ptr));
                    if (raw_p != nullptr) {
                        int ptr_cls = cuda_active ? cuda.classify_ptr(raw_p) : 0;
                        if (ptr_cls < 0) {
                            first_err = -EFAULT;
                            break;
                        }
                        if (ptr_cls == 0 &&
                            (seg.ptr % block_align) == 0 &&
                            (seg.size_bytes % block_align) == 0) {
                            can_zc = true;
                            zc_ptr = raw_p;
                        }
                    }
                }

                uint8_t* io_buf = nullptr;
                if (can_zc) {
                    io_buf = zc_ptr;
                    zero_copy_ops.fetch_add(1, std::memory_order_relaxed);
                } else {
                    if (aligned_len > bounce_half_bytes) {
                        first_err = -EMSGSIZE;
                        break;
                    }
                    if (bounce_used + aligned_len > bounce_half_bytes) {
                        // Flush current wave first
                        break;
                    }
                    io_buf = bounce_base + bounce_used;
                    bounce_used += aligned_len;
                    bounce_ops.fetch_add(1, std::memory_order_relaxed);

                    size_t dst_off = 0;
                    for (uint32_t s = 0; s < it.seg_count; ++s) {
                        const auto& seg = job.segments[it.seg_begin + s];
                        const void* src_p = reinterpret_cast<const void*>(static_cast<uintptr_t>(seg.ptr));
                        if (!src_p || seg.size_bytes == 0) {
                            first_err = -EINVAL;
                            break;
                        }
                        int ptr_cls = cuda_active ? cuda.classify_ptr(src_p) : 0;
                        if (ptr_cls < 0) {
                            first_err = -EFAULT;
                            break;
                        }
                        if (ptr_cls > 0) {
                            int crc_rc = cuda.memcpy_async(
                                io_buf + dst_off, src_p, seg.size_bytes, kCudaMemcpyDeviceToHost, cuda_stream);
                            if (crc_rc != 0) {
                                first_err = -EIO;
                                break;
                            }
                            need_cuda_sync = true;
                        } else {
                            std::memcpy(io_buf + dst_off, src_p, seg.size_bytes);
                        }
                        dst_off += seg.size_bytes;
                    }
                    if (first_err != 0) break;
                    if (aligned_len > it.total_bytes) {
                        std::memset(io_buf + it.total_bytes, 0, aligned_len - it.total_bytes);
                    }
                }

                uint64_t file_off = 0;
                {
                    std::lock_guard<std::mutex> lk(index_mu);
                    file_off = allocate_ring_extent_locked(aligned_len, it.key);
                }

                WaveEntry we{};
                we.item_idx      = i;
                we.file_offset   = file_off;
                we.payload_bytes = it.total_bytes;
                we.aligned_bytes = aligned_len;
                we.io_buf        = io_buf;
                we.used_bounce   = !can_zc;
                wave.push_back(we);
                disk_ops.push_back(RwOpState{file_off, io_buf, aligned_len, 0});
                i++;
            }

            // Always drain any queued D2H copies into bounce[cur_buf] BEFORE exiting
            // on error so no in-flight DMA outlives this wave or store teardown.
            if (need_cuda_sync && cuda_stream) {
                int s_rc = cuda.stream_sync(cuda_stream);
                need_cuda_sync = false;
                if (s_rc != 0 && first_err == 0) {
                    first_err = -EIO;
                }
            }

            if (first_err != 0 || wave.empty()) break;

            // Compute CRC32C over exact payload bytes before disk write
            for (auto& we : wave) {
                we.crc = crc32c_compute(we.io_buf, we.payload_bytes);
            }

            uint64_t disk_bytes = 0;
            int io_rc = 0;
            if (qos_enabled) {
                // v0.8.0 KV3 (#566 #8): Drained sub-wave background KV write pacing (`QD<=2` during Tier-0 reads,
                // AND permanent degraded `QD<=2` pacing if `.qos` open/`flock` failed so writes NEVER bypass QoS!).
                const uint32_t max_idle_qd = std::max<uint32_t>(1u, std::min<uint32_t>(queue_depth, 16u));
                size_t pos = 0;
                uint64_t paused_us_total = 0;
                while (pos < disk_ops.size() && io_rc == 0) {
                    if (qos_write_handle != nullptr && qos_read_handle != nullptr) {
                        uint32_t target_qd = ds41_nvme_qos_recommend_write_qd(
                            qos_write_handle, max_idle_qd, nullptr);
                        if (target_qd < qos_cur_write_qd) {
                            // Immediate step-down at drained sub-wave boundary when Tier-0/1 becomes active
                            qos_cur_write_qd = target_qd;
                            qos_quiet_streak = 0u;
                        } else if (target_qd > qos_cur_write_qd) {
                            // Hysteretic geometric step-up (2 -> 4 -> 8 -> 16) ONLY after 2 consecutive drained quiet sub-waves (#538 P1-15)
                            if (++qos_quiet_streak >= 2u) {
                                uint32_t doubled = std::max<uint32_t>(2u, qos_cur_write_qd * 2u);
                                qos_cur_write_qd = std::min<uint32_t>(target_qd, doubled);
                                qos_quiet_streak = 0u;
                            }
                        } else {
                            qos_quiet_streak = 0u;
                        }
                    } else {
                        qos_cur_write_qd = std::min<uint32_t>(2u, max_idle_qd);
                        qos_quiet_streak = 0u;
                    }
                    const int qos_enter_rc =
                        (qos_write_handle != nullptr)
                            ? ds41_nvme_qos_enter(
                                  qos_write_handle,
                                  static_cast<uint32_t>(std::max<uint32_t>(1u, qos_cur_write_qd)))
                            : -ENOLCK;
                    if (qos_enter_rc <= 0) {
                        // Fail-safe on degraded handle or saturated 16-slot QoS table: pace conservatively at QD<=2
                        qos_cur_write_qd = std::min<uint32_t>(qos_cur_write_qd, 2u);
                        qos_quiet_streak = 0u;
                    }
                    if (qos_cur_write_qd <= 2u && paused_us_total < 20000ULL) {
                        std::this_thread::sleep_for(std::chrono::microseconds(150));
                        paused_us_total += 150ULL;
                    }
                    const size_t sub_n = std::min<size_t>(
                        disk_ops.size() - pos, static_cast<size_t>(std::max<uint32_t>(1u, qos_cur_write_qd)));
                    std::vector<RwOpState> sub_ops(
                        disk_ops.begin() + static_cast<std::ptrdiff_t>(pos),
                        disk_ops.begin() + static_cast<std::ptrdiff_t>(pos + sub_n));
                    if (qos_write_handle != nullptr && qos_write_handle->page) {
                        __atomic_store_n(
                            &qos_write_handle->page->hdr.last_tier2_write_qd,
                            qos_cur_write_qd,
                            __ATOMIC_RELAXED);
                        if (qos_cur_write_qd <= 2u) {
                            __atomic_fetch_add(
                                &qos_write_handle->page->hdr.tier2_throttled_waves,
                                1ULL,
                                __ATOMIC_RELAXED);
                        }
                    }
                    uint64_t sub_bytes = 0;
                    io_rc = run_disk_ops_qd(sub_ops, qos_cur_write_qd, /*is_write=*/true, &sub_bytes);
                    if (qos_enter_rc > 0 && qos_write_handle != nullptr) {
                        ds41_nvme_qos_exit(
                            qos_write_handle,
                            static_cast<uint32_t>(std::max<uint32_t>(1u, qos_cur_write_qd)));
                    }
                    disk_bytes += sub_bytes;
                    pos += sub_n;
                }
            } else {
                io_rc = run_disk_ops(disk_ops, /*is_write=*/true, &disk_bytes);
            }
            if (io_rc != 0) {
                first_err = io_rc;
                break;
            }

            // Commit wave entries into content-addressed index
            {
                std::lock_guard<std::mutex> lk(index_mu);
                for (const auto& we : wave) {
                    const auto& it = job.items[we.item_idx];
                    IndexEntry e{};
                    e.offset        = we.file_offset;
                    e.payload_bytes = we.payload_bytes;
                    e.aligned_bytes = we.aligned_bytes;
                    e.crc32c        = we.crc;
                    e.flags         = 0;
                    e.lru_seq       = lru_clock++;
                    index[it.key] = e;
                    offset_to_key[e.offset] = it.key;
                    used_bytes += e.aligned_bytes;
                    total_payload += we.payload_bytes;
                    items_ok++;
                }
            }
            for (const auto& we : wave) {
                drop_page_cache_range(we.file_offset, we.aligned_bytes);
            }
            cur_buf ^= 1;
        }

        double us = elapsed_us_since(t0);
        comp.bytes_transferred = total_payload;
        comp.elapsed_us        = us;
        comp.items_ok          = items_ok;
        comp.status            = first_err;
        if (items_ok > 0) {
            writes_ok.fetch_add(items_ok, std::memory_order_relaxed);
            bytes_written.fetch_add(total_payload, std::memory_order_relaxed);
            if (us > 0.0) {
                last_write_gibs.store(
                    (static_cast<double>(total_payload) / (1024.0 * 1024.0 * 1024.0)) / (us * 1e-6),
                    std::memory_order_relaxed);
            }
        }
        return comp;
    }

    // ----- Execute Read Job (double-buffered NVMe DMA <-> cudaMemcpyAsync overlap) -----
    DS41KvCompletion execute_read_job(const PendingJob& job) {
        auto t0 = std::chrono::steady_clock::now();
        DS41KvCompletion comp{};
        comp.job_id      = job.job_id;
        comp.items_total = static_cast<uint32_t>(job.items.size());
        auto& cuda = CudaApi::get();

        // Snapshot index entries for all requested keys once under index_mu
        struct ResolvedItem {
            size_t     item_idx;
            IndexEntry entry;
            bool       found;
        };
        std::vector<ResolvedItem> resolved(job.items.size());
        int first_err = 0;
        {
            std::lock_guard<std::mutex> lk(index_mu);
            for (size_t idx = 0; idx < job.items.size(); ++idx) {
                auto it = index.find(job.items[idx].key);
                if (it == index.end()) {
                    resolved[idx] = {idx, IndexEntry{}, false};
                    read_misses.fetch_add(1, std::memory_order_relaxed);
                    if (first_err == 0) first_err = -ENOENT;
                } else {
                    it->second.lru_seq = lru_clock++;
                    resolved[idx] = {idx, it->second, true};
                }
            }
        }

        uint64_t total_payload = 0;
        uint32_t items_ok = 0;
        int cur_buf = 0;
        bool buf_cuda_busy[2] = {false, false};

        size_t i = 0;
        while (i < resolved.size()) {
            // Skip misses
            while (i < resolved.size() && !resolved[i].found) i++;
            if (i >= resolved.size()) break;

            // Ensure prior H2D copies from bounce[cur_buf] finished before reusing it
            if (buf_cuda_busy[cur_buf] && cuda_stream) {
                if (cuda.stream_sync(cuda_stream) != 0 && first_err == 0) first_err = -EIO;
                buf_cuda_busy[cur_buf] = false;
            }

            uint8_t* bounce_base = static_cast<uint8_t*>(bounce[cur_buf].host_ptr);
            size_t bounce_used = 0;

            struct ReadWaveEntry {
                size_t     item_idx;
                IndexEntry entry;
                uint8_t*   io_buf;
                bool       used_bounce;
            };
            std::vector<ReadWaveEntry> wave;
            std::vector<RwOpState> disk_ops;
            // #566 #9 Fix: Split oversized read batches into bounded sub-waves (`<= 64 << 4095`)
            const size_t max_read_wave_ops = static_cast<size_t>(
                std::max<uint32_t>(1u, std::min<uint32_t>(queue_depth, 64u)));

            while (i < resolved.size()) {
                if (disk_ops.size() >= max_read_wave_ops) {
                    break;
                }
                if (!resolved[i].found) {
                    i++;
                    continue;
                }
                const auto& res = resolved[i];
                const auto& it = job.items[res.item_idx];
                if (it.total_bytes != res.entry.payload_bytes) {
                    if (first_err == 0) first_err = -EINVAL;
                    i++;
                    continue;
                }

                bool can_zc = false;
                uint8_t* zc_ptr = nullptr;
                if (it.seg_count == 1) {
                    const auto& seg = job.segments[it.seg_begin];
                    auto* raw_p = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(seg.ptr));
                    if (raw_p != nullptr) {
                        int ptr_cls = cuda_active ? cuda.classify_ptr(raw_p) : 0;
                        if (ptr_cls < 0) {
                            if (first_err == 0) first_err = -EFAULT;
                            i++;
                            continue;
                        }
                        if (ptr_cls == 0 &&
                            (seg.ptr % block_align) == 0 &&
                            (seg.size_bytes % block_align) == 0 &&
                            res.entry.aligned_bytes == seg.size_bytes) {
                            can_zc = true;
                            zc_ptr = raw_p;
                        }
                    }
                }

                uint8_t* io_buf = nullptr;
                if (can_zc) {
                    io_buf = zc_ptr;
                    zero_copy_ops.fetch_add(1, std::memory_order_relaxed);
                } else {
                    if (res.entry.aligned_bytes > bounce_half_bytes) {
                        if (first_err == 0) first_err = -EMSGSIZE;
                        i++;
                        continue;
                    }
                    if (bounce_used + res.entry.aligned_bytes > bounce_half_bytes) {
                        break;
                    }
                    io_buf = bounce_base + bounce_used;
                    bounce_used += res.entry.aligned_bytes;
                    bounce_ops.fetch_add(1, std::memory_order_relaxed);
                }

                wave.push_back(ReadWaveEntry{res.item_idx, res.entry, io_buf, !can_zc});
                disk_ops.push_back(RwOpState{res.entry.offset, io_buf, res.entry.aligned_bytes, 0});
                i++;
            }

            if (wave.empty()) break;

            uint64_t disk_bytes = 0;
            int qos_read_rc = 1;
            if (qos_enabled) {
                if (qos_read_handle == nullptr) {
                    qos_read_rc = -ENOLCK;
                } else {
                    const uint32_t req_ops = static_cast<uint32_t>(disk_ops.size());
                    qos_read_rc = ds41_nvme_qos_enter(qos_read_handle, req_ops);
                    uint32_t waited_us = 0u;
                    while (qos_read_rc == -EBUSY && waited_us < 5000u) {
                        std::this_thread::sleep_for(std::chrono::microseconds(200));
                        waited_us += 200u;
                        qos_read_rc = ds41_nvme_qos_enter(qos_read_handle, req_ops);
                    }
                }
                if (qos_read_rc <= 0) {
                    // #566 #9 Fix: Require successful QoS admission (`> 0`) before submitting read I/O!
                    if (first_err == 0) first_err = (qos_read_rc < 0) ? qos_read_rc : -EBUSY;
                    break;
                }
            }
            int io_rc = run_disk_ops(disk_ops, /*is_write=*/false, &disk_bytes);
            if (qos_enabled && qos_read_rc > 0 && qos_read_handle != nullptr) {
                ds41_nvme_qos_exit(qos_read_handle, static_cast<uint32_t>(disk_ops.size()));
            }
            if (io_rc != 0) {
                if (first_err == 0) first_err = io_rc;
                break;
            }

            bool issued_h2d = false;
            for (const auto& we : wave) {
                drop_page_cache_range(we.entry.offset, we.entry.aligned_bytes);
                if (verify_crc) {
                    uint32_t got_crc = crc32c_compute(we.io_buf, we.entry.payload_bytes);
                    if (got_crc != we.entry.crc32c) {
                        crc_errors.fetch_add(1, std::memory_order_relaxed);
                        if (first_err == 0) first_err = -EBADMSG;
                        continue;
                    }
                }
                if (we.used_bounce) {
                    const auto& it = job.items[we.item_idx];
                    size_t src_off = 0;
                    bool copy_ok = true;
                    for (uint32_t s = 0; s < it.seg_count; ++s) {
                        const auto& seg = job.segments[it.seg_begin + s];
                        void* dst_p = reinterpret_cast<void*>(static_cast<uintptr_t>(seg.ptr));
                        if (!dst_p || seg.size_bytes == 0) {
                            copy_ok = false;
                            if (first_err == 0) first_err = -EINVAL;
                            break;
                        }
                        int ptr_cls = cuda_active ? cuda.classify_ptr(dst_p) : 0;
                        if (ptr_cls < 0) {
                            copy_ok = false;
                            if (first_err == 0) first_err = -EFAULT;
                            break;
                        }
                        if (ptr_cls > 0) {
                            int crc_rc = cuda.memcpy_async(
                                dst_p, we.io_buf + src_off, seg.size_bytes, kCudaMemcpyHostToDevice, cuda_stream);
                            if (crc_rc != 0) {
                                copy_ok = false;
                                if (first_err == 0) first_err = -EIO;
                                break;
                            }
                            issued_h2d = true;
                        } else {
                            std::memcpy(dst_p, we.io_buf + src_off, seg.size_bytes);
                        }
                        src_off += seg.size_bytes;
                    }
                    if (!copy_ok) continue;
                }
                total_payload += we.entry.payload_bytes;
                items_ok++;
            }
            if (issued_h2d) {
                buf_cuda_busy[cur_buf] = true;
            }
            cur_buf ^= 1;
        }

        // Synchronize any trailing async H2D copies before marking job complete
        if ((buf_cuda_busy[0] || buf_cuda_busy[1]) && cuda_stream) {
            if (cuda.stream_sync(cuda_stream) != 0 && first_err == 0) first_err = -EIO;
        }

        double us = elapsed_us_since(t0);
        comp.bytes_transferred = total_payload;
        comp.elapsed_us        = us;
        comp.items_ok          = items_ok;
        comp.status            = first_err;
        if (items_ok > 0) {
            reads_ok.fetch_add(items_ok, std::memory_order_relaxed);
            bytes_read.fetch_add(total_payload, std::memory_order_relaxed);
            if (us > 0.0) {
                last_read_gibs.store(
                    (static_cast<double>(total_payload) / (1024.0 * 1024.0 * 1024.0)) / (us * 1e-6),
                    std::memory_order_relaxed);
            }
        }
        return comp;
    }

    void worker_loop() {
        if (!cpuset_spec.empty()) {
            (void)pin_calling_thread(cpuset_spec.c_str());
        }
        if (cuda_active && cuda_device >= 0 && CudaApi::get().loaded && CudaApi::get().set_device) {
            (void)CudaApi::get().set_device(cuda_device);
        }
        while (true) {
            PendingJob job;
            {
                std::unique_lock<std::mutex> lk(q_mu);
                q_cv.wait(lk, [&] { return stop_requested || !pending_q.empty(); });
                if (stop_requested && pending_q.empty()) break;
                job = std::move(pending_q.front());
                pending_q.pop_front();
            }
            DS41KvCompletion comp = job.is_write ? execute_write_job(job) : execute_read_job(job);
            {
                std::lock_guard<std::mutex> lk(comp_mu);
                comp_q.push_back(comp);
            }
            {
                std::lock_guard<std::mutex> lk(q_mu);
                active_jobs.erase(job.job_id);
            }
            comp_cv.notify_all();
        }
    }
};

// ---------------------------------------------------------------------------
// Public C ABI
// ---------------------------------------------------------------------------

extern "C" {

int ds41_kv_uma_alloc(size_t nbytes, int register_cuda, DS41KvUmaBuffer* out_buf) {
    if (!out_buf || nbytes == 0) return -EINVAL;
    std::memset(out_buf, 0, sizeof(*out_buf));
    size_t alloc_bytes = align_up_sz(nbytes, kMinBlockAlign);
    void* ptr = nullptr;
    int rc = posix_memalign(&ptr, kUmaAlignBytes, alloc_bytes);
    if (rc != 0 || !ptr) return -ENOMEM;
    std::memset(ptr, 0, alloc_bytes);
    out_buf->host_ptr        = ptr;
    out_buf->device_ptr      = ptr;
    out_buf->requested_bytes = nbytes;
    out_buf->allocated_bytes = alloc_bytes;
    out_buf->cuda_registered = 0;

    if (register_cuda) {
        auto& cuda = CudaApi::get();
        if (!cuda.loaded) {
            free(ptr);
            std::memset(out_buf, 0, sizeof(*out_buf));
            return -ENOSYS;
        }
        int crc = cuda.host_register(ptr, alloc_bytes, kCudaHostRegisterPortable | kCudaHostRegisterMapped);
        if (crc != 0) {
            free(ptr);
            std::memset(out_buf, 0, sizeof(*out_buf));
            return crc;
        }
        void* dev_ptr = nullptr;
        int drc = cuda.host_get_dev(&dev_ptr, ptr, 0);
        if (drc != 0) {
            cuda.host_unregister(ptr);
            free(ptr);
            std::memset(out_buf, 0, sizeof(*out_buf));
            return drc;
        }
        out_buf->device_ptr      = dev_ptr;
        out_buf->cuda_registered = 1;
    }
    return 0;
}

void ds41_kv_uma_free(DS41KvUmaBuffer* buf) {
    if (!buf || !buf->host_ptr) return;
    if (buf->cuda_registered) {
        auto& cuda = CudaApi::get();
        if (cuda.loaded && cuda.host_unregister) {
            (void)cuda.host_unregister(buf->host_ptr);
        }
    }
    free(buf->host_ptr);
    std::memset(buf, 0, sizeof(*buf));
}

uint32_t ds41_kv_crc32c(const void* data, size_t len) {
    if (!data && len > 0) return 0;
    return crc32c_compute(data, len);
}

DS41KvStore* ds41_kv_store_open(const DS41KvConfig* cfg) {
    if (!cfg || !cfg->ring_path || !cfg->ring_path[0] || cfg->capacity_bytes < kMinBlockAlign) {
        errno = EINVAL;
        return nullptr;
    }
    uint32_t align = cfg->block_align ? cfg->block_align : kMinBlockAlign;
    if (align < kMinBlockAlign || (align & (align - 1)) != 0) {
        errno = EINVAL;
        return nullptr;
    }
    uint64_t cap = align_down_u64(cfg->capacity_bytes, align);
    if (cap < align) {
        errno = EINVAL;
        return nullptr;
    }

    auto* st = new (std::nothrow) DS41KvStore();
    if (!st) {
        errno = ENOMEM;
        return nullptr;
    }
    st->ring_path      = cfg->ring_path;
    st->idx_path       = st->ring_path + ".idx";
    st->cpuset_spec    = cfg->cpuset_spec ? cfg->cpuset_spec : "";
    st->capacity_bytes = cap;
    st->block_align    = align;
    st->queue_depth    = std::clamp<uint32_t>(cfg->queue_depth ? cfg->queue_depth : kDefaultQueueDepth, 1u, 128u);
    st->verify_crc     = cfg->verify_crc ? 1 : 0;

    // Open ring backing file (try O_DIRECT on Linux if requested, fall back cleanly on tmpfs/macOS)
    int flags = O_RDWR | O_CREAT;
#if defined(__linux__) && defined(O_DIRECT)
    if (cfg->direct) {
        st->fd = ::open(st->ring_path.c_str(), flags | O_DIRECT, 0644);
        if (st->fd >= 0) {
            st->direct_active = 1;
        }
    }
#endif
    if (st->fd < 0) {
        st->fd = ::open(st->ring_path.c_str(), flags, 0644);
        st->direct_active = 0;
    }
    if (st->fd < 0) {
        int err = errno;
        delete st;
        errno = err;
        return nullptr;
    }

    // Ensure ring file is pre-allocated to exact capacity_bytes
    struct stat sb{};
    if (::fstat(st->fd, &sb) != 0) {
        int err = errno;
        ::close(st->fd);
        delete st;
        errno = err;
        return nullptr;
    }
    if (static_cast<uint64_t>(sb.st_size) != cap) {
        bool sized = false;
#if defined(__linux__)
        if (static_cast<uint64_t>(sb.st_size) < cap) {
            if (::fallocate(st->fd, 0, 0, static_cast<off_t>(cap)) == 0) {
                sized = true;
            }
        }
#endif
        if (!sized) {
            if (::ftruncate(st->fd, static_cast<off_t>(cap)) != 0) {
                int err = errno;
                ::close(st->fd);
                delete st;
                errno = err;
                return nullptr;
            }
        }
    }

    // Initialize io_uring (gracefully fall back to POSIX pread/pwrite if seccomp blocks io_uring)
    if (st->uring.init(st->queue_depth) != 0) {
        st->uring_fallback_posix = true;
    }

    // Allocate double-buffered pinned UMA bounce pool
    uint32_t bounce_mib = cfg->bounce_mib ? std::max<uint32_t>(cfg->bounce_mib, 8u) : kDefaultBounceMiB;
    size_t half_bytes = align_up_sz((static_cast<size_t>(bounce_mib) * 1024ull * 1024ull) / 2ull, align);
    st->bounce_half_bytes = half_bytes;

    int want_cuda = cfg->register_cuda ? 1 : 0;
    int gpu_presence = want_cuda ? CudaApi::get().detect_gpu_presence() : 0;
    if (want_cuda && gpu_presence < 0) {
        // Fail closed when CUDA runtime / device state is broken on a GPU node:
        // never silently degrade to std::memcpy on device pointers.
        st->uring.close();
        ::close(st->fd);
        delete st;
        errno = EIO;
        return nullptr;
    }
    bool cuda_ok = false;
    if (want_cuda && CudaApi::get().loaded) {
        if (ds41_kv_uma_alloc(half_bytes, 1, &st->bounce[0]) == 0 &&
            ds41_kv_uma_alloc(half_bytes, 1, &st->bounce[1]) == 0) {
            if (CudaApi::get().stream_create(&st->cuda_stream, kCudaStreamNonBlocking) == 0) {
                cuda_ok = true;
            } else {
                ds41_kv_uma_free(&st->bounce[0]);
                ds41_kv_uma_free(&st->bounce[1]);
            }
        } else {
            ds41_kv_uma_free(&st->bounce[0]);
            ds41_kv_uma_free(&st->bounce[1]);
        }
    }
    if (want_cuda && gpu_presence > 0 && !cuda_ok) {
        // Active GPU hardware detected, so failing CUDA bounce registration or stream
        // creation MUST fail closed rather than risking host memcpy on device pointers.
        st->uring.close();
        ::close(st->fd);
        delete st;
        errno = EIO;
        return nullptr;
    }
    if (!cuda_ok) {
        if (ds41_kv_uma_alloc(half_bytes, 0, &st->bounce[0]) != 0 ||
            ds41_kv_uma_alloc(half_bytes, 0, &st->bounce[1]) != 0) {
            ds41_kv_uma_free(&st->bounce[0]);
            ds41_kv_uma_free(&st->bounce[1]);
            st->uring.close();
            ::close(st->fd);
            delete st;
            errno = ENOMEM;
            return nullptr;
        }
    }
    st->cuda_active = cuda_ok ? 1 : 0;
    if (cuda_ok && CudaApi::get().loaded && CudaApi::get().get_device) {
        int dev_id = -1;
        if (CudaApi::get().get_device(&dev_id) == 0 && dev_id >= 0) {
            st->cuda_device = dev_id;
        }
    }

    // Reload persisted index if present and valid
    {
        std::lock_guard<std::mutex> lk(st->index_mu);
        (void)st->load_index_unlocked();
    }

    if (env_flag_enabled("SPARK_V080_NVME_QOS", false)) {
        st->qos_enabled = true;
        std::string qos_p = st->ring_path + ".qos";
        const char* env_qp = std::getenv("SPARK_V080_NVME_QOS_PATH");
        if (env_qp && env_qp[0]) qos_p = env_qp;
        uint32_t lease_ms = 2000u;
        const char* env_lm = std::getenv("SPARK_V080_NVME_QOS_LEASE_MS");
        if (env_lm && env_lm[0]) {
            long v = std::strtol(env_lm, nullptr, 10);
            if (v >= 50L && v <= 60000L) lease_ms = static_cast<uint32_t>(v);
        }
        st->qos_read_handle  = ds41_nvme_qos_open(qos_p.c_str(), DS41_NVME_QOS_TIER0_CRITICAL_READ, lease_ms);
        st->qos_write_handle = ds41_nvme_qos_open(qos_p.c_str(), DS41_NVME_QOS_TIER2_BG_WRITE, lease_ms);
        if (st->qos_write_handle != nullptr && st->qos_read_handle != nullptr) {
            st->qos_cur_write_qd = std::max<uint32_t>(1u, std::min<uint32_t>(st->queue_depth, 16u));
        } else {
            // #566 #8 Fix: Retain conservative degraded `QD <= 2` pacing if `.qos` open/flock fails!
            st->qos_cur_write_qd = std::min<uint32_t>(2u, std::max<uint32_t>(1u, st->queue_depth));
        }
    }

    st->worker = std::thread(&DS41KvStore::worker_loop, st);
    return st;
}

void ds41_kv_store_close(DS41KvStore* store) {
    if (!store) return;
    {
        std::lock_guard<std::mutex> lk(store->q_mu);
        store->stop_requested = true;
    }
    store->q_cv.notify_all();
    if (store->worker.joinable()) {
        store->worker.join();
    }
    (void)store->save_index_unlocked_io();
    if (store->qos_read_handle) {
        ds41_nvme_qos_close(store->qos_read_handle);
        store->qos_read_handle = nullptr;
    }
    if (store->qos_write_handle) {
        ds41_nvme_qos_close(store->qos_write_handle);
        store->qos_write_handle = nullptr;
    }
    if (store->cuda_stream && CudaApi::get().loaded && CudaApi::get().stream_destroy) {
        (void)CudaApi::get().stream_destroy(store->cuda_stream);
        store->cuda_stream = nullptr;
    }
    ds41_kv_uma_free(&store->bounce[0]);
    ds41_kv_uma_free(&store->bounce[1]);
    store->uring.close();
    if (store->fd >= 0) {
        ::close(store->fd);
        store->fd = -1;
    }
    delete store;
}

int ds41_kv_store_sync_index(DS41KvStore* store) {
    if (!store) return -EINVAL;
    return store->save_index_unlocked_io();
}

void ds41_kv_store_contains_batch(
    DS41KvStore* store,
    const uint8_t* keys_flat,
    uint32_t count,
    uint8_t* out_present) {
    if (!store || !keys_flat || !out_present || count == 0) return;
    std::lock_guard<std::mutex> lk(store->index_mu);
    for (uint32_t i = 0; i < count; ++i) {
        Key256 k{};
        std::memcpy(k.bytes.data(), keys_flat + static_cast<size_t>(i) * DS41_KV_KEY_BYTES, DS41_KV_KEY_BYTES);
        out_present[i] = (store->index.find(k) != store->index.end()) ? 1u : 0u;
    }
}

static uint64_t enqueue_flat_batch(
    DS41KvStore* store,
    bool is_write,
    const uint8_t* keys_flat,
    const uint64_t* ptrs,
    const uint32_t* sizes,
    uint32_t count) {
    if (!store || !keys_flat || !ptrs || !sizes || count == 0) return 0;
    PendingJob job;
    job.is_write = is_write;
    job.items.resize(count);
    job.segments.resize(count);
    for (uint32_t i = 0; i < count; ++i) {
        if (ptrs[i] == 0 || sizes[i] == 0) return 0;
        std::memcpy(job.items[i].key.bytes.data(),
                    keys_flat + static_cast<size_t>(i) * DS41_KV_KEY_BYTES,
                    DS41_KV_KEY_BYTES);
        job.items[i].seg_begin   = i;
        job.items[i].seg_count   = 1;
        job.items[i].total_bytes = sizes[i];
        job.segments[i].ptr        = ptrs[i];
        job.segments[i].size_bytes = sizes[i];
        job.segments[i]._pad       = 0;
    }
    uint64_t jid = store->next_job_id.fetch_add(1, std::memory_order_relaxed);
    job.job_id = jid;
    {
        std::lock_guard<std::mutex> lk(store->q_mu);
        if (store->stop_requested) return 0;
        store->active_jobs.insert(jid);
        store->pending_q.push_back(std::move(job));
    }
    store->q_cv.notify_one();
    return jid;
}

static uint64_t enqueue_vbatch(
    DS41KvStore* store,
    bool is_write,
    const uint8_t* keys_flat,
    const uint32_t* seg_offsets,
    const DS41KvSegment* segments,
    uint32_t count) {
    if (!store || !keys_flat || !seg_offsets || !segments || count == 0) return 0;
    const uint32_t total_segs = seg_offsets[count];
    PendingJob job;
    job.is_write = is_write;
    job.items.resize(count);
    job.segments.assign(segments, segments + total_segs);
    for (uint32_t i = 0; i < count; ++i) {
        uint32_t s0 = seg_offsets[i];
        uint32_t s1 = seg_offsets[i + 1];
        if (s1 <= s0 || s1 > total_segs) return 0;
        std::memcpy(job.items[i].key.bytes.data(),
                    keys_flat + static_cast<size_t>(i) * DS41_KV_KEY_BYTES,
                    DS41_KV_KEY_BYTES);
        job.items[i].seg_begin = s0;
        job.items[i].seg_count = s1 - s0;
        uint64_t sum = 0;
        for (uint32_t s = s0; s < s1; ++s) {
            if (segments[s].ptr == 0 || segments[s].size_bytes == 0) return 0;
            sum += segments[s].size_bytes;
        }
        if (sum == 0 || sum > UINT32_MAX) return 0;
        job.items[i].total_bytes = static_cast<uint32_t>(sum);
    }
    uint64_t jid = store->next_job_id.fetch_add(1, std::memory_order_relaxed);
    job.job_id = jid;
    {
        std::lock_guard<std::mutex> lk(store->q_mu);
        if (store->stop_requested) return 0;
        store->active_jobs.insert(jid);
        store->pending_q.push_back(std::move(job));
    }
    store->q_cv.notify_one();
    return jid;
}

uint64_t ds41_kv_store_submit_write_batch(
    DS41KvStore* store,
    const uint8_t* keys_flat,
    const uint64_t* ptrs,
    const uint32_t* sizes,
    uint32_t count) {
    return enqueue_flat_batch(store, true, keys_flat, ptrs, sizes, count);
}

uint64_t ds41_kv_store_submit_read_batch(
    DS41KvStore* store,
    const uint8_t* keys_flat,
    const uint64_t* ptrs,
    const uint32_t* sizes,
    uint32_t count) {
    return enqueue_flat_batch(store, false, keys_flat, ptrs, sizes, count);
}

uint64_t ds41_kv_store_submit_write_vbatch(
    DS41KvStore* store,
    const uint8_t* keys_flat,
    const uint32_t* seg_offsets,
    const DS41KvSegment* segments,
    uint32_t count) {
    return enqueue_vbatch(store, true, keys_flat, seg_offsets, segments, count);
}

uint64_t ds41_kv_store_submit_read_vbatch(
    DS41KvStore* store,
    const uint8_t* keys_flat,
    const uint32_t* seg_offsets,
    const DS41KvSegment* segments,
    uint32_t count) {
    return enqueue_vbatch(store, false, keys_flat, seg_offsets, segments, count);
}

uint32_t ds41_kv_store_poll_completions(
    DS41KvStore* store,
    DS41KvCompletion* out,
    uint32_t max_out) {
    if (!store || !out || max_out == 0) return 0;
    std::lock_guard<std::mutex> lk(store->comp_mu);
    uint32_t n = 0;
    while (n < max_out && !store->comp_q.empty()) {
        out[n++] = store->comp_q.front();
        store->comp_q.pop_front();
    }
    return n;
}

int ds41_kv_store_wait_job(
    DS41KvStore* store,
    uint64_t job_id,
    DS41KvCompletion* out) {
    if (!store || job_id == 0 || !out) return -EINVAL;
    std::unique_lock<std::mutex> lk(store->comp_mu);
    while (true) {
        for (auto it = store->comp_q.begin(); it != store->comp_q.end(); ++it) {
            if (it->job_id == job_id) {
                *out = *it;
                store->comp_q.erase(it);
                return 0;
            }
        }
        // Check if job_id is neither in comp_q nor active (unknown or already drained)
        {
            std::lock_guard<std::mutex> qlk(store->q_mu);
            if (store->active_jobs.find(job_id) == store->active_jobs.end()) {
                return -ENOENT;
            }
        }
        store->comp_cv.wait(lk);
    }
}

void ds41_kv_store_get_stats(DS41KvStore* store, DS41KvStats* out_stats) {
    if (!store || !out_stats) return;
    std::memset(out_stats, 0, sizeof(*out_stats));
    {
        std::lock_guard<std::mutex> lk(store->index_mu);
        out_stats->capacity_bytes = store->capacity_bytes;
        out_stats->used_bytes     = store->used_bytes;
        out_stats->write_cursor   = store->write_cursor;
        out_stats->num_entries    = static_cast<uint64_t>(store->index.size());
    }
    out_stats->writes_ok       = store->writes_ok.load(std::memory_order_relaxed);
    out_stats->reads_ok        = store->reads_ok.load(std::memory_order_relaxed);
    out_stats->read_misses     = store->read_misses.load(std::memory_order_relaxed);
    out_stats->crc_errors      = store->crc_errors.load(std::memory_order_relaxed);
    out_stats->evictions       = store->evictions.load(std::memory_order_relaxed);
    out_stats->bytes_written   = store->bytes_written.load(std::memory_order_relaxed);
    out_stats->bytes_read      = store->bytes_read.load(std::memory_order_relaxed);
    out_stats->zero_copy_ops   = store->zero_copy_ops.load(std::memory_order_relaxed);
    out_stats->bounce_ops      = store->bounce_ops.load(std::memory_order_relaxed);
    out_stats->last_write_gibs = store->last_write_gibs.load(std::memory_order_relaxed);
    out_stats->last_read_gibs  = store->last_read_gibs.load(std::memory_order_relaxed);
    out_stats->backend_kind    = store->uring_fallback_posix ? 3 : UringRwBackend::kKind;
    out_stats->direct_active   = store->direct_active;
    out_stats->cuda_active     = store->cuda_active;
}

// ---------------------------------------------------------------------------
// Zero-Dict Read-Only mmap Index & O_DIRECT Ring Block Reader (`kvpeer_v062`)
// ---------------------------------------------------------------------------

namespace {

struct RoIdxSnapshot {
    void*    map_base      = nullptr;
    size_t   map_size      = 0;
    uint32_t block_align   = kMinBlockAlign;
    uint64_t capacity_bytes = 0;
    uint64_t generation    = 0;
    uint32_t num_entries   = 0;
    bool     sorted_direct = true;
    const PersistedIdxRecord* recs = nullptr;
    std::vector<uint32_t> perm;  // Empty (0 bytes!) when hdr.reserved[0] & 1
    uint32_t prefix_dir[257]{};

    ~RoIdxSnapshot() {
        if (map_base && map_base != MAP_FAILED && map_size > 0) {
            ::munmap(map_base, map_size);
        }
    }

    inline const PersistedIdxRecord& record_at(uint32_t rank) const noexcept {
        return sorted_direct ? recs[rank] : recs[perm[rank]];
    }

    const PersistedIdxRecord* find_key(const uint8_t* key32) const noexcept {
        if (!recs || num_entries == 0) return nullptr;
        const uint32_t b0 = key32[0];
        uint32_t lo = prefix_dir[b0];
        uint32_t hi = prefix_dir[b0 + 1];
        while (lo < hi) {
            const uint32_t mid = lo + ((hi - lo) >> 1);
            const PersistedIdxRecord& cand = record_at(mid);
            int cmp = std::memcmp(cand.key, key32, DS41_KV_KEY_BYTES);
            if (cmp < 0) {
                lo = mid + 1;
            } else if (cmp > 0) {
                hi = mid;
            } else {
                return &cand;
            }
        }
        return nullptr;
    }
};

inline uint64_t stat_mtime_ns(const struct stat& st) noexcept {
#if defined(__APPLE__)
    return static_cast<uint64_t>(st.st_mtimespec.tv_sec) * 1000000000ULL +
           static_cast<uint64_t>(st.st_mtimespec.tv_nsec);
#elif defined(__linux__)
    return static_cast<uint64_t>(st.st_mtim.tv_sec) * 1000000000ULL +
           static_cast<uint64_t>(st.st_mtim.tv_nsec);
#else
    return static_cast<uint64_t>(st.st_mtime) * 1000000000ULL;
#endif
}

}  // namespace

struct DS41KvRoIndex {
    std::string ring_path;
    std::string idx_path;
    int         ring_fd       = -1;
    int         direct_active = 0;

    std::mutex  mu;
    uint64_t    last_mtime_ns = 0;
    uint64_t    last_size     = 0;
    uint64_t    last_ino      = 0;
    std::shared_ptr<RoIdxSnapshot> snap;

    void ensure_ring_open_locked() {
        if (ring_fd >= 0) return;
#if defined(__linux__) && defined(O_DIRECT)
        ring_fd = ::open(ring_path.c_str(), O_RDONLY | O_DIRECT);
        if (ring_fd >= 0) {
            direct_active = 1;
            return;
        }
#endif
        ring_fd = ::open(ring_path.c_str(), O_RDONLY);
        direct_active = 0;
    }
};

int ds41_kv_ro_index_refresh(DS41KvRoIndex* ro);

DS41KvRoIndex* ds41_kv_ro_index_open(const char* ring_path) {
    if (!ring_path || !ring_path[0]) {
        errno = EINVAL;
        return nullptr;
    }
    auto* ro = new (std::nothrow) DS41KvRoIndex();
    if (!ro) {
        errno = ENOMEM;
        return nullptr;
    }
    ro->ring_path = ring_path;
    ro->idx_path  = ro->ring_path + ".idx";
    (void)ds41_kv_ro_index_refresh(ro);
    return ro;
}

void ds41_kv_ro_index_close(DS41KvRoIndex* ro) {
    if (!ro) return;
    {
        std::lock_guard<std::mutex> lk(ro->mu);
        ro->snap.reset();
        if (ro->ring_fd >= 0) {
            ::close(ro->ring_fd);
            ro->ring_fd = -1;
        }
    }
    delete ro;
}

int ds41_kv_ro_index_refresh(DS41KvRoIndex* ro) {
    if (!ro) return -EINVAL;
    struct stat sb{};
    if (::stat(ro->idx_path.c_str(), &sb) != 0) {
        std::lock_guard<std::mutex> lk(ro->mu);
        ro->snap.reset();
        ro->last_mtime_ns = 0;
        ro->last_size     = 0;
        ro->last_ino      = 0;
        return -ENOENT;
    }
    const uint64_t mtime_ns = stat_mtime_ns(sb);
    const uint64_t fsize    = static_cast<uint64_t>(sb.st_size);
    const uint64_t ino      = static_cast<uint64_t>(sb.st_ino);

    {
        std::lock_guard<std::mutex> lk(ro->mu);
        if (ro->snap && ro->last_mtime_ns == mtime_ns &&
            ro->last_size == fsize && ro->last_ino == ino) {
            return 0;
        }
    }

    if (fsize < sizeof(PersistedIdxHeader)) {
        return -EBADMSG;
    }

    int ifd = ::open(ro->idx_path.c_str(), O_RDONLY);
    if (ifd < 0) return -errno;

    struct stat sb_fd{};
    if (::fstat(ifd, &sb_fd) != 0 || static_cast<uint64_t>(sb_fd.st_size) < sizeof(PersistedIdxHeader)) {
        ::close(ifd);
        return -EBADMSG;
    }
    const size_t map_len = static_cast<size_t>(sb_fd.st_size);
    void* base = ::mmap(nullptr, map_len, PROT_READ, MAP_PRIVATE, ifd, 0);
    ::close(ifd);
    if (base == MAP_FAILED) {
        return -errno;
    }

    auto next_snap = std::make_shared<RoIdxSnapshot>();
    next_snap->map_base = base;
    next_snap->map_size = map_len;

    PersistedIdxHeader hdr{};
    std::memcpy(&hdr, base, sizeof(hdr));
    if (std::memcmp(hdr.magic, kIdxMagic, 8) != 0 ||
        hdr.version != kIdxVersion ||
        hdr.block_align < kMinBlockAlign ||
        (hdr.block_align & (hdr.block_align - 1u)) != 0u ||
        hdr.capacity_bytes < hdr.block_align ||
        hdr.num_entries > UINT32_MAX) {
        return -EBADMSG;
    }

    PersistedIdxHeader hdr_check = hdr;
    hdr_check.header_crc32c = 0;
    if (crc32c_compute(&hdr_check, sizeof(hdr_check)) != hdr.header_crc32c) {
        return -EBADMSG;
    }

    const uint64_t expected_bytes =
        sizeof(PersistedIdxHeader) + hdr.num_entries * sizeof(PersistedIdxRecord);
    if (map_len < expected_bytes) {
        return -EBADMSG;
    }

    const auto* recs = reinterpret_cast<const PersistedIdxRecord*>(
        static_cast<const uint8_t*>(base) + sizeof(PersistedIdxHeader));
    const uint32_t n = static_cast<uint32_t>(hdr.num_entries);
    if (n > 0) {
        if (crc32c_compute(recs, static_cast<size_t>(n) * sizeof(PersistedIdxRecord)) != hdr.table_crc32c) {
            return -EBADMSG;
        }
    } else if (hdr.table_crc32c != 0u) {
        return -EBADMSG;
    }

    bool is_sorted = (hdr.reserved[0] & 1u) != 0u;
    if (!is_sorted && n > 1) {
        is_sorted = true;
        for (uint32_t i = 1; i < n; ++i) {
            if (std::memcmp(recs[i - 1].key, recs[i].key, DS41_KV_KEY_BYTES) > 0) {
                is_sorted = false;
                break;
            }
        }
    } else if (n <= 1) {
        is_sorted = true;
    }

    next_snap->block_align    = hdr.block_align;
    next_snap->capacity_bytes = hdr.capacity_bytes;
    next_snap->generation     = hdr.generation;
    next_snap->num_entries    = n;
    next_snap->recs           = recs;
    next_snap->sorted_direct  = is_sorted;

    if (!is_sorted) {
        next_snap->perm.resize(n);
        for (uint32_t i = 0; i < n; ++i) next_snap->perm[i] = i;
        std::sort(next_snap->perm.begin(), next_snap->perm.end(),
                  [recs](uint32_t a, uint32_t b) {
                      return std::memcmp(recs[a].key, recs[b].key, DS41_KV_KEY_BYTES) < 0;
                  });
    }

    // Build 257-entry 1-byte prefix directory (1 KiB) for O(log(N/256)) search
    uint32_t cur = 0;
    for (uint32_t b = 0; b < 256u; ++b) {
        next_snap->prefix_dir[b] = cur;
        while (cur < n && next_snap->record_at(cur).key[0] == static_cast<uint8_t>(b)) {
            cur++;
        }
    }
    next_snap->prefix_dir[256] = n;
#if defined(MADV_DONTNEED)
    // Release transient file-backed page-cache pages scanned during CRC32C check
    // so swapping snapshots never retains 2x 16 MiB resident mappings at once.
    (void)::madvise(base, map_len, MADV_DONTNEED);
#endif

    {
        std::lock_guard<std::mutex> lk(ro->mu);
        ro->ensure_ring_open_locked();
        ro->snap          = std::move(next_snap);
        ro->last_mtime_ns = stat_mtime_ns(sb_fd);
        ro->last_size     = static_cast<uint64_t>(sb_fd.st_size);
        ro->last_ino      = static_cast<uint64_t>(sb_fd.st_ino);
    }
    return 0;
}

uint64_t ds41_kv_ro_index_count(DS41KvRoIndex* ro) {
    if (!ro) return 0;
    std::shared_ptr<RoIdxSnapshot> s;
    {
        std::lock_guard<std::mutex> lk(ro->mu);
        s = ro->snap;
    }
    return s ? static_cast<uint64_t>(s->num_entries) : 0ULL;
}

uint32_t ds41_kv_ro_index_has_batch(
    DS41KvRoIndex* ro,
    const uint8_t* keys_flat,
    uint32_t count,
    uint8_t* out_present) {
    if (!ro || !keys_flat || !out_present || count == 0) return 0;
    std::shared_ptr<RoIdxSnapshot> s;
    {
        std::lock_guard<std::mutex> lk(ro->mu);
        s = ro->snap;
    }
    if (!s || s->num_entries == 0) {
        std::memset(out_present, 0, count);
        return 0;
    }
    uint32_t hits = 0;
    for (uint32_t i = 0; i < count; ++i) {
        const uint8_t* k = keys_flat + static_cast<size_t>(i) * DS41_KV_KEY_BYTES;
        const PersistedIdxRecord* rec = s->find_key(k);
        const bool ok = (rec != nullptr &&
                         rec->aligned_bytes >= rec->payload_bytes &&
                         rec->offset + rec->aligned_bytes <= s->capacity_bytes);
        out_present[i] = ok ? 1u : 0u;
        if (ok) hits++;
    }
    return hits;
}

int64_t ds41_kv_ro_index_read_block(
    DS41KvRoIndex* ro,
    const uint8_t* key32,
    uint8_t* dst_buf,
    size_t dst_cap) {
    if (!ro || !key32) return -EINVAL;
    std::shared_ptr<RoIdxSnapshot> s;
    int rfd = -1;
    int direct = 0;
    {
        std::lock_guard<std::mutex> lk(ro->mu);
        ro->ensure_ring_open_locked();
        s      = ro->snap;
        rfd    = ro->ring_fd;
        direct = ro->direct_active;
    }
    if (!s || s->num_entries == 0) return -ENOENT;
    const PersistedIdxRecord* rec = s->find_key(key32);
    if (!rec) return -ENOENT;
    if (rec->payload_bytes == 0 ||
        rec->aligned_bytes < rec->payload_bytes ||
        (rec->offset % s->block_align) != 0 ||
        (rec->aligned_bytes % s->block_align) != 0 ||
        rec->offset + rec->aligned_bytes > s->capacity_bytes) {
        return -EBADMSG;
    }
    if (!dst_buf || dst_cap < rec->payload_bytes) {
        return (dst_buf == nullptr && dst_cap == 0)
                   ? static_cast<int64_t>(rec->payload_bytes)
                   : -ENOSPC;
    }
    if (rfd < 0) return -ENOENT;

    // 4 KiB-aligned scratch read buffer for O_DIRECT ring reads (zero page-cache pollution)
    const size_t aligned_len = static_cast<size_t>(rec->aligned_bytes);
    void* scratch = nullptr;
    if (posix_memalign(&scratch, std::max<size_t>(s->block_align, kMinBlockAlign), aligned_len) != 0 || !scratch) {
        return -ENOMEM;
    }

    auto* p = static_cast<uint8_t*>(scratch);
    size_t rem = aligned_len;
    uint64_t off = rec->offset;
    while (rem > 0) {
        ssize_t got = ::pread(rfd, p, rem, static_cast<off_t>(off));
        if (got < 0) {
            if (errno == EINTR) continue;
            int err = -errno;
            std::free(scratch);
            return err;
        }
        if (got == 0) {
            std::free(scratch);
            return -EIO;
        }
        p += got;
        off += static_cast<uint64_t>(got);
        rem -= static_cast<size_t>(got);
    }

#if defined(__linux__)
    if (!direct) {
        (void)::posix_fadvise(rfd, static_cast<off_t>(rec->offset), static_cast<off_t>(aligned_len), POSIX_FADV_DONTNEED);
    }
#else
    (void)direct;
#endif

    const uint32_t got_crc = crc32c_compute(scratch, rec->payload_bytes);
    if (got_crc != rec->crc32c) {
        std::free(scratch);
        return -EBADMSG;
    }
    std::memcpy(dst_buf, scratch, rec->payload_bytes);
    std::free(scratch);
    return static_cast<int64_t>(rec->payload_bytes);
}

}  // extern "C"

// ---------------------------------------------------------------------------
// Wave-2 `SPARK_V070_KVPEER_STREAM=1`: Zero-Alloc Bounded-4MiB `SKVB` Streamer
// ---------------------------------------------------------------------------

namespace {

constexpr uint32_t kMaxStreamBatchKeys = 256u;
constexpr size_t   kStreamChunkBytes   = 512u * 1024u;  // 512 KiB
constexpr uint32_t kStreamNumChunks    = 8u;            // 8 * 512 KiB = 4.00 MiB hard cap
constexpr size_t   kStreamSlabBytes    = kStreamChunkBytes * kStreamNumChunks;
constexpr size_t   kSkvbHeaderBytes    = 8u;            // "SKVB" + uint32_le count
constexpr size_t   kSkvbItemHdrBytes   = 41u;           // key[32] + u8 found + u32 crc32 + u32 len

struct IeeeCrc32Tables {
    uint32_t t[8][256];
    IeeeCrc32Tables() {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) {
                c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            }
            t[0][i] = c;
        }
        for (int s = 1; s < 8; ++s) {
            for (uint32_t i = 0; i < 256; ++i) {
                uint32_t prev = t[s - 1][i];
                t[s][i] = (prev >> 8) ^ t[0][prev & 0xFFu];
            }
        }
    }
};

inline uint32_t ieee_crc32_compute(const void* data, size_t len) noexcept {
    static const IeeeCrc32Tables kTbl;
    uint32_t crc = 0xFFFFFFFFu;
    const auto* p = static_cast<const uint8_t*>(data);
    while (len >= 8) {
        uint32_t lo = 0;
        uint32_t hi = 0;
        std::memcpy(&lo, p, 4);
        std::memcpy(&hi, p + 4, 4);
        lo ^= crc;
        crc = kTbl.t[7][lo & 0xFFu] ^
              kTbl.t[6][(lo >> 8) & 0xFFu] ^
              kTbl.t[5][(lo >> 16) & 0xFFu] ^
              kTbl.t[4][(lo >> 24) & 0xFFu] ^
              kTbl.t[3][hi & 0xFFu] ^
              kTbl.t[2][(hi >> 8) & 0xFFu] ^
              kTbl.t[1][(hi >> 16) & 0xFFu] ^
              kTbl.t[0][(hi >> 24) & 0xFFu];
        p += 8;
        len -= 8;
    }
    while (len > 0) {
        crc = (crc >> 8) ^ kTbl.t[0][(crc ^ *p++) & 0xFFu];
        len--;
    }
    return ~crc;
}

inline void store_u32_le(uint8_t* dst, uint32_t v) noexcept {
    dst[0] = static_cast<uint8_t>(v & 0xFFu);
    dst[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    dst[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    dst[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

struct GlobalStreamStagingPool {
    std::mutex              mu;
    std::condition_variable cv;
    uint8_t*                base = nullptr;
    uint32_t                busy_mask = 0u;

    bool ensure_allocated_locked() noexcept {
        if (base != nullptr) return true;
        void* ptr = nullptr;
        if (posix_memalign(&ptr, kUmaAlignBytes, kStreamSlabBytes) != 0 || !ptr) {
            return false;
        }
        base = static_cast<uint8_t*>(ptr);
        return true;
    }

    int acquire_contiguous(
        size_t nbytes,
        std::chrono::steady_clock::time_point deadline,
        uint8_t** out_ptr,
        uint32_t* out_mask) noexcept {
        if (nbytes == 0 || nbytes > kStreamSlabBytes || !out_ptr || !out_mask) {
            return -ENOSPC;
        }
        const uint32_t needed = static_cast<uint32_t>(
            (nbytes + kStreamChunkBytes - 1u) / kStreamChunkBytes);
        const uint32_t run_bits = (needed >= 32u) ? 0xFFFFFFFFu : ((1u << needed) - 1u);

        std::unique_lock<std::mutex> lk(mu);
        if (!ensure_allocated_locked()) {
            return -ENOMEM;
        }
        for (;;) {
            for (uint32_t start = 0; start + needed <= kStreamNumChunks; ++start) {
                const uint32_t cand = run_bits << start;
                if ((busy_mask & cand) == 0u) {
                    busy_mask |= cand;
                    *out_ptr = base + static_cast<size_t>(start) * kStreamChunkBytes;
                    *out_mask = cand;
                    return 0;
                }
            }
            if (std::chrono::steady_clock::now() >= deadline) {
                return -ETIMEDOUT;
            }
            if (cv.wait_until(lk, deadline) == std::cv_status::timeout) {
                for (uint32_t start = 0; start + needed <= kStreamNumChunks; ++start) {
                    const uint32_t cand = run_bits << start;
                    if ((busy_mask & cand) == 0u) {
                        busy_mask |= cand;
                        *out_ptr = base + static_cast<size_t>(start) * kStreamChunkBytes;
                        *out_mask = cand;
                        return 0;
                    }
                }
                return -ETIMEDOUT;
            }
        }
    }

    void release_mask(uint32_t mask) noexcept {
        if (mask == 0u) return;
        {
            std::lock_guard<std::mutex> lk(mu);
            busy_mask &= ~mask;
        }
        cv.notify_all();
    }
};

inline GlobalStreamStagingPool& stream_staging_pool() noexcept {
    static GlobalStreamStagingPool kPool;
    return kPool;
}

struct ScopedSlabLease {
    uint8_t* ptr  = nullptr;
    uint32_t mask = 0u;
    ~ScopedSlabLease() {
        if (mask != 0u) {
            stream_staging_pool().release_mask(mask);
        }
    }
};

struct ScopedPrivateFd {
    int fd = -1;
    ~ScopedPrivateFd() {
        if (fd >= 0) {
            ::close(fd);
        }
    }
};

static int wait_fd_writable_deadline(
    int fd,
    std::chrono::steady_clock::time_point deadline) noexcept {
    for (;;) {
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) {
            return -ETIMEDOUT;
        }
        auto rem_ms_64 = std::chrono::duration_cast<std::chrono::milliseconds>(
                             deadline - now)
                             .count();
        int wait_ms = (rem_ms_64 <= 0)
                          ? 1
                          : (rem_ms_64 > 60000 ? 60000 : static_cast<int>(rem_ms_64));
        struct pollfd pfd{};
        pfd.fd = fd;
        pfd.events = POLLOUT;
        pfd.revents = 0;
        int pr = ::poll(&pfd, 1, wait_ms);
        if (pr < 0) {
            if (errno == EINTR) continue;
            return -errno;
        }
        if (pr == 0) {
            if (std::chrono::steady_clock::now() >= deadline) {
                return -ETIMEDOUT;
            }
            continue;
        }
        if ((pfd.revents & (POLLERR | POLLNVAL)) != 0) {
            return -EPIPE;
        }
        if ((pfd.revents & (POLLOUT | POLLHUP)) != 0) {
            return 0;
        }
    }
}

static int writev_all_deadline(
    int fd,
    struct iovec* iov,
    int iovcnt,
    std::chrono::steady_clock::time_point deadline,
    uint64_t* wire_sent) noexcept {
    int cur = 0;
    while (cur < iovcnt) {
        while (cur < iovcnt && iov[cur].iov_len == 0) {
            cur++;
        }
        if (cur >= iovcnt) break;
        if (std::chrono::steady_clock::now() >= deadline) {
            return -ETIMEDOUT;
        }

        ssize_t n = -1;
#if defined(MSG_NOSIGNAL)
        struct msghdr msg{};
        msg.msg_iov = iov + cur;
        msg.msg_iovlen = static_cast<size_t>(iovcnt - cur);
        n = ::sendmsg(fd, &msg, MSG_NOSIGNAL);
        if (n < 0 && errno == ENOTSOCK) {
            n = ::writev(fd, iov + cur, iovcnt - cur);
        }
#else
        n = ::writev(fd, iov + cur, iovcnt - cur);
#endif
        if (n < 0) {
            if (errno == EINTR) continue;
            if (errno == EAGAIN || errno == EWOULDBLOCK) {
                int wrc = wait_fd_writable_deadline(fd, deadline);
                if (wrc != 0) return wrc;
                continue;
            }
            return -errno;
        }
        if (n == 0) {
            return -EPIPE;
        }
        size_t advanced = static_cast<size_t>(n);
        if (wire_sent) {
            *wire_sent += static_cast<uint64_t>(advanced);
        }
        while (advanced > 0 && cur < iovcnt) {
            if (advanced >= iov[cur].iov_len) {
                advanced -= iov[cur].iov_len;
                iov[cur].iov_len = 0;
                cur++;
            } else {
                iov[cur].iov_base = static_cast<uint8_t*>(iov[cur].iov_base) + advanced;
                iov[cur].iov_len -= advanced;
                advanced = 0;
            }
        }
    }
    return 0;
}

static int emit_skvb_frame_deadline(
    int fd,
    const struct iovec* parts,
    int part_cnt,
    bool http_chunked,
    std::chrono::steady_clock::time_point deadline,
    uint64_t* wire_sent) noexcept {
    size_t total_len = 0;
    for (int i = 0; i < part_cnt; ++i) {
        total_len += parts[i].iov_len;
    }
    if (total_len == 0) return 0;
    if (!http_chunked) {
        struct iovec local_iov[4];
        for (int i = 0; i < part_cnt; ++i) local_iov[i] = parts[i];
        return writev_all_deadline(fd, local_iov, part_cnt, deadline, wire_sent);
    }
    char chunk_hdr[24];
    int hdr_len = std::snprintf(chunk_hdr, sizeof(chunk_hdr), "%zx\r\n", total_len);
    if (hdr_len <= 0 || static_cast<size_t>(hdr_len) >= sizeof(chunk_hdr)) {
        return -EINVAL;
    }
    static const char kCrLf[2] = {'\r', '\n'};
    struct iovec chunk_iov[6];
    chunk_iov[0].iov_base = chunk_hdr;
    chunk_iov[0].iov_len  = static_cast<size_t>(hdr_len);
    for (int i = 0; i < part_cnt; ++i) {
        chunk_iov[1 + i] = parts[i];
    }
    chunk_iov[1 + part_cnt].iov_base = const_cast<char*>(kCrLf);
    chunk_iov[1 + part_cnt].iov_len  = 2u;
    return writev_all_deadline(fd, chunk_iov, part_cnt + 2, deadline, wire_sent);
}

static int pread_exact_eintr(
    int fd,
    uint8_t* dst,
    size_t len,
    uint64_t offset) noexcept {
    size_t rem = len;
    uint8_t* p = dst;
    uint64_t off = offset;
    while (rem > 0) {
        ssize_t got = ::pread(fd, p, rem, static_cast<off_t>(off));
        if (got < 0) {
            if (errno == EINTR) continue;
            return -errno;
        }
        if (got == 0) {
            return -EIO;
        }
        p += got;
        off += static_cast<uint64_t>(got);
        rem -= static_cast<size_t>(got);
    }
    return 0;
}

}  // namespace

extern "C" {

typedef struct DS41KvStreamStats {
    uint32_t requested_keys;
    uint32_t emitted_keys;
    uint32_t found_blocks;
    uint32_t missing_blocks;
    uint32_t crc_failures;
    uint32_t truncated_by_budget;
    uint64_t payload_bytes_sent;
    uint64_t wire_bytes_sent;
} DS41KvStreamStats;

int ds41_kv_ro_index_stream_skvb_to_fd(
    DS41KvRoIndex* ro,
    int out_fd,
    const uint8_t* keys_flat,
    uint32_t count,
    uint32_t max_response_bytes,
    uint32_t timeout_ms,
    uint32_t http_chunked,
    DS41KvStreamStats* out_stats) {
    // CRITICAL SINGLE-OWNER FD INVARIANT (#416):
    // `out_fd` is borrowed for writes only and is NEVER closed by this function
    // on any success or error path.
    DS41KvStreamStats st{};
    if (out_stats) {
        *out_stats = st;
    }
    if (!ro || out_fd < 0 || (count > 0u && !keys_flat)) {
        return -EINVAL;
    }
    if (count > kMaxStreamBatchKeys) {
        return -E2BIG;
    }
    if (max_response_bytes < kSkvbHeaderBytes) {
        return -ENOSPC;
    }

#if defined(SO_NOSIGPIPE)
    {
        int one = 1;
        (void)::setsockopt(out_fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
    }
#endif

    const uint32_t eff_timeout_ms = (timeout_ms == 0u) ? 10000u : timeout_ms;
    const auto deadline = std::chrono::steady_clock::now() +
                          std::chrono::milliseconds(eff_timeout_ms);

    // Hold mmap snapshot refcount + private dup of ring_fd through completion
    // so concurrent index refresh() can never unmap or close under our stream.
    std::shared_ptr<RoIdxSnapshot> s;
    ScopedPrivateFd ring_dup;
    int direct = 0;
    {
        std::lock_guard<std::mutex> lk(ro->mu);
        ro->ensure_ring_open_locked();
        s = ro->snap;
        direct = ro->direct_active;
        if (ro->ring_fd >= 0) {
            ring_dup.fd = ::dup(ro->ring_fd);
        }
    }

    st.requested_keys = count;
    const uint32_t max_items_by_hdr = static_cast<uint32_t>(
        (max_response_bytes - kSkvbHeaderBytes) / kSkvbItemHdrBytes);
    const uint32_t emit_count = std::min<uint32_t>(count, max_items_by_hdr);
    st.emitted_keys = emit_count;
    if (emit_count < count) {
        st.truncated_by_budget = 1u;
        st.missing_blocks += (count - emit_count);
    }

    const bool chunked = (http_chunked != 0u);
    uint8_t skvb_hdr[kSkvbHeaderBytes];
    std::memcpy(skvb_hdr, "SKVB", 4u);
    store_u32_le(skvb_hdr + 4u, emit_count);
    {
        struct iovec hdr_iov{};
        hdr_iov.iov_base = skvb_hdr;
        hdr_iov.iov_len  = kSkvbHeaderBytes;
        int rc = emit_skvb_frame_deadline(
            out_fd, &hdr_iov, 1, chunked, deadline, &st.wire_bytes_sent);
        if (rc != 0) {
            if (out_stats) *out_stats = st;
            return rc;
        }
    }

    uint64_t used_budget = kSkvbHeaderBytes;
    for (uint32_t i = 0; i < emit_count; ++i) {
        const uint8_t* key32 = keys_flat + static_cast<size_t>(i) * DS41_KV_KEY_BYTES;
        const uint64_t reserved_tail =
            static_cast<uint64_t>(emit_count - 1u - i) * kSkvbItemHdrBytes;

        const PersistedIdxRecord* rec =
            (s && s->num_entries > 0u && ring_dup.fd >= 0) ? s->find_key(key32) : nullptr;
        bool sent_hit = false;

        if (rec != nullptr &&
            rec->payload_bytes > 0u &&
            rec->aligned_bytes >= rec->payload_bytes &&
            rec->aligned_bytes <= kStreamSlabBytes &&
            (rec->offset % s->block_align) == 0u &&
            (rec->aligned_bytes % s->block_align) == 0u &&
            rec->offset + rec->aligned_bytes <= s->capacity_bytes) {
            const uint64_t needed_budget =
                kSkvbItemHdrBytes + static_cast<uint64_t>(rec->payload_bytes);
            if (used_budget + needed_budget + reserved_tail <= max_response_bytes) {
                ScopedSlabLease lease;
                int lrc = stream_staging_pool().acquire_contiguous(
                    static_cast<size_t>(rec->aligned_bytes),
                    deadline,
                    &lease.ptr,
                    &lease.mask);
                if (lrc != 0) {
                    if (out_stats) *out_stats = st;
                    return lrc;
                }

                int prc = pread_exact_eintr(
                    ring_dup.fd,
                    lease.ptr,
                    static_cast<size_t>(rec->aligned_bytes),
                    rec->offset);
#if defined(__linux__)
                if (prc == 0 && !direct) {
                    (void)::posix_fadvise(
                        ring_dup.fd,
                        static_cast<off_t>(rec->offset),
                        static_cast<off_t>(rec->aligned_bytes),
                        POSIX_FADV_DONTNEED);
                }
#else
                (void)direct;
#endif
                // Verify Castagnoli CRC32C BEFORE publishing a single byte of this item!
                if (prc == 0 &&
                    crc32c_compute(lease.ptr, rec->payload_bytes) == rec->crc32c) {
                    const uint32_t wire_crc =
                        ieee_crc32_compute(lease.ptr, rec->payload_bytes);
                    uint8_t item_hdr[kSkvbItemHdrBytes];
                    std::memcpy(item_hdr, key32, DS41_KV_KEY_BYTES);
                    item_hdr[32] = 1u;
                    store_u32_le(item_hdr + 33u, wire_crc);
                    store_u32_le(item_hdr + 37u, rec->payload_bytes);

                    struct iovec item_iov[2];
                    item_iov[0].iov_base = item_hdr;
                    item_iov[0].iov_len  = kSkvbItemHdrBytes;
                    item_iov[1].iov_base = lease.ptr;
                    item_iov[1].iov_len  = static_cast<size_t>(rec->payload_bytes);

                    int wrc = emit_skvb_frame_deadline(
                        out_fd, item_iov, 2, chunked, deadline, &st.wire_bytes_sent);
                    if (wrc != 0) {
                        if (out_stats) *out_stats = st;
                        return wrc;
                    }
                    used_budget += needed_budget;
                    st.found_blocks++;
                    st.payload_bytes_sent += rec->payload_bytes;
                    sent_hit = true;
                } else if (prc == 0) {
                    // Concurrent ring wrap / disk corruption: fail closed BEFORE publish!
                    st.crc_failures++;
                }
            } else {
                st.truncated_by_budget = 1u;
            }
        }

        if (!sent_hit) {
            uint8_t miss_hdr[kSkvbItemHdrBytes];
            std::memset(miss_hdr, 0, sizeof(miss_hdr));
            std::memcpy(miss_hdr, key32, DS41_KV_KEY_BYTES);
            struct iovec miss_iov{};
            miss_iov.iov_base = miss_hdr;
            miss_iov.iov_len  = kSkvbItemHdrBytes;
            int wrc = emit_skvb_frame_deadline(
                out_fd, &miss_iov, 1, chunked, deadline, &st.wire_bytes_sent);
            if (wrc != 0) {
                if (out_stats) *out_stats = st;
                return wrc;
            }
            used_budget += kSkvbItemHdrBytes;
            st.missing_blocks++;
        }
    }

    if (chunked) {
        static const char kEndChunk[5] = {'0', '\r', '\n', '\r', '\n'};
        struct iovec end_iov{};
        end_iov.iov_base = const_cast<char*>(kEndChunk);
        end_iov.iov_len  = sizeof(kEndChunk);
        int wrc = writev_all_deadline(out_fd, &end_iov, 1, deadline, &st.wire_bytes_sent);
        if (wrc != 0) {
            if (out_stats) *out_stats = st;
            return wrc;
        }
    }

    if (out_stats) {
        *out_stats = st;
    }
    return 0;
}

}  // extern "C"

// ---------------------------------------------------------------------------
// v0.8.0 KV3 (`SPARK_V080_NVME_QOS=1`): `<ring_path>.qos` Public C ABI
// ---------------------------------------------------------------------------

extern "C" {

DS41NvmeQosHandle* ds41_nvme_qos_open(
    const char* qos_path,
    uint32_t tier,
    uint32_t lease_timeout_ms) {
    if (!qos_path || !qos_path[0] || tier > DS41_NVME_QOS_TIER2_BG_WRITE) {
        errno = EINVAL;
        return nullptr;
    }
    int qos_fd = -1;
    DS41NvmeQosPage* page = map_or_init_qos_page(qos_path, &qos_fd);
    if (!page) return nullptr;

    auto* h = new (std::nothrow) DS41NvmeQosHandle();
    if (!h) {
        ::munmap(page, kQosPageBytes);
        if (qos_fd >= 0) ::close(qos_fd);
        errno = ENOMEM;
        return nullptr;
    }
    h->path             = qos_path;
    h->qos_fd           = qos_fd;
    h->page             = page;
    h->tier             = tier;
    h->my_pid           = static_cast<int32_t>(::getpid());
    h->my_pid_ns        = read_self_pid_ns_inum();
    h->my_start_ticks   = read_proc_starttime_ticks(h->my_pid);
    uint32_t eff_ms     = (lease_timeout_ms == 0u) ? 2000u : std::clamp<uint32_t>(lease_timeout_ms, 20u, 120000u);
    h->lease_timeout_ns = static_cast<uint64_t>(eff_ms) * 1000000ULL;
    {
        QosScopedSlowpathLock slow_lk(h->qos_fd);
        if (slow_lk.locked()) {
            (void)claim_qos_slot_locked(h);
        }
    }
    return h;
}

void ds41_nvme_qos_close(DS41NvmeQosHandle* h) {
    if (!h) return;
    if (h->page) {
        {
            QosScopedSlowpathLock slow_lk(h->qos_fd);
            if (slow_lk.locked()) {
                const uint64_t now_ns = monotonic_now_ns();
                const uint64_t now_ms = monotonic_now_ms_from_ns(now_ns);
                const uint64_t ov_ms  = qos_ov_now_ms_from_ns(now_ns);
                if (h->overflow_inflight > 0u) {
                    const uint32_t ov_delta = h->overflow_inflight;
                    const uint32_t my_ep = h->overflow_epoch;
                    h->overflow_inflight = 0u;
                    h->overflow_epoch = 0u;
                    if (h->tier == DS41_NVME_QOS_TIER0_CRITICAL_READ) {
                        auto [matched, rem] = qos_overflow_exit_if_epoch(
                            &h->page->hdr.tier0_overflow_inflight, my_ep, ov_delta, ov_ms);
                        if (matched && rem == 0u) {
                            __atomic_store_n(&h->page->hdr.tier0_last_drain_ns, now_ns, __ATOMIC_RELEASE);
                        }
                    } else if (h->tier == DS41_NVME_QOS_TIER1_PEER_STREAM) {
                        auto [matched, rem] = qos_overflow_exit_if_epoch(
                            &h->page->hdr.tier1_overflow_inflight, my_ep, ov_delta, ov_ms);
                        if (matched && rem == 0u) {
                            __atomic_store_n(&h->page->hdr.tier1_last_drain_ns, now_ns, __ATOMIC_RELEASE);
                        }
                    }
                }
                if (h->slot_idx < kQosMaxSlots && h->my_gen != 0u) {
                    DS41NvmeQosSlotRaw& sl = h->page->slots[h->slot_idx];
                    uint64_t cur = __atomic_load_n(&sl.ctrl, __ATOMIC_ACQUIRE);
                    while (qos_ctrl_state(cur) == kQosSlotActive && qos_ctrl_gen(cur) == h->my_gen) {
                        const uint32_t next_g = qos_next_nonzero_gen(h->my_gen);
                        const uint64_t claiming = qos_make_ctrl(kQosSlotClaiming, next_g, 0u, 0u);
                        if (__atomic_compare_exchange_n(
                                &sl.ctrl, &cur, claiming, true,
                                __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
                            uint64_t hb_prev = __atomic_load_n(&sl.hb_gen, __ATOMIC_ACQUIRE);
                            while (qos_hb_gen(hb_prev) == h->my_gen &&
                                   __atomic_load_n(&sl.ctrl, __ATOMIC_ACQUIRE) == claiming) {
                                if (__atomic_compare_exchange_n(
                                        &sl.hb_gen, &hb_prev, qos_make_hb(next_g, now_ms), true,
                                        __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
                                    break;
                                }
                            }
                            __atomic_store_n(&sl.owner_pid, 0, __ATOMIC_RELAXED);
                            if (qos_hb_gen(__atomic_load_n(&sl.hb_gen, __ATOMIC_ACQUIRE)) == next_g) {
                                uint64_t exp_claim = claiming;
                                (void)__atomic_compare_exchange_n(
                                    &sl.ctrl, &exp_claim, qos_make_ctrl(kQosSlotFree, next_g, 0u, 0u), false,
                                    __ATOMIC_ACQ_REL, __ATOMIC_RELAXED);
                            }
                            break;
                        }
                    }
                }
            }
        }
        ::munmap(h->page, kQosPageBytes);
        h->page = nullptr;
    }
    if (h->qos_fd >= 0) {
        ::close(h->qos_fd);
        h->qos_fd = -1;
    }
    delete h;
}

int ds41_nvme_qos_enter(DS41NvmeQosHandle* h, uint32_t ops_count) {
    if (!h || !h->page) return -EINVAL;
    const uint32_t delta = (ops_count == 0u) ? 1u : ops_count;
    const uint64_t now_ns = monotonic_now_ns();
    const uint64_t now_ms = monotonic_now_ms_from_ns(now_ns);

    // Lock-free fast path when handle already owns an `Active` slot!
    if (h->slot_idx < kQosMaxSlots && h->my_gen != 0u) {
        DS41NvmeQosSlotRaw& sl = h->page->slots[h->slot_idx];
        uint64_t cur = __atomic_load_n(&sl.ctrl, __ATOMIC_ACQUIRE);
        if (qos_ctrl_state(cur) == kQosSlotActive && qos_ctrl_gen(cur) == h->my_gen) {
            if (qos_publish_gen_heartbeat(&sl.ctrl, cur, &sl.hb_gen, h->my_gen, now_ms)) {
                cur = __atomic_load_n(&sl.ctrl, __ATOMIC_ACQUIRE);
                while (qos_ctrl_state(cur) == kQosSlotActive && qos_ctrl_gen(cur) == h->my_gen) {
                    const uint32_t cur_inf = qos_ctrl_inflight(cur);
                    const uint32_t nxt_inf =
                        (UINT32_MAX - cur_inf < delta) ? UINT32_MAX : (cur_inf + delta);
                    const uint64_t desired =
                        qos_make_ctrl(kQosSlotActive, h->my_gen, nxt_inf, h->tier);
                    if (__atomic_compare_exchange_n(
                            &sl.ctrl, &cur, desired, true,
                            __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
                        (void)qos_publish_gen_heartbeat(
                            &sl.ctrl, desired, &sl.hb_gen, h->my_gen, now_ms);
                        __atomic_store_n(&sl.last_active_ns, now_ns, __ATOMIC_RELAXED);
                        return static_cast<int>(h->my_gen & 0x7FFFFFFFu);
                    }
                }
            }
        }
    }

    errno = 0;
    QosScopedSlowpathLock slow_lk(h->qos_fd);
    if (!slow_lk.locked()) {
        return (errno != 0) ? -errno : -ENOLCK;
    }
    if (claim_qos_slot_locked(h, /*initial_inflight=*/delta)) {
        return static_cast<int>(h->my_gen & 0x7FFFFFFFu);
    }

    // Single-word `[epoch:16 | count:12 | ms:36]` atomic overflow (#553 P1-15 + #558/#562 #9):
    // count AND timestamp publish together in one 64-bit CAS under `slow_lk`, and over-capacity
    // (`cnt + delta > 4095`) is rejected with `-EBUSY` backpressure so holds are NEVER lost!
    const uint64_t ov_ms = qos_ov_now_ms_from_ns(monotonic_now_ns());
    if (h->tier == DS41_NVME_QOS_TIER0_CRITICAL_READ) {
        uint32_t ep = 0u;
        if (!qos_overflow_enter_atomic(
                &h->page->hdr.tier0_overflow_inflight, delta, ov_ms, &ep)) {
            return -EBUSY;
        }
        if (h->overflow_epoch != ep) {
            h->overflow_epoch = ep;
            h->overflow_inflight = 0u;
        }
        h->overflow_inflight += delta;
        return static_cast<int>(static_cast<uint32_t>(kQosOverflowLeaseToken) | (ep & 0x3FFFFFFFu));
    }
    if (h->tier == DS41_NVME_QOS_TIER1_PEER_STREAM) {
        uint32_t ep = 0u;
        if (!qos_overflow_enter_atomic(
                &h->page->hdr.tier1_overflow_inflight, delta, ov_ms, &ep)) {
            return -EBUSY;
        }
        if (h->overflow_epoch != ep) {
            h->overflow_epoch = ep;
            h->overflow_inflight = 0u;
        }
        h->overflow_inflight += delta;
        return static_cast<int>(static_cast<uint32_t>(kQosOverflowLeaseToken) | (ep & 0x3FFFFFFFu));
    }
    return -EBUSY;
}

void ds41_nvme_qos_heartbeat(DS41NvmeQosHandle* h) {
    if (!h || !h->page) return;
    const uint64_t now_ns = monotonic_now_ns();
    const uint64_t now_ms = monotonic_now_ms_from_ns(now_ns);
    if (h->overflow_inflight > 0u && h->overflow_epoch != 0u) {
        const uint64_t ov_ms = qos_ov_now_ms_from_ns(now_ns);
        if (h->tier == DS41_NVME_QOS_TIER0_CRITICAL_READ) {
            qos_overflow_heartbeat_atomic(
                &h->page->hdr.tier0_overflow_inflight, h->overflow_epoch, ov_ms);
        } else if (h->tier == DS41_NVME_QOS_TIER1_PEER_STREAM) {
            qos_overflow_heartbeat_atomic(
                &h->page->hdr.tier1_overflow_inflight, h->overflow_epoch, ov_ms);
        }
    }
    if (h->slot_idx >= kQosMaxSlots || h->my_gen == 0u) return;
    DS41NvmeQosSlotRaw& sl = h->page->slots[h->slot_idx];
    const uint64_t cur = __atomic_load_n(&sl.ctrl, __ATOMIC_ACQUIRE);
    if (qos_ctrl_state(cur) == kQosSlotActive && qos_ctrl_gen(cur) == h->my_gen) {
        (void)qos_publish_gen_heartbeat(&sl.ctrl, cur, &sl.hb_gen, h->my_gen, now_ms);
    }
}

void ds41_nvme_qos_exit(DS41NvmeQosHandle* h, uint32_t ops_count) {
    if (!h || !h->page) return;
    uint32_t rem_delta = (ops_count == 0u) ? 1u : ops_count;
    const uint64_t now_ns = monotonic_now_ns();
    const uint64_t now_ms = monotonic_now_ms_from_ns(now_ns);

    if (h->overflow_inflight > 0u && rem_delta > 0u) {
        QosScopedSlowpathLock slow_lk(h->qos_fd);
        if (slow_lk.locked()) {
            const uint64_t ov_now_ns = monotonic_now_ns();
            const uint64_t ov_ms = qos_ov_now_ms_from_ns(ov_now_ns);
            const uint32_t ov_sub = std::min<uint32_t>(h->overflow_inflight, rem_delta);
            const uint32_t my_ep = h->overflow_epoch;
            h->overflow_inflight -= ov_sub;
            if (h->overflow_inflight == 0u) {
                h->overflow_epoch = 0u;
            }
            rem_delta -= ov_sub;
            if (h->tier == DS41_NVME_QOS_TIER0_CRITICAL_READ) {
                auto [matched, rem] = qos_overflow_exit_if_epoch(
                    &h->page->hdr.tier0_overflow_inflight, my_ep, ov_sub, ov_ms);
                if (matched) {
                    if (rem == 0u) {
                        __atomic_store_n(&h->page->hdr.tier0_last_drain_ns, ov_now_ns, __ATOMIC_RELEASE);
                    }
                } else {
                    // Lease epoch already expired & reclaimed — drop stale local remainder cleanly!
                    h->overflow_inflight = 0u;
                    h->overflow_epoch = 0u;
                }
            } else if (h->tier == DS41_NVME_QOS_TIER1_PEER_STREAM) {
                auto [matched, rem] = qos_overflow_exit_if_epoch(
                    &h->page->hdr.tier1_overflow_inflight, my_ep, ov_sub, ov_ms);
                if (matched) {
                    if (rem == 0u) {
                        __atomic_store_n(&h->page->hdr.tier1_last_drain_ns, ov_now_ns, __ATOMIC_RELEASE);
                    }
                } else {
                    h->overflow_inflight = 0u;
                    h->overflow_epoch = 0u;
                }
            }
        } else {
            return;
        }
    }
    if (rem_delta == 0u || h->slot_idx >= kQosMaxSlots || h->my_gen == 0u) return;

    DS41NvmeQosSlotRaw& sl = h->page->slots[h->slot_idx];
    uint64_t cur = __atomic_load_n(&sl.ctrl, __ATOMIC_ACQUIRE);
    while (qos_ctrl_state(cur) == kQosSlotActive && qos_ctrl_gen(cur) == h->my_gen) {
        const uint32_t cur_inf = qos_ctrl_inflight(cur);
        if (cur_inf == 0u) break;
        (void)qos_publish_gen_heartbeat(&sl.ctrl, cur, &sl.hb_gen, h->my_gen, now_ms);
        const uint32_t next_inf = (cur_inf > rem_delta) ? (cur_inf - rem_delta) : 0u;
        const uint64_t desired =
            qos_make_ctrl(kQosSlotActive, h->my_gen, next_inf, h->tier);
        if (__atomic_compare_exchange_n(
                &sl.ctrl, &cur, desired, true,
                __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
            (void)qos_publish_gen_heartbeat(&sl.ctrl, desired, &sl.hb_gen, h->my_gen, now_ms);
            if (next_inf == 0u) {
                if (h->tier == DS41_NVME_QOS_TIER0_CRITICAL_READ) {
                    __atomic_store_n(&h->page->hdr.tier0_last_drain_ns, now_ns, __ATOMIC_RELEASE);
                } else if (h->tier == DS41_NVME_QOS_TIER1_PEER_STREAM) {
                    __atomic_store_n(&h->page->hdr.tier1_last_drain_ns, now_ns, __ATOMIC_RELEASE);
                }
            }
            break;
        }
    }
}

uint32_t ds41_nvme_qos_recommend_write_qd(
    DS41NvmeQosHandle* h,
    uint32_t default_qd,
    uint32_t* out_reclaimed) {
    const uint32_t idle_qd = std::max<uint32_t>(1u, std::min<uint32_t>(default_qd ? default_qd : 16u, 64u));
    if (!h || !h->page) {
        if (out_reclaimed) *out_reclaimed = 0u;
        return idle_qd;
    }
    uint32_t t0 = 0u;
    uint32_t t1 = 0u;
    uint32_t reclaimed = 0u;
    {
        QosScopedSlowpathLock slow_lk(h->qos_fd);
        if (!slow_lk.locked()) {
            // #562 #8 Fix: Prohibit unlocked shared-page mutation and conservatively cap write QD at 2!
            if (out_reclaimed) *out_reclaimed = 0u;
            return std::min<uint32_t>(2u, idle_qd);
        }
        reclaimed = qos_scan_and_reclaim(
            h->page, h->my_pid_ns, h->lease_timeout_ns, nullptr, &t0, &t1, nullptr);
    }
    if (out_reclaimed) *out_reclaimed = reclaimed;
    const uint64_t now_ns = monotonic_now_ns();
    const uint64_t t0_drain = __atomic_load_n(&h->page->hdr.tier0_last_drain_ns, __ATOMIC_ACQUIRE);
    const uint64_t t1_drain = __atomic_load_n(&h->page->hdr.tier1_last_drain_ns, __ATOMIC_ACQUIRE);
    if (t0 > 0u || (t0_drain > 0ULL && now_ns >= t0_drain && (now_ns - t0_drain) < kQosHoldoverNs)) {
        return std::min<uint32_t>(2u, idle_qd);
    }
    if (t1 > 0u || (t1_drain > 0ULL && now_ns >= t1_drain && (now_ns - t1_drain) < kQosHoldoverNs)) {
        return std::min<uint32_t>(4u, idle_qd);
    }
    return idle_qd;
}

int ds41_nvme_qos_snapshot(
    const char* qos_path,
    uint32_t lease_timeout_ms,
    DS41NvmeQosStats* out_stats) {
    if (!qos_path || !qos_path[0] || !out_stats) return -EINVAL;
    std::memset(out_stats, 0, sizeof(*out_stats));
    int qos_fd = -1;
    DS41NvmeQosPage* page = map_or_init_qos_page(qos_path, &qos_fd);
    if (!page) return -errno;
    const uint32_t eff_ms = (lease_timeout_ms == 0u) ? 2000u : std::clamp<uint32_t>(lease_timeout_ms, 20u, 120000u);
    const uint64_t lease_ns = static_cast<uint64_t>(eff_ms) * 1000000ULL;
    const uint64_t my_ns = read_self_pid_ns_inum();
    uint32_t active = 0u;
    uint32_t t0 = 0u;
    uint32_t t1 = 0u;
    uint32_t t2 = 0u;
    {
        errno = 0;
        QosScopedSlowpathLock slow_lk(qos_fd);
        if (!slow_lk.locked()) {
            int err = (errno != 0) ? errno : ENOLCK;
            ::munmap(page, kQosPageBytes);
            if (qos_fd >= 0) ::close(qos_fd);
            return -err;
        }
        (void)qos_scan_and_reclaim(page, my_ns, lease_ns, &active, &t0, &t1, &t2);
    }
    const uint64_t now_ns = monotonic_now_ns();
    const uint64_t t0_drain = __atomic_load_n(&page->hdr.tier0_last_drain_ns, __ATOMIC_ACQUIRE);
    const uint64_t t1_drain = __atomic_load_n(&page->hdr.tier1_last_drain_ns, __ATOMIC_ACQUIRE);
    uint32_t rec_qd = 16u;
    if (t0 > 0u || (t0_drain > 0ULL && now_ns >= t0_drain && (now_ns - t0_drain) < kQosHoldoverNs)) {
        rec_qd = 2u;
    } else if (t1 > 0u || (t1_drain > 0ULL && now_ns >= t1_drain && (now_ns - t1_drain) < kQosHoldoverNs)) {
        rec_qd = 4u;
    }
    out_stats->active_slots          = active;
    out_stats->tier0_inflight_ops    = t0;
    out_stats->tier1_inflight_ops    = t1;
    out_stats->tier2_inflight_ops    = t2;
    out_stats->recommended_write_qd  = rec_qd;
    out_stats->last_tier2_write_qd   = __atomic_load_n(&page->hdr.last_tier2_write_qd, __ATOMIC_RELAXED);
    out_stats->stale_reclaims_total  = __atomic_load_n(&page->hdr.stale_reclaims_total, __ATOMIC_RELAXED);
    out_stats->tier2_throttled_waves = __atomic_load_n(&page->hdr.tier2_throttled_waves, __ATOMIC_RELAXED);
    ::munmap(page, kQosPageBytes);
    if (qos_fd >= 0) ::close(qos_fd);
    return 0;
}

int ds41_nvme_qos_inject_slot_for_test(
    const char* qos_path,
    uint32_t slot_idx,
    uint32_t tier,
    int32_t fake_pid,
    uint64_t fake_start_ticks,
    uint64_t fake_pid_ns,
    uint32_t inflight_ops,
    int64_t heartbeat_age_ms) {
    if (!qos_path || !qos_path[0] || slot_idx >= kQosMaxSlots || tier > DS41_NVME_QOS_TIER2_BG_WRITE) {
        return -EINVAL;
    }
    int qos_fd = -1;
    DS41NvmeQosPage* page = map_or_init_qos_page(qos_path, &qos_fd);
    if (!page) return -errno;
    {
        errno = 0;
        QosScopedSlowpathLock slow_lk(qos_fd);
        if (!slow_lk.locked()) {
            int err = (errno != 0) ? errno : ENOLCK;
            ::munmap(page, kQosPageBytes);
            if (qos_fd >= 0) ::close(qos_fd);
            return -err;
        }
        const uint64_t now_ns = monotonic_now_ns();
        const uint64_t now_ms = monotonic_now_ms_from_ns(now_ns);
        const uint64_t age_ms = (heartbeat_age_ms > 0) ? static_cast<uint64_t>(heartbeat_age_ms) : 0ULL;
        const uint64_t hb_ms  = (now_ms > age_ms) ? (now_ms - age_ms) : 1ULL;
        const uint64_t age_ns = age_ms * 1000000ULL;
        const uint64_t hb_ns  = (now_ns > age_ns) ? (now_ns - age_ns) : 1ULL;
        DS41NvmeQosSlotRaw& sl = page->slots[slot_idx];
        const uint32_t prev_g = qos_ctrl_gen(__atomic_load_n(&sl.ctrl, __ATOMIC_ACQUIRE));
        const uint32_t new_g  = qos_next_nonzero_gen(prev_g);
        __atomic_store_n(&sl.ctrl, qos_make_ctrl(kQosSlotClaiming, new_g, 0u, tier), __ATOMIC_SEQ_CST);
        __atomic_store_n(&sl.hb_gen, qos_make_hb(new_g, hb_ms), __ATOMIC_RELEASE);
        __atomic_store_n(&sl.tier, tier, __ATOMIC_RELAXED);
        __atomic_store_n(&sl.owner_pid, fake_pid, __ATOMIC_RELAXED);
        __atomic_store_n(&sl.owner_tid_hash, 0xCAFEBABEu, __ATOMIC_RELAXED);
        __atomic_store_n(&sl.pid_ns_inum, fake_pid_ns, __ATOMIC_RELAXED);
        __atomic_store_n(&sl.proc_start_ticks, fake_start_ticks, __ATOMIC_RELAXED);
        __atomic_store_n(&sl.last_active_ns, hb_ns, __ATOMIC_RELAXED);
        __atomic_store_n(&sl.ctrl, qos_make_ctrl(kQosSlotActive, new_g, inflight_ops, tier), __ATOMIC_RELEASE);
    }
    ::munmap(page, kQosPageBytes);
    if (qos_fd >= 0) ::close(qos_fd);
    return 0;
}

}  // extern "C"

// ---------------------------------------------------------------------------
// v0.8.0 KV2 (`SPARK_V080_KVPEER_V2=1`): 6 MiB (`24 x 256 KiB`) Pooled Slab,
// `io_uring` QD8 Wave Read-Ahead, Negotiated `__crc32cd` CRC32C, Completion-
// Fenced `MSG_ZEROCOPY`, and C Socket-to-Buffer SKVB Receiver.
// ---------------------------------------------------------------------------

namespace {

constexpr size_t   kStreamV2ChunkBytes = 256u * 1024u;  // 256 KiB (matches 229,376 B aligned KV block!)
constexpr uint32_t kStreamV2NumChunks  = 24u;           // 24 * 256 KiB = 6.00 MiB hard cap
constexpr size_t   kStreamV2SlabBytes  = kStreamV2ChunkBytes * kStreamV2NumChunks;
constexpr uint32_t kStreamV2WaveBlocks = 8u;            // Full QD=8 wave read-ahead (#538 P2; auto-trims under 4-stripe contention!)
constexpr uint32_t kStreamV2UringQd    = 8u;

std::atomic<int>      g_zc_sim_mode_for_test{0};
std::atomic<uint32_t> g_zc_fail_remap_mask_for_test{0u};

struct GlobalStreamStagingPoolV2 {
    std::mutex              mu;
    std::condition_variable cv;
    uint8_t*                base = nullptr;
    uint32_t                busy_mask = 0u;
    uint32_t                quarantined_mask = 0u;

    bool contains_range_locked(const void* ptr, size_t len) const noexcept {
        if (!base || !ptr || len == 0u) return false;
        const auto u_base = reinterpret_cast<uintptr_t>(base);
        const auto u_ptr  = reinterpret_cast<uintptr_t>(ptr);
        return u_ptr >= u_base && len <= kStreamV2SlabBytes &&
               (u_ptr - u_base) <= (kStreamV2SlabBytes - len);
    }

    bool ensure_allocated_locked() noexcept {
        if (base != nullptr) return true;
        void* ptr = ::mmap(
            nullptr,
            kStreamV2SlabBytes,
            PROT_READ | PROT_WRITE,
            MAP_PRIVATE | MAP_ANONYMOUS,
            -1,
            0);
        if (ptr == MAP_FAILED || !ptr) {
            return false;
        }
        base = static_cast<uint8_t*>(ptr);
        return true;
    }

    int acquire_slots(
        uint32_t chunks_per_item,
        uint32_t max_items,
        std::chrono::steady_clock::time_point deadline,
        uint8_t** out_ptrs,
        uint32_t* out_masks,
        uint32_t* out_got_items,
        uint32_t* out_total_mask,
        bool nonblocking_only = false) noexcept {
        if (chunks_per_item == 0u || chunks_per_item > kStreamV2NumChunks ||
            max_items == 0u || !out_ptrs || !out_masks || !out_got_items || !out_total_mask) {
            return -ENOSPC;
        }
        const uint32_t all_Mask = (kStreamV2NumChunks >= 32u)
                                      ? 0xFFFFFFFFu
                                      : ((1u << kStreamV2NumChunks) - 1u);
        const uint32_t run_bits = (chunks_per_item >= 32u) ? 0xFFFFFFFFu : ((1u << chunks_per_item) - 1u);

        std::unique_lock<std::mutex> lk(mu);
        if (!ensure_allocated_locked()) {
            return -ENOMEM;
        }
        for (;;) {
            if ((quarantined_mask & all_Mask) == all_Mask) {
                return -ENOSPC;
            }
            uint32_t temp_busy = busy_mask | quarantined_mask;
            uint32_t got = 0u;
            uint32_t total_m = 0u;
            for (uint32_t start = 0u; start + chunks_per_item <= kStreamV2NumChunks && got < max_items;) {
                const uint32_t cand = run_bits << start;
                if ((temp_busy & cand) == 0u) {
                    temp_busy |= cand;
                    total_m |= cand;
                    out_ptrs[got] = base + static_cast<size_t>(start) * kStreamV2ChunkBytes;
                    out_masks[got] = cand;
                    got++;
                    start += chunks_per_item;
                } else {
                    start++;
                }
            }
            if (got > 0u) {
                busy_mask = temp_busy;
                *out_got_items = got;
                *out_total_mask = total_m;
                return 0;
            }
            if (nonblocking_only) {
                return -EAGAIN;
            }
            if (std::chrono::steady_clock::now() >= deadline) {
                return -ETIMEDOUT;
            }
            if (cv.wait_until(lk, deadline) == std::cv_status::timeout &&
                std::chrono::steady_clock::now() >= deadline) {
                return -ETIMEDOUT;
            }
        }
    }

    // Detach physical pages via MAP_FIXED anonymous replacement BEFORE releasing slot mask
    // when a stream aborts/times out with un-notified MSG_ZEROCOPY SKBs in the kernel TCP queue!
    // CRITICAL P0-11 INVARIANT: Any slot whose MAP_FIXED replacement fails MUST stay permanently
    // quarantined in `quarantined_mask | busy_mask` so live DMA pages are NEVER re-leased!
    uint32_t detach_unconfirmed_zerocopy_pages(uint32_t mask) noexcept {
        if (mask == 0u) return 0u;
        uint32_t detached = 0u;
        uint32_t released_ok = 0u;
        const uint32_t fail_sim = g_zc_fail_remap_mask_for_test.load(std::memory_order_relaxed);
        std::lock_guard<std::mutex> lk(mu);
        for (uint32_t bit = 0u; bit < kStreamV2NumChunks; ++bit) {
            const uint32_t bit_m = (1u << bit);
            if ((mask & bit_m) == 0u) continue;
            bool remap_ok = false;
            if (base != nullptr && (fail_sim & bit_m) == 0u) {
                uint8_t* slot_addr = base + static_cast<size_t>(bit) * kStreamV2ChunkBytes;
                void* rep = ::mmap(
                    slot_addr,
                    kStreamV2ChunkBytes,
                    PROT_READ | PROT_WRITE,
                    MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED,
                    -1,
                    0);
                remap_ok = (rep != MAP_FAILED && rep == slot_addr);
            }
            if (remap_ok) {
                detached++;
                released_ok |= bit_m;
            } else {
                quarantined_mask |= bit_m;
                busy_mask |= bit_m;
            }
        }
        busy_mask = (busy_mask & ~released_ok) | quarantined_mask;
        if (released_ok != 0u) {
            cv.notify_all();
        }
        return detached;
    }

    void release_mask(uint32_t mask) noexcept {
        if (mask == 0u) return;
        {
            std::lock_guard<std::mutex> lk(mu);
            busy_mask = (busy_mask & ~mask) | quarantined_mask;
        }
        cv.notify_all();
    }

    uint32_t current_busy_mask() noexcept {
        std::lock_guard<std::mutex> lk(mu);
        return busy_mask;
    }

    uint32_t current_quarantined_mask() noexcept {
        std::lock_guard<std::mutex> lk(mu);
        return quarantined_mask;
    }

    void reset_quarantine_for_test() noexcept {
        {
            std::lock_guard<std::mutex> lk(mu);
            busy_mask &= ~quarantined_mask;
            quarantined_mask = 0u;
        }
        cv.notify_all();
    }
};

inline GlobalStreamStagingPoolV2& stream_staging_pool_v2() noexcept {
    static GlobalStreamStagingPoolV2 kPoolV2;
    return kPoolV2;
}

inline bool zc_seq_in_range(uint32_t seq, uint32_t lo, uint32_t hi) noexcept {
    return static_cast<int32_t>(seq - lo) >= 0 && static_cast<int32_t>(hi - seq) >= 0;
}

// Per-socket `(fd, st_dev, st_ino)` SO_ZEROCOPY sequence counter registry (#538 P0-11):
// Tracks exact monotonic kernel `sk_zckey` per live socket across keep-alive requests
// (automatically resetting when an FD number is closed & recycled with a new inode) so
// out-of-order first notifications (`ID 1` arriving before `ID 0`) NEVER mis-rebase!
struct SocketZcSeqRegistry {
    struct Entry {
        uint64_t dev = 0ULL;
        uint64_t ino = 0ULL;
        uint32_t next_seq = 0u;
        bool     so_zc_enabled = false;
        bool     poisoned = false;
    };

    std::mutex mu;
    std::unordered_map<int, Entry> by_fd;

    static bool stat_fd_identity(int fd, uint64_t* out_dev, uint64_t* out_ino) noexcept {
        struct stat st{};
        if (fd < 0 || ::fstat(fd, &st) != 0) return false;
        *out_dev = static_cast<uint64_t>(st.st_dev);
        *out_ino = static_cast<uint64_t>(st.st_ino);
        return true;
    }

    bool prepare_socket(int fd, int sim_mode, bool* out_need_setsockopt) {
        *out_need_setsockopt = false;
        uint64_t dev = 0ULL, ino = 0ULL;
        if (!stat_fd_identity(fd, &dev, &ino)) return false;
        std::lock_guard<std::mutex> lk(mu);
        auto it = by_fd.find(fd);
        if (it == by_fd.end() || it->second.dev != dev || it->second.ino != ino) {
            Entry e{};
            e.dev = dev;
            e.ino = ino;
            e.next_seq = 0u;
            e.so_zc_enabled = (sim_mode > 0);
            e.poisoned = false;
            by_fd[fd] = e;
            *out_need_setsockopt = (sim_mode == 0);
            return true;
        }
        if (it->second.poisoned) {
            return false;
        }
        if (!it->second.so_zc_enabled) {
            if (sim_mode > 0) {
                it->second.so_zc_enabled = true;
            } else {
                *out_need_setsockopt = true;
            }
        }
        return true;
    }

    void mark_setsockopt_ok(int fd) {
        uint64_t dev = 0ULL, ino = 0ULL;
        if (!stat_fd_identity(fd, &dev, &ino)) return;
        std::lock_guard<std::mutex> lk(mu);
        auto it = by_fd.find(fd);
        if (it != by_fd.end() && it->second.dev == dev && it->second.ino == ino) {
            it->second.so_zc_enabled = true;
        }
    }

    uint32_t alloc_next_seq(int fd) {
        std::lock_guard<std::mutex> lk(mu);
        return by_fd[fd].next_seq++;
    }

    void poison_socket(int fd) {
        std::lock_guard<std::mutex> lk(mu);
        auto it = by_fd.find(fd);
        if (it != by_fd.end()) {
            it->second.poisoned = true;
        }
    }
};

inline SocketZcSeqRegistry& socket_zc_seq_registry() noexcept {
    static SocketZcSeqRegistry kReg;
    return kReg;
}

struct ZeroCopyCompletionTracker {
    struct PendingWave {
        uint32_t mask = 0u;
        std::vector<uint32_t> unacked_seqs;
        uint32_t sim4_polls = 0u;
    };

    int      fd = -1;
    bool     enabled = false;
    int      sim_mode = 0;
    uint32_t sim3_phase = 0u;
    std::deque<PendingWave> pending;
    DS41KvStreamV2Stats* stats = nullptr;

    void try_enable(int out_fd, bool want_zc, DS41KvStreamV2Stats* st) {
        fd = out_fd;
        stats = st;
        sim_mode = g_zc_sim_mode_for_test.load(std::memory_order_relaxed);
        if (!want_zc) return;
        bool need_sockopt = false;
        if (!socket_zc_seq_registry().prepare_socket(out_fd, sim_mode, &need_sockopt)) {
            if (stats) stats->zc_copy_fallbacks++;
            return;
        }
        if (sim_mode > 0) {
            enabled = true;
            return;
        }
#if defined(__linux__) && defined(SO_ZEROCOPY) && defined(MSG_ZEROCOPY)
        if (need_sockopt) {
            int one = 1;
            if (::setsockopt(out_fd, SOL_SOCKET, SO_ZEROCOPY, &one, sizeof(one)) != 0) {
                if (stats) stats->zc_copy_fallbacks++;
                return;
            }
            socket_zc_seq_registry().mark_setsockopt_ok(out_fd);
        }
        enabled = true;
#else
        (void)need_sockopt;
        if (stats) {
            stats->zc_copy_fallbacks++;
        }
#endif
    }

    void record_wave_zc_seqs(uint32_t mask, std::vector<uint32_t>&& wave_seqs) {
        if (mask == 0u) return;
        if (!enabled || wave_seqs.empty()) {
            stream_staging_pool_v2().release_mask(mask);
            return;
        }
        pending.push_back(PendingWave{mask, std::move(wave_seqs)});
    }

    void apply_completion_range(uint32_t lo, uint32_t hi) noexcept {
        if (pending.empty()) return;
        // Exact per-sequence hole-safe erasure (#538 P0-11):
        // Handles out-of-order notifications (`ID 1` before `ID 0`), holey partial ranges
        // (`[12, 13]` before `[10, 11]`), and duplicate notifications in O(wave_seqs) with
        // ZERO sequence rebasing and ZERO `seq_lo > seq_hi` wraparound loops!
        for (auto& pw : pending) {
            if (pw.unacked_seqs.empty()) continue;
            size_t write_idx = 0u;
            uint32_t newly_acked = 0u;
            for (size_t ri = 0u; ri < pw.unacked_seqs.size(); ++ri) {
                const uint32_t s = pw.unacked_seqs[ri];
                if (zc_seq_in_range(s, lo, hi)) {
                    newly_acked++;
                } else {
                    pw.unacked_seqs[write_idx++] = s;
                }
            }
            pw.unacked_seqs.resize(write_idx);
            if (newly_acked > 0u && stats) {
                stats->zc_completions += newly_acked;
            }
        }
        while (!pending.empty() && pending.front().unacked_seqs.empty()) {
            uint32_t m = pending.front().mask;
            pending.pop_front();
            stream_staging_pool_v2().release_mask(m);
        }
    }

    int drain_nonblocking() noexcept {
        if (!enabled || pending.empty()) return 0;
        if (sim_mode == 1) {
            // Simulated in-order delayed completion: acknowledge oldest wave
            const auto& seqs = pending.front().unacked_seqs;
            if (!seqs.empty()) {
                apply_completion_range(seqs.front(), seqs.back());
            } else {
                apply_completion_range(0u, 0u);
            }
            return 0;
        }
        if (sim_mode == 2) {
            // Simulated stalled NIC/TCP queue: never delivers completion before deadline
            return 0;
        }
        if (sim_mode == 3) {
            // Simulated out-of-order + holey completions (#538 P0-11 repro):
            // First call acks ONLY the tail half (e.g. ID 1 before ID 0, or [2..3] before [0..1]);
            // second call acks the remaining low hole [0..1]!
            const auto& seqs = pending.front().unacked_seqs;
            if (!seqs.empty()) {
                if ((sim3_phase++ & 1u) == 0u && seqs.size() >= 2u) {
                    const size_t mid = seqs.size() / 2u;
                    apply_completion_range(seqs[mid], seqs.back());
                } else {
                    const uint32_t s0 = seqs.front();
                    apply_completion_range(s0, s0);
                }
            }
            return 0;
        }
        if (sim_mode == 4) {
            // Simulated multi-stripe asynchronous NIC DMA (#546 NEW-2 repro):
            // First post-send nonblocking drain leaves the wave in flight (holding 8 slots!);
            // subsequent drain / slab-pressure drain acknowledges completion!
            auto& front_w = pending.front();
            if (front_w.sim4_polls++ == 0u) {
                return 0;
            }
            const auto& seqs = front_w.unacked_seqs;
            if (!seqs.empty()) {
                apply_completion_range(seqs.front(), seqs.back());
            } else {
                apply_completion_range(0u, 0u);
            }
            return 0;
        }
#if defined(__linux__) && defined(SO_EE_ORIGIN_ZEROCOPY)
        for (;;) {
            char cbuf[256];
            struct msghdr msg{};
            msg.msg_control = cbuf;
            msg.msg_controllen = sizeof(cbuf);
            ssize_t r = ::recvmsg(fd, &msg, MSG_ERRQUEUE | MSG_DONTWAIT);
            if (r < 0) {
                if (errno == EINTR) continue;
                if (errno == EAGAIN || errno == EWOULDBLOCK) return 0;
                return -errno;
            }
            for (struct cmsghdr* cm = CMSG_FIRSTHDR(&msg); cm != nullptr; cm = CMSG_NXTHDR(&msg, cm)) {
                if ((cm->cmsg_level == SOL_IP && cm->cmsg_type == IP_RECVERR) ||
                    (cm->cmsg_level == SOL_IPV6 && cm->cmsg_type == IPV6_RECVERR)) {
                    const auto* serr = reinterpret_cast<const struct sock_extended_err*>(CMSG_DATA(cm));
                    if (serr && serr->ee_origin == SO_EE_ORIGIN_ZEROCOPY) {
                        apply_completion_range(serr->ee_info, serr->ee_data);
                    }
                }
            }
            if (pending.empty()) break;
        }
#endif
        return 0;
    }

    int wait_until_waves_below(
        size_t max_inflight_waves,
        std::chrono::steady_clock::time_point deadline) noexcept {
        while (pending.size() > max_inflight_waves) {
            (void)drain_nonblocking();
            if (pending.size() <= max_inflight_waves) return 0;
            const auto now = std::chrono::steady_clock::now();
            if (now >= deadline) return -ETIMEDOUT;
            if (sim_mode == 2 || sim_mode == 3 || sim_mode == 4) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                continue;
            }
            auto rem_ms = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
            int wait_ms = (rem_ms <= 0) ? 1 : (rem_ms > 50 ? 50 : static_cast<int>(rem_ms));
            struct pollfd pfd{};
            pfd.fd = fd;
            pfd.events = POLLERR;
            int pr = ::poll(&pfd, 1, wait_ms);
            if (pr < 0 && errno != EINTR) return -errno;
        }
        return 0;
    }

    int teardown_safe(std::chrono::steady_clock::time_point deadline) noexcept {
        int wait_rc = 0;
        if (!pending.empty()) {
            wait_rc = wait_until_waves_below(0u, deadline);
        }
        if (!pending.empty() && fd >= 0) {
            socket_zc_seq_registry().poison_socket(fd);
            if (wait_rc == 0) wait_rc = -ETIMEDOUT;
        }
        while (!pending.empty()) {
            uint32_t m = pending.front().mask;
            pending.pop_front();
            uint32_t det = stream_staging_pool_v2().detach_unconfirmed_zerocopy_pages(m);
            if (stats) stats->zc_detached_slots += det;
        }
        return wait_rc;
    }
};

// Normal kernel-copy sendmsg for small stack/static framing headers (#538 P0-10):
// NEVER sets MSG_ZEROCOPY, so stack bytes (`chunk_hdr`, `item_hdrs`, `kCrLf`, `skvb_hdr`)
// are copied synchronously into kernel skbuff memory before `sendmsg` returns!
static int sendmsg_copy_deadline(
    int fd,
    struct iovec* iov,
    int iovcnt,
    bool more_follows,
    std::chrono::steady_clock::time_point deadline,
    uint64_t* wire_sent) noexcept {
    int cur = 0;
    while (cur < iovcnt) {
        while (cur < iovcnt && iov[cur].iov_len == 0) {
            cur++;
        }
        if (cur >= iovcnt) break;
        if (std::chrono::steady_clock::now() >= deadline) {
            return -ETIMEDOUT;
        }
#if defined(MSG_NOSIGNAL)
        int send_flags = MSG_NOSIGNAL;
#else
        int send_flags = 0;
#endif
#if defined(__linux__) && defined(MSG_MORE)
        if (more_follows) {
            send_flags |= MSG_MORE;
        }
#else
        (void)more_follows;
#endif
        struct msghdr msg{};
        msg.msg_iov = iov + cur;
        msg.msg_iovlen = static_cast<size_t>(iovcnt - cur);
        ssize_t n = ::sendmsg(fd, &msg, send_flags);
        if (n < 0 && errno == ENOTSOCK) {
            n = ::writev(fd, iov + cur, iovcnt - cur);
        }
        if (n < 0) {
            if (errno == EINTR) continue;
            if (errno == EAGAIN || errno == EWOULDBLOCK) {
                int wrc = wait_fd_writable_deadline(fd, deadline);
                if (wrc != 0) return wrc;
                continue;
            }
            return -errno;
        }
        if (n == 0) return -EPIPE;
        size_t advanced = static_cast<size_t>(n);
        if (wire_sent) *wire_sent += static_cast<uint64_t>(advanced);
        while (advanced > 0 && cur < iovcnt) {
            if (advanced >= iov[cur].iov_len) {
                advanced -= iov[cur].iov_len;
                iov[cur].iov_len = 0;
                cur++;
            } else {
                iov[cur].iov_base = static_cast<uint8_t*>(iov[cur].iov_base) + advanced;
                iov[cur].iov_len -= advanced;
                advanced = 0;
            }
        }
    }
    return 0;
}

// Payload-only MSG_ZEROCOPY sender (#538 P0-10 & P0-11):
// `payload_ptr` MUST lie strictly inside `GlobalStreamStagingPoolV2` leased slab memory!
static int sendmsg_zerocopy_slab_payload_deadline(
    int fd,
    uint8_t* payload_ptr,
    size_t payload_len,
    bool try_zerocopy,
    int zc_sim_mode,
    bool more_follows,
    std::chrono::steady_clock::time_point deadline,
    uint64_t* wire_sent,
    std::vector<uint32_t>* out_zc_seqs,
    uint32_t* out_zc_fallbacks) {
    (void)zc_sim_mode;
    (void)out_zc_fallbacks;
    if (payload_len == 0u) return 0;

    bool use_zc = try_zerocopy;
    if (use_zc) {
        std::lock_guard<std::mutex> lk(stream_staging_pool_v2().mu);
        if (!stream_staging_pool_v2().contains_range_locked(payload_ptr, payload_len)) {
            // Hard P0-10 safety fence: refuse MSG_ZEROCOPY on any non-slab pointer!
            use_zc = false;
            if (out_zc_fallbacks) (*out_zc_fallbacks)++;
        }
    }

    size_t pos = 0u;
    while (pos < payload_len) {
        if (std::chrono::steady_clock::now() >= deadline) {
            return -ETIMEDOUT;
        }
        struct iovec iov{payload_ptr + pos, payload_len - pos};
#if defined(MSG_NOSIGNAL)
        int send_flags = MSG_NOSIGNAL;
#else
        int send_flags = 0;
#endif
#if defined(__linux__) && defined(MSG_MORE)
        if (more_follows) {
            send_flags |= MSG_MORE;
        }
#else
        (void)more_follows;
#endif
#if defined(__linux__) && defined(MSG_ZEROCOPY)
        if (use_zc && zc_sim_mode == 0) {
            send_flags |= MSG_ZEROCOPY;
        }
#endif
        struct msghdr msg{};
        msg.msg_iov = &iov;
        msg.msg_iovlen = 1u;
        ssize_t n = ::sendmsg(fd, &msg, send_flags);
        if (n < 0 && errno == ENOTSOCK) {
            use_zc = false;
            n = ::write(fd, iov.iov_base, iov.iov_len);
        }
#if defined(__linux__) && defined(MSG_ZEROCOPY)
        if (n < 0 && use_zc && zc_sim_mode == 0 &&
            (errno == ENOBUFS || errno == EOPNOTSUPP || errno == ENOPROTOOPT || errno == EINVAL)) {
            use_zc = false;
            if (out_zc_fallbacks) (*out_zc_fallbacks)++;
            continue;
        }
#endif
        if (n < 0) {
            if (errno == EINTR) continue;
            if (errno == EAGAIN || errno == EWOULDBLOCK) {
                int wrc = wait_fd_writable_deadline(fd, deadline);
                if (wrc != 0) return wrc;
                continue;
            }
            return -errno;
        }
        if (n == 0) return -EPIPE;
        if (use_zc && out_zc_seqs) {
            out_zc_seqs->push_back(socket_zc_seq_registry().alloc_next_seq(fd));
        }
        pos += static_cast<size_t>(n);
        if (wire_sent) *wire_sent += static_cast<uint64_t>(n);
    }
    return 0;
}

static int emit_skvb_v2_copy_frame_deadline(
    int fd,
    const void* buf,
    size_t len,
    bool http_chunked,
    std::chrono::steady_clock::time_point deadline,
    uint64_t* wire_sent) noexcept {
    if (len == 0u) return 0;
    char chunk_hdr[24];
    static const char kCrLf[2] = {'\r', '\n'};
    struct iovec iovs[3]{};
    int cnt = 0;
    if (http_chunked) {
        int hdr_len = std::snprintf(chunk_hdr, sizeof(chunk_hdr), "%zx\r\n", len);
        if (hdr_len <= 0 || static_cast<size_t>(hdr_len) >= sizeof(chunk_hdr)) {
            return -EINVAL;
        }
        iovs[cnt++] = iovec{chunk_hdr, static_cast<size_t>(hdr_len)};
    }
    iovs[cnt++] = iovec{const_cast<void*>(buf), len};
    if (http_chunked) {
        iovs[cnt++] = iovec{const_cast<char*>(kCrLf), 2u};
    }
    return sendmsg_copy_deadline(fd, iovs, cnt, /*more_follows=*/false, deadline, wire_sent);
}

static int wait_fd_readable_deadline(
    int fd,
    std::chrono::steady_clock::time_point deadline) noexcept {
    for (;;) {
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) return -ETIMEDOUT;
        auto rem_ms_64 = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
        int wait_ms = (rem_ms_64 <= 0)
                          ? 1
                          : (rem_ms_64 > 60000 ? 60000 : static_cast<int>(rem_ms_64));
        struct pollfd pfd{};
        pfd.fd = fd;
        pfd.events = POLLIN;
        int pr = ::poll(&pfd, 1, wait_ms);
        if (pr < 0) {
            if (errno == EINTR) continue;
            return -errno;
        }
        if (pr == 0) {
            if (std::chrono::steady_clock::now() >= deadline) return -ETIMEDOUT;
            continue;
        }
        if ((pfd.revents & (POLLERR | POLLNVAL)) != 0) return -EIO;
        if ((pfd.revents & (POLLIN | POLLHUP)) != 0) return 0;
    }
}

struct ChunkedFdReader {
    int  fd = -1;
    bool chunked = false;
    bool eof_seen = false;
    size_t chunk_rem = 0u;
    uint64_t wire_read = 0ULL;
    uint64_t max_bytes = UINT64_MAX;
    std::chrono::steady_clock::time_point deadline;
    uint8_t hdr_buf[128]{};
    size_t hdr_pos = 0u;
    size_t hdr_len = 0u;

    int raw_read_some(uint8_t* dst, size_t cap, ssize_t* out_got) noexcept {
        for (;;) {
            if (std::chrono::steady_clock::now() >= deadline) return -ETIMEDOUT;
            if (wire_read >= max_bytes) return -EFBIG;
            size_t ask = std::min<size_t>(cap, static_cast<size_t>(max_bytes - wire_read));
            ssize_t n = ::read(fd, dst, ask);
            if (n < 0) {
                if (errno == EINTR) continue;
                if (errno == EAGAIN || errno == EWOULDBLOCK) {
                    int wrc = wait_fd_readable_deadline(fd, deadline);
                    if (wrc != 0) return wrc;
                    continue;
                }
                return -errno;
            }
            wire_read += static_cast<uint64_t>(n);
            *out_got = n;
            return 0;
        }
    }

    int read_byte_buffered(uint8_t* out_b) noexcept {
        if (hdr_pos < hdr_len) {
            *out_b = hdr_buf[hdr_pos++];
            return 0;
        }
        hdr_pos = 0u;
        hdr_len = 0u;
        ssize_t got = 0;
        int rc = raw_read_some(hdr_buf, sizeof(hdr_buf), &got);
        if (rc != 0) return rc;
        if (got <= 0) return -EPIPE;
        hdr_len = static_cast<size_t>(got);
        *out_b = hdr_buf[hdr_pos++];
        return 0;
    }

    int open_next_chunk() noexcept {
        char line[64];
        size_t lpos = 0u;
        for (;;) {
            uint8_t b = 0;
            int rc = read_byte_buffered(&b);
            if (rc != 0) return rc;
            if (b == '\n') break;
            if (b != '\r') {
                if (lpos + 1u >= sizeof(line)) return -EBADMSG;
                line[lpos++] = static_cast<char>(b);
            }
        }
        line[lpos] = '\0';
        char* semi = std::strchr(line, ';');
        if (semi) *semi = '\0';
        char* endp = nullptr;
        unsigned long sz = std::strtoul(line, &endp, 16);
        if (endp == line) return -EBADMSG;
        chunk_rem = static_cast<size_t>(sz);
        if (chunk_rem == 0u) {
            // Consume trailing CRLF after 0-chunk
            uint8_t c1 = 0, c2 = 0;
            (void)read_byte_buffered(&c1);
            if (c1 == '\r') (void)read_byte_buffered(&c2);
            eof_seen = true;
        }
        return 0;
    }

    int read_exact(uint8_t* dst, size_t len) noexcept {
        size_t pos = 0u;
        while (pos < len) {
            if (!chunked) {
                if (hdr_pos < hdr_len) {
                    size_t avail = std::min<size_t>(len - pos, hdr_len - hdr_pos);
                    std::memcpy(dst + pos, hdr_buf + hdr_pos, avail);
                    hdr_pos += avail;
                    pos += avail;
                    continue;
                }
                ssize_t got = 0;
                int rc = raw_read_some(dst + pos, len - pos, &got);
                if (rc != 0) return rc;
                if (got <= 0) return -EPIPE;
                pos += static_cast<size_t>(got);
            } else {
                if (eof_seen) return -EPIPE;
                if (chunk_rem == 0u) {
                    int rc = open_next_chunk();
                    if (rc != 0) return rc;
                    if (eof_seen) return -EPIPE;
                }
                size_t want = std::min<size_t>(len - pos, chunk_rem);
                if (hdr_pos < hdr_len) {
                    size_t avail = std::min<size_t>(want, hdr_len - hdr_pos);
                    std::memcpy(dst + pos, hdr_buf + hdr_pos, avail);
                    hdr_pos += avail;
                    pos += avail;
                    chunk_rem -= avail;
                } else {
                    ssize_t got = 0;
                    int rc = raw_read_some(dst + pos, want, &got);
                    if (rc != 0) return rc;
                    if (got <= 0) return -EPIPE;
                    pos += static_cast<size_t>(got);
                    chunk_rem -= static_cast<size_t>(got);
                }
                if (chunk_rem == 0u) {
                    uint8_t cr = 0, lf = 0;
                    int r1 = read_byte_buffered(&cr);
                    if (r1 != 0) return r1;
                    if (cr == '\r') {
                        int r2 = read_byte_buffered(&lf);
                        if (r2 != 0 || lf != '\n') return (r2 != 0) ? r2 : -EBADMSG;
                    } else if (cr != '\n') {
                        return -EBADMSG;
                    }
                }
            }
        }
        return 0;
    }
};

}  // namespace

extern "C" {

uint32_t ds41_kv_stream_v2_busy_mask(void) {
    return stream_staging_pool_v2().current_busy_mask();
}

uint32_t ds41_kv_stream_v2_quarantined_mask(void) {
    return stream_staging_pool_v2().current_quarantined_mask();
}

void ds41_kv_stream_v2_set_zerocopy_sim_for_test(int mode) {
    g_zc_sim_mode_for_test.store(mode, std::memory_order_relaxed);
}

void ds41_kv_stream_v2_set_fail_remap_mask_for_test(uint32_t mask) {
    g_zc_fail_remap_mask_for_test.store(mask, std::memory_order_relaxed);
}

void ds41_kv_stream_v2_reset_quarantine_for_test(void) {
    g_zc_fail_remap_mask_for_test.store(0u, std::memory_order_relaxed);
    stream_staging_pool_v2().reset_quarantine_for_test();
}

int ds41_kv_ro_index_stream_skvb_v2_to_fd(
    DS41KvRoIndex* ro,
    int out_fd,
    const uint8_t* keys_flat,
    uint32_t count,
    uint32_t max_response_bytes,
    uint32_t timeout_ms,
    uint32_t flags,
    DS41KvStreamV2Stats* out_stats) {
    // CRITICAL SINGLE-OWNER FD INVARIANT (#521 KV2):
    // `out_fd` is borrowed for writes/errqueue polling ONLY and is NEVER closed
    // on any success or error path.
    DS41KvStreamV2Stats st{};
    const bool chunked    = (flags & DS41_SKVB_V2_FLAG_HTTP_CHUNKED) != 0u;
    const bool use_crc32c = (flags & DS41_SKVB_V2_FLAG_CRC32C) != 0u;
    const bool want_zc    = (flags & DS41_SKVB_V2_FLAG_ZEROCOPY) != 0u;
    const bool want_qos   = (flags & DS41_SKVB_V2_FLAG_NVME_QOS) != 0u;
    st.crc32c_wire_active = use_crc32c ? 1u : 0u;
    if (out_stats) *out_stats = st;

    if (!ro || out_fd < 0 || (count > 0u && !keys_flat)) {
        return -EINVAL;
    }
    if (count > kMaxStreamBatchKeys) {
        return -E2BIG;
    }
    if (max_response_bytes < kSkvbHeaderBytes) {
        return -ENOSPC;
    }

#if defined(SO_NOSIGPIPE)
    {
        int one = 1;
        (void)::setsockopt(out_fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
    }
#endif

    const uint32_t eff_timeout_ms = (timeout_ms == 0u) ? 10000u : timeout_ms;
    const auto deadline = std::chrono::steady_clock::now() +
                          std::chrono::milliseconds(eff_timeout_ms);

    std::shared_ptr<RoIdxSnapshot> s;
    ScopedPrivateFd ring_dup;
    int direct = 0;
    std::string qos_path;
    {
        std::lock_guard<std::mutex> lk(ro->mu);
        ro->ensure_ring_open_locked();
        s = ro->snap;
        direct = ro->direct_active;
        if (ro->ring_fd >= 0) {
            ring_dup.fd = ::dup(ro->ring_fd);
        }
        if (want_qos && !ro->ring_path.empty()) {
            const char* env_qp = std::getenv("SPARK_V080_NVME_QOS_PATH");
            qos_path = (env_qp && env_qp[0]) ? std::string(env_qp) : (ro->ring_path + ".qos");
        }
    }

    DS41NvmeQosHandle* qos_h = nullptr;
    if (!qos_path.empty()) {
        qos_h = ds41_nvme_qos_open(qos_path.c_str(), DS41_NVME_QOS_TIER1_PEER_STREAM, 2000u);
    }
    struct ScopedQosClose {
        DS41NvmeQosHandle* h = nullptr;
        ~ScopedQosClose() {
            if (h) ds41_nvme_qos_close(h);
        }
    } qos_guard{qos_h};

    UringRwBackend read_uring;
    bool uring_ok = (ring_dup.fd >= 0 && read_uring.init(kStreamV2UringQd) == 0 &&
                     UringRwBackend::kKind != 3);
    struct ScopedUringClose {
        UringRwBackend& ur;
        ~ScopedUringClose() { ur.close(); }
    } uring_guard{read_uring};

    ZeroCopyCompletionTracker zc;
    zc.try_enable(out_fd, want_zc, &st);

    st.requested_keys = count;
    const uint32_t max_items_by_hdr = static_cast<uint32_t>(
        (max_response_bytes - kSkvbHeaderBytes) / kSkvbItemHdrBytes);
    const uint32_t emit_count = std::min<uint32_t>(count, max_items_by_hdr);
    st.emitted_keys = emit_count;
    if (emit_count < count) {
        st.truncated_by_budget = 1u;
        st.missing_blocks += (count - emit_count);
    }

    // Emit 8-byte SKVB header (small stack buffer -> always non-zerocopy)
    uint8_t skvb_hdr[kSkvbHeaderBytes];
    std::memcpy(skvb_hdr, "SKVB", 4u);
    store_u32_le(skvb_hdr + 4u, emit_count);
    {
        int rc = emit_skvb_v2_copy_frame_deadline(
            out_fd, skvb_hdr, kSkvbHeaderBytes, chunked, deadline, &st.wire_bytes_sent);
        if (rc != 0) {
            zc.teardown_safe(deadline);
            if (out_stats) *out_stats = st;
            return rc;
        }
    }

    uint64_t used_budget = kSkvbHeaderBytes;
    uint32_t idx = 0u;
    while (idx < emit_count) {
        // Opportunistically harvest any already-arrived ZC completions, then bound
        // concurrent in-flight zero-copy waves on this stream to <= 1 (ping-pong).
        (void)zc.drain_nonblocking();
        int zc_wrc = zc.wait_until_waves_below(1u, deadline);
        if (zc_wrc != 0) {
            zc.teardown_safe(deadline);
            if (out_stats) *out_stats = st;
            return zc_wrc;
        }

        struct WaveCand {
            const uint8_t* key32 = nullptr;
            const PersistedIdxRecord* rec = nullptr;
            uint32_t chunks_needed = 0u;
            uint8_t* slot_ptr = nullptr;
            uint32_t slot_mask = 0u;
            bool     read_ok = false;
        };

        std::vector<WaveCand> wave;
        wave.reserve(kStreamV2WaveBlocks);
        uint32_t max_chunks_needed = 1u;
        uint32_t hit_cands = 0u;

        while (idx + wave.size() < emit_count && wave.size() < kStreamV2WaveBlocks) {
            const uint32_t cur_i = idx + static_cast<uint32_t>(wave.size());
            const uint8_t* key32 = keys_flat + static_cast<size_t>(cur_i) * DS41_KV_KEY_BYTES;
            const uint64_t reserved_tail =
                static_cast<uint64_t>(emit_count - 1u - cur_i) * kSkvbItemHdrBytes;
            const PersistedIdxRecord* rec =
                (s && s->num_entries > 0u && ring_dup.fd >= 0) ? s->find_key(key32) : nullptr;

            WaveCand wc{};
            wc.key32 = key32;
            if (rec != nullptr &&
                rec->payload_bytes > 0u &&
                rec->aligned_bytes >= rec->payload_bytes &&
                rec->aligned_bytes <= kStreamV2SlabBytes &&
                (rec->offset % s->block_align) == 0u &&
                (rec->aligned_bytes % s->block_align) == 0u &&
                rec->offset + rec->aligned_bytes <= s->capacity_bytes) {
                const uint64_t needed_budget =
                    kSkvbItemHdrBytes + static_cast<uint64_t>(rec->payload_bytes);
                if (used_budget + needed_budget + reserved_tail <= max_response_bytes) {
                    uint32_t ch = static_cast<uint32_t>(
                        (rec->aligned_bytes + kStreamV2ChunkBytes - 1u) / kStreamV2ChunkBytes);
                    // Group uniform-chunk blocks in the same wave; split oversized SWA blocks solo
                    if (!wave.empty() && ch > 1u) {
                        break;
                    }
                    wc.rec = rec;
                    wc.chunks_needed = ch;
                    max_chunks_needed = std::max<uint32_t>(max_chunks_needed, ch);
                    used_budget += needed_budget;
                    hit_cands++;
                    wave.push_back(wc);
                    if (ch > 1u) break;
                    continue;
                } else {
                    st.truncated_by_budget = 1u;
                }
            }
            used_budget += kSkvbItemHdrBytes;
            wave.push_back(wc);
        }

        uint32_t wave_mask = 0u;
        if (hit_cands > 0u) {
            uint8_t* ptrs[kStreamV2WaveBlocks]{};
            uint32_t masks[kStreamV2WaveBlocks]{};
            uint32_t got_slots = 0u;
            int arc = 0;
            if (!zc.pending.empty()) {
                // CRITICAL NEW-2 INVARIANT (#546): NEVER block on `GlobalStreamStagingPoolV2::cv`
                // while holding un-drained zero-copy slots in `zc.pending`! Under 3-stripe x 8-slot
                // slab saturation (`24/24` slots busy), probe non-blockingly first and drain our own
                // outstanding ZC wave (`wait_until_waves_below(0u)`) BEFORE blocking on `cv`!
                arc = stream_staging_pool_v2().acquire_slots(
                    max_chunks_needed,
                    hit_cands,
                    deadline,
                    ptrs,
                    masks,
                    &got_slots,
                    &wave_mask,
                    /*nonblocking_only=*/true);
                if (arc == -EAGAIN) {
                    int drain_rc = zc.wait_until_waves_below(0u, deadline);
                    if (drain_rc != 0) {
                        zc.teardown_safe(deadline);
                        if (out_stats) *out_stats = st;
                        return drain_rc;
                    }
                    arc = stream_staging_pool_v2().acquire_slots(
                        max_chunks_needed,
                        hit_cands,
                        deadline,
                        ptrs,
                        masks,
                        &got_slots,
                        &wave_mask,
                        /*nonblocking_only=*/false);
                }
            } else {
                arc = stream_staging_pool_v2().acquire_slots(
                    max_chunks_needed,
                    hit_cands,
                    deadline,
                    ptrs,
                    masks,
                    &got_slots,
                    &wave_mask,
                    /*nonblocking_only=*/false);
            }
            if (arc != 0) {
                zc.teardown_safe(deadline);
                if (out_stats) *out_stats = st;
                return arc;
            }
            // If fewer slots were immediately free than hit_cands, trim wave cleanly to fit!
            if (got_slots < hit_cands) {
                uint32_t assigned = 0u;
                size_t trim_len = 0u;
                uint64_t refund_budget = 0ULL;
                for (size_t wi = 0; wi < wave.size(); ++wi) {
                    if (wave[wi].rec != nullptr) {
                        if (assigned < got_slots) {
                            wave[wi].slot_ptr = ptrs[assigned];
                            wave[wi].slot_mask = masks[assigned];
                            assigned++;
                            trim_len = wi + 1u;
                        } else {
                            // Refund budget for deferred tail items
                            for (size_t rj = wi; rj < wave.size(); ++rj) {
                                refund_budget += (wave[rj].rec != nullptr)
                                                     ? (kSkvbItemHdrBytes + wave[rj].rec->payload_bytes)
                                                     : kSkvbItemHdrBytes;
                            }
                            wave.resize(trim_len);
                            break;
                        }
                    } else {
                        trim_len = wi + 1u;
                    }
                }
                used_budget -= refund_budget;
                hit_cands = got_slots;
            } else {
                uint32_t assigned = 0u;
                for (auto& wc : wave) {
                    if (wc.rec != nullptr) {
                        wc.slot_ptr = ptrs[assigned];
                        wc.slot_mask = masks[assigned];
                        assigned++;
                    }
                }
            }

            // Submit batched `io_uring` QD8 read wave (with automatic synchronous `pread` fallback!)
            std::vector<RwOpState> read_ops;
            read_ops.reserve(hit_cands);
            for (const auto& wc : wave) {
                if (wc.rec != nullptr && wc.slot_ptr != nullptr) {
                    read_ops.push_back(
                        RwOpState{wc.rec->offset, wc.slot_ptr, wc.rec->aligned_bytes, 0u});
                }
            }
            int qos_stream_rc = 1;
            if (!qos_path.empty()) {
                if (qos_h == nullptr) {
                    qos_stream_rc = -ENOLCK;
                } else {
                    const uint32_t req_ops = static_cast<uint32_t>(read_ops.size());
                    qos_stream_rc = ds41_nvme_qos_enter(qos_h, req_ops);
                    uint32_t waited_us = 0u;
                    while (qos_stream_rc == -EBUSY &&
                           waited_us < 5000u &&
                           std::chrono::steady_clock::now() < deadline) {
                        std::this_thread::sleep_for(std::chrono::microseconds(200));
                        waited_us += 200u;
                        qos_stream_rc = ds41_nvme_qos_enter(qos_h, req_ops);
                    }
                }
            }
            // #566 #9 Fix: Only submit NVMe read I/O when QoS is disabled OR admission succeeded (`> 0`);
            // on persistent `-EBUSY`/`-ENOLCK`, leave `wc.read_ok = false` so framing emits clean 41B misses!
            if (qos_path.empty() || qos_stream_rc > 0) {
                bool did_uring = false;
                int rrc = -ENOSYS;
                if (uring_ok && read_ops.size() > 1u) {
                    uint64_t rb = 0;
                    rrc = read_uring.run_ops(
                        ring_dup.fd, read_ops, kStreamV2UringQd, /*is_write=*/false, &rb);
                    if (rrc == 0) {
                        did_uring = true;
                        st.uring_waves++;
                    } else {
                        if (read_uring.aborted_inflight()) {
                            read_uring.close();
                            uring_ok = false;
                        }
                    }
                }
                if (!did_uring) {
                    st.sync_pread_fallbacks++;
                    rrc = 0;
                    for (auto& wc : wave) {
                        if (wc.rec != nullptr && wc.slot_ptr != nullptr) {
                            int prc = pread_exact_eintr(
                                ring_dup.fd, wc.slot_ptr, wc.rec->aligned_bytes, wc.rec->offset);
                            wc.read_ok = (prc == 0);
                        }
                    }
                } else {
                    for (auto& wc : wave) {
                        if (wc.rec != nullptr && wc.slot_ptr != nullptr) {
                            wc.read_ok = true;
                        }
                    }
                }
                if (!qos_path.empty() && qos_stream_rc > 0) {
                    ds41_nvme_qos_exit(qos_h, static_cast<uint32_t>(read_ops.size()));
                }
            }

#if defined(__linux__)
            if (!direct) {
                for (const auto& wc : wave) {
                    if (wc.rec != nullptr && wc.read_ok) {
                        (void)::posix_fadvise(
                            ring_dup.fd,
                            static_cast<off_t>(wc.rec->offset),
                            static_cast<off_t>(wc.rec->aligned_bytes),
                            POSIX_FADV_DONTNEED);
                    }
                }
            }
#else
            (void)direct;
#endif
        }

        // Verify hardware `__crc32cd` Castagnoli CRC32C BEFORE publishing any item in this wave.
        // CRITICAL P0-10 INVARIANT: Stack-backed framing (`chunk_hdr`, `item_hdrs`, `kCrLf`) is
        // ALWAYS sent via normal kernel-copy `sendmsg_copy_deadline` (NEVER `MSG_ZEROCOPY`),
        // while `MSG_ZEROCOPY` is used STRICTLY for leased `GlobalStreamStagingPoolV2` payload
        // pages (`wc.slot_ptr`), retained until `SO_EE_ORIGIN_ZEROCOPY` acknowledges every seq!
        uint8_t item_hdrs[kStreamV2WaveBlocks][kSkvbItemHdrBytes]{};
        uint8_t* item_payload_ptrs[kStreamV2WaveBlocks]{};
        uint32_t item_payload_lens[kStreamV2WaveBlocks]{};
        size_t total_wave_bytes = 0u;
        bool wave_has_payload = false;

        for (size_t wi = 0; wi < wave.size(); ++wi) {
            auto& wc = wave[wi];
            uint8_t* hdr = item_hdrs[wi];
            std::memset(hdr, 0, kSkvbItemHdrBytes);
            std::memcpy(hdr, wc.key32, DS41_KV_KEY_BYTES);
            total_wave_bytes += kSkvbItemHdrBytes;

            if (wc.rec != nullptr && wc.read_ok &&
                crc32c_compute(wc.slot_ptr, wc.rec->payload_bytes) == wc.rec->crc32c) {
                const uint32_t wire_crc = use_crc32c
                                              ? wc.rec->crc32c
                                              : ieee_crc32_compute(wc.slot_ptr, wc.rec->payload_bytes);
                hdr[32] = 1u;
                store_u32_le(hdr + 33u, wire_crc);
                store_u32_le(hdr + 37u, wc.rec->payload_bytes);
                item_payload_ptrs[wi] = wc.slot_ptr;
                item_payload_lens[wi] = wc.rec->payload_bytes;
                total_wave_bytes += wc.rec->payload_bytes;
                wave_has_payload = true;
                st.found_blocks++;
                st.payload_bytes_sent += wc.rec->payload_bytes;
            } else {
                if (wc.rec != nullptr) {
                    if (wc.read_ok) st.crc_failures++;
                    // Refund the unused payload budget when downgraded to a 41B miss record
                    used_budget -= wc.rec->payload_bytes;
                }
                st.missing_blocks++;
            }
        }

        std::vector<uint32_t> wave_zc_seqs;
        int wrc = 0;
        if (!zc.enabled || !wave_has_payload) {
            // Non-zerocopy wave: coalesce entire wave (chunk_hdr + item_hdrs + payloads + CRLF)
            // into one normal kernel-copy sendmsg!
            std::vector<struct iovec> copy_iovs;
            copy_iovs.reserve(wave.size() * 2u + 2u);
            char chunk_hdr[24];
            static const char kCrLf[2] = {'\r', '\n'};
            if (chunked) {
                int hdr_len = std::snprintf(chunk_hdr, sizeof(chunk_hdr), "%zx\r\n", total_wave_bytes);
                if (hdr_len <= 0 || static_cast<size_t>(hdr_len) >= sizeof(chunk_hdr)) {
                    wrc = -EINVAL;
                } else {
                    copy_iovs.push_back(iovec{chunk_hdr, static_cast<size_t>(hdr_len)});
                }
            }
            if (wrc == 0) {
                for (size_t wi = 0; wi < wave.size(); ++wi) {
                    copy_iovs.push_back(iovec{item_hdrs[wi], kSkvbItemHdrBytes});
                    if (item_payload_lens[wi] > 0u) {
                        copy_iovs.push_back(iovec{item_payload_ptrs[wi], item_payload_lens[wi]});
                    }
                }
                if (chunked) {
                    copy_iovs.push_back(iovec{const_cast<char*>(kCrLf), 2u});
                }
                wrc = sendmsg_copy_deadline(
                    out_fd,
                    copy_iovs.data(),
                    static_cast<int>(copy_iovs.size()),
                    /*more_follows=*/false,
                    deadline,
                    &st.wire_bytes_sent);
            }
        } else {
            // Zero-copy wave (#538 P0-10):
            // 1. Copy-send chunk header + coalesced 41B item headers (MSG_MORE, NO MSG_ZEROCOPY)
            // 2. MSG_ZEROCOPY send ONLY leased `GlobalStreamStagingPoolV2` payload buffers
            // 3. Copy-send any trailing miss headers + "\r\n" chunk delimiter (NO MSG_ZEROCOPY)
            wave_zc_seqs.reserve(wave.size());
            char chunk_hdr[24];
            int chunk_hdr_len = 0;
            if (chunked) {
                chunk_hdr_len = std::snprintf(chunk_hdr, sizeof(chunk_hdr), "%zx\r\n", total_wave_bytes);
                if (chunk_hdr_len <= 0 || static_cast<size_t>(chunk_hdr_len) >= sizeof(chunk_hdr)) {
                    wrc = -EINVAL;
                }
            }
            std::vector<struct iovec> pending_hdr_iovs;
            pending_hdr_iovs.reserve(kStreamV2WaveBlocks + 2u);
            if (wrc == 0 && chunked) {
                pending_hdr_iovs.push_back(iovec{chunk_hdr, static_cast<size_t>(chunk_hdr_len)});
            }

            for (size_t wi = 0; wi < wave.size() && wrc == 0; ++wi) {
                pending_hdr_iovs.push_back(iovec{item_hdrs[wi], kSkvbItemHdrBytes});
                if (item_payload_lens[wi] > 0u) {
                    wrc = sendmsg_copy_deadline(
                        out_fd,
                        pending_hdr_iovs.data(),
                        static_cast<int>(pending_hdr_iovs.size()),
                        /*more_follows=*/true,
                        deadline,
                        &st.wire_bytes_sent);
                    pending_hdr_iovs.clear();
                    if (wrc != 0) break;

                    const bool has_more_in_wave = chunked || (wi + 1u < wave.size());
                    wrc = sendmsg_zerocopy_slab_payload_deadline(
                        out_fd,
                        item_payload_ptrs[wi],
                        item_payload_lens[wi],
                        /*try_zerocopy=*/true,
                        zc.sim_mode,
                        /*more_follows=*/has_more_in_wave,
                        deadline,
                        &st.wire_bytes_sent,
                        &wave_zc_seqs,
                        &st.zc_copy_fallbacks);
                }
            }
            static const char kCrLf[2] = {'\r', '\n'};
            if (wrc == 0 && chunked) {
                pending_hdr_iovs.push_back(iovec{const_cast<char*>(kCrLf), 2u});
            }
            if (wrc == 0 && !pending_hdr_iovs.empty()) {
                wrc = sendmsg_copy_deadline(
                    out_fd,
                    pending_hdr_iovs.data(),
                    static_cast<int>(pending_hdr_iovs.size()),
                    /*more_follows=*/false,
                    deadline,
                    &st.wire_bytes_sent);
            }
        }

        st.zc_sends += static_cast<uint32_t>(wave_zc_seqs.size());
        if (wave_mask != 0u) {
            zc.record_wave_zc_seqs(wave_mask, std::move(wave_zc_seqs));
        }
        if (wrc != 0) {
            zc.teardown_safe(deadline);
            if (out_stats) *out_stats = st;
            return wrc;
        }
        (void)zc.drain_nonblocking();
        idx += static_cast<uint32_t>(wave.size());
    }

    if (chunked) {
        static const char kEndChunk[5] = {'0', '\r', '\n', '\r', '\n'};
        struct iovec end_iov{const_cast<char*>(kEndChunk), sizeof(kEndChunk)};
        int wrc = sendmsg_copy_deadline(
            out_fd, &end_iov, 1, /*more_follows=*/false, deadline, &st.wire_bytes_sent);
        if (wrc != 0) {
            zc.teardown_safe(deadline);
            if (out_stats) *out_stats = st;
            return wrc;
        }
    }

    int td_rc = zc.teardown_safe(deadline);
    if (out_stats) *out_stats = st;
    return td_rc;
}

int ds41_kv_recv_skvb_from_fd(
    int sock_fd,
    DS41KvRecvItem* items,
    uint32_t max_items,
    uint32_t use_crc32c,
    uint32_t http_chunked,
    uint32_t max_response_bytes,
    uint32_t timeout_ms,
    uint32_t* out_emitted_items,
    uint32_t* out_crc_errors) {
    // Borrows `sock_fd` for reads ONLY; NEVER closes `sock_fd`!
    if (out_emitted_items) *out_emitted_items = 0u;
    if (out_crc_errors) *out_crc_errors = 0u;
    if (sock_fd < 0 || (max_items > 0u && !items) || max_response_bytes < kSkvbHeaderBytes) {
        return -EINVAL;
    }

    const uint32_t eff_timeout_ms = (timeout_ms == 0u) ? 10000u : timeout_ms;
    ChunkedFdReader rdr{};
    rdr.fd = sock_fd;
    rdr.chunked = (http_chunked != 0u);
    rdr.max_bytes = max_response_bytes;
    rdr.deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(eff_timeout_ms);

    uint8_t hdr[kSkvbHeaderBytes];
    int rc = rdr.read_exact(hdr, sizeof(hdr));
    if (rc != 0) return rc;
    if (std::memcmp(hdr, "SKVB", 4u) != 0) return -EBADMSG;
    uint32_t count = static_cast<uint32_t>(hdr[4]) |
                     (static_cast<uint32_t>(hdr[5]) << 8) |
                     (static_cast<uint32_t>(hdr[6]) << 16) |
                     (static_cast<uint32_t>(hdr[7]) << 24);
    if (count > kMaxStreamBatchKeys || count > max_items) {
        return -E2BIG;
    }
    if (out_emitted_items) *out_emitted_items = count;

    uint32_t crc_errs = 0u;
    uint8_t drain_buf[16384];
    for (uint32_t i = 0; i < count; ++i) {
        uint8_t ihdr[kSkvbItemHdrBytes];
        rc = rdr.read_exact(ihdr, sizeof(ihdr));
        if (rc != 0) return rc;
        const uint8_t found = ihdr[32];
        const uint32_t exp_crc = static_cast<uint32_t>(ihdr[33]) |
                                 (static_cast<uint32_t>(ihdr[34]) << 8) |
                                 (static_cast<uint32_t>(ihdr[35]) << 16) |
                                 (static_cast<uint32_t>(ihdr[36]) << 24);
        const uint32_t plen = static_cast<uint32_t>(ihdr[37]) |
                              (static_cast<uint32_t>(ihdr[38]) << 8) |
                              (static_cast<uint32_t>(ihdr[39]) << 16) |
                              (static_cast<uint32_t>(ihdr[40]) << 24);

        // Match item slot by exact 32-byte key (falling back to index i if key table wasn't prefilled)
        DS41KvRecvItem* target = nullptr;
        if (std::memcmp(items[i].key, ihdr, DS41_KV_KEY_BYTES) == 0) {
            target = &items[i];
        } else {
            for (uint32_t j = 0; j < max_items; ++j) {
                if (std::memcmp(items[j].key, ihdr, DS41_KV_KEY_BYTES) == 0) {
                    target = &items[j];
                    break;
                }
            }
        }

        if (!found || plen == 0u) {
            if (plen > 0u) {
                size_t rem = plen;
                while (rem > 0u) {
                    size_t step = std::min<size_t>(rem, sizeof(drain_buf));
                    rc = rdr.read_exact(drain_buf, step);
                    if (rc != 0) return rc;
                    rem -= step;
                }
            }
            if (target) {
                target->found = 0u;
                target->verified = 0u;
                target->actual_len = 0u;
            }
            continue;
        }

        if (!target || target->dst_ptr == 0ULL || plen > target->dst_cap) {
            size_t rem = plen;
            while (rem > 0u) {
                size_t step = std::min<size_t>(rem, sizeof(drain_buf));
                rc = rdr.read_exact(drain_buf, step);
                if (rc != 0) return rc;
                rem -= step;
            }
            if (target) {
                target->found = 1u;
                target->verified = 0u;
                target->crc_error = 1u;
            }
            crc_errs++;
            continue;
        }

        auto* dst = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(target->dst_ptr));
        rc = rdr.read_exact(dst, plen);
        if (rc != 0) return rc;

        // Unconditional CRC verification BEFORE marking verified=1 (P0-6 + #521 KV2 __crc32cd)!
        const uint32_t got_crc = (use_crc32c != 0u)
                                     ? crc32c_compute(dst, plen)
                                     : ieee_crc32_compute(dst, plen);
        target->found = 1u;
        target->actual_len = plen;
        if (got_crc == exp_crc) {
            target->verified = 1u;
            target->crc_error = 0u;
        } else {
            std::memset(dst, 0, plen);
            target->verified = 0u;
            target->crc_error = 1u;
            crc_errs++;
        }
    }

    // Drain final 0-length chunk trailer if HTTP chunked so keep-alive socket stays clean!
    if (rdr.chunked && !rdr.eof_seen) {
        rc = rdr.open_next_chunk();
        if (rc != 0) return rc;
    }

    if (out_crc_errors) *out_crc_errors = crc_errs;
    return 0;
}

}  // extern "C"
