// SPDX-License-Identifier: Apache-2.0
// Production io_uring + O_DIRECT + CUDA-registered GB10 UMA zero-copy expert & Engram reader.
//
// Features:
//   - Auto-detects liburing (`-DDS41_HAVE_LIBURING=1`) OR falls back seamlessly to raw Linux
//     `io_uring_setup` / `io_uring_enter` syscalls (`<linux/io_uring.h>`) with strict ARM64
//     acquire/release ring barriers — ZERO apt/liburing dependency!
//   - CUDA-registered 64 KiB-aligned GB10 UMA buffers (`posix_memalign` + `cudaHostRegister`
//     loaded via dlopen/libcudart) so O_DIRECT NVMe DMA lands directly in GPU-accessible memory.
//   - Sliding-window QD=4..16 batch expert reader (`target >= 9.5-10.0 GiB/s` on Spark Gen5 NVMe).
//   - Layer-(L+1) double-buffered sequential streaming ring (`buf[L & 1]`) driven by a Grace
//     Cortex-X925 big-core pinned worker thread (`CPUSET="5-9,15-19"`).
//   - Batched Engram lookup supporting `preadv2(RWF_NOWAIT)` fast path + `io_uring` batch fallback.

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "uring_expert_io.h"
#include "ds41epk2_format.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <dlfcn.h>
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <unistd.h>

#if defined(__linux__)
#include <sys/syscall.h>
#if defined(DS41_HAVE_LIBURING) && DS41_HAVE_LIBURING
#include <liburing.h>
#else
#include <linux/io_uring.h>
#endif
#ifndef RWF_NOWAIT
#define RWF_NOWAIT 0x00000008
#endif
#endif  // __linux__

namespace {

constexpr size_t kPageBytes = 4096;
constexpr size_t kUmaAlignBytes = 65536;  // 64 KiB: satisfies 4 KiB O_DIRECT + ARM64/GPU page boundaries

inline size_t align_up_sz(size_t v, size_t a) {
    return (v + a - 1) & ~(a - 1);
}

inline uint64_t align_down_u64(uint64_t v, uint64_t a) {
    return v & ~(a - 1);
}

inline uint64_t align_up_u64(uint64_t v, uint64_t a) {
    return (v + a - 1) & ~(a - 1);
}

inline double elapsed_us_since(std::chrono::steady_clock::time_point t0) {
    auto dt = std::chrono::steady_clock::now() - t0;
    return std::chrono::duration<double, std::micro>(dt).count();
}

// ---------------------------------------------------------------------------
// Dynamic CUDA Runtime Loader (avoids hard libcudart link on CPU-only hosts)
// ---------------------------------------------------------------------------

struct CudaRuntimeApi {
    using FnHostRegister = int (*)(void*, size_t, unsigned int);
    using FnHostUnregister = int (*)(void*);
    using FnHostGetDevicePointer = int (*)(void**, void*, unsigned int);

    void* handle = nullptr;
    FnHostRegister host_register = nullptr;
    FnHostUnregister host_unregister = nullptr;
    FnHostGetDevicePointer host_get_dev_ptr = nullptr;
    bool loaded = false;

    static CudaRuntimeApi& get() {
        static CudaRuntimeApi inst;
        return inst;
    }

private:
    CudaRuntimeApi() {
        // First check already-loaded symbols (e.g. when linked into PyTorch or nvcc binary)
        host_register = reinterpret_cast<FnHostRegister>(dlsym(RTLD_DEFAULT, "cudaHostRegister"));
        host_unregister = reinterpret_cast<FnHostUnregister>(dlsym(RTLD_DEFAULT, "cudaHostUnregister"));
        host_get_dev_ptr = reinterpret_cast<FnHostGetDevicePointer>(dlsym(RTLD_DEFAULT, "cudaHostGetDevicePointer"));
        if (host_register && host_unregister && host_get_dev_ptr) {
            loaded = true;
            return;
        }
        const char* candidates[] = {
            "libcudart.so",
            "libcudart.so.13",
            "libcudart.so.12",
            "/usr/local/cuda/lib64/libcudart.so",
            "/usr/local/cuda-13.0/lib64/libcudart.so",
        };
        for (const char* libname : candidates) {
            void* h = dlopen(libname, RTLD_LAZY | RTLD_LOCAL);
            if (!h) continue;
            auto r1 = reinterpret_cast<FnHostRegister>(dlsym(h, "cudaHostRegister"));
            auto r2 = reinterpret_cast<FnHostUnregister>(dlsym(h, "cudaHostUnregister"));
            auto r3 = reinterpret_cast<FnHostGetDevicePointer>(dlsym(h, "cudaHostGetDevicePointer"));
            if (r1 && r2 && r3) {
                handle = h;
                host_register = r1;
                host_unregister = r2;
                host_get_dev_ptr = r3;
                loaded = true;
                return;
            }
            dlclose(h);
        }
    }
};

constexpr unsigned int kCudaHostRegisterPortable = 0x01u;
constexpr unsigned int kCudaHostRegisterMapped   = 0x02u;

// ---------------------------------------------------------------------------
// Linux io_uring Wrapper (liburing OR zero-dependency raw kernel syscalls)
// ---------------------------------------------------------------------------

#if defined(__linux__)

struct ReadReqState {
    uint64_t offset;
    uint8_t* dst;
    uint32_t remaining;
    uint32_t done;
};

#if defined(DS41_HAVE_LIBURING) && DS41_HAVE_LIBURING

class UringBackend {
public:
    ~UringBackend() { close(); }

    int init(uint32_t queue_depth) {
        uint32_t entries = 1;
        while (entries < std::max<uint32_t>(queue_depth * 2u, 8u)) entries <<= 1;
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
    }

    int run_reads(int fd, std::vector<ReadReqState>& reqs, uint32_t max_qd, uint64_t* total_bytes_out) {
        const size_t total = reqs.size();
        if (total == 0) {
            if (total_bytes_out) *total_bytes_out = 0;
            return 0;
        }
        size_t next_idx = 0;
        uint32_t in_flight = 0;
        uint64_t bytes_done = 0;
        int first_err = 0;

        auto enqueue_one = [&](size_t idx) -> bool {
            struct io_uring_sqe* sqe = io_uring_get_sqe(&ring_);
            if (!sqe) return false;
            auto& r = reqs[idx];
            io_uring_prep_read(sqe, fd, r.dst, r.remaining, r.offset);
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
                    auto& r = reqs[idx];
                    r.dst += res;
                    r.offset += static_cast<uint64_t>(res);
                    r.remaining -= static_cast<uint32_t>(res);
                    r.done += static_cast<uint32_t>(res);
                    bytes_done += static_cast<uint64_t>(res);
                    if (r.remaining > 0) {
                        retries.push_back(idx);
                    }
                }
            }
            io_uring_cq_advance(&ring_, count);

            if (first_err == 0) {
                for (size_t idx : retries) {
                    if (!enqueue_one(idx)) {
                        int s = io_uring_submit(&ring_);
                        if (s < 0 && s != -EINTR) return s;
                        enqueue_one(idx);
                    }
                }
                while (next_idx < total && in_flight < max_qd) {
                    if (!enqueue_one(next_idx)) break;
                    next_idx++;
                }
            }
        }
        if (total_bytes_out) *total_bytes_out = bytes_done;
        return first_err;
    }

private:
    struct io_uring ring_{};
    bool initialized_ = false;
};

#else  // Raw Linux io_uring syscalls with explicit ARM64 acquire/release barriers

class UringBackend {
public:
    ~UringBackend() { close(); }

    int init(uint32_t queue_depth) {
        uint32_t entries = 1;
        while (entries < std::max<uint32_t>(queue_depth * 2u, 8u)) entries <<= 1;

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
        if (sqes_) {
            munmap(sqes_, sqes_sz_);
            sqes_ = nullptr;
        }
        if (cq_ptr_ && !single_mmap_) {
            munmap(cq_ptr_, cring_sz_);
        }
        cq_ptr_ = nullptr;
        if (sq_ptr_) {
            munmap(sq_ptr_, sring_sz_);
            sq_ptr_ = nullptr;
        }
        if (ring_fd_ >= 0) {
            ::close(ring_fd_);
            ring_fd_ = -1;
        }
    }

    int run_reads(int fd, std::vector<ReadReqState>& reqs, uint32_t max_qd, uint64_t* total_bytes_out) {
        const size_t total = reqs.size();
        if (total == 0) {
            if (total_bytes_out) *total_bytes_out = 0;
            return 0;
        }
        size_t next_idx = 0;
        uint32_t in_flight = 0;
        uint32_t unsubmitted = 0;
        uint64_t bytes_done = 0;
        int first_err = 0;

        auto stage_sqe = [&](size_t idx) -> bool {
            uint32_t head = __atomic_load_n(sq_head_, __ATOMIC_ACQUIRE);
            if (sq_tail_cached_ - head >= sq_entries_) return false;
            uint32_t slot = sq_tail_cached_ & sq_mask_;
            struct io_uring_sqe* sqe = &sqes_[slot];
            std::memset(sqe, 0, sizeof(*sqe));
            const auto& r = reqs[idx];
            sqe->opcode = IORING_OP_READ;
            sqe->fd = fd;
            sqe->off = r.offset;
            sqe->addr = reinterpret_cast<uint64_t>(r.dst);
            sqe->len = r.remaining;
            sqe->user_data = static_cast<uint64_t>(idx);
            sq_array_[slot] = slot;
            sq_tail_cached_++;
            unsubmitted++;
            in_flight++;
            return true;
        };

        auto flush_and_wait = [&](uint32_t min_complete) -> int {
            if (unsubmitted > 0) {
                __atomic_store_n(sq_tail_, sq_tail_cached_, __ATOMIC_RELEASE);
            }
            uint32_t flags = (min_complete > 0) ? IORING_ENTER_GETEVENTS : 0u;
            int rc;
            do {
                rc = static_cast<int>(
                    syscall(__NR_io_uring_enter, ring_fd_, unsubmitted, min_complete, flags, nullptr, 0));
            } while (rc < 0 && errno == EINTR);
            if (rc < 0) return -errno;
            if (static_cast<uint32_t>(rc) >= unsubmitted) {
                unsubmitted = 0;
            } else {
                unsubmitted -= static_cast<uint32_t>(rc);
            }
            return 0;
        };

        while (next_idx < total && in_flight < max_qd) {
            if (!stage_sqe(next_idx)) break;
            next_idx++;
        }

        std::vector<size_t> retries;
        while (in_flight > 0) {
            // Drain any already-completed CQEs first; only wait if none ready or we have new SQEs to push.
            uint32_t c_head = *cq_head_;
            uint32_t c_tail = __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE);
            if (c_head == c_tail || unsubmitted > 0) {
                uint32_t need = (c_head == c_tail) ? 1u : 0u;
                int rc = flush_and_wait(need);
                if (rc < 0) return rc;
                c_tail = __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE);
            }

            retries.clear();
            while (c_head != c_tail) {
                const struct io_uring_cqe& cqe = cqes_[c_head & cq_mask_];
                size_t idx = static_cast<size_t>(cqe.user_data);
                int32_t res = cqe.res;
                c_head++;
                in_flight--;

                if (res < 0) {
                    if (first_err == 0) first_err = res;
                } else if (res == 0) {
                    if (first_err == 0) first_err = -EIO;
                } else {
                    auto& r = reqs[idx];
                    r.dst += res;
                    r.offset += static_cast<uint64_t>(res);
                    r.remaining -= static_cast<uint32_t>(res);
                    r.done += static_cast<uint32_t>(res);
                    bytes_done += static_cast<uint64_t>(res);
                    if (r.remaining > 0) {
                        retries.push_back(idx);
                    }
                }
            }
            __atomic_store_n(cq_head_, c_head, __ATOMIC_RELEASE);

            if (first_err == 0) {
                for (size_t idx : retries) {
                    while (!stage_sqe(idx)) {
                        int rc = flush_and_wait(0);
                        if (rc < 0) return rc;
                    }
                }
                while (next_idx < total && in_flight < max_qd) {
                    if (!stage_sqe(next_idx)) break;
                    next_idx++;
                }
            }
        }

        if (total_bytes_out) *total_bytes_out = bytes_done;
        return first_err;
    }

private:
    int ring_fd_ = -1;
    void* sq_ptr_ = nullptr;
    void* cq_ptr_ = nullptr;
    struct io_uring_sqe* sqes_ = nullptr;
    size_t sring_sz_ = 0;
    size_t cring_sz_ = 0;
    size_t sqes_sz_ = 0;
    bool single_mmap_ = false;

    uint32_t* sq_head_ = nullptr;
    uint32_t* sq_tail_ = nullptr;
    uint32_t  sq_mask_ = 0;
    uint32_t  sq_entries_ = 0;
    uint32_t* sq_array_ = nullptr;
    uint32_t  sq_tail_cached_ = 0;

    uint32_t* cq_head_ = nullptr;
    uint32_t* cq_tail_ = nullptr;
    uint32_t  cq_mask_ = 0;
    struct io_uring_cqe* cqes_ = nullptr;
};

#endif  // DS41_HAVE_LIBURING

#else  // Non-Linux fallback (allows CPU-only compilation/tests on macOS)

struct ReadReqState {
    uint64_t offset;
    uint8_t* dst;
    uint32_t remaining;
    uint32_t done;
};

class UringBackend {
public:
    int init(uint32_t) { return 0; }
    void close() {}
    int run_reads(int fd, std::vector<ReadReqState>& reqs, uint32_t, uint64_t* total_bytes_out) {
        uint64_t bytes_done = 0;
        for (auto& r : reqs) {
            while (r.remaining > 0) {
                ssize_t n = ::pread(fd, r.dst, r.remaining, static_cast<off_t>(r.offset));
                if (n < 0) {
                    if (errno == EINTR) continue;
                    return -errno;
                }
                if (n == 0) return -EIO;
                r.dst += n;
                r.offset += static_cast<uint64_t>(n);
                r.remaining -= static_cast<uint32_t>(n);
                r.done += static_cast<uint32_t>(n);
                bytes_done += static_cast<uint64_t>(n);
            }
        }
        if (total_bytes_out) *total_bytes_out = bytes_done;
        return 0;
    }
};

#endif  // __linux__

}  // namespace

// ---------------------------------------------------------------------------
// Concrete Handle Structs
// ---------------------------------------------------------------------------

struct DS41UringReader {
    int fd = -1;
    int direct = 0;
    uint32_t qd = 4;
    UringBackend backend;
};

struct DS41LayerStreamRing {
    enum class JobKind { NONE, EXTENT, RECORDS };

    struct SlotState {
        DS41UmaBuffer buf{};
        std::mutex mu;
        std::condition_variable cv;
        bool busy = false;
        JobKind kind = JobKind::NONE;
        uint64_t extent_offset = 0;
        size_t extent_bytes = 0;
        uint32_t chunk_bytes = DS41EPK2_RECORD_BYTES;
        std::vector<uint64_t> rec_offsets;
        uint32_t rec_bytes = DS41EPK2_RECORD_BYTES;
        DS41IoStats last_stats{};
    };

    int fd = -1;
    int direct = 1;
    uint32_t qd = 4;
    std::string cpuset;
    SlotState slots[2];
    UringBackend backend;

    std::mutex q_mu;
    std::condition_variable q_cv;
    std::vector<int> pending_slots;
    bool stop = false;
    std::thread worker;

    void worker_loop() {
        if (!cpuset.empty()) {
            ds41_pin_thread_cpuset(cpuset.c_str());
        }
        while (true) {
            int slot_idx = -1;
            {
                std::unique_lock<std::mutex> lk(q_mu);
                q_cv.wait(lk, [&] { return stop || !pending_slots.empty(); });
                if (stop && pending_slots.empty()) break;
                slot_idx = pending_slots.front();
                pending_slots.erase(pending_slots.begin());
            }

            SlotState& s = slots[slot_idx];
            auto t0 = std::chrono::steady_clock::now();
            std::vector<ReadReqState> reqs;

            if (s.kind == JobKind::EXTENT) {
                uint32_t csz = (s.chunk_bytes > 0) ? s.chunk_bytes : DS41EPK2_RECORD_BYTES;
                size_t rem = s.extent_bytes;
                uint64_t foff = s.extent_offset;
                uint8_t* dst = static_cast<uint8_t*>(s.buf.host_ptr);
                reqs.reserve((rem + csz - 1) / csz);
                while (rem > 0) {
                    uint32_t take = static_cast<uint32_t>(std::min<size_t>(rem, csz));
                    reqs.push_back(ReadReqState{foff, dst, take, 0});
                    foff += take;
                    dst += take;
                    rem -= take;
                }
            } else if (s.kind == JobKind::RECORDS) {
                reqs.reserve(s.rec_offsets.size());
                uint8_t* dst = static_cast<uint8_t*>(s.buf.host_ptr);
                for (uint64_t foff : s.rec_offsets) {
                    reqs.push_back(ReadReqState{foff, dst, s.rec_bytes, 0});
                    dst += s.rec_bytes;
                }
            }

            uint64_t bytes_done = 0;
            int rc = backend.run_reads(fd, reqs, qd, &bytes_done);
            double us = elapsed_us_since(t0);

            DS41IoStats st{};
            st.bytes_read = bytes_done;
            st.elapsed_us = us;
            st.bandwidth_gibs = (us > 0.0) ? (static_cast<double>(bytes_done) / 1073741824.0) / (us * 1e-6) : 0.0;
            st.requests_done = static_cast<uint32_t>(reqs.size());
            st.status = rc;

            {
                std::lock_guard<std::mutex> lk(s.mu);
                s.last_stats = st;
                s.busy = false;
            }
            s.cv.notify_all();
        }
    }
};

struct DS41EngramReader {
    int fd = -1;
    int direct = 0;
    uint32_t qd = 32;
    UringBackend backend;
    // Reusable 4 KiB-aligned bounce buffer for unaligned O_DIRECT Engram lookups
    void* bounce_buf = nullptr;
    size_t bounce_cap = 0;
};

// ---------------------------------------------------------------------------
// Public C API Implementation
// ---------------------------------------------------------------------------

extern "C" {

int ds41_io_backend_kind(void) {
#if defined(__linux__)
#  if defined(DS41_HAVE_LIBURING) && DS41_HAVE_LIBURING
    return 1;
#  else
    return 2;
#  endif
#else
    return 0;
#endif
}

int ds41_pin_thread_cpuset(const char* cpuset_spec) {
#if defined(__linux__)
    if (!cpuset_spec || cpuset_spec[0] == '\0') return 0;
    cpu_set_t mask;
    CPU_ZERO(&mask);
    int n_cpus = 0;

    const char* p = cpuset_spec;
    while (*p != '\0') {
        while (*p == ' ' || *p == ',') ++p;
        if (*p == '\0') break;
        char* end1 = nullptr;
        long lo = std::strtol(p, &end1, 10);
        if (end1 == p || lo < 0 || lo >= CPU_SETSIZE) return -EINVAL;
        long hi = lo;
        if (*end1 == '-') {
            char* end2 = nullptr;
            hi = std::strtol(end1 + 1, &end2, 10);
            if (end2 == end1 + 1 || hi < lo || hi >= CPU_SETSIZE) return -EINVAL;
            p = end2;
        } else {
            p = end1;
        }
        for (long c = lo; c <= hi; ++c) {
            if (!CPU_ISSET(static_cast<int>(c), &mask)) {
                CPU_SET(static_cast<int>(c), &mask);
                n_cpus++;
            }
        }
    }
    if (n_cpus == 0) return -EINVAL;
    int rc = pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &mask);
    return (rc == 0) ? n_cpus : -rc;
#else
    (void)cpuset_spec;
    return 0;
#endif
}

int ds41_uma_alloc(size_t nbytes, int register_cuda, DS41UmaBuffer* out_buf) {
    if (!out_buf || nbytes == 0) return -EINVAL;
    std::memset(out_buf, 0, sizeof(*out_buf));

    size_t alloc_sz = align_up_sz(nbytes, kPageBytes);
    void* ptr = nullptr;
    int rc = posix_memalign(&ptr, kUmaAlignBytes, alloc_sz);
    if (rc != 0 || !ptr) return -ENOMEM;

    // Prefault physical pages (1 byte per 4 KiB page) so both NVMe O_DIRECT DMA and
    // cudaHostRegister bind to committed physical LPDDR5X pages immediately.
    auto* bytes = static_cast<volatile uint8_t*>(ptr);
    for (size_t off = 0; off < alloc_sz; off += kPageBytes) {
        bytes[off] = 0;
    }

    out_buf->host_ptr = ptr;
    out_buf->device_ptr = nullptr;
    out_buf->requested_bytes = nbytes;
    out_buf->allocated_bytes = alloc_sz;
    out_buf->cuda_registered = 0;

    if (register_cuda) {
        auto& cuda = CudaRuntimeApi::get();
        if (!cuda.loaded) {
            std::free(ptr);
            std::memset(out_buf, 0, sizeof(*out_buf));
            return -ENOSYS;
        }
        int crc = cuda.host_register(ptr, alloc_sz, kCudaHostRegisterPortable | kCudaHostRegisterMapped);
        if (crc != 0) {
            std::free(ptr);
            std::memset(out_buf, 0, sizeof(*out_buf));
            return crc;
        }
        void* dev_ptr = nullptr;
        crc = cuda.host_get_dev_ptr(&dev_ptr, ptr, 0);
        if (crc != 0) {
            cuda.host_unregister(ptr);
            std::free(ptr);
            std::memset(out_buf, 0, sizeof(*out_buf));
            return crc;
        }
        out_buf->device_ptr = dev_ptr;
        out_buf->cuda_registered = 1;
    }
    return 0;
}

void ds41_uma_free(DS41UmaBuffer* buf) {
    if (!buf || !buf->host_ptr) return;
    if (buf->cuda_registered) {
        auto& cuda = CudaRuntimeApi::get();
        if (cuda.loaded && cuda.host_unregister) {
            cuda.host_unregister(buf->host_ptr);
        }
    }
    std::free(buf->host_ptr);
    std::memset(buf, 0, sizeof(*buf));
}

DS41UringReader* ds41_uring_reader_open(const char* path, int direct, uint32_t qd, const char* cpuset_spec) {
    if (!path || qd == 0) return nullptr;
    if (cpuset_spec && cpuset_spec[0] != '\0') {
        ds41_pin_thread_cpuset(cpuset_spec);
    }
    int flags = O_RDONLY;
#ifdef O_DIRECT
    if (direct) flags |= O_DIRECT;
#endif
    int fd = ::open(path, flags);
    if (fd < 0) return nullptr;

    auto* r = new DS41UringReader();
    r->fd = fd;
    r->direct = direct;
    r->qd = qd;
    if (r->backend.init(qd) < 0) {
        ::close(fd);
        delete r;
        return nullptr;
    }
    return r;
}

void ds41_uring_reader_close(DS41UringReader* reader) {
    if (!reader) return;
    reader->backend.close();
    if (reader->fd >= 0) ::close(reader->fd);
    delete reader;
}

int ds41_uring_read_batch(
    DS41UringReader* reader,
    const uint64_t* file_offsets,
    void* const* dst_ptrs,
    const uint32_t* lengths,
    uint32_t count,
    DS41IoStats* stats_out)
{
    if (!reader) return -EINVAL;
    if (count == 0) {
        if (stats_out) std::memset(stats_out, 0, sizeof(*stats_out));
        return 0;
    }
    if (!file_offsets || !dst_ptrs || !lengths) return -EINVAL;

    auto t0 = std::chrono::steady_clock::now();
    std::vector<ReadReqState> reqs;
    reqs.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        if (reader->direct) {
            if ((file_offsets[i] & (kPageBytes - 1)) != 0 ||
                (lengths[i] & (kPageBytes - 1)) != 0 ||
                (reinterpret_cast<uintptr_t>(dst_ptrs[i]) & (kPageBytes - 1)) != 0) {
                return -EINVAL;
            }
        }
        reqs.push_back(ReadReqState{file_offsets[i], static_cast<uint8_t*>(dst_ptrs[i]), lengths[i], 0});
    }

    uint64_t bytes_done = 0;
    int rc = reader->backend.run_reads(reader->fd, reqs, reader->qd, &bytes_done);
    double us = elapsed_us_since(t0);

    if (stats_out) {
        stats_out->bytes_read = bytes_done;
        stats_out->elapsed_us = us;
        stats_out->bandwidth_gibs = (us > 0.0) ? (static_cast<double>(bytes_done) / 1073741824.0) / (us * 1e-6) : 0.0;
        stats_out->requests_done = count;
        stats_out->nowait_hits = 0;
        stats_out->uring_fallbacks = count;
        stats_out->status = rc;
    }
    return rc;
}

int ds41_uring_read_records(
    DS41UringReader* reader,
    uint64_t data_offset,
    uint32_t record_bytes,
    const uint32_t* phys_record_ids,
    void* const* dst_ptrs,
    uint32_t count,
    DS41IoStats* stats_out)
{
    if (!reader || !phys_record_ids || !dst_ptrs) return -EINVAL;
    std::vector<uint64_t> offsets(count);
    std::vector<uint32_t> lengths(count, record_bytes);
    for (uint32_t i = 0; i < count; ++i) {
        offsets[i] = data_offset + static_cast<uint64_t>(phys_record_ids[i]) * static_cast<uint64_t>(record_bytes);
    }
    return ds41_uring_read_batch(reader, offsets.data(), dst_ptrs, lengths.data(), count, stats_out);
}

// ---------------------------------------------------------------------------
// Layer-(L+1) Double-Buffered Streaming Ring
// ---------------------------------------------------------------------------

DS41LayerStreamRing* ds41_layer_ring_create(
    const char* path,
    size_t max_bytes_per_slot,
    uint32_t qd,
    int direct,
    int register_cuda,
    const char* cpuset_spec)
{
    if (!path || max_bytes_per_slot == 0 || qd == 0) return nullptr;
    int flags = O_RDONLY;
#ifdef O_DIRECT
    if (direct) flags |= O_DIRECT;
#endif
    int fd = ::open(path, flags);
    if (fd < 0) return nullptr;

    auto* ring = new DS41LayerStreamRing();
    ring->fd = fd;
    ring->direct = direct;
    ring->qd = qd;
    if (cpuset_spec) ring->cpuset = cpuset_spec;

    if (ring->backend.init(qd) < 0) {
        ::close(fd);
        delete ring;
        return nullptr;
    }

    for (int s = 0; s < 2; ++s) {
        int rc = ds41_uma_alloc(max_bytes_per_slot, register_cuda, &ring->slots[s].buf);
        if (rc != 0) {
            if (s == 1) ds41_uma_free(&ring->slots[0].buf);
            ring->backend.close();
            ::close(fd);
            delete ring;
            return nullptr;
        }
    }

    ring->worker = std::thread([ring] { ring->worker_loop(); });
    return ring;
}

void ds41_layer_ring_destroy(DS41LayerStreamRing* ring) {
    if (!ring) return;
    {
        std::lock_guard<std::mutex> lk(ring->q_mu);
        ring->stop = true;
    }
    ring->q_cv.notify_all();
    if (ring->worker.joinable()) ring->worker.join();
    for (int s = 0; s < 2; ++s) {
        ds41_uma_free(&ring->slots[s].buf);
    }
    ring->backend.close();
    if (ring->fd >= 0) ::close(ring->fd);
    delete ring;
}

void* ds41_layer_ring_slot_host_ptr(DS41LayerStreamRing* ring, int slot) {
    if (!ring || (slot != 0 && slot != 1)) return nullptr;
    return ring->slots[slot].buf.host_ptr;
}

void* ds41_layer_ring_slot_dev_ptr(DS41LayerStreamRing* ring, int slot) {
    if (!ring || (slot != 0 && slot != 1)) return nullptr;
    return ring->slots[slot].buf.device_ptr;
}

size_t ds41_layer_ring_slot_capacity(DS41LayerStreamRing* ring) {
    return ring ? ring->slots[0].buf.allocated_bytes : 0;
}

int ds41_layer_ring_submit_extent(
    DS41LayerStreamRing* ring,
    int slot,
    uint64_t file_offset,
    size_t total_bytes,
    uint32_t chunk_bytes)
{
    if (!ring || (slot != 0 && slot != 1)) return -EINVAL;
    auto& s = ring->slots[slot];
    if (total_bytes > s.buf.allocated_bytes) return -EINVAL;
    if (ring->direct && ((file_offset & (kPageBytes - 1)) != 0 || (total_bytes & (kPageBytes - 1)) != 0)) {
        return -EINVAL;
    }
    {
        std::lock_guard<std::mutex> lk(s.mu);
        if (s.busy) return -EBUSY;
        s.busy = true;
        s.kind = DS41LayerStreamRing::JobKind::EXTENT;
        s.extent_offset = file_offset;
        s.extent_bytes = total_bytes;
        s.chunk_bytes = chunk_bytes;
    }
    {
        std::lock_guard<std::mutex> lk(ring->q_mu);
        ring->pending_slots.push_back(slot);
    }
    ring->q_cv.notify_one();
    return 0;
}

int ds41_layer_ring_submit_records(
    DS41LayerStreamRing* ring,
    int slot,
    const uint64_t* file_offsets,
    uint32_t count,
    uint32_t record_bytes)
{
    if (!ring || (slot != 0 && slot != 1) || !file_offsets) return -EINVAL;
    auto& s = ring->slots[slot];
    size_t total_bytes = static_cast<size_t>(count) * static_cast<size_t>(record_bytes);
    if (total_bytes > s.buf.allocated_bytes) return -EINVAL;
    if (ring->direct) {
        if ((record_bytes & (kPageBytes - 1)) != 0) return -EINVAL;
        for (uint32_t i = 0; i < count; ++i) {
            if ((file_offsets[i] & (kPageBytes - 1)) != 0) return -EINVAL;
        }
    }
    {
        std::lock_guard<std::mutex> lk(s.mu);
        if (s.busy) return -EBUSY;
        s.busy = true;
        s.kind = DS41LayerStreamRing::JobKind::RECORDS;
        s.rec_offsets.assign(file_offsets, file_offsets + count);
        s.rec_bytes = record_bytes;
    }
    {
        std::lock_guard<std::mutex> lk(ring->q_mu);
        ring->pending_slots.push_back(slot);
    }
    ring->q_cv.notify_one();
    return 0;
}

int ds41_layer_ring_poll(DS41LayerStreamRing* ring, int slot) {
    if (!ring || (slot != 0 && slot != 1)) return -EINVAL;
    auto& s = ring->slots[slot];
    std::lock_guard<std::mutex> lk(s.mu);
    return s.busy ? 0 : 1;
}

int ds41_layer_ring_wait(DS41LayerStreamRing* ring, int slot, DS41IoStats* stats_out) {
    if (!ring || (slot != 0 && slot != 1)) return -EINVAL;
    auto& s = ring->slots[slot];
    std::unique_lock<std::mutex> lk(s.mu);
    s.cv.wait(lk, [&] { return !s.busy; });
    if (stats_out) *stats_out = s.last_stats;
    return s.last_stats.status;
}

// ---------------------------------------------------------------------------
// Batched Engram Lookup Reader (preadv2(RWF_NOWAIT) + io_uring batch)
// ---------------------------------------------------------------------------

DS41EngramReader* ds41_engram_reader_open(const char* path, int direct, uint32_t qd) {
    if (!path || qd == 0) return nullptr;
    int flags = O_RDONLY;
#ifdef O_DIRECT
    if (direct) flags |= O_DIRECT;
#endif
    int fd = ::open(path, flags);
    if (fd < 0) return nullptr;

    auto* r = new DS41EngramReader();
    r->fd = fd;
    r->direct = direct;
    r->qd = qd;
    if (r->backend.init(qd) < 0) {
        ::close(fd);
        delete r;
        return nullptr;
    }
    return r;
}

void ds41_engram_reader_close(DS41EngramReader* reader) {
    if (!reader) return;
    reader->backend.close();
    if (reader->bounce_buf) std::free(reader->bounce_buf);
    if (reader->fd >= 0) ::close(reader->fd);
    delete reader;
}

static int ensure_engram_bounce(DS41EngramReader* reader, size_t needed) {
    if (needed <= reader->bounce_cap) return 0;
    size_t new_cap = align_up_sz(needed, kUmaAlignBytes);
    void* p = nullptr;
    if (posix_memalign(&p, kPageBytes, new_cap) != 0 || !p) return -ENOMEM;
    if (reader->bounce_buf) std::free(reader->bounce_buf);
    reader->bounce_buf = p;
    reader->bounce_cap = new_cap;
    return 0;
}

static int run_engram_uring_subset(
    DS41EngramReader* reader,
    const uint64_t* file_offsets,
    void* const* dst_ptrs,
    const uint32_t* lengths,
    const std::vector<uint32_t>& indices,
    uint64_t* bytes_out)
{
    if (indices.empty()) {
        *bytes_out = 0;
        return 0;
    }

    // Check if all requested ops can be read zero-copy directly (either buffered OR already 4 KiB aligned)
    bool need_bounce = false;
    if (reader->direct) {
        for (uint32_t i : indices) {
            if ((file_offsets[i] & (kPageBytes - 1)) != 0 ||
                (lengths[i] & (kPageBytes - 1)) != 0 ||
                (reinterpret_cast<uintptr_t>(dst_ptrs[i]) & (kPageBytes - 1)) != 0) {
                need_bounce = true;
                break;
            }
        }
    }

    if (!need_bounce) {
        std::vector<ReadReqState> reqs;
        reqs.reserve(indices.size());
        for (uint32_t i : indices) {
            reqs.push_back(ReadReqState{file_offsets[i], static_cast<uint8_t*>(dst_ptrs[i]), lengths[i], 0});
        }
        return reader->backend.run_reads(reader->fd, reqs, reader->qd, bytes_out);
    }

    // O_DIRECT unaligned path: compute 4 KiB-aligned bounce slices, batch via io_uring, then memcpy exact slices.
    struct BounceSlice {
        uint32_t orig_idx;
        size_t   bounce_off;
        uint32_t head_pad;
        uint32_t aligned_len;
        uint64_t aligned_file_off;
    };
    std::vector<BounceSlice> slices;
    slices.reserve(indices.size());
    size_t total_bounce = 0;
    for (uint32_t i : indices) {
        uint64_t a_off = align_down_u64(file_offsets[i], kPageBytes);
        uint64_t a_end = align_up_u64(file_offsets[i] + lengths[i], kPageBytes);
        uint32_t a_len = static_cast<uint32_t>(a_end - a_off);
        slices.push_back(BounceSlice{i, total_bounce, static_cast<uint32_t>(file_offsets[i] - a_off), a_len, a_off});
        total_bounce += a_len;
    }
    int rc = ensure_engram_bounce(reader, total_bounce);
    if (rc < 0) return rc;

    auto* base = static_cast<uint8_t*>(reader->bounce_buf);
    std::vector<ReadReqState> reqs;
    reqs.reserve(slices.size());
    for (const auto& s : slices) {
        reqs.push_back(ReadReqState{s.aligned_file_off, base + s.bounce_off, s.aligned_len, 0});
    }
    uint64_t raw_bytes = 0;
    rc = reader->backend.run_reads(reader->fd, reqs, reader->qd, &raw_bytes);
    if (rc < 0) return rc;

    uint64_t logical_bytes = 0;
    for (const auto& s : slices) {
        std::memcpy(dst_ptrs[s.orig_idx], base + s.bounce_off + s.head_pad, lengths[s.orig_idx]);
        logical_bytes += lengths[s.orig_idx];
    }
    *bytes_out = logical_bytes;
    return 0;
}

int ds41_engram_read_nowait_batch(
    DS41EngramReader* reader,
    const uint64_t* file_offsets,
    void* const* dst_ptrs,
    const uint32_t* lengths,
    uint32_t count,
    DS41IoStats* stats_out)
{
    if (!reader) return -EINVAL;
    if (count == 0) {
        if (stats_out) std::memset(stats_out, 0, sizeof(*stats_out));
        return 0;
    }
    if (!file_offsets || !dst_ptrs || !lengths) return -EINVAL;

    auto t0 = std::chrono::steady_clock::now();
    std::vector<uint32_t> misses;
    misses.reserve(count);
    uint64_t bytes_done = 0;
    uint32_t nowait_hits = 0;

#if defined(__linux__)
    if (!reader->direct) {
        for (uint32_t i = 0; i < count; ++i) {
            struct iovec iov{dst_ptrs[i], lengths[i]};
            ssize_t n = ::preadv2(reader->fd, &iov, 1, static_cast<off_t>(file_offsets[i]), RWF_NOWAIT);
            if (n == static_cast<ssize_t>(lengths[i])) {
                bytes_done += static_cast<uint64_t>(n);
                nowait_hits++;
            } else if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EOPNOTSUPP)) {
                misses.push_back(i);
            } else if (n >= 0 && static_cast<uint32_t>(n) < lengths[i]) {
                misses.push_back(i);
            } else {
                return -errno;
            }
        }
    } else {
        for (uint32_t i = 0; i < count; ++i) misses.push_back(i);
    }
#else
    for (uint32_t i = 0; i < count; ++i) misses.push_back(i);
#endif

    uint64_t fallback_bytes = 0;
    int rc = 0;
    if (!misses.empty()) {
        rc = run_engram_uring_subset(reader, file_offsets, dst_ptrs, lengths, misses, &fallback_bytes);
        bytes_done += fallback_bytes;
    }
    double us = elapsed_us_since(t0);

    if (stats_out) {
        stats_out->bytes_read = bytes_done;
        stats_out->elapsed_us = us;
        stats_out->bandwidth_gibs = (us > 0.0) ? (static_cast<double>(bytes_done) / 1073741824.0) / (us * 1e-6) : 0.0;
        stats_out->requests_done = count;
        stats_out->nowait_hits = nowait_hits;
        stats_out->uring_fallbacks = static_cast<uint32_t>(misses.size());
        stats_out->status = rc;
    }
    return rc;
}

int ds41_engram_read_uring_batch(
    DS41EngramReader* reader,
    const uint64_t* file_offsets,
    void* const* dst_ptrs,
    const uint32_t* lengths,
    uint32_t count,
    DS41IoStats* stats_out)
{
    if (!reader) return -EINVAL;
    if (count == 0) {
        if (stats_out) std::memset(stats_out, 0, sizeof(*stats_out));
        return 0;
    }
    if (!file_offsets || !dst_ptrs || !lengths) return -EINVAL;

    auto t0 = std::chrono::steady_clock::now();
    std::vector<uint32_t> all(count);
    for (uint32_t i = 0; i < count; ++i) all[i] = i;

    uint64_t bytes_done = 0;
    int rc = run_engram_uring_subset(reader, file_offsets, dst_ptrs, lengths, all, &bytes_done);
    double us = elapsed_us_since(t0);

    if (stats_out) {
        stats_out->bytes_read = bytes_done;
        stats_out->elapsed_us = us;
        stats_out->bandwidth_gibs = (us > 0.0) ? (static_cast<double>(bytes_done) / 1073741824.0) / (us * 1e-6) : 0.0;
        stats_out->requests_done = count;
        stats_out->nowait_hits = 0;
        stats_out->uring_fallbacks = count;
        stats_out->status = rc;
    }
    return rc;
}

}  // extern "C"
