// SPDX-License-Identifier: Apache-2.0
// Implementation of fixed-memory, zero-malloc-churn C++17 L1 RAM SLRU cache
// for DeepSeek-V4.1-Flash-1214 disk-backed Engram embedding rows (256B E4M3 + 8B E8M0).

#include "engram_lru_cache.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>
#include <vector>

namespace {

constexpr uint64_t kEmptyKey = UINT64_MAX;
constexpr uint32_t kInvalidSlot = UINT32_MAX;
constexpr int64_t kMaxRowId = (1LL << 56) - 1LL;

enum Segment : uint8_t {
    kSegFree = 0,
    kSegProbationary = 1,
    kSegProtected = 2,
};

static inline uint64_t make_key(uint8_t layer_id, int64_t row_id) noexcept {
    return (static_cast<uint64_t>(layer_id) << 56) |
           (static_cast<uint64_t>(row_id) & 0x00FFFFFFFFFFFFFFULL);
}

static inline uint8_t key_layer(uint64_t key) noexcept {
    return static_cast<uint8_t>(key >> 56);
}

static inline int64_t key_row(uint64_t key) noexcept {
    return static_cast<int64_t>(key & 0x00FFFFFFFFFFFFFFULL);
}

static inline uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

static inline uint64_t next_pow2(uint64_t v) noexcept {
    if (v <= 1) return 1;
    v--;
    v |= v >> 1;
    v |= v >> 2;
    v |= v >> 4;
    v |= v >> 8;
    v |= v >> 16;
    v |= v >> 32;
    return v + 1;
}

static inline void* aligned_alloc_64(size_t nbytes) noexcept {
    if (nbytes == 0) return nullptr;
    void* ptr = nullptr;
    if (posix_memalign(&ptr, 64u, nbytes) != 0) {
        return nullptr;
    }
    return ptr;
}

struct SlotNode {
    uint64_t key;
    uint32_t prev;
    uint32_t next;
    uint8_t segment;
    uint8_t _pad[3];
};

struct HashBucket {
    uint64_t key;
    uint32_t slot;
    uint32_t _pad;
};

struct alignas(64) CacheShard {
    std::mutex mu;

    uint32_t cap = 0;
    uint32_t prot_cap = 0;
    uint32_t prob_cap = 0;

    uint32_t prob_head = kInvalidSlot;
    uint32_t prob_tail = kInvalidSlot;
    uint32_t prob_count = 0;

    uint32_t prot_head = kInvalidSlot;
    uint32_t prot_tail = kInvalidSlot;
    uint32_t prot_count = 0;

    uint32_t free_head = kInvalidSlot;

    uint64_t table_size = 0;
    uint64_t table_mask = 0;

    // 2-hash Bloom doorkeeper for scan-resistant prefill admission
    bool use_doorkeeper = true;
    bool omit_scales_slab = false;
    uint64_t dk_bits = 0;
    uint64_t dk_mask = 0;
    uint64_t dk_inserts = 0;
    uint64_t dk_reset_threshold = 0;

    // Pre-allocated slab storage (zero runtime allocations after create)
    uint8_t* weights_slab = nullptr;   // cap * 256 B
    uint8_t* scales_slab = nullptr;    // cap * 8 B
    SlotNode* slots = nullptr;         // cap
    HashBucket* table = nullptr;       // table_size
    uint64_t* doorkeeper = nullptr;    // dk_bits / 64

    uint64_t memory_bytes = 0;

    // Per-shard telemetry (protected by mu)
    uint64_t lookups = 0;
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t probationary_hits = 0;
    uint64_t protected_hits = 0;
    uint64_t promotions = 0;
    uint64_t demotions = 0;
    uint64_t inserts = 0;
    uint64_t evictions = 0;
    uint64_t prefill_bypasses = 0;

    ~CacheShard() {
        std::free(weights_slab);
        std::free(scales_slab);
        std::free(slots);
        std::free(table);
        std::free(doorkeeper);
    }

    bool init(uint32_t shard_cap, float prot_frac, bool prefill_dk,
              bool omit_scales = false) noexcept {
        if (shard_cap < 4) shard_cap = 4;
        cap = shard_cap;
        uint32_t pc = static_cast<uint32_t>(std::lround(static_cast<double>(cap) * prot_frac));
        // Reserve at least 1 slot (and >= 1/16) for Probationary so Protected is never
        // forced to absorb single-hit traffic.
        uint32_t min_prob = std::max<uint32_t>(1u, cap / 16u);
        if (pc > cap - min_prob) pc = cap - min_prob;
        if (pc < 1u) pc = 1u;
        prot_cap = pc;
        prob_cap = cap - prot_cap;

        table_size = next_pow2(static_cast<uint64_t>(cap) * 2ULL);
        table_mask = table_size - 1ULL;
        use_doorkeeper = prefill_dk;
        omit_scales_slab = omit_scales;

        size_t w_bytes = static_cast<size_t>(cap) * DS41_ENGRAM_WEIGHT_BYTES;
        size_t s_bytes = omit_scales_slab
                             ? 0u
                             : (static_cast<size_t>(cap) * DS41_ENGRAM_SCALE_BYTES);
        size_t slot_bytes = static_cast<size_t>(cap) * sizeof(SlotNode);
        size_t tab_bytes = static_cast<size_t>(table_size) * sizeof(HashBucket);

        weights_slab = static_cast<uint8_t*>(aligned_alloc_64(w_bytes));
        scales_slab = omit_scales_slab ? nullptr : static_cast<uint8_t*>(aligned_alloc_64(s_bytes));
        slots = static_cast<SlotNode*>(aligned_alloc_64(slot_bytes));
        table = static_cast<HashBucket*>(aligned_alloc_64(tab_bytes));
        if (!weights_slab || (!omit_scales_slab && !scales_slab) || !slots || !table) {
            return false;
        }

        size_t dk_bytes = 0;
        if (use_doorkeeper) {
            dk_bits = std::max<uint64_t>(1024ULL, next_pow2(static_cast<uint64_t>(cap) * 8ULL));
            dk_mask = dk_bits - 1ULL;
            dk_reset_threshold = dk_bits / 4ULL;
            dk_bytes = static_cast<size_t>(dk_bits / 8ULL);
            doorkeeper = static_cast<uint64_t*>(aligned_alloc_64(dk_bytes));
            if (!doorkeeper) return false;
        }

        memory_bytes = static_cast<uint64_t>(w_bytes + s_bytes + slot_bytes + tab_bytes + dk_bytes);
        reset_contents(true);
        return true;
    }

    void reset_contents(bool reset_stats) noexcept {
        prob_head = prob_tail = kInvalidSlot;
        prot_head = prot_tail = kInvalidSlot;
        prob_count = prot_count = 0;

        for (uint32_t i = 0; i < cap; ++i) {
            slots[i].key = kEmptyKey;
            slots[i].prev = kInvalidSlot;
            slots[i].next = (i + 1u < cap) ? (i + 1u) : kInvalidSlot;
            slots[i].segment = kSegFree;
        }
        free_head = (cap > 0) ? 0u : kInvalidSlot;

        for (uint64_t i = 0; i < table_size; ++i) {
            table[i].key = kEmptyKey;
            table[i].slot = kInvalidSlot;
            table[i]._pad = 0;
        }
        if (doorkeeper) {
            std::memset(doorkeeper, 0, static_cast<size_t>(dk_bits / 8ULL));
            dk_inserts = 0;
        }
        if (reset_stats) {
            lookups = hits = misses = 0;
            probationary_hits = protected_hits = 0;
            promotions = demotions = inserts = evictions = prefill_bypasses = 0;
        }
    }

    // --- Intrusive list helpers (O(1)) ---------------------------------------

    void list_detach(uint32_t idx, uint32_t& head, uint32_t& tail, uint32_t& count) noexcept {
        SlotNode& n = slots[idx];
        if (n.prev != kInvalidSlot) {
            slots[n.prev].next = n.next;
        } else {
            head = n.next;
        }
        if (n.next != kInvalidSlot) {
            slots[n.next].prev = n.prev;
        } else {
            tail = n.prev;
        }
        n.prev = kInvalidSlot;
        n.next = kInvalidSlot;
        count--;
    }

    void list_push_front(uint32_t idx, uint32_t& head, uint32_t& tail, uint32_t& count,
                         Segment seg) noexcept {
        SlotNode& n = slots[idx];
        n.segment = seg;
        n.prev = kInvalidSlot;
        n.next = head;
        if (head != kInvalidSlot) {
            slots[head].prev = idx;
        } else {
            tail = idx;
        }
        head = idx;
        count++;
    }

    // --- Tombstone-free open-addressed hash table (O(1) expected) ------------

    uint32_t hash_find(uint64_t key, uint64_t h) const noexcept {
        uint64_t pos = h & table_mask;
        for (;;) {
            const uint64_t k = table[pos].key;
            if (k == key) return table[pos].slot;
            if (k == kEmptyKey) return kInvalidSlot;
            pos = (pos + 1ULL) & table_mask;
        }
    }

    void hash_insert(uint64_t key, uint64_t h, uint32_t slot) noexcept {
        uint64_t pos = h & table_mask;
        while (table[pos].key != kEmptyKey) {
            pos = (pos + 1ULL) & table_mask;
        }
        table[pos].key = key;
        table[pos].slot = slot;
    }

    void hash_erase(uint64_t key, uint64_t h) noexcept {
        uint64_t pos = h & table_mask;
        for (;;) {
            if (table[pos].key == key) break;
            if (table[pos].key == kEmptyKey) return;
            pos = (pos + 1ULL) & table_mask;
        }
        // Backward-shift deletion preserves probe chains without tombstones.
        uint64_t hole = pos;
        uint64_t cur = (hole + 1ULL) & table_mask;
        while (table[cur].key != kEmptyKey) {
            const uint64_t home = splitmix64(table[cur].key) & table_mask;
            if (((hole - home) & table_mask) < ((cur - home) & table_mask)) {
                table[hole] = table[cur];
                hole = cur;
            }
            cur = (cur + 1ULL) & table_mask;
        }
        table[hole].key = kEmptyKey;
        table[hole].slot = kInvalidSlot;
    }

    // --- Bloom Doorkeeper (prefill 1-hit scan filter) ------------------------

    bool doorkeeper_check_and_set(uint64_t h) noexcept {
        if (!doorkeeper) return true;
        const uint64_t b1 = h & dk_mask;
        const uint64_t b2 = (h >> 29) & dk_mask;
        const uint64_t w1 = b1 >> 6;
        const uint64_t w2 = b2 >> 6;
        const uint64_t m1 = 1ULL << (b1 & 63u);
        const uint64_t m2 = 1ULL << (b2 & 63u);
        const bool seen = ((doorkeeper[w1] & m1) != 0ULL) && ((doorkeeper[w2] & m2) != 0ULL);
        if (!seen) {
            doorkeeper[w1] |= m1;
            doorkeeper[w2] |= m2;
            if (++dk_inserts >= dk_reset_threshold) {
                std::memset(doorkeeper, 0, static_cast<size_t>(dk_bits / 8ULL));
                dk_inserts = 0;
            }
        }
        return seen;
    }

    // --- Core unlocked operations (caller holds mu) --------------------------

    bool lookup_unlocked(uint64_t key, uint64_t h,
                         uint8_t* dst_w, uint8_t* dst_s) noexcept {
        lookups++;
        const uint32_t idx = hash_find(key, h);
        if (idx == kInvalidSlot) {
            misses++;
            return false;
        }
        hits++;
        if (dst_w) {
            std::memcpy(dst_w,
                        weights_slab + static_cast<size_t>(idx) * DS41_ENGRAM_WEIGHT_BYTES,
                        DS41_ENGRAM_WEIGHT_BYTES);
        }
        if (dst_s && scales_slab) {
            std::memcpy(dst_s,
                        scales_slab + static_cast<size_t>(idx) * DS41_ENGRAM_SCALE_BYTES,
                        DS41_ENGRAM_SCALE_BYTES);
        }

        SlotNode& node = slots[idx];
        if (node.segment == kSegProtected) {
            protected_hits++;
            if (prot_head != idx) {
                list_detach(idx, prot_head, prot_tail, prot_count);
                list_push_front(idx, prot_head, prot_tail, prot_count, kSegProtected);
            }
        } else {
            // Promote Probationary -> Protected MRU
            probationary_hits++;
            list_detach(idx, prob_head, prob_tail, prob_count);
            if (prot_count >= prot_cap && prot_tail != kInvalidSlot) {
                // Demote Protected LRU -> Probationary MRU
                const uint32_t dem = prot_tail;
                list_detach(dem, prot_head, prot_tail, prot_count);
                list_push_front(dem, prob_head, prob_tail, prob_count, kSegProbationary);
                demotions++;
            }
            list_push_front(idx, prot_head, prot_tail, prot_count, kSegProtected);
            promotions++;
        }
        return true;
    }

    bool insert_unlocked(uint64_t key, uint64_t h,
                         const uint8_t* src_w, const uint8_t* src_s,
                         bool is_prefill) noexcept {
        const uint32_t existing = hash_find(key, h);
        if (existing != kInvalidSlot) {
            // Row weights are immutable in Engram, but refresh payload in case of
            // reload/test update without disturbing Protected status on prefill.
            std::memcpy(weights_slab + static_cast<size_t>(existing) * DS41_ENGRAM_WEIGHT_BYTES,
                        src_w, DS41_ENGRAM_WEIGHT_BYTES);
            if (scales_slab) {
                uint8_t* dst_s_slot = scales_slab + static_cast<size_t>(existing) * DS41_ENGRAM_SCALE_BYTES;
                if (src_s) {
                    std::memcpy(dst_s_slot, src_s, DS41_ENGRAM_SCALE_BYTES);
                } else {
                    std::memset(dst_s_slot, 0, DS41_ENGRAM_SCALE_BYTES);
                }
            }
            if (!is_prefill) {
                SlotNode& node = slots[existing];
                if (node.segment == kSegProbationary && prob_head != existing) {
                    list_detach(existing, prob_head, prob_tail, prob_count);
                    list_push_front(existing, prob_head, prob_tail, prob_count, kSegProbationary);
                } else if (node.segment == kSegProtected && prot_head != existing) {
                    list_detach(existing, prot_head, prot_tail, prot_count);
                    list_push_front(existing, prot_head, prot_tail, prot_count, kSegProtected);
                }
            }
            return false;
        }

        // Prefill scan filter: require 2nd occurrence before admitting to RAM slab.
        if (is_prefill && use_doorkeeper) {
            if (!doorkeeper_check_and_set(h)) {
                prefill_bypasses++;
                return false;
            }
        }

        uint32_t target = kInvalidSlot;
        if (free_head != kInvalidSlot) {
            // Allocate from pre-allocated free list (zero malloc)
            target = free_head;
            free_head = slots[target].next;
            slots[target].next = kInvalidSlot;
            slots[target].prev = kInvalidSlot;
        } else if (prob_tail != kInvalidSlot) {
            // Evict Probationary LRU — Protected segment is strictly shielded!
            target = prob_tail;
            list_detach(target, prob_head, prob_tail, prob_count);
            const uint64_t old_key = slots[target].key;
            hash_erase(old_key, splitmix64(old_key));
            evictions++;
        } else if (!is_prefill && prot_tail != kInvalidSlot) {
            // Fallback only if Probationary is empty (impossible once filled unless
            // cap==prot_cap, which init() prevents) and NOT prefill.
            target = prot_tail;
            list_detach(target, prot_head, prot_tail, prot_count);
            const uint64_t old_key = slots[target].key;
            hash_erase(old_key, splitmix64(old_key));
            evictions++;
        } else {
            // Prefill refused to evict Protected when Probationary was empty.
            prefill_bypasses++;
            return false;
        }

        slots[target].key = key;
        std::memcpy(weights_slab + static_cast<size_t>(target) * DS41_ENGRAM_WEIGHT_BYTES,
                    src_w, DS41_ENGRAM_WEIGHT_BYTES);
        if (scales_slab) {
            uint8_t* dst_s_slot = scales_slab + static_cast<size_t>(target) * DS41_ENGRAM_SCALE_BYTES;
            if (src_s) {
                std::memcpy(dst_s_slot, src_s, DS41_ENGRAM_SCALE_BYTES);
            } else {
                std::memset(dst_s_slot, 0, DS41_ENGRAM_SCALE_BYTES);
            }
        }
        hash_insert(key, h, target);
        list_push_front(target, prob_head, prob_tail, prob_count, kSegProbationary);
        inserts++;
        return true;
    }
};

}  // namespace

struct Ds41EngramLruCache {
    uint32_t num_shards = 16;
    uint32_t shard_mask = 15;
    bool omit_scales_slab = false;
    std::unique_ptr<CacheShard[]> shards;
    std::atomic<uint64_t> skipped_invalid{0};

    inline uint32_t shard_for(uint64_t h) const noexcept {
        // Use high bits for shard index so table bucket (low bits) stays uncorrelated.
        return static_cast<uint32_t>((h >> 56) & shard_mask);
    }
};

extern "C" {

typedef struct Ds41EngramCacheConfigV2 {
    uint64_t capacity_rows;
    uint32_t num_shards;
    float    protected_fraction;
    uint32_t prefill_doorkeeper;
    uint32_t omit_scales_slab;
    uint32_t flags;
} Ds41EngramCacheConfigV2;

Ds41EngramLruCache* ds41_engram_cache_create_v2(const Ds41EngramCacheConfigV2* cfg) {
    if (!cfg || cfg->capacity_rows < 16ULL) {
        return nullptr;
    }

    uint32_t n_shards = cfg->num_shards ? cfg->num_shards : 16u;
    if (n_shards > 64u || (n_shards & (n_shards - 1u)) != 0u) {
        return nullptr;
    }
    if (cfg->capacity_rows < static_cast<uint64_t>(n_shards) * 4ULL) {
        // Auto-clamp shard count for small test caches so each shard has >= 4 slots.
        n_shards = 1u;
    }

    float prot_frac = (cfg->protected_fraction <= 0.0f) ? 0.75f : cfg->protected_fraction;
    if (prot_frac < 0.10f) prot_frac = 0.10f;
    if (prot_frac > 0.90f) prot_frac = 0.90f;

    auto* cache = new (std::nothrow) Ds41EngramLruCache();
    if (!cache) return nullptr;

    const bool omit_scales = (cfg->omit_scales_slab != 0u);
    cache->num_shards = n_shards;
    cache->shard_mask = n_shards - 1u;
    cache->omit_scales_slab = omit_scales;
    cache->shards.reset(new (std::nothrow) CacheShard[n_shards]);
    if (!cache->shards) {
        delete cache;
        return nullptr;
    }

    const uint64_t base_cap = cfg->capacity_rows / n_shards;
    const uint64_t rem = cfg->capacity_rows % n_shards;
    const bool prefill_dk = (cfg->prefill_doorkeeper != 0u);

    for (uint32_t s = 0; s < n_shards; ++s) {
        const uint64_t cap_s = base_cap + (s < rem ? 1ULL : 0ULL);
        if (cap_s > UINT32_MAX / 2u ||
            !cache->shards[s].init(static_cast<uint32_t>(cap_s), prot_frac, prefill_dk, omit_scales)) {
            delete cache;
            return nullptr;
        }
    }
    return cache;
}

int ds41_engram_cache_omits_scales(const Ds41EngramLruCache* cache) {
    if (!cache) return -EINVAL;
    return cache->omit_scales_slab ? 1 : 0;
}

Ds41EngramLruCache* ds41_engram_cache_create(const Ds41EngramCacheConfig* cfg) {
    if (!cfg) return nullptr;
    Ds41EngramCacheConfigV2 v2{};
    v2.capacity_rows = cfg->capacity_rows;
    v2.num_shards = cfg->num_shards;
    v2.protected_fraction = cfg->protected_fraction;
    v2.prefill_doorkeeper = cfg->prefill_doorkeeper;
    v2.omit_scales_slab = 0u;
    v2.flags = 0u;
    return ds41_engram_cache_create_v2(&v2);
}

void ds41_engram_cache_destroy(Ds41EngramLruCache* cache) {
    delete cache;
}

void ds41_engram_cache_clear(Ds41EngramLruCache* cache, int reset_stats) {
    if (!cache) return;
    for (uint32_t s = 0; s < cache->num_shards; ++s) {
        std::lock_guard<std::mutex> lk(cache->shards[s].mu);
        cache->shards[s].reset_contents(reset_stats != 0);
    }
    if (reset_stats) {
        cache->skipped_invalid.store(0, std::memory_order_relaxed);
    }
}

int ds41_engram_cache_lookup_batch(
    Ds41EngramLruCache* cache,
    uint8_t layer_id,
    uint32_t n_lookups,
    const int64_t* row_ids,
    uint8_t* dst_weights,
    uint8_t* dst_scales,
    uint32_t* miss_indices,
    int64_t* miss_row_ids,
    uint32_t* out_n_misses) {
    if (!cache || !out_n_misses || layer_id > DS41_ENGRAM_MAX_LAYER_ID) {
        return -EINVAL;
    }
    if (n_lookups > 0 && !row_ids) {
        return -EINVAL;
    }

    uint32_t n_miss = 0;
    uint64_t invalid = 0;

    if (cache->num_shards == 1u) {
        // Fast single-lock batch path for dedicated io_uring worker threads.
        CacheShard& sh = cache->shards[0];
        std::lock_guard<std::mutex> lk(sh.mu);
        for (uint32_t i = 0; i < n_lookups; ++i) {
            const int64_t rid = row_ids[i];
            if (rid < 0) {
                invalid++;
                continue;
            }
            if (rid > kMaxRowId) {
                invalid++;
                if (miss_indices) miss_indices[n_miss] = i;
                if (miss_row_ids) miss_row_ids[n_miss] = rid;
                n_miss++;
                continue;
            }
            const uint64_t key = make_key(layer_id, rid);
            const uint64_t h = splitmix64(key);
            uint8_t* w_dst = dst_weights ? (dst_weights + static_cast<size_t>(i) * DS41_ENGRAM_WEIGHT_BYTES) : nullptr;
            uint8_t* s_dst = dst_scales ? (dst_scales + static_cast<size_t>(i) * DS41_ENGRAM_SCALE_BYTES) : nullptr;
            if (!sh.lookup_unlocked(key, h, w_dst, s_dst)) {
                if (miss_indices) miss_indices[n_miss] = i;
                if (miss_row_ids) miss_row_ids[n_miss] = rid;
                n_miss++;
            }
        }
    } else {
        for (uint32_t i = 0; i < n_lookups; ++i) {
            const int64_t rid = row_ids[i];
            if (rid < 0) {
                invalid++;
                continue;
            }
            if (rid > kMaxRowId) {
                invalid++;
                if (miss_indices) miss_indices[n_miss] = i;
                if (miss_row_ids) miss_row_ids[n_miss] = rid;
                n_miss++;
                continue;
            }
            const uint64_t key = make_key(layer_id, rid);
            const uint64_t h = splitmix64(key);
            CacheShard& sh = cache->shards[cache->shard_for(h)];
            uint8_t* w_dst = dst_weights ? (dst_weights + static_cast<size_t>(i) * DS41_ENGRAM_WEIGHT_BYTES) : nullptr;
            uint8_t* s_dst = dst_scales ? (dst_scales + static_cast<size_t>(i) * DS41_ENGRAM_SCALE_BYTES) : nullptr;
            bool hit = false;
            {
                std::lock_guard<std::mutex> lk(sh.mu);
                hit = sh.lookup_unlocked(key, h, w_dst, s_dst);
            }
            if (!hit) {
                if (miss_indices) miss_indices[n_miss] = i;
                if (miss_row_ids) miss_row_ids[n_miss] = rid;
                n_miss++;
            }
        }
    }

    if (invalid) {
        cache->skipped_invalid.fetch_add(invalid, std::memory_order_relaxed);
    }
    *out_n_misses = n_miss;
    return 0;
}

int64_t ds41_engram_cache_insert_batch(
    Ds41EngramLruCache* cache,
    uint8_t layer_id,
    uint32_t n_rows,
    const int64_t* row_ids,
    const uint8_t* src_weights,
    const uint8_t* src_scales,
    int is_prefill) {
    if (!cache || layer_id > DS41_ENGRAM_MAX_LAYER_ID) {
        return -EINVAL;
    }
    if (n_rows == 0) return 0;
    if (!row_ids || !src_weights) {
        return -EINVAL;
    }

    const bool prefill = (is_prefill != 0);
    int64_t admitted = 0;
    uint64_t invalid = 0;

    if (cache->num_shards == 1u) {
        CacheShard& sh = cache->shards[0];
        std::lock_guard<std::mutex> lk(sh.mu);
        for (uint32_t k = 0; k < n_rows; ++k) {
            const int64_t rid = row_ids[k];
            if (rid < 0 || rid > kMaxRowId) {
                invalid++;
                continue;
            }
            const uint64_t key = make_key(layer_id, rid);
            const uint64_t h = splitmix64(key);
            const uint8_t* s_ptr = src_scales ? (src_scales + static_cast<size_t>(k) * DS41_ENGRAM_SCALE_BYTES) : nullptr;
            if (sh.insert_unlocked(
                    key, h,
                    src_weights + static_cast<size_t>(k) * DS41_ENGRAM_WEIGHT_BYTES,
                    s_ptr,
                    prefill)) {
                admitted++;
            }
        }
    } else {
        for (uint32_t k = 0; k < n_rows; ++k) {
            const int64_t rid = row_ids[k];
            if (rid < 0 || rid > kMaxRowId) {
                invalid++;
                continue;
            }
            const uint64_t key = make_key(layer_id, rid);
            const uint64_t h = splitmix64(key);
            const uint8_t* s_ptr = src_scales ? (src_scales + static_cast<size_t>(k) * DS41_ENGRAM_SCALE_BYTES) : nullptr;
            CacheShard& sh = cache->shards[cache->shard_for(h)];
            std::lock_guard<std::mutex> lk(sh.mu);
            if (sh.insert_unlocked(
                    key, h,
                    src_weights + static_cast<size_t>(k) * DS41_ENGRAM_WEIGHT_BYTES,
                    s_ptr,
                    prefill)) {
                admitted++;
            }
        }
    }

    if (invalid) {
        cache->skipped_invalid.fetch_add(invalid, std::memory_order_relaxed);
    }
    return admitted;
}

int64_t ds41_engram_cache_insert_scattered(
    Ds41EngramLruCache* cache,
    uint8_t layer_id,
    uint32_t n_misses,
    const uint32_t* miss_indices,
    const int64_t* miss_row_ids,
    const uint8_t* src_weights,
    const uint8_t* src_scales,
    int is_prefill) {
    if (!cache || layer_id > DS41_ENGRAM_MAX_LAYER_ID) {
        return -EINVAL;
    }
    if (n_misses == 0) return 0;
    if (!miss_indices || !miss_row_ids || !src_weights) {
        return -EINVAL;
    }

    const bool prefill = (is_prefill != 0);
    int64_t admitted = 0;
    uint64_t invalid = 0;

    if (cache->num_shards == 1u) {
        CacheShard& sh = cache->shards[0];
        std::lock_guard<std::mutex> lk(sh.mu);
        for (uint32_t k = 0; k < n_misses; ++k) {
            const int64_t rid = miss_row_ids[k];
            if (rid < 0 || rid > kMaxRowId) {
                invalid++;
                continue;
            }
            const size_t slot_idx = static_cast<size_t>(miss_indices[k]);
            const uint64_t key = make_key(layer_id, rid);
            const uint64_t h = splitmix64(key);
            const uint8_t* s_ptr = src_scales ? (src_scales + slot_idx * DS41_ENGRAM_SCALE_BYTES) : nullptr;
            if (sh.insert_unlocked(
                    key, h,
                    src_weights + slot_idx * DS41_ENGRAM_WEIGHT_BYTES,
                    s_ptr,
                    prefill)) {
                admitted++;
            }
        }
    } else {
        for (uint32_t k = 0; k < n_misses; ++k) {
            const int64_t rid = miss_row_ids[k];
            if (rid < 0 || rid > kMaxRowId) {
                invalid++;
                continue;
            }
            const size_t slot_idx = static_cast<size_t>(miss_indices[k]);
            const uint64_t key = make_key(layer_id, rid);
            const uint64_t h = splitmix64(key);
            const uint8_t* s_ptr = src_scales ? (src_scales + slot_idx * DS41_ENGRAM_SCALE_BYTES) : nullptr;
            CacheShard& sh = cache->shards[cache->shard_for(h)];
            std::lock_guard<std::mutex> lk(sh.mu);
            if (sh.insert_unlocked(
                    key, h,
                    src_weights + slot_idx * DS41_ENGRAM_WEIGHT_BYTES,
                    s_ptr,
                    prefill)) {
                admitted++;
            }
        }
    }

    if (invalid) {
        cache->skipped_invalid.fetch_add(invalid, std::memory_order_relaxed);
    }
    return admitted;
}

int ds41_engram_cache_get_stats(
    Ds41EngramLruCache* cache,
    Ds41EngramCacheStats* out_stats) {
    if (!cache || !out_stats) return -EINVAL;
    Ds41EngramCacheStats agg{};
    agg.num_shards = cache->num_shards;
    for (uint32_t s = 0; s < cache->num_shards; ++s) {
        CacheShard& sh = cache->shards[s];
        std::lock_guard<std::mutex> lk(sh.mu);
        agg.capacity_rows += sh.cap;
        agg.probationary_rows += sh.prob_count;
        agg.protected_rows += sh.prot_count;
        agg.resident_rows += static_cast<uint64_t>(sh.prob_count) + sh.prot_count;
        agg.memory_bytes += sh.memory_bytes;
        agg.lookups += sh.lookups;
        agg.hits += sh.hits;
        agg.misses += sh.misses;
        agg.probationary_hits += sh.probationary_hits;
        agg.protected_hits += sh.protected_hits;
        agg.promotions += sh.promotions;
        agg.demotions += sh.demotions;
        agg.inserts += sh.inserts;
        agg.evictions += sh.evictions;
        agg.prefill_bypasses += sh.prefill_bypasses;
    }
    agg.skipped_invalid = cache->skipped_invalid.load(std::memory_order_relaxed);
    *out_stats = agg;
    return 0;
}

int64_t ds41_engram_cache_export_hot_keys(
    Ds41EngramLruCache* cache,
    uint8_t filter_layer_id,
    uint64_t max_keys,
    uint8_t* out_layers,
    int64_t* out_row_ids) {
    if (!cache || (max_keys > 0 && !out_row_ids)) return -EINVAL;
    uint64_t written = 0;
    const bool filter = (filter_layer_id != 0xFFu);

    // Pass 1: Protected MRU->LRU across all shards (hottest rows first).
    // Pass 2: Probationary MRU->LRU if room remains.
    for (int pass = 0; pass < 2 && written < max_keys; ++pass) {
        for (uint32_t s = 0; s < cache->num_shards && written < max_keys; ++s) {
            CacheShard& sh = cache->shards[s];
            std::lock_guard<std::mutex> lk(sh.mu);
            uint32_t cur = (pass == 0) ? sh.prot_head : sh.prob_head;
            while (cur != kInvalidSlot && written < max_keys) {
                const uint64_t k = sh.slots[cur].key;
                const uint8_t lid = key_layer(k);
                if (!filter || lid == filter_layer_id) {
                    if (out_layers) out_layers[written] = lid;
                    out_row_ids[written] = key_row(k);
                    written++;
                }
                cur = sh.slots[cur].next;
            }
        }
    }
    return static_cast<int64_t>(written);
}

}  // extern "C"
