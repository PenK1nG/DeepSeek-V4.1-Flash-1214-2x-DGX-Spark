// SPDX-License-Identifier: Apache-2.0
// DS41EPK2 v2 Binary Format Contract for DeepSeek-V4.1-Flash-1214 (TP=2 on 2x DGX Spark GB10)
//
// Shared across:
//   - tools/pack_expert_store.py
//   - csrc/e8m0_lut_unpack.cu
//   - csrc/uring_expert_io.cpp

#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define DS41EPK2_MAGIC "DS41EPK2"
#define DS41EPK2_VERSION 2u
#define DS41EPK2_PAGE_BYTES 4096u
#define DS41EPK2_TP_WORLD 2u

// Model geometry for DeepSeek-V4.1-Flash-1214 (TP=2 per-rank shards)
#define DS41EPK2_BACKBONE_LAYERS 40u
#define DS41EPK2_MTP_LAYERS 3u
#define DS41EPK2_NUM_LAYERS 43u
#define DS41EPK2_BACKBONE_EXPERTS 384u
#define DS41EPK2_MTP_EXPERTS 128u
#define DS41EPK2_TOTAL_RECORDS 15744u  // 40 * 384 + 3 * 128

// Exact TP=2 per-expert tensor dimensions (ZERO padding needed for 128x4 SfAtom!)
//   w13 = concat(w1_shard[1152, 5120], w3_shard[1152, 5120], dim=0) -> [2304, 5120] logical
//       FP4 packed: [2304, 2560] uint8 = 5,898,240 B (1,440 x 4 KiB)
//       E8M0 scale: [2304, 160]  uint8 =   368,640 B (720 x 128x4 SfAtoms)
//       Mode-2 2b:  23,040 x uint32    =    92,160 B
//   w2  = w2_shard[5120, 1152] logical
//       FP4 packed: [5120, 576]  uint8 = 2,949,120 B (720 x 4 KiB)
//       E8M0 scale: [5120, 36]   uint8 =   184,320 B (360 x 128x4 SfAtoms)
//       Mode-2 2b:  11,520 x uint32    =    46,080 B
#define DS41EPK2_W13_ROWS 2304u
#define DS41EPK2_W13_FP4_COLS 2560u
#define DS41EPK2_W13_SF_COLS 160u
#define DS41EPK2_W13_SF_ELEMS 368640u
#define DS41EPK2_W13_SF2B_U32 23040u

#define DS41EPK2_W2_ROWS 5120u
#define DS41EPK2_W2_FP4_COLS 576u
#define DS41EPK2_W2_SF_COLS 36u
#define DS41EPK2_W2_SF_ELEMS 184320u
#define DS41EPK2_W2_SF2B_U32 11520u

// Constant 4 KiB-aligned record layout: 8,990,720 B = 2,195 x 4,096 B
#define DS41EPK2_OFF_W13_FP4    0x000000u  // 5,898,240 B
#define DS41EPK2_SIZE_W13_FP4   5898240u
#define DS41EPK2_OFF_W2_FP4     0x5A0000u  // 2,949,120 B
#define DS41EPK2_SIZE_W2_FP4    2949120u
#define DS41EPK2_OFF_W13_SF2B   0x870000u  //    92,160 B
#define DS41EPK2_SIZE_W13_SF2B  92160u
#define DS41EPK2_OFF_W2_SF2B    0x886800u  //    46,080 B
#define DS41EPK2_SIZE_W2_SF2B   46080u
#define DS41EPK2_OFF_FOOTER     0x891C00u  //        64 B
#define DS41EPK2_SIZE_FOOTER    64u
#define DS41EPK2_OFF_INLINE_EXC 0x891C40u  //     5,056 B (1,264 x uint32)
#define DS41EPK2_SIZE_INLINE_EXC 5056u
#define DS41EPK2_INLINE_EXC_CAP 1264u
#define DS41EPK2_RECORD_BYTES   8990720u   // 0x893000 = 2,195 * 4096

// File-level offsets for default 15,744-record index
#define DS41EPK2_INDEX_OFFSET 4096ull
#define DS41EPK2_DATA_OFFSET  258048ull  // align_up(4096 + 15744 * 16, 4096) = 63 * 4096

// ExpertIndexEntry::flags bits
#define DS41EPK2_FLAG_HAS_OVERFLOW_EXC (1u << 0)
#define DS41EPK2_FLAG_IS_MTP           (1u << 1)
#define DS41EPK2_FLAG_IS_PRESENT       (1u << 2)
#define DS41EPK2_PHYS_ABSENT           0xFFFFFFFFu

// ExpertPackHeader::header_flags bits
#define DS41EPK2_HDR_W13_ORDER_UP_GATE (1u << 0)  // 0 = [w1(gate), w3(up)] (default), 1 = [w3, w1]
#define DS41EPK2_HDR_LAYOUT_HOT_FIRST  (1u << 1)  // 0 = (layer, cold_rank) cold-first (default), 1 = hot-first
#define DS41EPK2_HDR_PARTIAL_PACK      (1u << 2)  // 1 = partial/single-shard test pack

// File Offset 0 .. 4095 (4 KiB aligned header)
typedef struct DS41ExpertPackHeader {
    char     magic[8];          // "DS41EPK2"
    uint32_t version;           // 2
    uint32_t tp_rank;           // 0 or 1
    uint32_t tp_world;          // 2
    uint32_t num_layers;        // 40 (backbone) + 3 (MTP) = 43
    uint32_t backbone_experts;  // 384
    uint32_t mtp_experts;       // 128
    uint32_t total_records;     // 40*384 + 3*128 = 15,744
    uint32_t record_bytes;      // 8,990,720 (2,195 * 4096 B)
    uint32_t scale_mode;        // 2 = Mode-2 (2-bit SfAtom LUT + inline u32 exceptions)
    uint32_t header_flags;      // explicit 4B field aligning uint64 fields to offset 48
    uint64_t index_offset;      // 4096
    uint64_t data_offset;       // align_up(4096 + total_records * 16, 4096) = 258,048
    uint64_t overflow_exc_off;  // 0 if no overflow, else 4 KiB-aligned offset of uint32 overflow table
    uint64_t num_phys_records;  // number of physical records stored in data region (<= total_records)
    uint64_t overflow_exc_cnt;  // total uint32 elements in overflow table
    uint8_t  reserved[4008];    // zero-padded to exactly 4096 bytes
} DS41ExpertPackHeader;

// File Offset 4096 .. (16 B per logical (layer, expert) -> physical slot ordered by cold_rank)
typedef struct DS41ExpertIndexEntry {
    uint32_t phys_record_id;    // O_DIRECT offset = data_offset + (uint64_t)phys_record_id * record_bytes
    uint32_t flags;             // DS41EPK2_FLAG_*
    uint32_t overflow_offset;   // uint32 index into overflow_exc table (if flags & HAS_OVERFLOW_EXC)
    uint32_t crc32_meta;        // CRC32 over [w13_sf2b || w2_sf2b || footer || inline_exc]
} DS41ExpertIndexEntry;

// Record Offset 0x891C00 .. 0x891C3F (64 B, 64-byte aligned within 4 KiB record)
// Exception element encoding: uint32_t e = (sf_atom_idx << 8) | raw_e8m0_byte;
typedef struct DS41ExpertScaleFooter {
    uint32_t w13_lut_u32;        // 4 x uint8 E8M0 exponents packed little-endian (for __byte_perm)
    uint32_t w2_lut_u32;         // 4 x uint8 E8M0 exponents packed little-endian (for __byte_perm)
    uint16_t w13_n_exc;          // inline uint32 exception count for w13 (0..1264)
    uint16_t w2_n_exc;           // inline uint32 exception count for w2  (0..1264)
    uint8_t  scale_mode;         // 2
    uint8_t  pad0[3];            // reserved / zero
    uint32_t w13_overflow_n_exc; // overflow exception count for w13 (0 in normal checkpoints)
    uint32_t w2_overflow_n_exc;  // overflow exception count for w2  (0 in normal checkpoints)
    uint32_t record_crc32;       // optional full-record CRC32 (or 0 if disabled)
    uint8_t  pad[36];            // zero-padded to 64 bytes
} DS41ExpertScaleFooter;

#ifdef __cplusplus
static_assert(sizeof(DS41ExpertPackHeader) == 4096, "DS41ExpertPackHeader must be 4096 bytes");
static_assert(offsetof(DS41ExpertPackHeader, index_offset) == 48, "index_offset must be at byte 48");
static_assert(sizeof(DS41ExpertIndexEntry) == 16, "DS41ExpertIndexEntry must be 16 bytes");
static_assert(sizeof(DS41ExpertScaleFooter) == 64, "DS41ExpertScaleFooter must be 64 bytes");
static_assert(DS41EPK2_OFF_W13_FP4 + DS41EPK2_SIZE_W13_FP4 == DS41EPK2_OFF_W2_FP4, "w2 offset mismatch");
static_assert(DS41EPK2_OFF_W2_FP4 + DS41EPK2_SIZE_W2_FP4 == DS41EPK2_OFF_W13_SF2B, "w13_sf2b offset mismatch");
static_assert(DS41EPK2_OFF_W13_SF2B + DS41EPK2_SIZE_W13_SF2B == DS41EPK2_OFF_W2_SF2B, "w2_sf2b offset mismatch");
static_assert(DS41EPK2_OFF_W2_SF2B + DS41EPK2_SIZE_W2_SF2B == DS41EPK2_OFF_FOOTER, "footer offset mismatch");
static_assert(DS41EPK2_OFF_FOOTER + DS41EPK2_SIZE_FOOTER == DS41EPK2_OFF_INLINE_EXC, "inline_exc offset mismatch");
static_assert(DS41EPK2_OFF_INLINE_EXC + DS41EPK2_SIZE_INLINE_EXC == DS41EPK2_RECORD_BYTES, "record size mismatch");
static_assert(DS41EPK2_RECORD_BYTES % DS41EPK2_PAGE_BYTES == 0, "record must be 4 KiB aligned");
#endif

static inline uint32_t ds41_logical_record_id(uint32_t layer_id, uint32_t expert_id) {
    if (layer_id < DS41EPK2_BACKBONE_LAYERS) {
        return layer_id * DS41EPK2_BACKBONE_EXPERTS + expert_id;
    }
    return DS41EPK2_BACKBONE_LAYERS * DS41EPK2_BACKBONE_EXPERTS
         + (layer_id - DS41EPK2_BACKBONE_LAYERS) * DS41EPK2_MTP_EXPERTS
         + expert_id;
}

#ifdef __cplusplus
}  // extern "C"
#endif
