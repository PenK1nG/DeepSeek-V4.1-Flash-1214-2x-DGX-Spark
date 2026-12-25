# SPDX-License-Identifier: Apache-2.0
"""Zero-Host-Sync Cross-Session Recall, Non-Greedy Lossless Verification & 4-Level Prompt-Hash Drafting.

Architecture (v0.4.0 — Zero GPU-to-CPU Sync on Hot Decode Path):
    Stock ``CopyDrafter`` (``spark_ds41/sampling/copy_drafts.py``) searches
    strictly inside a single request's own prompt/output history.  A naive
    Python hook calling ``.cpu()`` / ``.item()`` inside ``prepare_alloc()`` or
    ``propose()`` breaks vLLM ``--async-scheduling`` pipelining (~5-7 ms/step
    stall).

    This module eliminates 100% of host-device synchronization on the decode
    path via four cooperating mechanisms:

    1. **16-Slot Pinned Memory Ring + Non-Blocking D2H Snapshots (`LAG_STEPS=3`):**
       Each step enqueues a single non-blocking 2D gather of the trailing
       ``snap_tail_len`` tokens per active slot (``~2.5 KiB``) plus
       ``total_len`` into a pre-allocated 16-slot pinned host ring and records
       a CUDA event.  CPU **never** calls ``.synchronize()``; it drains only
       events whose ``event.query() == True`` (``>= LAG_STEPS`` behind GPU).

    2. **Wide Continuation Window + TP Broadcast + Pure-Tensor ``device_merge()``:**
       CPU builds a slot-indexed wide plan table ``slot_plans[max_reqs, 2 + W]``
       (``W = 1 + omax + gamma``) storing ``(lagged_len L, valid_len, W[0..])``
       where ``W[0]`` is the anchor token at ``L - 1``.  Rank 0 copies
       ``slot_plans`` asynchronously H2D and broadcasts across TP ranks so all
       ranks observe bit-identical proposals regardless of host event polling
       skew.  GPU executes pure-tensor ``device_merge()``:
         - ``o = true_len - L``
         - Verify ``0 <= o < valid_len - 1`` AND ``W[o] == last_sampled``
         - Swap ``draft_tokens`` in-place with ``W[o + 1 : o + 1 + gamma]`` and
           ``confidences = 1.0`` (respecting stock in-request CopyDrafter hits)
         - Widen ``CopyDrafter.alloc`` in-place before async D2H delivery.
       Zero ``.cpu()``, zero ``.item()``, zero host syncs.

    3. **Non-Greedy (``temperature > 0``) Lossless Support (`SPARK_CROSS_SESSION_NONGREEDY=1`):**
       Under DSpark greedy draft sampling (``draft_logits is None``), every
       drafted token is a one-hot proposal ``q(x) = 1[x == d]`` (``log q = 0``).
       Standard speculative rejection sampling accepts ``d`` with probability
       ``p(d)`` and otherwise resamples from ``p(x) / (1 - p(d))`` for
       ``x != d``, preserving the **exact** target distribution ``p(x)`` for
       all ``temperature >= 0``.  When ``draft_logits is not None``, the guard
       fails closed to greedy-only (``temperature == 0``) automatically.

    4. **4-Level Prompt-Hash First-Token Drafting (`SPARK_CROSS_SESSION_QHASH=1`):**
       On completion, hashes full prompt + tail ``512 / 128 / 32`` tokens into
       a bounded LRU (default ``4096`` entries, optional atomic disk
       persistence via ``SPARK_CROSS_SESSION_COPY_DIR``).  On request arrival,
       probes all 4 levels on CPU to draft from token #1, with 4-token rolling
       re-alignment to re-lock onto the stored continuation after divergence.
"""

from __future__ import annotations

from array import array
from collections import OrderedDict
from dataclasses import dataclass, field
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import shutil
import struct
import sys
import threading
import time
from typing import Any, Sequence
import weakref

from .attach_ledger import increment_hook_fallback, record_hook_status

logger = logging.getLogger(__name__)

_HOOK_INSTALLED: bool = False

QHASH_LEVELS: tuple[tuple[str, int | None], ...] = (
    ("full", None),
    ("tail512", 512),
    ("tail128", 128),
    ("tail32", 32),
)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return int(raw.strip())


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return float(raw.strip())


def _sanitize_replica_id(raw: Any) -> str:
    """Restrict replica IDs strictly to ``[A-Za-z0-9_-]`` (eliminates ``.`` / ``..`` traversal)."""
    s = str(raw or "").strip()
    if not s:
        return ""
    cleaned = re.sub(r"[^A-Za-z0-9_-]", "_", s).strip("_")[:64]
    if not cleaned or cleaned in (".", ".."):
        return ""
    return cleaned


@dataclass(frozen=True)
class CrossSessionCopyConfig:
    """Configuration for zero-sync cross-session / qhash CopyDrafter recall."""

    enabled: bool = False
    nongreedy: bool = True
    qhash_enabled: bool = True
    qhash_max_entries: int = 4096
    qhash_realign_ngram: int = 4
    qhash_max_output_tokens: int = 2048
    persist_dir: str = ""
    ngram_size: int = 8
    max_entries: int = 65_536
    min_continuation: int = 6
    max_drafts: int = 31
    prior_confidence: float = 1.0
    min_expected_yield_advantage: float = 0.35
    ring_slots: int = 16
    lag_steps: int = 1
    max_offset: int = 480
    snap_tail_len: int = 64
    anchor_check_len: int = 4
    replica_id: str = ""
    peer_sync_interval_s: float = 2.0
    index_prompts: bool = True
    index_prompt_max_tokens: int = 8192
    index_prompt_head_tokens: int = 4096
    index_prompt_dedup_entries: int = 1024
    persist_debounce_s: float = 15.0

    @property
    def window_width(self) -> int:
        """Total wide-window token capacity ``anchor_check_len + max_offset + max_drafts``."""
        return max(1, int(self.anchor_check_len)) + self.max_offset + self.max_drafts

    @classmethod
    def from_env(cls) -> "CrossSessionCopyConfig":
        persist = os.environ.get("SPARK_CROSS_SESSION_COPY_DIR", "").strip()
        replica_id = _sanitize_replica_id(os.environ.get("SPARK_REPLICA_ID", ""))
        raw_max_entries = os.environ.get("SPARK_CROSS_SESSION_MAX_ENTRIES", "").strip()
        if raw_max_entries:
            max_entries = max(1024, min(262_144, int(raw_max_entries)))
        else:
            max_entries = max(
                1024, min(524_288, _env_int("SPARK_CROSS_SESSION_COPY_ENTRIES", 65_536))
            )
        return cls(
            enabled=_env_bool("SPARK_CROSS_SESSION_COPY", False),
            nongreedy=_env_bool("SPARK_CROSS_SESSION_NONGREEDY", True),
            qhash_enabled=_env_bool("SPARK_CROSS_SESSION_QHASH", True),
            qhash_max_entries=max(
                64, min(65_536, _env_int("SPARK_CROSS_SESSION_QHASH_ENTRIES", 4096))
            ),
            qhash_realign_ngram=max(
                2, min(8, _env_int("SPARK_CROSS_SESSION_QHASH_REALIGN", 4))
            ),
            qhash_max_output_tokens=max(
                64, min(8192, _env_int("SPARK_CROSS_SESSION_QHASH_MAX_OUT", 2048))
            ),
            persist_dir=persist,
            ngram_size=max(4, min(16, _env_int("SPARK_CROSS_SESSION_COPY_NGRAM", 8))),
            max_entries=max_entries,
            min_continuation=max(
                4, min(16, _env_int("SPARK_CROSS_SESSION_COPY_MIN_CONT", 6))
            ),
            max_drafts=max(
                6, min(31, _env_int("SPARK_CROSS_SESSION_COPY_MAX_DRAFTS", 31))
            ),
            prior_confidence=max(
                0.50,
                min(1.0, _env_float("SPARK_CROSS_SESSION_COPY_CONF", 1.0)),
            ),
            min_expected_yield_advantage=max(
                0.0,
                _env_float("SPARK_CROSS_SESSION_COPY_YIELD_MARGIN", 0.35),
            ),
            ring_slots=max(4, min(64, _env_int("SPARK_CROSS_SESSION_RING_SLOTS", 16))),
            lag_steps=max(0, min(12, _env_int("SPARK_CROSS_SESSION_LAG_STEPS", 1))),
            max_offset=max(8, min(1024, _env_int("SPARK_CROSS_SESSION_MAX_OFFSET", 480))),
            snap_tail_len=max(16, min(256, _env_int("SPARK_CROSS_SESSION_SNAP_TAIL", 64))),
            anchor_check_len=max(1, min(8, _env_int("SPARK_CROSS_SESSION_ANCHOR_LEN", 4))),
            replica_id=replica_id,
            peer_sync_interval_s=max(
                0.1, min(60.0, _env_float("SPARK_CROSS_SESSION_SYNC_INTERVAL_S", 2.0))
            ),
            index_prompts=_env_bool("SPARK_CROSS_SESSION_INDEX_PROMPTS", True),
            index_prompt_max_tokens=max(
                64,
                min(
                    65_536,
                    _env_int("SPARK_CROSS_SESSION_INDEX_PROMPT_MAX_TOKENS", 8192),
                ),
            ),
            index_prompt_head_tokens=max(
                0,
                min(
                    32_768,
                    _env_int("SPARK_CROSS_SESSION_INDEX_PROMPT_HEAD_TOKENS", 4096),
                ),
            ),
            index_prompt_dedup_entries=max(
                16,
                min(16_384, _env_int("SPARK_CROSS_SESSION_INDEX_PROMPT_DEDUP", 1024)),
            ),
            persist_debounce_s=max(
                0.2,
                min(300.0, _env_float("SPARK_CROSS_SESSION_PERSIST_DEBOUNCE_S", 15.0)),
            ),
        )


@dataclass
class CrossSessionCopyStats:
    """Telemetry for cross-session n-gram bank, 4-level qhash, multi-replica sync, and async ring."""

    ingested_sequences: int = 0
    ingested_ngrams: int = 0
    lookups: int = 0
    hits: int = 0
    injected_proposals: int = 0
    injected_tokens: int = 0
    resident_entries: int = 0
    qhash_records: int = 0
    qhash_probes: int = 0
    qhash_hits: int = 0
    qhash_realigns: int = 0
    qhash_resident_entries: int = 0
    ring_enqueued: int = 0
    ring_drained: int = 0
    ring_overruns: int = 0
    tp_broadcasts: int = 0
    replica_id: str = ""
    peer_sync_scans: int = 0
    peer_qhash_merged: int = 0
    peer_ngrams_merged: int = 0
    prompt_sequences_indexed: int = 0
    prompt_ngrams_indexed: int = 0
    prompt_dedup_skips: int = 0
    seed_namespaces_loaded: int = 0
    seed_entries_evicted: int = 0
    stale_gen_drops: int = 0
    binary_qhash_loads: int = 0
    binary_qhash_saves: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "ingested_sequences": self.ingested_sequences,
            "ingested_ngrams": self.ingested_ngrams,
            "lookups": self.lookups,
            "hits": self.hits,
            "hit_rate": round(self.hits / max(1, self.lookups), 4),
            "injected_proposals": self.injected_proposals,
            "injected_tokens": self.injected_tokens,
            "resident_entries": self.resident_entries,
            "qhash_records": self.qhash_records,
            "qhash_probes": self.qhash_probes,
            "qhash_hits": self.qhash_hits,
            "qhash_hit_rate": round(self.qhash_hits / max(1, self.qhash_probes), 4),
            "qhash_realigns": self.qhash_realigns,
            "qhash_resident_entries": self.qhash_resident_entries,
            "ring_enqueued": self.ring_enqueued,
            "ring_drained": self.ring_drained,
            "ring_overruns": self.ring_overruns,
            "tp_broadcasts": self.tp_broadcasts,
            "replica_id": self.replica_id,
            "peer_sync_scans": self.peer_sync_scans,
            "peer_qhash_merged": self.peer_qhash_merged,
            "peer_ngrams_merged": self.peer_ngrams_merged,
            "prompt_sequences_indexed": self.prompt_sequences_indexed,
            "prompt_ngrams_indexed": self.prompt_ngrams_indexed,
            "prompt_dedup_skips": self.prompt_dedup_skips,
            "seed_namespaces_loaded": self.seed_namespaces_loaded,
            "seed_entries_evicted": self.seed_entries_evicted,
            "stale_gen_drops": self.stale_gen_drops,
            "binary_qhash_loads": self.binary_qhash_loads,
            "binary_qhash_saves": self.binary_qhash_saves,
        }


def expected_survival_yield(confidences: Sequence[float]) -> float:
    """Compute cumulative expected accepted tokens ``sum_j prod_{m<=j} p_m``."""
    surv = 1.0
    total = 0.0
    for p in confidences:
        pc = max(0.0, min(1.0, float(p)))
        if pc <= 0.0:
            break
        surv *= pc
        total += surv
    return total


def geometric_yield(p: float, length: int) -> float:
    """Closed-form geometric yield ``sum_{j=1..length} p^j``."""
    pc = max(0.0, min(1.0, float(p)))
    if length <= 0 or pc <= 0.0:
        return 0.0
    if pc >= 1.0 - 1e-9:
        return float(length)
    return pc * (1.0 - (pc**length)) / (1.0 - pc)


# ---------------------------------------------------------------------------
# Compact Binary Recall Persistence (`DS41QHB2` & `DS41NGB2` + CRC32C)
# ---------------------------------------------------------------------------

DS41QHB2_MAGIC: bytes = b"DS41QHB2"
DS41QHB2_VERSION: int = 2
# magic(8s), version(I), num_entries(I), num_conts(I), pool_tokens(I), body_crc(I), hdr_crc(I), replica_id(32s)
DS41QHB2_HDR_STRUCT = struct.Struct("<8sIIIIII32s")
DS41QHB2_CONT_DESC_STRUCT = struct.Struct("<II")  # (pool_token_offset, token_len)
DS41QHB2_ENTRY_STRUCT = struct.Struct("<HiIId")  # (key_len, anchor, cont_idx, flags, ts)

DS41NGB2_MAGIC: bytes = b"DS41NGB2"
DS41NGB2_VERSION: int = 2
# magic(8s), version(I), ngram_size(I), num_entries(I), total_tokens(I), body_crc(I), hdr_crc(I), replica_id(32s)
DS41NGB2_HDR_STRUCT = struct.Struct("<8sIIIIII32s")

QHASH_BIN_FILENAME: str = "qhash_lru_v2.bin"
QHASH_JSON_FILENAME: str = "qhash_lru_v1.json"
NGRAMS_BIN_FILENAME: str = "ngrams_v2.bin"
NGRAMS_JSON_FILENAME: str = "ngrams_v1.json"


def _build_recall_crc32c_table() -> tuple[int, ...]:
    tbl: list[int] = []
    for i in range(256):
        c = i
        for _ in range(8):
            c = (0x82F63B78 ^ (c >> 1)) if (c & 1) else (c >> 1)
        tbl.append(c)
    return tuple(tbl)


_RECALL_CRC32C_TABLE: tuple[int, ...] = _build_recall_crc32c_table()


def _recall_crc32c(data: bytes | bytearray | memoryview) -> int:
    for mod_name in ("csrc.kv_nvme_store", "kv_nvme_store"):
        try:
            mod = __import__(mod_name, fromlist=["_crc32c_fast"])
            fn = getattr(mod, "_crc32c_fast", None)
            if callable(fn):
                return int(fn(data))
        except Exception:
            continue
    crc = 0xFFFFFFFF
    tbl = _RECALL_CRC32C_TABLE
    mv = data if isinstance(data, memoryview) else memoryview(data)
    for b in mv.cast("B"):
        crc = (crc >> 8) ^ tbl[(crc ^ b) & 0xFF]
    return (~crc) & 0xFFFFFFFF


def _atomic_write_bytes(target: Path, data: bytes, *, do_fsync: bool = False) -> int:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = (
        target.parent
        / f".{target.name}.{os.getpid()}.{threading.get_ident()}.{time.time_ns()}.tmp"
    )
    try:
        with open(tmp, "wb") as fh:
            fh.write(data)
            if do_fsync:
                fh.flush()
                os.fsync(fh.fileno())
        os.replace(tmp, target)
        return len(data)
    except Exception:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
        raise


def encode_ds41qhb2(
    entries: Sequence[tuple[str, int, Sequence[int], float]],
    *,
    replica_id: str = "",
) -> bytes:
    """Encode 4-level ``qhash`` entries into compact ``DS41QHB2`` binary with deduplicated continuation pool.

    Because each completion records 4 prompt-hash levels sharing the exact same
    output token tuple, deduplicating continuations into a single ``uint32`` pool
    shrinks a 22.5 MB ``qhash_lru_v1.json`` snapshot to ~1.5-2.8 MiB and parses
    in ~3 ms off-thread with zero JSON tokenizer overhead.
    """
    cont_to_idx: dict[tuple[int, ...], int] = {}
    cont_descs: list[bytes] = []
    pool_arr = array("I")
    entry_chunks: list[bytes] = []
    valid_entries = 0

    for k, anchor, cont_seq, ts in entries:
        if not isinstance(k, str) or not k:
            continue
        k_bytes = k.encode("utf-8")
        if len(k_bytes) > 65535:
            continue
        cont_t = cont_seq if isinstance(cont_seq, tuple) else tuple(int(x) for x in cont_seq)
        if not cont_t:
            continue
        c_idx = cont_to_idx.get(cont_t)
        if c_idx is None:
            c_idx = len(cont_descs)
            cont_to_idx[cont_t] = c_idx
            start_off = len(pool_arr)
            pool_arr.extend(int(x) & 0xFFFFFFFF for x in cont_t)
            cont_descs.append(DS41QHB2_CONT_DESC_STRUCT.pack(start_off, len(cont_t)))
        entry_chunks.append(
            DS41QHB2_ENTRY_STRUCT.pack(
                len(k_bytes),
                int(anchor),
                c_idx,
                0,
                float(ts),
            )
            + k_bytes
        )
        valid_entries += 1

    if sys.byteorder != "little":
        pool_copy = array("I", pool_arr)
        pool_copy.byteswap()
        pool_bytes = pool_copy.tobytes()
    else:
        pool_bytes = pool_arr.tobytes()

    body = b"".join(cont_descs) + pool_bytes + b"".join(entry_chunks)
    body_crc = _recall_crc32c(body) if body else 0
    rep_padded = str(replica_id or "").encode("utf-8")[:32].ljust(32, b"\x00")
    hdr_zero = DS41QHB2_HDR_STRUCT.pack(
        DS41QHB2_MAGIC,
        DS41QHB2_VERSION,
        valid_entries,
        len(cont_descs),
        len(pool_arr),
        body_crc,
        0,
        rep_padded,
    )
    hdr_crc = _recall_crc32c(hdr_zero)
    hdr_final = DS41QHB2_HDR_STRUCT.pack(
        DS41QHB2_MAGIC,
        DS41QHB2_VERSION,
        valid_entries,
        len(cont_descs),
        len(pool_arr),
        body_crc,
        hdr_crc,
        rep_padded,
    )
    return hdr_final + body


def decode_ds41qhb2(
    raw: bytes | memoryview,
    *,
    max_output_tokens: int = 8192,
    min_continuation: int = 1,
) -> list[tuple[str, int, tuple[int, ...], float]] | None:
    """Validate CRC32C and decode ``DS41QHB2`` binary -> ``[(key, anchor, cont_tuple, ts), ...]``."""
    mv = raw if isinstance(raw, memoryview) else memoryview(raw)
    if mv.nbytes < DS41QHB2_HDR_STRUCT.size:
        return None
    (
        magic,
        version,
        num_entries,
        num_conts,
        pool_tokens,
        body_crc,
        hdr_crc,
        _rep_padded,
    ) = DS41QHB2_HDR_STRUCT.unpack_from(mv, 0)
    if magic != DS41QHB2_MAGIC or version != DS41QHB2_VERSION:
        return None
    hdr_copy = bytearray(mv[: DS41QHB2_HDR_STRUCT.size])
    struct.pack_into("<I", hdr_copy, 28, 0)
    if _recall_crc32c(hdr_copy) != hdr_crc:
        return None

    body = mv[DS41QHB2_HDR_STRUCT.size :]
    if body.nbytes > 0:
        if _recall_crc32c(body) != body_crc:
            return None
    elif body_crc != 0 or num_entries != 0 or num_conts != 0 or pool_tokens != 0:
        return None

    desc_bytes = num_conts * DS41QHB2_CONT_DESC_STRUCT.size
    pool_bytes_len = pool_tokens * 4
    if body.nbytes < desc_bytes + pool_bytes_len:
        return None

    pool_arr = array("I")
    pool_arr.frombytes(body[desc_bytes : desc_bytes + pool_bytes_len])
    if sys.byteorder != "little":
        pool_arr.byteswap()

    cont_tuples: list[tuple[int, ...]] = []
    pos = 0
    for _ in range(num_conts):
        off, length = DS41QHB2_CONT_DESC_STRUCT.unpack_from(body, pos)
        pos += DS41QHB2_CONT_DESC_STRUCT.size
        if off + length > pool_tokens:
            return None
        capped_len = min(int(length), int(max_output_tokens))
        cont_tuples.append(tuple(pool_arr[off : off + capped_len]))

    pos = desc_bytes + pool_bytes_len
    out: list[tuple[str, int, tuple[int, ...], float]] = []
    ent_sz = DS41QHB2_ENTRY_STRUCT.size
    for _ in range(num_entries):
        if pos + ent_sz > body.nbytes:
            return None
        k_len, anchor, c_idx, _flags, ts = DS41QHB2_ENTRY_STRUCT.unpack_from(body, pos)
        pos += ent_sz
        if pos + k_len > body.nbytes or c_idx >= len(cont_tuples):
            return None
        try:
            key_str = bytes(body[pos : pos + k_len]).decode("utf-8")
        except UnicodeDecodeError:
            return None
        pos += k_len
        ct = cont_tuples[c_idx]
        if len(ct) >= min_continuation:
            out.append((key_str, int(anchor), ct, float(ts)))
    if pos != body.nbytes:
        return None
    return out


def encode_ds41ngb2(
    entries: Sequence[tuple[Sequence[int], Sequence[int]]],
    *,
    ngram_size: int,
    replica_id: str = "",
) -> bytes:
    """Encode ``[(ngram_key, continuation), ...]`` into compact ``DS41NGB2`` binary."""
    n = int(ngram_size)
    cont_lens = bytearray()
    tok_arr = array("I")
    valid = 0
    for kt, vt in entries:
        if len(kt) != n or not vt or len(vt) > 255:
            continue
        if any(int(x) < 0 for x in kt) or any(int(x) < 0 for x in vt):
            continue
        cont_lens.append(len(vt))
        tok_arr.extend(int(x) & 0xFFFFFFFF for x in kt)
        tok_arr.extend(int(x) & 0xFFFFFFFF for x in vt)
        valid += 1

    if sys.byteorder != "little":
        tc = array("I", tok_arr)
        tc.byteswap()
        tok_bytes = tc.tobytes()
    else:
        tok_bytes = tok_arr.tobytes()

    body = bytes(cont_lens) + tok_bytes
    body_crc = _recall_crc32c(body) if body else 0
    rep_padded = str(replica_id or "").encode("utf-8")[:32].ljust(32, b"\x00")
    hdr_zero = DS41NGB2_HDR_STRUCT.pack(
        DS41NGB2_MAGIC,
        DS41NGB2_VERSION,
        n,
        valid,
        len(tok_arr),
        body_crc,
        0,
        rep_padded,
    )
    hdr_crc = _recall_crc32c(hdr_zero)
    hdr_final = DS41NGB2_HDR_STRUCT.pack(
        DS41NGB2_MAGIC,
        DS41NGB2_VERSION,
        n,
        valid,
        len(tok_arr),
        body_crc,
        hdr_crc,
        rep_padded,
    )
    return hdr_final + body


def decode_ds41ngb2(
    raw: bytes | memoryview,
    *,
    expected_ngram_size: int,
    min_continuation: int = 1,
    max_drafts: int = 64,
) -> tuple[int, list[tuple[tuple[int, ...], tuple[int, ...]]]] | None:
    """Validate CRC32C and decode ``DS41NGB2`` binary -> ``(file_ngram_size, [(kt, vt), ...])``."""
    mv = raw if isinstance(raw, memoryview) else memoryview(raw)
    if mv.nbytes < DS41NGB2_HDR_STRUCT.size:
        return None
    (
        magic,
        version,
        file_n,
        num_entries,
        total_tokens,
        body_crc,
        hdr_crc,
        _rep_padded,
    ) = DS41NGB2_HDR_STRUCT.unpack_from(mv, 0)
    if magic != DS41NGB2_MAGIC or version != DS41NGB2_VERSION:
        return None
    hdr_copy = bytearray(mv[: DS41NGB2_HDR_STRUCT.size])
    struct.pack_into("<I", hdr_copy, 28, 0)
    if _recall_crc32c(hdr_copy) != hdr_crc:
        return None
    body = mv[DS41NGB2_HDR_STRUCT.size :]
    if body.nbytes > 0:
        if _recall_crc32c(body) != body_crc:
            return None
    elif body_crc != 0 or num_entries != 0 or total_tokens != 0:
        return None
    if int(file_n) != int(expected_ngram_size):
        return (int(file_n), [])
    if body.nbytes != num_entries + total_tokens * 4:
        return None

    lens_mv = body[:num_entries]
    tok_arr = array("I")
    tok_arr.frombytes(body[num_entries:])
    if sys.byteorder != "little":
        tok_arr.byteswap()

    out: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    n = int(file_n)
    cur = 0
    for i in range(num_entries):
        clen = int(lens_mv[i])
        if cur + n + clen > total_tokens:
            return None
        kt = tuple(tok_arr[cur : cur + n])
        vt = tuple(tok_arr[cur + n : cur + n + min(clen, int(max_drafts))])
        cur += n + clen
        if len(vt) >= min_continuation:
            out.append((kt, vt))
    if cur != total_tokens:
        return None
    return (n, out)


def _select_peer_snapshot_file(pdir: Path, bin_name: str, json_name: str) -> tuple[Path | None, tuple[int, int], bool]:
    """Select ``v2.bin`` when fresh (`mtime_ns >= v1.json`), falling back seamlessly to ``v1.json``."""
    bfile = pdir / bin_name
    jfile = pdir / json_name
    b_st = None
    j_st = None
    try:
        b_st = bfile.stat()
    except OSError:
        b_st = None
    try:
        j_st = jfile.stat()
    except OSError:
        j_st = None
    if b_st is not None and (j_st is None or int(b_st.st_mtime_ns) >= int(j_st.st_mtime_ns)):
        return bfile, (int(b_st.st_mtime_ns), int(b_st.st_size)), True
    if j_st is not None:
        return jfile, (int(j_st.st_mtime_ns), int(j_st.st_size)), False
    return None, (0, 0), False


# ---------------------------------------------------------------------------
# 4-Level Prompt-Hash (qhash) First-Token Store + Rolling Re-Alignment
# ---------------------------------------------------------------------------


def _hash_token_slice(level: str, tokens: Sequence[int]) -> str:
    h = hashlib.sha256()
    h.update(level.encode("ascii"))
    h.update(b":")
    # Pack 4-byte signed ints in bulk for speed
    buf = struct.pack(f"<{len(tokens)}i", *(int(t) for t in tokens))
    h.update(buf)
    return h.hexdigest()[:24]


def compute_qhash_keys(prompt_tokens: Sequence[int]) -> list[tuple[str, str]]:
    """Compute up to 4 hierarchical prompt hashes: full, tail512, tail128, tail32."""
    n = len(prompt_tokens)
    if n == 0:
        return []
    keys: list[tuple[str, str]] = []
    for level, tail_len in QHASH_LEVELS:
        if tail_len is None:
            keys.append((level, _hash_token_slice(level, prompt_tokens)))
        elif n >= tail_len:
            keys.append((level, _hash_token_slice(level, prompt_tokens[-tail_len:])))
    return keys


@dataclass(frozen=True)
class QHashMatch:
    """Matched first-token draft continuation from the 4-level prompt hash store."""

    level: str
    key: str
    anchor_token: int
    continuation: tuple[int, ...]


def realign_qhash_continuation(
    recent_tokens: Sequence[int],
    continuation: Sequence[int],
    *,
    realign_ngram: int = 4,
    min_remaining: int = 4,
) -> int | None:
    """Find the index right after a 4-token suffix match inside ``continuation``.

    Returns the start index in ``continuation`` of the next predicted token
    (with ``>= min_remaining`` tokens remaining), or ``None`` if no alignment.
    Searches right-to-left so the latest occurrence wins on repetitive spans.
    """
    k = max(2, int(realign_ngram))
    if len(recent_tokens) < k or len(continuation) < k + min_remaining:
        return None
    needle = tuple(int(t) for t in recent_tokens[-k:])
    limit = len(continuation) - min_remaining - k
    for idx in range(limit, -1, -1):
        matched = True
        for j in range(k):
            if int(continuation[idx + j]) != needle[j]:
                matched = False
                break
        if matched:
            return idx + k
    return None


class QHashStore:
    """Bounded thread-safe 4-level prompt-hash LRU with ``DS41QHB2`` binary persistence & CoW peer sync.

    Writes compact ``qhash_lru_v2.bin`` (``DS41QHB2``, ~1.5-2.8 MiB vs 22.5 MB JSON)
    via atomic POSIX rename, reads ``v2.bin`` first with automatic ``qhash_lru_v1.json``
    fallback, and executes off-thread Copy-on-Write shadow merges so the main
    inference thread experiences 0.00 ms stall during peer syncs.
    """

    def __init__(
        self,
        *,
        max_entries: int = 4096,
        min_continuation: int = 6,
        max_output_tokens: int = 2048,
        persist_dir: str = "",
        replica_id: str = "",
        peer_sync_interval_s: float = 2.0,
    ) -> None:
        self.max_entries = max(64, int(max_entries))
        self.min_continuation = max(1, int(min_continuation))
        self.max_output_tokens = max(32, int(max_output_tokens))
        self.persist_root: Path | None = Path(persist_dir) if persist_dir else None
        self.replica_id: str = _sanitize_replica_id(replica_id)
        self.peer_sync_interval_s = max(0.05, float(peer_sync_interval_s))
        if self.persist_root is not None:
            base_dir = (
                (self.persist_root / "replicas" / self.replica_id)
                if self.replica_id
                else self.persist_root
            )
            self.persist_path: Path | None = base_dir / QHASH_JSON_FILENAME
            self.persist_bin_path: Path | None = base_dir / QHASH_BIN_FILENAME
        else:
            self.persist_path = None
            self.persist_bin_path = None
        self._lock = threading.Lock()
        self._cow_lock = threading.Lock()
        self._mutation_epoch: int = 0
        self._live_journal: list[tuple[str, int, tuple[int, ...], float]] | None = None
        self._clear_during_cow: bool = False
        # key -> (anchor_token, continuation_tuple, updated_ts)
        self._store: OrderedDict[str, tuple[int, tuple[int, ...], float]] = OrderedDict()
        self._non_seed_keys: set[str] = set()
        self._seed_keys: dict[str, set[str]] = {}
        self._dirty_writes = 0
        self._disk_dirty = False
        self._last_peer_scan_mono = 0.0
        self._peer_file_sig: dict[str, tuple[int, int]] = {}
        self.binary_loads = 0
        self.binary_saves = 0
        if self.persist_root is not None:
            self.load_from_disk()
            # Also inherit legacy root files + existing peer replicas/seeds on startup
            if self.replica_id:
                for legacy_name in (QHASH_BIN_FILENAME, QHASH_JSON_FILENAME):
                    legacy = self.persist_root / legacy_name
                    if legacy.is_file():
                        self.load_from_disk(legacy)
                        break
            self.sync_from_peers(force=True)

    def __len__(self) -> int:
        with self._lock:
            return len(self._store)

    def clear(self) -> None:
        with self._lock:
            self._mutation_epoch += 1
            if self._live_journal is not None:
                self._clear_during_cow = True
                self._live_journal.clear()
            self._store.clear()
            self._non_seed_keys.clear()
            self._seed_keys.clear()
            self._peer_file_sig.clear()
            self._disk_dirty = False

    def record_completion(
        self,
        prompt_tokens: Sequence[int],
        output_tokens: Sequence[int],
        *,
        persist_now: bool = False,
        on_dirty: Any | None = None,
    ) -> int:
        """Record ``prompt -> output`` across all 4 prompt-hash levels (zero main-thread disk stall)."""
        if not prompt_tokens or len(output_tokens) < self.min_continuation:
            return 0
        anchor = int(prompt_tokens[-1])
        cont = tuple(
            int(t) for t in output_tokens[: self.max_output_tokens] if int(t) >= 0
        )
        if len(cont) < self.min_continuation:
            return 0
        keys = compute_qhash_keys(prompt_tokens)
        if not keys:
            return 0
        now_ts = time.time()
        with self._lock:
            self._mutation_epoch += 1
            journal = self._live_journal
            for level, key in keys:
                scoped = f"{level}:{key}"
                self._store[scoped] = (anchor, cont, now_ts)
                self._store.move_to_end(scoped)
                self._non_seed_keys.add(scoped)
                if journal is not None:
                    journal.append((scoped, anchor, cont, now_ts))
                while len(self._store) > self.max_entries:
                    ev_k, _ = self._store.popitem(last=False)
                    self._non_seed_keys.discard(ev_k)
            self._dirty_writes += 1
            if self.persist_path is not None:
                self._disk_dirty = True
            should_save_sync = self.persist_path is not None and bool(persist_now)
        if should_save_sync:
            self.save_to_disk()
        elif self.persist_path is not None and callable(on_dirty):
            on_dirty()
        return len(keys)

    def probe(self, prompt_tokens: Sequence[int]) -> QHashMatch | None:
        """Probe all 4 levels from most-specific (full) to least-specific (tail32)."""
        keys = compute_qhash_keys(prompt_tokens)
        if not keys:
            return None
        with self._lock:
            for level, key in keys:
                scoped = f"{level}:{key}"
                hit = self._store.get(scoped)
                if hit is not None:
                    self._store.move_to_end(scoped)
                    anchor, cont, _ts = hit
                    return QHashMatch(
                        level=level,
                        key=key,
                        anchor_token=anchor,
                        continuation=cont,
                    )
        return None

    def save_to_disk(
        self,
        path: Path | None = None,
        *,
        write_legacy_json: bool | None = None,
    ) -> bool:
        """Atomically persist ``DS41QHB2`` binary (plus legacy ``v1.json`` when requested)."""
        if path is None and self.persist_bin_path is None and self.persist_path is None:
            return False
        if write_legacy_json is None:
            write_legacy_json = not _env_bool("SPARK_RECALL_BINARY_ONLY", False)

        with self._lock:
            raw_items = [
                (k, anchor, cont, ts)
                for k, (anchor, cont, ts) in self._store.items()
                if k in self._non_seed_keys
            ]
            if path is None:
                self._disk_dirty = False

        if path is not None:
            if path.suffix == ".bin":
                bin_target: Path | None = path
                json_target: Path | None = None
            else:
                json_target = path
                bin_target = (
                    path.with_name(QHASH_BIN_FILENAME)
                    if path.name == QHASH_JSON_FILENAME
                    else None
                )
        else:
            bin_target = self.persist_bin_path
            json_target = self.persist_path if write_legacy_json else None

        ok_any = False
        # Write legacy JSON first (when enabled) and DS41QHB2 binary second so
        # v2.bin mtime_ns >= v1.json mtime_ns!
        if json_target is not None:
            entries_json = [
                {"k": k, "a": anchor, "c": list(cont), "t": round(ts, 3)}
                for k, anchor, cont, ts in raw_items
            ]
            try:
                _atomic_write_bytes(
                    json_target,
                    (
                        json.dumps(
                            {
                                "schema_version": 1,
                                "replica_id": self.replica_id,
                                "entries": entries_json,
                            },
                            separators=(",", ":"),
                        )
                        + "\n"
                    ).encode("utf-8"),
                )
                ok_any = True
            except OSError as exc:
                logger.debug("qhash legacy JSON save to %s skipped: %s", json_target, exc)

        if bin_target is not None:
            try:
                payload_bin = encode_ds41qhb2(raw_items, replica_id=self.replica_id)
                _atomic_write_bytes(bin_target, payload_bin)
                self.binary_saves += 1
                ok_any = True
            except OSError as exc:
                logger.debug("qhash DS41QHB2 binary save to %s skipped: %s", bin_target, exc)
        return ok_any

    def _parse_disk_entries(
        self, target: Path
    ) -> tuple[list[tuple[str, int, tuple[int, ...], float]] | None, bool]:
        """Parse either ``DS41QHB2`` binary or legacy ``qhash_lru_v1.json`` outside all locks."""
        try:
            raw_bytes = target.read_bytes()
        except OSError:
            return None, False
        if len(raw_bytes) >= 8 and raw_bytes[:8] == DS41QHB2_MAGIC:
            decoded = decode_ds41qhb2(
                raw_bytes,
                max_output_tokens=self.max_output_tokens,
                min_continuation=self.min_continuation,
            )
            if decoded is not None:
                return decoded, True
            return None, False
        if target.suffix == ".bin":
            return None, False

        try:
            raw_json = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            return None, False
        entries = raw_json.get("entries") if isinstance(raw_json, dict) else None
        if not isinstance(entries, list):
            return None, False
        parsed: list[tuple[str, int, tuple[int, ...], float]] = []
        for item in entries:
            if not isinstance(item, dict):
                continue
            k = item.get("k")
            a = item.get("a")
            c = item.get("c")
            ts_raw = item.get("t", 0.0)
            if (
                not isinstance(k, str)
                or isinstance(a, bool)
                or not isinstance(c, list)
                or len(c) < self.min_continuation
            ):
                continue
            try:
                ts = float(ts_raw)
            except (TypeError, ValueError):
                ts = 0.0
            try:
                anchor_int = int(a)
                cont_tuple = tuple(
                    int(x)
                    for x in c[: self.max_output_tokens]
                    if not isinstance(x, bool) and int(x) >= 0
                )
            except (TypeError, ValueError):
                continue
            if len(cont_tuple) >= self.min_continuation:
                parsed.append((k, anchor_int, cont_tuple, ts))
        return parsed, False

    @staticmethod
    def _apply_parsed_entries_to_maps(
        parsed: Sequence[tuple[str, int, tuple[int, ...], float]],
        store_map: OrderedDict[str, tuple[int, tuple[int, ...], float]],
        non_seed_set: set[str],
        *,
        max_entries: int,
        is_seed: bool,
        force_update: bool,
        collect_continuations: list[tuple[int, ...]] | None,
        collect_keys: set[str] | None,
    ) -> int:
        loaded = 0
        for k, anchor_int, cont_tuple, ts in parsed:
            if collect_keys is not None:
                collect_keys.add(k)
            existing = store_map.get(k)
            if is_seed:
                if k in non_seed_set:
                    if collect_continuations is not None:
                        collect_continuations.append(cont_tuple)
                    continue
                if not force_update and existing is not None and existing[2] >= ts and ts > 0.0:
                    continue
            else:
                if existing is not None and k in non_seed_set and existing[2] >= ts and ts > 0.0:
                    continue
                non_seed_set.add(k)
            store_map[k] = (anchor_int, cont_tuple, ts)
            store_map.move_to_end(k)
            while len(store_map) > max_entries:
                ev_k, _ = store_map.popitem(last=False)
                non_seed_set.discard(ev_k)
            loaded += 1
            if collect_continuations is not None:
                collect_continuations.append(cont_tuple)
        return loaded

    def load_from_disk(
        self,
        path: Path | None = None,
        *,
        collect_continuations: list[tuple[int, ...]] | None = None,
        is_seed: bool = False,
        force_update: bool = False,
        collect_keys: set[str] | None = None,
    ) -> int:
        candidates: list[Path] = []
        if path is None:
            if self.persist_root is not None:
                base_dir = (
                    (self.persist_root / "replicas" / self.replica_id)
                    if self.replica_id
                    else self.persist_root
                )
                chosen, _sig, _is_bin = _select_peer_snapshot_file(
                    base_dir, QHASH_BIN_FILENAME, QHASH_JSON_FILENAME
                )
                if chosen is not None:
                    candidates.append(chosen)
                    if chosen.name == QHASH_BIN_FILENAME and (base_dir / QHASH_JSON_FILENAME).is_file():
                        candidates.append(base_dir / QHASH_JSON_FILENAME)
        else:
            if path.name == QHASH_JSON_FILENAME:
                chosen, _sig, _is_bin = _select_peer_snapshot_file(
                    path.parent, QHASH_BIN_FILENAME, QHASH_JSON_FILENAME
                )
                if chosen is not None:
                    candidates.append(chosen)
                    if chosen != path and path.is_file():
                        candidates.append(path)
            elif path.is_file():
                candidates.append(path)

        parsed = None
        used_bin = False
        for cand in candidates:
            parsed, used_bin = self._parse_disk_entries(cand)
            if parsed is not None:
                break
        if parsed is None:
            return 0
        if used_bin:
            self.binary_loads += 1

        # Off-lock Copy-on-Write build + incremental live mutation journal replay
        # (never runs large merges inside reader _lock!)
        with self._cow_lock:
            with self._lock:
                self._clear_during_cow = False
                self._live_journal = []
                shadow_store = OrderedDict(self._store)
                shadow_non_seed = set(self._non_seed_keys)

            conts_tmp: list[tuple[int, ...]] | None = (
                [] if collect_continuations is not None else None
            )
            keys_tmp: set[str] | None = set() if collect_keys is not None else None
            try:
                loaded = self._apply_parsed_entries_to_maps(
                    parsed,
                    shadow_store,
                    shadow_non_seed,
                    max_entries=self.max_entries,
                    is_seed=is_seed,
                    force_update=force_update,
                    collect_continuations=conts_tmp,
                    collect_keys=keys_tmp,
                )
                # Drain any concurrent live completions off-lock in bounded O(K) rounds
                for _round in range(3):
                    with self._lock:
                        if self._clear_during_cow:
                            self._live_journal = None
                            self._clear_during_cow = False
                            return 0
                        pending_j = list(self._live_journal or ())
                        if not pending_j:
                            self._store = shadow_store
                            self._non_seed_keys = shadow_non_seed
                            self._live_journal = None
                            self._mutation_epoch += 1
                            pending_j = []
                            break
                        assert self._live_journal is not None
                        self._live_journal.clear()
                    for jk, ja, jc, jts in pending_j:
                        shadow_store[jk] = (ja, jc, jts)
                        shadow_store.move_to_end(jk)
                        shadow_non_seed.add(jk)
                        while len(shadow_store) > self.max_entries:
                            ev_k, _ = shadow_store.popitem(last=False)
                            shadow_non_seed.discard(ev_k)
                else:
                    with self._lock:
                        if not self._clear_during_cow:
                            for jk, ja, jc, jts in self._live_journal or ():
                                shadow_store[jk] = (ja, jc, jts)
                                shadow_store.move_to_end(jk)
                                shadow_non_seed.add(jk)
                                while len(shadow_store) > self.max_entries:
                                    ev_k, _ = shadow_store.popitem(last=False)
                                    shadow_non_seed.discard(ev_k)
                            self._store = shadow_store
                            self._non_seed_keys = shadow_non_seed
                            self._mutation_epoch += 1
                        self._live_journal = None
                        self._clear_during_cow = False
            finally:
                with self._lock:
                    self._live_journal = None
                    self._clear_during_cow = False

        if collect_continuations is not None and conts_tmp:
            collect_continuations.extend(conts_tmp)
        if collect_keys is not None and keys_tmp:
            collect_keys.update(keys_tmp)
        return loaded

    @staticmethod
    def _evict_seed_keys_in_maps(
        seed_name: str,
        keep_keys: set[str],
        store_map: OrderedDict[str, tuple[int, tuple[int, ...], float]],
        non_seed_set: set[str],
        seed_keys_map: dict[str, set[str]],
    ) -> int:
        old_keys = seed_keys_map.get(seed_name)
        if not old_keys:
            if keep_keys:
                seed_keys_map[seed_name] = keep_keys
            else:
                seed_keys_map.pop(seed_name, None)
            return 0
        removed = old_keys - keep_keys
        evicted = 0
        if removed:
            for k in removed:
                if k in non_seed_set:
                    continue
                if any(
                    other_name != seed_name and k in other_keys
                    for other_name, other_keys in seed_keys_map.items()
                ):
                    continue
                if store_map.pop(k, None) is not None:
                    evicted += 1
        if keep_keys:
            seed_keys_map[seed_name] = keep_keys
        else:
            seed_keys_map.pop(seed_name, None)
        return evicted

    def _evict_seed_keys_locked(self, seed_name: str, keep_keys: set[str]) -> int:
        return self._evict_seed_keys_in_maps(
            seed_name, keep_keys, self._store, self._non_seed_keys, self._seed_keys
        )

    def sync_from_peers(
        self,
        *,
        force: bool = False,
        collect_continuations: list[tuple[int, ...]] | None = None,
        collect_seed_continuations: dict[str, list[tuple[int, ...]]] | None = None,
        evicted_out: list[int] | None = None,
    ) -> tuple[bool, int]:
        """Scan ``<persist_dir>/replicas/*/qhash_lru_v2.bin`` (or ``v1.json``) off-lock via CoW swap."""
        if self.persist_root is None:
            return False, 0
        now_m = time.monotonic()
        if not force and (now_m - self._last_peer_scan_mono) < self.peer_sync_interval_s:
            return False, 0
        self._last_peer_scan_mono = now_m
        replicas_dir = self.persist_root / "replicas"

        # Phase 1: Stat & decode all changed peer/seed files COMPLETELY OUTSIDE _lock!
        parsed_jobs: list[
            tuple[str, str, tuple[int, int], bool, list[tuple[str, int, tuple[int, ...], float]]]
        ] = []
        seen_dirs: set[str] = set()
        seen_seed_dirs: set[str] = set()
        if replicas_dir.is_dir():
            try:
                peer_dirs = sorted(replicas_dir.iterdir())
            except OSError:
                return True, 0
            for pdir in peer_dirs:
                if not pdir.is_dir():
                    continue
                is_seed = pdir.name.startswith(SEED_DIR_PREFIX)
                if not is_seed and self.replica_id and pdir.name == self.replica_id:
                    continue
                qfile, sig, is_bin = _select_peer_snapshot_file(
                    pdir, QHASH_BIN_FILENAME, QHASH_JSON_FILENAME
                )
                if qfile is None:
                    continue
                dir_key = str(pdir)
                file_sig = (sig[0], sig[1] ^ (1 if is_bin else 0))
                seen_dirs.add(dir_key)
                if is_seed:
                    seen_seed_dirs.add(pdir.name)
                if not force and self._peer_file_sig.get(dir_key) == file_sig:
                    continue
                parsed, used_bin = self._parse_disk_entries(qfile)
                if parsed is None and is_bin and (pdir / QHASH_JSON_FILENAME).is_file():
                    j_path = pdir / QHASH_JSON_FILENAME
                    try:
                        jst = j_path.stat()
                        file_sig = (int(jst.st_mtime_ns), int(jst.st_size))
                    except OSError:
                        pass
                    parsed, used_bin = self._parse_disk_entries(j_path)
                if parsed is None:
                    continue
                if used_bin:
                    self.binary_loads += 1
                parsed_jobs.append((dir_key, pdir.name, file_sig, is_seed, parsed))

        for stale_d in list(self._peer_file_sig):
            if stale_d not in seen_dirs:
                del self._peer_file_sig[stale_d]

        # Fast-path if no files changed and no seed directory disappeared
        with self._lock:
            has_deleted_seed = any(s not in seen_seed_dirs for s in self._seed_keys)
        if not parsed_jobs and not has_deleted_seed:
            if evicted_out is not None:
                evicted_out.append(0)
            return True, 0

        # Phase 2: Build shadow Copy-on-Write maps outside _lock, then swap atomically!
        def _apply_all(
            store_m: OrderedDict[str, tuple[int, tuple[int, ...], float]],
            non_seed_m: set[str],
            seed_m: dict[str, set[str]],
        ) -> tuple[
            int,
            int,
            list[tuple[int, ...]],
            dict[str, list[tuple[int, ...]]],
        ]:
            merged_cnt = 0
            evicted_cnt = 0
            p_conts: list[tuple[int, ...]] = []
            s_conts_map: dict[str, list[tuple[int, ...]]] = {}
            for _dkey, pname, _fsig, is_s, entries_list in parsed_jobs:
                if is_s:
                    new_k: set[str] = set()
                    sc: list[tuple[int, ...]] = []
                    merged_cnt += self._apply_parsed_entries_to_maps(
                        entries_list,
                        store_m,
                        non_seed_m,
                        max_entries=self.max_entries,
                        is_seed=True,
                        force_update=True,
                        collect_continuations=sc,
                        collect_keys=new_k,
                    )
                    evicted_cnt += self._evict_seed_keys_in_maps(
                        pname, new_k, store_m, non_seed_m, seed_m
                    )
                    s_conts_map[pname] = sc
                else:
                    merged_cnt += self._apply_parsed_entries_to_maps(
                        entries_list,
                        store_m,
                        non_seed_m,
                        max_entries=self.max_entries,
                        is_seed=False,
                        force_update=False,
                        collect_continuations=p_conts,
                        collect_keys=None,
                    )
            for sname in list(seed_m):
                if sname not in seen_seed_dirs:
                    evicted_cnt += self._evict_seed_keys_in_maps(
                        sname, set(), store_m, non_seed_m, seed_m
                    )
                    s_conts_map[sname] = []
            return merged_cnt, evicted_cnt, p_conts, s_conts_map

        with self._cow_lock:
            with self._lock:
                self._clear_during_cow = False
                self._live_journal = []
                shadow_store = OrderedDict(self._store)
                shadow_non_seed = set(self._non_seed_keys)
                shadow_seeds = {k: set(v) for k, v in self._seed_keys.items()}

            try:
                merged, evicted_total, peer_c, seed_c_map = _apply_all(
                    shadow_store, shadow_non_seed, shadow_seeds
                )
                for _round in range(3):
                    with self._lock:
                        if self._clear_during_cow:
                            self._live_journal = None
                            self._clear_during_cow = False
                            return True, 0
                        pending_j = list(self._live_journal or ())
                        if not pending_j:
                            self._store = shadow_store
                            self._non_seed_keys = shadow_non_seed
                            self._seed_keys = shadow_seeds
                            self._live_journal = None
                            self._mutation_epoch += 1
                            break
                        assert self._live_journal is not None
                        self._live_journal.clear()
                    for jk, ja, jc, jts in pending_j:
                        shadow_store[jk] = (ja, jc, jts)
                        shadow_store.move_to_end(jk)
                        shadow_non_seed.add(jk)
                        while len(shadow_store) > self.max_entries:
                            ev_k, _ = shadow_store.popitem(last=False)
                            shadow_non_seed.discard(ev_k)
                else:
                    with self._lock:
                        if not self._clear_during_cow:
                            for jk, ja, jc, jts in self._live_journal or ():
                                shadow_store[jk] = (ja, jc, jts)
                                shadow_store.move_to_end(jk)
                                shadow_non_seed.add(jk)
                                while len(shadow_store) > self.max_entries:
                                    ev_k, _ = shadow_store.popitem(last=False)
                                    shadow_non_seed.discard(ev_k)
                            self._store = shadow_store
                            self._non_seed_keys = shadow_non_seed
                            self._seed_keys = shadow_seeds
                            self._mutation_epoch += 1
                        self._live_journal = None
                        self._clear_during_cow = False
            finally:
                with self._lock:
                    self._live_journal = None
                    self._clear_during_cow = False

        for dkey, _pname, fsig, _is_s, _entries in parsed_jobs:
            self._peer_file_sig[dkey] = fsig
        if collect_continuations is not None and peer_c:
            collect_continuations.extend(peer_c)
        if collect_seed_continuations is not None and seed_c_map:
            collect_seed_continuations.update(seed_c_map)
        if evicted_out is not None:
            evicted_out.append(evicted_total)
        return True, merged


# ---------------------------------------------------------------------------
# Cross-Session Rolling N-Gram Bank + Wide Chain Lookup
# ---------------------------------------------------------------------------


_ACTIVE_BANKS: "weakref.WeakSet[CrossSessionCopyBank]" = weakref.WeakSet()


def _reset_banks_after_fork() -> None:
    for b in list(_ACTIVE_BANKS):
        b._on_fork_in_child()


if hasattr(os, "register_at_fork"):
    try:
        os.register_at_fork(after_in_child=_reset_banks_after_fork)
    except Exception:
        pass


class CrossSessionCopyBank:
    """Bounded thread-safe host-RAM LRU index mapping ``ngram`` -> ``continuation`` + 4-level qhash."""

    def __init__(self, config: CrossSessionCopyConfig | None = None) -> None:
        self.config = config or CrossSessionCopyConfig.from_env()
        self._lock = threading.Lock()
        self._sync_io_lock = threading.Lock()
        self._bank_epoch: int = 0
        self._live_ng_journal: list[tuple[tuple[int, ...], tuple[int, ...]]] | None = None
        self._clear_ng_during_cow: bool = False
        self._bank: OrderedDict[tuple[int, ...], tuple[int, ...]] = OrderedDict()
        self._non_seed_ngram_keys: set[tuple[int, ...]] = set()
        self._seed_ngram_keys: dict[str, set[tuple[int, ...]]] = {}
        self._peer_ng_sig: dict[str, tuple[int, int]] = {}
        self._indexed_prompt_hashes: OrderedDict[str, None] = OrderedDict()
        self._ngrams_disk_dirty: bool = False
        self._last_disk_flush_mono: float = time.monotonic()
        self._last_ledger_pub_mono: float = 0.0
        self._bg_lock = threading.Lock()
        self._bg_stop = threading.Event()
        self._bg_wakeup = threading.Event()
        self._bg_thread: threading.Thread | None = None
        self._owner_pid: int = os.getpid()

        self.stats = CrossSessionCopyStats(replica_id=self.config.replica_id)
        self.qhash = QHashStore(
            max_entries=self.config.qhash_max_entries,
            min_continuation=self.config.min_continuation,
            max_output_tokens=self.config.qhash_max_output_tokens,
            persist_dir=self.config.persist_dir,
            replica_id=self.config.replica_id,
            peer_sync_interval_s=self.config.peer_sync_interval_s,
        )
        self.stats.qhash_resident_entries = len(self.qhash)
        self.stats.binary_qhash_loads = self.qhash.binary_loads
        self.stats.binary_qhash_saves = self.qhash.binary_saves
        _ACTIVE_BANKS.add(self)
        # Seed rolling n-gram bank from any peer/seed snapshots on startup
        if self.config.persist_dir:
            self.sync_from_peers(force=True)

    def _on_fork_in_child(self) -> None:
        self._owner_pid = os.getpid()
        self._lock = threading.Lock()
        self._sync_io_lock = threading.Lock()
        self._bg_lock = threading.Lock()
        self._bg_stop = threading.Event()
        self._bg_wakeup = threading.Event()
        self._bg_thread = None
        self._live_ng_journal = None
        self._clear_ng_during_cow = False
        self.qhash._lock = threading.Lock()
        self.qhash._cow_lock = threading.Lock()
        self.qhash._live_journal = None
        self.qhash._clear_during_cow = False

    def _ensure_bg_sync_started(self) -> None:
        """Lazily spawn ``spark-recall-sync`` daemon thread on runtime activity (never at import)."""
        if not self.config.persist_dir:
            return
        if os.getpid() != self._owner_pid:
            self._on_fork_in_child()
        th = self._bg_thread
        if th is not None and th.is_alive():
            return
        with self._bg_lock:
            if self._bg_stop.is_set():
                return
            th = self._bg_thread
            if th is not None and th.is_alive():
                return
            worker = threading.Thread(
                target=self._bg_sync_loop,
                name="spark-recall-sync",
                daemon=True,
            )
            self._bg_thread = worker
            worker.start()

    def _notify_disk_dirty(self) -> None:
        if not self.config.persist_dir:
            return
        self._ensure_bg_sync_started()
        self._bg_wakeup.set()

    def _publish_ledger_stats(self, *, force: bool = False) -> None:
        now = time.monotonic()
        if not force and (now - self._last_ledger_pub_mono) < 2.0:
            return
        self._last_ledger_pub_mono = now
        try:
            record_hook_status(
                "cross_session_copy_hook",
                "on" if self.config.enabled else "idle",
                detail={
                    "enabled": self.config.enabled,
                    "persist_dir_configured": bool(self.config.persist_dir),
                    "replica_id": self.config.replica_id,
                    "bank_stats": self.stats.as_dict(),
                },
                flush=False,
            )
        except Exception:
            pass

    def _bg_sync_loop(self) -> None:
        poll_s = max(0.1, min(5.0, float(self.config.peer_sync_interval_s)))
        debounce_s = max(0.2, float(self.config.persist_debounce_s))
        while not self._bg_stop.is_set():
            self._bg_wakeup.wait(timeout=poll_s)
            self._bg_wakeup.clear()
            if self._bg_stop.is_set():
                break
            try:
                self.sync_from_peers(force=False)
                now = time.monotonic()
                if (now - self._last_disk_flush_mono) >= debounce_s:
                    if self.qhash._disk_dirty:
                        self.qhash.save_to_disk(write_legacy_json=False)
                        self.stats.binary_qhash_saves = self.qhash.binary_saves
                    if self._ngrams_disk_dirty:
                        self._ngrams_disk_dirty = False
                        self.save_ngrams_to_disk(write_legacy_json=False)
                    self._last_disk_flush_mono = now
                self._publish_ledger_stats(force=False)
            except Exception:
                logger.debug("Background spark-recall-sync tick error", exc_info=True)

    def close(self) -> None:
        """Stop background ``spark-recall-sync`` daemon thread cleanly."""
        self._bg_stop.set()
        self._bg_wakeup.set()
        with self._bg_lock:
            th = self._bg_thread
            self._bg_thread = None
        if th is not None and th.is_alive() and th is not threading.current_thread():
            th.join(timeout=2.0)

    def _evict_seed_ngrams_locked(
        self, source_id: str, keep_keys: set[tuple[int, ...]]
    ) -> int:
        old_keys = self._seed_ngram_keys.get(source_id)
        if not old_keys:
            if keep_keys:
                self._seed_ngram_keys[source_id] = keep_keys
            else:
                self._seed_ngram_keys.pop(source_id, None)
            return 0
        removed = old_keys - keep_keys
        evicted = 0
        if removed:
            for kt in removed:
                if kt in self._non_seed_ngram_keys:
                    continue
                if any(
                    other_src != source_id and kt in other_keys
                    for other_src, other_keys in self._seed_ngram_keys.items()
                ):
                    continue
                if self._bank.pop(kt, None) is not None:
                    evicted += 1
        if keep_keys:
            self._seed_ngram_keys[source_id] = keep_keys
        else:
            self._seed_ngram_keys.pop(source_id, None)
        return evicted

    def _replace_seed_ngrams(
        self,
        source_id: str,
        entries: Sequence[tuple[tuple[int, ...], tuple[int, ...]]],
    ) -> int:
        new_keys: set[tuple[int, ...]] = set()
        added = 0
        with self._lock:
            self._bank_epoch += 1
            for kt, vt in entries:
                new_keys.add(kt)
                if kt in self._non_seed_ngram_keys:
                    continue
                prev = self._bank.get(kt)
                if prev != vt:
                    self._bank[kt] = vt
                    self._bank.move_to_end(kt)
                    added += 1
                    while len(self._bank) > self.config.max_entries:
                        ev_k, _ = self._bank.popitem(last=False)
                        self._non_seed_ngram_keys.discard(ev_k)
            evicted = self._evict_seed_ngrams_locked(source_id, new_keys)
            self.stats.seed_entries_evicted += evicted
            self.stats.resident_entries = len(self._bank)
        return added

    def _extract_ngram_pairs(
        self, token_ids: Sequence[int], *, stride: int = 1
    ) -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
        n = self.config.ngram_size
        min_c = self.config.min_continuation
        max_c = self.config.max_drafts
        seq_len = len(token_ids)
        if seq_len < n + min_c:
            return []
        toks = [int(t) for t in token_ids]
        step = max(1, int(stride))
        out: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
        for start in range(0, seq_len - n - min_c + 1, step):
            key = tuple(toks[start : start + n])
            if any(t < 0 for t in key):
                continue
            cont = tuple(toks[start + n : min(seq_len, start + n + max_c)])
            if len(cont) < min_c or any(t < 0 for t in cont):
                continue
            out.append((key, cont))
        return out

    def sync_from_peers(self, *, force: bool = False) -> int:
        """Pull new peer replica & ``seed-<ns>`` ``qhash`` + continuation n-grams (thread-safe CoW)."""
        if not self.config.persist_dir:
            return 0
        with self._sync_io_lock:
            peer_conts: list[tuple[int, ...]] = []
            seed_conts_map: dict[str, list[tuple[int, ...]]] = {}
            q_evicted: list[int] = []
            did_scan, merged_q = self.qhash.sync_from_peers(
                force=force,
                collect_continuations=peer_conts,
                collect_seed_continuations=seed_conts_map,
                evicted_out=q_evicted,
            )
            self.stats.binary_qhash_loads = self.qhash.binary_loads
            self.stats.binary_qhash_saves = self.qhash.binary_saves
            if not did_scan:
                return 0
            self.stats.peer_sync_scans += 1
            if merged_q > 0:
                self.stats.peer_qhash_merged += merged_q
            if q_evicted:
                self.stats.seed_entries_evicted += sum(q_evicted)
            self.stats.qhash_resident_entries = len(self.qhash)
            # Deduplicate live peer continuations before ingesting into the rolling bank
            seen_c: set[tuple[int, ...]] = set()
            ng_added = 0
            for cont in peer_conts:
                if cont in seen_c:
                    continue
                seen_c.add(cont)
                ng_added += self.ingest_tokens(cont, stride=1)
            # Track seed qhash-derived n-grams per seed namespace so removal evicts cleanly
            for seed_name, conts in seed_conts_map.items():
                seen_sc: set[tuple[int, ...]] = set()
                pairs: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
                for cont in conts:
                    if cont in seen_sc:
                        continue
                    seen_sc.add(cont)
                    pairs.extend(self._extract_ngram_pairs(cont, stride=1))
                ng_added += self._replace_seed_ngrams(f"{seed_name}:qhash", pairs)
            # Also merge peer & seed standalone n-gram snapshots (handling updates/deletions)
            ng_added += self._load_peer_ngrams(force=force)
            if ng_added > 0:
                self.stats.peer_ngrams_merged += ng_added
            with self._lock:
                ng_seeds = {src.split(":", 1)[0] for src in self._seed_ngram_keys}
            self.stats.seed_namespaces_loaded = len(ng_seeds | set(self.qhash._seed_keys))
            return merged_q + ng_added

    def save_ngrams_to_disk(
        self,
        *,
        max_snapshot_entries: int = 2048,
        write_legacy_json: bool | None = None,
    ) -> bool:
        """Atomically persist top recent n-gram continuations (``DS41NGB2`` + optional legacy JSON)."""
        if not self.config.persist_dir:
            return False
        if write_legacy_json is None:
            write_legacy_json = not _env_bool("SPARK_RECALL_BINARY_ONLY", False)
        root = Path(self.config.persist_dir)
        base_dir = (
            (root / "replicas" / self.config.replica_id)
            if self.config.replica_id
            else root
        )
        json_target = base_dir / NGRAMS_JSON_FILENAME
        bin_target = base_dir / NGRAMS_BIN_FILENAME
        with self._lock:
            live_items = [
                (k, v) for k, v in self._bank.items() if k in self._non_seed_ngram_keys
            ]
            items = live_items[-max(1, int(max_snapshot_entries)) :]
            self._ngrams_disk_dirty = False

        ok_any = False
        if write_legacy_json:
            rows = [[list(k), list(v)] for k, v in items]
            try:
                _atomic_write_bytes(
                    json_target,
                    (
                        json.dumps(
                            {
                                "schema_version": 1,
                                "replica_id": self.config.replica_id,
                                "ngram_size": self.config.ngram_size,
                                "entries": rows,
                            },
                            separators=(",", ":"),
                        )
                        + "\n"
                    ).encode("utf-8"),
                )
                ok_any = True
            except OSError:
                pass
        try:
            bin_bytes = encode_ds41ngb2(
                items,
                ngram_size=self.config.ngram_size,
                replica_id=self.config.replica_id,
            )
            _atomic_write_bytes(bin_target, bin_bytes)
            ok_any = True
        except OSError:
            pass
        return ok_any

    def _parse_peer_ngrams_file(
        self, nfile: Path
    ) -> tuple[int, list[tuple[tuple[int, ...], tuple[int, ...]]]] | None:
        try:
            raw_bytes = nfile.read_bytes()
        except OSError:
            return None
        if len(raw_bytes) >= 8 and raw_bytes[:8] == DS41NGB2_MAGIC:
            return decode_ds41ngb2(
                raw_bytes,
                expected_ngram_size=self.config.ngram_size,
                min_continuation=self.config.min_continuation,
                max_drafts=self.config.max_drafts,
            )
        if nfile.suffix == ".bin":
            return None
        try:
            raw = json.loads(raw_bytes.decode("utf-8"))
            file_ngram_size = int(raw.get("ngram_size", 0)) if isinstance(raw, dict) else 0
        except (UnicodeDecodeError, ValueError, TypeError):
            return None
        if not isinstance(raw, dict):
            return None
        if file_ngram_size != self.config.ngram_size:
            return (file_ngram_size, [])
        entries = raw.get("entries")
        parsed_pairs: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
        if isinstance(entries, list):
            for pair in entries:
                if not isinstance(pair, list) or len(pair) != 2:
                    continue
                k_raw, v_raw = pair
                if not isinstance(k_raw, list) or not isinstance(v_raw, list):
                    continue
                if len(k_raw) != self.config.ngram_size or len(v_raw) < self.config.min_continuation:
                    continue
                if any(isinstance(x, bool) for x in k_raw) or any(
                    isinstance(x, bool) for x in v_raw[: self.config.max_drafts]
                ):
                    continue
                try:
                    kt = tuple(int(x) for x in k_raw)
                    vt = tuple(int(x) for x in v_raw[: self.config.max_drafts])
                except (TypeError, ValueError):
                    continue
                if any(t < 0 for t in kt) or any(t < 0 for t in vt):
                    continue
                parsed_pairs.append((kt, vt))
        return (file_ngram_size, parsed_pairs)

    def _load_peer_ngrams(self, *, force: bool = False) -> int:
        if not self.config.persist_dir:
            return 0
        replicas_dir = Path(self.config.persist_dir) / "replicas"
        added = 0
        seen_dirs: set[str] = set()
        seen_seed_sources: set[str] = set()
        if replicas_dir.is_dir():
            try:
                peer_dirs = sorted(replicas_dir.iterdir())
            except OSError:
                return 0
            for pdir in peer_dirs:
                if not pdir.is_dir():
                    continue
                is_seed = pdir.name.startswith(SEED_DIR_PREFIX)
                if not is_seed and self.config.replica_id and pdir.name == self.config.replica_id:
                    continue
                nfile, sig, is_bin = _select_peer_snapshot_file(
                    pdir, NGRAMS_BIN_FILENAME, NGRAMS_JSON_FILENAME
                )
                if nfile is None:
                    continue
                dir_key = str(pdir)
                file_sig = (sig[0], sig[1] ^ (1 if is_bin else 0))
                seen_dirs.add(dir_key)
                source_id = f"{pdir.name}:ngrams"
                if is_seed:
                    seen_seed_sources.add(source_id)
                if not force and self._peer_ng_sig.get(dir_key) == file_sig:
                    continue
                decoded = self._parse_peer_ngrams_file(nfile)
                if decoded is None and is_bin and (pdir / NGRAMS_JSON_FILENAME).is_file():
                    j_path = pdir / NGRAMS_JSON_FILENAME
                    try:
                        jst = j_path.stat()
                        file_sig = (int(jst.st_mtime_ns), int(jst.st_size))
                    except OSError:
                        pass
                    decoded = self._parse_peer_ngrams_file(j_path)
                if decoded is None:
                    continue
                file_ngram_size, parsed_pairs = decoded
                if file_ngram_size != self.config.ngram_size:
                    if is_seed:
                        added += self._replace_seed_ngrams(source_id, ())
                    self._peer_ng_sig[dir_key] = file_sig
                    continue
                if is_seed:
                    added += self._replace_seed_ngrams(source_id, parsed_pairs)
                elif parsed_pairs:
                    # Off-lock Copy-on-Write merge + incremental live journal replay
                    with self._lock:
                        self._clear_ng_during_cow = False
                        self._live_ng_journal = []
                        shadow_bank = OrderedDict(self._bank)
                        shadow_non_seed = set(self._non_seed_ngram_keys)
                    batch_added = 0
                    try:
                        for kt, vt in parsed_pairs:
                            if kt not in shadow_bank or kt not in shadow_non_seed:
                                shadow_bank[kt] = vt
                                shadow_bank.move_to_end(kt)
                                shadow_non_seed.add(kt)
                                batch_added += 1
                                while len(shadow_bank) > self.config.max_entries:
                                    ev_k, _ = shadow_bank.popitem(last=False)
                                    shadow_non_seed.discard(ev_k)
                        for _round in range(3):
                            with self._lock:
                                if self._clear_ng_during_cow:
                                    self._live_ng_journal = None
                                    self._clear_ng_during_cow = False
                                    batch_added = 0
                                    break
                                pending_ng = list(self._live_ng_journal or ())
                                if not pending_ng:
                                    self._bank = shadow_bank
                                    self._non_seed_ngram_keys = shadow_non_seed
                                    self._live_ng_journal = None
                                    self._bank_epoch += 1
                                    self.stats.resident_entries = len(self._bank)
                                    break
                                assert self._live_ng_journal is not None
                                self._live_ng_journal.clear()
                            for lkt, lvt in pending_ng:
                                shadow_bank[lkt] = lvt
                                shadow_bank.move_to_end(lkt)
                                shadow_non_seed.add(lkt)
                                while len(shadow_bank) > self.config.max_entries:
                                    ev_k, _ = shadow_bank.popitem(last=False)
                                    shadow_non_seed.discard(ev_k)
                        else:
                            with self._lock:
                                if not self._clear_ng_during_cow:
                                    for lkt, lvt in self._live_ng_journal or ():
                                        shadow_bank[lkt] = lvt
                                        shadow_bank.move_to_end(lkt)
                                        shadow_non_seed.add(lkt)
                                        while len(shadow_bank) > self.config.max_entries:
                                            ev_k, _ = shadow_bank.popitem(last=False)
                                            shadow_non_seed.discard(ev_k)
                                    self._bank = shadow_bank
                                    self._non_seed_ngram_keys = shadow_non_seed
                                    self._bank_epoch += 1
                                    self.stats.resident_entries = len(self._bank)
                                self._live_ng_journal = None
                                self._clear_ng_during_cow = False
                    finally:
                        with self._lock:
                            self._live_ng_journal = None
                            self._clear_ng_during_cow = False
                    added += batch_added
                self._peer_ng_sig[dir_key] = file_sig

        for stale_d in list(self._peer_ng_sig):
            if stale_d not in seen_dirs:
                del self._peer_ng_sig[stale_d]
        with self._lock:
            for src in list(self._seed_ngram_keys):
                if src.endswith(":ngrams") and src not in seen_seed_sources:
                    evicted = self._evict_seed_ngrams_locked(src, set())
                    self.stats.seed_entries_evicted += evicted
                    self._bank_epoch += 1
            self.stats.resident_entries = len(self._bank)
        return added

    def clear(self) -> None:
        with self._lock:
            self._bank_epoch += 1
            if self._live_ng_journal is not None:
                self._clear_ng_during_cow = True
                self._live_ng_journal.clear()
            self._bank.clear()
            self._non_seed_ngram_keys.clear()
            self._seed_ngram_keys.clear()
            self._peer_ng_sig.clear()
            self._indexed_prompt_hashes.clear()
            self._ngrams_disk_dirty = False
            self.stats.resident_entries = 0
            self.stats.seed_namespaces_loaded = 0
        self.qhash.clear()
        self.stats.qhash_resident_entries = 0

    def ingest_tokens(self, token_ids: Sequence[int], *, stride: int = 1) -> int:
        """Index overlapping ``ngram_size``-grams and up to ``max_drafts`` continuations."""
        n = self.config.ngram_size
        min_c = self.config.min_continuation
        max_c = self.config.max_drafts
        seq_len = len(token_ids)
        if seq_len < n + min_c:
            return 0

        toks = [int(t) for t in token_ids]
        step = max(1, int(stride))
        added = 0
        with self._lock:
            self._bank_epoch += 1
            journal = self._live_ng_journal
            for start in range(0, seq_len - n - min_c + 1, step):
                key = tuple(toks[start : start + n])
                if any(t < 0 for t in key):
                    continue
                cont_end = min(seq_len, start + n + max_c)
                cont = tuple(toks[start + n : cont_end])
                if len(cont) < min_c or any(t < 0 for t in cont):
                    continue
                self._bank[key] = cont
                self._bank.move_to_end(key)
                self._non_seed_ngram_keys.add(key)
                if journal is not None:
                    journal.append((key, cont))
                added += 1
                while len(self._bank) > self.config.max_entries:
                    ev_k, _ = self._bank.popitem(last=False)
                    self._non_seed_ngram_keys.discard(ev_k)
            self.stats.ingested_sequences += 1
            self.stats.ingested_ngrams += added
            self.stats.resident_entries = len(self._bank)
        return added

    def ingest_prompt_dedup(
        self,
        prompt_tokens: Sequence[int],
        *,
        max_tokens: int | None = None,
        head_tokens: int | None = None,
        tail_tokens: int | None = None,
        stride: int | None = None,
    ) -> int:
        """Dual-window gap-safe prompt n-gram indexing (`prompt[:4096] + prompt[-8192:]`).

        For long agentic prompts exceeding ``head_cap + tail_cap`` (`4096 + 8192 = 12,288`
        tokens by default), indexes the leading system/tool-schema prefix
        ``prompt[:4096]`` and the live context suffix ``prompt[-8192:]`` as two
        **strictly separate** spans so zero n-grams or continuations ever cross
        the omitted middle gap. When ``max_tokens`` is explicitly provided or
        ``config.index_prompt_max_tokens < 4096``, enforces a strict single prefix
        cap ``prompt[:cap]``.
        """
        n = self.config.ngram_size
        min_c = self.config.min_continuation
        raw_len = len(prompt_tokens)
        if raw_len < n + min_c:
            return 0

        use_single_prefix = max_tokens is not None or (
            head_tokens is None
            and tail_tokens is None
            and self.config.index_prompt_max_tokens < 4096
        )
        spans: list[list[int]] = []
        if use_single_prefix:
            cap = (
                self.config.index_prompt_max_tokens
                if max_tokens is None
                else max(n + min_c, int(max_tokens))
            )
            toks = [int(t) for t in prompt_tokens[:cap] if int(t) >= 0]
            if len(toks) >= n + min_c:
                spans.append(toks)
        else:
            h_cap = max(
                0,
                int(
                    self.config.index_prompt_head_tokens
                    if head_tokens is None
                    else head_tokens
                ),
            )
            t_cap = max(
                n + min_c,
                int(
                    self.config.index_prompt_max_tokens
                    if tail_tokens is None
                    else tail_tokens
                ),
            )
            if h_cap <= 0:
                toks = [int(t) for t in prompt_tokens[:t_cap] if int(t) >= 0]
                if len(toks) >= n + min_c:
                    spans.append(toks)
            elif raw_len <= h_cap + t_cap:
                toks = [int(t) for t in prompt_tokens if int(t) >= 0]
                if len(toks) >= n + min_c:
                    spans.append(toks)
            else:
                head_span = [int(t) for t in prompt_tokens[:h_cap] if int(t) >= 0]
                tail_span = [int(t) for t in prompt_tokens[-t_cap:] if int(t) >= 0]
                if len(head_span) >= n + min_c:
                    spans.append(head_span)
                if len(tail_span) >= n + min_c:
                    spans.append(tail_span)

        if not spans:
            return 0

        hasher = hashlib.blake2b(digest_size=16)
        for idx_s, sp in enumerate(spans):
            if idx_s > 0:
                hasher.update(b"\xff\xff\xff\xff\xff\xff\xff\xff")
            try:
                hasher.update(struct.pack(f"<{len(sp)}q", *sp))
            except struct.error:
                hasher.update(",".join(str(t) for t in sp).encode("ascii"))
        digest = hasher.hexdigest()

        with self._lock:
            if digest in self._indexed_prompt_hashes:
                self._indexed_prompt_hashes.move_to_end(digest)
                self.stats.prompt_dedup_skips += 1
                return 0
            self._indexed_prompt_hashes[digest] = None
            while len(self._indexed_prompt_hashes) > self.config.index_prompt_dedup_entries:
                self._indexed_prompt_hashes.popitem(last=False)

        total_span_tokens = sum(len(sp) for sp in spans)
        eff_stride = (
            (1 if total_span_tokens <= 4096 else 4)
            if stride is None
            else max(1, int(stride))
        )
        added = 0
        for sp in spans:
            added += self.ingest_tokens(sp, stride=eff_stride)
        with self._lock:
            self.stats.prompt_sequences_indexed += 1
            self.stats.prompt_ngrams_indexed += added
        return added

    def lookup_suffix(
        self,
        suffix_tokens: Sequence[int],
        *,
        max_len: int | None = None,
    ) -> tuple[int, ...] | None:
        """Return the continuation matching the trailing ``ngram_size`` tokens, or None."""
        n = self.config.ngram_size
        if len(suffix_tokens) < n:
            return None
        key = tuple(int(t) for t in suffix_tokens[-n:])
        cap = (
            self.config.max_drafts
            if max_len is None
            else min(self.config.max_drafts, int(max_len))
        )
        with self._lock:
            self.stats.lookups += 1
            cont = self._bank.get(key)
            if cont is None:
                return None
            self._bank.move_to_end(key)
            self.stats.hits += 1
        if len(cont) < self.config.min_continuation or cap < self.config.min_continuation:
            return None
        return cont[:cap]

    def lookup_wide_window(
        self,
        suffix_tokens: Sequence[int],
        *,
        target_len: int,
    ) -> tuple[int, ...] | None:
        """Build a chained continuation up to ``target_len`` tokens (for lag absorption).

        Chains consecutive overlapping n-gram lookups on CPU (zero GPU sync) so
        even when the GPU advances ``o`` tokens while a snapshot is in flight,
        ``W[o + 1 : o + 1 + gamma]`` still holds a full ``gamma`` draft tokens.
        """
        if self.config.persist_dir:
            self._ensure_bg_sync_started()
        n = self.config.ngram_size
        if len(suffix_tokens) < n or target_len < self.config.min_continuation:
            return None
        tail = [int(t) for t in suffix_tokens[-n:]]
        out: list[int] = []
        seen_keys: set[tuple[int, ...]] = set()
        with self._lock:
            self.stats.lookups += 1
            while len(out) < target_len:
                key = tuple(tail[-n:])
                if key in seen_keys:
                    break
                seen_keys.add(key)
                cont = self._bank.get(key)
                if cont is None:
                    break
                self._bank.move_to_end(key)
                need = target_len - len(out)
                chunk = cont[:need]
                out.extend(chunk)
                tail.extend(chunk)
                if len(tail) > 2 * n:
                    tail = tail[-n:]
                if len(cont) < self.config.max_drafts:
                    break
            if len(out) >= self.config.min_continuation:
                self.stats.hits += 1
                return tuple(out[:target_len])
        return None

    def record_qhash_completion(
        self,
        prompt_tokens: Sequence[int],
        output_tokens: Sequence[int],
        *,
        persist_now: bool = False,
    ) -> int:
        if not self.config.qhash_enabled:
            return 0
        count = self.qhash.record_completion(
            prompt_tokens,
            output_tokens,
            persist_now=persist_now,
            on_dirty=self._notify_disk_dirty,
        )
        if count > 0:
            self.stats.qhash_records += 1
            self.stats.qhash_resident_entries = len(self.qhash)
            self.stats.binary_qhash_saves = self.qhash.binary_saves
            self._publish_ledger_stats(force=False)
        return count

    def probe_qhash(self, prompt_tokens: Sequence[int]) -> QHashMatch | None:
        if not self.config.qhash_enabled:
            return None
        if self.config.persist_dir:
            self._ensure_bg_sync_started()
        self.stats.qhash_probes += 1
        hit = self.qhash.probe(prompt_tokens)
        if hit is not None:
            self.stats.qhash_hits += 1
        return hit

    def should_inject_over_dspark(
        self,
        continuation: Sequence[int],
        dspark_confidences: Sequence[float],
    ) -> bool:
        """Inject cross-session copy ONLY when expected accepted yield strictly beats DSpark."""
        copy_yield = geometric_yield(self.config.prior_confidence, len(continuation))
        dspark_yield = expected_survival_yield(dspark_confidences)
        return copy_yield >= (dspark_yield + self.config.min_expected_yield_advantage)


_GLOBAL_BANK: CrossSessionCopyBank | None = None


def get_cross_session_copy_bank() -> CrossSessionCopyBank:
    global _GLOBAL_BANK
    if _GLOBAL_BANK is None:
        _GLOBAL_BANK = CrossSessionCopyBank()
    return _GLOBAL_BANK


def get_existing_cross_session_copy_bank() -> CrossSessionCopyBank | None:
    """Return the active in-process bank if initialized, without allocating one."""
    return _GLOBAL_BANK


# ---------------------------------------------------------------------------
# Reusable Atomic Recall Seed Snapshot Helpers (Track U2)
# ---------------------------------------------------------------------------

SEED_DIR_PREFIX = "seed-"
MAX_SEED_NAMESPACE_LEN = 48


def sanitize_seed_namespace(namespace: Any) -> str:
    """Validate and normalize a recall seed namespace (rejects path traversal)."""
    if not isinstance(namespace, str):
        raise ValueError("Seed namespace must be a non-empty string")
    raw = namespace.strip()
    if not raw or raw in (".", ".."):
        raise ValueError("Seed namespace cannot be empty, '.', or '..'")
    if "/" in raw or "\\" in raw or "\x00" in raw or ".." in raw:
        raise ValueError(f"Seed namespace contains forbidden path characters: {raw!r}")
    cleaned = re.sub(r"[^A-Za-z0-9_-]", "-", raw).strip("_-")[:MAX_SEED_NAMESPACE_LEN]
    if not cleaned or cleaned in (".", ".."):
        raise ValueError(f"Seed namespace produced empty sanitized identifier: {raw!r}")
    return cleaned


def _atomic_write_json(target: Path, payload: Any) -> int:
    """Write UTF-8 JSON to ``target`` atomically using ``tmp + fsync + os.replace``."""
    target.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
    tmp = (
        target.parent
        / f".{target.name}.{os.getpid()}.{threading.get_ident()}.{time.time_ns()}.tmp"
    )
    try:
        with open(tmp, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, target)
        return len(data)
    except Exception:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
        raise


def write_recall_seed_snapshot(
    persist_dir: str | Path,
    namespace: str,
    *,
    token_sequences: Sequence[Sequence[int]] = (),
    qhash_pairs: Sequence[tuple[Sequence[int], Sequence[int]]] = (),
    ngram_size: int = 8,
    max_drafts: int = 31,
    min_continuation: int = 6,
    max_ngram_entries: int = 65_536,
    max_qhash_entries: int = 4096,
    max_qhash_output_tokens: int = 2048,
    stride: int = 1,
) -> dict[str, Any]:
    """Atomically write ``<persist_dir>/replicas/seed-<ns>/{ngrams_v1,qhash_lru_v1}.json``."""
    ns = sanitize_seed_namespace(namespace)
    root = Path(persist_dir)
    replicas_dir = root / "replicas"
    dir_name = f"{SEED_DIR_PREFIX}{ns}"
    seed_dir = replicas_dir / dir_name
    seed_dir.mkdir(parents=True, exist_ok=True)
    if seed_dir.resolve().parent != replicas_dir.resolve():
        raise ValueError(f"Resolved seed directory escaped replicas root: {seed_dir}")

    n = max(4, min(16, int(ngram_size)))
    min_c = max(1, min(16, int(min_continuation)))
    max_c = max(min_c, min(64, int(max_drafts)))
    cap_ng = max(1, min(262_144, int(max_ngram_entries)))
    cap_qh = max(1, min(65_536, int(max_qhash_entries)))
    cap_out = max(min_c, min(8192, int(max_qhash_output_tokens)))
    step = max(1, int(stride))

    ngram_map: OrderedDict[tuple[int, ...], tuple[int, ...]] = OrderedDict()
    for seq in token_sequences:
        toks = [int(t) for t in seq if int(t) >= 0]
        if len(toks) < n + min_c:
            continue
        for start in range(0, len(toks) - n - min_c + 1, step):
            key = tuple(toks[start : start + n])
            cont = tuple(toks[start + n : min(len(toks), start + n + max_c)])
            if len(cont) < min_c:
                continue
            ngram_map[key] = cont
            ngram_map.move_to_end(key)
            while len(ngram_map) > cap_ng:
                ngram_map.popitem(last=False)

    now_ts = round(time.time(), 3)
    qhash_map: OrderedDict[str, tuple[int, list[int], float]] = OrderedDict()
    for prompt_seq, output_seq in qhash_pairs:
        ptoks = [int(t) for t in prompt_seq if int(t) >= 0]
        otoks = [int(t) for t in output_seq if int(t) >= 0][:cap_out]
        if not ptoks or len(otoks) < min_c:
            continue
        anchor = ptoks[-1]
        for level, key in compute_qhash_keys(ptoks):
            scoped = f"{level}:{key}"
            qhash_map[scoped] = (anchor, otoks, now_ts)
            qhash_map.move_to_end(scoped)
            while len(qhash_map) > cap_qh:
                qhash_map.popitem(last=False)

    nfile = seed_dir / NGRAMS_JSON_FILENAME
    nbin = seed_dir / NGRAMS_BIN_FILENAME
    qfile = seed_dir / QHASH_JSON_FILENAME
    qbin = seed_dir / QHASH_BIN_FILENAME
    write_json = not _env_bool("SPARK_RECALL_BINARY_ONLY", False)
    ngram_bytes = 0
    qhash_bytes = 0

    if ngram_map:
        if write_json:
            ngram_bytes = _atomic_write_json(
                nfile,
                {
                    "schema_version": 1,
                    "replica_id": dir_name,
                    "namespace": ns,
                    "ngram_size": n,
                    "entries": [[list(k), list(v)] for k, v in ngram_map.items()],
                },
            )
        bin_ng = encode_ds41ngb2(
            list(ngram_map.items()), ngram_size=n, replica_id=dir_name
        )
        ng_bin_bytes = _atomic_write_bytes(nbin, bin_ng, do_fsync=True)
        if not write_json:
            ngram_bytes = ng_bin_bytes
            if nfile.exists():
                nfile.unlink()
    else:
        for fp in (nfile, nbin):
            if fp.exists():
                fp.unlink()

    if qhash_map:
        if write_json:
            qhash_bytes = _atomic_write_json(
                qfile,
                {
                    "schema_version": 1,
                    "replica_id": dir_name,
                    "namespace": ns,
                    "entries": [
                        {"k": k, "a": a, "c": c, "t": t}
                        for k, (a, c, t) in qhash_map.items()
                    ],
                },
            )
        bin_qh = encode_ds41qhb2(
            [(k, a, c, t) for k, (a, c, t) in qhash_map.items()],
            replica_id=dir_name,
        )
        qh_bin_bytes = _atomic_write_bytes(qbin, bin_qh, do_fsync=True)
        if not write_json:
            qhash_bytes = qh_bin_bytes
            if qfile.exists():
                qfile.unlink()
    else:
        for fp in (qfile, qbin):
            if fp.exists():
                fp.unlink()

    return {
        "namespace": ns,
        "dir_name": dir_name,
        "path": str(seed_dir),
        "ngram_entries": len(ngram_map),
        "qhash_entries": len(qhash_map),
        "ngram_bytes": ngram_bytes,
        "qhash_bytes": qhash_bytes,
        "ngram_size": n,
        "updated_at": now_ts,
    }


def delete_recall_seed_snapshot(persist_dir: str | Path, namespace: str) -> bool:
    """Remove ``<persist_dir>/replicas/seed-<ns>/`` safely; returns True if deleted."""
    ns = sanitize_seed_namespace(namespace)
    replicas_dir = Path(persist_dir) / "replicas"
    if not replicas_dir.is_dir():
        return False
    seed_dir = replicas_dir / f"{SEED_DIR_PREFIX}{ns}"
    if not seed_dir.exists():
        return False
    if seed_dir.resolve().parent != replicas_dir.resolve():
        raise ValueError(f"Resolved seed directory escaped replicas root: {seed_dir}")
    shutil.rmtree(seed_dir)
    return True


def list_recall_seed_namespaces(persist_dir: str | Path) -> list[dict[str, Any]]:
    """List all ``replicas/seed-*`` namespaces with entry counts and file sizes."""
    replicas_dir = Path(persist_dir) / "replicas"
    if not replicas_dir.is_dir():
        return []
    items: list[dict[str, Any]] = []
    try:
        candidates = sorted(replicas_dir.iterdir())
    except OSError:
        return []
    for pdir in candidates:
        if not pdir.is_dir() or not pdir.name.startswith(SEED_DIR_PREFIX):
            continue
        ns = pdir.name[len(SEED_DIR_PREFIX) :]
        ng_count = 0
        qh_count = 0
        size_bytes = 0
        updated_at = 0.0
        n_chosen, _nsig, n_is_bin = _select_peer_snapshot_file(
            pdir, NGRAMS_BIN_FILENAME, NGRAMS_JSON_FILENAME
        )
        if n_chosen is not None:
            try:
                st = n_chosen.stat()
                size_bytes += int(st.st_size)
                updated_at = max(updated_at, float(st.st_mtime))
                if n_is_bin:
                    hdr_b = n_chosen.read_bytes()[: DS41NGB2_HDR_STRUCT.size]
                    if len(hdr_b) == DS41NGB2_HDR_STRUCT.size and hdr_b[:8] == DS41NGB2_MAGIC:
                        ng_count = int(DS41NGB2_HDR_STRUCT.unpack_from(hdr_b, 0)[3])
                else:
                    raw = json.loads(n_chosen.read_text(encoding="utf-8"))
                    if isinstance(raw, dict) and isinstance(raw.get("entries"), list):
                        ng_count = len(raw["entries"])
            except (OSError, ValueError):
                pass
        q_chosen, _qsig, q_is_bin = _select_peer_snapshot_file(
            pdir, QHASH_BIN_FILENAME, QHASH_JSON_FILENAME
        )
        if q_chosen is not None:
            try:
                st = q_chosen.stat()
                size_bytes += int(st.st_size)
                updated_at = max(updated_at, float(st.st_mtime))
                if q_is_bin:
                    hdr_b = q_chosen.read_bytes()[: DS41QHB2_HDR_STRUCT.size]
                    if len(hdr_b) == DS41QHB2_HDR_STRUCT.size and hdr_b[:8] == DS41QHB2_MAGIC:
                        qh_count = int(DS41QHB2_HDR_STRUCT.unpack_from(hdr_b, 0)[2])
                else:
                    raw = json.loads(q_chosen.read_text(encoding="utf-8"))
                    if isinstance(raw, dict) and isinstance(raw.get("entries"), list):
                        qh_count = len(raw["entries"])
            except (OSError, ValueError):
                pass
        items.append(
            {
                "namespace": ns,
                "dir_name": pdir.name,
                "ngram_entries": ng_count,
                "qhash_entries": qh_count,
                "size_bytes": size_bytes,
                "updated_at": round(updated_at, 3),
            }
        )
    return items


# ---------------------------------------------------------------------------
# Pure-Tensor Zero-Sync Device Merge & Non-Greedy Exactness Verification
# ---------------------------------------------------------------------------


def device_merge(
    *,
    plan_gpu: Any,
    total_len_gpu: Any,
    last_sampled_gpu: Any,
    draft_tokens: Any,
    confidences: Any,
    planned: Any,
    num_draft_steps: int,
    max_drafts: int | None = None,
    min_continuation: int = 6,
    prior_confidence: float = 1.0,
    stock_has_copy_mask: Any | None = None,
    valid_row_mask: Any | None = None,
    temperature_gpu: Any | None = None,
    allow_nongreedy: bool = True,
    has_draft_logits: bool = False,
    alloc_gpu: Any | None = None,
    apply_drafts: bool = True,
    anchor_history_gpu: Any | None = None,
    plan_gen_gpu: Any | None = None,
    live_gen_gpu: Any | None = None,
) -> tuple[Any, Any, Any, Any]:
    """Pure-tensor GPU merge of lagged wide continuation plans into draft buffers.

    Zero ``.cpu()``, zero ``.item()``, zero Python control flow on tensor values.

    Args:
        plan_gpu: ``[bs, 2 + W]`` int64 tensor:
            - ``col 0``: lagged token length ``L`` (``<= 0`` means no plan)
            - ``col 1``: ``valid_w_len`` (anchor + continuation count, ``<= W``)
            - ``col 2..``: wide window ``W[0..W-1]`` where ``W[0]`` is the token
              at position ``L - 1`` and ``W[1..]`` are predicted continuations.
        total_len_gpu: ``[bs]`` int32/int64 true live token count on GPU.
        last_sampled_gpu: ``[bs]`` int32/int64 true token at ``total_len - 1``.
        draft_tokens: ``[bs, gamma]`` int64 current drafts (mutated in-place when
            ``apply_drafts=True``).
        confidences: ``[bs, gamma]`` float32 current confidences (mutated in-place).
        planned: ``[bs, gamma]`` float32 planned confidences (mutated in-place).
        num_draft_steps: Base DSpark block width (e.g. ``5``).
        min_continuation: Minimum remaining continuation length required to swap.
        prior_confidence: Confidence written for accepted cross-session tokens (default ``1.0``).
        stock_has_copy_mask: Optional ``[bs]`` bool tensor; rows where stock
            in-request ``CopyDrafter`` already matched are never overridden.
        temperature_gpu: Optional ``[bs]`` float32 per-request temperatures.
        allow_nongreedy: Whether ``temperature > 0`` requests are eligible when
            ``has_draft_logits=False`` (one-hot drafts preserve exact target distribution).
        has_draft_logits: If True (stochastic drafter logits present), fail closed
            to greedy-only (``temperature == 0.0``) so rejection sampling stays lossless.
        alloc_gpu: Optional ``[bs]`` int32 scheduler allocation buffer to widen in-place.
        apply_drafts: When False, only widens ``alloc_gpu`` (used inside ``prepare_alloc``).

    Returns:
        ``(draft_tokens, confidences, planned, use_xs_mask)``.
    """
    import torch

    bs = int(plan_gpu.shape[0])
    device = plan_gpu.device
    if bs == 0:
        return (
            draft_tokens,
            confidences,
            planned,
            torch.zeros((0,), dtype=torch.bool, device=device),
        )

    gamma = (
        int(draft_tokens.shape[1])
        if draft_tokens is not None
        else int(max_drafts if max_drafts is not None else 31)
    )
    eff_cap = min(gamma, int(max_drafts)) if max_drafts is not None else gamma
    window = plan_gpu[:, 2:]
    w_cap = int(window.shape[1])
    if w_cap < 2 or gamma <= 0 or eff_cap <= 0:
        return (
            draft_tokens,
            confidences,
            planned,
            torch.zeros((bs,), dtype=torch.bool, device=device),
        )

    lagged_len = plan_gpu[:, 0]
    valid_w_len = plan_gpu[:, 1].clamp(min=0, max=w_cap)
    true_len = total_len_gpu.to(torch.int64)
    offset = true_len - lagged_len

    # Verify offset in bounds AND multi-token anchor match W[o - j] == all_toks[L - 1 - j]
    # (up to K=4 consecutive tokens when anchor_history_gpu is supplied, killing single-token
    # false-positive storms on common punctuation/whitespace after divergence!).
    valid_o = (lagged_len > 0) & (offset >= 0) & (offset < (valid_w_len - 1))
    safe_o = offset.clamp(min=0, max=w_cap - 1)
    anchor_tok = window.gather(1, safe_o.unsqueeze(1)).squeeze(1)
    anchor_ok = valid_o & (anchor_tok == last_sampled_gpu.to(torch.int64))
    if anchor_history_gpu is not None and getattr(anchor_history_gpu, "ndim", 1) == 2:
        k_hist = int(anchor_history_gpu.shape[1])
        hist_i64 = anchor_history_gpu[:bs].to(dtype=torch.int64, device=device)
        for j in range(1, k_hist):
            # Require W[o - j] == hist[:, k_hist - 1 - j] whenever both o >= j and true_len > j
            has_pos = (safe_o >= j) & (true_len > j)
            prev_idx = (safe_o - j).clamp(min=0, max=w_cap - 1)
            prev_w = window.gather(1, prev_idx.unsqueeze(1)).squeeze(1)
            prev_hist = hist_i64[:, k_hist - 1 - j]
            anchor_ok = anchor_ok & ((~has_pos) | (prev_w == prev_hist))

    avail = (valid_w_len - 1 - safe_o).clamp(min=0, max=eff_cap)
    len_ok = avail >= int(min_continuation)

    # Non-greedy lossless gate:
    # Under one-hot drafts (has_draft_logits=False), all temperatures are exact.
    # If draft_logits are present or allow_nongreedy=False, restrict strictly to T == 0,
    # and fail CLOSED (zeros) whenever temperature_gpu is unavailable (None).
    effective_nongreedy = bool(allow_nongreedy) and not bool(has_draft_logits)
    if effective_nongreedy:
        temp_ok = torch.ones((bs,), dtype=torch.bool, device=device)
    elif temperature_gpu is None:
        temp_ok = torch.zeros((bs,), dtype=torch.bool, device=device)
    else:
        temp_ok = temperature_gpu[:bs] == 0.0

    # Per-slot monotonic request-generation fence (prevents recycled slot stale plans on GPU!)
    if plan_gen_gpu is not None and live_gen_gpu is not None:
        p_gen = plan_gen_gpu[:bs].to(dtype=torch.int64, device=device)
        l_gen = live_gen_gpu[:bs].to(dtype=torch.int64, device=device)
        gen_ok = (l_gen >= 0) & (p_gen == l_gen)
    else:
        gen_ok = torch.ones((bs,), dtype=torch.bool, device=device)

    # Respect stock in-request CopyDrafter: never override an existing in-request match.
    # Combine explicit chosen-source mask with live draft_tokens[:, num_draft_steps] check.
    stock_copy = torch.zeros((bs,), dtype=torch.bool, device=device)
    if stock_has_copy_mask is not None:
        stock_copy = stock_copy | stock_has_copy_mask[:bs].to(dtype=torch.bool, device=device)
    if draft_tokens is not None and gamma > int(num_draft_steps):
        stock_copy = stock_copy | (draft_tokens[:bs, int(num_draft_steps)] != -1)

    use_xs = anchor_ok & len_ok & (~stock_copy) & temp_ok & gen_ok
    if valid_row_mask is not None:
        use_xs = use_xs & valid_row_mask[:bs].to(dtype=torch.bool, device=device)

    if alloc_gpu is not None:
        target_alloc = avail.to(dtype=alloc_gpu.dtype)
        widened = torch.maximum(alloc_gpu[:bs], target_alloc)
        alloc_gpu[:bs].copy_(torch.where(use_xs, widened, alloc_gpu[:bs]))

    if apply_drafts and draft_tokens is not None:
        cols = torch.arange(gamma, dtype=torch.int64, device=device).unsqueeze(0)
        gather_idx = (safe_o.unsqueeze(1) + 1 + cols).clamp(max=w_cap - 1)
        cand_drafts = window.gather(1, gather_idx).to(dtype=draft_tokens.dtype)
        cand_valid = cols < avail.unsqueeze(1)
        cand_drafts = torch.where(
            cand_valid, cand_drafts, torch.full_like(cand_drafts, -1)
        )
        use_xs_2d = use_xs.unsqueeze(1)
        draft_tokens[:bs].copy_(torch.where(use_xs_2d, cand_drafts, draft_tokens[:bs]))

        if confidences is not None:
            conf_fill = torch.where(
                cand_valid,
                torch.full(
                    (bs, gamma),
                    float(prior_confidence),
                    dtype=confidences.dtype,
                    device=device,
                ),
                torch.zeros((bs, gamma), dtype=confidences.dtype, device=device),
            )
            confidences[:bs].copy_(torch.where(use_xs_2d, conf_fill, confidences[:bs]))
            if planned is not None:
                planned[:bs].copy_(torch.where(use_xs_2d, conf_fill, planned[:bs]))

    return draft_tokens, confidences, planned, use_xs


def verify_onehot_rejection_sampling_distribution(
    target_probs: Sequence[float],
    draft_token: int,
) -> list[float]:
    """Compute exact emitted probability distribution under one-hot rejection sampling.

    Under DSpark greedy draft sampling (``draft_logits is None``), the proposal
    distribution is one-hot ``q(x) = 1[x == draft_token]`` (``log q = 0``).
    Speculative verification accepts ``draft_token`` with probability
    ``min(1, p(d)/1) = p(d)``, and on rejection resamples from the residual
    ``p'(x) = p(x) / (1 - p(d))`` for ``x != d`` (``0`` for ``x == d``).
    The resulting marginal emitted distribution equals ``target_probs``
    identically for any ``temperature > 0`` and any arbitrary ``draft_token``.
    """
    probs = [max(0.0, float(x)) for x in target_probs]
    total = sum(probs)
    if total <= 0.0:
        raise ValueError("target_probs must sum to a positive value")
    p = [x / total for x in probs]
    d = int(draft_token)
    if not (0 <= d < len(p)):
        raise ValueError(f"draft_token {d} out of range [0, {len(p)})")

    p_accept = p[d]
    p_reject = max(0.0, 1.0 - p_accept)
    emitted = [0.0] * len(p)
    emitted[d] = p_accept
    if p_reject > 0.0:
        # Residual distribution: zero at d, renormalized over x != d
        resid_denom = sum(p[i] for i in range(len(p)) if i != d)
        if resid_denom > 0.0:
            for i in range(len(p)):
                if i != d:
                    emitted[i] += p_reject * (p[i] / resid_denom)
    return emitted


# ---------------------------------------------------------------------------
# 16-Slot Pinned Memory Ring (Zero-Sync Non-Blocking D2H Snapshots)
# ---------------------------------------------------------------------------


@dataclass
class ReadySnapshot:
    """One completed non-blocking D2H snapshot ready for CPU processing."""

    step_id: int
    slots: list[int]
    total_lens: list[int]
    tails: list[list[int]]
    gens: list[int] = field(default_factory=list)


class AsyncSnapshotRing:
    """16-slot pinned memory ring + CUDA events for zero-stall GPU->CPU history mirroring."""

    def __init__(
        self,
        *,
        max_reqs: int,
        ring_slots: int = 16,
        snap_tail_len: int = 64,
        device: Any = None,
    ) -> None:
        import torch

        self.max_reqs = max(1, int(max_reqs))
        self.ring_slots = max(2, int(ring_slots))
        self.snap_tail_len = max(8, int(snap_tail_len))
        self._is_cuda = bool(
            device is not None
            and getattr(device, "type", str(device)).startswith("cuda")
            and torch.cuda.is_available()
        )
        pin = self._is_cuda
        self._slots_cpu = torch.zeros(
            (self.ring_slots, self.max_reqs), dtype=torch.int64, pin_memory=pin
        )
        self._gens_cpu = torch.zeros(
            (self.ring_slots, self.max_reqs), dtype=torch.int64, pin_memory=pin
        )
        self._lens_cpu = torch.zeros(
            (self.ring_slots, self.max_reqs), dtype=torch.int32, pin_memory=pin
        )
        self._tails_cpu = torch.zeros(
            (self.ring_slots, self.max_reqs, self.snap_tail_len),
            dtype=torch.int32,
            pin_memory=pin,
        )
        self._events: list[Any] = [
            torch.cuda.Event(enable_timing=False) if self._is_cuda else None
            for _ in range(self.ring_slots)
        ]
        self._occupied: list[bool] = [False] * self.ring_slots
        self._step_ids: list[int] = [-1] * self.ring_slots
        self._bs_per_slot: list[int] = [0] * self.ring_slots
        self._tail_offsets_gpu = (
            torch.arange(-self.snap_tail_len, 0, dtype=torch.int64, device=device)
            if device is not None
            else torch.arange(-self.snap_tail_len, 0, dtype=torch.int64)
        )
        self.enqueued = 0
        self.drained = 0
        self.overruns = 0

    def enqueue(
        self,
        *,
        idx_mapping: Any,
        all_token_ids_gpu: Any,
        total_len_gpu: Any,
        step_id: int,
        slot_gen_gpu: Any | None = None,
    ) -> int:
        """Enqueue a non-blocking D2H snapshot into an available ring slot (zero DMA clobber)."""
        import torch

        bs = min(int(idx_mapping.shape[0]), self.max_reqs)
        if bs <= 0:
            return -1
        r = int(step_id) % self.ring_slots
        if self._occupied[r]:
            ev_r = self._events[r]
            if ev_r is not None and not ev_r.query():
                # Target slot still has an active in-flight D2H DMA! Scan for a free
                # or completed slot rather than clobbering pinned memory under DMA.
                chosen = -1
                for off in range(1, self.ring_slots):
                    cand = (r + off) % self.ring_slots
                    if not self._occupied[cand]:
                        chosen = cand
                        break
                    ev_c = self._events[cand]
                    if ev_c is None or ev_c.query():
                        chosen = cand
                        break
                if chosen < 0:
                    self.overruns += 1
                    return -1
                r = chosen
                if self._occupied[r]:
                    self.overruns += 1
            else:
                self.overruns += 1
        idx = idx_mapping[:bs].to(dtype=torch.int64)
        max_rows = min(int(all_token_ids_gpu.shape[0]), int(total_len_gpu.shape[0]), self.max_reqs)
        max_seq = int(all_token_ids_gpu.shape[1])
        valid_idx = (idx >= 0) & (idx < max_rows)
        safe_idx = idx.clamp(min=0, max=max(0, max_rows - 1))
        sanitized_slots = torch.where(valid_idx, idx, torch.full_like(idx, -1))
        if slot_gen_gpu is not None:
            gen_rows = int(slot_gen_gpu.shape[0])
            gen_safe_idx = idx.clamp(min=0, max=max(0, gen_rows - 1))
            valid_gen = valid_idx & (idx < gen_rows)
            raw_gens = slot_gen_gpu.index_select(0, gen_safe_idx).to(dtype=torch.int64)
            gens = torch.where(valid_gen, raw_gens, torch.full_like(raw_gens, -1))
        else:
            gens = torch.zeros_like(sanitized_slots)
        lens = total_len_gpu.index_select(0, safe_idx)
        lens = torch.where(valid_idx, lens, torch.zeros_like(lens))
        if self._tail_offsets_gpu.device != idx.device:
            self._tail_offsets_gpu = self._tail_offsets_gpu.to(device=idx.device)
        pos = (lens.to(torch.int64).unsqueeze(1) + self._tail_offsets_gpu.unsqueeze(0)).clamp(
            min=0, max=max(0, max_seq - 1)
        )
        # Direct 2D gather reads ONLY bs * snap_tail_len int32s (~2.5 KiB), never the 524K row!
        tails = all_token_ids_gpu[safe_idx.unsqueeze(1), pos]

        self._slots_cpu[r, :bs].copy_(sanitized_slots, non_blocking=self._is_cuda)
        self._gens_cpu[r, :bs].copy_(gens, non_blocking=self._is_cuda)
        self._lens_cpu[r, :bs].copy_(lens.to(torch.int32), non_blocking=self._is_cuda)
        self._tails_cpu[r, :bs].copy_(tails.to(torch.int32), non_blocking=self._is_cuda)
        if self._events[r] is not None:
            self._events[r].record()
        self._occupied[r] = True
        self._step_ids[r] = int(step_id)
        self._bs_per_slot[r] = bs
        self.enqueued += 1
        return r

    def poll_ready(self, *, current_step: int, lag_steps: int) -> list[ReadySnapshot]:
        """Drain completed snapshots (``event.query() == True``) with ZERO blocking."""
        ready_indices: list[tuple[int, int]] = []
        for r in range(self.ring_slots):
            if not self._occupied[r]:
                continue
            sid = self._step_ids[r]
            if (int(current_step) - sid) < int(lag_steps):
                continue
            ev = self._events[r]
            if ev is not None and not ev.query():
                continue
            ready_indices.append((sid, r))
        ready_indices.sort(key=lambda pair: pair[0])

        out: list[ReadySnapshot] = []
        for sid, r in ready_indices:
            bs = self._bs_per_slot[r]
            slots = self._slots_cpu[r, :bs].tolist()
            gens = self._gens_cpu[r, :bs].tolist()
            lens = self._lens_cpu[r, :bs].tolist()
            tails = self._tails_cpu[r, :bs].tolist()
            self._occupied[r] = False
            self.drained += 1
            out.append(
                ReadySnapshot(
                    step_id=sid,
                    slots=slots,
                    total_lens=lens,
                    tails=tails,
                    gens=gens,
                )
            )
        return out


# ---------------------------------------------------------------------------
# Per-Slot CPU State Tracker & Coordinator (Slot-Indexed Wide Plans)
# ---------------------------------------------------------------------------


@dataclass
class _SlotState:
    req_gen: int = 0
    prompt_tokens: list[int] = field(default_factory=list)
    prompt_len: int = 0
    tokens: list[int] = field(default_factory=list)
    last_harvested: int = 0
    qhash_match: QHashMatch | None = None
    qhash_cursor: int = 0
    # Cached wide plan: (lagged_len, window_tuple_with_anchor_at_0)
    plan_lagged_len: int = 0
    plan_window: tuple[int, ...] = ()


class ZeroSyncCrossSessionCoordinator:
    """Manages the 16-slot pinned ring, CPU slot mirrors, 4-level qhash, and TP-synced plans."""

    def __init__(
        self,
        *,
        bank: CrossSessionCopyBank,
        max_reqs: int,
        lookahead: int,
        device: Any,
        tp_broadcast_fn: Any | None = None,
        tp_rank: int | None = None,
        tp_world_size: int | None = None,
    ) -> None:
        import torch

        self.bank = bank
        self.cfg = bank.config
        self.max_reqs = max(1, int(max_reqs))
        self.lookahead = max(1, int(lookahead))
        self.device = device
        self.anchor_check_len = max(1, int(self.cfg.anchor_check_len))
        self.window_width = (
            self.anchor_check_len
            + self.cfg.max_offset
            + max(self.cfg.max_drafts, self.lookahead)
        )
        self._step_id = 0
        self._slots: dict[int, _SlotState] = {}
        self._staged_prompts: dict[int, list[int]] = {}
        self._next_req_gen: int = 1
        self._slot_gens: list[int] = [0] * self.max_reqs
        self._has_local_lifecycle: bool = False
        self._tp_broadcast_fn = tp_broadcast_fn
        self._tp_rank = self._detect_tp_rank() if tp_rank is None else int(tp_rank)
        self._tp_world_size = (
            self._detect_tp_world_size() if tp_world_size is None else int(tp_world_size)
        )

        self._is_cuda = bool(
            device is not None
            and getattr(device, "type", str(device)).startswith("cuda")
            and torch.cuda.is_available()
        )
        self.ring = AsyncSnapshotRing(
            max_reqs=self.max_reqs,
            ring_slots=self.cfg.ring_slots,
            snap_tail_len=self.cfg.snap_tail_len,
            device=device,
        )
        # Monotonic per-slot request-generation table mirrored H2D via pinned ring
        self._slot_gen_cpu = torch.zeros((self.max_reqs,), dtype=torch.int64)
        self._slot_gen_h2d_ring_cpu = torch.zeros(
            (self.cfg.ring_slots, self.max_reqs),
            dtype=torch.int64,
            pin_memory=self._is_cuda,
        )
        self._slot_gen_h2d_events: list[Any] = [
            torch.cuda.Event(enable_timing=False) if self._is_cuda else None
            for _ in range(self.cfg.ring_slots)
        ]
        self._gen_h2d_ring_idx = 0
        self._slot_gen_gpu = torch.zeros(
            (self.max_reqs,), dtype=torch.int64, device=device
        )
        self._gen_dirty = False

        # Slot-indexed wide plan working buffer: col 0 = req_gen, col 1 = lagged_len,
        # col 2 = valid_w_len, col 3.. = window[0..W-1]
        self._plan_cols = 3 + self.window_width
        self._plan_cpu = torch.zeros(
            (self.max_reqs, self._plan_cols),
            dtype=torch.int64,
        )
        self._plan_h2d_ring_cpu = torch.zeros(
            (self.cfg.ring_slots, self.max_reqs, self._plan_cols),
            dtype=torch.int64,
            pin_memory=self._is_cuda,
        )
        self._plan_h2d_events: list[Any] = [
            torch.cuda.Event(enable_timing=False) if self._is_cuda else None
            for _ in range(self.cfg.ring_slots)
        ]
        self._h2d_ring_idx = 0
        self._plan_gpu = torch.zeros(
            (self.max_reqs, self._plan_cols),
            dtype=torch.int64,
            device=device,
        )
        self._anc_offsets_gpu = (
            torch.arange(-self.anchor_check_len, 0, dtype=torch.int64, device=device)
            if device is not None
            else torch.arange(-self.anchor_check_len, 0, dtype=torch.int64)
        )
        self._plan_dirty = False

    @staticmethod
    def _detect_tp_rank() -> int:
        try:
            from vllm.distributed import get_tensor_model_parallel_rank

            return int(get_tensor_model_parallel_rank())
        except Exception:
            return 0

    @staticmethod
    def _detect_tp_world_size() -> int:
        try:
            from vllm.distributed import get_tensor_model_parallel_world_size

            return int(get_tensor_model_parallel_world_size())
        except Exception:
            return 1

    def _broadcast_plans_to_tp(self) -> None:
        if self._tp_world_size <= 1:
            return
        try:
            if callable(self._tp_broadcast_fn):
                self._tp_broadcast_fn(self._plan_gpu, src=0)
                self.bank.stats.tp_broadcasts += 1
                return
            from vllm.distributed import get_tp_group

            tp_group = get_tp_group()
            if hasattr(tp_group, "broadcast"):
                tp_group.broadcast(self._plan_gpu, src=0)
                self.bank.stats.tp_broadcasts += 1
        except Exception:
            # Fail closed on TP broadcast error: zero _plan_gpu so stale plans never diverge across ranks!
            try:
                self._plan_gpu.zero_()
            except Exception:
                pass
            logger.debug("TP broadcast for cross-session plans failed; zeroed _plan_gpu", exc_info=True)

    def _flush_slot_gens_h2d(self) -> None:
        if not self._gen_dirty:
            return
        for off in range(self.cfg.ring_slots):
            r = (self._gen_h2d_ring_idx + off) % self.cfg.ring_slots
            ev = self._slot_gen_h2d_events[r]
            if ev is None or ev.query():
                self._slot_gen_h2d_ring_cpu[r].copy_(self._slot_gen_cpu)
                self._slot_gen_gpu.copy_(
                    self._slot_gen_h2d_ring_cpu[r], non_blocking=self._is_cuda
                )
                if ev is not None:
                    ev.record()
                self._gen_h2d_ring_idx = (r + 1) % self.cfg.ring_slots
                self._gen_dirty = False
                return

    def _set_slot_gen(self, slot: int, gen: int) -> None:
        if not (0 <= slot < self.max_reqs):
            return
        self._has_local_lifecycle = True
        self._slot_gens[slot] = int(gen)
        self._slot_gen_cpu[slot] = int(gen)
        self._gen_dirty = True
        self._flush_slot_gens_h2d()

    def _write_slot_plan_cpu(
        self,
        slot: int,
        lagged_len: int,
        window: Sequence[int],
        *,
        req_gen: int | None = None,
    ) -> None:
        if not (0 <= slot < self.max_reqs):
            return
        eff_gen = self._slot_gens[slot] if req_gen is None else int(req_gen)
        w_len = min(len(window), self.window_width)
        row = self._plan_cpu[slot]
        row[0] = eff_gen
        if eff_gen < 0 or lagged_len <= 0 or w_len < (1 + self.cfg.min_continuation):
            row[1] = 0
            row[2] = 0
        else:
            row[1] = int(lagged_len)
            row[2] = int(w_len)
            for j in range(w_len):
                row[3 + j] = int(window[j])
            if w_len < self.window_width:
                row[3 + w_len :].fill_(-1)
        self._plan_dirty = True

    def _seed_slot_prompt_locked(
        self, s_int: int, st: _SlotState, prompt_tokens: Sequence[int]
    ) -> QHashMatch | None:
        ptoks = [int(t) for t in prompt_tokens if int(t) >= 0]
        if not ptoks:
            self._write_slot_plan_cpu(s_int, 0, (), req_gen=st.req_gen)
            return None
        st.prompt_tokens = ptoks
        st.prompt_len = len(ptoks)
        st.tokens = list(ptoks)
        # Bounded CPU-only dual-window prompt auto-indexing with dedup LRU (zero decode-path sync)
        if self.cfg.index_prompts and len(ptoks) >= self.cfg.ngram_size + self.cfg.min_continuation:
            self.bank.ingest_prompt_dedup(ptoks)
        st.last_harvested = len(ptoks)
        # 4-level qhash probe -> draft from token #1 with K-token anchor prefix!
        prefix_k = min(self.anchor_check_len, st.prompt_len)
        anchor_prefix = tuple(ptoks[st.prompt_len - prefix_k : st.prompt_len])
        lagged_base = st.prompt_len - (prefix_k - 1)
        hit = self.bank.probe_qhash(ptoks)
        if hit is not None:
            st.qhash_match = hit
            st.qhash_cursor = 0
            win = anchor_prefix + hit.continuation[: self.window_width - prefix_k]
            st.plan_lagged_len = lagged_base
            st.plan_window = win
            self._write_slot_plan_cpu(s_int, lagged_base, win, req_gen=st.req_gen)
        else:
            cont = self.bank.lookup_wide_window(
                ptoks, target_len=self.window_width - prefix_k
            )
            if cont is not None:
                win = anchor_prefix + cont
                st.plan_lagged_len = lagged_base
                st.plan_window = win
                self._write_slot_plan_cpu(s_int, lagged_base, win, req_gen=st.req_gen)
            else:
                self._write_slot_plan_cpu(s_int, 0, (), req_gen=st.req_gen)
        return st.qhash_match

    def stage_deferred_prompt(
        self,
        slot: int,
        prompt_tokens: Sequence[int] | None,
    ) -> None:
        """Stage prompt tokens from ``GPUModelRunner.add_requests`` when ``CopyDrafter.add_request``
        is invoked after ``orig_add_reqs`` rather than nested inside it (zero ``req_gen`` bump).
        """
        if self._tp_rank != 0 or not prompt_tokens:
            return
        s_int = int(slot)
        if not (0 <= s_int < self.max_reqs):
            return
        ptoks = [int(t) for t in prompt_tokens if int(t) >= 0]
        if ptoks:
            self._staged_prompts[s_int] = ptoks

    def attach_deferred_prompt(
        self,
        slot: int,
        prompt_tokens: Sequence[int] | None,
    ) -> QHashMatch | None:
        """Populate deferred prompt tokens on Rank 0 WITHOUT advancing ``_next_req_gen``.

        Used by ``GPUModelRunner.add_requests`` after ``CopyDrafter.add_request``
        has already bumped ``req_gen`` symmetrically across all TP ranks, when
        ``RequestState`` deferred writing ``.np`` buffers until ``apply_staged_writes``.
        """
        if self._tp_rank != 0 or not prompt_tokens:
            return None
        s_int = int(slot)
        if not (0 <= s_int < self.max_reqs):
            return None
        self._staged_prompts.pop(s_int, None)
        cur_gen = self._slot_gens[s_int]
        if cur_gen <= 0:
            return None
        st = self._slots.get(s_int)
        if st is None or st.req_gen != cur_gen:
            return None
        if st.prompt_len > 0:
            # Already populated during CopyDrafter.add_request
            return st.qhash_match
        return self._seed_slot_prompt_locked(s_int, st, prompt_tokens)

    def on_request_added(
        self,
        slot: int,
        *,
        prompt_tokens: Sequence[int] | None = None,
    ) -> QHashMatch | None:
        """Reset slot state with monotonic ``req_gen`` fence and run 4-level qhash probe."""
        s_int = int(slot)
        if not (0 <= s_int < self.max_reqs):
            return None
        new_gen = self._next_req_gen
        self._next_req_gen += 1
        self._set_slot_gen(s_int, new_gen)
        # Immediately invalidate any previous request's GPU plan row asynchronously
        try:
            self._plan_gpu[s_int, :3].zero_()
        except Exception:
            pass
        if self._tp_rank != 0:
            return None

        staged = self._staged_prompts.pop(s_int, None)
        eff_prompt = prompt_tokens if prompt_tokens else staged
        st = _SlotState(req_gen=new_gen)
        if eff_prompt:
            self._seed_slot_prompt_locked(s_int, st, eff_prompt)
        else:
            self._write_slot_plan_cpu(s_int, 0, (), req_gen=new_gen)
        self._slots[s_int] = st
        return st.qhash_match

    def on_request_finished(self, slot: int) -> bool:
        """Harvest completed slot output and tombstone ``req_gen`` so delayed snapshots drop cleanly."""
        s_int = int(slot)
        if not (0 <= s_int < self.max_reqs):
            return False
        self._staged_prompts.pop(s_int, None)
        if self._tp_rank != 0:
            dead_gen = -self._next_req_gen
            self._next_req_gen += 1
            self._set_slot_gen(s_int, dead_gen)
            try:
                self._plan_gpu[s_int, :3].zero_()
            except Exception:
                pass
            return False

        # First drain any already-ready snapshots belonging to the finishing request
        self._drain_and_update_cpu(lag_steps=0)
        st = self._slots.pop(s_int, None)
        dead_gen = -self._next_req_gen
        self._next_req_gen += 1
        self._set_slot_gen(s_int, dead_gen)
        self._write_slot_plan_cpu(s_int, 0, (), req_gen=dead_gen)
        try:
            self._plan_gpu[s_int, :3].zero_()
        except Exception:
            pass
        if st is None:
            return False
        self._harvest_slot(st)
        if self.cfg.persist_dir:
            self.bank._ngrams_disk_dirty = True
            self.bank._notify_disk_dirty()
        if st.prompt_len > 0 and len(st.tokens) > st.prompt_len:
            output_toks = st.tokens[st.prompt_len :]
            recorded = self.bank.record_qhash_completion(st.prompt_tokens, output_toks)
            return recorded > 0
        return False

    def _harvest_slot(self, st: _SlotState) -> None:
        tlen = len(st.tokens)
        if tlen < self.cfg.ngram_size + self.cfg.min_continuation:
            return
        if tlen <= st.last_harvested + 8:
            return
        overlap = self.cfg.ngram_size + self.cfg.max_drafts
        start = max(0, st.last_harvested - overlap)
        span = tlen - start
        stride = 1 if span <= 4096 else (4 if span <= 32768 else 16)
        self.bank.ingest_tokens(st.tokens[start:tlen], stride=stride)
        st.last_harvested = tlen

    def _merge_tail_into_slot(self, st: _SlotState, new_len: int, tail: list[int]) -> None:
        if new_len <= 0:
            return
        snap_w = len(tail)
        # Valid tail positions correspond to indices [tail_start .. new_len - 1]
        valid_count = min(new_len, snap_w)
        valid_tail = tail[snap_w - valid_count :]
        cur_len = len(st.tokens)
        if new_len < cur_len:
            # Slot was reused before we saw add_request
            st.tokens = list(valid_tail)
            st.prompt_tokens = []
            st.prompt_len = 0
            st.last_harvested = 0
            st.qhash_match = None
            return
        if new_len == cur_len:
            return
        delta = new_len - cur_len
        if delta <= valid_count:
            st.tokens.extend(valid_tail[valid_count - delta :])
        else:
            # Gap larger than snap_tail_len (e.g. long prefill); pad unknown prefix with -1
            # so token indices remain aligned and n-gram ingest skips negative sentinels.
            st.tokens.extend([-1] * (delta - valid_count))
            st.tokens.extend(valid_tail)

    def _refresh_slot_plan(self, slot: int, st: _SlotState) -> None:
        L = len(st.tokens)
        if L <= 0:
            self._write_slot_plan_cpu(slot, 0, ())
            return
        anchor = st.tokens[-1]
        if anchor < 0:
            self._write_slot_plan_cpu(slot, 0, ())
            return
        # Build up to anchor_check_len consecutive valid anchor tokens ending at L - 1
        prefix_k = 1
        for back in range(1, min(self.anchor_check_len, L)):
            if st.tokens[L - 1 - back] < 0:
                break
            prefix_k += 1
        anchor_prefix = tuple(st.tokens[L - prefix_k : L])
        lagged_base = L - (prefix_k - 1)
        target = self.window_width - prefix_k

        # 1. Active qhash match: track cursor + 4-token rolling re-alignment after divergence
        if st.qhash_match is not None and st.prompt_len > 0 and L >= st.prompt_len:
            cont = st.qhash_match.continuation
            gen_len = L - st.prompt_len
            if gen_len == 0:
                win = anchor_prefix + cont[:target]
                st.plan_lagged_len = lagged_base
                st.plan_window = win
                self._write_slot_plan_cpu(slot, lagged_base, win)
                return
            # Check direct alignment at gen_len - 1 (verify multi-token suffix match too!)
            direct_ok = gen_len <= len(cont) and cont[gen_len - 1] == anchor
            if direct_ok and gen_len >= 2:
                check_n = min(prefix_k, gen_len)
                for j in range(1, check_n):
                    if cont[gen_len - 1 - j] != st.tokens[L - 1 - j]:
                        direct_ok = False
                        break
            if direct_ok:
                rem = cont[gen_len : gen_len + target]
                if len(rem) >= self.cfg.min_continuation:
                    win = anchor_prefix + rem
                    st.plan_lagged_len = lagged_base
                    st.plan_window = win
                    self._write_slot_plan_cpu(slot, lagged_base, win)
                    return
            # Diverged -> attempt 4-token rolling re-alignment inside qhash continuation
            realign_pos = realign_qhash_continuation(
                st.tokens,
                cont,
                realign_ngram=self.cfg.qhash_realign_ngram,
                min_remaining=self.cfg.min_continuation,
            )
            if realign_pos is not None:
                rem = cont[realign_pos : realign_pos + target]
                if len(rem) >= self.cfg.min_continuation:
                    self.bank.stats.qhash_realigns += 1
                    win = anchor_prefix + rem
                    st.plan_lagged_len = lagged_base
                    st.plan_window = win
                    self._write_slot_plan_cpu(slot, lagged_base, win)
                    return

        # 2. Cross-session rolling n-gram bank (chained wide window up to omax + gamma)
        cont_ng = self.bank.lookup_wide_window(st.tokens, target_len=target)
        if cont_ng is not None:
            win = anchor_prefix + cont_ng
            st.plan_lagged_len = lagged_base
            st.plan_window = win
            self._write_slot_plan_cpu(slot, lagged_base, win)
            return

        # Keep previous wide window if still potentially reachable within max_offset
        if st.plan_lagged_len > 0 and (L - st.plan_lagged_len) < self.cfg.max_offset:
            return
        st.plan_lagged_len = 0
        st.plan_window = ()
        self._write_slot_plan_cpu(slot, 0, ())

    def _drain_and_update_cpu(self, *, lag_steps: int | None = None) -> int:
        eff_lag = self.cfg.lag_steps if lag_steps is None else int(lag_steps)
        ready = self.ring.poll_ready(current_step=self._step_id, lag_steps=eff_lag)
        self.bank.stats.ring_enqueued = self.ring.enqueued
        self.bank.stats.ring_drained = self.ring.drained
        self.bank.stats.ring_overruns = self.ring.overruns
        if not ready:
            return 0
        touched: set[int] = set()
        for snap in ready:
            snap_gens = snap.gens
            for pos_i, (slot, tlen, tail) in enumerate(
                zip(snap.slots, snap.total_lens, snap.tails)
            ):
                if slot < 0 or slot >= self.max_reqs:
                    continue
                cur_gen = self._slot_gens[slot]
                snap_gen = snap_gens[pos_i] if pos_i < len(snap_gens) else 0
                if cur_gen < 0 or snap_gen != cur_gen:
                    # Stale delayed D2H snapshot from a previous/finished request in this slot!
                    self.bank.stats.stale_gen_drops += 1
                    continue
                st = self._slots.get(slot)
                if st is None:
                    st = _SlotState(req_gen=cur_gen)
                    self._slots[slot] = st
                elif st.req_gen != cur_gen:
                    self.bank.stats.stale_gen_drops += 1
                    continue
                self._merge_tail_into_slot(st, int(tlen), tail)
                self._harvest_slot(st)
                touched.add(slot)
        for slot in touched:
            st_cur = self._slots.get(slot)
            if st_cur is not None and st_cur.req_gen == self._slot_gens[slot]:
                self._refresh_slot_plan(slot, st_cur)
        return len(ready)

    def sync_plans_h2d_and_broadcast(self) -> Any:
        """Non-blocking pinned-ring H2D upload of ``slot_plans`` on rank 0 + lockstep TP broadcast."""
        if self._gen_dirty:
            try:
                self._flush_slot_gens_h2d()
            except Exception:
                pass
        if self._tp_rank == 0 and self._plan_dirty:
            try:
                for off in range(self.cfg.ring_slots):
                    r = (self._h2d_ring_idx + off) % self.cfg.ring_slots
                    ev = self._plan_h2d_events[r]
                    # Never overwrite a pinned staging slot whose prior H2D DMA is still in flight
                    if ev is None or ev.query():
                        self._plan_h2d_ring_cpu[r].copy_(self._plan_cpu)
                        self._plan_gpu.copy_(
                            self._plan_h2d_ring_cpu[r], non_blocking=self._is_cuda
                        )
                        if ev is not None:
                            ev.record()
                        self._h2d_ring_idx = (r + 1) % self.cfg.ring_slots
                        self._plan_dirty = False
                        break
            except Exception:
                increment_hook_fallback(
                    "cross_session_copy_hook",
                    reason="rank0 plan H2D staging error (broadcasting previous plan)",
                    flush=False,
                )
                logger.debug("Rank-0 plan H2D staging skipped cleanly", exc_info=True)
        # Always execute collective broadcast on ALL TP ranks in lockstep (prevents TP deadlock!)
        if self._tp_world_size > 1:
            self._broadcast_plans_to_tp()
        return self._plan_gpu

    def step_prepare_alloc(
        self,
        *,
        idx_mapping: Any,
        req_states: Any,
        alloc_gpu: Any,
        num_draft_steps: int,
        stock_chosen_gpu: Any | None = None,
        temperature_gpu: Any | None = None,
        has_draft_logits: bool = False,
    ) -> Any:
        """Run zero-sync ring drain/enqueue + lockstep TP broadcast + widen ``alloc_gpu`` in-place."""
        import torch

        self._step_id += 1
        all_toks_gpu = getattr(getattr(req_states, "all_token_ids", None), "gpu", None)
        total_len_gpu = getattr(getattr(req_states, "total_len", None), "gpu", None)
        if all_toks_gpu is None or total_len_gpu is None:
            # Keep TP collective symmetry even if tensors are absent
            if self._tp_world_size > 1:
                self.sync_plans_h2d_and_broadcast()
            return None

        # Only Rank 0 drains snapshots & updates CPU plans. Wrap in its own try/except
        # so ANY Rank-0 CPU/ring error NEVER skips `sync_plans_h2d_and_broadcast()` (no TP deadlock!).
        if self._tp_rank == 0:
            try:
                self._flush_slot_gens_h2d()
                self._drain_and_update_cpu()
                self.ring.enqueue(
                    idx_mapping=idx_mapping,
                    all_token_ids_gpu=all_toks_gpu,
                    total_len_gpu=total_len_gpu,
                    step_id=self._step_id,
                    slot_gen_gpu=self._slot_gen_gpu,
                )
                self.bank.stats.ring_enqueued = self.ring.enqueued
            except Exception:
                increment_hook_fallback(
                    "cross_session_copy_hook",
                    reason="rank0 snapshot drain/enqueue error",
                    flush=False,
                )
                logger.debug("Rank-0 ring drain/enqueue error isolated", exc_info=True)

        plans_all = self.sync_plans_h2d_and_broadcast()
        bs = int(idx_mapping.shape[0])
        if bs <= 0:
            return None

        max_rows = min(
            int(plans_all.shape[0]),
            int(all_toks_gpu.shape[0]),
            int(total_len_gpu.shape[0]),
        )
        idx_i64 = idx_mapping[:bs].to(dtype=torch.int64)
        valid_idx = (idx_i64 >= 0) & (idx_i64 < max_rows)
        safe_idx = idx_i64.clamp(min=0, max=max(0, max_rows - 1))

        batch_raw = plans_all.index_select(0, safe_idx)
        batch_plan_gens = batch_raw[:, 0]
        batch_plans = batch_raw[:, 1:]
        if self._tp_rank == 0 or self._has_local_lifecycle:
            batch_live_gens = self._slot_gen_gpu.index_select(0, safe_idx)
        else:
            batch_live_gens = batch_plan_gens
        batch_lens = total_len_gpu.index_select(0, safe_idx)
        max_seq_idx = max(0, int(all_toks_gpu.shape[1]) - 1)
        last_pos = (batch_lens.to(torch.int64) - 1).clamp(min=0, max=max_seq_idx)
        last_sampled = all_toks_gpu[safe_idx, last_pos]
        # Gather K-token anchor suffix [bs, K] purely on GPU (zero host sync, zero alloc)
        if self._anc_offsets_gpu.device != all_toks_gpu.device:
            self._anc_offsets_gpu = self._anc_offsets_gpu.to(device=all_toks_gpu.device)
        anc_pos = (batch_lens.to(torch.int64).unsqueeze(1) + self._anc_offsets_gpu.unsqueeze(0)).clamp(
            min=0, max=max_seq_idx
        )
        anchor_history = all_toks_gpu[safe_idx.unsqueeze(1), anc_pos]

        # Handle both 2D [max_reqs, CHOSEN_COLUMNS] and 1D [max_reqs] stock_chosen_gpu safely
        stock_copy = None
        if stock_chosen_gpu is not None:
            if getattr(stock_chosen_gpu, "ndim", 1) >= 2:
                stock_copy = stock_chosen_gpu[:bs, 0] >= 0
            else:
                stock_copy = stock_chosen_gpu[:bs] >= 0

        batch_temp = None
        if temperature_gpu is not None:
            temp_rows = int(temperature_gpu.shape[0])
            temp_safe_idx = idx_i64.clamp(min=0, max=max(0, temp_rows - 1))
            batch_temp = temperature_gpu.index_select(0, temp_safe_idx)

        eff_max_drafts = min(int(self.cfg.max_drafts), int(self.lookahead))

        # Widen alloc_gpu purely on GPU (before attach_async_output copies it D2H!)
        device_merge(
            plan_gpu=batch_plans,
            total_len_gpu=batch_lens,
            last_sampled_gpu=last_sampled,
            draft_tokens=None,
            confidences=None,
            planned=None,
            num_draft_steps=num_draft_steps,
            max_drafts=eff_max_drafts,
            min_continuation=self.cfg.min_continuation,
            prior_confidence=self.cfg.prior_confidence,
            stock_has_copy_mask=stock_copy,
            valid_row_mask=valid_idx,
            temperature_gpu=batch_temp,
            allow_nongreedy=self.cfg.nongreedy,
            has_draft_logits=has_draft_logits,
            alloc_gpu=alloc_gpu[:bs] if alloc_gpu is not None else None,
            apply_drafts=False,
            anchor_history_gpu=anchor_history,
            plan_gen_gpu=batch_plan_gens,
            live_gen_gpu=batch_live_gens,
        )
        return (
            batch_plans,
            batch_lens,
            last_sampled,
            stock_copy,
            valid_idx,
            batch_temp,
            anchor_history,
            batch_plan_gens,
            batch_live_gens,
        )

    def step_propose(
        self,
        *,
        cached_step: Any,
        drafts: Any,
        confidences: Any,
        planned: Any,
        num_draft_steps: int,
        has_draft_logits: bool = False,
    ) -> tuple[Any, Any, Any]:
        """Execute pure-tensor ``device_merge()`` to swap drafts & confidences in-place."""
        if cached_step is None:
            return drafts, confidences, planned
        if len(cached_step) == 9:
            (
                batch_plans,
                batch_lens,
                last_sampled,
                stock_copy,
                valid_idx,
                batch_temp,
                anchor_history,
                batch_plan_gens,
                batch_live_gens,
            ) = cached_step
        else:
            (
                batch_plans,
                batch_lens,
                last_sampled,
                stock_copy,
                valid_idx,
                batch_temp,
                anchor_history,
            ) = cached_step
            batch_plan_gens = None
            batch_live_gens = None
        eff_max_drafts = min(int(self.cfg.max_drafts), int(self.lookahead))
        drafts, confidences, planned, _ = device_merge(
            plan_gpu=batch_plans,
            total_len_gpu=batch_lens,
            last_sampled_gpu=last_sampled,
            draft_tokens=drafts,
            confidences=confidences,
            planned=planned,
            num_draft_steps=num_draft_steps,
            max_drafts=eff_max_drafts,
            min_continuation=self.cfg.min_continuation,
            prior_confidence=self.cfg.prior_confidence,
            stock_has_copy_mask=stock_copy,
            valid_row_mask=valid_idx,
            temperature_gpu=batch_temp,
            allow_nongreedy=self.cfg.nongreedy,
            has_draft_logits=has_draft_logits,
            alloc_gpu=None,
            apply_drafts=True,
            anchor_history_gpu=anchor_history,
            plan_gen_gpu=batch_plan_gens,
            live_gen_gpu=batch_live_gens,
        )
        self.bank.stats.injected_proposals += 1
        return drafts, confidences, planned


# ---------------------------------------------------------------------------
# Host Prompt Reader (Zero-Sync from RequestState CPU buffer at add_request)
# ---------------------------------------------------------------------------


def _read_prompt_from_req_states_cpu(req_states: Any, slot: int) -> list[int] | None:
    """Read newly added prompt tokens purely from CPU numpy arrays (zero GPU sync)."""
    if req_states is None:
        return None
    all_toks = getattr(req_states, "all_token_ids", None)
    tok_np = getattr(all_toks, "np", None)
    if tok_np is None:
        return None
    plen = 0
    for attr in ("prefill_len", "total_len"):
        buf = getattr(req_states, attr, None)
        arr = getattr(buf, "np", None)
        if arr is not None:
            plen = int(arr[slot])
            if plen > 0:
                break
    if plen <= 0:
        num_comp = getattr(req_states, "num_computed_tokens_np", None)
        if num_comp is not None:
            plen = int(num_comp[slot])
    if plen <= 0:
        return None
    return [int(x) for x in tok_np[slot, :plen].tolist()]


def _harvest_slot_history(
    bank: CrossSessionCopyBank,
    req_states: Any,
    slot: int,
    last_harvested: dict[int, int],
) -> None:
    """Incrementally harvest committed host-buffer tokens from ``slot`` (zero GPU sync)."""
    all_toks = getattr(req_states, "all_token_ids", None)
    tok_np = getattr(all_toks, "np", None)
    if tok_np is None:
        return
    total_len = getattr(req_states, "total_len", None)
    len_np = getattr(total_len, "np", None)
    tlen = int(len_np[slot]) if len_np is not None else 0
    if tlen < bank.config.ngram_size + bank.config.min_continuation:
        return
    prev = last_harvested.get(slot, 0)
    if tlen < prev:
        prev = 0
    if tlen <= prev + 16:
        return
    overlap = bank.config.ngram_size + bank.config.max_drafts
    start = max(0, prev - overlap)
    span = tlen - start
    stride = 1 if span <= 4096 else (4 if span <= 32768 else 16)
    window = tok_np[slot, start:tlen].tolist()
    bank.ingest_tokens(window, stride=stride)
    last_harvested[slot] = tlen


# ---------------------------------------------------------------------------
# Hook Installer
# ---------------------------------------------------------------------------


def install_cross_session_copy_hook(
    *,
    copy_drafter_cls: Any | None = None,
    model_runner_cls: Any | None = None,
    bank: CrossSessionCopyBank | None = None,
) -> bool:
    """Idempotently hook ``CopyDrafter`` (and ``GPUModelRunner`` finish/temp wiring)
    for zero-host-sync cross-session recall, non-greedy lossless verification,
    and 4-level ``qhash`` first-token drafting."""
    global _HOOK_INSTALLED
    is_default = copy_drafter_cls is None and model_runner_cls is None
    if is_default and _HOOK_INSTALLED:
        return True

    cfg_env = bank.config if bank is not None else CrossSessionCopyConfig.from_env()

    if copy_drafter_cls is None:
        try:
            from spark_ds41.sampling.copy_drafts import CopyDrafter as _CopyDrafter

            copy_drafter_cls = _CopyDrafter
        except (ImportError, AttributeError, RuntimeError, OSError):
            if is_default:
                record_hook_status(
                    "cross_session_copy_hook",
                    "off",
                    reason="spark_ds41.sampling.copy_drafts.CopyDrafter not importable in this process",
                    fix="Run inside spark-ds41f GPU worker container with COPY_DRAFTS_MAX_DRAFTS>=6",
                )
            return False

    orig_prepare = getattr(copy_drafter_cls, "prepare_alloc", None)
    orig_propose = getattr(copy_drafter_cls, "propose", None)
    orig_add_req = getattr(copy_drafter_cls, "add_request", None)
    if not callable(orig_prepare) or not callable(orig_propose):
        if is_default:
            record_hook_status(
                "cross_session_copy_hook",
                "off",
                reason="CopyDrafter missing prepare_alloc or propose",
                fix="Upgrade spark_ds41 package to candidate-81+",
            )
        return False

    if getattr(orig_propose, "_ds41_1214_cross_copy_patched", False):
        if is_default:
            _HOOK_INSTALLED = True
        return True

    def _get_bank() -> CrossSessionCopyBank:
        return bank if bank is not None else get_cross_session_copy_bank()

    def _get_coordinator(drafter: Any) -> ZeroSyncCrossSessionCoordinator:
        coord = getattr(drafter, "_ds41_xs_coordinator", None)
        if coord is None:
            active_bank = _get_bank()
            req_states = getattr(drafter, "req_states", None)
            max_reqs = int(getattr(req_states, "max_num_reqs", 32) or 32)
            lookahead = int(getattr(drafter, "lookahead", active_bank.config.max_drafts))
            dev = getattr(getattr(drafter, "drafts", None), "device", None)
            coord = ZeroSyncCrossSessionCoordinator(
                bank=active_bank,
                max_reqs=max_reqs,
                lookahead=lookahead,
                device=dev,
            )
            drafter._ds41_xs_coordinator = coord
        return coord

    has_drafter_add_req = callable(orig_add_req)
    if has_drafter_add_req and not getattr(
        orig_add_req, "_ds41_1214_cross_copy_patched", False
    ):

        def _wrapped_add_request(self: Any, req_idx: int) -> Any:
            res = orig_add_req(self, req_idx)
            added_set = getattr(self, "_ds41_xs_in_runner_add", None)
            if isinstance(added_set, set):
                added_set.add(int(req_idx))
            cfg = _get_bank().config
            if cfg.enabled:
                try:
                    coord = _get_coordinator(self)
                    ptoks = (
                        _read_prompt_from_req_states_cpu(
                            getattr(self, "req_states", None), int(req_idx)
                        )
                        if coord._tp_rank == 0
                        else None
                    )
                    coord.on_request_added(int(req_idx), prompt_tokens=ptoks)
                except Exception:
                    increment_hook_fallback(
                        "cross_session_copy_hook",
                        reason="add_request qhash probe error",
                        flush=False,
                    )
                    logger.debug("Cross-session add_request hook skipped", exc_info=True)
            return res

        _wrapped_add_request._ds41_1214_cross_copy_patched = True  # type: ignore[attr-defined]
        copy_drafter_cls.add_request = _wrapped_add_request

    def _wrapped_prepare_alloc(
        self: Any,
        idx_mapping: Any,
        num_sampled: Any,
        verified: Any,
        dead_row_cut: Any,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        res = orig_prepare(
            self, idx_mapping, num_sampled, verified, dead_row_cut, *args, **kwargs
        )
        cfg = _get_bank().config
        if not cfg.enabled:
            self._ds41_xs_cached_step = None
            return res
        try:
            import torch

            if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
                self._ds41_xs_cached_step = None
                return res
            coord = _get_coordinator(self)
            coord.cfg = cfg
            self._ds41_xs_cached_step = coord.step_prepare_alloc(
                idx_mapping=idx_mapping,
                req_states=getattr(self, "req_states", None),
                alloc_gpu=getattr(self, "alloc", None),
                num_draft_steps=int(getattr(self, "num_draft_steps", 5)),
                stock_chosen_gpu=getattr(self, "chosen", None),
                temperature_gpu=getattr(self, "_ds41_xs_temperature_gpu", None),
                has_draft_logits=bool(getattr(self, "_ds41_xs_has_draft_logits", False)),
            )
        except Exception:
            self._ds41_xs_cached_step = None
            increment_hook_fallback(
                "cross_session_copy_hook",
                reason="prepare_alloc zero-sync path error",
                flush=False,
            )
            logger.debug("Cross-session prepare_alloc skipped", exc_info=True)
        return res

    def _wrapped_propose(
        self: Any,
        idx_mapping: Any,
        dspark_drafts: Any,
        dspark_confidences: Any,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        drafts, confidences, planned = orig_propose(
            self, idx_mapping, dspark_drafts, dspark_confidences, *args, **kwargs
        )
        cfg = _get_bank().config
        cached_step = getattr(self, "_ds41_xs_cached_step", None)
        self._ds41_xs_cached_step = None
        if not cfg.enabled or cached_step is None:
            return drafts, confidences, planned
        try:
            import torch

            if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
                return drafts, confidences, planned
            coord = _get_coordinator(self)
            drafts, confidences, planned = coord.step_propose(
                cached_step=cached_step,
                drafts=drafts,
                confidences=confidences,
                planned=planned,
                num_draft_steps=int(getattr(self, "num_draft_steps", 5)),
                has_draft_logits=bool(getattr(self, "_ds41_xs_has_draft_logits", False)),
            )
        except Exception:
            increment_hook_fallback(
                "cross_session_copy_hook",
                reason="propose device_merge error",
                flush=False,
            )
            logger.debug("Cross-session propose merge skipped", exc_info=True)
        return drafts, confidences, planned

    _wrapped_prepare_alloc._ds41_1214_cross_copy_patched = True  # type: ignore[attr-defined]
    _wrapped_propose._ds41_1214_cross_copy_patched = True  # type: ignore[attr-defined]
    copy_drafter_cls.prepare_alloc = _wrapped_prepare_alloc
    copy_drafter_cls.propose = _wrapped_propose

    # Wire GPUModelRunner._remove_request (qhash completion harvest) + temperature_gpu binding
    if model_runner_cls is None and is_default:
        for mod_name in (
            "vllm.v1.worker.gpu.model_runner",
            "vllm.v1.worker.gpu_model_runner",
        ):
            try:
                mod = __import__(mod_name, fromlist=["GPUModelRunner"])
                cls = getattr(mod, "GPUModelRunner", None)
                if cls is not None:
                    model_runner_cls = cls
                    break
            except (ImportError, AttributeError, RuntimeError, OSError):
                continue

    if model_runner_cls is not None:
        orig_remove = getattr(model_runner_cls, "_remove_request", None)
        if callable(orig_remove) and not getattr(
            orig_remove, "_ds41_1214_cross_copy_remove_patched", False
        ):

            def _wrapped_remove_request(self: Any, req_id: str) -> Any:
                drafter = getattr(self, "copy_drafter", None)
                coord = getattr(drafter, "_ds41_xs_coordinator", None) if drafter is not None else None
                if coord is not None:
                    try:
                        req_map = getattr(
                            getattr(self, "req_states", None), "req_id_to_index", None
                        )
                        if isinstance(req_map, dict) and req_id in req_map:
                            coord.on_request_finished(int(req_map[req_id]))
                    except Exception:
                        logger.debug("Cross-session finish harvest skipped", exc_info=True)
                return orig_remove(self, req_id)

            _wrapped_remove_request._ds41_1214_cross_copy_remove_patched = True  # type: ignore[attr-defined]
            model_runner_cls._remove_request = _wrapped_remove_request

        orig_add_reqs = getattr(model_runner_cls, "add_requests", None)
        if callable(orig_add_reqs) and not getattr(
            orig_add_reqs, "_ds41_1214_cross_copy_add_patched", False
        ):

            def _wrapped_add_requests(self: Any, scheduler_output: Any) -> Any:
                # Bind temperature.gpu & draft_logits status once onto copy_drafter (zero sync)
                drafter = getattr(self, "copy_drafter", None)
                if drafter is not None and not getattr(
                    drafter, "_ds41_xs_runner_bound", False
                ):
                    sampler = getattr(self, "sampler", None)
                    s_states = getattr(sampler, "sampling_states", None) if sampler is not None else None
                    temp_buf = getattr(s_states, "temperature", None) if s_states is not None else None
                    drafter._ds41_xs_temperature_gpu = getattr(temp_buf, "gpu", None)
                    spec = getattr(self, "speculator", None)
                    spec_cfg = getattr(self, "speculative_config", None) or getattr(
                        spec, "speculative_config", None
                    )
                    draft_method = (
                        getattr(spec, "draft_sample_method", None)
                        or getattr(spec_cfg, "draft_sample_method", None)
                        or "greedy"
                    )
                    drafter._ds41_xs_has_draft_logits = (
                        getattr(spec, "draft_logits", None) is not None
                        or str(draft_method).strip().lower() != "greedy"
                    )
                    # Only latch _ds41_xs_runner_bound once temperature.gpu is resolved!
                    if drafter._ds41_xs_temperature_gpu is not None:
                        drafter._ds41_xs_runner_bound = True
                added_in_call: set[int] | None = None
                if drafter is not None and has_drafter_add_req:
                    added_in_call = set()
                    drafter._ds41_xs_in_runner_add = added_in_call
                try:
                    res = orig_add_reqs(self, scheduler_output)
                finally:
                    if drafter is not None and has_drafter_add_req:
                        drafter._ds41_xs_in_runner_add = None
                # Populate exact prompt_token_ids directly from scheduler_output
                # (available even when RequestState defers .np writes until apply_staged_writes).
                if drafter is not None:
                    cfg = _get_bank().config
                    if cfg.enabled:
                        try:
                            new_reqs = getattr(scheduler_output, "scheduled_new_reqs", None) or ()
                            req_map = getattr(
                                getattr(self, "req_states", None), "req_id_to_index", None
                            )
                            if new_reqs and isinstance(req_map, dict):
                                coord = _get_coordinator(drafter)
                                for new_req in new_reqs:
                                    rid = getattr(new_req, "req_id", None)
                                    if rid not in req_map:
                                        continue
                                    slot = int(req_map[rid])
                                    ptoks = getattr(new_req, "prefill_token_ids", None)
                                    if ptoks is None:
                                        ptoks = getattr(new_req, "prompt_token_ids", None)
                                    if has_drafter_add_req:
                                        # CopyDrafter.add_request is the single req_gen owner on all TP ranks.
                                        # If orig_add_reqs already invoked copy_drafter.add_request(slot),
                                        # attach ptoks immediately; otherwise stage ptoks for the upcoming
                                        # copy_drafter.add_request(slot) call!
                                        if coord._tp_rank == 0 and ptoks:
                                            if added_in_call is not None and slot in added_in_call:
                                                coord.attach_deferred_prompt(slot, ptoks)
                                            else:
                                                coord.stage_deferred_prompt(slot, ptoks)
                                    else:
                                        # Fallback when CopyDrafter lacks add_request: advance unconditionally
                                        # on ALL TP ranks regardless of empty vs non-empty prompt!
                                        coord.on_request_added(
                                            slot,
                                            prompt_tokens=ptoks if coord._tp_rank == 0 else None,
                                        )
                        except Exception:
                            logger.debug("Cross-session add_requests qhash wire skipped", exc_info=True)
                return res

            _wrapped_add_requests._ds41_1214_cross_copy_add_patched = True  # type: ignore[attr-defined]
            model_runner_cls.add_requests = _wrapped_add_requests

    if is_default:
        _HOOK_INSTALLED = True
        record_hook_status(
            "cross_session_copy_hook",
            "on" if cfg_env.enabled else "idle",
            reason="" if cfg_env.enabled else "SPARK_CROSS_SESSION_COPY=0 (opt-in disabled)",
            fix="" if cfg_env.enabled else "Set SPARK_CROSS_SESSION_COPY=1 for zero-sync cross-session recall + 4-level qhash",
            detail={
                "enabled": cfg_env.enabled,
                "nongreedy": cfg_env.nongreedy,
                "qhash": cfg_env.qhash_enabled,
                "ring_slots": cfg_env.ring_slots,
                "lag_steps": cfg_env.lag_steps,
                "window_width": cfg_env.window_width,
                "anchor_check_len": cfg_env.anchor_check_len,
                "persist_dir": bool(cfg_env.persist_dir),
                "persist_dir_configured": bool(cfg_env.persist_dir),
                "replica_id": cfg_env.replica_id,
            },
        )
    return True
