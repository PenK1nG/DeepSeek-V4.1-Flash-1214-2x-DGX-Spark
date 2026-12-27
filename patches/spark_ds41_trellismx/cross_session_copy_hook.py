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


def _canonical_tenant_id(raw: Any) -> str:
    """Return canonical authenticated tenant string WITHOUT lossy character collapsing.

    Empty / whitespace-only / ``None`` maps to ``'default'``; all other authenticated
    tenant strings (e.g. ``'tenant/a'`` vs ``'tenant_a'``) are preserved verbatim so
    distinct tenants can NEVER collide on stripped punctuation.
    """
    if raw is None:
        return "default"
    s = str(raw)
    if not s or not s.strip():
        return "default"
    return s


def compute_tenant_tag64(tenant_id: Any) -> int:
    """Compute a deterministic non-zero 64-bit BLAKE2b tag over the raw canonical tenant ID."""
    canon = _canonical_tenant_id(tenant_id)
    digest = hashlib.blake2b(
        canon.encode("utf-8", "surrogatepass"),
        digest_size=8,
        person=b"ds41ten1",
    ).digest()
    val = int.from_bytes(digest, "little", signed=False)
    return val if val != 0 else 1


def compute_qhash_tenant_prefix(tenant_id: Any) -> str:
    """Encode a collision-free, delimiter-safe ``QHashStore`` key prefix carrying ``tag64`` + 128-bit digest."""
    canon = _canonical_tenant_id(tenant_id)
    if canon == "default":
        return ""
    tag64 = compute_tenant_tag64(canon)
    mac128 = hashlib.blake2b(
        canon.encode("utf-8", "surrogatepass"),
        digest_size=16,
        person=b"ds41ten2",
    ).hexdigest()
    return f"t64={tag64:016x}:{mac128}|"


def _extract_qhash_key_tenant_tag(key_str: str) -> int:
    """Extract the 64-bit ``tenant_tag`` from a ``QHashStore`` key (``0`` on malformed scoped header)."""
    if key_str.startswith("t64="):
        bar = key_str.find("|")
        if bar <= 4:
            return 0
        header = key_str[4:bar]
        hex_tag = header.split(":", 1)[0]
        if len(hex_tag) != 16:
            return 0
        try:
            val = int(hex_tag, 16)
        except ValueError:
            return 0
        return val if (0 < val <= 0xFFFFFFFFFFFFFFFF) else 0
    if key_str.startswith("t="):
        bar = key_str.find("|")
        if bar <= 2:
            return 0
        return compute_tenant_tag64(key_str[2:bar])
    return DEFAULT_TENANT_TAG64


DEFAULT_TENANT_TAG64: int = compute_tenant_tag64("default")
V080_RECALL_SLRU_MAX_BYTES_DEFAULT: int = 6_815_744  # 6.5 MiB hard ceiling
V080_RECALL_HALF_LIFE_S_DEFAULT: float = 180.0
V080_RECALL_REQ_HALF_LIFE_DEFAULT: int = 128
V080_RECALL_WINDOW_FRAC_DEFAULT: float = 0.25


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
    recall_slru: bool = False
    slru_max_bytes: int = V080_RECALL_SLRU_MAX_BYTES_DEFAULT
    slru_window_fraction: float = V080_RECALL_WINDOW_FRAC_DEFAULT
    slru_half_life_s: float = V080_RECALL_HALF_LIFE_S_DEFAULT
    slru_req_half_life: int = V080_RECALL_REQ_HALF_LIFE_DEFAULT
    tenant_id: str = ""
    single_tenant: bool = False

    @property
    def allows_unscoped_default_fallback(self) -> bool:
        """Permit fallback to default/configured namespace ONLY when explicitly
        configured as single-tenant (`SPARK_RECALL_SINGLE_TENANT=1` or explicit `SPARK_TENANT_ID`)."""
        return bool(self.single_tenant or str(self.tenant_id).strip())

    @property
    def window_width(self) -> int:
        """Total wide-window token capacity ``anchor_check_len + max_offset + max_drafts``."""
        return max(1, int(self.anchor_check_len)) + self.max_offset + self.max_drafts

    @classmethod
    def from_env(cls) -> "CrossSessionCopyConfig":
        persist = os.environ.get("SPARK_CROSS_SESSION_COPY_DIR", "").strip()
        replica_id = _sanitize_replica_id(os.environ.get("SPARK_REPLICA_ID", ""))
        raw_tenant_env = os.environ.get("SPARK_TENANT_ID", "")
        tenant_id = raw_tenant_env if raw_tenant_env.strip() else ""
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
            max_entries=max(64, max_entries),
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
            recall_slru=_env_bool("SPARK_V080_RECALL_SLRU", False),
            slru_max_bytes=max(
                262_144,
                min(
                    V080_RECALL_SLRU_MAX_BYTES_DEFAULT,
                    _env_int(
                        "SPARK_V080_RECALL_MAX_BYTES",
                        V080_RECALL_SLRU_MAX_BYTES_DEFAULT,
                    ),
                ),
            ),
            slru_window_fraction=max(
                0.05,
                min(
                    0.50,
                    _env_float(
                        "SPARK_V080_RECALL_WINDOW_FRAC",
                        V080_RECALL_WINDOW_FRAC_DEFAULT,
                    ),
                ),
            ),
            slru_half_life_s=max(
                1.0,
                _env_float(
                    "SPARK_V080_RECALL_HALF_LIFE_S",
                    V080_RECALL_HALF_LIFE_S_DEFAULT,
                ),
            ),
            slru_req_half_life=max(
                1,
                _env_int(
                    "SPARK_V080_RECALL_REQ_HALF_LIFE",
                    V080_RECALL_REQ_HALF_LIFE_DEFAULT,
                ),
            ),
            tenant_id=tenant_id,
            single_tenant=_env_bool("SPARK_RECALL_SINGLE_TENANT", False),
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
DS41NGB2_V3_VERSION: int = 3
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
    version: int = DS41NGB2_VERSION,
    timestamps: Sequence[float] | None = None,
    scores: Sequence[float] | None = None,
    seg_flags: Sequence[int] | None = None,
    tenant_tags: Sequence[int] | None = None,
) -> bytes:
    """Encode ``[(ngram_key, continuation), ...]`` into compact ``DS41NGB2`` binary.

    - ``version == 2`` (default): compact v0.7.0 format ``cont_lens + tok_bytes``.
    - ``version == 3`` (v0.8.0-S2 timestamped SLRU extension): appends per-entry
      ``seg_flags[N]``, ``timestamps_f64[N]``, ``scores_f32[N]``, and
      ``tenant_tags_u64[N]`` inside the CRC32C-verified body.
    """
    ver = int(version)
    if ver not in (DS41NGB2_VERSION, DS41NGB2_V3_VERSION):
        raise ValueError(f"Unsupported DS41NGB2 version: {ver}")
    n = int(ngram_size)
    cont_lens = bytearray()
    seg_arr = bytearray()
    ts_arr = array("d")
    score_arr = array("f")
    tenant_arr = array("Q")
    tok_arr = array("I")
    valid = 0
    for idx, (kt, vt) in enumerate(entries):
        if len(kt) != n or not vt or len(vt) > 255:
            continue
        if any(int(x) < 0 for x in kt) or any(int(x) < 0 for x in vt):
            continue
        cont_lens.append(len(vt))
        tok_arr.extend(int(x) & 0xFFFFFFFF for x in kt)
        tok_arr.extend(int(x) & 0xFFFFFFFF for x in vt)
        if ver == DS41NGB2_V3_VERSION:
            sf_v = (
                int(seg_flags[idx]) & 0xFF
                if (seg_flags is not None and idx < len(seg_flags))
                else 1
            )
            ts_v = (
                float(timestamps[idx])
                if (timestamps is not None and idx < len(timestamps))
                else 0.0
            )
            sc_v = (
                float(scores[idx])
                if (scores is not None and idx < len(scores))
                else 1.0
            )
            tt_v = (
                int(tenant_tags[idx]) & 0xFFFFFFFFFFFFFFFF
                if (tenant_tags is not None and idx < len(tenant_tags))
                else DEFAULT_TENANT_TAG64
            )
            seg_arr.append(sf_v)
            ts_arr.append(ts_v)
            score_arr.append(sc_v)
            tenant_arr.append(tt_v)
        valid += 1

    if sys.byteorder != "little":
        tc = array("I", tok_arr)
        tc.byteswap()
        tok_bytes = tc.tobytes()
    else:
        tok_bytes = tok_arr.tobytes()

    if ver == DS41NGB2_V3_VERSION:
        if sys.byteorder != "little":
            ts_c = array("d", ts_arr)
            ts_c.byteswap()
            sc_c = array("f", score_arr)
            sc_c.byteswap()
            tt_c = array("Q", tenant_arr)
            tt_c.byteswap()
            meta_bytes = (
                bytes(seg_arr) + ts_c.tobytes() + sc_c.tobytes() + tt_c.tobytes()
            )
        else:
            meta_bytes = (
                bytes(seg_arr)
                + ts_arr.tobytes()
                + score_arr.tobytes()
                + tenant_arr.tobytes()
            )
        body = bytes(cont_lens) + meta_bytes + tok_bytes
    else:
        body = bytes(cont_lens) + tok_bytes

    body_crc = _recall_crc32c(body) if body else 0
    rep_padded = str(replica_id or "").encode("utf-8")[:32].ljust(32, b"\x00")
    hdr_zero = DS41NGB2_HDR_STRUCT.pack(
        DS41NGB2_MAGIC,
        ver,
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
        ver,
        n,
        valid,
        len(tok_arr),
        body_crc,
        hdr_crc,
        rep_padded,
    )
    return hdr_final + body


def encode_ds41ngb2_compact(
    *,
    ngram_size: int,
    cont_lens: bytearray,
    seg_arr: bytearray,
    ts_arr: "array[float]",
    score_arr: "array[float]",
    tenant_arr: "array[int]",
    tok_arr: "array[int]",
    replica_id: str = "",
) -> bytes:
    """Encode a compact ``FlatNgramSLRUBank`` slab snapshot directly to ``DS41NGB2`` v3 off-lock."""
    n = int(ngram_size)
    valid = len(cont_lens)
    if sys.byteorder != "little":
        tc = array("I", tok_arr)
        tc.byteswap()
        tok_bytes = tc.tobytes()
        ts_c = array("d", ts_arr)
        ts_c.byteswap()
        sc_c = array("f", score_arr)
        sc_c.byteswap()
        tt_c = array("Q", tenant_arr)
        tt_c.byteswap()
        meta_bytes = (
            bytes(seg_arr) + ts_c.tobytes() + sc_c.tobytes() + tt_c.tobytes()
        )
    else:
        tok_bytes = tok_arr.tobytes()
        meta_bytes = (
            bytes(seg_arr)
            + ts_arr.tobytes()
            + score_arr.tobytes()
            + tenant_arr.tobytes()
        )
    body = bytes(cont_lens) + meta_bytes + tok_bytes
    body_crc = _recall_crc32c(body) if body else 0
    rep_padded = str(replica_id or "").encode("utf-8")[:32].ljust(32, b"\x00")
    hdr_zero = DS41NGB2_HDR_STRUCT.pack(
        DS41NGB2_MAGIC,
        DS41NGB2_V3_VERSION,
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
        DS41NGB2_V3_VERSION,
        n,
        valid,
        len(tok_arr),
        body_crc,
        hdr_crc,
        rep_padded,
    )
    return hdr_final + body


def decode_ds41ngb2_v3(
    raw: bytes | memoryview,
    *,
    expected_ngram_size: int,
    min_continuation: int = 1,
    max_drafts: int = 64,
    allowed_tenant_tag: int | None = None,
) -> (
    tuple[
        int,
        int,
        list[tuple[tuple[int, ...], tuple[int, ...], float, float, int, int]],
    ]
    | None
):
    """Validate CRC32C and decode ``DS41NGB2`` v2 or v3 binary with timestamps & tenant tags.

    Returns ``(version, file_ngram_size, [(kt, vt, ts, score, seg_flag, tenant_tag), ...])``
    or ``None`` on CRC / format corruption.
    """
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
    if magic != DS41NGB2_MAGIC or version not in (
        DS41NGB2_VERSION,
        DS41NGB2_V3_VERSION,
    ):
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
        return (int(version), int(file_n), [])

    v3_meta_per_entry = 1 + 8 + 4 + 8  # seg(1) + ts(8) + score(4) + tenant(8) = 21 B
    expected_body = (
        num_entries + total_tokens * 4
        if version == DS41NGB2_VERSION
        else num_entries * (1 + v3_meta_per_entry) + total_tokens * 4
    )
    if body.nbytes != expected_body:
        return None

    lens_mv = body[:num_entries]
    if version == DS41NGB2_V3_VERSION:
        off_seg = num_entries
        off_ts = off_seg + num_entries
        off_sc = off_ts + num_entries * 8
        off_tt = off_sc + num_entries * 4
        off_tok = off_tt + num_entries * 8
        seg_mv = body[off_seg:off_ts]
        ts_arr = array("d")
        ts_arr.frombytes(body[off_ts:off_sc])
        sc_arr = array("f")
        sc_arr.frombytes(body[off_sc:off_tt])
        tt_arr = array("Q")
        tt_arr.frombytes(body[off_tt:off_tok])
        if sys.byteorder != "little":
            ts_arr.byteswap()
            sc_arr.byteswap()
            tt_arr.byteswap()
        tok_mv = body[off_tok:]
    else:
        seg_mv = None
        ts_arr = None
        sc_arr = None
        tt_arr = None
        tok_mv = body[num_entries:]

    tok_arr = array("I")
    tok_arr.frombytes(tok_mv)
    if sys.byteorder != "little":
        tok_arr.byteswap()

    out: list[tuple[tuple[int, ...], tuple[int, ...], float, float, int, int]] = []
    n = int(file_n)
    cur = 0
    for i in range(num_entries):
        clen = int(lens_mv[i])
        if cur + n + clen > total_tokens:
            return None
        kt = tuple(tok_arr[cur : cur + n])
        vt = tuple(tok_arr[cur + n : cur + n + min(clen, int(max_drafts))])
        cur += n + clen
        if len(vt) < min_continuation:
            continue
        if version == DS41NGB2_V3_VERSION:
            assert seg_mv is not None and ts_arr is not None
            assert sc_arr is not None and tt_arr is not None
            tt_val = int(tt_arr[i])
            if allowed_tenant_tag is not None and tt_val != int(allowed_tenant_tag):
                continue
            out.append(
                (kt, vt, float(ts_arr[i]), float(sc_arr[i]), int(seg_mv[i]), tt_val)
            )
        else:
            if (
                allowed_tenant_tag is not None
                and int(allowed_tenant_tag) != DEFAULT_TENANT_TAG64
            ):
                continue
            out.append((kt, vt, 0.0, 1.0, 1, DEFAULT_TENANT_TAG64))
    if cur != total_tokens:
        return None
    return (int(version), n, out)


def decode_ds41ngb2(
    raw: bytes | memoryview,
    *,
    expected_ngram_size: int,
    min_continuation: int = 1,
    max_drafts: int = 64,
    allowed_tenant_tag: int | None = DEFAULT_TENANT_TAG64,
) -> tuple[int, list[tuple[tuple[int, ...], tuple[int, ...]]]] | None:
    """Validate CRC32C and decode ``DS41NGB2`` -> ``(file_ngram_size, [(kt, vt), ...])``.

    P0-7 Security Invariant: Because this 2-tuple compatibility decoder returns unscoped
    ``(kt, vt)`` pairs, ``allowed_tenant_tag`` defaults to ``DEFAULT_TENANT_TAG64`` so
    private non-default ``DS41NGB2`` v3 entries can NEVER have their tenant tags stripped
    into an unscoped default namespace. Call ``decode_ds41ngb2_v3`` to preserve per-row
    ``tenant_tag`` metadata across multi-tenant snapshots.
    """
    res = decode_ds41ngb2_v3(
        raw,
        expected_ngram_size=expected_ngram_size,
        min_continuation=min_continuation,
        max_drafts=max_drafts,
        allowed_tenant_tag=allowed_tenant_tag,
    )
    if res is None:
        return None
    _ver, file_n, rows = res
    return (file_n, [(kt, vt) for kt, vt, _ts, _sc, _sf, _tt in rows])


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
        allowed_tenant_tag: int | None = None,
        defer_peer_sync: bool = False,
    ) -> None:
        self.max_entries = max(1, int(max_entries))
        self.min_continuation = max(1, int(min_continuation))
        self.max_output_tokens = max(32, int(max_output_tokens))
        self.persist_root: Path | None = Path(persist_dir) if persist_dir else None
        self.replica_id: str = _sanitize_replica_id(replica_id)
        self.peer_sync_interval_s = max(0.05, float(peer_sync_interval_s))
        self.allowed_tenant_tag: int | None = (
            None if allowed_tenant_tag is None else int(allowed_tenant_tag)
        )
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
        self._seed_entries: dict[str, dict[str, tuple[int, tuple[int, ...], float]]] = {}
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
            if not defer_peer_sync:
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
            self._seed_entries.clear()
            self._peer_file_sig.clear()
            self._disk_dirty = False

    def record_completion(
        self,
        prompt_tokens: Sequence[int],
        output_tokens: Sequence[int],
        *,
        persist_now: bool = False,
        on_dirty: Any | None = None,
        tenant_id: str = "",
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
        t_prefix = compute_qhash_tenant_prefix(tenant_id)
        now_ts = time.time()
        with self._lock:
            self._mutation_epoch += 1
            journal = self._live_journal
            for level, key in keys:
                scoped = f"{t_prefix}{level}:{key}"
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

    def probe(self, prompt_tokens: Sequence[int], *, tenant_id: str = "") -> QHashMatch | None:
        """Probe all 4 levels from most-specific (full) to least-specific (tail32)."""
        keys = compute_qhash_keys(prompt_tokens)
        if not keys:
            return None
        t_prefix = compute_qhash_tenant_prefix(tenant_id)
        with self._lock:
            for level, key in keys:
                scoped = f"{t_prefix}{level}:{key}"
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
        is_private_tenant_store = (
            self.allowed_tenant_tag is not None
            and int(self.allowed_tenant_tag) != DEFAULT_TENANT_TAG64
        )
        if write_legacy_json is None:
            write_legacy_json = (
                not is_private_tenant_store
                and not _env_bool("SPARK_RECALL_BINARY_ONLY", False)
            )
        elif is_private_tenant_store:
            # P0-7 Fix: Prohibit legacy JSON exports for private non-default tenant stores!
            write_legacy_json = False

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
            elif is_private_tenant_store:
                json_target = None
                bin_target = (
                    path.with_name(QHASH_BIN_FILENAME)
                    if path.name == QHASH_JSON_FILENAME
                    else path.with_suffix(".bin")
                )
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
        # v2.bin mtime_ns >= v1.json mtime_ns! Never emit private tenant keys to legacy JSON!
        if json_target is not None:
            entries_json = [
                {"k": k, "a": anchor, "c": list(cont), "t": round(ts, 3)}
                for k, anchor, cont, ts in raw_items
                if _extract_qhash_key_tenant_tag(k) == DEFAULT_TENANT_TAG64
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
        allowed_tenant_tag: int | None = None,
        collect_scoped_continuations: list[tuple[int, tuple[int, ...]]] | None = None,
    ) -> int:
        loaded = 0
        for k, anchor_int, cont_tuple, ts in parsed:
            entry_tt = _extract_qhash_key_tenant_tag(k)
            if entry_tt <= 0:
                continue
            if allowed_tenant_tag is not None and entry_tt != int(allowed_tenant_tag):
                continue
            if collect_keys is not None:
                collect_keys.add(k)
            existing = store_map.get(k)
            if is_seed:
                if k in non_seed_set:
                    if collect_continuations is not None:
                        collect_continuations.append(cont_tuple)
                    if collect_scoped_continuations is not None:
                        collect_scoped_continuations.append((entry_tt, cont_tuple))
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
            if collect_scoped_continuations is not None:
                collect_scoped_continuations.append((entry_tt, cont_tuple))
        return loaded

    def load_from_disk(
        self,
        path: Path | None = None,
        *,
        collect_continuations: list[tuple[int, ...]] | None = None,
        collect_scoped_continuations: list[tuple[int, tuple[int, ...]]] | None = None,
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
            scoped_tmp: list[tuple[int, tuple[int, ...]]] | None = (
                [] if collect_scoped_continuations is not None else None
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
                    allowed_tenant_tag=self.allowed_tenant_tag,
                    collect_scoped_continuations=scoped_tmp,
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
        if collect_scoped_continuations is not None and scoped_tmp:
            collect_scoped_continuations.extend(scoped_tmp)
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
        seed_entries_map: dict[str, dict[str, tuple[int, tuple[int, ...], float]]] | None = None,
        new_entries_for_seed: dict[str, tuple[int, tuple[int, ...], float]] | None = None,
    ) -> int:
        old_keys = seed_keys_map.get(seed_name)
        if keep_keys:
            seed_keys_map.pop(seed_name, None)
            seed_keys_map[seed_name] = keep_keys
            if seed_entries_map is not None and new_entries_for_seed is not None:
                seed_entries_map.pop(seed_name, None)
                seed_entries_map[seed_name] = dict(new_entries_for_seed)
        else:
            seed_keys_map.pop(seed_name, None)
            if seed_entries_map is not None:
                seed_entries_map.pop(seed_name, None)
        if not old_keys:
            return 0
        removed = old_keys - keep_keys
        evicted = 0
        if removed:
            for k in removed:
                if k in non_seed_set:
                    continue
                surviving_val = None
                has_survivor = False
                for other_name, other_keys in reversed(list(seed_keys_map.items())):
                    if other_name != seed_name and k in other_keys:
                        has_survivor = True
                        if seed_entries_map is not None:
                            surviving_val = seed_entries_map.get(other_name, {}).get(k)
                        break
                if has_survivor:
                    if surviving_val is not None:
                        store_map[k] = surviving_val
                    continue
                if store_map.pop(k, None) is not None:
                    evicted += 1
        return evicted

    def _evict_seed_keys_locked(self, seed_name: str, keep_keys: set[str]) -> int:
        return self._evict_seed_keys_in_maps(
            seed_name,
            keep_keys,
            self._store,
            self._non_seed_keys,
            self._seed_keys,
            self._seed_entries,
        )

    def sync_from_peers(
        self,
        *,
        force: bool = False,
        collect_continuations: list[tuple[int, ...]] | None = None,
        collect_scoped_continuations: list[tuple[int, tuple[int, ...]]] | None = None,
        collect_seed_continuations: dict[str, list[tuple[int, ...]]] | None = None,
        collect_scoped_seed_continuations: (
            dict[str, list[tuple[int, tuple[int, ...]]]] | None
        ) = None,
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
            seed_ent_m: dict[str, dict[str, tuple[int, tuple[int, ...], float]]],
        ) -> tuple[
            int,
            int,
            list[tuple[int, ...]],
            list[tuple[int, tuple[int, ...]]],
            dict[str, list[tuple[int, ...]]],
            dict[str, list[tuple[int, tuple[int, ...]]]],
        ]:
            merged_cnt = 0
            evicted_cnt = 0
            p_conts: list[tuple[int, ...]] = []
            p_scoped: list[tuple[int, tuple[int, ...]]] = []
            s_conts_map: dict[str, list[tuple[int, ...]]] = {}
            s_scoped_map: dict[str, list[tuple[int, tuple[int, ...]]]] = {}
            for _dkey, pname, _fsig, is_s, entries_list in parsed_jobs:
                if is_s:
                    new_k: set[str] = set()
                    sc: list[tuple[int, ...]] = []
                    sc_scoped: list[tuple[int, tuple[int, ...]]] = []
                    merged_cnt += self._apply_parsed_entries_to_maps(
                        entries_list,
                        store_m,
                        non_seed_m,
                        max_entries=self.max_entries,
                        is_seed=True,
                        force_update=True,
                        collect_continuations=sc,
                        collect_keys=new_k,
                        allowed_tenant_tag=self.allowed_tenant_tag,
                        collect_scoped_continuations=sc_scoped,
                    )
                    new_ent_map = {
                        ek: store_m[ek]
                        for ek in new_k
                        if ek in store_m and ek not in non_seed_m
                    }
                    evicted_cnt += self._evict_seed_keys_in_maps(
                        pname,
                        set(new_ent_map),
                        store_m,
                        non_seed_m,
                        seed_m,
                        seed_ent_m,
                        new_ent_map,
                    )
                    s_conts_map[pname] = sc
                    s_scoped_map[pname] = sc_scoped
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
                        allowed_tenant_tag=self.allowed_tenant_tag,
                        collect_scoped_continuations=p_scoped,
                    )
            for sname in list(seed_m):
                if sname not in seen_seed_dirs:
                    evicted_cnt += self._evict_seed_keys_in_maps(
                        sname, set(), store_m, non_seed_m, seed_m, seed_ent_m
                    )
                    s_conts_map[sname] = []
                    s_scoped_map[sname] = []
            # Prune any seed ownership records whose keys were evicted from `store_m` or promoted to `non_seed_m`
            for sname_live in list(seed_ent_m):
                cur_ent = seed_ent_m[sname_live]
                surv_ent = {
                    ek: ev
                    for ek, ev in cur_ent.items()
                    if ek in store_m and ek not in non_seed_m
                }
                if surv_ent:
                    seed_ent_m[sname_live] = surv_ent
                else:
                    seed_ent_m.pop(sname_live, None)
            # NEW-1 Fix (#553/#558): Enforce global `self.max_entries` cap across seed metadata & rebuild `seed_m`!
            cap_q = max(1, int(self.max_entries))
            total_q_seed = sum(len(v) for v in seed_ent_m.values())
            while total_q_seed > cap_q and seed_ent_m:
                oldest_sname = next(iter(seed_ent_m))
                oldest_map = seed_ent_m[oldest_sname]
                if not oldest_map:
                    seed_ent_m.pop(oldest_sname, None)
                    continue
                drop_k = next(iter(oldest_map))
                oldest_map.pop(drop_k, None)
                total_q_seed -= 1
                if not oldest_map:
                    seed_ent_m.pop(oldest_sname, None)
                if drop_k not in non_seed_m and not any(
                    drop_k in om for om in seed_ent_m.values()
                ):
                    if store_m.pop(drop_k, None) is not None:
                        evicted_cnt += 1
            seed_m.clear()
            for sname_fin, ent_fin in seed_ent_m.items():
                if ent_fin:
                    seed_m[sname_fin] = set(ent_fin.keys())
            return (
                merged_cnt,
                evicted_cnt,
                p_conts,
                p_scoped,
                s_conts_map,
                s_scoped_map,
            )

        with self._cow_lock:
            with self._lock:
                self._clear_during_cow = False
                self._live_journal = []
                shadow_store = OrderedDict(self._store)
                shadow_non_seed = set(self._non_seed_keys)
                shadow_seeds = {k: set(v) for k, v in self._seed_keys.items()}
                shadow_seed_entries = {
                    k: dict(v) for k, v in self._seed_entries.items()
                }

            try:
                (
                    merged,
                    evicted_total,
                    peer_c,
                    peer_scoped_c,
                    seed_c_map,
                    seed_scoped_map,
                ) = _apply_all(
                    shadow_store,
                    shadow_non_seed,
                    shadow_seeds,
                    shadow_seed_entries,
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
                            self._seed_entries = shadow_seed_entries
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
                            self._seed_entries = shadow_seed_entries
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
        if collect_scoped_continuations is not None and peer_scoped_c:
            collect_scoped_continuations.extend(peer_scoped_c)
        if collect_seed_continuations is not None and seed_c_map:
            collect_seed_continuations.update(seed_c_map)
        if collect_scoped_seed_continuations is not None and seed_scoped_map:
            collect_scoped_seed_continuations.update(seed_scoped_map)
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


_SEG_FREE = 0
_SEG_WINDOW = 1
_SEG_PROTECTED = 2
_SEG_SEED_BIT = 0x80


def _hash_ngram_tenant64(tenant_tag: int, key: Sequence[int]) -> int:
    """Fast deterministic non-zero 64-bit SplitMix64 hash over ``(tenant_tag, key)``."""
    h = (int(tenant_tag) ^ 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    for tok in key:
        x = (h ^ ((int(tok) & 0xFFFFFFFF) + 0x9E3779B97F4A7C15)) & 0xFFFFFFFFFFFFFFFF
        x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        h = (x ^ (x >> 31)) & 0xFFFFFFFFFFFFFFFF
    return h if h != 0 else 1


class FlatNgramSLRUBank:
    """Pure-stdlib ``< 6.5 MiB`` flat-arena 2-Segment SLRU (25% Window / 75% Protected) n-gram bank.

    Silicon & Prompt-Agnostic Contracts (#521 / #524, ``SPARK_V080_RECALL_SLRU=1``):
      - **Zero Python tuple/dict heap bloat**: stores all keys, continuations, timestamps,
        decayed weights, tenant tags, doubly-linked SLRU lists, and open-addressed hash
        directory inside contiguous ``array`` / ``bytearray`` slabs strictly ``< 6.5 MiB``.
      - **Exponential Half-Life Decay (``T_{1/2} = 180s`` / ``128`` reqs)**: effective weight
        ``w_eff = score * 0.5 ** (dt_s / half_life_s + d_req / req_half_life)`` decays old
        Protected entries below ``0.5`` within ~3 min so ANY Harness system-prompt or tool
        schema refactor adapts automatically with ZERO hardcoded strings.
      - **Strict Tenant Isolation**: 64-bit ``tenant_tag`` per slot prevents any cross-tenant
        n-gram hit or overwrite.
    """

    def __init__(
        self,
        *,
        ngram_size: int = 8,
        max_drafts: int = 31,
        max_entries: int = 24_576,
        max_bytes: int = V080_RECALL_SLRU_MAX_BYTES_DEFAULT,
        window_fraction: float = V080_RECALL_WINDOW_FRAC_DEFAULT,
        half_life_s: float = V080_RECALL_HALF_LIFE_S_DEFAULT,
        req_half_life: int = V080_RECALL_REQ_HALF_LIFE_DEFAULT,
    ) -> None:
        self.ngram_size = max(4, min(16, int(ngram_size)))
        self.max_drafts = max(1, min(64, int(max_drafts)))
        self.slot_stride = self.ngram_size + self.max_drafts
        self.max_bytes = max(262_144, min(V080_RECALL_SLRU_MAX_BYTES_DEFAULT, int(max_bytes)))
        self.half_life_s = max(1.0, float(half_life_s))
        self.req_half_life = max(1, int(req_half_life))

        cap = self._compute_safe_capacity(int(max_entries), self.max_bytes)
        self.capacity = cap
        self.window_cap = max(1, int(round(cap * float(window_fraction))))
        if self.window_cap >= cap and cap > 1:
            self.window_cap = cap - 1
        self.protected_cap = max(1, cap - self.window_cap)

        dir_sz = 16
        while dir_sz < cap * 2:
            dir_sz <<= 1
        self._dir_size = dir_sz
        self._dir_mask = dir_sz - 1

        self.tok_arena = array("I", [0]) * (cap * self.slot_stride)
        self.key_hashes = array("Q", [0]) * cap
        self.tenant_tags = array("Q", [0]) * cap
        self.cont_len = bytearray(cap)
        self.seg_flag = bytearray(cap)
        self.prev_idx = array("i", [-1]) * cap
        self.next_idx = array("i", [-1]) * cap
        self.updated_ts = array("d", [0.0]) * cap
        self.hit_score = array("f", [0.0]) * cap
        self.entry_req_seq = array("I", [0]) * cap
        self.slot_gen = array("I", [0]) * cap
        self.dir_hash = array("Q", [0]) * dir_sz
        self.dir_slot = array("i", [-1]) * dir_sz

        self.req_seq: int = 0
        self._gen_counter: int = 0
        self._win_head = -1
        self._win_tail = -1
        self._win_count = 0
        self._prot_head = -1
        self._prot_tail = -1
        self._prot_count = 0
        self._free_head = 0
        for i in range(cap - 1):
            self.next_idx[i] = i + 1
        if cap > 0:
            self.next_idx[cap - 1] = -1

    def _next_slot_gen(self) -> int:
        nxt = (self._gen_counter + 1) & 0xFFFFFFFF
        if nxt == 0:
            nxt = 1
        self._gen_counter = nxt
        return nxt

    def get_slot_gen(self, slot: int) -> int:
        if 0 <= int(slot) < self.capacity:
            return int(self.slot_gen[int(slot)])
        return 0

    def _compute_safe_capacity(self, requested: int, budget_bytes: int) -> int:
        # Per-slot bytes: tok_arena(4*stride) + key_hash(8) + tenant(8) + cont_len(1)
        # + seg(1) + prev(4) + next(4) + ts(8) + score(4) + req_seq(4) + slot_gen(4)
        # = 46 + 4*stride. Directory uses pow2ceil(2*C) * 12 bytes + ~16 KiB overhead.
        per_slot = 46 + 4 * self.slot_stride
        usable = max(65_536, budget_bytes - 16_384)
        hi = max(16, min(int(requested), usable // per_slot))
        while hi > 16:
            dir_sz = 16
            while dir_sz < hi * 2:
                dir_sz <<= 1
            est = hi * per_slot + dir_sz * 12
            if est <= usable:
                break
            hi -= 64 if hi > 128 else 1
        return max(16, hi)

    def memory_bytes(self) -> int:
        """Exact total resident byte footprint across all flat buffers."""
        return sum(
            sys.getsizeof(buf)
            for buf in (
                self.tok_arena,
                self.key_hashes,
                self.tenant_tags,
                self.cont_len,
                self.seg_flag,
                self.prev_idx,
                self.next_idx,
                self.updated_ts,
                self.hit_score,
                self.entry_req_seq,
                self.slot_gen,
                self.dir_hash,
                self.dir_slot,
            )
        )

    def __len__(self) -> int:
        return self._win_count + self._prot_count

    @property
    def window_size(self) -> int:
        return self._win_count

    @property
    def protected_size(self) -> int:
        return self._prot_count

    def clear(self) -> None:
        cap = self.capacity
        for i in range(self._dir_size):
            self.dir_hash[i] = 0
            self.dir_slot[i] = -1
        for i in range(cap):
            self.seg_flag[i] = 0
            self.cont_len[i] = 0
            self.slot_gen[i] = 0
            self.prev_idx[i] = -1
            self.next_idx[i] = (i + 1) if (i + 1 < cap) else -1
        self._win_head = self._win_tail = -1
        self._prot_head = self._prot_tail = -1
        self._win_count = self._prot_count = 0
        self._free_head = 0 if cap > 0 else -1

    def advance_request_clock(self, steps: int = 1) -> int:
        self.req_seq = (self.req_seq + max(0, int(steps))) & 0x7FFFFFFF
        return self.req_seq

    def slot_decayed_weight(
        self, slot: int, *, now_s: float | None = None, req_seq: int | None = None
    ) -> float:
        now = time.time() if now_s is None else float(now_s)
        rseq = self.req_seq if req_seq is None else int(req_seq)
        dt = max(0.0, now - float(self.updated_ts[slot]))
        dreq = max(0, rseq - int(self.entry_req_seq[slot]))
        halves = (dt / self.half_life_s) + (float(dreq) / float(self.req_half_life))
        if halves >= 60.0:
            return 0.0
        return float(self.hit_score[slot]) * (0.5**halves)

    def _key_matches_slot(
        self, slot: int, tenant_tag: int, key: Sequence[int]
    ) -> bool:
        if self.tenant_tags[slot] != tenant_tag:
            return False
        base = slot * self.slot_stride
        arena = self.tok_arena
        for j in range(self.ngram_size):
            if arena[base + j] != (int(key[j]) & 0xFFFFFFFF):
                return False
        return True

    def _dir_find(self, kh: int, tenant_tag: int, key: Sequence[int]) -> int:
        mask = self._dir_mask
        idx = kh & mask
        dh = self.dir_hash
        ds = self.dir_slot
        while True:
            cur_h = dh[idx]
            if cur_h == 0:
                return -1
            if cur_h == kh:
                slot = ds[idx]
                if slot >= 0 and self._key_matches_slot(slot, tenant_tag, key):
                    return slot
            idx = (idx + 1) & mask

    def _dir_insert(self, kh: int, slot: int) -> None:
        mask = self._dir_mask
        idx = kh & mask
        dh = self.dir_hash
        ds = self.dir_slot
        while dh[idx] != 0:
            if ds[idx] == slot:
                dh[idx] = kh
                return
            idx = (idx + 1) & mask
        dh[idx] = kh
        ds[idx] = slot

    def _dir_remove(self, kh: int, slot: int) -> None:
        mask = self._dir_mask
        idx = kh & mask
        dh = self.dir_hash
        ds = self.dir_slot
        while dh[idx] != 0:
            if dh[idx] == kh and ds[idx] == slot:
                # Backward-shift deletion keeps probe chains compact with zero tombstones!
                hole = idx
                scan = (hole + 1) & mask
                while dh[scan] != 0:
                    natural = dh[scan] & mask
                    # True iff `natural` does NOT lie cyclically in `(hole, scan]`
                    in_range = (
                        (hole < natural <= scan)
                        if hole <= scan
                        else (natural > hole or natural <= scan)
                    )
                    if not in_range:
                        dh[hole] = dh[scan]
                        ds[hole] = ds[scan]
                        hole = scan
                    scan = (scan + 1) & mask
                dh[hole] = 0
                ds[hole] = -1
                return
            idx = (idx + 1) & mask

    def _unlink(self, slot: int) -> None:
        seg = self.seg_flag[slot] & 0x03
        prv = self.prev_idx[slot]
        nxt = self.next_idx[slot]
        if seg == _SEG_WINDOW:
            if prv >= 0:
                self.next_idx[prv] = nxt
            else:
                self._win_head = nxt
            if nxt >= 0:
                self.prev_idx[nxt] = prv
            else:
                self._win_tail = prv
            self._win_count -= 1
        elif seg == _SEG_PROTECTED:
            if prv >= 0:
                self.next_idx[prv] = nxt
            else:
                self._prot_head = nxt
            if nxt >= 0:
                self.prev_idx[nxt] = prv
            else:
                self._prot_tail = prv
            self._prot_count -= 1
        self.prev_idx[slot] = -1
        self.next_idx[slot] = -1
        self.seg_flag[slot] &= _SEG_SEED_BIT

    def _push_mru(self, slot: int, seg: int) -> None:
        seed_bit = self.seg_flag[slot] & _SEG_SEED_BIT
        self.seg_flag[slot] = seed_bit | seg
        self.prev_idx[slot] = -1
        if seg == _SEG_WINDOW:
            old_h = self._win_head
            self.next_idx[slot] = old_h
            if old_h >= 0:
                self.prev_idx[old_h] = slot
            else:
                self._win_tail = slot
            self._win_head = slot
            self._win_count += 1
        else:
            old_h = self._prot_head
            self.next_idx[slot] = old_h
            if old_h >= 0:
                self.prev_idx[old_h] = slot
            else:
                self._prot_tail = slot
            self._prot_head = slot
            self._prot_count += 1

    def _evict_one_slot(self, now_s: float) -> int:
        # Prefer evicting a stale Protected LRU tail once it has decayed below 0.5
        # (>= 1 half-life idle) and below Window LRU tail, guaranteeing <~3 min
        # adaptation after any prompt/schema refactor even when Protected is full!
        victim = -1
        if self._prot_tail >= 0 and self._win_tail >= 0:
            p_w = self.slot_decayed_weight(self._prot_tail, now_s=now_s)
            w_w = self.slot_decayed_weight(self._win_tail, now_s=now_s)
            if p_w < 0.5 and p_w <= w_w:
                victim = self._prot_tail
            else:
                victim = self._win_tail
        elif self._win_tail >= 0:
            victim = self._win_tail
        elif self._prot_tail >= 0:
            victim = self._prot_tail
        if victim < 0:
            return -1
        self._dir_remove(self.key_hashes[victim], victim)
        self._unlink(victim)
        self.seg_flag[victim] = 0
        self.cont_len[victim] = 0
        self.slot_gen[victim] = 0
        return victim

    def _alloc_slot(self, now_s: float) -> int:
        if self._free_head >= 0:
            s = self._free_head
            self._free_head = self.next_idx[s]
            self.next_idx[s] = -1
            self.prev_idx[s] = -1
            return s
        return self._evict_one_slot(now_s)

    def _write_slot_tokens(
        self, slot: int, key: Sequence[int], cont: Sequence[int]
    ) -> None:
        base = slot * self.slot_stride
        arena = self.tok_arena
        n = self.ngram_size
        clen = min(len(cont), self.max_drafts)
        for j in range(n):
            arena[base + j] = int(key[j]) & 0xFFFFFFFF
        for j in range(clen):
            arena[base + n + j] = int(cont[j]) & 0xFFFFFFFF
        self.cont_len[slot] = clen

    def _read_slot_key(self, slot: int) -> tuple[int, ...]:
        base = slot * self.slot_stride
        return tuple(self.tok_arena[base : base + self.ngram_size])

    def _read_slot_cont(self, slot: int, limit: int | None = None) -> tuple[int, ...]:
        base = slot * self.slot_stride + self.ngram_size
        clen = int(self.cont_len[slot])
        if limit is not None and limit < clen:
            clen = max(0, int(limit))
        return tuple(self.tok_arena[base : base + clen])

    def put(
        self,
        key: Sequence[int],
        cont: Sequence[int],
        *,
        tenant_tag: int = DEFAULT_TENANT_TAG64,
        now_s: float | None = None,
        score_override: float | None = None,
        target_seg: int | None = None,
        is_seed: bool = False,
    ) -> tuple[int, bool]:
        """Insert or update ``(tenant_tag, key) -> cont``; returns ``(slot, was_new)``."""
        now = time.time() if now_s is None else float(now_s)
        kh = _hash_ngram_tenant64(tenant_tag, key)
        existing = self._dir_find(kh, tenant_tag, key)
        if existing >= 0:
            if is_seed and not (self.seg_flag[existing] & _SEG_SEED_BIT):
                return existing, False
            cur_seg = self.seg_flag[existing] & 0x03
            decayed = self.slot_decayed_weight(existing, now_s=now)
            self._unlink(existing)
            self._write_slot_tokens(existing, key, cont)
            self.updated_ts[existing] = now
            self.entry_req_seq[existing] = self.req_seq
            self.slot_gen[existing] = self._next_slot_gen()
            if is_seed:
                self.seg_flag[existing] |= _SEG_SEED_BIT
            else:
                self.seg_flag[existing] &= ~_SEG_SEED_BIT
            new_score = (
                float(score_override)
                if score_override is not None
                else min(16.0, max(1.0, decayed + 1.0))
            )
            self.hit_score[existing] = new_score
            dest_seg = (
                int(target_seg)
                if target_seg in (_SEG_WINDOW, _SEG_PROTECTED)
                else _SEG_PROTECTED
            )
            if dest_seg == _SEG_PROTECTED and cur_seg != _SEG_PROTECTED:
                while self._prot_count >= self.protected_cap and self._prot_tail >= 0:
                    demote = self._prot_tail
                    self._unlink(demote)
                    self._push_mru(demote, _SEG_WINDOW)
            self._push_mru(existing, dest_seg)
            while self._win_count > self.window_cap and len(self) > self.capacity:
                self._evict_one_slot(now)
            return existing, False

        if self._win_count >= self.window_cap and self._free_head < 0:
            slot = self._evict_one_slot(now)
        elif self._win_count >= self.window_cap and (
            self._win_count + self._prot_count
        ) >= self.capacity:
            slot = self._evict_one_slot(now)
        else:
            slot = self._alloc_slot(now)
        if slot < 0:
            return -1, False

        self.key_hashes[slot] = kh
        self.tenant_tags[slot] = int(tenant_tag) & 0xFFFFFFFFFFFFFFFF
        self._write_slot_tokens(slot, key, cont)
        self.updated_ts[slot] = now
        self.entry_req_seq[slot] = self.req_seq
        self.slot_gen[slot] = self._next_slot_gen()
        self.hit_score[slot] = (
            float(score_override) if score_override is not None else 1.0
        )
        self.seg_flag[slot] = _SEG_SEED_BIT if is_seed else 0
        dest_seg = (
            int(target_seg)
            if target_seg in (_SEG_WINDOW, _SEG_PROTECTED)
            else _SEG_WINDOW
        )
        if dest_seg == _SEG_PROTECTED:
            while self._prot_count >= self.protected_cap and self._prot_tail >= 0:
                demote = self._prot_tail
                self._unlink(demote)
                self._push_mru(demote, _SEG_WINDOW)
        else:
            while self._win_count >= self.window_cap and self._free_head < 0:
                ev = self._evict_one_slot(now)
                if ev >= 0:
                    self.next_idx[ev] = self._free_head
                    self._free_head = ev
                break
        self._push_mru(slot, dest_seg)
        self._dir_insert(kh, slot)
        return slot, True

    def get(
        self,
        key: Sequence[int],
        *,
        tenant_tag: int = DEFAULT_TENANT_TAG64,
        max_len: int | None = None,
        now_s: float | None = None,
        touch: bool = True,
    ) -> tuple[int, ...] | None:
        kh = _hash_ngram_tenant64(tenant_tag, key)
        slot = self._dir_find(kh, tenant_tag, key)
        if slot < 0:
            return None
        if touch:
            now = time.time() if now_s is None else float(now_s)
            cur_seg = self.seg_flag[slot] & 0x03
            decayed = self.slot_decayed_weight(slot, now_s=now)
            self.updated_ts[slot] = now
            self.entry_req_seq[slot] = self.req_seq
            self.hit_score[slot] = min(16.0, max(1.0, decayed + 1.0))
            self._unlink(slot)
            if cur_seg == _SEG_WINDOW:
                while self._prot_count >= self.protected_cap and self._prot_tail >= 0:
                    demote = self._prot_tail
                    self._unlink(demote)
                    self._push_mru(demote, _SEG_WINDOW)
            self._push_mru(slot, _SEG_PROTECTED)
        return self._read_slot_cont(slot, limit=max_len)

    def get_decayed_weight(
        self,
        key: Sequence[int],
        *,
        tenant_tag: int = DEFAULT_TENANT_TAG64,
        now_s: float | None = None,
        req_seq: int | None = None,
    ) -> float | None:
        kh = _hash_ngram_tenant64(tenant_tag, key)
        slot = self._dir_find(kh, tenant_tag, key)
        if slot < 0:
            return None
        return self.slot_decayed_weight(slot, now_s=now_s, req_seq=req_seq)

    def get_segment(
        self, key: Sequence[int], *, tenant_tag: int = DEFAULT_TENANT_TAG64
    ) -> str | None:
        kh = _hash_ngram_tenant64(tenant_tag, key)
        slot = self._dir_find(kh, tenant_tag, key)
        if slot < 0:
            return None
        seg = self.seg_flag[slot] & 0x03
        if seg == _SEG_PROTECTED:
            return "protected"
        if seg == _SEG_WINDOW:
            return "window"
        return None

    def remove_key(
        self, key: Sequence[int], *, tenant_tag: int = DEFAULT_TENANT_TAG64
    ) -> bool:
        kh = _hash_ngram_tenant64(tenant_tag, key)
        slot = self._dir_find(kh, tenant_tag, key)
        if slot < 0:
            return False
        self._dir_remove(kh, slot)
        self._unlink(slot)
        self.seg_flag[slot] = 0
        self.cont_len[slot] = 0
        self.slot_gen[slot] = 0
        self.next_idx[slot] = self._free_head
        self._free_head = slot
        return True

    def remove_seed_key(
        self,
        key: Sequence[int],
        *,
        tenant_tag: int = DEFAULT_TENANT_TAG64,
        expected_slot_gen: int | None = None,
    ) -> bool:
        """Evict ``key`` ONLY if it is STILL seed-owned (``_SEG_SEED_BIT``) at ``expected_slot_gen``."""
        kh = _hash_ngram_tenant64(tenant_tag, key)
        slot = self._dir_find(kh, tenant_tag, key)
        if slot < 0:
            return False
        if (self.seg_flag[slot] & _SEG_SEED_BIT) == 0:
            return False
        if expected_slot_gen is not None and int(self.slot_gen[slot]) != int(
            expected_slot_gen
        ):
            return False
        self._dir_remove(kh, slot)
        self._unlink(slot)
        self.seg_flag[slot] = 0
        self.cont_len[slot] = 0
        self.slot_gen[slot] = 0
        self.next_idx[slot] = self._free_head
        self._free_head = slot
        return True

    def _select_top_slots_lru_to_mru(
        self, *, max_entries: int = 4096, non_seed_only: bool = True
    ) -> "array[int]":
        """Walk MRU-first (Protected MRU->LRU, then Window MRU->LRU) stopping at ``max_entries``."""
        cap = max(1, int(max_entries))
        picked = array("i")
        cur = self._prot_head
        while cur >= 0 and len(picked) < cap:
            if not non_seed_only or not (self.seg_flag[cur] & _SEG_SEED_BIT):
                picked.append(cur)
            cur = self.next_idx[cur]
        cur = self._win_head
        while cur >= 0 and len(picked) < cap:
            if not non_seed_only or not (self.seg_flag[cur] & _SEG_SEED_BIT):
                picked.append(cur)
            cur = self.next_idx[cur]
        picked.reverse()
        return picked

    def export_compact_v3_snapshot(
        self, *, max_entries: int = 4096, non_seed_only: bool = True
    ) -> tuple[
        bytearray,
        bytearray,
        "array[float]",
        "array[float]",
        "array[int]",
        "array[int]",
    ]:
        """Copy at most ``max_entries`` top slots into flat primitive slabs (<400 KiB under lock)."""
        picked = self._select_top_slots_lru_to_mru(
            max_entries=max_entries, non_seed_only=non_seed_only
        )
        m = len(picked)
        cont_lens = bytearray(m)
        seg_arr = bytearray(m)
        ts_arr = array("d")
        score_arr = array("f")
        tenant_arr = array("Q")
        tok_arr = array("I")
        arena = self.tok_arena
        stride = self.slot_stride
        n = self.ngram_size
        for idx_i, s in enumerate(picked):
            clen = int(self.cont_len[s])
            cont_lens[idx_i] = clen
            seg_arr[idx_i] = int(self.seg_flag[s] & 0x03)
            ts_arr.append(float(self.updated_ts[s]))
            score_arr.append(float(self.hit_score[s]))
            tenant_arr.append(int(self.tenant_tags[s]))
            base = s * stride
            tok_arr.extend(arena[base : base + n + clen])
        return cont_lens, seg_arr, ts_arr, score_arr, tenant_arr, tok_arr

    def export_immutable_v3_snapshot(
        self, *, max_entries: int = 4096, non_seed_only: bool = True
    ) -> list[tuple[tuple[int, ...], tuple[int, ...], float, float, int, int]]:
        """Capture an immutable LRU->MRU snapshot of at most ``max_entries`` slots (never materializing full bank)."""
        picked = self._select_top_slots_lru_to_mru(
            max_entries=max_entries, non_seed_only=non_seed_only
        )
        return [
            (
                self._read_slot_key(s),
                self._read_slot_cont(s),
                float(self.updated_ts[s]),
                float(self.hit_score[s]),
                int(self.seg_flag[s] & 0x03),
                int(self.tenant_tags[s]),
            )
            for s in picked
        ]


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
        # NEW-1 Fix: Single globally bounded tenant-keyed `(tenant_tag, ngram_key) -> cont` LRU
        # so multi-tenant traffic under `recall_slru=False` strictly obeys `config.max_entries`!
        self._global_lru: OrderedDict[
            tuple[int, tuple[int, ...]], tuple[int, ...]
        ] = OrderedDict()
        self._slru: FlatNgramSLRUBank | None = (
            FlatNgramSLRUBank(
                ngram_size=self.config.ngram_size,
                max_drafts=self.config.max_drafts,
                max_entries=self.config.max_entries,
                max_bytes=self.config.slru_max_bytes,
                window_fraction=self.config.slru_window_fraction,
                half_life_s=self.config.slru_half_life_s,
                req_half_life=self.config.slru_req_half_life,
            )
            if self.config.recall_slru
            else None
        )
        self._default_tenant_tag: int = compute_tenant_tag64(self.config.tenant_id)
        self._strict_tenant_filter: int | None = (
            self._default_tenant_tag
            if self._default_tenant_tag != DEFAULT_TENANT_TAG64
            else None
        )
        self._non_seed_ngram_keys: set[tuple[int, tuple[int, ...]]] = set()
        self._seed_ngram_keys: dict[str, set[tuple[int, ...]]] = {}
        self._seed_ngram_entries: dict[
            str, dict[tuple[int, tuple[int, ...]], tuple[int, ...]]
        ] = {}
        self._seed_slru_gens: dict[str, dict[tuple[int, tuple[int, ...]], int]] = {}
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
            allowed_tenant_tag=self._strict_tenant_filter,
            defer_peer_sync=True,
        )
        self.stats.qhash_resident_entries = len(self.qhash)
        self.stats.binary_qhash_loads = self.qhash.binary_loads
        self.stats.binary_qhash_saves = self.qhash.binary_saves
        _ACTIVE_BANKS.add(self)
        # Seed rolling n-gram bank from own + peer/seed snapshots on startup
        if self.config.persist_dir:
            self._load_own_ngrams_from_disk()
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

    def _put_global_lru_locked(
        self,
        tenant_tag: int,
        key_t: tuple[int, ...],
        cont_t: tuple[int, ...],
        *,
        is_seed: bool = False,
    ) -> bool:
        tk = (int(tenant_tag), key_t)
        if is_seed and tk in self._non_seed_ngram_keys:
            return False
        prev = self._global_lru.get(tk)
        changed = prev != cont_t
        self._global_lru[tk] = cont_t
        self._global_lru.move_to_end(tk)
        if int(tenant_tag) == self._default_tenant_tag:
            self._bank[key_t] = cont_t
            self._bank.move_to_end(key_t)
        if not is_seed:
            self._non_seed_ngram_keys.add(tk)
        while len(self._global_lru) > self.config.max_entries:
            (ev_tt, ev_k), _ = self._global_lru.popitem(last=False)
            self._non_seed_ngram_keys.discard((ev_tt, ev_k))
            if ev_tt == self._default_tenant_tag:
                self._bank.pop(ev_k, None)
        return changed

    def _evict_seed_ngrams_locked(
        self,
        source_id: str,
        keep_entries: dict[tuple[int, tuple[int, ...]], tuple[int, ...]],
        *,
        new_slru_gens: dict[tuple[int, tuple[int, ...]], int] | None = None,
        now_s: float | None = None,
    ) -> int:
        old_entries = self._seed_ngram_entries.get(source_id, {})
        if keep_entries:
            self._seed_ngram_entries.pop(source_id, None)
            self._seed_ngram_entries[source_id] = dict(keep_entries)
            self._seed_ngram_keys.pop(source_id, None)
            self._seed_ngram_keys[source_id] = {kt for (_tt, kt) in keep_entries}
            if new_slru_gens is not None:
                self._seed_slru_gens.pop(source_id, None)
                self._seed_slru_gens[source_id] = dict(new_slru_gens)
        else:
            self._seed_ngram_entries.pop(source_id, None)
            self._seed_ngram_keys.pop(source_id, None)
            self._seed_slru_gens.pop(source_id, None)
        if not old_entries:
            return 0
        removed = set(old_entries) - set(keep_entries)
        if not removed:
            return 0
        evicted = 0
        eff_now = time.time() if now_s is None else float(now_s)
        for tt, kt in removed:
            tk = (int(tt), kt)
            if tk in self._non_seed_ngram_keys:
                continue
            # P1-10 Fix: Check if another active seed namespace still owns `(tt, kt)`!
            # If so, RESTORE the most-recent surviving seed owner's continuation & slot_gen;
            # if `source_id` was the LAST seed owner, evict any seed-owned slot unconditionally!
            surv_src: str | None = None
            surv_vt: tuple[int, ...] | None = None
            for other_src, other_map in reversed(list(self._seed_ngram_entries.items())):
                if other_src != source_id and tk in other_map:
                    surv_src = other_src
                    surv_vt = other_map[tk]
                    break
            if surv_src is not None and surv_vt is not None:
                if self._slru is not None:
                    r_slot, _ = self._slru.put(
                        kt,
                        surv_vt,
                        tenant_tag=int(tt),
                        now_s=eff_now,
                        is_seed=True,
                    )
                    if r_slot >= 0 and (self._slru.seg_flag[r_slot] & _SEG_SEED_BIT) != 0:
                        self._seed_slru_gens.setdefault(surv_src, {})[tk] = (
                            self._slru.get_slot_gen(r_slot)
                        )
                else:
                    self._put_global_lru_locked(int(tt), kt, surv_vt, is_seed=True)
                continue

            # Last seed owner removed: evict unless live-owned!
            if self._slru is not None:
                if self._slru.remove_seed_key(
                    kt,
                    tenant_tag=int(tt),
                    expected_slot_gen=None,
                ):
                    evicted += 1
            else:
                if self._global_lru.pop(tk, None) is not None:
                    evicted += 1
                if int(tt) == self._default_tenant_tag:
                    self._bank.pop(kt, None)
        return evicted

    def _enforce_global_seed_metadata_cap_locked(self) -> int:
        """Bound total retained seed metadata & continuation records across ALL seed sources
        to ``<= self.config.max_entries`` (NEW-1 Fix)."""
        cap = max(1, int(self.config.max_entries))
        total = sum(len(m) for m in self._seed_ngram_entries.values())
        evicted = 0
        while total > cap and self._seed_ngram_entries:
            oldest_src = next(iter(self._seed_ngram_entries))
            oldest_map = self._seed_ngram_entries[oldest_src]
            if not oldest_map:
                self._seed_ngram_entries.pop(oldest_src, None)
                self._seed_ngram_keys.pop(oldest_src, None)
                self._seed_slru_gens.pop(oldest_src, None)
                continue
            tk = next(iter(oldest_map))
            oldest_map.pop(tk, None)
            total -= 1
            gen_map = self._seed_slru_gens.get(oldest_src)
            if gen_map is not None:
                gen_map.pop(tk, None)
                if not gen_map:
                    self._seed_slru_gens.pop(oldest_src, None)
            tt_drop, kt_drop = tk
            if not any(
                (tt_other, kt_other) == tk or kt_other == kt_drop
                for (tt_other, kt_other) in oldest_map
            ):
                kset = self._seed_ngram_keys.get(oldest_src)
                if kset is not None:
                    kset.discard(kt_drop)
                    if not kset:
                        self._seed_ngram_keys.pop(oldest_src, None)
            if not oldest_map:
                self._seed_ngram_entries.pop(oldest_src, None)
                self._seed_ngram_keys.pop(oldest_src, None)
                self._seed_slru_gens.pop(oldest_src, None)

            if tk not in self._non_seed_ngram_keys and not any(
                tk in om for om in self._seed_ngram_entries.values()
            ):
                if self._slru is not None:
                    if self._slru.remove_seed_key(
                        kt_drop, tenant_tag=int(tt_drop), expected_slot_gen=None
                    ):
                        evicted += 1
                else:
                    if self._global_lru.pop(tk, None) is not None:
                        evicted += 1
                    if int(tt_drop) == self._default_tenant_tag:
                        self._bank.pop(kt_drop, None)
        return evicted

    def _replace_seed_ngrams(
        self,
        source_id: str,
        entries: Sequence[tuple[tuple[int, ...], tuple[int, ...]]],
        *,
        entry_tenant_tag: int = DEFAULT_TENANT_TAG64,
    ) -> int:
        # P0-7 Fix: Non-default tenant banks strictly reject unscoped / mismatched seed imports!
        if (
            self._strict_tenant_filter is not None
            and int(entry_tenant_tag) != int(self._strict_tenant_filter)
        ):
            entries = ()
        tt_int = int(entry_tenant_tag)
        cap = max(1, int(self.config.max_entries))
        new_entries: dict[tuple[int, tuple[int, ...]], tuple[int, ...]] = {}
        for kt, vt in entries:
            tk_cur = (tt_int, kt)
            if tk_cur in new_entries:
                new_entries.pop(tk_cur, None)
            new_entries[tk_cur] = vt
        if len(new_entries) > cap:
            trimmed_items = list(new_entries.items())[-cap:]
            new_entries = dict(trimmed_items)
        new_gens: dict[tuple[int, tuple[int, ...]], int] = {}
        added = 0
        now_ts = time.time()
        with self._lock:
            self._bank_epoch += 1
            if self._slru is not None:
                for (tt_k, kt), vt in new_entries.items():
                    slot, was_new = self._slru.put(
                        kt,
                        vt,
                        tenant_tag=tt_k,
                        now_s=now_ts,
                        is_seed=True,
                    )
                    if slot >= 0 and (self._slru.seg_flag[slot] & _SEG_SEED_BIT) != 0:
                        new_gens[(tt_k, kt)] = self._slru.get_slot_gen(slot)
                        if was_new:
                            added += 1
                evicted = self._evict_seed_ngrams_locked(
                    source_id, new_entries, new_slru_gens=new_gens, now_s=now_ts
                )
                evicted += self._enforce_global_seed_metadata_cap_locked()
                self.stats.seed_entries_evicted += evicted
                self.stats.resident_entries = len(self._slru)
                return added
            for (tt_k, kt), vt in new_entries.items():
                if self._put_global_lru_locked(tt_k, kt, vt, is_seed=True):
                    added += 1
            evicted = self._evict_seed_ngrams_locked(
                source_id, new_entries, now_s=now_ts
            )
            evicted += self._enforce_global_seed_metadata_cap_locked()
            self.stats.seed_entries_evicted += evicted
            self.stats.resident_entries = len(self._global_lru)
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
        """Pull new peer replica & ``seed-<ns>`` ``qhash`` + tenant-scoped continuation n-grams (thread-safe CoW)."""
        if not self.config.persist_dir:
            return 0
        with self._sync_io_lock:
            peer_scoped_conts: list[tuple[int, tuple[int, ...]]] = []
            seed_scoped_map: dict[str, list[tuple[int, tuple[int, ...]]]] = {}
            q_evicted: list[int] = []
            did_scan, merged_q = self.qhash.sync_from_peers(
                force=force,
                collect_scoped_continuations=peer_scoped_conts,
                collect_scoped_seed_continuations=seed_scoped_map,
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
            # P0-7 Fix: Preserve exact 64-bit tenant_tag on every peer qhash continuation!
            seen_c: set[tuple[int, tuple[int, ...]]] = set()
            ng_added = 0
            for tt_val, cont in peer_scoped_conts:
                if (
                    self._strict_tenant_filter is not None
                    and tt_val != self._strict_tenant_filter
                ):
                    continue
                pair_sig = (tt_val, cont)
                if pair_sig in seen_c:
                    continue
                seen_c.add(pair_sig)
                ng_added += self._ingest_tokens_with_tag(
                    cont, tenant_tag=tt_val, stride=1
                )
            # Track seed qhash-derived n-grams per seed namespace & tenant scope
            for seed_name, scoped_conts in seed_scoped_map.items():
                if not scoped_conts:
                    ng_added += self._replace_seed_ngrams(f"{seed_name}:qhash", ())
                    continue
                seen_sc: set[tuple[int, tuple[int, ...]]] = set()
                pairs: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
                seed_tt = self._default_tenant_tag
                for tt_s, cont in scoped_conts:
                    if tt_s != self._default_tenant_tag:
                        continue
                    seed_tt = tt_s
                    if (tt_s, cont) in seen_sc:
                        continue
                    seen_sc.add((tt_s, cont))
                    pairs.extend(self._extract_ngram_pairs(cont, stride=1))
                ng_added += self._replace_seed_ngrams(
                    f"{seed_name}:qhash", pairs, entry_tenant_tag=seed_tt
                )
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
        """Atomically persist top recent n-gram continuations (``DS41NGB2`` + optional default-only legacy JSON)."""
        if not self.config.persist_dir:
            return False
        is_private_bank = self._strict_tenant_filter is not None
        if write_legacy_json is None:
            write_legacy_json = not is_private_bank and not _env_bool(
                "SPARK_RECALL_BINARY_ONLY", False
            )
        elif is_private_bank:
            # P0-7 Fix: Prohibit legacy unscoped JSON exports for private non-default tenant banks!
            write_legacy_json = False
        root = Path(self.config.persist_dir)
        base_dir = (
            (root / "replicas" / self.config.replica_id)
            if self.config.replica_id
            else root
        )
        json_target = base_dir / NGRAMS_JSON_FILENAME
        bin_target = base_dir / NGRAMS_BIN_FILENAME
        cap_snap = max(1, int(max_snapshot_entries))
        compact_v3 = None
        scoped_items: list[tuple[int, tuple[int, ...], tuple[int, ...]]] = []
        with self._lock:
            if self._slru is not None:
                # P1-9 Fix: Export compact primitive slabs (<400 KiB under lock, MRU-first capped)
                compact_v3 = self._slru.export_compact_v3_snapshot(
                    max_entries=cap_snap,
                    non_seed_only=True,
                )
            else:
                live_scoped = [
                    (tt, k, v)
                    for (tt, k), v in self._global_lru.items()
                    if (tt, k) in self._non_seed_ngram_keys
                ]
                scoped_items = live_scoped[-cap_snap:]
            self._ngrams_disk_dirty = False

        ok_any = False
        if write_legacy_json:
            if compact_v3 is not None:
                c_lens, _c_seg, _c_ts, _c_sc, c_tt, c_tok = compact_v3
                n_sz = self.config.ngram_size
                rows = []
                cur_t = 0
                for idx_e, clen_b in enumerate(c_lens):
                    cl_i = int(clen_b)
                    # Only emit default-tenant entries in unscoped legacy v1 JSON!
                    if int(c_tt[idx_e]) == DEFAULT_TENANT_TAG64:
                        rows.append(
                            [
                                list(c_tok[cur_t : cur_t + n_sz]),
                                list(c_tok[cur_t + n_sz : cur_t + n_sz + cl_i]),
                            ]
                        )
                    cur_t += n_sz + cl_i
            else:
                rows = [
                    [list(k), list(v)]
                    for tt, k, v in scoped_items
                    if int(tt) == DEFAULT_TENANT_TAG64
                ]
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
            if compact_v3 is not None:
                c_lens, c_seg, c_ts, c_sc, c_tt, c_tok = compact_v3
                bin_bytes = encode_ds41ngb2_compact(
                    ngram_size=self.config.ngram_size,
                    cont_lens=c_lens,
                    seg_arr=c_seg,
                    ts_arr=c_ts,
                    score_arr=c_sc,
                    tenant_arr=c_tt,
                    tok_arr=c_tok,
                    replica_id=self.config.replica_id,
                )
            else:
                has_non_default = is_private_bank or any(
                    int(tt) != DEFAULT_TENANT_TAG64 for tt, _k, _v in scoped_items
                )
                pairs_only = [(k, v) for _tt, k, v in scoped_items]
                if has_non_default:
                    bin_bytes = encode_ds41ngb2(
                        pairs_only,
                        ngram_size=self.config.ngram_size,
                        replica_id=self.config.replica_id,
                        version=DS41NGB2_V3_VERSION,
                        tenant_tags=[int(tt) for tt, _k, _v in scoped_items],
                    )
                else:
                    bin_bytes = encode_ds41ngb2(
                        pairs_only,
                        ngram_size=self.config.ngram_size,
                        replica_id=self.config.replica_id,
                    )
            _atomic_write_bytes(bin_target, bin_bytes)
            ok_any = True
        except OSError:
            pass
        return ok_any

    def _parse_ngrams_snapshot_v3(
        self,
        nfile: Path,
        *,
        allowed_tenant_tag: int | None,
    ) -> (
        tuple[
            int,
            int,
            list[tuple[tuple[int, ...], tuple[int, ...], float, float, int, int]],
        ]
        | None
    ):
        """Decode ``DS41NGB2`` (v2/v3) or legacy ``ngrams_v1.json`` preserving per-row ``tenant_tag``."""
        try:
            raw_bytes = nfile.read_bytes()
        except OSError:
            return None
        if len(raw_bytes) >= 8 and raw_bytes[:8] == DS41NGB2_MAGIC:
            return decode_ds41ngb2_v3(
                raw_bytes,
                expected_ngram_size=self.config.ngram_size,
                min_continuation=self.config.min_continuation,
                max_drafts=self.config.max_drafts,
                allowed_tenant_tag=allowed_tenant_tag,
            )
        if nfile.suffix == ".bin":
            return None
        try:
            raw = json.loads(raw_bytes.decode("utf-8"))
            file_ngram_size = (
                int(raw.get("ngram_size", 0)) if isinstance(raw, dict) else 0
            )
        except (UnicodeDecodeError, ValueError, TypeError):
            return None
        if not isinstance(raw, dict):
            return None
        if file_ngram_size != self.config.ngram_size:
            return (1, file_ngram_size, [])
        # P0-7 Fix: Reject unscoped legacy JSON imports when a non-default tenant filter is active!
        if allowed_tenant_tag is not None and int(allowed_tenant_tag) != DEFAULT_TENANT_TAG64:
            return (1, file_ngram_size, [])
        entries = raw.get("entries")
        parsed_rows: list[
            tuple[tuple[int, ...], tuple[int, ...], float, float, int, int]
        ] = []
        if isinstance(entries, list):
            for pair in entries:
                if not isinstance(pair, list) or len(pair) != 2:
                    continue
                k_raw, v_raw = pair
                if not isinstance(k_raw, list) or not isinstance(v_raw, list):
                    continue
                if (
                    len(k_raw) != self.config.ngram_size
                    or len(v_raw) < self.config.min_continuation
                ):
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
                parsed_rows.append((kt, vt, 0.0, 1.0, 1, DEFAULT_TENANT_TAG64))
        return (1, file_ngram_size, parsed_rows)

    def _load_own_ngrams_from_disk(self) -> int:
        if not self.config.persist_dir:
            return 0
        root = Path(self.config.persist_dir)
        base_dir = (
            (root / "replicas" / self.config.replica_id)
            if self.config.replica_id
            else root
        )
        nfile, _sig, _is_bin = _select_peer_snapshot_file(
            base_dir, NGRAMS_BIN_FILENAME, NGRAMS_JSON_FILENAME
        )
        if nfile is None:
            return 0
        dec = self._parse_ngrams_snapshot_v3(
            nfile, allowed_tenant_tag=self._strict_tenant_filter
        )
        if dec is None:
            return 0
        _ver, file_n, rows = dec
        if file_n != self.config.ngram_size or not rows:
            return 0
        loaded = 0
        with self._lock:
            if self._slru is not None:
                for kt, vt, ts_v, sc_v, sf_v, tt_v in rows:
                    seg_t = (
                        _SEG_PROTECTED
                        if (sf_v & 0x03) == _SEG_PROTECTED
                        else _SEG_WINDOW
                    )
                    slot, _ = self._slru.put(
                        kt,
                        vt,
                        tenant_tag=tt_v,
                        now_s=ts_v if ts_v > 0.0 else time.time(),
                        score_override=sc_v if sc_v > 0.0 else 1.0,
                        target_seg=seg_t,
                        is_seed=False,
                    )
                    if slot >= 0:
                        loaded += 1
                self.stats.resident_entries = len(self._slru)
            else:
                for kt, vt, _ts_v, _sc_v, _sf_v, tt_v in rows:
                    self._put_global_lru_locked(tt_v, kt, vt, is_seed=False)
                    loaded += 1
                self.stats.resident_entries = len(self._global_lru)
        return loaded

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
                dec = self._parse_ngrams_snapshot_v3(
                    nfile, allowed_tenant_tag=self._strict_tenant_filter
                )
                if dec is None and is_bin and (pdir / NGRAMS_JSON_FILENAME).is_file():
                    j_path = pdir / NGRAMS_JSON_FILENAME
                    try:
                        jst = j_path.stat()
                        file_sig = (int(jst.st_mtime_ns), int(jst.st_size))
                    except OSError:
                        pass
                    dec = self._parse_ngrams_snapshot_v3(
                        j_path, allowed_tenant_tag=self._strict_tenant_filter
                    )
                if dec is None:
                    continue
                ver_num, file_ngram_size, v3_rows = dec
                if file_ngram_size != self.config.ngram_size:
                    if is_seed:
                        added += self._replace_seed_ngrams(source_id, ())
                    self._peer_ng_sig[dir_key] = file_sig
                    continue
                if is_seed:
                    if self._strict_tenant_filter is not None and ver_num != DS41NGB2_V3_VERSION:
                        added += self._replace_seed_ngrams(source_id, ())
                    else:
                        seed_tt = (
                            self._strict_tenant_filter
                            if self._strict_tenant_filter is not None
                            else DEFAULT_TENANT_TAG64
                        )
                        seed_pairs = [
                            (kt, vt)
                            for kt, vt, _ts, _sc, _sf, tt_v in v3_rows
                            if int(tt_v) == int(seed_tt)
                        ]
                        added += self._replace_seed_ngrams(
                            source_id, seed_pairs, entry_tenant_tag=seed_tt
                        )
                elif v3_rows and self._slru is not None:
                    batch_added = 0
                    now_ts = time.time()
                    with self._lock:
                        assert self._slru is not None
                        for kt, vt, ts_v, sc_v, sf_v, tt_v in v3_rows:
                            seg_t = (
                                _SEG_PROTECTED
                                if (sf_v & 0x03) == _SEG_PROTECTED
                                else _SEG_WINDOW
                            )
                            _s, is_new = self._slru.put(
                                kt,
                                vt,
                                tenant_tag=tt_v,
                                now_s=ts_v if ts_v > 0.0 else now_ts,
                                score_override=sc_v if sc_v > 0.0 else 1.0,
                                target_seg=seg_t,
                                is_seed=False,
                            )
                            if is_new:
                                batch_added += 1
                        self._bank_epoch += 1
                        self.stats.resident_entries = len(self._slru)
                    added += batch_added
                elif v3_rows:
                    # P0-7 + NEW-1 Fix: Preserve exact per-row `tt_v` in `_global_lru`
                    # (never stripping scoped v3 tenant tags into DEFAULT_TENANT_TAG64!).
                    batch_added = 0
                    with self._lock:
                        for kt, vt, _ts_v, _sc_v, _sf_v, tt_v in v3_rows:
                            tk = (int(tt_v), kt)
                            if tk not in self._global_lru or tk not in self._non_seed_ngram_keys:
                                self._put_global_lru_locked(
                                    int(tt_v), kt, vt, is_seed=False
                                )
                                batch_added += 1
                        self._bank_epoch += 1
                        self.stats.resident_entries = len(self._global_lru)
                    added += batch_added
                self._peer_ng_sig[dir_key] = file_sig

        for stale_d in list(self._peer_ng_sig):
            if stale_d not in seen_dirs:
                del self._peer_ng_sig[stale_d]
        with self._lock:
            for src in list(self._seed_ngram_entries):
                if src.endswith(":ngrams") and src not in seen_seed_sources:
                    evicted = self._evict_seed_ngrams_locked(src, {})
                    self.stats.seed_entries_evicted += evicted
                    self._bank_epoch += 1
            self.stats.resident_entries = (
                len(self._slru) if self._slru is not None else len(self._global_lru)
            )
        return added

    def _resolve_tenant_tag(self, tenant_id: str | None) -> int:
        if tenant_id is None or not str(tenant_id).strip():
            return self._default_tenant_tag
        return compute_tenant_tag64(tenant_id)

    def slru_memory_bytes(self) -> int:
        """Return exact byte footprint of the flat SLRU bank (0 if legacy OrderedDict mode)."""
        with self._lock:
            return self._slru.memory_bytes() if self._slru is not None else 0

    def clear(self) -> None:
        with self._lock:
            self._bank_epoch += 1
            if self._live_ng_journal is not None:
                self._clear_ng_during_cow = True
                self._live_ng_journal.clear()
            self._bank.clear()
            self._global_lru.clear()
            if self._slru is not None:
                self._slru.clear()
            self._non_seed_ngram_keys.clear()
            self._seed_ngram_keys.clear()
            self._seed_ngram_entries.clear()
            self._seed_slru_gens.clear()
            self._peer_ng_sig.clear()
            self._indexed_prompt_hashes.clear()
            self._ngrams_disk_dirty = False
            self.stats.resident_entries = 0
            self.stats.seed_namespaces_loaded = 0
        self.qhash.clear()
        self.stats.qhash_resident_entries = 0

    def _ingest_tokens_with_tag(
        self,
        token_ids: Sequence[int],
        *,
        tenant_tag: int,
        stride: int = 1,
        now_s: float | None = None,
    ) -> int:
        n = self.config.ngram_size
        min_c = self.config.min_continuation
        max_c = self.config.max_drafts
        seq_len = len(token_ids)
        if seq_len < n + min_c:
            return 0

        toks = [int(t) for t in token_ids]
        step = max(1, int(stride))
        t_tag = int(tenant_tag)
        added = 0
        with self._lock:
            self._bank_epoch += 1
            if self._slru is not None:
                slru = self._slru
                slru.advance_request_clock(1)
                eff_now = time.time() if now_s is None else float(now_s)
                for start in range(0, seq_len - n - min_c + 1, step):
                    key = toks[start : start + n]
                    if any(t < 0 for t in key):
                        continue
                    cont_end = min(seq_len, start + n + max_c)
                    cont = toks[start + n : cont_end]
                    if len(cont) < min_c or any(t < 0 for t in cont):
                        continue
                    slot, _is_new = slru.put(
                        key, cont, tenant_tag=t_tag, now_s=eff_now, is_seed=False
                    )
                    if slot >= 0:
                        added += 1
                self.stats.ingested_sequences += 1
                self.stats.ingested_ngrams += added
                self.stats.resident_entries = len(slru)
                return added

            is_default_map = t_tag == self._default_tenant_tag
            journal = self._live_ng_journal if is_default_map else None
            for start in range(0, seq_len - n - min_c + 1, step):
                key_t = tuple(toks[start : start + n])
                if any(t < 0 for t in key_t):
                    continue
                cont_end = min(seq_len, start + n + max_c)
                cont_t = tuple(toks[start + n : cont_end])
                if len(cont_t) < min_c or any(t < 0 for t in cont_t):
                    continue
                self._put_global_lru_locked(t_tag, key_t, cont_t, is_seed=False)
                if is_default_map and journal is not None:
                    journal.append((key_t, cont_t))
                added += 1
            self.stats.ingested_sequences += 1
            self.stats.ingested_ngrams += added
            self.stats.resident_entries = len(self._global_lru)
        return added

    def ingest_tokens(
        self,
        token_ids: Sequence[int],
        *,
        stride: int = 1,
        tenant_id: str | None = None,
        now_s: float | None = None,
    ) -> int:
        """Index overlapping ``ngram_size``-grams and up to ``max_drafts`` continuations."""
        t_tag = self._resolve_tenant_tag(tenant_id)
        return self._ingest_tokens_with_tag(
            token_ids, tenant_tag=t_tag, stride=stride, now_s=now_s
        )

    def ingest_prompt_dedup(
        self,
        prompt_tokens: Sequence[int],
        *,
        max_tokens: int | None = None,
        head_tokens: int | None = None,
        tail_tokens: int | None = None,
        stride: int | None = None,
        tenant_id: str | None = None,
        now_s: float | None = None,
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
        eff_t_tag = self._resolve_tenant_tag(tenant_id)
        hasher.update(struct.pack("<Q", eff_t_tag))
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
            added += self.ingest_tokens(
                sp, stride=eff_stride, tenant_id=tenant_id, now_s=now_s
            )
        with self._lock:
            self.stats.prompt_sequences_indexed += 1
            self.stats.prompt_ngrams_indexed += added
        return added

    def lookup_suffix(
        self,
        suffix_tokens: Sequence[int],
        *,
        max_len: int | None = None,
        tenant_id: str | None = None,
        now_s: float | None = None,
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
        t_tag = self._resolve_tenant_tag(tenant_id)
        with self._lock:
            self.stats.lookups += 1
            if self._slru is not None:
                cont = self._slru.get(
                    key, tenant_tag=t_tag, max_len=cap, now_s=now_s, touch=True
                )
                if cont is None or len(cont) < self.config.min_continuation or cap < self.config.min_continuation:
                    return None
                self.stats.hits += 1
                return cont[:cap]
            tk = (int(t_tag), key)
            cont = self._global_lru.get(tk)
            if cont is None:
                return None
            self._global_lru.move_to_end(tk)
            if int(t_tag) == self._default_tenant_tag and key in self._bank:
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
        tenant_id: str | None = None,
        now_s: float | None = None,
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
        t_tag = self._resolve_tenant_tag(tenant_id)
        out: list[int] = []
        seen_keys: set[tuple[int, ...]] = set()
        with self._lock:
            self.stats.lookups += 1
            while len(out) < target_len:
                key = tuple(tail[-n:])
                if key in seen_keys:
                    break
                seen_keys.add(key)
                if self._slru is not None:
                    cont = self._slru.get(
                        key, tenant_tag=t_tag, now_s=now_s, touch=True
                    )
                else:
                    tk = (int(t_tag), key)
                    cont = self._global_lru.get(tk)
                    if cont is not None:
                        self._global_lru.move_to_end(tk)
                        if int(t_tag) == self._default_tenant_tag and key in self._bank:
                            self._bank.move_to_end(key)
                if cont is None:
                    break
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
        tenant_id: str | None = None,
    ) -> int:
        if not self.config.qhash_enabled:
            return 0
        eff_tenant = tenant_id if tenant_id is not None else self.config.tenant_id
        count = self.qhash.record_completion(
            prompt_tokens,
            output_tokens,
            persist_now=persist_now,
            on_dirty=self._notify_disk_dirty,
            tenant_id=eff_tenant,
        )
        if count > 0:
            self.stats.qhash_records += 1
            self.stats.qhash_resident_entries = len(self.qhash)
            self.stats.binary_qhash_saves = self.qhash.binary_saves
            self._publish_ledger_stats(force=False)
        return count

    def probe_qhash(
        self, prompt_tokens: Sequence[int], *, tenant_id: str | None = None
    ) -> QHashMatch | None:
        if not self.config.qhash_enabled:
            return None
        if self.config.persist_dir:
            self._ensure_bg_sync_started()
        self.stats.qhash_probes += 1
        eff_tenant = tenant_id if tenant_id is not None else self.config.tenant_id
        hit = self.qhash.probe(prompt_tokens, tenant_id=eff_tenant)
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
    tenant_id: str = ""
    recall_allowed: bool = True
    tenant_denied: bool = False
    prompt_tokens: list[int] = field(default_factory=list)
    prompt_len: int = 0
    tokens: list[int] = field(default_factory=list)
    last_harvested: int = 0
    qhash_match: QHashMatch | None = None
    qhash_cursor: int = 0
    # Cached wide plan: (lagged_len, window_tuple_with_anchor_at_0)
    plan_lagged_len: int = 0
    plan_window: tuple[int, ...] = ()


TENANT_CONFLICT_SENTINEL: str = "__SPARK_TENANT_CONFLICT__"
_TENANT_TRANSPORT_FAILED_LOCK = threading.Lock()
_TENANT_TRANSPORT_FAILED_RIDS: "OrderedDict[str, bool]" = OrderedDict()


def record_tenant_transport_failure(req_id: str) -> None:
    """Record that authoritative tenant transport failed for ``req_id`` (disables recall)."""
    rid = str(req_id or "").strip()
    if not rid:
        return
    with _TENANT_TRANSPORT_FAILED_LOCK:
        _TENANT_TRANSPORT_FAILED_RIDS.pop(rid, None)
        _TENANT_TRANSPORT_FAILED_RIDS[rid] = True
        while len(_TENANT_TRANSPORT_FAILED_RIDS) > 4096:
            _TENANT_TRANSPORT_FAILED_RIDS.popitem(last=False)


def _has_tenant_transport_failure(req_id: str | None) -> bool:
    """Non-destructive check in bounded 4096-entry LRU so repeated extractions stay denied (#562 #3)."""
    if not req_id:
        return False
    with _TENANT_TRANSPORT_FAILED_LOCK:
        return str(req_id) in _TENANT_TRANSPORT_FAILED_RIDS


def _extract_authenticated_tenant_id(
    req_obj: Any,
    default_tenant_id: str | None = None,
    *,
    scheduler_output: Any | None = None,
) -> str | None:
    """Extract authoritative per-request authenticated tenant identifier (#553/#558/#562 P0-7).

    Security invariants:
      1. NEVER accepts unverified caller sampling metadata (``sampling_params.extra_args``).
      2. Checks ``scheduler_output.spark_authenticated_tenants[req_id]`` (authoritative
         Scheduler channel surviving slotted ``NewRequestData``) AND direct attributes on
         ``req_obj``, rejecting any conflicting non-empty alias values by returning
         ``TENANT_CONFLICT_SENTINEL`` (which permanently disables recall for the slot generation!).
      3. Non-destructively returns ``TENANT_CONFLICT_SENTINEL`` if authenticated transport
         failed for ``req_id``.
    """
    rid_str: str | None = None
    if req_obj is not None:
        raw_rid = getattr(req_obj, "req_id", None)
        if raw_rid is None:
            raw_rid = getattr(req_obj, "request_id", None)
        if raw_rid is not None and str(raw_rid).strip():
            rid_str = str(raw_rid)

    if _has_tenant_transport_failure(rid_str):
        return TENANT_CONFLICT_SENTINEL

    distinct_vals: list[str] = []
    if scheduler_output is not None and rid_str is not None:
        so_map = getattr(scheduler_output, "spark_authenticated_tenants", None)
        if isinstance(so_map, dict) and rid_str in so_map:
            so_val = so_map.get(rid_str)
            if so_val == TENANT_CONFLICT_SENTINEL:
                return TENANT_CONFLICT_SENTINEL
            if so_val is not None and str(so_val).strip():
                distinct_vals.append(str(so_val))

    if req_obj is not None:
        for attr in (
            "authenticated_tenant_id",
            "auth_tenant_id",
            "spark_tenant_id",
            "tenant_id",
        ):
            val = getattr(req_obj, attr, None)
            if val == TENANT_CONFLICT_SENTINEL:
                return TENANT_CONFLICT_SENTINEL
            if val is not None and str(val).strip():
                s_val = str(val)
                if s_val not in distinct_vals:
                    distinct_vals.append(s_val)

    if len(distinct_vals) > 1:
        return TENANT_CONFLICT_SENTINEL
    if len(distinct_vals) == 1:
        return distinct_vals[0]
    return default_tenant_id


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
        self._staged_tenants: dict[int, str] = {}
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

    def _resolve_slot_tenant_and_eligibility(
        self,
        explicit_tenant_id: str | None,
        staged_tenant_id: str | None = None,
    ) -> tuple[str, bool, bool]:
        if (
            explicit_tenant_id == TENANT_CONFLICT_SENTINEL
            or staged_tenant_id == TENANT_CONFLICT_SENTINEL
        ):
            return "", False, True
        exp_clean = (
            str(explicit_tenant_id)
            if explicit_tenant_id is not None and str(explicit_tenant_id).strip()
            else None
        )
        stg_clean = (
            str(staged_tenant_id)
            if staged_tenant_id is not None and str(staged_tenant_id).strip()
            else None
        )
        if exp_clean is not None and stg_clean is not None and exp_clean != stg_clean:
            return "", False, True
        if exp_clean is not None:
            return exp_clean, True, False
        if stg_clean is not None:
            return stg_clean, True, False
        if self.cfg.allows_unscoped_default_fallback:
            return self.cfg.tenant_id, True, False
        return "", False, False

    def _seed_slot_prompt_locked(
        self, s_int: int, st: _SlotState, prompt_tokens: Sequence[int]
    ) -> QHashMatch | None:
        if not st.recall_allowed:
            st.prompt_tokens = []
            st.prompt_len = 0
            st.tokens = []
            st.qhash_match = None
            st.plan_lagged_len = 0
            st.plan_window = ()
            self._write_slot_plan_cpu(s_int, 0, (), req_gen=st.req_gen)
            return None
        ptoks = [int(t) for t in prompt_tokens if int(t) >= 0]
        if not ptoks:
            self._write_slot_plan_cpu(s_int, 0, (), req_gen=st.req_gen)
            return None
        eff_tenant = st.tenant_id if str(st.tenant_id).strip() else self.cfg.tenant_id
        st.tenant_id = eff_tenant
        st.prompt_tokens = ptoks
        st.prompt_len = len(ptoks)
        st.tokens = list(ptoks)
        # Bounded CPU-only dual-window prompt auto-indexing with dedup LRU (zero decode-path sync)
        if self.cfg.index_prompts and len(ptoks) >= self.cfg.ngram_size + self.cfg.min_continuation:
            self.bank.ingest_prompt_dedup(ptoks, tenant_id=eff_tenant)
        st.last_harvested = len(ptoks)
        # 4-level qhash probe -> draft from token #1 with K-token anchor prefix!
        prefix_k = min(self.anchor_check_len, st.prompt_len)
        anchor_prefix = tuple(ptoks[st.prompt_len - prefix_k : st.prompt_len])
        lagged_base = st.prompt_len - (prefix_k - 1)
        hit = self.bank.probe_qhash(ptoks, tenant_id=eff_tenant)
        if hit is not None:
            st.qhash_match = hit
            st.qhash_cursor = 0
            win = anchor_prefix + hit.continuation[: self.window_width - prefix_k]
            st.plan_lagged_len = lagged_base
            st.plan_window = win
            self._write_slot_plan_cpu(s_int, lagged_base, win, req_gen=st.req_gen)
        else:
            cont = self.bank.lookup_wide_window(
                ptoks,
                target_len=self.window_width - prefix_k,
                tenant_id=eff_tenant,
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
        *,
        tenant_id: str | None = None,
    ) -> None:
        """Stage prompt tokens & authenticated tenant_id from ``GPUModelRunner.add_requests``."""
        if self._tp_rank != 0:
            return
        s_int = int(slot)
        if not (0 <= s_int < self.max_reqs):
            return
        if tenant_id is not None and str(tenant_id).strip():
            self._staged_tenants[s_int] = str(tenant_id)
        if not prompt_tokens:
            return
        ptoks = [int(t) for t in prompt_tokens if int(t) >= 0]
        if ptoks:
            self._staged_prompts[s_int] = ptoks

    def attach_deferred_prompt(
        self,
        slot: int,
        prompt_tokens: Sequence[int] | None,
        *,
        tenant_id: str | None = None,
    ) -> QHashMatch | None:
        """Populate deferred prompt tokens & authenticated tenant_id on Rank 0 WITHOUT advancing ``_next_req_gen``."""
        if self._tp_rank != 0:
            return None
        s_int = int(slot)
        if not (0 <= s_int < self.max_reqs):
            return None
        self._staged_prompts.pop(s_int, None)
        staged_t = self._staged_tenants.pop(s_int, None)
        cur_gen = self._slot_gens[s_int]
        if cur_gen <= 0:
            return None
        st = self._slots.get(s_int)
        if st is None or st.req_gen != cur_gen:
            return None
        # #562 #3 P0 Fix: Once a slot generation is explicitly denied (`tenant_denied`),
        # deferred attachment MUST NEVER re-enable single-tenant fallback!
        if st.tenant_denied:
            resolved_t, allowed, denied = "", False, True
        elif (
            tenant_id == TENANT_CONFLICT_SENTINEL
            or staged_t == TENANT_CONFLICT_SENTINEL
        ):
            resolved_t, allowed, denied = "", False, True
        elif tenant_id is None and staged_t is None and not st.recall_allowed:
            resolved_t, allowed, denied = "", False, st.tenant_denied
        elif tenant_id is None and staged_t is None and st.recall_allowed and st.tenant_id:
            resolved_t, allowed, denied = st.tenant_id, True, False
        else:
            resolved_t, allowed, denied = self._resolve_slot_tenant_and_eligibility(
                tenant_id, staged_t
            )
            if (
                not denied
                and st.recall_allowed
                and st.tenant_id
                and st.tenant_id != self.cfg.tenant_id
                and resolved_t
                and resolved_t != st.tenant_id
            ):
                resolved_t, allowed, denied = "", False, True
        tenant_changed = (resolved_t != st.tenant_id) or (
            allowed != st.recall_allowed
        )
        st.tenant_id = resolved_t
        st.recall_allowed = allowed
        st.tenant_denied = st.tenant_denied or denied
        if not allowed:
            st.prompt_tokens = []
            st.prompt_len = 0
            st.tokens = []
            st.qhash_match = None
            st.plan_lagged_len = 0
            st.plan_window = ()
            self._write_slot_plan_cpu(s_int, 0, (), req_gen=st.req_gen)
            return None
        if st.prompt_len > 0 and not tenant_changed:
            # Already populated during CopyDrafter.add_request with matching tenant
            return st.qhash_match
        eff_ptoks = prompt_tokens if prompt_tokens else st.prompt_tokens
        if not eff_ptoks:
            return None
        st.qhash_match = None
        return self._seed_slot_prompt_locked(s_int, st, eff_ptoks)

    def on_request_added(
        self,
        slot: int,
        *,
        prompt_tokens: Sequence[int] | None = None,
        tenant_id: str | None = None,
    ) -> QHashMatch | None:
        """Reset slot state with monotonic ``req_gen`` fence and run tenant-scoped 4-level qhash probe."""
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
        staged_t = self._staged_tenants.pop(s_int, None)
        eff_prompt = prompt_tokens if prompt_tokens else staged
        eff_tenant, allowed, denied = self._resolve_slot_tenant_and_eligibility(
            tenant_id, staged_t
        )
        st = _SlotState(
            req_gen=new_gen,
            tenant_id=eff_tenant,
            recall_allowed=allowed,
            tenant_denied=denied,
        )
        if eff_prompt and allowed:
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
        self._staged_tenants.pop(s_int, None)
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
        if st is None or not st.recall_allowed:
            return False
        self._harvest_slot(st)
        if self.cfg.persist_dir:
            self.bank._ngrams_disk_dirty = True
            self.bank._notify_disk_dirty()
        if st.prompt_len > 0 and len(st.tokens) > st.prompt_len:
            output_toks = st.tokens[st.prompt_len :]
            eff_tenant = (
                st.tenant_id if str(st.tenant_id).strip() else self.cfg.tenant_id
            )
            recorded = self.bank.record_qhash_completion(
                st.prompt_tokens, output_toks, tenant_id=eff_tenant
            )
            return recorded > 0
        return False

    def _harvest_slot(self, st: _SlotState) -> None:
        if not st.recall_allowed:
            return
        tlen = len(st.tokens)
        if tlen < self.cfg.ngram_size + self.cfg.min_continuation:
            return
        if tlen <= st.last_harvested + 8:
            return
        overlap = self.cfg.ngram_size + self.cfg.max_drafts
        start = max(0, st.last_harvested - overlap)
        span = tlen - start
        stride = 1 if span <= 4096 else (4 if span <= 32768 else 16)
        eff_tenant = st.tenant_id if str(st.tenant_id).strip() else self.cfg.tenant_id
        self.bank.ingest_tokens(
            st.tokens[start:tlen], stride=stride, tenant_id=eff_tenant
        )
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
        if not st.recall_allowed:
            st.plan_lagged_len = 0
            st.plan_window = ()
            self._write_slot_plan_cpu(slot, 0, ())
            return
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
        eff_tenant = st.tenant_id if str(st.tenant_id).strip() else self.cfg.tenant_id
        cont_ng = self.bank.lookup_wide_window(
            st.tokens, target_len=target, tenant_id=eff_tenant
        )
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
                    st = _SlotState(
                        req_gen=cur_gen,
                        tenant_id=self.cfg.tenant_id,
                        recall_allowed=self.cfg.allows_unscoped_default_fallback,
                    )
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
        drafts, confidences, planned, inject_mask = device_merge(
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
        self._last_inject_mask = inject_mask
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
    *,
    tenant_id: str | None = None,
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
    bank.ingest_tokens(window, stride=stride, tenant_id=tenant_id)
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

    def _lookup_req_id_for_slot(req_states: Any, slot_idx: int) -> str | None:
        if req_states is None:
            return None
        for seq_attr in ("index_to_req_id", "req_ids"):
            seq_obj = getattr(req_states, seq_attr, None)
            if isinstance(seq_obj, (list, tuple)) and 0 <= slot_idx < len(seq_obj):
                rid = seq_obj[slot_idx]
                if rid is not None and str(rid):
                    return str(rid)
            elif isinstance(seq_obj, dict) and slot_idx in seq_obj:
                rid = seq_obj[slot_idx]
                if rid is not None and str(rid):
                    return str(rid)
        req_map = getattr(req_states, "req_id_to_index", None)
        if isinstance(req_map, dict):
            for rid_k, idx_v in req_map.items():
                if int(idx_v) == slot_idx:
                    return str(rid_k)
        return None

    has_drafter_add_req = callable(orig_add_req)
    if has_drafter_add_req and not getattr(
        orig_add_req, "_ds41_1214_cross_copy_patched", False
    ):

        def _wrapped_add_request(self: Any, req_idx: int) -> Any:
            res = orig_add_req(self, req_idx)
            s_idx = int(req_idx)
            added_set = getattr(self, "_ds41_xs_in_runner_add", None)
            in_runner_add = isinstance(added_set, set)
            if in_runner_add:
                added_set.add(s_idx)
            cfg = _get_bank().config
            if cfg.enabled:
                try:
                    coord = _get_coordinator(self)
                    if in_runner_add:
                        # P0-7 Fix: NEVER index CPU-visible prompt tokens under the default
                        # namespace before authenticated tenant identity is bound!
                        pending_map = getattr(self, "_ds41_xs_pending_new_by_id", None)
                        rid = _lookup_req_id_for_slot(
                            getattr(self, "req_states", None), s_idx
                        )
                        if (
                            isinstance(pending_map, dict)
                            and rid is not None
                            and rid in pending_map
                        ):
                            sched_ptoks, auth_tenant = pending_map[rid]
                            if coord._tp_rank == 0:
                                eff_ptoks = (
                                    sched_ptoks
                                    if sched_ptoks is not None
                                    else _read_prompt_from_req_states_cpu(
                                        getattr(self, "req_states", None), s_idx
                                    )
                                )
                                coord.on_request_added(
                                    s_idx,
                                    prompt_tokens=eff_ptoks,
                                    tenant_id=auth_tenant,
                                )
                            else:
                                coord.on_request_added(s_idx)
                        else:
                            # Defer prompt lookup/ingestion until `_wrapped_add_requests`
                            # binds the authenticated tenant via `attach_deferred_prompt`.
                            coord.on_request_added(
                                s_idx, prompt_tokens=None, tenant_id=None
                            )
                    else:
                        ptoks = (
                            _read_prompt_from_req_states_cpu(
                                getattr(self, "req_states", None), s_idx
                            )
                            if coord._tp_rank == 0
                            else None
                        )
                        coord.on_request_added(s_idx, prompt_tokens=ptoks)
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
        self._ds41_last_xs_copy_mask = None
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
            coord._last_inject_mask = None
            drafts, confidences, planned = coord.step_propose(
                cached_step=cached_step,
                drafts=drafts,
                confidences=confidences,
                planned=planned,
                num_draft_steps=int(getattr(self, "num_draft_steps", 5)),
                has_draft_logits=bool(getattr(self, "_ds41_xs_has_draft_logits", False)),
            )
            self._ds41_last_xs_copy_mask = getattr(coord, "_last_inject_mask", None)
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
                pending_new_by_id: dict[str, tuple[Any, str | None]] | None = None
                resolved_tenant_by_rid: dict[str, str | None] = {}
                cfg_pre = _get_bank().config if drafter is not None else None
                if drafter is not None and cfg_pre is not None and cfg_pre.enabled:
                    for nr_pre in getattr(scheduler_output, "scheduled_new_reqs", None) or ():
                        rid_pre = getattr(nr_pre, "req_id", None)
                        if rid_pre is None:
                            continue
                        resolved_tenant_by_rid[str(rid_pre)] = (
                            _extract_authenticated_tenant_id(
                                nr_pre, None, scheduler_output=scheduler_output
                            )
                        )
                if drafter is not None and has_drafter_add_req:
                    added_in_call = set()
                    drafter._ds41_xs_in_runner_add = added_in_call
                    if cfg_pre is not None and cfg_pre.enabled:
                        pending_new_by_id = {}
                        for nr_pre in getattr(scheduler_output, "scheduled_new_reqs", None) or ():
                            rid_pre = getattr(nr_pre, "req_id", None)
                            if rid_pre is None:
                                continue
                            pt_pre = getattr(nr_pre, "prefill_token_ids", None)
                            if pt_pre is None:
                                pt_pre = getattr(nr_pre, "prompt_token_ids", None)
                            pending_new_by_id[str(rid_pre)] = (
                                pt_pre,
                                resolved_tenant_by_rid.get(str(rid_pre)),
                            )
                        drafter._ds41_xs_pending_new_by_id = pending_new_by_id
                try:
                    res = orig_add_reqs(self, scheduler_output)
                finally:
                    if drafter is not None and has_drafter_add_req:
                        drafter._ds41_xs_in_runner_add = None
                        drafter._ds41_xs_pending_new_by_id = None
                # Populate exact prompt_token_ids & ONCE-resolved authenticated tenant_id (#562 #3)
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
                                    if ptoks is None and coord._tp_rank == 0:
                                        ptoks = _read_prompt_from_req_states_cpu(
                                            getattr(self, "req_states", None), slot
                                        )
                                    rid_s = str(rid)
                                    if rid_s in resolved_tenant_by_rid:
                                        req_tenant = resolved_tenant_by_rid[rid_s]
                                    else:
                                        req_tenant = _extract_authenticated_tenant_id(
                                            new_req,
                                            None,
                                            scheduler_output=scheduler_output,
                                        )
                                    if has_drafter_add_req:
                                        if coord._tp_rank == 0 and (
                                            ptoks or req_tenant is not None
                                        ):
                                            if added_in_call is not None and slot in added_in_call:
                                                coord.attach_deferred_prompt(
                                                    slot, ptoks, tenant_id=req_tenant
                                                )
                                            else:
                                                coord.stage_deferred_prompt(
                                                    slot, ptoks, tenant_id=req_tenant
                                                )
                                    else:
                                        coord.on_request_added(
                                            slot,
                                            prompt_tokens=ptoks if coord._tp_rank == 0 else None,
                                            tenant_id=req_tenant if coord._tp_rank == 0 else None,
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
