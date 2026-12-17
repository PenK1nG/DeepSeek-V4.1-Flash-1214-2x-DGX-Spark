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
import threading
import time
from typing import Any, Sequence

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
    index_prompt_dedup_entries: int = 1024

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
            index_prompt_dedup_entries=max(
                16,
                min(16_384, _env_int("SPARK_CROSS_SESSION_INDEX_PROMPT_DEDUP", 1024)),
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
    """Bounded thread-safe 4-level prompt-hash LRU with atomic disk persistence & multi-replica sync.

    When ``replica_id`` is configured (``SPARK_REPLICA_ID``), each Spark pair writes
    exclusively to ``<persist_dir>/replicas/<replica_id>/qhash_lru_v1.json`` using
    POSIX atomic rename (zero file-lock contention) and periodically merges peer
    replica snapshots via ``sync_from_peers()``.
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
            if self.replica_id:
                self.persist_path: Path | None = (
                    self.persist_root / "replicas" / self.replica_id / "qhash_lru_v1.json"
                )
            else:
                self.persist_path = self.persist_root / "qhash_lru_v1.json"
        else:
            self.persist_path = None
        self._lock = threading.Lock()
        # key -> (anchor_token, continuation_tuple, updated_ts)
        self._store: OrderedDict[str, tuple[int, tuple[int, ...], float]] = OrderedDict()
        self._non_seed_keys: set[str] = set()
        self._seed_keys: dict[str, set[str]] = {}
        self._dirty_writes = 0
        self._last_peer_scan_mono = 0.0
        self._peer_file_sig: dict[str, tuple[int, int]] = {}
        if self.persist_path is not None:
            self.load_from_disk()
            # Also inherit legacy root file + existing peer replicas/seeds on startup
            if self.persist_root is not None:
                if self.replica_id:
                    legacy = self.persist_root / "qhash_lru_v1.json"
                    if legacy.is_file():
                        self.load_from_disk(legacy)
                self.sync_from_peers(force=True)

    def __len__(self) -> int:
        with self._lock:
            return len(self._store)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()
            self._non_seed_keys.clear()
            self._seed_keys.clear()
            self._peer_file_sig.clear()

    def record_completion(
        self,
        prompt_tokens: Sequence[int],
        output_tokens: Sequence[int],
        *,
        persist_now: bool = False,
    ) -> int:
        """Record ``prompt -> output`` across all 4 prompt-hash levels."""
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
            for level, key in keys:
                scoped = f"{level}:{key}"
                self._store[scoped] = (anchor, cont, now_ts)
                self._store.move_to_end(scoped)
                self._non_seed_keys.add(scoped)
                while len(self._store) > self.max_entries:
                    ev_k, _ = self._store.popitem(last=False)
                    self._non_seed_keys.discard(ev_k)
            self._dirty_writes += 1
            should_save = self.persist_path is not None and (
                persist_now
                or bool(self.replica_id)
                or (self._dirty_writes % 8 == 0)
            )
        if should_save:
            self.save_to_disk()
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

    def save_to_disk(self, path: Path | None = None) -> bool:
        target = path or self.persist_path
        if target is None:
            return False
        with self._lock:
            entries = [
                {"k": k, "a": anchor, "c": list(cont), "t": round(ts, 3)}
                for k, (anchor, cont, ts) in self._store.items()
                if k in self._non_seed_keys
            ]
        tmp = target.parent / f".{target.name}.{os.getpid()}.{threading.get_ident()}.tmp"
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "replica_id": self.replica_id,
                        "entries": entries,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            os.replace(tmp, target)
            return True
        except OSError as exc:
            logger.debug("qhash disk save to %s skipped: %s", target, exc)
            try:
                if tmp.exists():
                    tmp.unlink()
            except OSError:
                pass
            return False

    def load_from_disk(
        self,
        path: Path | None = None,
        *,
        collect_continuations: list[tuple[int, ...]] | None = None,
        is_seed: bool = False,
        force_update: bool = False,
        collect_keys: set[str] | None = None,
    ) -> int:
        target = path or self.persist_path
        if target is None or not target.is_file():
            return 0
        try:
            raw = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return 0
        entries = raw.get("entries") if isinstance(raw, dict) else None
        if not isinstance(entries, list):
            return 0
        loaded = 0
        with self._lock:
            for item in entries:
                if not isinstance(item, dict):
                    continue
                k = item.get("k")
                a = item.get("a")
                c = item.get("c")
                ts_raw = item.get("t", 0.0)
                if not isinstance(k, str) or not isinstance(c, list) or len(c) < self.min_continuation:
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
                if isinstance(a, bool) or len(cont_tuple) < self.min_continuation:
                    continue
                if collect_keys is not None:
                    collect_keys.add(k)
                existing = self._store.get(k)
                if is_seed:
                    # Never clobber a live replica completion with a static seed entry
                    if k in self._non_seed_keys:
                        if collect_continuations is not None:
                            collect_continuations.append(cont_tuple)
                        continue
                    if not force_update and existing is not None and existing[2] >= ts and ts > 0.0:
                        continue
                else:
                    if existing is not None and k in self._non_seed_keys and existing[2] >= ts and ts > 0.0:
                        continue
                    self._non_seed_keys.add(k)
                self._store[k] = (anchor_int, cont_tuple, ts)
                self._store.move_to_end(k)
                while len(self._store) > self.max_entries:
                    ev_k, _ = self._store.popitem(last=False)
                    self._non_seed_keys.discard(ev_k)
                loaded += 1
                if collect_continuations is not None:
                    collect_continuations.append(cont_tuple)
        return loaded

    def _evict_seed_keys_locked(self, seed_name: str, keep_keys: set[str]) -> int:
        old_keys = self._seed_keys.get(seed_name)
        if not old_keys:
            if keep_keys:
                self._seed_keys[seed_name] = keep_keys
            else:
                self._seed_keys.pop(seed_name, None)
            return 0
        removed = old_keys - keep_keys
        evicted = 0
        if removed:
            for k in removed:
                if k in self._non_seed_keys:
                    continue
                if any(
                    other_name != seed_name and k in other_keys
                    for other_name, other_keys in self._seed_keys.items()
                ):
                    continue
                if self._store.pop(k, None) is not None:
                    evicted += 1
        if keep_keys:
            self._seed_keys[seed_name] = keep_keys
        else:
            self._seed_keys.pop(seed_name, None)
        return evicted

    def sync_from_peers(
        self,
        *,
        force: bool = False,
        collect_continuations: list[tuple[int, ...]] | None = None,
        collect_seed_continuations: dict[str, list[tuple[int, ...]]] | None = None,
        evicted_out: list[int] | None = None,
    ) -> tuple[bool, int]:
        """Scan ``<persist_dir>/replicas/*/qhash_lru_v1.json`` without locking peers.

        Returns ``(did_scan, merged_qhash_entries)``.  Uses ``(mtime_ns, size)``
        caching so unchanged peer snapshots cost only a single ``stat()``.
        Seed snapshots under ``replicas/seed-<ns>/`` are tracked per namespace
        so updates replace stale entries and deletions evict seed-only keys
        without removing live completions or other seeds.
        """
        if self.persist_root is None:
            return False, 0
        now_m = time.monotonic()
        if not force and (now_m - self._last_peer_scan_mono) < self.peer_sync_interval_s:
            return False, 0
        self._last_peer_scan_mono = now_m
        replicas_dir = self.persist_root / "replicas"
        merged = 0
        evicted_total = 0
        seen_files: set[str] = set()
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
                qfile = pdir / "qhash_lru_v1.json"
                try:
                    st = qfile.stat()
                except OSError:
                    continue
                sig = (int(st.st_mtime_ns), int(st.st_size))
                key_s = str(qfile)
                seen_files.add(key_s)
                if is_seed:
                    seen_seed_dirs.add(pdir.name)
                if not force and self._peer_file_sig.get(key_s) == sig:
                    continue
                if is_seed:
                    new_keys: set[str] = set()
                    seed_conts: list[tuple[int, ...]] = []
                    added = self.load_from_disk(
                        qfile,
                        collect_continuations=seed_conts,
                        is_seed=True,
                        force_update=True,
                        collect_keys=new_keys,
                    )
                    with self._lock:
                        evicted_total += self._evict_seed_keys_locked(pdir.name, new_keys)
                    if collect_seed_continuations is not None:
                        collect_seed_continuations[pdir.name] = seed_conts
                else:
                    added = self.load_from_disk(
                        qfile,
                        collect_continuations=collect_continuations,
                        is_seed=False,
                    )
                self._peer_file_sig[key_s] = sig
                merged += added

        # Clean up removed peer/seed snapshot files and evict deleted seed-only keys
        for stale_f in list(self._peer_file_sig):
            if stale_f not in seen_files:
                del self._peer_file_sig[stale_f]
        stale_seeds: list[str] = []
        with self._lock:
            for seed_name in list(self._seed_keys):
                if seed_name not in seen_seed_dirs:
                    evicted_total += self._evict_seed_keys_locked(seed_name, set())
                    stale_seeds.append(seed_name)
        if collect_seed_continuations is not None:
            for seed_name in stale_seeds:
                collect_seed_continuations[seed_name] = []
        if evicted_out is not None:
            evicted_out.append(evicted_total)
        return True, merged


# ---------------------------------------------------------------------------
# Cross-Session Rolling N-Gram Bank + Wide Chain Lookup
# ---------------------------------------------------------------------------


class CrossSessionCopyBank:
    """Bounded thread-safe host-RAM LRU index mapping ``ngram`` -> ``continuation`` + 4-level qhash."""

    def __init__(self, config: CrossSessionCopyConfig | None = None) -> None:
        self.config = config or CrossSessionCopyConfig.from_env()
        self._lock = threading.Lock()
        self._bank: OrderedDict[tuple[int, ...], tuple[int, ...]] = OrderedDict()
        self._non_seed_ngram_keys: set[tuple[int, ...]] = set()
        self._seed_ngram_keys: dict[str, set[tuple[int, ...]]] = {}
        self._peer_ng_sig: dict[str, tuple[int, int]] = {}
        self._indexed_prompt_hashes: OrderedDict[str, None] = OrderedDict()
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
        # Seed rolling n-gram bank from any peer/seed snapshots on startup
        if self.config.persist_dir:
            self.sync_from_peers(force=True)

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
        """Pull new peer replica & ``seed-<ns>`` ``qhash`` + continuation n-grams."""
        if not self.config.persist_dir:
            return 0
        peer_conts: list[tuple[int, ...]] = []
        seed_conts_map: dict[str, list[tuple[int, ...]]] = {}
        q_evicted: list[int] = []
        did_scan, merged_q = self.qhash.sync_from_peers(
            force=force,
            collect_continuations=peer_conts,
            collect_seed_continuations=seed_conts_map,
            evicted_out=q_evicted,
        )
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

    def save_ngrams_to_disk(self, *, max_snapshot_entries: int = 2048) -> bool:
        """Atomically persist top recent n-gram continuations for peer replicas (zero locks)."""
        if not self.config.persist_dir:
            return False
        root = Path(self.config.persist_dir)
        target = (
            (root / "replicas" / self.config.replica_id / "ngrams_v1.json")
            if self.config.replica_id
            else (root / "ngrams_v1.json")
        )
        with self._lock:
            live_items = [
                (k, v) for k, v in self._bank.items() if k in self._non_seed_ngram_keys
            ]
            items = live_items[-max(1, int(max_snapshot_entries)) :]
            rows = [[list(k), list(v)] for k, v in items]
        tmp = target.parent / f".{target.name}.{os.getpid()}.{threading.get_ident()}.tmp"
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "replica_id": self.config.replica_id,
                        "ngram_size": self.config.ngram_size,
                        "entries": rows,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            os.replace(tmp, target)
            return True
        except OSError:
            try:
                if tmp.exists():
                    tmp.unlink()
            except OSError:
                pass
            return False

    def _load_peer_ngrams(self, *, force: bool = False) -> int:
        if not self.config.persist_dir:
            return 0
        replicas_dir = Path(self.config.persist_dir) / "replicas"
        added = 0
        seen_files: set[str] = set()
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
                nfile = pdir / "ngrams_v1.json"
                try:
                    st = nfile.stat()
                except OSError:
                    continue
                sig = (int(st.st_mtime_ns), int(st.st_size))
                key_s = str(nfile)
                seen_files.add(key_s)
                source_id = f"{pdir.name}:ngrams"
                if is_seed:
                    seen_seed_sources.add(source_id)
                if not force and self._peer_ng_sig.get(key_s) == sig:
                    continue
                try:
                    raw = json.loads(nfile.read_text(encoding="utf-8"))
                    file_ngram_size = int(raw.get("ngram_size", 0)) if isinstance(raw, dict) else 0
                except (OSError, ValueError, TypeError):
                    continue
                if not isinstance(raw, dict) or file_ngram_size != self.config.ngram_size:
                    if is_seed:
                        added += self._replace_seed_ngrams(source_id, ())
                    self._peer_ng_sig[key_s] = sig
                    continue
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
                if is_seed:
                    added += self._replace_seed_ngrams(source_id, parsed_pairs)
                elif parsed_pairs:
                    with self._lock:
                        for kt, vt in parsed_pairs:
                            if kt not in self._bank or kt not in self._non_seed_ngram_keys:
                                self._bank[kt] = vt
                                self._bank.move_to_end(kt)
                                self._non_seed_ngram_keys.add(kt)
                                added += 1
                                while len(self._bank) > self.config.max_entries:
                                    ev_k, _ = self._bank.popitem(last=False)
                                    self._non_seed_ngram_keys.discard(ev_k)
                        self.stats.resident_entries = len(self._bank)
                self._peer_ng_sig[key_s] = sig

        for stale_f in list(self._peer_ng_sig):
            if stale_f not in seen_files:
                del self._peer_ng_sig[stale_f]
        with self._lock:
            for src in list(self._seed_ngram_keys):
                if src.endswith(":ngrams") and src not in seen_seed_sources:
                    evicted = self._evict_seed_ngrams_locked(src, set())
                    self.stats.seed_entries_evicted += evicted
            self.stats.resident_entries = len(self._bank)
        return added

    def clear(self) -> None:
        with self._lock:
            self._bank.clear()
            self._non_seed_ngram_keys.clear()
            self._seed_ngram_keys.clear()
            self._peer_ng_sig.clear()
            self._indexed_prompt_hashes.clear()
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
        stride: int | None = None,
    ) -> int:
        """Bounded prompt-side n-gram indexing with lightweight dedup LRU (CPU-only)."""
        n = self.config.ngram_size
        min_c = self.config.min_continuation
        cap = (
            self.config.index_prompt_max_tokens
            if max_tokens is None
            else max(n + min_c, int(max_tokens))
        )
        toks = [int(t) for t in prompt_tokens[:cap] if int(t) >= 0]
        if len(toks) < n + min_c:
            return 0
        try:
            raw_bytes = struct.pack(f"<{len(toks)}q", *toks)
        except struct.error:
            raw_bytes = ",".join(str(t) for t in toks).encode("ascii")
        digest = hashlib.blake2b(raw_bytes, digest_size=16).hexdigest()
        with self._lock:
            if digest in self._indexed_prompt_hashes:
                self._indexed_prompt_hashes.move_to_end(digest)
                self.stats.prompt_dedup_skips += 1
                return 0
            self._indexed_prompt_hashes[digest] = None
            while len(self._indexed_prompt_hashes) > self.config.index_prompt_dedup_entries:
                self._indexed_prompt_hashes.popitem(last=False)
        eff_stride = (1 if len(toks) <= 4096 else 4) if stride is None else max(1, int(stride))
        added = self.ingest_tokens(toks, stride=eff_stride)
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
            self.sync_from_peers(force=False)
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
            prompt_tokens, output_tokens, persist_now=persist_now
        )
        if count > 0:
            self.stats.qhash_records += 1
            self.stats.qhash_resident_entries = len(self.qhash)
        return count

    def probe_qhash(self, prompt_tokens: Sequence[int]) -> QHashMatch | None:
        if not self.config.qhash_enabled:
            return None
        if self.config.persist_dir:
            self.sync_from_peers(force=False)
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

    nfile = seed_dir / "ngrams_v1.json"
    qfile = seed_dir / "qhash_lru_v1.json"
    ngram_bytes = 0
    qhash_bytes = 0

    if ngram_map:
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
    elif nfile.exists():
        nfile.unlink()

    if qhash_map:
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
    elif qfile.exists():
        qfile.unlink()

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
        nfile = pdir / "ngrams_v1.json"
        qfile = pdir / "qhash_lru_v1.json"
        if nfile.is_file():
            try:
                st = nfile.stat()
                size_bytes += int(st.st_size)
                updated_at = max(updated_at, float(st.st_mtime))
                raw = json.loads(nfile.read_text(encoding="utf-8"))
                if isinstance(raw, dict) and isinstance(raw.get("entries"), list):
                    ng_count = len(raw["entries"])
            except (OSError, ValueError):
                pass
        if qfile.is_file():
            try:
                st = qfile.stat()
                size_bytes += int(st.st_size)
                updated_at = max(updated_at, float(st.st_mtime))
                raw = json.loads(qfile.read_text(encoding="utf-8"))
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
    # If draft_logits are present or allow_nongreedy=False, restrict strictly to T == 0.
    effective_nongreedy = bool(allow_nongreedy) and not bool(has_draft_logits)
    if effective_nongreedy or temperature_gpu is None:
        temp_ok = torch.ones((bs,), dtype=torch.bool, device=device)
    else:
        temp_ok = temperature_gpu[:bs] == 0.0

    # Respect stock in-request CopyDrafter: never override an existing in-request match.
    # Combine explicit chosen-source mask with live draft_tokens[:, num_draft_steps] check.
    stock_copy = torch.zeros((bs,), dtype=torch.bool, device=device)
    if stock_has_copy_mask is not None:
        stock_copy = stock_copy | stock_has_copy_mask[:bs].to(dtype=torch.bool, device=device)
    if draft_tokens is not None and gamma > int(num_draft_steps):
        stock_copy = stock_copy | (draft_tokens[:bs, int(num_draft_steps)] != -1)

    use_xs = anchor_ok & len_ok & (~stock_copy) & temp_ok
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
    ) -> int:
        """Enqueue a non-blocking D2H snapshot into slot ``step_id % ring_slots``."""
        import torch

        bs = min(int(idx_mapping.shape[0]), self.max_reqs)
        if bs <= 0:
            return -1
        r = int(step_id) % self.ring_slots
        if self._occupied[r]:
            # Ring wrapped before slot drained — overwrite oldest unconsumed slot safely
            self.overruns += 1
        idx = idx_mapping[:bs].to(dtype=torch.int64)
        max_rows = min(int(all_token_ids_gpu.shape[0]), int(total_len_gpu.shape[0]), self.max_reqs)
        max_seq = int(all_token_ids_gpu.shape[1])
        valid_idx = (idx >= 0) & (idx < max_rows)
        safe_idx = idx.clamp(min=0, max=max(0, max_rows - 1))
        sanitized_slots = torch.where(valid_idx, idx, torch.full_like(idx, -1))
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
            lens = self._lens_cpu[r, :bs].tolist()
            tails = self._tails_cpu[r, :bs].tolist()
            self._occupied[r] = False
            self.drained += 1
            out.append(ReadySnapshot(step_id=sid, slots=slots, total_lens=lens, tails=tails))
        return out


# ---------------------------------------------------------------------------
# Per-Slot CPU State Tracker & Coordinator (Slot-Indexed Wide Plans)
# ---------------------------------------------------------------------------


@dataclass
class _SlotState:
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
        # Slot-indexed wide plan working buffer + pinned H2D staging ring (prevents async H2D torn reads!)
        self._plan_cpu = torch.zeros(
            (self.max_reqs, 2 + self.window_width),
            dtype=torch.int64,
        )
        self._plan_h2d_ring_cpu = torch.zeros(
            (self.cfg.ring_slots, self.max_reqs, 2 + self.window_width),
            dtype=torch.int64,
            pin_memory=self._is_cuda,
        )
        self._plan_h2d_events: list[Any] = [
            torch.cuda.Event(enable_timing=False) if self._is_cuda else None
            for _ in range(self.cfg.ring_slots)
        ]
        self._h2d_ring_idx = 0
        self._plan_gpu = torch.zeros(
            (self.max_reqs, 2 + self.window_width),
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
        if callable(self._tp_broadcast_fn):
            self._tp_broadcast_fn(self._plan_gpu, src=0)
            self.bank.stats.tp_broadcasts += 1
            return
        try:
            from vllm.distributed import get_tp_group

            tp_group = get_tp_group()
            if hasattr(tp_group, "broadcast"):
                tp_group.broadcast(self._plan_gpu, src=0)
                self.bank.stats.tp_broadcasts += 1
        except Exception:
            logger.debug("TP broadcast for cross-session plans skipped", exc_info=True)

    def _write_slot_plan_cpu(self, slot: int, lagged_len: int, window: Sequence[int]) -> None:
        if not (0 <= slot < self.max_reqs):
            return
        w_len = min(len(window), self.window_width)
        row = self._plan_cpu[slot]
        if lagged_len <= 0 or w_len < (1 + self.cfg.min_continuation):
            row[0] = 0
            row[1] = 0
        else:
            row[0] = int(lagged_len)
            row[1] = int(w_len)
            for j in range(w_len):
                row[2 + j] = int(window[j])
            if w_len < self.window_width:
                row[2 + w_len :].fill_(-1)
        self._plan_dirty = True

    def on_request_added(
        self,
        slot: int,
        *,
        prompt_tokens: Sequence[int] | None = None,
    ) -> QHashMatch | None:
        """Reset slot state and run immediate 4-level qhash probe for token #1 drafting.

        Only Rank 0 updates the CPU bank/qhash index and staging plan table;
        non-zero TP ranks receive bit-identical plans via ``sync_plans_h2d_and_broadcast()``.
        """
        if self._tp_rank != 0:
            return None
        s_int = int(slot)
        st = _SlotState()
        if prompt_tokens:
            ptoks = [int(t) for t in prompt_tokens if int(t) >= 0]
            st.prompt_tokens = ptoks
            st.prompt_len = len(ptoks)
            st.tokens = list(ptoks)
            # Bounded CPU-only prompt auto-indexing with dedup LRU (zero decode-path sync)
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
                self._write_slot_plan_cpu(s_int, lagged_base, win)
            else:
                # Try direct n-gram match on prompt suffix for token #1 too
                cont = self.bank.lookup_wide_window(
                    ptoks, target_len=self.window_width - prefix_k
                )
                if cont is not None:
                    win = anchor_prefix + cont
                    st.plan_lagged_len = lagged_base
                    st.plan_window = win
                    self._write_slot_plan_cpu(s_int, lagged_base, win)
                else:
                    self._write_slot_plan_cpu(s_int, 0, ())
        else:
            self._write_slot_plan_cpu(s_int, 0, ())
        self._slots[s_int] = st
        return st.qhash_match

    def on_request_finished(self, slot: int) -> bool:
        """Harvest completed slot output into both n-gram bank and 4-level qhash store (Rank 0 only)."""
        if self._tp_rank != 0:
            return False
        # First drain any already-ready snapshots without blocking
        self._drain_and_update_cpu(lag_steps=0)
        st = self._slots.pop(int(slot), None)
        self._write_slot_plan_cpu(int(slot), 0, ())
        if st is None:
            return False
        self._harvest_slot(st)
        if self.cfg.persist_dir and self.cfg.replica_id:
            self.bank.save_ngrams_to_disk()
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
            for slot, tlen, tail in zip(snap.slots, snap.total_lens, snap.tails):
                if slot < 0 or slot >= self.max_reqs:
                    continue
                st = self._slots.get(slot)
                if st is None:
                    st = _SlotState()
                    self._slots[slot] = st
                self._merge_tail_into_slot(st, int(tlen), tail)
                self._harvest_slot(st)
                touched.add(slot)
        for slot in touched:
            self._refresh_slot_plan(slot, self._slots[slot])
        return len(ready)

    def sync_plans_h2d_and_broadcast(self) -> Any:
        """Non-blocking pinned-ring H2D upload of ``slot_plans`` on rank 0 + lockstep TP broadcast."""
        if self._tp_rank == 0 and self._plan_dirty:
            try:
                r = self._h2d_ring_idx % self.cfg.ring_slots
                ev = self._plan_h2d_events[r]
                # Never overwrite a pinned staging slot whose prior H2D DMA is still in flight
                if ev is None or ev.query():
                    self._plan_h2d_ring_cpu[r].copy_(self._plan_cpu)
                    self._plan_gpu.copy_(
                        self._plan_h2d_ring_cpu[r], non_blocking=self._is_cuda
                    )
                    if ev is not None:
                        ev.record()
                    self._h2d_ring_idx = (self._h2d_ring_idx + 1) % self.cfg.ring_slots
                    self._plan_dirty = False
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
                self._drain_and_update_cpu()
                self.ring.enqueue(
                    idx_mapping=idx_mapping,
                    all_token_ids_gpu=all_toks_gpu,
                    total_len_gpu=total_len_gpu,
                    step_id=self._step_id,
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

        batch_plans = plans_all.index_select(0, safe_idx)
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
        )
        return (
            batch_plans,
            batch_lens,
            last_sampled,
            stock_copy,
            valid_idx,
            batch_temp,
            anchor_history,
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
        (
            batch_plans,
            batch_lens,
            last_sampled,
            stock_copy,
            valid_idx,
            batch_temp,
            anchor_history,
        ) = cached_step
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

    if callable(orig_add_req) and not getattr(
        orig_add_req, "_ds41_1214_cross_copy_patched", False
    ):

        def _wrapped_add_request(self: Any, req_idx: int) -> Any:
            res = orig_add_req(self, req_idx)
            cfg = _get_bank().config
            if cfg.enabled:
                try:
                    coord = _get_coordinator(self)
                    if coord._tp_rank == 0:
                        ptoks = _read_prompt_from_req_states_cpu(
                            getattr(self, "req_states", None), int(req_idx)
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
                    drafter._ds41_xs_runner_bound = True
                res = orig_add_reqs(self, scheduler_output)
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
                                if coord._tp_rank == 0:
                                    for new_req in new_reqs:
                                        rid = getattr(new_req, "req_id", None)
                                        if rid not in req_map:
                                            continue
                                        slot = int(req_map[rid])
                                        ptoks = getattr(new_req, "prefill_token_ids", None)
                                        if ptoks is None:
                                            ptoks = getattr(new_req, "prompt_token_ids", None)
                                        if ptoks:
                                            coord.on_request_added(slot, prompt_tokens=ptoks)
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
                "replica_id": cfg_env.replica_id,
            },
        )
    return True
