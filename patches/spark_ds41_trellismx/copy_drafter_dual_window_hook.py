# SPDX-License-Identifier: Apache-2.0
"""Dual-Window CopyDrafter Hook — Pinned 2-Stride Head Prefix & v0.7.0 524K 18-Bit Index.

Modes (both 100% lossless, zero host sync on GPU, pure-stdlib CPU CI safe):
  1. ``v0.6.2`` Head-Window Mode (``SPARK_COPY_DRAFTER_DUAL_WINDOW=1``,
     ``SPARK_V070_COPY_524K=0``):
     - Per-slot 2-stride 6-gram head prefix hash table ``[max_reqs, 32768, 4]``
       ``int32`` (**512 KiB/slot**, **5.00 MiB** @ 10 slots).
     - Packs ``(gen16 << 14) | (a >> 1)`` for ``a in [0, 16382]`` and
       ``gen in [1, 65535]``, indexing strictly ``[0, head_limit)`` where
       ``head_limit = min(16384, total_len - 16384)``.
  2. ``v0.7.0`` Wave-2 524K 18-Bit Stride-2 Mode (``SPARK_V070_COPY_524K=1``):
     - Reuses the exact same ``[max_reqs, 32768, 4]`` ``int32`` (**5.00 MiB**
       @ 10 slots, zero extra table allocation!) repacked as
       ``(gen13 << 18) | (a >> 1)``:
       * **18 position bits** with stride 2 cover ``a in [0, 524,286]``
         (``(a >> 1) in [0, 262,143]``) with explicit ``delta in {0, 1}``
         odd-position handling covering all even & odd match ends ``<= 524,286``.
       * **13 positive generation bits** (``gen in [1, 8191]``): clears the slot's
         512 KiB hash row BEFORE wrapping ``8191 -> 1``.
       * **Strict Dual-Window Isolation (Zero Cross-Window N-Grams)**:
         Window 0 indexes ``[0, head_limit)`` (``6 <= a <= head_limit - lookahead``);
         Window 1 indexes ``[head_window, total_len - recent_window)`` starting
         strictly at ``a >= aligned_even_ceil(head_window + 6)`` so no 6-gram,
         matched suffix, or drafted ``lookahead`` continuation ever crosses
         ``0``, ``head_window``, or ``total_len - recent_window``.
       * **Invalid ``-1`` Slot Masking & Full Match Verification**:
         Negative ``idx_mapping`` slots (``-1`` incomplete prefills) are clamped
         before gathers and masked out through writeback; every hash hit performs
         full token-by-token suffix verification (including ``e - 1`` at odd
         ``delta = 1`` positions) before scoring.
       * Dispatches fused CUDA-graph-safe TileLang ``copy_index_524k`` +
         ``copy_probe_524k`` kernels when available on CUDA, with a 100%
         bit-identical PyTorch tensor fallback for CPU differential testing.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import os
import sys
import weakref
from typing import Any, Sequence

from .attach_ledger import record_hook_status


def _get_torch() -> Any:
    """Lazy torch accessor: avoids ~585 MiB eager torch import during CPU-only build/APIServer startup."""
    loaded = sys.modules.get("torch")
    if loaded is not None:
        return loaded
    if "torch" in sys.modules:
        # Explicitly blocked (`sys.modules['torch'] = None`) in pure-stdlib CPU CI
        return None
    try:
        import torch as _torch_mod

        return _torch_mod
    except Exception:  # pragma: no cover - stdlib-only CPU CI
        return None


logger = logging.getLogger(__name__)

HOOK_NAME = "copy_drafter_dual_window_hook"

HEAD_WINDOW_TOKENS = 16384
RECENT_DENSE_WINDOW = 16384
DENSE_SCAN_LIMIT = 32768
HEAD_STRIDE = 2
HEAD_GRAM = 6
HEAD_HASH_BUCKETS = 32768
HEAD_HASH_WAYS = 4
HEAD_TABLE_FLAT_ENTRIES = HEAD_HASH_BUCKETS * HEAD_HASH_WAYS
HEAD_POS_SHIFT = 14
HEAD_POS_MASK = (1 << HEAD_POS_SHIFT) - 1
HEAD_MAX_GEN = 65535

# v0.7.0 524K 18-bit stride-2 geometry (31 positive int32 bits = 13-bit gen + 18-bit pos)
COPY_524K_POS_BITS = 18
COPY_524K_POS_MASK = (1 << COPY_524K_POS_BITS) - 1  # 0x3FFFF = 262,143
COPY_524K_MAX_ANCHOR = COPY_524K_POS_MASK << 1  # 524,286
COPY_524K_GEN_BITS = 31 - COPY_524K_POS_BITS  # 13
COPY_524K_MAX_GEN = (1 << COPY_524K_GEN_BITS) - 1  # 8,191
COPY_524K_STATE_COLS = 2  # (head_indexed_upto, mid_indexed_upto)

DEFAULT_MAX_VERIFY_LEN = 64

_HASH_PRIMES = (
    0x9E3779B1,
    0x85EBCA77,
    0xC2B2AE3D,
    0x27D4EB2F,
    0x165667B1,
    0xD3A2646C,
)

_HOOK_INSTALLED: bool = False
_INSTALLED_524K: bool = False
_PATCHED_DRAFTER_ATTR = "_ds41_1214_dual_window_drafter_patched"
_PATCHED_MATCH_ATTR = "_ds41_1214_dual_window_match_patched"
_ACTIVE_CFG_ATTR = "_ds41_1214_dual_window_cfg"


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


def _aligned_mid_first_anchor(head_window_tokens: int) -> int:
    """Lowest 2-aligned 6-gram anchor whose 6 tokens lie 100% inside ``[head_window_tokens, ...)``."""
    return ((int(head_window_tokens) + HEAD_GRAM + HEAD_STRIDE - 1) // HEAD_STRIDE) * HEAD_STRIDE


@dataclass(frozen=True)
class DualWindowCopyConfig:
    """Configuration for the pinned 2-stride head / 524K prefix index."""

    enabled: bool = False
    enable_524k: bool = False
    head_window_tokens: int = HEAD_WINDOW_TOKENS
    recent_window_tokens: int = RECENT_DENSE_WINDOW
    dense_scan_limit: int = DENSE_SCAN_LIMIT
    max_verify_len: int = DEFAULT_MAX_VERIFY_LEN

    @property
    def pos_bits(self) -> int:
        return COPY_524K_POS_BITS if self.enable_524k else HEAD_POS_SHIFT

    @property
    def pos_mask(self) -> int:
        return COPY_524K_POS_MASK if self.enable_524k else HEAD_POS_MASK

    @property
    def max_anchor(self) -> int:
        return COPY_524K_MAX_ANCHOR if self.enable_524k else (self.head_window_tokens - HEAD_STRIDE)

    @property
    def max_gen(self) -> int:
        return COPY_524K_MAX_GEN if self.enable_524k else HEAD_MAX_GEN

    @classmethod
    def from_env(cls) -> "DualWindowCopyConfig":
        head_win = max(
            256,
            min(
                HEAD_WINDOW_TOKENS,
                _env_int("SPARK_COPY_DRAFTER_HEAD_WINDOW", HEAD_WINDOW_TOKENS),
            ),
        )
        max_ver = max(
            16,
            min(256, _env_int("SPARK_COPY_DRAFTER_HEAD_MAX_VERIFY", DEFAULT_MAX_VERIFY_LEN)),
        )
        enable_524k = _env_bool("SPARK_V070_COPY_524K", False)
        dual_win = _env_bool("SPARK_COPY_DRAFTER_DUAL_WINDOW", False)
        return cls(
            enabled=bool(dual_win or enable_524k),
            enable_524k=enable_524k,
            head_window_tokens=head_win,
            recent_window_tokens=RECENT_DENSE_WINDOW,
            dense_scan_limit=DENSE_SCAN_LIMIT,
            max_verify_len=max_ver,
        )


@dataclass
class DualWindowCopyStats:
    indexed_slots: int = 0
    slot_resets: int = 0
    generation_wraps: int = 0
    match_probes: int = 0
    head_hits: int = 0
    mid_524k_hits: int = 0


_STATS = DualWindowCopyStats()


def get_copy_drafter_dual_window_stats() -> DualWindowCopyStats:
    return _STATS


def reset_copy_drafter_dual_window_stats() -> None:
    _STATS.indexed_slots = 0
    _STATS.slot_resets = 0
    _STATS.generation_wraps = 0
    _STATS.match_probes = 0
    _STATS.head_hits = 0
    _STATS.mid_524k_hits = 0


def compute_head_limit(
    total_len: int,
    *,
    head_window_tokens: int = HEAD_WINDOW_TOKENS,
    recent_window_tokens: int = RECENT_DENSE_WINDOW,
    dense_scan_limit: int = DENSE_SCAN_LIMIT,
) -> int:
    """Return strict upper bound ``head_limit`` of ``[0, head_limit)`` (0 when dense scan suffices)."""
    if int(total_len) <= int(dense_scan_limit):
        return 0
    non_tail_end = int(total_len) - int(recent_window_tokens)
    if non_tail_end <= 0:
        return 0
    return min(int(head_window_tokens), non_tail_end)


def compute_mid_window_bounds(
    total_len: int,
    *,
    head_window_tokens: int = HEAD_WINDOW_TOKENS,
    recent_window_tokens: int = RECENT_DENSE_WINDOW,
    dense_scan_limit: int = DENSE_SCAN_LIMIT,
) -> tuple[int, int]:
    """Return ``(mid_start, mid_end)`` for Window 1 ``[head_window, total_len - recent_window)``."""
    if int(total_len) <= int(dense_scan_limit):
        return 0, 0
    non_tail_end = int(total_len) - int(recent_window_tokens)
    if non_tail_end <= int(head_window_tokens):
        return 0, 0
    return int(head_window_tokens), non_tail_end


def hash_6gram_py(tokens_rev6: Sequence[int]) -> int:
    """Deterministic 32-bit mix -> ``[0, HEAD_HASH_BUCKETS)`` for 6 reversed tokens ``[t_{e-1}..t_{e-6}]``."""
    acc = 0x45D9F3B
    for tok, prime in zip(tokens_rev6, _HASH_PRIMES):
        v = int(tok) & 0xFFFFFFFF
        acc = (acc ^ ((v * prime) & 0xFFFFFFFF)) & 0xFFFFFFFF
        acc = (((acc << 13) | (acc >> 19)) * 0x5BD1E995) & 0xFFFFFFFF
    return ((acc ^ (acc >> 15)) & 0xFFFFFFFF) & (HEAD_HASH_BUCKETS - 1)


def pack_copy_score(run: int, source_end: int, lookahead: int) -> int:
    """Encode ``tilelang_copy.copy_match`` full-lookahead packed int64 score ``(run << 32) | (e + lookahead)``."""
    if run <= 0:
        return -1
    return (int(run) << 32) | (int(source_end) + int(lookahead))


def unpack_copy_score(score: int, lookahead: int) -> tuple[int, int]:
    """Decode ``(run, source_end)`` from a full-lookahead packed int64 score."""
    if int(score) < 0:
        return 0, -1
    run = int(score) >> 32
    priority = int(score) & 0xFFFFFFFF
    return run, priority - int(lookahead)


class DualWindowHeadIndex:
    """Pure-Python generation-safe 2-stride prefix index & matcher (16K head & v0.7.0 524K dual-window).

    Bit-exact reference engine used by offline stdlib-only CPU CI unit tests and
    tensor differential verification. Memory footprint matches the GPU layout:
    ``max_reqs * 32768 * 4`` 32-bit entries (5.00 MiB for 10 slots).
    """

    def __init__(
        self,
        max_reqs: int = 10,
        *,
        config: DualWindowCopyConfig | None = None,
    ) -> None:
        self.max_reqs = max(1, int(max_reqs))
        self.config = config or DualWindowCopyConfig(enabled=True)
        self.table_bytes = self.max_reqs * HEAD_TABLE_FLAT_ENTRIES * 4
        self._table: list[list[list[int]]] = [
            [[0] * HEAD_HASH_WAYS for _ in range(HEAD_HASH_BUCKETS)]
            for _ in range(self.max_reqs)
        ]
        self._slot_gen: list[int] = [1] * self.max_reqs
        self._indexed_upto: list[int] = [0] * self.max_reqs
        self._mid_indexed_upto: list[int] = [0] * self.max_reqs

    @property
    def slot_generations(self) -> tuple[int, ...]:
        return tuple(self._slot_gen)

    def reset_slot(self, slot: int, *, force_advance: bool = False) -> int:
        """Advance ``slot``'s generation tag (clearing table BEFORE 13-bit / 16-bit wrap)."""
        if not (0 <= slot < self.max_reqs):
            raise IndexError(f"slot {slot} out of range [0, {self.max_reqs})")
        _STATS.slot_resets += 1
        has_entries = (
            force_advance
            or self._indexed_upto[slot] > 0
            or self._mid_indexed_upto[slot] > 0
        )
        if has_entries:
            max_gen = self.config.max_gen
            nxt = self._slot_gen[slot] + 1
            if nxt > max_gen:
                # Clear the slot's entire 512 KiB hash row BEFORE wrapping generation to 1
                self._table[slot] = [
                    [0] * HEAD_HASH_WAYS for _ in range(HEAD_HASH_BUCKETS)
                ]
                nxt = 1
                _STATS.generation_wraps += 1
            self._slot_gen[slot] = nxt
            self._indexed_upto[slot] = 0
            self._mid_indexed_upto[slot] = 0
        return self._slot_gen[slot]

    def _insert_anchor_range(
        self,
        slot: int,
        tokens: Sequence[int],
        start_a: int,
        end_a: int,
    ) -> int:
        pos_bits = self.config.pos_bits
        pos_mask = self.config.pos_mask
        max_anchor = self.config.max_anchor
        capped_end = min(int(end_a), int(max_anchor))
        if start_a > capped_end:
            return 0
        gen_tag = self._slot_gen[slot] << pos_bits
        slot_tbl = self._table[slot]
        inserted = 0
        for a in range(start_a, capped_end + 1, HEAD_STRIDE):
            pos_code = a >> 1
            if pos_code > pos_mask:
                break
            rev6 = (
                tokens[a - 1],
                tokens[a - 2],
                tokens[a - 3],
                tokens[a - 4],
                tokens[a - 5],
                tokens[a - 6],
            )
            bkt = hash_6gram_py(rev6)
            packed = gen_tag | pos_code
            ways = slot_tbl[bkt]
            carry = packed
            for w in range(HEAD_HASH_WAYS):
                cur = ways[w]
                if carry > cur:
                    ways[w], carry = carry, cur
                elif carry == cur:
                    break
            inserted += 1
        return inserted

    def index_slot(
        self,
        slot: int,
        tokens: Sequence[int],
        total_len: int | None = None,
        *,
        lookahead: int = 31,
    ) -> int:
        """Incrementally index 2-aligned 6-grams strictly inside isolated windows."""
        if not self.config.enabled or slot < 0 or slot >= self.max_reqs:
            return 0
        eff_len = len(tokens) if total_len is None else min(len(tokens), int(total_len))
        head_limit = compute_head_limit(
            eff_len,
            head_window_tokens=self.config.head_window_tokens,
            recent_window_tokens=self.config.recent_window_tokens,
            dense_scan_limit=self.config.dense_scan_limit,
        )
        inserted = 0

        # Window 0 (W_head): [0, head_limit), anchors in [6, head_limit - lookahead]
        head_max_end = head_limit - int(lookahead)
        if head_max_end >= HEAD_GRAM:
            head_end_a = min(
                (head_max_end // HEAD_STRIDE) * HEAD_STRIDE,
                self.config.max_anchor,
            )
            start_head_a = max(
                HEAD_GRAM,
                ((self._indexed_upto[slot] // HEAD_STRIDE) + 1) * HEAD_STRIDE
                if self._indexed_upto[slot] > 0
                else HEAD_GRAM,
            )
            if start_head_a <= head_end_a:
                inserted += self._insert_anchor_range(
                    slot, tokens, start_head_a, head_end_a
                )
                self._indexed_upto[slot] = head_end_a

        # Window 1 (W_mid, v0.7.0 524K 18-bit mode): [head_window, non_tail_end)
        # Strictly forbids cross-window 6-grams across head_window!
        if self.config.enable_524k:
            mid_start, mid_end = compute_mid_window_bounds(
                eff_len,
                head_window_tokens=self.config.head_window_tokens,
                recent_window_tokens=self.config.recent_window_tokens,
                dense_scan_limit=self.config.dense_scan_limit,
            )
            if mid_end > mid_start:
                mid_first_valid = _aligned_mid_first_anchor(mid_start)
                mid_max_end = mid_end - int(lookahead)
                if mid_max_end >= mid_first_valid:
                    mid_end_a = min(
                        (mid_max_end // HEAD_STRIDE) * HEAD_STRIDE,
                        self.config.max_anchor,
                    )
                    start_mid_a = max(
                        mid_first_valid,
                        ((self._mid_indexed_upto[slot] // HEAD_STRIDE) + 1) * HEAD_STRIDE
                        if self._mid_indexed_upto[slot] > 0
                        else mid_first_valid,
                    )
                    if start_mid_a <= mid_end_a:
                        inserted += self._insert_anchor_range(
                            slot, tokens, start_mid_a, mid_end_a
                        )
                        self._mid_indexed_upto[slot] = mid_end_a

        if inserted > 0:
            _STATS.indexed_slots += 1
        return inserted

    def match_slot(
        self,
        slot: int,
        tokens: Sequence[int],
        total_len: int | None = None,
        *,
        min_match: int = 8,
        lookahead: int = 31,
    ) -> tuple[int, int, int]:
        """Probe ``slot``'s 2-stride index (explicit ``delta in {0, 1}`` odd/even positions)
        and return ``(best_score, best_run, best_source_end)``."""
        if not self.config.enabled or slot < 0 or slot >= self.max_reqs:
            return -1, 0, -1
        eff_len = len(tokens) if total_len is None else min(len(tokens), int(total_len))
        head_limit = compute_head_limit(
            eff_len,
            head_window_tokens=self.config.head_window_tokens,
            recent_window_tokens=self.config.recent_window_tokens,
            dense_scan_limit=self.config.dense_scan_limit,
        )
        mid_start, mid_end = (
            compute_mid_window_bounds(
                eff_len,
                head_window_tokens=self.config.head_window_tokens,
                recent_window_tokens=self.config.recent_window_tokens,
                dense_scan_limit=self.config.dense_scan_limit,
            )
            if self.config.enable_524k
            else (0, 0)
        )
        head_usable = head_limit >= int(min_match) + int(lookahead)
        mid_usable = (mid_end - mid_start) >= int(min_match) + int(lookahead)
        if not head_usable and not mid_usable:
            return -1, 0, -1

        self.index_slot(slot, tokens, eff_len, lookahead=lookahead)

        _STATS.match_probes += 1
        pos_bits = self.config.pos_bits
        pos_mask = self.config.pos_mask
        cur_gen = self._slot_gen[slot]
        slot_tbl = self._table[slot]
        max_ver = min(self.config.max_verify_len, eff_len)
        head_win = int(self.config.head_window_tokens)
        mid_first_valid = _aligned_mid_first_anchor(head_win)
        best_score = -1
        best_run = 0
        best_end = -1
        best_in_mid = False

        for delta in (0, 1):
            q_end = eff_len - delta
            if q_end < HEAD_GRAM:
                continue
            rev6 = (
                tokens[q_end - 1],
                tokens[q_end - 2],
                tokens[q_end - 3],
                tokens[q_end - 4],
                tokens[q_end - 5],
                tokens[q_end - 6],
            )
            bkt = hash_6gram_py(rev6)
            for entry in slot_tbl[bkt]:
                if (entry >> pos_bits) != cur_gen:
                    continue
                a = (entry & pos_mask) << 1
                if a < head_win:
                    win_start = 0
                    win_end = head_limit
                elif self.config.enable_524k and a >= mid_first_valid:
                    win_start = mid_start
                    win_end = mid_end
                else:
                    continue
                e = a + delta
                if e < win_start + int(min_match) or (e + int(lookahead)) > win_end:
                    continue
                # Full token-by-token verification starting at k=0 (including odd e-1)
                if tokens[e - 1] != tokens[eff_len - 1] or tokens[e - 2] != tokens[eff_len - 2]:
                    continue
                limit_run = min(max_ver, e - win_start, eff_len - e)
                run = 2
                while run < limit_run and tokens[e - 1 - run] == tokens[eff_len - 1 - run]:
                    run += 1
                if run >= int(min_match):
                    score = pack_copy_score(run, e, lookahead)
                    if score > best_score:
                        best_score = score
                        best_run = run
                        best_end = e
                        best_in_mid = a >= mid_first_valid

        if best_score >= 0:
            if best_in_mid:
                _STATS.mid_524k_hits += 1
            else:
                _STATS.head_hits += 1
        return best_score, best_run, best_end


class Copy524KStride2Index(DualWindowHeadIndex):
    """Convenience constructor for the v0.7.0 524K 18-bit stride-2 CopyDrafter index."""

    def __init__(
        self,
        max_reqs: int = 10,
        *,
        head_window_tokens: int = HEAD_WINDOW_TOKENS,
        recent_window_tokens: int = RECENT_DENSE_WINDOW,
        dense_scan_limit: int = DENSE_SCAN_LIMIT,
        max_verify_len: int = DEFAULT_MAX_VERIFY_LEN,
    ) -> None:
        super().__init__(
            max_reqs=max_reqs,
            config=DualWindowCopyConfig(
                enabled=True,
                enable_524k=True,
                head_window_tokens=head_window_tokens,
                recent_window_tokens=recent_window_tokens,
                dense_scan_limit=dense_scan_limit,
                max_verify_len=max_verify_len,
            ),
        )


class _DualWindowGpuTable:
    """Zero-host-sync GPU tensor hash table ``[max_reqs, 32768, 4]`` ``int32`` (5.0 MiB @ 10 slots)."""

    def __init__(
        self,
        max_reqs: int,
        device: Any,
        config: DualWindowCopyConfig,
    ) -> None:
        torch_mod = _get_torch()
        assert torch_mod is not None
        self._torch = torch_mod
        self.max_reqs = max(1, int(max_reqs))
        self.device = device
        self.config = config
        # Contiguous 1D backing slab with +1 trailing int32 discard sink at index
        # max_reqs * HEAD_TABLE_FLAT_ENTRIES so table_2d has exact dense stride (131072, 1).
        self._storage_1d = torch_mod.zeros(
            (self.max_reqs * HEAD_TABLE_FLAT_ENTRIES + 1,),
            dtype=torch_mod.int32,
            device=device,
        )
        self.table_2d = self._storage_1d[
            : self.max_reqs * HEAD_TABLE_FLAT_ENTRIES
        ].view(self.max_reqs, HEAD_TABLE_FLAT_ENTRIES)
        assert self.table_2d.is_contiguous(), self.table_2d.stride()
        self.table = self.table_2d.view(
            self.max_reqs, HEAD_HASH_BUCKETS, HEAD_HASH_WAYS
        )
        self.slot_gen_gpu = torch_mod.ones(
            (self.max_reqs,), dtype=torch_mod.int32, device=device
        )
        # Per-slot (head_indexed_upto, mid_indexed_upto) for incremental 524K indexing
        self.state_524k_gpu = torch_mod.zeros(
            (self.max_reqs, COPY_524K_STATE_COLS),
            dtype=torch_mod.int32,
            device=device,
        )
        self.host_slot_gen: list[int] = [1] * self.max_reqs
        self.host_indexed_gen: list[int] = [0] * self.max_reqs
        self.host_head_upto: list[int] = [0] * self.max_reqs
        self.host_mid_upto: list[int] = [0] * self.max_reqs
        self.host_slot_dirty: list[bool] = [False] * self.max_reqs

        max_ver = config.max_verify_len
        self._ver_offsets = torch_mod.arange(max_ver, dtype=torch_mod.int64, device=device)
        self._ver_positions = torch_mod.arange(max_ver, dtype=torch_mod.int32, device=device)
        self._deltas = torch_mod.tensor([0, 1], dtype=torch_mod.int32, device=device)
        self._ways_idx = torch_mod.arange(HEAD_HASH_WAYS, dtype=torch_mod.int64, device=device)
        self._anchor_ends = torch_mod.arange(
            HEAD_GRAM,
            config.head_window_tokens + 1,
            HEAD_STRIDE,
            dtype=torch_mod.int64,
            device=device,
        )
        self._gram_rev = torch_mod.arange(1, HEAD_GRAM + 1, dtype=torch_mod.int64, device=device)

    def is_slot_indexed_for_current_gen(self, slot: int) -> bool:
        return (
            0 <= slot < self.max_reqs
            and self.host_indexed_gen[slot] == self.host_slot_gen[slot]
        )

    def _hash6_tensor(self, rev6_tokens: Any) -> Any:
        """Vectorized 6-gram hash matching ``hash_6gram_py`` on ``[..., 6]`` int64 tensor."""
        torch_mod = self._torch
        acc = torch_mod.full(
            rev6_tokens.shape[:-1],
            0x45D9F3B,
            dtype=torch_mod.int64,
            device=self.device,
        )
        mask32 = 0xFFFFFFFF
        for k in range(HEAD_GRAM):
            v = rev6_tokens[..., k].to(torch_mod.int64) & mask32
            mixed = (v * int(_HASH_PRIMES[k])) & mask32
            acc = (acc ^ mixed) & mask32
            rot = (((acc << 13) & mask32) | (acc >> 19)) & mask32
            acc = (rot * 0x5BD1E995) & mask32
        return ((acc ^ (acc >> 15)) & (HEAD_HASH_BUCKETS - 1)).to(torch_mod.int64)

    def on_slots_reset(self, slots: list[int]) -> None:
        if not slots:
            return
        torch_mod = self._torch
        max_gen = self.config.max_gen
        wrap_slots: list[int] = []
        reset_slots: list[int] = []
        seen_slots: set[int] = set()
        changed = False
        for raw_s in slots:
            s = int(raw_s)
            if not (0 <= s < self.max_reqs) or s in seen_slots:
                continue
            seen_slots.add(s)
            _STATS.slot_resets += 1
            # Under CUDA Graph replay, 524K TileLang kernels mutate table_2d/state_524k_gpu
            # on device without running Python wrappers, so advance recycled 524K slots unconditionally.
            was_used = (
                bool(self.config.enable_524k)
                or self.host_indexed_gen[s] != 0
                or self.host_slot_dirty[s]
                or self.host_head_upto[s] > 0
                or self.host_mid_upto[s] > 0
            )
            if was_used:
                nxt = self.host_slot_gen[s] + 1
                if nxt > max_gen:
                    nxt = 1
                    wrap_slots.append(s)
                    _STATS.generation_wraps += 1
                self.host_slot_gen[s] = nxt
                self.host_indexed_gen[s] = 0
                self.host_head_upto[s] = 0
                self.host_mid_upto[s] = 0
                self.host_slot_dirty[s] = False
                reset_slots.append(s)
                changed = True
        # Clear wrapped hash rows and device cursors BEFORE publishing the new generation.
        if wrap_slots:
            idx_t = torch_mod.tensor(wrap_slots, dtype=torch_mod.int64, device=self.device)
            self.table_2d.index_fill_(0, idx_t, 0)
        if reset_slots:
            rst_t = torch_mod.tensor(reset_slots, dtype=torch_mod.int64, device=self.device)
            self.state_524k_gpu.index_fill_(0, rst_t, 0)
        if changed:
            gen_cpu = torch_mod.tensor(self.host_slot_gen, dtype=torch_mod.int32)
            self.slot_gen_gpu.copy_(gen_cpu, non_blocking=True)

    def _scatter_sorted_anchors_into_slot(
        self,
        slot: int,
        anchors: Any,
        history: Any,
        *,
        preserve_existing_ways: bool = False,
    ) -> None:
        torch_mod = self._torch
        n_new = int(anchors.shape[0])
        if n_new <= 0:
            return
        pos_bits = self.config.pos_bits
        pos_mask = self.config.pos_mask
        cur_gen = int(self.host_slot_gen[slot])
        gram_pos = anchors[:, None] - self._gram_rev[None, :]  # [N, 6]
        rev6 = history[slot, gram_pos]
        buckets_new = self._hash6_tensor(rev6)
        pos_codes = ((anchors >> 1) & pos_mask).to(torch_mod.int32)
        packed_new = ((cur_gen << pos_bits) | pos_codes).to(torch_mod.int32)

        if preserve_existing_ways:
            uniq_b = torch_mod.unique(buckets_new)
            exist_ways = self.table[slot].index_select(0, uniq_b)  # [U, 4]
            # Existing ways are stored descending (way 0 largest); flip to ascending
            exist_asc = exist_ways.flip(1).reshape(-1)  # [4*U]
            exist_b = uniq_b.repeat_interleave(HEAD_HASH_WAYS)  # [4*U]
            keep = (exist_asc >> pos_bits) == cur_gen
            if bool(keep.any()):
                buckets_all = torch_mod.cat((exist_b[keep], buckets_new), dim=0)
                packed_all = torch_mod.cat((exist_asc[keep], packed_new), dim=0)
                # Deduplicate identical (bucket, packed) pairs while keeping ascending packed order
                order_p = torch_mod.argsort(packed_all, stable=True)
                buckets_all = buckets_all[order_p]
                packed_all = packed_all[order_p]
            else:
                buckets_all = buckets_new
                packed_all = packed_new
        else:
            buckets_all = buckets_new
            packed_all = packed_new

        n_items = int(packed_all.shape[0])
        idx_n = torch_mod.arange(n_items, dtype=torch_mod.int64, device=self.device)
        global_sink_idx = self.max_reqs * HEAD_TABLE_FLAT_ENTRIES
        slot_base = int(slot) * HEAD_TABLE_FLAT_ENTRIES

        order = torch_mod.argsort(buckets_all, stable=True)
        b_sorted = buckets_all[order]
        p_sorted = packed_all[order]

        if n_items > 1:
            dedup_keep = torch_mod.ones((n_items,), dtype=torch_mod.bool, device=self.device)
            dedup_keep[1:] = (b_sorted[1:] != b_sorted[:-1]) | (p_sorted[1:] != p_sorted[:-1])
            if not bool(dedup_keep.all()):
                b_sorted = b_sorted[dedup_keep]
                p_sorted = p_sorted[dedup_keep]
                n_items = int(p_sorted.shape[0])
                idx_n = torch_mod.arange(n_items, dtype=torch_mod.int64, device=self.device)

        is_run_end = torch_mod.ones((n_items,), dtype=torch_mod.bool, device=self.device)
        if n_items > 1:
            is_run_end[:-1] = b_sorted[:-1] != b_sorted[1:]
        end_markers = torch_mod.where(
            is_run_end,
            idx_n,
            torch_mod.full_like(idx_n, n_items),
        )
        run_end_idx = torch_mod.cummin(end_markers.flip(0), dim=0).values.flip(0)
        way_rank = run_end_idx - idx_n

        valid_way = (way_rank >= 0) & (way_rank < HEAD_HASH_WAYS)
        flat_dst = torch_mod.where(
            valid_way,
            slot_base + b_sorted * HEAD_HASH_WAYS + way_rank,
            torch_mod.full_like(b_sorted, global_sink_idx),
        )
        self._storage_1d.scatter_(0, flat_dst, p_sorted)

    def maybe_index_slots_eager(
        self,
        slots_to_index: list[int],
        history: Any,
        lookahead: int,
    ) -> None:
        """Populate 2-stride ``[0 .. head_window - lookahead]`` entries once per confirmed >32K slot."""
        if not slots_to_index or self.config.enable_524k:
            return
        max_anchor = self.config.head_window_tokens - int(lookahead)
        if max_anchor < HEAD_GRAM or int(history.shape[1]) < self.config.head_window_tokens:
            return
        num_anchors = (max_anchor - HEAD_GRAM) // HEAD_STRIDE + 1
        anchors = self._anchor_ends[:num_anchors]

        for slot in slots_to_index:
            if not (0 <= slot < self.max_reqs) or self.is_slot_indexed_for_current_gen(slot):
                continue
            self._scatter_sorted_anchors_into_slot(slot, anchors, history)
            self.host_indexed_gen[slot] = int(self.host_slot_gen[slot])
            self.host_head_upto[slot] = int(anchors[-1].item()) if int(anchors.shape[0]) > 0 else 0
            self.host_slot_dirty[slot] = True
            _STATS.indexed_slots += 1

    def maybe_index_slots_524k_tensor(
        self,
        idx_mapping: Any,
        history: Any,
        total_len: Any,
        lookahead: int,
    ) -> None:
        """Tensor fallback for incremental 524K 18-bit dual-window indexing (CPU differential tests)."""
        torch_mod = self._torch
        max_hist = int(history.shape[1])
        raw_slots = [int(x) for x in idx_mapping.detach().cpu().tolist()]
        seen: set[int] = set()
        for slot in raw_slots:
            if slot < 0 or slot >= self.max_reqs or slot in seen:
                continue
            seen.add(slot)
            eff_len = min(int(total_len[slot].item()), max_hist)
            if eff_len <= int(self.config.dense_scan_limit):
                continue
            head_limit = compute_head_limit(
                eff_len,
                head_window_tokens=self.config.head_window_tokens,
                recent_window_tokens=self.config.recent_window_tokens,
                dense_scan_limit=self.config.dense_scan_limit,
            )
            ranges: list[Any] = []
            had_prior = self.host_head_upto[slot] > 0 or self.host_mid_upto[slot] > 0

            head_max_end = head_limit - int(lookahead)
            if head_max_end >= HEAD_GRAM:
                head_end_a = min(
                    (head_max_end // HEAD_STRIDE) * HEAD_STRIDE,
                    self.config.max_anchor,
                )
                start_head_a = (
                    ((self.host_head_upto[slot] // HEAD_STRIDE) + 1) * HEAD_STRIDE
                    if self.host_head_upto[slot] > 0
                    else HEAD_GRAM
                )
                if start_head_a <= head_end_a:
                    ranges.append(
                        torch_mod.arange(
                            start_head_a,
                            head_end_a + 1,
                            HEAD_STRIDE,
                            dtype=torch_mod.int64,
                            device=self.device,
                        )
                    )
                    self.host_head_upto[slot] = head_end_a

            mid_start, mid_end = compute_mid_window_bounds(
                eff_len,
                head_window_tokens=self.config.head_window_tokens,
                recent_window_tokens=self.config.recent_window_tokens,
                dense_scan_limit=self.config.dense_scan_limit,
            )
            if mid_end > mid_start:
                mid_first_valid = _aligned_mid_first_anchor(mid_start)
                mid_max_end = mid_end - int(lookahead)
                if mid_max_end >= mid_first_valid:
                    mid_end_a = min(
                        (mid_max_end // HEAD_STRIDE) * HEAD_STRIDE,
                        self.config.max_anchor,
                    )
                    start_mid_a = (
                        ((self.host_mid_upto[slot] // HEAD_STRIDE) + 1) * HEAD_STRIDE
                        if self.host_mid_upto[slot] > 0
                        else mid_first_valid
                    )
                    if start_mid_a <= mid_end_a:
                        ranges.append(
                            torch_mod.arange(
                                start_mid_a,
                                mid_end_a + 1,
                                HEAD_STRIDE,
                                dtype=torch_mod.int64,
                                device=self.device,
                            )
                        )
                        self.host_mid_upto[slot] = mid_end_a

            if ranges:
                all_anchors = ranges[0] if len(ranges) == 1 else torch_mod.cat(ranges, dim=0)
                self._scatter_sorted_anchors_into_slot(
                    slot,
                    all_anchors,
                    history,
                    preserve_existing_ways=had_prior,
                )
                self.state_524k_gpu[slot, 0] = self.host_head_upto[slot]
                self.state_524k_gpu[slot, 1] = self.host_mid_upto[slot]
                self.host_indexed_gen[slot] = int(self.host_slot_gen[slot])
                self.host_slot_dirty[slot] = True
                _STATS.indexed_slots += 1

    def probe_and_merge_gpu(
        self,
        idx_mapping: Any,
        history: Any,
        total_len: Any,
        sources: Any,
        min_match: int,
        lookahead: int,
    ) -> None:
        """Pure-tensor head / 524K probe & packed int64 score merge (strictly masks -1 slots)."""
        torch_mod = self._torch
        bsz = int(idx_mapping.shape[0])
        if bsz <= 0:
            return
        if self.config.enable_524k:
            self.maybe_index_slots_524k_tensor(
                idx_mapping, history, total_len, int(lookahead)
            )
        max_hist = int(history.shape[1])
        max_ver = min(self.config.max_verify_len, max_hist)
        if max_ver < max(HEAD_GRAM + 1, int(min_match)):
            return

        pos_bits = self.config.pos_bits
        pos_mask = self.config.pos_mask
        head_win = int(self.config.head_window_tokens)
        mid_first_valid = _aligned_mid_first_anchor(head_win)

        raw_slots = idx_mapping.to(torch_mod.int64)  # [B], may contain -1 for incomplete prefills!
        valid_slot = (raw_slots >= 0) & (raw_slots < self.max_reqs)  # [B]
        slots = raw_slots.clamp(min=0, max=self.max_reqs - 1)  # [B] safe gather indices
        self.host_slot_dirty = [True] * self.max_reqs

        lengths = total_len.index_select(0, slots).to(torch_mod.int32)  # [B]
        lengths = torch_mod.where(valid_slot, lengths, torch_mod.zeros_like(lengths))
        is_long = valid_slot & (lengths > int(self.config.dense_scan_limit))
        non_tail_ends = torch_mod.where(
            is_long,
            (lengths - int(self.config.recent_window_tokens)).clamp(min=0),
            torch_mod.zeros_like(lengths),
        )  # [B]
        head_limits = non_tail_ends.clamp(min=0, max=head_win)  # [B]

        ver_off = self._ver_offsets[:max_ver]  # [V]
        q_pos = torch_mod.clamp(
            lengths.to(torch_mod.int64)[:, None] - 1 - ver_off[None, :],
            min=0,
            max=max_hist - 1,
        )
        q_tokens = history[slots[:, None], q_pos]  # [B, V]

        rev6_d0 = q_tokens[:, 0:HEAD_GRAM]
        rev6_d1 = q_tokens[:, 1 : HEAD_GRAM + 1]
        rev6_both = torch_mod.stack((rev6_d0, rev6_d1), dim=1)  # [B, 2, 6]
        buckets = self._hash6_tensor(rev6_both)  # [B, 2]

        entries = self.table[
            slots[:, None, None],
            buckets[:, :, None],
            self._ways_idx[None, None, :],
        ]  # [B, 2, 4]
        cur_gens = self.slot_gen_gpu.index_select(0, slots)[:, None, None]  # [B, 1, 1]
        gen_ok = (entries >> pos_bits) == cur_gens

        cand_a = ((entries & pos_mask) << 1).to(torch_mod.int32)  # [B, 2, 4]
        cand_e = cand_a + self._deltas[None, :, None]  # [B, 2, 4]

        in_head = cand_a < head_win
        if self.config.enable_524k:
            in_mid = cand_a >= mid_first_valid
            win_ok = in_head | in_mid
            win_starts = torch_mod.where(
                in_head,
                torch_mod.zeros_like(cand_a),
                torch_mod.full_like(cand_a, head_win),
            )
            win_ends = torch_mod.where(
                in_head,
                head_limits[:, None, None],
                non_tail_ends[:, None, None],
            )
        else:
            win_ok = in_head
            win_starts = torch_mod.zeros_like(cand_a)
            win_ends = head_limits[:, None, None]

        valid_e = (
            is_long[:, None, None]
            & gen_ok
            & win_ok
            & (cand_e >= (win_starts + int(min_match)))
            & ((cand_e + int(lookahead)) <= win_ends)
        )

        flat_e = cand_e.reshape(bsz, 2 * HEAD_HASH_WAYS)  # [B, 8]
        flat_win_starts = win_starts.reshape(bsz, 2 * HEAD_HASH_WAYS)  # [B, 8]
        flat_valid = valid_e.reshape(bsz, 2 * HEAD_HASH_WAYS)  # [B, 8]

        cand_pos = torch_mod.clamp(
            flat_e.to(torch_mod.int64)[:, :, None] - 1 - ver_off[None, None, :],
            min=0,
            max=max_hist - 1,
        )  # [B, 8, V]
        cand_tokens = history[slots[:, None, None], cand_pos]  # [B, 8, V]

        eq = cand_tokens == q_tokens[:, None, :]  # [B, 8, V]
        ver_pos = self._ver_positions[:max_ver][None, None, :]  # [1, 1, V]
        max_allowed_run = torch_mod.minimum(
            flat_e - flat_win_starts, lengths[:, None] - flat_e
        ).clamp(min=0)
        in_bounds = ver_pos < max_allowed_run[:, :, None]
        contiguous = torch_mod.cumprod((eq & in_bounds).to(torch_mod.int32), dim=-1)
        runs = contiguous.sum(dim=-1)  # [B, 8]

        hit_mask = valid_slot[:, None] & flat_valid & (runs >= int(min_match))
        packed_scores = torch_mod.where(
            hit_mask,
            (runs.to(torch_mod.int64) << 32) | (flat_e.to(torch_mod.int64) + int(lookahead)),
            torch_mod.full_like(runs, -1, dtype=torch_mod.int64),
        )
        best_scores = packed_scores.max(dim=1).values  # [B]

        target_view = sources[:bsz]
        min_chunk_idx = torch_mod.argmin(target_view, dim=1, keepdim=True)
        cur_min_vals = target_view.gather(1, min_chunk_idx)
        merged_vals = torch_mod.where(
            valid_slot[:, None],
            torch_mod.maximum(cur_min_vals, best_scores[:, None]),
            cur_min_vals,
        )
        target_view.scatter_(1, min_chunk_idx, merged_vals)


# Identity-keyed registry `id(hash_table) -> (weakref_or_none, _DualWindowGpuTable)`
# Never uses WeakKeyDictionary on multi-element torch.Tensor objects!
_TABLE_REGISTRY: dict[int, tuple[Any, _DualWindowGpuTable]] = {}


def _register_gpu_table(hash_table: Any, gpu_tbl: _DualWindowGpuTable) -> None:
    obj_id = id(hash_table)
    try:
        ref = weakref.ref(
            hash_table,
            lambda _dead, k=obj_id: _TABLE_REGISTRY.pop(k, None),
        )
    except TypeError:
        ref = None
    _TABLE_REGISTRY[obj_id] = (ref, gpu_tbl)


def _lookup_gpu_table(hash_table: Any) -> _DualWindowGpuTable | None:
    entry = _TABLE_REGISTRY.get(id(hash_table))
    if entry is None:
        return None
    ref, gpu_tbl = entry
    if ref is not None and ref() is not hash_table:
        return None
    return gpu_tbl


def _is_stream_capturing() -> bool:
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return False
    try:
        return bool(
            torch_mod.cuda.is_available() and torch_mod.cuda.is_current_stream_capturing()
        )
    except Exception:
        return False


def _confirmed_slot_history_len_host(req_states: Any, slot: int) -> int:
    """Return confirmed committed token count in ``history[slot]`` using host buffers only (0 GPU sync)."""
    if req_states is None:
        return 0
    total_len_buf = getattr(req_states, "total_len", None)
    for attr in ("np", "cpu"):
        arr = getattr(total_len_buf, attr, None)
        if arr is not None:
            try:
                val = int(arr[slot])
                if val > 0:
                    return val
            except Exception:
                pass
    computed_np = getattr(req_states, "num_computed_tokens_np", None)
    if computed_np is not None:
        try:
            return max(0, int(computed_np[slot]))
        except Exception:
            pass
    return 0


def _eligible_slots_for_eager_head_index(
    drafter: Any,
    gpu_tbl: _DualWindowGpuTable,
    cfg: DualWindowCopyConfig,
) -> list[int]:
    """Return active slots whose ``[0 .. head_window_tokens)`` history is confirmed populated & >32K.

    Always intersects with the live ``req_id_to_index`` active set (returning ``[]`` when empty)
    so stale candidate slots or partially prefilled (<16K) slots are NEVER indexed!
    """
    req_states = getattr(drafter, "req_states", None)
    active_map = getattr(req_states, "req_id_to_index", None)
    if not isinstance(active_map, dict) or not active_map:
        return []
    active_set = {int(s) for s in active_map.values()}
    if not active_set:
        return []

    need_slots_fn = getattr(drafter, "_slots_needing_index", None)
    cand_from_drafter = need_slots_fn() if callable(need_slots_fn) else None
    if cand_from_drafter is not None:
        candidate_set = {int(s) for s in cand_from_drafter} & active_set
    else:
        candidate_set = active_set

    ready: list[int] = []
    for slot in sorted(candidate_set):
        if not (0 <= slot < gpu_tbl.max_reqs):
            continue
        if gpu_tbl.is_slot_indexed_for_current_gen(slot):
            continue
        confirmed_len = _confirmed_slot_history_len_host(req_states, slot)
        if confirmed_len >= cfg.head_window_tokens and confirmed_len > cfg.dense_scan_limit:
            ready.append(slot)
    return ready


def install_copy_drafter_dual_window_hook(
    copy_drafter_cls: Any | None = None,
    tilelang_copy_mod: Any | None = None,
    *,
    config: DualWindowCopyConfig | None = None,
) -> bool:
    """Idempotently attach the generation-safe 2-stride head / 524K index to ``CopyDrafter``."""
    global _HOOK_INSTALLED, _INSTALLED_524K

    cfg = config or DualWindowCopyConfig.from_env()
    if not cfg.enabled:
        record_hook_status(
            HOOK_NAME,
            "idle",
            reason="SPARK_COPY_DRAFTER_DUAL_WINDOW=0 and SPARK_V070_COPY_524K=0 (opt-in disabled)",
        )
        return False

    is_default = copy_drafter_cls is None and tilelang_copy_mod is None
    if is_default and _HOOK_INSTALLED and (_INSTALLED_524K or not cfg.enable_524k):
        return True

    if copy_drafter_cls is None:
        for mod_path in (
            "spark_ds41.sampling.copy_drafts",
            "spark_ds41.spec_decode.copy_drafts",
        ):
            try:
                mod = __import__(mod_path, fromlist=["CopyDrafter"])
                cls = getattr(mod, "CopyDrafter", None)
                if cls is not None:
                    copy_drafter_cls = cls
                    break
            except (ImportError, AttributeError, RuntimeError, OSError):
                continue

    if tilelang_copy_mod is None:
        for mod_path in (
            "spark_ds41.sampling.tilelang_copy",
            "spark_ds41.spec_decode.tilelang_copy",
        ):
            try:
                mod = __import__(mod_path, fromlist=["copy_match"])
                if hasattr(mod, "copy_match"):
                    tilelang_copy_mod = mod
                    break
            except (ImportError, AttributeError, RuntimeError, OSError):
                continue

    if copy_drafter_cls is None and tilelang_copy_mod is None:
        record_hook_status(
            HOOK_NAME,
            "off",
            reason="spark_ds41 CopyDrafter / tilelang_copy not importable",
            fix="Run inside spark-ds41f GPU worker container",
        )
        return False

    patched_any = False

    if copy_drafter_cls is not None:
        setattr(copy_drafter_cls, _ACTIVE_CFG_ATTR, cfg)
        if getattr(copy_drafter_cls, _PATCHED_DRAFTER_ATTR, False):
            patched_any = True
        else:
            orig_init = getattr(copy_drafter_cls, "__init__", None)
            orig_apply_staged = getattr(copy_drafter_cls, "apply_staged_writes", None)
            orig_prepare = getattr(copy_drafter_cls, "_prepare", None)

            if callable(orig_init):

                def _wrapped_init(self: Any, *args: Any, **kwargs: Any) -> None:
                    orig_init(self, *args, **kwargs)
                    active_cfg = getattr(copy_drafter_cls, _ACTIVE_CFG_ATTR, cfg)
                    if hasattr(self, "hash_table") and _get_torch() is not None:
                        max_reqs = int(self.hash_table.shape[0])
                        gpu_tbl = _DualWindowGpuTable(
                            max_reqs=max_reqs,
                            device=self.hash_table.device,
                            config=active_cfg,
                        )
                        setattr(self, "_dual_window_head_gpu", gpu_tbl)
                        _register_gpu_table(self.hash_table, gpu_tbl)
                    else:
                        max_reqs = int(
                            getattr(getattr(self, "req_states", None), "max_num_reqs", 10)
                            or 10
                        )
                        setattr(
                            self,
                            "_dual_window_head_py",
                            DualWindowHeadIndex(max_reqs=max_reqs, config=active_cfg),
                        )

                setattr(copy_drafter_cls, "__init__", _wrapped_init)
                patched_any = True

            if callable(orig_apply_staged):

                def _wrapped_apply_staged_writes(self: Any, *args: Any, **kwargs: Any) -> Any:
                    pending_rows = list(getattr(self, "_new_rows", ()))
                    res = orig_apply_staged(self, *args, **kwargs)
                    if pending_rows:
                        gpu_tbl = getattr(self, "_dual_window_head_gpu", None)
                        if gpu_tbl is not None:
                            gpu_tbl.on_slots_reset(pending_rows)
                        py_tbl = getattr(self, "_dual_window_head_py", None)
                        if py_tbl is not None:
                            for r in pending_rows:
                                py_tbl.reset_slot(int(r))
                    return res

                setattr(copy_drafter_cls, "apply_staged_writes", _wrapped_apply_staged_writes)
                patched_any = True

            if callable(orig_prepare):

                def _wrapped_prepare(
                    self: Any,
                    idx_mapping: Any,
                    match_idx_mapping: Any,
                    num_sampled: Any,
                    verified: Any,
                    dead_row_cut: Any,
                ) -> Any:
                    gpu_tbl = getattr(self, "_dual_window_head_gpu", None)
                    if (
                        gpu_tbl is not None
                        and not gpu_tbl.config.enable_524k
                        and not _is_stream_capturing()
                    ):
                        ready_slots = _eligible_slots_for_eager_head_index(
                            self, gpu_tbl, gpu_tbl.config
                        )
                        if ready_slots:
                            gpu_tbl.maybe_index_slots_eager(
                                ready_slots,
                                self.req_states.all_token_ids.gpu,
                                int(self.lookahead),
                            )
                    return orig_prepare(
                        self,
                        idx_mapping,
                        match_idx_mapping,
                        num_sampled,
                        verified,
                        dead_row_cut,
                    )

                setattr(copy_drafter_cls, "_prepare", _wrapped_prepare)
                patched_any = True

            setattr(copy_drafter_cls, _PATCHED_DRAFTER_ATTR, True)

    if tilelang_copy_mod is not None:
        orig_copy_match = getattr(tilelang_copy_mod, "copy_match", None)
        if callable(orig_copy_match):
            if getattr(orig_copy_match, _PATCHED_MATCH_ATTR, False):
                patched_any = True
            else:

                def _wrapped_copy_match(
                    idx_mapping: Any,
                    history: Any,
                    total_len: Any,
                    sources: Any,
                    min_match: int,
                    lookahead: int = 31,
                    indexed_upto: Any = None,
                    hash_table: Any = None,
                ) -> Any:
                    res = orig_copy_match(
                        idx_mapping,
                        history,
                        total_len,
                        sources,
                        min_match,
                        lookahead,
                        indexed_upto=indexed_upto,
                        hash_table=hash_table,
                    )
                    if hash_table is not None:
                        gpu_tbl = _lookup_gpu_table(hash_table)
                        if gpu_tbl is not None:
                            _STATS.match_probes += 1
                            tl_idx_524k = getattr(
                                tilelang_copy_mod, "copy_index_524k", None
                            )
                            tl_prb_524k = getattr(
                                tilelang_copy_mod, "copy_probe_524k", None
                            )
                            if (
                                gpu_tbl.config.enable_524k
                                and callable(tl_idx_524k)
                                and callable(tl_prb_524k)
                                and bool(getattr(history, "is_cuda", False))
                            ):
                                gpu_tbl.host_slot_dirty = [True] * gpu_tbl.max_reqs
                                tl_idx_524k(
                                    idx_mapping,
                                    history,
                                    total_len,
                                    gpu_tbl.state_524k_gpu,
                                    gpu_tbl.slot_gen_gpu,
                                    gpu_tbl.table_2d,
                                    head_window=gpu_tbl.config.head_window_tokens,
                                    lookahead=int(lookahead),
                                )
                                tl_prb_524k(
                                    idx_mapping,
                                    history,
                                    total_len,
                                    gpu_tbl.state_524k_gpu,
                                    gpu_tbl.slot_gen_gpu,
                                    gpu_tbl.table_2d,
                                    sources,
                                    int(min_match),
                                    int(lookahead),
                                    head_window=gpu_tbl.config.head_window_tokens,
                                    max_verify_len=gpu_tbl.config.max_verify_len,
                                )
                            else:
                                gpu_tbl.probe_and_merge_gpu(
                                    idx_mapping,
                                    history,
                                    total_len,
                                    sources,
                                    int(min_match),
                                    int(lookahead),
                                )
                    return res

                setattr(_wrapped_copy_match, _PATCHED_MATCH_ATTR, True)
                setattr(_wrapped_copy_match, "_orig_fn", orig_copy_match)
                setattr(tilelang_copy_mod, "copy_match", _wrapped_copy_match)
                patched_any = True

    if not patched_any:
        record_hook_status(
            HOOK_NAME,
            "off",
            reason="Target CopyDrafter / copy_match methods not found",
            fix="Verify spark_ds41 sampling.copy_drafts is installed",
        )
        return False

    if is_default:
        _HOOK_INSTALLED = True
        _INSTALLED_524K = bool(cfg.enable_524k)

    record_hook_status(
        HOOK_NAME,
        "on",
        detail={
            "mode": "524k_18bit_stride2" if cfg.enable_524k else "head_16k_14bit_stride2",
            "enable_524k": cfg.enable_524k,
            "pos_bits": cfg.pos_bits,
            "max_anchor": cfg.max_anchor,
            "max_gen": cfg.max_gen,
            "head_window_tokens": cfg.head_window_tokens,
            "head_stride": HEAD_STRIDE,
            "head_gram": HEAD_GRAM,
            "per_slot_kib": (HEAD_TABLE_FLAT_ENTRIES * 4) // 1024,
        },
    )
    logger.info(
        "Installed copy_drafter_dual_window_hook (mode=%s, %d-bit pos <= %d, max_gen=%d, 512 KiB/slot)",
        "524k_18bit" if cfg.enable_524k else "16k_14bit",
        cfg.pos_bits,
        cfg.max_anchor,
        cfg.max_gen,
    )
    return True
