# SPDX-License-Identifier: Apache-2.0
"""Configuration and sidecar contract utilities for Spark DS4.1 TrellisMX hybrid MoE.

Supports all three repository serving profiles on 2x DGX Spark (GB10, sm_121a):
- Hybrid 3.14 bpw (default): NATIVE_MXFP4_LAYERS="0,1,20,39" -> 36 layers TrellisMX P8 K=3 + 4 layers Native MXFP4 TileLang
- Uniform 3.04 bpw (max-KV): NATIVE_MXFP4_LAYERS="" -> 40 layers TrellisMX P8 K=3
- Native 4.25 bpw (archival): NATIVE_MXFP4_LAYERS="all" (or SPARK_TRELLISMX_DIR unset) -> 40 layers Native MXFP4 TileLang

Draft / MTP layers (layer_idx >= 40, or prefix containing 'dspark'/'mtp') use
``SPARK_TRELLISMX_MTP=auto`` by default: they load TrellisMX P8 K=3 sidecars
(``mtp_{00..02}_rank{0,1}.safetensors``, reclaiming ~0.94 GiB/node with lossless
speculative verification) when present, and otherwise fall back cleanly to Native
MXFP4 TileLang.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any, Mapping

# DeepSeek-V4.1-Flash-1214 backbone & DSpark MTP geometry (TP=2 per Spark)
DS41_NUM_BACKBONE_LAYERS = 40
DS41_NUM_MTP_LAYERS = 3
DS41_NUM_EXPERTS = 384
DS41_MTP_NUM_EXPERTS = 128
DS41_HIDDEN_SIZE = 5120
DS41_GLOBAL_INTERMEDIATE = 2304
DS41_TOPK = 6
DS41_MTP_TOPK = 3
DS41_SWIGLU_LIMIT = 10.0
DEFAULT_NATIVE_MXFP4_LAYERS = frozenset({0, 1, 20, 39})

# Exact b12x P8 full-coupled sidecar schema constants (local-inference-lab/flashinfer main @ 9c1dd0ac88f2)
P8_COUPLED_SCHEMA_TEMPLATE = "glm53-p8-coupled-h512-h128-tp{world_size}-rank.v1"
P8_PER_EXPERT_SCHEMA_V2 = "trellismx-p8-coupled-per-expert-rank.v2"
DEFAULT_ENCODER_TRANSFORM_SHA256 = hashlib.sha256(
    b"normalized-h512-outer-h128-inner-sign-draw0-v1:coupled-h512-h128-suh-svh-v1"
).hexdigest()

P8_REQUIRED_UNIFORM_TENSORS = (
    "w13_trellis",
    "w2_trellis",
    "w13_scale_ue8m0",
    "w2_scale_ue8m0",
    "intermediate_scales_fp16",
    "coupled_sign_draw_u8",
    "gate_up_suh_fp16",
    "down_svh_fp16",
)

_LAYER_INDEX_RE = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")
_MTP_INDEX_RE = re.compile(r"(?:^|\.)mtp\.(\d+)(?:\.|$)")
_MANIFEST_CACHE: dict[Path, tuple[int, int, dict[str, Any]]] = {}


def _load_manifest_cached(manifest_path: Path) -> dict[str, Any] | None:
    """Read and cache ``manifest.json`` keyed by ``(mtime_ns, size)`` to avoid
    re-parsing JSON thousands of times during DirectModelLoader weight filtering.
    """
    try:
        st = manifest_path.stat()
    except OSError:
        _MANIFEST_CACHE.pop(manifest_path, None)
        return None
    cached = _MANIFEST_CACHE.get(manifest_path)
    if cached is not None and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
        return cached[2]
    try:
        parsed = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(parsed, dict):
        return None
    _MANIFEST_CACHE[manifest_path] = (st.st_mtime_ns, st.st_size, parsed)
    return parsed


def parse_native_mxfp4_layers(
    raw: str | None,
    *,
    num_backbone_layers: int = DS41_NUM_BACKBONE_LAYERS,
) -> tuple[frozenset[int], bool]:
    """Parse ``NATIVE_MXFP4_LAYERS`` into ``(native_layer_indices, all_native)``.

    - ``None`` (unset): default Hybrid 3.14 bpw ``{0, 1, 20, 39}``
    - ``""`` or ``"none"``: Uniform 3.04 bpw (empty native set)
    - ``"all"`` / ``"*"``: Native 4.25 bpw (every layer native MXFP4)
    - Comma-separated integers (e.g. ``"0,1,20,39"`` or ranges ``"0-1,20,39"``): explicit set
    """
    if raw is None:
        return DEFAULT_NATIVE_MXFP4_LAYERS, False
    cleaned = raw.strip().lower()
    if not cleaned or cleaned in ("none", "empty"):
        return frozenset(), False
    if cleaned in ("all", "*"):
        return frozenset(range(num_backbone_layers)), True

    parsed: set[int] = set()
    for part in cleaned.split(","):
        token = part.strip()
        if not token:
            continue
        if "-" in token:
            lo_s, hi_s = token.split("-", 1)
            lo, hi = int(lo_s.strip()), int(hi_s.strip())
            if lo < 0 or hi < lo:
                raise ValueError(f"Invalid layer range in NATIVE_MXFP4_LAYERS: {token!r}")
            parsed.update(range(lo, hi + 1))
        else:
            idx = int(token)
            if idx < 0:
                raise ValueError(f"Negative layer index in NATIVE_MXFP4_LAYERS: {idx}")
            parsed.add(idx)
    return frozenset(parsed), len(parsed) >= num_backbone_layers and all(
        i in parsed for i in range(num_backbone_layers)
    )


def extract_layer_index_from_prefix(prefix: str) -> int | None:
    """Extract integer decoder layer index from a vLLM module prefix."""
    if not prefix:
        return None
    match = _LAYER_INDEX_RE.search(prefix)
    if match is None:
        return None
    return int(match.group(1))


def extract_mtp_index_from_prefix(
    prefix: str, *, num_backbone_layers: int = DS41_NUM_BACKBONE_LAYERS
) -> int | None:
    """Extract 0-based DSpark/MTP stage index (0, 1, 2) from a module or weight prefix.

    Handles both checkpoint-style ``mtp.{i}.*`` prefixes and ``spark_ds41``
    ``dspark.py`` runtime prefixes ``layers.{num_backbone_layers + i}.*`` (40, 41, 42).
    """
    if not prefix:
        return None
    mtp_match = _MTP_INDEX_RE.search(prefix)
    if mtp_match is not None:
        return int(mtp_match.group(1))
    layer_idx = extract_layer_index_from_prefix(prefix)
    if layer_idx is not None and layer_idx >= num_backbone_layers:
        return layer_idx - num_backbone_layers
    return None


def is_draft_or_mtp_prefix(
    prefix: str, *, num_backbone_layers: int = DS41_NUM_BACKBONE_LAYERS
) -> bool:
    """Return True if ``prefix`` belongs to DSpark / MTP draft layers."""
    lowered = (prefix or "").lower()
    if "dspark" in lowered or "mtp" in lowered or "draft" in lowered:
        return True
    idx = extract_layer_index_from_prefix(prefix)
    return idx is not None and idx >= num_backbone_layers


@dataclass(frozen=True)
class TrellisMXHybridConfig:
    """Resolved runtime configuration for hybrid TrellisMX P8 + Native MXFP4 MoE.

    GB10 (sm_121a, 48 SMs, 24 MiB L2, E=384, topk=6) defaults reflect our
    empirical static + microbench tuning:
    - ``compact_storage=True``: eliminates duplicate logical UE8M0 planes (~2.4 GiB/node).
    - ``csf_inline_scales="auto"``: enables inline CSF scale decode automatically when
      the sidecar carries ``w13_scale_csf_base`` (saves ~4-5 GiB/node + scale BW with
      0.0000% CSF exceptions), falling back to ``False`` on dense UE8M0 sidecars.
    - ``grouped_tile_m=32``: avoids GLM-5.3's M>256 switch to tile_m=64 (at E=384,
      topk=6, M=256..768 has only 4-12 routes/expert, so tile_m=64 pads 80-93% rows).
    - ``prefill_chunk_tokens=512``: bounds intermediate carriers inside GB10's 24 MiB L2.
    - ``rp2_direct_max_tokens=16`` & ``mac_override=None`` (overrideable via env to 32 / 48).
    """

    sidecar_dir: Path | None = None
    native_layers: frozenset[int] = field(default_factory=lambda: DEFAULT_NATIVE_MXFP4_LAYERS)
    all_native: bool = False
    bits: int = 3
    max_tokens: int = 512
    allow_missing_fallback: bool = False
    compact_storage: bool = True
    csf_inline_scales: str = "auto"  # "auto" | "true" | "false"
    grouped_tile_m: int = 32  # 0 (upstream policy), 32 (GB10 DS4.1 default), or 64
    prefill_chunk_tokens: int = 0
    rp2_direct_max_tokens: int = 16
    mac_override: int | None = None
    expected_transform_sha256: str | None = None
    mtp_mode: str = "auto"  # "auto" (use mtp_* sidecars if present) | "on" | "off"
    num_backbone_layers: int = DS41_NUM_BACKBONE_LAYERS

    @property
    def enabled(self) -> bool:
        """True when a TrellisMX sidecar directory is configured and not all-native."""
        return (
            not self.all_native
            and self.sidecar_dir is not None
            and str(self.sidecar_dir).strip() != ""
        )

    @classmethod
    def from_env(
        cls, environ: Mapping[str, str] | None = None
    ) -> "TrellisMXHybridConfig":
        env = os.environ if environ is None else environ
        raw_dir = (
            env.get("SPARK_TRELLISMX_DIR")
            or env.get("VLLM_DS41_TRELLISMX_DIR")
            or ""
        ).strip()
        sidecar_dir = Path(raw_dir) if raw_dir else None

        raw_native = env.get("NATIVE_MXFP4_LAYERS")
        native_layers, all_native = parse_native_mxfp4_layers(raw_native)

        bits = int(env.get("SPARK_TRELLISMX_BITS", "3"))
        if bits not in (2, 3, 4, 5):
            raise ValueError(f"SPARK_TRELLISMX_BITS must be in (2, 3, 4, 5), got {bits}")

        max_tokens = int(
            env.get("SPARK_TRELLISMX_MAX_TOKENS")
            or env.get("MAX_CUDAGRAPH_CAPTURE_SIZE")
            or "512"
        )
        if max_tokens <= 0:
            raise ValueError(f"SPARK_TRELLISMX_MAX_TOKENS must be positive, got {max_tokens}")

        allow_fallback = env.get("SPARK_TRELLISMX_ALLOW_FALLBACK", "0").strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        )
        compact = env.get("SPARK_TRELLISMX_COMPACT_STORAGE", "1").strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        )
        raw_csf = env.get("SPARK_TRELLISMX_CSF_INLINE_SCALES", "auto").strip().lower()
        if raw_csf in ("1", "true", "yes", "on"):
            csf_inline = "true"
        elif raw_csf in ("0", "false", "no", "off"):
            csf_inline = "false"
        elif raw_csf == "auto":
            csf_inline = "auto"
        else:
            raise ValueError(
                f"SPARK_TRELLISMX_CSF_INLINE_SCALES must be auto|0|1, got {raw_csf!r}"
            )

        grouped_tile_m = int(env.get("SPARK_TRELLISMX_GROUPED_TILE_M", "32"))
        if grouped_tile_m not in (0, 32, 64):
            raise ValueError(
                f"SPARK_TRELLISMX_GROUPED_TILE_M must be 0, 32, or 64, got {grouped_tile_m}"
            )

        prefill_chunk = int(env.get("SPARK_TRELLISMX_PREFILL_CHUNK", "0"))
        if prefill_chunk < 0 or (prefill_chunk and prefill_chunk % 64 != 0):
            raise ValueError(
                f"SPARK_TRELLISMX_PREFILL_CHUNK must be 0 or multiple of 64, got {prefill_chunk}"
            )

        rp2_max = int(env.get("SPARK_TRELLISMX_RP2_DIRECT_MAX_TOKENS", "16"))
        if not (0 <= rp2_max <= 192):
            raise ValueError(
                f"SPARK_TRELLISMX_RP2_DIRECT_MAX_TOKENS must be in 0..192, got {rp2_max}"
            )

        raw_mac = env.get("SPARK_TRELLISMX_MAC_OVERRIDE", "").strip()
        mac_override: int | None = None
        if raw_mac and raw_mac.lower() not in ("none", "auto", "0"):
            mac_override = int(raw_mac)
            if mac_override <= 0:
                raise ValueError(
                    f"SPARK_TRELLISMX_MAC_OVERRIDE must be positive, got {mac_override}"
                )

        raw_xform = env.get("SPARK_TRELLISMX_TRANSFORM_SHA256", "").strip().lower()
        expected_xform = raw_xform if len(raw_xform) == 64 else None

        raw_mtp = env.get("SPARK_TRELLISMX_MTP", "auto").strip().lower()
        if raw_mtp in ("1", "true", "yes", "on"):
            mtp_mode = "on"
        elif raw_mtp in ("0", "false", "no", "off"):
            mtp_mode = "off"
        elif raw_mtp == "auto":
            mtp_mode = "auto"
        else:
            raise ValueError(
                f"SPARK_TRELLISMX_MTP must be auto|on|off (or 0|1), got {raw_mtp!r}"
            )

        return cls(
            sidecar_dir=sidecar_dir,
            native_layers=native_layers,
            all_native=all_native,
            bits=bits,
            max_tokens=max_tokens,
            allow_missing_fallback=allow_fallback,
            compact_storage=compact,
            csf_inline_scales=csf_inline,
            grouped_tile_m=grouped_tile_m,
            prefill_chunk_tokens=prefill_chunk,
            rp2_direct_max_tokens=rp2_max,
            mac_override=mac_override,
            expected_transform_sha256=expected_xform,
            mtp_mode=mtp_mode,
        )

    def resolve_sidecar_path(
        self, layer_idx: int, tp_rank: int, world_size: int = 2
    ) -> Path | None:
        """Locate the safetensors sidecar for ``(layer_idx, tp_rank)`` if present.

        Lookup order:
        1. ``manifest.json`` explicit per-layer/per-rank path mapping (if present)
        2. ``layer_{layer_idx:02d}_rank{tp_rank}.safetensors`` (primary repo convention)
        3. ``layer_{layer_idx:02d}_tp{world_size}_rank{tp_rank}.safetensors``
        4. ``layer_{layer_idx}_rank{tp_rank}.safetensors``
        5. ``rank{tp_rank}/layer_{layer_idx:02d}.safetensors``
        """
        if self.sidecar_dir is None:
            return None
        root = self.sidecar_dir
        manifest_path = root / "manifest.json"
        manifest = _load_manifest_cached(manifest_path)
        if manifest is not None:
            layers_map = manifest.get("layers") or manifest.get("sidecars") or {}
            entry = layers_map.get(str(layer_idx)) or layers_map.get(f"{layer_idx:02d}")
            if isinstance(entry, dict):
                rel = (
                    entry.get(f"rank{tp_rank}")
                    or entry.get(str(tp_rank))
                    or (entry.get("ranks") or {}).get(str(tp_rank))
                )
                if not isinstance(rel, str):
                    files_entry = entry.get("files")
                    rank_suffix = f"_rank{tp_rank}.safetensors"
                    if isinstance(files_entry, Mapping):
                        for fname in files_entry:
                            if isinstance(fname, str) and fname.endswith(rank_suffix):
                                rel = fname
                                break
                    elif isinstance(files_entry, list):
                        for fname in files_entry:
                            if isinstance(fname, str) and fname.endswith(rank_suffix):
                                rel = fname
                                break
                if isinstance(rel, str):
                    candidate = (root / rel) if not Path(rel).is_absolute() else Path(rel)
                    if candidate.is_file():
                        return candidate

        candidates = (
            root / f"layer_{layer_idx:02d}_rank{tp_rank}.safetensors",
            root / f"layer_{layer_idx:02d}_tp{world_size}_rank{tp_rank}.safetensors",
            root / f"layer_{layer_idx}_rank{tp_rank}.safetensors",
            root / f"rank{tp_rank}" / f"layer_{layer_idx:02d}.safetensors",
        )
        for cand in candidates:
            if cand.is_file():
                return cand
        return None

    def resolve_mtp_sidecar_path(
        self, mtp_idx: int, tp_rank: int, world_size: int = 2
    ) -> Path | None:
        """Locate the TrellisMX P8 safetensors sidecar for DSpark ``mtp.{mtp_idx}``.

        Lookup order (strictly explicit ``mtp_*`` names so backbone ``layer_*``
        files never accidentally alias draft layers):
        1. ``manifest.json["mtp"]`` explicit per-stage/per-rank path mapping
        2. ``mtp_{mtp_idx:02d}_rank{tp_rank}.safetensors`` (primary repo convention)
        3. ``mtp_{mtp_idx:02d}_tp{world_size}_rank{tp_rank}.safetensors``
        4. ``mtp_{mtp_idx}_rank{tp_rank}.safetensors``
        5. ``rank{tp_rank}/mtp_{mtp_idx:02d}.safetensors``
        """
        if self.sidecar_dir is None or mtp_idx < 0:
            return None
        root = self.sidecar_dir
        manifest_path = root / "manifest.json"
        manifest = _load_manifest_cached(manifest_path)
        if manifest is not None:
            mtp_map = manifest.get("mtp") or {}
            entry = (
                mtp_map.get(str(mtp_idx))
                or mtp_map.get(f"{mtp_idx:02d}")
                or mtp_map.get(str(self.num_backbone_layers + mtp_idx))
            )
            if isinstance(entry, dict):
                rel = (
                    entry.get(f"rank{tp_rank}")
                    or entry.get(str(tp_rank))
                    or (entry.get("ranks") or {}).get(str(tp_rank))
                )
                if not isinstance(rel, str):
                    files_entry = entry.get("files")
                    rank_suffix = f"_rank{tp_rank}.safetensors"
                    if isinstance(files_entry, Mapping):
                        for fname in files_entry:
                            if isinstance(fname, str) and fname.endswith(rank_suffix):
                                rel = fname
                                break
                    elif isinstance(files_entry, list):
                        for fname in files_entry:
                            if isinstance(fname, str) and fname.endswith(rank_suffix):
                                rel = fname
                                break
                if isinstance(rel, str):
                    candidate = (root / rel) if not Path(rel).is_absolute() else Path(rel)
                    if candidate.is_file():
                        return candidate

        candidates = (
            root / f"mtp_{mtp_idx:02d}_rank{tp_rank}.safetensors",
            root / f"mtp_{mtp_idx:02d}_tp{world_size}_rank{tp_rank}.safetensors",
            root / f"mtp_{mtp_idx}_rank{tp_rank}.safetensors",
            root / f"rank{tp_rank}" / f"mtp_{mtp_idx:02d}.safetensors",
        )
        for cand in candidates:
            if cand.is_file():
                return cand
        return None

    def should_use_trellismx(
        self,
        prefix: str,
        *,
        tp_rank: int = 0,
        world_size: int = 2,
        check_files: bool = True,
    ) -> tuple[bool, Path | None]:
        """Decide whether a ``RoutedExperts`` layer at ``prefix`` uses TrellisMX P8.

        Returns ``(use_trellismx, sidecar_path)``. Raises ``FileNotFoundError``
        when TrellisMX is enabled for a layer whose sidecar file is missing and
        ``allow_missing_fallback`` is False (fail-closed prevents silent OOM).

        For DSpark / MTP draft layers (``layers.40..42`` or ``mtp.0..2``):
        - ``mtp_mode="auto"`` (default): uses ``mtp_{i:02d}_rank{r}.safetensors``
          automatically when present, otherwise falls back cleanly to Native MXFP4.
        - ``mtp_mode="on"``: requires ``mtp_{i:02d}_rank{r}.safetensors`` (fail-closed).
        - ``mtp_mode="off"``: always keeps draft layers on Native MXFP4.
        """
        if not self.enabled:
            return False, None
        if is_draft_or_mtp_prefix(prefix, num_backbone_layers=self.num_backbone_layers):
            if self.mtp_mode == "off":
                return False, None
            mtp_idx = extract_mtp_index_from_prefix(
                prefix, num_backbone_layers=self.num_backbone_layers
            )
            if mtp_idx is None:
                return False, None
            if not check_files:
                return (self.mtp_mode == "on"), None
            mtp_path = self.resolve_mtp_sidecar_path(
                mtp_idx, tp_rank=tp_rank, world_size=world_size
            )
            if mtp_path is not None:
                return True, mtp_path
            if self.mtp_mode == "on" and not self.allow_missing_fallback:
                raise FileNotFoundError(
                    f"TrellisMX P8 MTP sidecar missing for mtp.{mtp_idx} (prefix={prefix!r}, "
                    f"tp_rank={tp_rank}, world_size={world_size}) under {self.sidecar_dir}. "
                    f"Expected mtp_{mtp_idx:02d}_rank{tp_rank}.safetensors "
                    f"(or set SPARK_TRELLISMX_MTP=auto|off)."
                )
            return False, None
        layer_idx = extract_layer_index_from_prefix(prefix)
        if layer_idx is None:
            return False, None
        if layer_idx in self.native_layers:
            return False, None
        if not check_files:
            return True, None

        path = self.resolve_sidecar_path(layer_idx, tp_rank=tp_rank, world_size=world_size)
        if path is not None:
            return True, path
        if self.allow_missing_fallback:
            return False, None
        raise FileNotFoundError(
            f"TrellisMX P8 sidecar missing for layer {layer_idx} (prefix={prefix!r}, "
            f"tp_rank={tp_rank}, world_size={world_size}) under {self.sidecar_dir}. "
            f"Expected layer_{layer_idx:02d}_rank{tp_rank}.safetensors "
            f"(or add {layer_idx} to NATIVE_MXFP4_LAYERS / set SPARK_TRELLISMX_ALLOW_FALLBACK=1)."
        )


def tensor_bytes_sha256(tensor: Any) -> str:
    """Compute SHA-256 of a CPU-contiguous tensor's physical bytes (matches b12x)."""
    raw = tensor.detach().cpu().contiguous().view(tensor.dtype).cpu()
    import torch

    byte_view = raw.view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(byte_view).hexdigest()


def expected_sidecar_tensor_specs(
    *,
    num_experts: int = DS41_NUM_EXPERTS,
    hidden_size: int = DS41_HIDDEN_SIZE,
    intermediate_size: int = DS41_GLOBAL_INTERMEDIATE // 2,
    bits: int = 3,
) -> dict[str, tuple[tuple[int, ...], str]]:
    """Return exact ``(shape, dtype_name)`` contract for uniform b12x P8 sidecars."""
    if hidden_size % 512 != 0:
        raise ValueError(f"P8 requires 512-aligned hidden_size; got {hidden_size}")
    if intermediate_size % 128 != 0:
        raise ValueError(f"P8 requires 128-aligned intermediate_size; got {intermediate_size}")
    hidden_tiles = hidden_size // 16
    inter_tiles = intermediate_size // 16
    return {
        "w13_trellis": ((2, num_experts, hidden_tiles, inter_tiles, 16 * bits), "int16"),
        "w2_trellis": ((num_experts, inter_tiles, hidden_tiles, 16 * bits), "int16"),
        "w13_scale_ue8m0": ((num_experts, 2 * intermediate_size, hidden_size // 32), "uint8"),
        "w2_scale_ue8m0": ((num_experts, hidden_size, intermediate_size // 32), "uint8"),
        "intermediate_scales_fp16": ((num_experts, 3 * intermediate_size), "float16"),
        "coupled_sign_draw_u8": ((num_experts,), "uint8"),
        "gate_up_suh_fp16": ((hidden_size,), "float16"),
        "down_svh_fp16": ((hidden_size,), "float16"),
    }


def build_p8_coupled_metadata(
    *,
    layer: int,
    rank: int,
    world_size: int,
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
    bits: int,
    gate_up_suh_sha256: str,
    intermediate_scales_sha256: str,
    down_svh_sha256: str,
    coupled_signs_sha256: str,
    model_name: str = "DeepSeek-V4.1-Flash-1214",
    source_design_sha256: str | None = None,
    encoder_transform_sha256: str | None = None,
) -> dict[str, str]:
    """Build complete fail-closed metadata matching ``b12x`` ``validate_coupled_component``."""
    local_atoms = intermediate_size // 32
    design_seed = (
        f"{model_name}:layer={layer}:E={num_experts}:H={hidden_size}:"
        f"I={intermediate_size * world_size}:bits={bits}:tp={world_size}"
    ).encode("utf-8")
    design_hash = source_design_sha256 or hashlib.sha256(design_seed).hexdigest()
    transform_hash = encoder_transform_sha256 or DEFAULT_ENCODER_TRANSFORM_SHA256
    return {
        "schema": P8_COUPLED_SCHEMA_TEMPLATE.format(world_size=world_size),
        "model_name": model_name,
        "layer": str(layer),
        "rank": str(rank),
        "world_size": str(world_size),
        "num_experts": str(num_experts),
        "hidden_size": str(hidden_size),
        "global_intermediate": str(intermediate_size * world_size),
        "local_intermediate_size": str(intermediate_size),
        "local_atom_begin": str(rank * local_atoms),
        "bits": str(bits),
        "alphabet": "e4m3",
        "scale": "ue8m0-k32",
        "law": "procedural-mcg-alpha2",
        "ldlq": "false",
        "component": "p8-coupled-h512-h128-sign-v1",
        "composition_target": "coupled-h512-h128-suh-svh-v1",
        "boundary": "coupled-h512-h128-suh-svh-v1",
        "cast_order": "luke-qsrt-coupled-reference-v1",
        "full_coupled": "true",
        "h512": "normalized-sylvester-512-v1",
        "h128": "normalized-sylvester-128-v1",
        "transform_id": "normalized-h512-outer-h128-inner-sign-draw0-v1",
        "fc1_interleave": "slot0-atom32-slot1-atom32-v1",
        "fc1_scale_plane_order": "up-gate",
        "fc1_trellis_slot_order": "gate-up",
        "sign_generator": "qsrt-coupled-signs-v1",
        "sign_draw": "0",
        "sign_pre_axis": "1",
        "sign_post_axis": "2",
        "activation": "silu-cap10",
        "tp_slice": "contiguous-atom32-v1",
        "gate_up_suh_shared": "true",
        "down_svh_shared": "true",
        "coupled_signs_shared": "true",
        "signed_scales": "true",
        "source_design_sha256": design_hash,
        "encoder_transform_sha256": transform_hash,
        "sha256_gate_up_suh_fp16": gate_up_suh_sha256,
        "sha256_intermediate_scales_fp16": intermediate_scales_sha256,
        "sha256_down_svh_fp16": down_svh_sha256,
        "sha256_coupled_signs_fp16": coupled_signs_sha256,
    }
