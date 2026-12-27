#!/usr/bin/env bash
# =============================================================================
#  start.sh — DeepSeek-V4.1-Flash-1214 on 2x DGX Spark (GB10 / SM121a · TP=2)
#             Dual-Profile: RAM-Resident Primary (Uniform 3.04 bpw + Resident
#                           5-Token DSpark / Hybrid 3.14 bpw) + Native 4.25 bpw
#
#  Single-entrypoint cluster lifecycle tool modeled after MiaAI-Lab's DGX Spark
#  recipes, built on `vLLM` + `spark-ds41f-1221` (TileLang v0.1.16 + 21 SM121
#  patches, AB_FFN overlapped SP prefill, layer-boundary prefill preemption,
#  display_carveout_weights) + `b12x TrellisMX P8` (CuTe DSL 4.8 SM121 FP8 Tensor
#  Cores) + `sparknet v0.9.4` (DirectMesh Zero-SM dual-rail 200GbE RoCEv2) + `-1214`
#  encoding patch.
#
#  Profiles (`PROFILE=` in .env or inline):
#    * ram-3.04bpw (DEFAULT — Primary, v0.5.0 + 43L Real-Hessian LDLQ):
#        Uniform 40L TrellisMX K=3 (procedural-npk E4M3, 96.15 GiB/rank, 0.0000003%
#        CSF exc) + 100% Native Dense/Attn/Indexer/Shared/Head (online MXFP8 lm_head
#        freeing 315 MiB/rank) + FULL 3L 5-token resident DSpark (mtp.0..2 LDLQ
#        saves +0.94 GiB/n, lossless verify, draft_quantization) + b12x P8 Gen-2 +
#        AB_FFN overlapped prefill + DirectMesh Zero-SM RoCE + Sparse CopyDrafter=31
#        + Persistent NVMe 500K KV (/v1/kv/prewarm) + Engram SLRU L1 cache.
#        Tuned for c <= 10 + 512K context (MAX_NUM_SEQS=10, M=8320, LPTT=8192,
#        KV_CACHE_GIB=1.20 = 741,566 RAM KV tok = 1.41x 524K + 64 GiB NVMe ring)
#        inside --memory 112g + host memguard. Low-latency preset: M=4224, LPTT=4096.
#    * ram-3.14bpw (Max-SQNR Hybrid RAM-Resident):
#        36L TrellisMX K=3 + 4L Native MXFP4 (L0,1,20,39) + 100% Native Dense/Attn
#        (+1.60 dB SQNR over 1017 EXL3 2.9 bpw). Defaults DSPARK_MODE=off to stay
#        under --memory 112g on 121 GiB GB10 (override DSPARK_MODE=adaptive with
#        off-node APIServer or 2L MTP).
#    * native-4.25bpw (Zero-Quantization Archival):
#        100% raw native OCP MXFP4 + DS41EPK2 Mode-2 2-bit E8M0 LUT (-6.01 GiB/n)
#        + io_uring O_DIRECT Two-Wave Split-MoE + PIECEWISE breakable graphs.
#
#  Multimodal Vision + PyAV Video (`ENABLE_VISION=1`, 524K context):
#    ENABLE_VISION=1 KV_CACHE_GIB=0.80 MAX_NUM_SEQS=10 MAX_NUM_BATCHED_TOKENS=4096 \
#      SPARK_ENGRAM_SLRU_BUDGET_MIB=64 MEMGUARD_MIN_AVAIL_MIB=768 ./start.sh serve
#
#  GB10 / SM121 HARD SAFETY INVARIANTS (enforced by doctor & CI):
#    * NEVER pass `--load-format dummy` (upcasts weights -> hard-freezes GB10)
#    * NEVER set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` on GB10
#    * NEVER enable TRT-LLM sparse decode on SM121 (silent token-0 `!` bug)
#    * NEVER set `VLLM_DS41_PACKED_BF16_LM_HEAD=1` with DSpark (CUDA illegal address)
#    * ALWAYS cap BOTH head & worker containers with `--memory 112g --memory-swap 112g`
#      AND run the built-in host `memguard` watchdog (polls `/proc/meminfo`
#      `MemAvailable` every 0.25s and SIGKILLs the container if < 1200 MiB — required
#      because GB10 CUDA `nvmap`/graph allocations bypass Docker's `--memory` cgroup!)
#    * ALWAYS pass `--security-opt seccomp=unconfined --ulimit memlock=-1
#      --cap-add IPC_LOCK` (plus `--device /dev/infiniband` when
#      `TRANSPORT_MODE=roce`) — required for io_uring Engram & DS41EPK2 O_DIRECT
#      + RoCE memlock
#    * Interconnect transport (`TRANSPORT_MODE=roce|tcp-ring`):
#      - `roce` (default): direct-attached 200GbE ConnectX-7 RoCEv2 (dual/single rail)
#      - `tcp-ring`: routed L3 200GbE TCP socket ring (NCCL_IB_DISABLE=1, NCCL_NET=Socket,
#        --disable-custom-all-reduce)
#    * ALWAYS keep `VLLM_USE_BREAKABLE_CUDAGRAPH=0` on RAM-resident profiles
#    * ALWAYS keep `TORCH_CUDA_ARCH_LIST=12.1a`, `FLASHINFER_CUDA_ARCH_LIST=12.1a`,
#      `NCCL_NVLS_ENABLE=0`, `NCCL_CUMEM_ENABLE=0`, `VLLM_CUDA_PREALLOC_POOL_MIB=0`,
#      `SPARK_DS41F_ENGRAM_PACKED_DIR=""`
#    * NEVER buffered-mmap read the 475 GiB checkpoint on GB10 (page-cache OOM)
#
#  Usage:
#    ./start.sh                 # default: serve (doctor -> clock lock -> TP=2 launch)
#    ./start.sh doctor          # strict GB10 / UMA / SSH / dual-rail CX7 / io_uring preflight
#    ./start.sh download        # multi-node 200GbE zero-disk ring download + SHA256 + sync
#    ./start.sh quantize [args] # 2-Spark TrellisMX K=3 quantizer (ram-3.14bpw / ram-3.04bpw)
#    ./start.sh pack            # pack DS41EPK2 4 KiB-aligned stores (native-4.25bpw archival)
#    ./start.sh serve           # preflight -> lock clocks -> worker-first TP=2 launch -> ready
#    ./start.sh stop            # stop & remove head + worker containers and log followers
#    ./start.sh status          # container, API, UMA, clock, and GPU status on both nodes
#    ./start.sh logs [head|worker] [N]
#    ./start.sh smoke           # greedy + reasoning + token-0 guard smoke test against API
#    ./start.sh bench [args...]     # run scripts/benchmark_1214.py (baseline + c<=10 + APC)
#    ./start.sh eval  [args...]     # run evals/eval_1214.py (determinism, NIAH, Gotcha #2/#3, DSML)
#    ./start.sh realworld [args...] # run scripts/eval_realworld_scenarios.py (4 core + --vision)
#    ./start.sh probe     [args...] # zero-GPU static pre-flight probe (hooks, .so libs, engine AST)
#    ./start.sh attach    [args...] # live hook status via GET /v1/spark/status or SPARK_ATTACH_DIR
#    ./start.sh breakdown [args...] # multi-rank Chrome trace decode-step & RoCE skew analyzer
#    ./start.sh tune      [args...] # business-workload ablation tuner (plan|run|report|auto)
#    ./start.sh router    [args...] # Layer 1 multi-pair prefix-affinity + bounded-load SSE router
#    ./start.sh autoshed  [args...] # hysteresis-gated queue-relief expert_budget autoshed daemon
#    ./start.sh seed-recall [args]  # seed hot repo/tool/qhash recall snapshots (scripts/seed_recall.py)
#    ./start.sh uma-tier    [args]  # evaluate independent dual-node GB10 UMA tier headroom (3916/4544/4800 MiB)
#    DRY_RUN=1 ./start.sh <cmd>     # validate config & print planned commands without touching hosts
#
#  Drop-in 1017 Gateway Compatibility (:8089 -> 127.0.0.1:8001):
#    Serves all 6 aliases via SERVED_MODEL_ALIASES by default on PORT=8001.
#    Instant rollback to 1017:
#      ./start.sh stop && systemctl --user start deepseek-1017.service deepseek-1017-gateway.service
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

# Record whether CUDA-graph capture knobs were explicitly supplied on the shell
# command line (before .env loads) so inline `MAX_CUDAGRAPH_CAPTURE_SIZE=128`
# cleanly supersedes a commented/uncommented sparse list in .env.
SHELL_MAX_CG_SET=0
[[ -n "${MAX_CUDAGRAPH_CAPTURE_SIZE+x}" && -n "${MAX_CUDAGRAPH_CAPTURE_SIZE}" ]] && SHELL_MAX_CG_SET=1
SHELL_CG_SIZES_SET=0
[[ -n "${CUDAGRAPH_CAPTURE_SIZES+x}" ]] && SHELL_CG_SIZES_SET=1
if [[ -z "${ADAPTIVE_VERIFICATION_ROW_COST:-}" && -n "${DSPARK_ADAPTIVE_ROW_COST:-}" ]]; then
  ADAPTIVE_VERIFICATION_ROW_COST="${DSPARK_ADAPTIVE_ROW_COST}"
fi

# ---- .env loader (shell env wins; .env fills unset keys) --------------------
if [[ -f "${SCRIPT_DIR}/.env" ]]; then
  while IFS='=' read -r key value || [[ -n "${key}" ]]; do
    key="${key%$'\r'}"
    value="${value%$'\r'}"
    key="${key#"${key%%[![:space:]]*}"}"
    key="${key%"${key##*[![:space:]]}"}"
    [[ -z "${key}" || "${key}" == \#* ]] && continue
    if [[ -z "${!key+x}" ]]; then
      value="${value//\$\{HOME\}/${HOME}}"
      value="${value//\$HOME/${HOME}}"
      export "${key}=${value}"
    fi
  done < "${SCRIPT_DIR}/.env"
fi

if [[ "${SHELL_MAX_CG_SET}" == "1" && "${SHELL_CG_SIZES_SET}" == "0" ]]; then
  CUDAGRAPH_CAPTURE_SIZES=""
fi

# ---- Defaults & Profile Resolution ------------------------------------------
DRY_RUN="${DRY_RUN:-0}"
PROFILE="${PROFILE:-ram-3.04bpw}"

# Resolve profile-dependent defaults (explicit env overrides win where legal)
NATIVE_MXFP4_LAYERS_SET=0
[[ -n "${NATIVE_MXFP4_LAYERS+x}" ]] && NATIVE_MXFP4_LAYERS_SET=1
KV_CACHE_GIB_SET=0
[[ -n "${KV_CACHE_GIB+x}" ]] && KV_CACHE_GIB_SET=1
MAX_CG_SET=0
[[ -n "${MAX_CUDAGRAPH_CAPTURE_SIZE+x}" && -n "${MAX_CUDAGRAPH_CAPTURE_SIZE}" ]] && MAX_CG_SET=1
CG_SIZES_SET=0
[[ -n "${CUDAGRAPH_CAPTURE_SIZES+x}" ]] && CG_SIZES_SET=1

case "${PROFILE}" in
  ram-3.04bpw)
    [[ "${NATIVE_MXFP4_LAYERS_SET}" == "0" ]] && NATIVE_MXFP4_LAYERS=""
    [[ "${KV_CACHE_GIB_SET}" == "0" ]] && KV_CACHE_GIB="1.20"
    DSPARK_MODE="${DSPARK_MODE:-adaptive}"
    QUANTIZE_INCLUDE_MTP="${QUANTIZE_INCLUDE_MTP:-1}"
    VLLM_DS41_EXPERT_SLOTS="${VLLM_DS41_EXPERT_SLOTS:-0}"
    VLLM_USE_BREAKABLE_CUDAGRAPH="${VLLM_USE_BREAKABLE_CUDAGRAPH:-0}"
    CUDAGRAPH_MODE="${CUDAGRAPH_MODE:-FULL_DECODE_ONLY}"
    GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.92}"
    MAX_NUM_SEQS="${MAX_NUM_SEQS:-10}"
    MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-8320}"
    SPARK_TRELLISMX_AB_FFN="${SPARK_TRELLISMX_AB_FFN:-1}"
    KV_NVME_ENABLE="${KV_NVME_ENABLE:-1}"
    ;;
  ram-3.14bpw)
    [[ "${NATIVE_MXFP4_LAYERS_SET}" == "0" ]] && NATIVE_MXFP4_LAYERS="0,1,20,39"
    [[ "${KV_CACHE_GIB_SET}" == "0" ]] && KV_CACHE_GIB="1.20"
    DSPARK_MODE="${DSPARK_MODE:-off}"
    QUANTIZE_INCLUDE_MTP="${QUANTIZE_INCLUDE_MTP:-0}"
    VLLM_DS41_EXPERT_SLOTS="${VLLM_DS41_EXPERT_SLOTS:-0}"
    VLLM_USE_BREAKABLE_CUDAGRAPH="${VLLM_USE_BREAKABLE_CUDAGRAPH:-0}"
    CUDAGRAPH_MODE="${CUDAGRAPH_MODE:-FULL_DECODE_ONLY}"
    GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.92}"
    MAX_NUM_SEQS="${MAX_NUM_SEQS:-10}"
    MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-8320}"
    SPARK_TRELLISMX_AB_FFN="${SPARK_TRELLISMX_AB_FFN:-1}"
    KV_NVME_ENABLE="${KV_NVME_ENABLE:-1}"
    ;;
  native-4.25bpw)
    [[ "${NATIVE_MXFP4_LAYERS_SET}" == "0" ]] && NATIVE_MXFP4_LAYERS="all"
    [[ "${KV_CACHE_GIB_SET}" == "0" ]] && KV_CACHE_GIB=""
    DSPARK_MODE="${DSPARK_MODE:-adaptive}"
    QUANTIZE_INCLUDE_MTP="${QUANTIZE_INCLUDE_MTP:-0}"
    VLLM_DS41_EXPERT_SLOTS="${VLLM_DS41_EXPERT_SLOTS:-1024}"
    VLLM_USE_BREAKABLE_CUDAGRAPH="${VLLM_USE_BREAKABLE_CUDAGRAPH:-1}"
    CUDAGRAPH_MODE="${CUDAGRAPH_MODE:-PIECEWISE}"
    GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.84}"
    MAX_NUM_SEQS="${MAX_NUM_SEQS:-64}"
    MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-4096}"
    SPARK_TRELLISMX_AB_FFN="${SPARK_TRELLISMX_AB_FFN:-0}"
    KV_NVME_ENABLE="${KV_NVME_ENABLE:-0}"
    ;;
  *)
    printf '[ERROR] PROFILE must be ram-3.04bpw | ram-3.14bpw | native-4.25bpw (got %s)\n' "${PROFILE}" >&2
    exit 1
    ;;
esac

# Interconnect transport: roce (direct 200GbE CX7 RoCEv2) | tcp-ring (routed L3 200GbE TCP)
TRANSPORT_MODE="${TRANSPORT_MODE:-roce}"
case "${TRANSPORT_MODE}" in
  roce|tcp-ring) ;;
  *)
    printf '[ERROR] TRANSPORT_MODE must be roce | tcp-ring (got %s)\n' "${TRANSPORT_MODE}" >&2
    exit 1
    ;;
esac

# Rail 0 (primary rendezvous + NCCL/Gloo/sparknet rail 0, or L3 TCP-Ring interface)
HEAD_CX7_IP="${HEAD_CX7_IP:-10.10.23.2}"
WORKER_CX7_IP="${WORKER_CX7_IP:-10.10.23.3}"
HEAD_CX7_IF="${HEAD_CX7_IF:-enp1s0f1np1}"
WORKER_CX7_IF="${WORKER_CX7_IF:-enp1s0f0np0}"
HEAD_CX7_IB="${HEAD_CX7_IB:-rocep1s0f1}"
WORKER_CX7_IB="${WORKER_CX7_IB:-rocep1s0f0}"

# Rail 1 (second twin 200GbE PCIe rail; ${VAR-default} preserves explicit empty "" override)
HEAD_CX7_IP_RAIL1="${HEAD_CX7_IP_RAIL1-10.10.24.2}"
WORKER_CX7_IP_RAIL1="${WORKER_CX7_IP_RAIL1-10.10.24.3}"
HEAD_CX7_IF_RAIL1="${HEAD_CX7_IF_RAIL1-enP2p1s0f1np1}"
WORKER_CX7_IF_RAIL1="${WORKER_CX7_IF_RAIL1-enP2p1s0f0np0}"
HEAD_CX7_IB_RAIL1="${HEAD_CX7_IB_RAIL1-roceP2p1s0f1}"
WORKER_CX7_IB_RAIL1="${WORKER_CX7_IB_RAIL1-roceP2p1s0f0}"

if [[ "${TRANSPORT_MODE}" == "tcp-ring" || -z "${HEAD_CX7_IP_RAIL1}" || -z "${WORKER_CX7_IP_RAIL1}" ]]; then
  HEAD_CX7_IP_RAIL1=""
  WORKER_CX7_IP_RAIL1=""
  HEAD_CX7_IF_RAIL1=""
  WORKER_CX7_IF_RAIL1=""
  HEAD_CX7_IB_RAIL1=""
  WORKER_CX7_IB_RAIL1=""
fi

ROCE_GID_INDEX="${ROCE_GID_INDEX:-3}"
# Tuned from live 200GbE L3 TCP-Ring sweep (-14% AR latency at M=64 vs 4x4)
NCCL_SOCKET_NTHREADS="${NCCL_SOCKET_NTHREADS:-1}"
NCCL_NSOCKS_PERTHREAD="${NCCL_NSOCKS_PERTHREAD:-2}"
if [[ "${TRANSPORT_MODE}" == "tcp-ring" ]]; then
  NCCL_BUFFSIZE="${NCCL_BUFFSIZE:-2097152}"
  REQUIRE_MTU_9000="${REQUIRE_MTU_9000:-0}"
  VLLM_ENABLE_ROCE_ALLREDUCE_REQUESTED="${VLLM_ENABLE_ROCE_ALLREDUCE:-0}"
  VLLM_ENABLE_ROCE_ALLREDUCE="0"
  ENABLE_DIRECT_MESH="0"
else
  NCCL_BUFFSIZE="${NCCL_BUFFSIZE:-4194304}"
  REQUIRE_MTU_9000="${REQUIRE_MTU_9000:-1}"
  VLLM_ENABLE_ROCE_ALLREDUCE_REQUESTED=""
  VLLM_ENABLE_ROCE_ALLREDUCE="${VLLM_ENABLE_ROCE_ALLREDUCE:-1}"
  ENABLE_DIRECT_MESH="${ENABLE_DIRECT_MESH:-1}"
fi

WORKER_USER="${WORKER_USER:-}"
WORKER_HOST="${WORKER_HOST:-${WORKER_CX7_IP}}"
if [[ -n "${WORKER_SSH:-}" ]]; then
  :
elif [[ -n "${WORKER_USER}" ]]; then
  WORKER_SSH="${WORKER_USER}@${WORKER_HOST}"
else
  WORKER_SSH="${WORKER_HOST}"
fi
SSH_OPTS=(-o ConnectTimeout=10 -o StrictHostKeyChecking=accept-new -o BatchMode=yes)

HEAD_CONTAINER="${HEAD_CONTAINER:-deepseek-v41-1214-head}"
WORKER_CONTAINER="${WORKER_CONTAINER:-deepseek-v41-1214-worker}"
# Hard GB10 UMA container cap + host memguard watchdog (required because GB10
# CUDA nvmap/graph allocations bypass Docker's --memory cgroup limit; #172/#173)
DOCKER_MEMORY_LIMIT="${DOCKER_MEMORY_LIMIT:-112g}"
DOCKER_IPC_MODE="${DOCKER_IPC_MODE:-private}"
DOCKER_SHM_SIZE="${DOCKER_SHM_SIZE:-2g}"
DOCKER_LOG_MAX_SIZE="${DOCKER_LOG_MAX_SIZE:-100m}"
DOCKER_LOG_MAX_FILE="${DOCKER_LOG_MAX_FILE:-3}"
MEMGUARD_ENABLE="${MEMGUARD_ENABLE:-1}"
# Real-silicon GB10 floor: graph capture dips head MemAvailable to ~1,722 MiB
# transiently before reclaiming to 2.3-2.4 GiB steady (502K prefill dips to 1,825 MiB).
# Debounced hysteresis prevents transient page-reclaim dips or boot spikes from
# triggering false SIGKILL crashes that leak host /dev/shm/psm_* segments.
MEMGUARD_MIN_AVAIL_MIB="${MEMGUARD_MIN_AVAIL_MIB:-1536}"
MEMGUARD_POLL_SEC="${MEMGUARD_POLL_SEC:-0.25}"
MEMGUARD_BOOT_GRACE_SEC="${MEMGUARD_BOOT_GRACE_SEC:-300}"
MEMGUARD_BOOT_FLOOR_MIB="${MEMGUARD_BOOT_FLOOR_MIB:-320}"
MEMGUARD_SUSTAINED_POLLS="${MEMGUARD_SUSTAINED_POLLS:-12}"
MEMGUARD_PANIC_FLOOR_MIB="${MEMGUARD_PANIC_FLOOR_MIB:-256}"
MEMGUARD_PANIC_POLLS="${MEMGUARD_PANIC_POLLS:-6}"

HOST_BIND="${HOST_BIND:-0.0.0.0}"
PORT="${PORT:-8001}"
DIST_PORT="${DIST_PORT:-26400}"
APISERVER_MODE="${APISERVER_MODE:-colocated}"
APISERVER_MEMORY_LIMIT="${APISERVER_MEMORY_LIMIT:-8g}"
DP_RPC_PORT="${DP_RPC_PORT:-13345}"
VLLM_DP_MASTER_IP="${VLLM_DP_MASTER_IP:-}"
API_KEY="${API_KEY:-}"

MODEL_ID="${MODEL_ID:-deepseek-ai/DeepSeek-V4.1-Flash-1214}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-DeepSeek-V4.1-Flash-1214}"
SERVED_MODEL_ALIASES="${SERVED_MODEL_ALIASES:-DeepSeek-V4.1-Flash-1214,DeepSeek-V4.1-Flash-1017,DeepSeek-V4.1-Flash-TF,deepseek-v4.1-flash,deepseek-v4.1-flash-1017,deepseek-flash}"

MODEL_DIR="${MODEL_DIR:-${HOME}/models/DeepSeek-V4.1-Flash-1214}"
WORKER_MODEL_DIR="${WORKER_MODEL_DIR:-${MODEL_DIR}}"
TRELLISMX_DIR="${TRELLISMX_DIR:-${HOME}/models/DeepSeek-V4.1-Flash-1214-trellismx-tp2}"
WORKER_TRELLISMX_DIR="${WORKER_TRELLISMX_DIR:-${TRELLISMX_DIR}}"
QUANTIZE_2SPARK="${QUANTIZE_2SPARK:-1}"
QUANTIZE_CALIB_SAMPLES="${QUANTIZE_CALIB_SAMPLES:-128}"
EXPERT_PACK_DIR="${EXPERT_PACK_DIR:-${HOME}/models/DeepSeek-V4.1-Flash-1214-epk2}"
WORKER_EXPERT_PACK_DIR="${WORKER_EXPERT_PACK_DIR:-${EXPERT_PACK_DIR}}"
HOT_ORDER_JSON="${HOT_ORDER_JSON:-}"

DOWNLOAD_SOURCE="${DOWNLOAD_SOURCE:-modelscope}"
DOWNLOAD_REVISION="${DOWNLOAD_REVISION:-master}"
RING_PORT="${RING_PORT:-19414}"
RING_EXTRA_WORKERS="${RING_EXTRA_WORKERS:-}"
RING_CHUNK_SIZE_MB="${RING_CHUNK_SIZE_MB:-32}"
RING_SUB_CONNS="${RING_SUB_CONNS:-4}"
RING_SLOTS="${RING_SLOTS:-2}"
HF_TOKEN="${HF_TOKEN:-}"
MODELSCOPE_API_TOKEN="${MODELSCOPE_API_TOKEN:-}"

IMAGE="${IMAGE:-deepseek-v41-1214-spark:latest}"
BASE_IMAGE="${BASE_IMAGE:-docker.io/vllm/vllm-openai@sha256:9e55ab450cb96488964eff0dbfbe366675e5a93599e54950e408f3209e13005d}"

# RAM-resident primary + archival custom engine levers (#117-#174 real-silicon defaults)
# Exact c=1..10 x 6-tok DSpark 16-bucket verify schedule (1..60); NEVER emit max_decode_cudagraph_capture_requests.
if [[ "${CG_SIZES_SET}" == "0" ]]; then
  if [[ "${MAX_CG_SET}" == "0" && ( "${PROFILE}" == "ram-3.04bpw" || "${PROFILE}" == "ram-3.14bpw" ) ]]; then
    CUDAGRAPH_CAPTURE_SIZES="1,2,3,4,5,6,8,10,12,16,20,24,32,40,48,60"
    MAX_CUDAGRAPH_CAPTURE_SIZE="60"
  else
    CUDAGRAPH_CAPTURE_SIZES=""
    MAX_CUDAGRAPH_CAPTURE_SIZE="${MAX_CUDAGRAPH_CAPTURE_SIZE:-60}"
  fi
else
  if [[ -n "${CUDAGRAPH_CAPTURE_SIZES}" && "${MAX_CG_SET}" == "0" ]]; then
    MAX_CUDAGRAPH_CAPTURE_SIZE="$(python3 -c 'import sys; vals=[int(x.strip()) for x in sys.argv[1].split(",") if x.strip()]; print(max(vals) if vals else 60)' "${CUDAGRAPH_CAPTURE_SIZES}" 2>/dev/null || echo 60)"
  else
    MAX_CUDAGRAPH_CAPTURE_SIZE="${MAX_CUDAGRAPH_CAPTURE_SIZE:-60}"
  fi
fi
SPARK_SPARSE_CUDAGRAPH_BUCKETS="${SPARK_SPARSE_CUDAGRAPH_BUCKETS:-${CUDAGRAPH_CAPTURE_SIZES}}"
SPARK_DS41F_DISPLAY_CARVEOUT_WEIGHTS="${SPARK_DS41F_DISPLAY_CARVEOUT_WEIGHTS:-1}"
# v0.5.0 spark-ds41f-1221 structured --additional-config & DirectMesh levers
ENABLE_V05_ADDITIONAL_CONFIG="${ENABLE_V05_ADDITIONAL_CONFIG:-1}"
ENABLE_DRAFT_QUANTIZATION="${ENABLE_DRAFT_QUANTIZATION:-1}"
ENABLE_CED_PREFIX_EXTEND="${ENABLE_CED_PREFIX_EXTEND:-1}"
ENABLE_PREFILL_LAYER_SEGMENTS="${ENABLE_PREFILL_LAYER_SEGMENTS:-1}"
PREFILL_LAYER_SEGMENTS_MIN_TOKENS="${PREFILL_LAYER_SEGMENTS_MIN_TOKENS:-2048}"
ENABLE_L2_PREFETCH_CONFIG="${ENABLE_L2_PREFETCH_CONFIG:-1}"
ENABLE_SINK_V2="${ENABLE_SINK_V2:-1}"
SPARK_WORKSPACE_FLOOR_MIB="${SPARK_WORKSPACE_FLOOR_MIB:-64}"
SPARK_ENGRAM_EARLY_PREFETCH="${SPARK_ENGRAM_EARLY_PREFETCH:-0}"
SPARK_DS41_CP_ASYNC_CACHE_HINT="${SPARK_DS41_CP_ASYNC_CACHE_HINT:-auto}"
SPARKNET_ROCE_DIRECT_MESH_MB="${SPARKNET_ROCE_DIRECT_MESH_MB:-320}"
VLLM_DS41_PACKED_BF16_LM_HEAD="${VLLM_DS41_PACKED_BF16_LM_HEAD:-0}"
SPARK_DS41F_ENGRAM_PACKED_DIR="${SPARK_DS41F_ENGRAM_PACKED_DIR-}"
VLLM_CUDA_PREALLOC_POOL_MIB="${VLLM_CUDA_PREALLOC_POOL_MIB:-0}"
DSPARK_ADAPTIVE_ROW_COST="${DSPARK_ADAPTIVE_ROW_COST:-}"
if [[ -z "${ADAPTIVE_VERIFICATION_ROW_COST:-}" && -n "${DSPARK_ADAPTIVE_ROW_COST}" ]]; then
  ADAPTIVE_VERIFICATION_ROW_COST="${DSPARK_ADAPTIVE_ROW_COST}"
fi
ADAPTIVE_VERIFICATION_ROW_COST="${ADAPTIVE_VERIFICATION_ROW_COST:-0.08}"
ADAPTIVE_VERIFICATION_C1_SCALE="${ADAPTIVE_VERIFICATION_C1_SCALE:-1.09375}"
SPARK_DS41F_DSPARK_DEAD_ROWS_TAU="${SPARK_DS41F_DSPARK_DEAD_ROWS_TAU:-0.2}"
SPARK_DS41F_UTILITY_DEAD_ROWS="${SPARK_DS41F_UTILITY_DEAD_ROWS:-1}"
SPARK_DS41F_C1_ROW_COST_SCALE="${SPARK_DS41F_C1_ROW_COST_SCALE:-}"
SPARK_HEADLESS_INLINE_CORE="${SPARK_HEADLESS_INLINE_CORE:-1}"
COPY_DRAFTS_MAX_DRAFTS="${COPY_DRAFTS_MAX_DRAFTS:-31}"

# v0.6.0 / v0.6.2 Extreme Optimization Knobs (100% lossless, zero expert pruning)
SPARK_TRELLISMX_DIRECT_ROCE="${SPARK_TRELLISMX_DIRECT_ROCE:-1}"
SPARK_TRELLISMX_BANDED_SP="${SPARK_TRELLISMX_BANDED_SP:-0}"
SPARK_TRELLISMX_BANDED_SP_BANDS="${SPARK_TRELLISMX_BANDED_SP_BANDS:-10}"
SPARK_TRELLISMX_PREPACK_SP="${SPARK_TRELLISMX_PREPACK_SP:-0}"
SPARK_P8_ROCE_PDL="${SPARK_P8_ROCE_PDL:-1}"
SPARK_DYNAMIC_MIXED_PREFILL="${SPARK_DYNAMIC_MIXED_PREFILL:-1}"
SPARK_MIXED_PREFILL_CHUNK="${SPARK_MIXED_PREFILL_CHUNK:-4096}"
SPARK_MIXED_PREFILL_HIGH_C="${SPARK_MIXED_PREFILL_HIGH_C:-3}"
SPARK_MIXED_PREFILL_CHUNK_HIGH_C="${SPARK_MIXED_PREFILL_CHUNK_HIGH_C:-2048}"
SPARK_SHORT_INDEXER_SKIP="${SPARK_SHORT_INDEXER_SKIP:-1}"
SPARK_COPY_FIRST="${SPARK_COPY_FIRST:-1}"
SPARK_COPY_FIRST_PARTIAL="${SPARK_COPY_FIRST_PARTIAL:-0}"
SPARK_COPY_DRAFTER_DUAL_WINDOW="${SPARK_COPY_DRAFTER_DUAL_WINDOW:-0}"
SPARK_SCHEDULER_POLICY="${SPARK_SCHEDULER_POLICY:-priority}"
SPARK_PRIORITY_AGING_S="${SPARK_PRIORITY_AGING_S:-30}"
SPARK_UMA_ADMISSION_FLOOR_MIB="${SPARK_UMA_ADMISSION_FLOOR_MIB:-1536}"

# v0.7.0 Wave-1 & Wave-2 Lossless Feature Flags (all default 0; promoted individually after silicon A/B)
SPARK_V070_L2_ONCE="${SPARK_V070_L2_ONCE:-0}"
SPARK_V070_L2_PERSIST_MB="${SPARK_V070_L2_PERSIST_MB:-12}"
SPARK_V070_PREFILL_POOL="${SPARK_V070_PREFILL_POOL:-0}"
SPARK_V070_COPY_ELISION="${SPARK_V070_COPY_ELISION:-0}"
SPARK_V070_RP2_HIST="${SPARK_V070_RP2_HIST:-0}"
SPARK_V070_RESERVE_SMS="${SPARK_V070_RESERVE_SMS:-0}"
SPARK_V070_OUTPUT_SLICE="${SPARK_V070_OUTPUT_SLICE:-0}"
SPARK_V070_ADAPTIVE_TAU="${SPARK_V070_ADAPTIVE_TAU:-0}"
SPARK_V070_C1_DINKELBACH_RC_SCALE="${SPARK_V070_C1_DINKELBACH_RC_SCALE:-2.75}"
SPARK_V070_ROW_PRICE="${SPARK_V070_ROW_PRICE:-0}"
SPARK_V070_ROW_PRICE_BONUS="${SPARK_V070_ROW_PRICE_BONUS:-0.24}"
SPARK_V070_MTP_FRM="${SPARK_V070_MTP_FRM:-0}"
SPARK_V070_MTP_FRM_CACHEABLE="${SPARK_V070_MTP_FRM_CACHEABLE:-0}"
SPARK_V070_ENGRAM_RIGHTSIZE="${SPARK_V070_ENGRAM_RIGHTSIZE:-0}"
SPARK_V070_ENGRAM_PAR_QD="${SPARK_V070_ENGRAM_PAR_QD:-0}"
SPARK_V070_INDEX_STRIP="${SPARK_V070_INDEX_STRIP:-0}"
SPARK_V070_FC2_STRIP="${SPARK_V070_FC2_STRIP:-0}"
SPARK_V070_WQA_MESH="${SPARK_V070_WQA_MESH:-0}"
SPARK_V070_COPY_524K="${SPARK_V070_COPY_524K:-0}"
SPARK_V070_KVPEER_STREAM="${SPARK_V070_KVPEER_STREAM:-0}"

# v0.7.1 Determinism, Cache Locality, Fairness & Strict Dual-Node UMA Tier Guard Flags (all default 0)
SPARK_V071_EAGER_DIAG="${SPARK_V071_EAGER_DIAG:-0}"
SPARK_V071_PREFIX_ROUTER="${SPARK_V071_PREFIX_ROUTER:-0}"
SPARK_V071_SLRU_EXACT_BUDGET="${SPARK_V071_SLRU_EXACT_BUDGET:-0}"
SPARK_V071_UMA_TIER_GUARD="${SPARK_V071_UMA_TIER_GUARD:-0}"
SPARK_V071_PRIORITY_FAIRNESS="${SPARK_V071_PRIORITY_FAIRNESS:-0}"

# v0.8.0 Kernel, Adaptive Speculation, Cross-Set KV & Research Vision Flags (all default 0)
SPARK_V080_MHC_PERSIST="${SPARK_V080_MHC_PERSIST:-0}"
SPARK_V080_MHC_DECODE="${SPARK_V080_MHC_DECODE:-0}"
SPARK_V080_INDEX_STRIP_V2="${SPARK_V080_INDEX_STRIP_V2:-0}"
SPARK_V080_FC2_CS="${SPARK_V080_FC2_CS:-0}"
SPARK_V080_SMLA32="${SPARK_V080_SMLA32:-0}"
SPARK_V080_SMLA_TAIL="${SPARK_V080_SMLA_TAIL:-0}"
SPARK_V080_SPEC_EWMA="${SPARK_V080_SPEC_EWMA:-0}"
SPARK_V080_COPY_V3="${SPARK_V080_COPY_V3:-0}"
SPARK_V080_RECALL_SLRU="${SPARK_V080_RECALL_SLRU:-0}"
SPARK_V080_KVPEER_V2="${SPARK_V080_KVPEER_V2:-0}"
SPARK_V080_KV_ZEROCOPY="${SPARK_V080_KV_ZEROCOPY:-0}"
SPARK_V080_NVME_QOS="${SPARK_V080_NVME_QOS:-0}"
SPARK_V080_EXPANDED_KV="${SPARK_V080_EXPANDED_KV:-0}"
SPARK_V080_VISION_MXFP8="${SPARK_V080_VISION_MXFP8:-0}"
SPARK_UMA_GUARD_EXTRA_ALLOC_MIB="${SPARK_UMA_GUARD_EXTRA_ALLOC_MIB:-0}"
SPARK_UMA_GUARD_HEAD_IDLE_MIB="${SPARK_UMA_GUARD_HEAD_IDLE_MIB:-}"
SPARK_UMA_GUARD_WORKER_IDLE_MIB="${SPARK_UMA_GUARD_WORKER_IDLE_MIB:-}"
SPARK_UMA_GUARD_ATTEST_FILE="${SPARK_UMA_GUARD_ATTEST_FILE:-${SCRIPT_DIR}/.uma-baseline-idle.json}"
SPARK_UMA_RECONFIGURE="${SPARK_UMA_RECONFIGURE:-0}"
LATCHED_UMA_TIER="baseline"
UMA_TIER_RESOLVED="0"
RETAINED_UMA_PRE_HEAD_MIB=""
RETAINED_UMA_PRE_WORKER_MIB=""
LAUNCH_TRANSACTION_ACTIVE="0"

# v0.3.0 GB10 (48 SMs, 24 MiB L2, E=384, topk=6) b12x P8 Gen-2 & Engine Accelerations
B12X_P8_UNIFORM_GEN2="${B12X_P8_UNIFORM_GEN2:-1}"
B12X_P8_FC1_PREFILL_CTAS_PER_SM="${B12X_P8_FC1_PREFILL_CTAS_PER_SM:-1}"
B12X_P8_SELECT_TILE_M32_MAX="${B12X_P8_SELECT_TILE_M32_MAX:-256}"
SPARK_TRELLISMX_CSF_INLINE_SCALES="${SPARK_TRELLISMX_CSF_INLINE_SCALES:-auto}"
SPARK_TRELLISMX_GROUPED_TILE_M="${SPARK_TRELLISMX_GROUPED_TILE_M:-0}"
SPARK_TRELLISMX_PREFILL_CHUNK="${SPARK_TRELLISMX_PREFILL_CHUNK:-0}"
SPARK_TRELLISMX_RP2_DIRECT_MAX_TOKENS="${SPARK_TRELLISMX_RP2_DIRECT_MAX_TOKENS:-16}"
SPARK_TRELLISMX_MAC_OVERRIDE="${SPARK_TRELLISMX_MAC_OVERRIDE:-}"
SPARK_TRELLISMX_MTP="${SPARK_TRELLISMX_MTP:-auto}"
SPARK_TRELLISMX_OVERLAP_SHARED="${SPARK_TRELLISMX_OVERLAP_SHARED:-1}"
SPARK_TRELLISMX_FUSED_SP_DEQUANT="${SPARK_TRELLISMX_FUSED_SP_DEQUANT:-1}"
SPARK_TRELLISMX_ALIAS_SHARED_OUT="${SPARK_TRELLISMX_ALIAS_SHARED_OUT:-1}"
SPARK_LM_HEAD_FP8="${SPARK_LM_HEAD_FP8:-0}"
SPARK_ENGRAM_SLRU="${SPARK_ENGRAM_SLRU:-1}"
ENABLE_VISION="${ENABLE_VISION:-0}"
if [[ -z "${SPARK_ENGRAM_SLRU_BUDGET_MIB:-}" ]]; then
  if [[ "${ENABLE_VISION}" == "1" ]]; then
    SPARK_ENGRAM_SLRU_BUDGET_MIB="64"
  else
    SPARK_ENGRAM_SLRU_BUDGET_MIB="128"
  fi
fi
SPARK_DSPARK_CHAINED="${SPARK_DSPARK_CHAINED:-0}"
# v0.4.0 Zero-Host-Sync Cross-Session Recall + qhash + non-greedy + Expert Budget + Attach Ledger
SPARK_CROSS_SESSION_COPY="${SPARK_CROSS_SESSION_COPY:-0}"
SPARK_CROSS_SESSION_QHASH="${SPARK_CROSS_SESSION_QHASH:-1}"
SPARK_CROSS_SESSION_NONGREEDY="${SPARK_CROSS_SESSION_NONGREEDY:-1}"
SPARK_CROSS_SESSION_COPY_DIR="${SPARK_CROSS_SESSION_COPY_DIR:-}"
SPARK_CROSS_SESSION_INDEX_PROMPTS="${SPARK_CROSS_SESSION_INDEX_PROMPTS:-1}"
SPARK_CROSS_SESSION_INDEX_PROMPT_MAX_TOKENS="${SPARK_CROSS_SESSION_INDEX_PROMPT_MAX_TOKENS:-8192}"
SPARK_CROSS_SESSION_MAX_ENTRIES="${SPARK_CROSS_SESSION_MAX_ENTRIES:-65536}"
SPARK_RECALL_RELAY_URL="${SPARK_RECALL_RELAY_URL:-}"
SPARK_RECALL_SINGLE_TENANT="${SPARK_RECALL_SINGLE_TENANT:-0}"
SPARK_EXPERT_BUDGET="${SPARK_EXPERT_BUDGET:-0}"
SPARK_EXPERT_BUDGET_P="${SPARK_EXPERT_BUDGET_P:-0.95}"
SPARK_EXPERT_BUDGET_KCAP="${SPARK_EXPERT_BUDGET_KCAP:-0}"
SPARK_EXPERT_BUDGET_MAX_M="${SPARK_EXPERT_BUDGET_MAX_M:-512}"
SPARK_EXPERT_BUDGET_CTRL="${SPARK_EXPERT_BUDGET_CTRL:-}"
SPARK_ATTACH_DIR="${SPARK_ATTACH_DIR:-${HOME}/.cache/deepseek-v41-1214/attach}"
WORKER_ATTACH_DIR="${WORKER_ATTACH_DIR:-}"
SPARK_ATTACH_REPORT_URL="${SPARK_ATTACH_REPORT_URL:-}"
SPARK_STATUS_API_KEY="${SPARK_STATUS_API_KEY:-}"
# v0.4.1 Hysteresis-gated queue-relief autoshed daemon (`./start.sh autoshed`)
SPARK_EXPERT_BUDGET_AUTOSHED="${SPARK_EXPERT_BUDGET_AUTOSHED:-0}"
AUTOSHED_POLL_S="${AUTOSHED_POLL_S:-1.0}"
AUTOSHED_ARM_RUNNING="${AUTOSHED_ARM_RUNNING:-6}"
AUTOSHED_ARM_WAITING="${AUTOSHED_ARM_WAITING:-1}"
AUTOSHED_TIER2_RUNNING="${AUTOSHED_TIER2_RUNNING:-8}"
AUTOSHED_TIER2_WAITING="${AUTOSHED_TIER2_WAITING:-3}"
AUTOSHED_ARM_HOLD_S="${AUTOSHED_ARM_HOLD_S:-3.0}"
AUTOSHED_DISARM_RUNNING="${AUTOSHED_DISARM_RUNNING:-4}"
AUTOSHED_DISARM_HOLD_S="${AUTOSHED_DISARM_HOLD_S:-10.0}"
AUTOSHED_CTRL_PATHS="${AUTOSHED_CTRL_PATHS:-}"
OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
OMP_WAIT_POLICY="${OMP_WAIT_POLICY:-PASSIVE}"
GOMP_SPINCOUNT="${GOMP_SPINCOUNT:-0}"

# Persistent NVMe 500K KV Ring Store (csrc/kv_nvme_store + /v1/kv/prewarm)
KV_NVME_SPEC_NAME="${KV_NVME_SPEC_NAME:-TrellisMXNVMeOffloadingSpec}"
KV_NVME_DIR="${KV_NVME_DIR:-${HOME}/.cache/deepseek-v41-1214/kv-nvme}"
WORKER_KV_NVME_DIR="${WORKER_KV_NVME_DIR:-}"
KV_NVME_CAPACITY_GIB="${KV_NVME_CAPACITY_GIB:-64}"
KV_NVME_QUEUE_DEPTH="${KV_NVME_QUEUE_DEPTH:-16}"
KV_NVME_VERIFY_CRC="${KV_NVME_VERIFY_CRC:-1}"

# Multi-Pair Spark Cluster Cache Reuse & Prefix Router (F5)
SPARK_REPLICA_ID="${SPARK_REPLICA_ID:-}"
SPARK_KV_SHARED_DIR="${SPARK_KV_SHARED_DIR:-}"
WORKER_KV_SHARED_DIR="${WORKER_KV_SHARED_DIR:-}"
SPARK_KV_PEER_URLS="${SPARK_KV_PEER_URLS:-}"
SPARK_KV_PEER_API_KEY="${SPARK_KV_PEER_API_KEY:-}"
SPARK_KV_PEER_TIMEOUT_S="${SPARK_KV_PEER_TIMEOUT_S:-}"
SPARK_KV_PEER_ASYNC_LOOKUP="${SPARK_KV_PEER_ASYNC_LOOKUP:-}"
SPARK_KV_PEER_PROBE_DEADLINE_MS="${SPARK_KV_PEER_PROBE_DEADLINE_MS:-150}"
SPARK_NVME_KV_INDEX_MAX_INTERVAL_S="${SPARK_NVME_KV_INDEX_MAX_INTERVAL_S:-}"
SPARK_SINK_REQUEST_ERROR_GUARD="${SPARK_SINK_REQUEST_ERROR_GUARD:-}"
ROUTER_BACKENDS="${ROUTER_BACKENDS:-}"
ROUTER_HOST="${ROUTER_HOST:-0.0.0.0}"
ROUTER_PORT="${ROUTER_PORT:-8080}"
ROUTER_MAX_INFLIGHT_SKEW="${ROUTER_MAX_INFLIGHT_SKEW:-2}"

ENC_PIN_RATIO="${ENC_PIN_RATIO:-1.0}"
ENABLE_E8M0_LUT2="${ENABLE_E8M0_LUT2:-1}"
ENABLE_TWO_WAVE_MOE="${ENABLE_TWO_WAVE_MOE:-1}"
ENABLE_L1_STREAM_RING="${ENABLE_L1_STREAM_RING:-1}"
DSPARK_BLOCK_SIZE="${DSPARK_BLOCK_SIZE:-5}"
SPARKNET_ROCE_TIMEOUT_MS="${SPARKNET_ROCE_TIMEOUT_MS:-300000}"
NVME_URING_QD="${NVME_URING_QD:-4}"
# Official spark-ds41f-1221 cluster.json CPU split: 0-4 A725 for NCCL_PROXY_CPUSET,
# 5-9,15-19 X925 big cores for vLLM + SPARKNET_ROCE_PROXY_CPU=big, 10-14 free for host OS/SSH.
CPUSET="${CPUSET:-0-9,15-19}"
GPU_LOCK_CLOCK="${GPU_LOCK_CLOCK:-2450}"

# Serving shape, KV cache & -1214 patch controls (512K context + c<=10 v0.5.0 defaults)
TP_SIZE="${TP_SIZE:-2}"
NNODES="${NNODES:-2}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-524288}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-8320}"
MAX_PARALLEL_PREFILLS="${MAX_PARALLEL_PREFILLS:-1}"
if [[ -z "${LONG_PREFILL_TOKEN_THRESHOLD+x}" || -z "${LONG_PREFILL_TOKEN_THRESHOLD}" ]]; then
  if (( MAX_NUM_BATCHED_TOKENS >= 8320 )); then
    LONG_PREFILL_TOKEN_THRESHOLD="8192"
  elif (( MAX_NUM_BATCHED_TOKENS >= 4224 )); then
    LONG_PREFILL_TOKEN_THRESHOLD="4096"
  else
    LONG_PREFILL_TOKEN_THRESHOLD="1024"
  fi
fi
ENABLE_PREFIX_CACHING="${ENABLE_PREFIX_CACHING:-1}"
ENGRAM_NVME_DIRECT="${ENGRAM_NVME_DIRECT:-1}"
ENABLE_1214_ENCODING_PATCH="${ENABLE_1214_ENCODING_PATCH:-1}"
VLLM_DSV41_STRUCTURAL_DSML="${VLLM_DSV41_STRUCTURAL_DSML:-1}"
TOKENIZER_MODE="${TOKENIZER_MODE:-deepseek_v41}"
TOOL_CALL_PARSER="${TOOL_CALL_PARSER:-deepseek_v41}"
REASONING_PARSER="${REASONING_PARSER:-deepseek_v41}"

# Architecture & fabric pins
TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-12.1a}"
FLASHINFER_CUDA_ARCH_LIST="${FLASHINFER_CUDA_ARCH_LIST:-12.1a}"
NCCL_NVLS_ENABLE="${NCCL_NVLS_ENABLE:-0}"
NCCL_CUMEM_ENABLE="${NCCL_CUMEM_ENABLE:-0}"
NCCL_CROSS_NIC="${NCCL_CROSS_NIC:-1}"
NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
USE_HOST_NCCL="${USE_HOST_NCCL:-0}"
NCCL_SO_NAME="${NCCL_SO_NAME:-libnccl.so.2.32.3}"
WAIT_TIMEOUT_MIN="${WAIT_TIMEOUT_MIN:-90}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

# Paths & logs
TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${SCRIPT_DIR}/.cache/triton}"
FLASHINFER_CACHE_DIR="${FLASHINFER_CACHE_DIR:-${SCRIPT_DIR}/.cache/flashinfer}"
JIT_CACHE_DIR="${JIT_CACHE_DIR:-${SCRIPT_DIR}/.cache/jit}"
LOG_FILE="${SCRIPT_DIR}/.vllm-head.log"
WORKER_LOG_FILE="${SCRIPT_DIR}/.vllm-worker.log"
PID_FILE="${SCRIPT_DIR}/.vllm.pid"
MEMGUARD_HEAD_PID_FILE="${SCRIPT_DIR}/.memguard-head.pid"
WORKER_MEMGUARD_SCRIPT="/tmp/dsv41-memguard-worker.sh"
WORKER_MEMGUARD_PID_FILE="/tmp/dsv41-memguard-worker.pid"
WORKER_MEMGUARD_LOG_FILE="/tmp/dsv41-memguard-worker.log"
READY_URL="http://127.0.0.1:${PORT}/v1/models"

EFFECTIVE_API_KEY="${API_KEY}"
AUTH_CURL=()
VLLM_ARGS=()
VLLM_ARGS_BUILT=0
HEAD_LOG_PID=""
WORKER_LOG_PID=""

# ---- Logging helpers --------------------------------------------------------
if [[ -t 1 ]]; then
  RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'
  BLUE='\033[0;34m'; CYAN='\033[0;36m'; BOLD='\033[1m'; NC='\033[0m'
else
  RED=''; GREEN=''; YELLOW=''; BLUE=''; CYAN=''; BOLD=''; NC=''
fi
info()   { printf '%b[INFO]%b  %s\n' "${BLUE}" "${NC}" "$*"; }
ok()     { printf '%b[OK]%b    %s\n' "${GREEN}" "${NC}" "$*"; }
warn()   { printf '%b[WARN]%b  %s\n' "${YELLOW}" "${NC}" "$*"; }
error()  { printf '%b[ERROR]%b %s\n' "${RED}" "${NC}" "$*" >&2; }
header() { printf '\n%b━━━ %s ━━━%b\n' "${BOLD}${CYAN}" "$*" "${NC}"; }

# ---- Effective API key derivation -------------------------------------------
derive_effective_api_key() {
  local scan=() from_extra=0 key="" a i n
  if [[ "${VLLM_ARGS_BUILT}" == "1" ]]; then
    scan=(${VLLM_ARGS[@]+"${VLLM_ARGS[@]}"})
  elif [[ -n "${EXTRA_ARGS}" ]]; then
    read -ra scan <<< "${EXTRA_ARGS}"
    from_extra=1
  else
    from_extra=1
  fi
  n="${#scan[@]}"
  for (( i = 0; i < n; i++ )); do
    a="${scan[i]}"
    if [[ "${a}" == "--api-key" && $(( i + 1 )) -lt n ]]; then
      key="${scan[i+1]}"
    elif [[ "${a}" == --api-key=* ]]; then
      key="${a#--api-key=}"
    fi
  done
  EFFECTIVE_API_KEY="${key:-${API_KEY}}"
  AUTH_CURL=()
  [[ -n "${EFFECTIVE_API_KEY}" ]] && AUTH_CURL=(-H "Authorization: Bearer ${EFFECTIVE_API_KEY}")
  if (( from_extra )) && [[ -n "${key}" ]]; then
    if [[ -z "${API_KEY}" ]]; then
      warn "EXTRA_ARGS sets --api-key while API_KEY is empty — prefer API_KEY in .env"
    else
      warn "Both API_KEY and EXTRA_ARGS set --api-key — EXTRA_ARGS wins server-side"
    fi
  fi
  return 0
}

# ---- Remote SSH helpers (worker-first orchestration) ------------------------
wrun() {
  # Keep -n here (not in SSH_OPTS) so rsync/scp sharing SSH_OPTS still work.
  ssh -n "${SSH_OPTS[@]}" "${WORKER_SSH}" "$1"
}

worker_docker() {
  local q=() a
  for a in "$@"; do
    q+=("$(printf '%q' "$a")")
  done
  wrun "docker ${q[*]}"
}

remote_home() {
  wrun 'echo $HOME'
}

join_csv() {
  local a="$1" b="${2:-}"
  if [[ -n "${b}" ]]; then
    printf '%s,%s' "${a}" "${b}"
  else
    printf '%s' "${a}"
  fi
}

build_roce_subnets_json() {
  local ib0="$1" ip0="$2" ib1="${3:-}" ip1="${4:-}"
  local s0="${ip0%.*}.0/24"
  if [[ -n "${ib1}" && -n "${ip1}" ]]; then
    local s1="${ip1%.*}.0/24"
    printf '{"%s":"%s","%s":"%s"}' "${ib0}" "${s0}" "${ib1}" "${s1}"
  else
    printf '{"%s":"%s"}' "${ib0}" "${s0}"
  fi
}

# ---- Config & GB10 safety guard validation (runs in both live & DRY_RUN) ----
validate_config() {
  header "Config & GB10 / SM121 Safety Guards (PROFILE=${PROFILE})"

  # 1. Architecture & NCCL pins
  if [[ "${TORCH_CUDA_ARCH_LIST}" != "12.1a" ]]; then
    error "TORCH_CUDA_ARCH_LIST must be '12.1a' for GB10/SM121 (got '${TORCH_CUDA_ARCH_LIST}')"
    exit 1
  fi
  if [[ "${FLASHINFER_CUDA_ARCH_LIST}" != "12.1a" ]]; then
    error "FLASHINFER_CUDA_ARCH_LIST must be '12.1a' for GB10/SM121 (got '${FLASHINFER_CUDA_ARCH_LIST}')"
    exit 1
  fi
  if [[ "${NCCL_NVLS_ENABLE}" != "0" || "${NCCL_CUMEM_ENABLE}" != "0" ]]; then
    error "NCCL_NVLS_ENABLE and NCCL_CUMEM_ENABLE must stay 0 on DGX Spark GB10"
    exit 1
  fi

  # Profile-aware CUDA graph invariant:
  # RAM-resident profiles MUST stay on regular FULL / FULL_DECODE_ONLY graphs (breakable=0).
  # Archival native-4.25bpw uses PIECEWISE + breakable=1 for NVMe slot breaks.
  if [[ "${PROFILE}" == "ram-3.14bpw" || "${PROFILE}" == "ram-3.04bpw" ]]; then
    if [[ "${VLLM_USE_BREAKABLE_CUDAGRAPH}" != "0" ]]; then
      error "VLLM_USE_BREAKABLE_CUDAGRAPH must stay 0 on RAM-resident ${PROFILE} (breakable graphs regress c=1 decode by ~28%)"
      exit 1
    fi
    if [[ "${VLLM_DS41_EXPERT_SLOTS}" != "0" ]]; then
      error "VLLM_DS41_EXPERT_SLOTS must be 0 on RAM-resident ${PROFILE} (got '${VLLM_DS41_EXPERT_SLOTS}')"
      exit 1
    fi
    case "${CUDAGRAPH_MODE}" in
      FULL_DECODE_ONLY|FULL) ;;
      *) error "CUDAGRAPH_MODE must be FULL_DECODE_ONLY or FULL on RAM-resident ${PROFILE} (got '${CUDAGRAPH_MODE}')"; exit 1 ;;
    esac
  else
    case "${CUDAGRAPH_MODE}" in
      PIECEWISE|FULL_DECODE_ONLY|FULL) ;;
      *) error "CUDAGRAPH_MODE must be PIECEWISE, FULL_DECODE_ONLY, or FULL (got '${CUDAGRAPH_MODE}')"; exit 1 ;;
    esac
  fi

  # 2. Block known GB10 hard-freeze / swap-wedge / silent-corruption flags in env & EXTRA_ARGS
  if [[ "${PYTORCH_CUDA_ALLOC_CONF:-}" == *"expandable_segments:True"* ]] \
     || [[ "${EXTRA_ARGS}" == *"expandable_segments:True"* ]]; then
    error "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True is forbidden on GB10 UMA"
    exit 1
  fi
  if [[ "${EXTRA_ARGS}" == *"--load-format dummy"* ]] \
     || [[ "${EXTRA_ARGS}" == *"--load-format=dummy"* ]]; then
    error "--load-format dummy hard-freezes GB10 UMA (temporary FP16 upcast OOM); use --load-format direct"
    exit 1
  fi
  if [[ "${EXTRA_ARGS}" == *"trtllm"* ]]; then
    error "TRT-LLM sparse decode silently corrupts long context on SM121 (token-0 loop); forbidden"
    exit 1
  fi
  if [[ "${DSPARK_MODE}" != "off" && "${VLLM_DS41_PACKED_BF16_LM_HEAD}" == "1" ]]; then
    error "VLLM_DS41_PACKED_BF16_LM_HEAD=1 triggers CUDA_ERROR_ILLEGAL_ADDRESS under DSpark + sink rejection (#127); keep 0"
    exit 1
  fi
  if [[ "${B12X_P8_FC1_PREFILL_CTAS_PER_SM}" != "1" ]]; then
    error "B12X_P8_FC1_PREFILL_CTAS_PER_SM must stay 1 on GB10 48-SM (2 register-spills M=4096 prefill 16.85 -> 98.75 ms; got '${B12X_P8_FC1_PREFILL_CTAS_PER_SM}')"
    exit 1
  fi
  case "${APISERVER_MODE}" in
    colocated|offnode) ;;
    *) error "APISERVER_MODE must be colocated | offnode (got '${APISERVER_MODE}')"; exit 1 ;;
  esac
  case "${SPARK_LM_HEAD_FP8}" in
    auto|mxfp8|carveout_mxfp8|scaled_mm|0|off|false) ;;
    *) error "SPARK_LM_HEAD_FP8 must be auto|mxfp8|carveout_mxfp8|scaled_mm|0 (got '${SPARK_LM_HEAD_FP8}')"; exit 1 ;;
  esac
  for bool_var in SPARK_CROSS_SESSION_COPY SPARK_CROSS_SESSION_QHASH SPARK_CROSS_SESSION_NONGREEDY SPARK_CROSS_SESSION_INDEX_PROMPTS SPARK_EXPERT_BUDGET SPARK_EXPERT_BUDGET_AUTOSHED SPARK_HEADLESS_INLINE_CORE; do
    case "${!bool_var}" in
      0|1|true|false|on|off) ;;
      *) error "${bool_var} must be 0|1|true|false|on|off (got '${!bool_var}')"; exit 1 ;;
    esac
  done

  # 3. Validate numeric engine levers & GB10 hard container memory cap
  python3 - \
    "${ENC_PIN_RATIO}" \
    "${NVME_URING_QD}" \
    "${SPARKNET_ROCE_TIMEOUT_MS}" \
    "${GPU_MEMORY_UTILIZATION}" \
    "${MAX_CUDAGRAPH_CAPTURE_SIZE}" \
    "${ADAPTIVE_VERIFICATION_ROW_COST}" \
    "${COPY_DRAFTS_MAX_DRAFTS}" \
    "${NCCL_SOCKET_NTHREADS}" \
    "${NCCL_NSOCKS_PERTHREAD}" \
    "${DOCKER_MEMORY_LIMIT}" \
    "${KV_CACHE_GIB}" \
    "${CUDAGRAPH_CAPTURE_SIZES}" \
    "${MAX_PARALLEL_PREFILLS}" \
    "${VLLM_CUDA_PREALLOC_POOL_MIB}" \
    "${NCCL_BUFFSIZE}" \
    "${MEMGUARD_MIN_AVAIL_MIB}" \
    "${MEMGUARD_POLL_SEC}" \
    "${SPARK_EXPERT_BUDGET_P}" \
    "${SPARK_EXPERT_BUDGET_KCAP}" \
    "${SPARK_EXPERT_BUDGET_MAX_M}" \
    "${ROUTER_PORT}" \
    "${ROUTER_MAX_INFLIGHT_SKEW}" \
    "${DOCKER_LOG_MAX_FILE}" \
    "${DOCKER_LOG_MAX_SIZE}" \
    "${SPARK_DS41F_DSPARK_DEAD_ROWS_TAU}" \
    "${SPARK_DS41F_UTILITY_DEAD_ROWS}" \
    "${SPARK_DS41F_C1_ROW_COST_SCALE}" \
    "${SPARK_CROSS_SESSION_INDEX_PROMPT_MAX_TOKENS}" \
    "${SPARK_CROSS_SESSION_MAX_ENTRIES}" \
    "${DOCKER_IPC_MODE}" \
    "${DOCKER_SHM_SIZE}" \
    "${MEMGUARD_BOOT_GRACE_SEC}" \
    "${MEMGUARD_BOOT_FLOOR_MIB}" \
    "${MEMGUARD_SUSTAINED_POLLS}" \
    "${MEMGUARD_PANIC_FLOOR_MIB}" \
    "${MEMGUARD_PANIC_POLLS}" <<'PY'
import re
import sys

enc_pin = float(sys.argv[1])
qd = int(sys.argv[2])
roce_ms = int(sys.argv[3])
util = float(sys.argv[4])
cg_cap = int(sys.argv[5])
row_cost = float(sys.argv[6])
copy_drafts = int(sys.argv[7])
sock_threads = int(sys.argv[8])
socks_per_thread = int(sys.argv[9])
mem_limit = sys.argv[10].strip()
kv_gib_str = sys.argv[11].strip()
cg_sizes_str = sys.argv[12].strip()
max_par_prefills = sys.argv[13].strip()
prealloc_mib = int(sys.argv[14])
nccl_buffsize = int(sys.argv[15])
memguard_min_mib = int(sys.argv[16])
memguard_poll_sec = float(sys.argv[17])
eb_p = float(sys.argv[18])
eb_kcap = int(sys.argv[19])
eb_max_m = int(sys.argv[20])
router_port = int(sys.argv[21])
router_skew = int(sys.argv[22])
log_max_file = int(sys.argv[23])
log_max_size = sys.argv[24].strip()
dead_rows_tau = float(sys.argv[25])
utility_dead_rows = sys.argv[26].strip()
c1_row_cost_scale = sys.argv[27].strip()
prompt_idx_max = int(sys.argv[28])
cs_max_entries = int(sys.argv[29])
docker_ipc_mode = sys.argv[30].strip().lower()
docker_shm_size = sys.argv[31].strip()
mg_boot_grace = int(sys.argv[32])
mg_boot_floor = int(sys.argv[33])
mg_sustained_polls = int(sys.argv[34])
mg_panic_floor = int(sys.argv[35])
mg_panic_polls = int(sys.argv[36])

assert 0.0 <= enc_pin <= 1.0, f"ENC_PIN_RATIO must be in [0.0, 1.0], got {enc_pin}"
assert 1 <= qd <= 128, f"NVME_URING_QD must be in [1, 128], got {qd}"
assert roce_ms >= 1000, f"SPARKNET_ROCE_TIMEOUT_MS must be >= 1000, got {roce_ms}"
assert 0.50 <= util <= 0.95, f"GPU_MEMORY_UTILIZATION must be in [0.50, 0.95] on GB10 UMA, got {util}"
assert 8 <= cg_cap <= 2048, f"MAX_CUDAGRAPH_CAPTURE_SIZE must be in [8, 2048], got {cg_cap}"
assert 0.001 <= row_cost <= 1.0, f"ADAPTIVE_VERIFICATION_ROW_COST out of bounds: {row_cost}"
assert 0 <= copy_drafts <= 128, f"COPY_DRAFTS_MAX_DRAFTS must be in [0, 128], got {copy_drafts}"
assert 1 <= sock_threads <= 16, f"NCCL_SOCKET_NTHREADS must be in [1, 16], got {sock_threads}"
assert 1 <= socks_per_thread <= 16, f"NCCL_NSOCKS_PERTHREAD must be in [1, 16], got {socks_per_thread}"
assert 0 <= prealloc_mib <= 8192, f"VLLM_CUDA_PREALLOC_POOL_MIB must be in [0, 8192], got {prealloc_mib}"
assert 65536 <= nccl_buffsize <= 67108864, f"NCCL_BUFFSIZE must be in [65536, 67108864], got {nccl_buffsize}"
assert 512 <= memguard_min_mib <= 16384, f"MEMGUARD_MIN_AVAIL_MIB must be in [512, 16384], got {memguard_min_mib}"
assert 0.05 <= memguard_poll_sec <= 5.0, f"MEMGUARD_POLL_SEC must be in [0.05, 5.0], got {memguard_poll_sec}"
assert 0.50 <= eb_p <= 1.00, f"SPARK_EXPERT_BUDGET_P must be in [0.50, 1.00], got {eb_p}"
assert 0 <= eb_kcap <= 384, f"SPARK_EXPERT_BUDGET_KCAP must be in [0, 384], got {eb_kcap}"
assert 1 <= eb_max_m <= 4096, f"SPARK_EXPERT_BUDGET_MAX_M must be in [1, 4096], got {eb_max_m}"
assert 1 <= router_port <= 65535, f"ROUTER_PORT must be in [1, 65535], got {router_port}"
assert 1 <= router_skew <= 64, f"ROUTER_MAX_INFLIGHT_SKEW must be in [1, 64], got {router_skew}"
assert 1 <= log_max_file <= 50, f"DOCKER_LOG_MAX_FILE must be in [1, 50], got {log_max_file}"
assert re.fullmatch(r"\d+[kKmMgG]", log_max_size), f"DOCKER_LOG_MAX_SIZE must match e.g. 100m (got {log_max_size!r})"
assert 0.0 <= dead_rows_tau <= 1.0, f"SPARK_DS41F_DSPARK_DEAD_ROWS_TAU must be in [0.0, 1.0], got {dead_rows_tau}"
if utility_dead_rows and utility_dead_rows.lower() not in ("0", "1", "true", "false", "on", "off"):
    udr_val = float(utility_dead_rows)
    assert 0.0 <= udr_val <= 1.0, f"SPARK_DS41F_UTILITY_DEAD_ROWS must be bool or in [0.0, 1.0], got {utility_dead_rows!r}"
if c1_row_cost_scale:
    c1_val = float(c1_row_cost_scale)
    assert 0.01 <= c1_val <= 10.0, f"SPARK_DS41F_C1_ROW_COST_SCALE must be in [0.01, 10.0], got {c1_val}"
assert 64 <= prompt_idx_max <= 65536, f"SPARK_CROSS_SESSION_INDEX_PROMPT_MAX_TOKENS must be in [64, 65536], got {prompt_idx_max}"
assert 1024 <= cs_max_entries <= 262144, f"SPARK_CROSS_SESSION_MAX_ENTRIES must be in [1024, 262144], got {cs_max_entries}"
assert docker_ipc_mode in ("host", "private"), f"DOCKER_IPC_MODE must be 'host' or 'private', got {docker_ipc_mode!r}"
assert re.fullmatch(r"\d+[mMgG]", docker_shm_size), f"DOCKER_SHM_SIZE must match e.g. 2g or 32g (got {docker_shm_size!r})"
assert 0 <= mg_boot_grace <= 1800, f"MEMGUARD_BOOT_GRACE_SEC must be in [0, 1800], got {mg_boot_grace}"
assert 128 <= mg_boot_floor <= 4096, f"MEMGUARD_BOOT_FLOOR_MIB must be in [128, 4096], got {mg_boot_floor}"
assert 1 <= mg_sustained_polls <= 240, f"MEMGUARD_SUSTAINED_POLLS must be in [1, 240], got {mg_sustained_polls}"
assert 128 <= mg_panic_floor <= memguard_min_mib, f"MEMGUARD_PANIC_FLOOR_MIB must be in [128, {memguard_min_mib}], got {mg_panic_floor}"
assert 1 <= mg_panic_polls <= 120, f"MEMGUARD_PANIC_POLLS must be in [1, 120], got {mg_panic_polls}"

m = re.fullmatch(r"(\d+)([gGmM])", mem_limit)
assert m, f"DOCKER_MEMORY_LIMIT must be a safe GB10 cap like 112g (got {mem_limit!r})"
mem_gib = int(m.group(1)) if m.group(2).lower() == "g" else int(m.group(1)) / 1024.0
assert 64.0 <= mem_gib <= 116.0, (
    f"DOCKER_MEMORY_LIMIT must be in [64g, 116g] on 121.69 GiB GB10 to prevent swap-wedge SSH lockup (got {mem_limit!r})"
)

if kv_gib_str:
    kv_gib = float(kv_gib_str)
    assert 0.25 <= kv_gib <= 32.0, f"KV_CACHE_GIB must be in [0.25, 32.0], got {kv_gib}"

if cg_sizes_str:
    sizes = [int(x.strip()) for x in cg_sizes_str.split(",") if x.strip()]
    assert sizes and all(1 <= s <= 2048 for s in sizes), f"invalid CUDAGRAPH_CAPTURE_SIZES: {cg_sizes_str!r}"
    assert sizes == sorted(set(sizes)), f"CUDAGRAPH_CAPTURE_SIZES must be strictly ascending: {cg_sizes_str!r}"
    assert max(sizes) == cg_cap, (
        f"max(CUDAGRAPH_CAPTURE_SIZES)={max(sizes)} must equal MAX_CUDAGRAPH_CAPTURE_SIZE={cg_cap}"
    )

if max_par_prefills:
    mp = int(max_par_prefills)
    assert 1 <= mp <= 64, f"MAX_PARALLEL_PREFILLS must be in [1, 64], got {mp}"
PY

  if [[ "${TRANSPORT_MODE}" == "tcp-ring" && "${VLLM_ENABLE_ROCE_ALLREDUCE_REQUESTED}" == "1" ]]; then
    warn "TRANSPORT_MODE=tcp-ring disables RoCE AllReduce (overriding VLLM_ENABLE_ROCE_ALLREDUCE=1 -> 0)"
  fi

  for flag_name in ENABLE_E8M0_LUT2 ENABLE_TWO_WAVE_MOE ENABLE_L1_STREAM_RING ENABLE_PREFIX_CACHING ENGRAM_NVME_DIRECT ENABLE_VISION REQUIRE_MTU_9000 VLLM_ENABLE_ROCE_ALLREDUCE VLLM_DS41_PACKED_BF16_LM_HEAD ENABLE_1214_ENCODING_PATCH VLLM_DSV41_STRUCTURAL_DSML QUANTIZE_2SPARK QUANTIZE_INCLUDE_MTP MEMGUARD_ENABLE B12X_P8_UNIFORM_GEN2 SPARK_TRELLISMX_OVERLAP_SHARED SPARK_TRELLISMX_FUSED_SP_DEQUANT SPARK_TRELLISMX_ALIAS_SHARED_OUT SPARK_TRELLISMX_AB_FFN SPARK_TRELLISMX_DIRECT_ROCE SPARK_TRELLISMX_BANDED_SP SPARK_TRELLISMX_PREPACK_SP SPARK_P8_ROCE_PDL SPARK_DYNAMIC_MIXED_PREFILL SPARK_SHORT_INDEXER_SKIP SPARK_COPY_FIRST SPARK_COPY_FIRST_PARTIAL SPARK_COPY_DRAFTER_DUAL_WINDOW SPARK_ENGRAM_SLRU SPARK_ENGRAM_EARLY_PREFETCH SPARK_DSPARK_CHAINED KV_NVME_ENABLE KV_NVME_VERIFY_CRC SPARK_DS41F_DISPLAY_CARVEOUT_WEIGHTS ENABLE_DIRECT_MESH ENABLE_V05_ADDITIONAL_CONFIG ENABLE_DRAFT_QUANTIZATION ENABLE_CED_PREFIX_EXTEND ENABLE_PREFILL_LAYER_SEGMENTS ENABLE_L2_PREFETCH_CONFIG ENABLE_SINK_V2 SPARK_V070_L2_ONCE SPARK_V070_PREFILL_POOL SPARK_V070_COPY_ELISION SPARK_V070_RP2_HIST SPARK_V070_OUTPUT_SLICE SPARK_V070_ADAPTIVE_TAU SPARK_V070_ROW_PRICE SPARK_V070_MTP_FRM SPARK_V070_MTP_FRM_CACHEABLE SPARK_V070_ENGRAM_RIGHTSIZE SPARK_V070_INDEX_STRIP SPARK_V070_FC2_STRIP SPARK_V070_WQA_MESH SPARK_V070_COPY_524K SPARK_V070_KVPEER_STREAM SPARK_V071_EAGER_DIAG SPARK_V071_PREFIX_ROUTER SPARK_V071_SLRU_EXACT_BUDGET SPARK_V071_UMA_TIER_GUARD SPARK_V071_PRIORITY_FAIRNESS SPARK_V080_MHC_PERSIST SPARK_V080_MHC_DECODE SPARK_V080_INDEX_STRIP_V2 SPARK_V080_FC2_CS SPARK_V080_SMLA32 SPARK_V080_SMLA_TAIL SPARK_V080_SPEC_EWMA SPARK_V080_COPY_V3 SPARK_V080_RECALL_SLRU SPARK_V080_KVPEER_V2 SPARK_V080_KV_ZEROCOPY SPARK_V080_NVME_QOS SPARK_V080_VISION_MXFP8 SPARK_RECALL_SINGLE_TENANT; do
    local val="${!flag_name}"
    case "${val}" in
      0|1) ;;
      *) error "${flag_name} must be 0 or 1 (got '${val}')"; exit 1 ;;
    esac
  done

  if [[ ! "${SPARK_UMA_GUARD_EXTRA_ALLOC_MIB}" =~ ^[0-9]+$ ]]; then
    error "SPARK_UMA_GUARD_EXTRA_ALLOC_MIB must be a non-negative integer >= 0 (no speculative credits; got '${SPARK_UMA_GUARD_EXTRA_ALLOC_MIB}')"
    exit 1
  fi
  if [[ ! "${SPARK_ENGRAM_SLRU_BUDGET_MIB}" =~ ^[0-9]+$ ]]; then
    error "SPARK_ENGRAM_SLRU_BUDGET_MIB must be strict untrimmed ASCII decimal digits (got '${SPARK_ENGRAM_SLRU_BUDGET_MIB}')"
    exit 1
  fi
  if [[ "${SPARK_ENGRAM_SLRU}" == "1" ]]; then
    if (( 10#${SPARK_ENGRAM_SLRU_BUDGET_MIB} < 32 || 10#${SPARK_ENGRAM_SLRU_BUDGET_MIB} > 4096 )); then
      error "SPARK_ENGRAM_SLRU_BUDGET_MIB must be an integer in [32, 4096] when SPARK_ENGRAM_SLRU=1 (native contract; got '${SPARK_ENGRAM_SLRU_BUDGET_MIB}')"
      exit 1
    fi
  elif (( 10#${SPARK_ENGRAM_SLRU_BUDGET_MIB} > 4096 )); then
    error "SPARK_ENGRAM_SLRU_BUDGET_MIB must be in [0, 4096] when SPARK_ENGRAM_SLRU=0 (got '${SPARK_ENGRAM_SLRU_BUDGET_MIB}')"
    exit 1
  fi

  case "${SPARK_V080_EXPANDED_KV}" in
    ""|0|off|OFF|false|FALSE|no|NO|baseline|BASELINE|1|1.25|1.25g|1.25G|1.25gib|1.25GiB|1.25/128|tier1|TIER1|2|1.5|1.50|1.5g|1.5G|1.50g|1.50G|1.50gib|1.50GiB|1.50/128|tier2|TIER2|auto|AUTO) ;;
    *)
      error "SPARK_V080_EXPANDED_KV must be 0|1|2|1.25|1.50|auto (got '${SPARK_V080_EXPANDED_KV}')"
      exit 1
      ;;
  esac

  case "${SPARK_SCHEDULER_POLICY}" in
    priority|fcfs) ;;
    *) error "SPARK_SCHEDULER_POLICY must be priority|fcfs (got '${SPARK_SCHEDULER_POLICY}')"; exit 1 ;;
  esac

  case "${OMP_WAIT_POLICY}" in
    PASSIVE|ACTIVE|AUTO|passive|active|auto) ;;
    *) error "OMP_WAIT_POLICY must be PASSIVE|ACTIVE|AUTO (got '${OMP_WAIT_POLICY}')"; exit 1 ;;
  esac

  case "${SPARK_DS41_CP_ASYNC_CACHE_HINT}" in
    auto|on|off|true|false|1|0) ;;
    *) error "SPARK_DS41_CP_ASYNC_CACHE_HINT must be auto|on|off|true|false|1|0 (got '${SPARK_DS41_CP_ASYNC_CACHE_HINT}')"; exit 1 ;;
  esac

  case "${KV_NVME_SPEC_NAME}" in
    TrellisMXNVMeOffloadingSpec|SparkNVMeOffloadingSpec) ;;
    *) error "KV_NVME_SPEC_NAME must be TrellisMXNVMeOffloadingSpec|SparkNVMeOffloadingSpec (got '${KV_NVME_SPEC_NAME}')"; exit 1 ;;
  esac

  case "${SPARK_TRELLISMX_CSF_INLINE_SCALES}" in
    auto|on|off|true|false|1|0) ;;
    *) error "SPARK_TRELLISMX_CSF_INLINE_SCALES must be auto|on|off|true|false|1|0 (got '${SPARK_TRELLISMX_CSF_INLINE_SCALES}')"; exit 1 ;;
  esac

  case "${SPARK_TRELLISMX_MTP}" in
    auto|on|off|true|false|1|0) ;;
    *) error "SPARK_TRELLISMX_MTP must be auto|on|off|true|false|1|0 (got '${SPARK_TRELLISMX_MTP}')"; exit 1 ;;
  esac

  case "${SPARK_TRELLISMX_GROUPED_TILE_M}" in
    0|32|64) ;;
    *) error "SPARK_TRELLISMX_GROUPED_TILE_M must be 0|32|64 (got '${SPARK_TRELLISMX_GROUPED_TILE_M}')"; exit 1 ;;
  esac

  case "${SPARK_V070_RESERVE_SMS}" in
    0|2|4) ;;
    *) error "SPARK_V070_RESERVE_SMS must be 0|2|4 (got '${SPARK_V070_RESERVE_SMS}')"; exit 1 ;;
  esac

  python3 - \
    "${SPARK_V070_L2_PERSIST_MB}" \
    "${SPARK_V070_C1_DINKELBACH_RC_SCALE}" \
    "${SPARK_V070_ROW_PRICE_BONUS}" \
    "${SPARK_V070_ENGRAM_PAR_QD}" <<'PY'
import sys
l2_mb = float(sys.argv[1])
dink_rc = float(sys.argv[2])
row_bonus = float(sys.argv[3])
par_qd = int(sys.argv[4])
assert 0.0 <= l2_mb <= 18.0, f"SPARK_V070_L2_PERSIST_MB must be in [0.0, 18.0] on GB10, got {l2_mb}"
assert 0.1 <= dink_rc <= 10.0, f"SPARK_V070_C1_DINKELBACH_RC_SCALE must be in [0.1, 10.0], got {dink_rc}"
assert 0.0 <= row_bonus <= 2.0, f"SPARK_V070_ROW_PRICE_BONUS must be in [0.0, 2.0], got {row_bonus}"
assert par_qd == 0 or (4 <= par_qd <= 256), f"SPARK_V070_ENGRAM_PAR_QD must be 0 or in 4..256, got {par_qd}"
PY

  python3 - \
    "${SPARK_TRELLISMX_PREFILL_CHUNK}" \
    "${SPARK_TRELLISMX_RP2_DIRECT_MAX_TOKENS}" \
    "${SPARK_TRELLISMX_MAC_OVERRIDE:-48}" \
    "${SPARK_ENGRAM_SLRU_BUDGET_MIB}" \
    "${KV_NVME_CAPACITY_GIB}" \
    "${KV_NVME_QUEUE_DEPTH}" \
    "${OMP_NUM_THREADS}" \
    "${SPARK_WORKSPACE_FLOOR_MIB}" \
    "${SPARKNET_ROCE_DIRECT_MESH_MB}" \
    "${PREFILL_LAYER_SEGMENTS_MIN_TOKENS}" \
    "${MAX_NUM_BATCHED_TOKENS}" \
    "${LONG_PREFILL_TOKEN_THRESHOLD}" \
    "${ENABLE_PREFILL_LAYER_SEGMENTS}" \
    "${DSPARK_MODE}" \
    "${SPARK_TRELLISMX_BANDED_SP_BANDS}" \
    "${SPARK_MIXED_PREFILL_CHUNK}" \
    "${ADAPTIVE_VERIFICATION_C1_SCALE}" \
    "${GOMP_SPINCOUNT}" \
    "${SPARK_PRIORITY_AGING_S}" \
    "${SPARK_KV_PEER_PROBE_DEADLINE_MS:-150}" \
    "${SPARK_MIXED_PREFILL_HIGH_C}" \
    "${SPARK_MIXED_PREFILL_CHUNK_HIGH_C}" \
    "${SPARK_UMA_ADMISSION_FLOOR_MIB}" <<'PY'
import sys
pf_chunk = int(sys.argv[1])
rp2_max = int(sys.argv[2])
mac_ov = int(sys.argv[3])
slru_mib = int(sys.argv[4])
kv_cap_gib = int(sys.argv[5])
kv_qd = int(sys.argv[6])
omp_threads = int(sys.argv[7])
ws_floor_mib = int(sys.argv[8])
dmesh_mb = int(sys.argv[9])
pls_min_tok = int(sys.argv[10])
max_batched = int(sys.argv[11])
lptt = int(sys.argv[12])
enable_pls = int(sys.argv[13])
dspark_mode = sys.argv[14]
banded_sp_bands = int(sys.argv[15])
mixed_pf_chunk = int(sys.argv[16])
c1_scale = float(sys.argv[17])
gomp_spincount = int(sys.argv[18])
prio_aging_s = float(sys.argv[19])
kv_peer_deadline_ms = int(sys.argv[20])
mixed_high_c = int(sys.argv[21])
mixed_chunk_high_c = int(sys.argv[22])
uma_adm_floor_mib = int(sys.argv[23])
assert 0 <= pf_chunk <= 8192 and (pf_chunk == 0 or pf_chunk % 64 == 0), (
    f"SPARK_TRELLISMX_PREFILL_CHUNK must be 0 or a multiple of 64 (<=8192), got {pf_chunk}"
)
assert 0 <= rp2_max <= 192, (
    f"SPARK_TRELLISMX_RP2_DIRECT_MAX_TOKENS must be in 0..192, got {rp2_max}"
)
assert 1 <= mac_ov <= 512, f"SPARK_TRELLISMX_MAC_OVERRIDE out of bounds: {mac_ov}"
assert 0 <= slru_mib <= 4096, f"SPARK_ENGRAM_SLRU_BUDGET_MIB must be in 0..4096, got {slru_mib}"
assert 4 <= kv_cap_gib <= 2048, f"KV_NVME_CAPACITY_GIB must be in 4..2048, got {kv_cap_gib}"
assert 1 <= kv_qd <= 128, f"KV_NVME_QUEUE_DEPTH must be in 1..128, got {kv_qd}"
assert 1 <= omp_threads <= 32, f"OMP_NUM_THREADS must be in 1..32, got {omp_threads}"
assert 0 <= ws_floor_mib <= 512, f"SPARK_WORKSPACE_FLOOR_MIB must be in 0..512, got {ws_floor_mib}"
assert 64 <= dmesh_mb <= 1024, f"SPARKNET_ROCE_DIRECT_MESH_MB must be in 64..1024, got {dmesh_mb}"
assert 1024 <= pls_min_tok <= 32768, f"PREFILL_LAYER_SEGMENTS_MIN_TOKENS must be in 1024..32768, got {pls_min_tok}"
assert 512 <= max_batched <= 65536, f"MAX_NUM_BATCHED_TOKENS out of bounds: {max_batched}"
assert 0 <= lptt < max_batched, (
    f"LONG_PREFILL_TOKEN_THRESHOLD ({lptt}) must be in [0, MAX_NUM_BATCHED_TOKENS={max_batched})"
)
assert 1 <= banded_sp_bands <= 40, (
    f"SPARK_TRELLISMX_BANDED_SP_BANDS must be in 1..40, got {banded_sp_bands}"
)
assert 1024 <= mixed_pf_chunk <= 32768 and mixed_pf_chunk % 256 == 0, (
    f"SPARK_MIXED_PREFILL_CHUNK must be a multiple of 256 in 1024..32768, got {mixed_pf_chunk}"
)
assert 0.1 <= c1_scale <= 10.0, (
    f"ADAPTIVE_VERIFICATION_C1_SCALE must be in [0.1, 10.0], got {c1_scale}"
)
assert 0 <= gomp_spincount <= 1000000, (
    f"GOMP_SPINCOUNT must be in [0, 1000000], got {gomp_spincount}"
)
assert 0.0 <= prio_aging_s <= 3600.0, (
    f"SPARK_PRIORITY_AGING_S must be in [0.0, 3600.0], got {prio_aging_s}"
)
assert 10 <= kv_peer_deadline_ms <= 30000, (
    f"SPARK_KV_PEER_PROBE_DEADLINE_MS must be in [10, 30000], got {kv_peer_deadline_ms}"
)
assert 0 <= mixed_high_c <= 64, (
    f"SPARK_MIXED_PREFILL_HIGH_C must be in [0, 64], got {mixed_high_c}"
)
assert 1024 <= mixed_chunk_high_c <= 32768 and mixed_chunk_high_c % 256 == 0, (
    f"SPARK_MIXED_PREFILL_CHUNK_HIGH_C must be a multiple of 256 in 1024..32768, got {mixed_chunk_high_c}"
)
assert uma_adm_floor_mib == 0 or (1024 <= uma_adm_floor_mib <= 32768), (
    f"SPARK_UMA_ADMISSION_FLOOR_MIB must be 0 or in 1024..32768, got {uma_adm_floor_mib}"
)
if enable_pls and lptt > 0 and dspark_mode != "off":
    assert (max_batched - lptt) >= 64, (
        f"Aligned prefill_layer_segments needs decode-row headroom: "
        f"MAX_NUM_BATCHED_TOKENS ({max_batched}) - LONG_PREFILL_TOKEN_THRESHOLD ({lptt}) < 64 "
        f"(use e.g. M=8320/LPTT=8192 or M=4224/LPTT=4096)"
    )
PY

  case "${DSPARK_MODE}" in
    adaptive|tree|chain|off) ;;
    *) error "DSPARK_MODE must be adaptive|tree|chain|off (got '${DSPARK_MODE}')"; exit 1 ;;
  esac

  case "${DOWNLOAD_SOURCE}" in
    modelscope|huggingface) ;;
    *) error "DOWNLOAD_SOURCE must be modelscope|huggingface (got '${DOWNLOAD_SOURCE}')"; exit 1 ;;
  esac

  if [[ "${DSPARK_MODE}" != "off" ]] && (( DSPARK_BLOCK_SIZE < 5 )); then
    error "DSPARK_BLOCK_SIZE must be >= 5 to match DeepSeek-V4.1-Flash checkpoint dspark_block_size"
    exit 1
  fi

  # Resolve & latch UMA tier BEFORE constructing either Worker or Head launch command (P0-12)
  resolve_and_latch_uma_tier

  ok "SM121/GB10 pins valid (arch=12.1a, NVLS=0, CUMEM=0, transport=${TRANSPORT_MODE}, mem_cap=${DOCKER_MEMORY_LIMIT}, memguard=${MEMGUARD_ENABLE}:${MEMGUARD_MIN_AVAIL_MIB}MiB@${MEMGUARD_POLL_SEC}s, breakable_cudagraph=${VLLM_USE_BREAKABLE_CUDAGRAPH}, cudagraph_mode=${CUDAGRAPH_MODE})"
  ok "profile=${PROFILE} | max_len=${MAX_MODEL_LEN} | dspark=${DSPARK_MODE} | kv=${KV_CACHE_GIB:-util:${GPU_MEMORY_UTILIZATION}} GiB (tier=${LATCHED_UMA_TIER}) | vision=${ENABLE_VISION} | max_seqs=${MAX_NUM_SEQS} | batched=${MAX_NUM_BATCHED_TOKENS} | parallel_prefills=${MAX_PARALLEL_PREFILLS:-auto} | cg_cap=${MAX_CUDAGRAPH_CAPTURE_SIZE} | QD=${NVME_URING_QD}"
}

# ---- Strict Dual-Node GB10 UMA Auto-Tier Guard (v0.7.1 / v0.8.0, P0-12) ------
require_uma_tier_guard_module() {
  if [[ ! -f "${SCRIPT_DIR}/patches/spark_ds41_trellismx/uma_tier_guard.py" ]]; then
    error "Fail-closed: patches/spark_ds41_trellismx/uma_tier_guard.py is missing; standalone UMA tier expansion or guard bypass is forbidden"
    exit 1
  fi
}

inspect_running_container_baseline_norm() {
  local which="$1" raw_idle="$2" inspect_json=""
  if [[ "${which}" == "head" ]]; then
    if ! inspect_json="$(docker inspect "${HEAD_CONTAINER}" 2>/dev/null)" || [[ -z "${inspect_json}" ]]; then
      error "Fail-closed: docker inspect ${HEAD_CONTAINER} failed on head"
      return 1
    fi
  else
    if ! inspect_json="$(worker_docker inspect "${WORKER_CONTAINER}" 2>/dev/null)" || [[ -z "${inspect_json}" ]]; then
      error "Fail-closed: worker_docker inspect ${WORKER_CONTAINER} failed on worker"
      return 1
    fi
  fi
  PYTHONPATH="${SCRIPT_DIR}/patches:${PYTHONPATH:-}" python3 - "${raw_idle}" "${ENABLE_VISION}" "${inspect_json}" <<'PY'
import json, sys
from spark_ds41_trellismx.uma_tier_guard import normalize_running_idle_to_baseline_mib

try:
    raw_idle = float(sys.argv[1])
    enable_vision = bool(int(sys.argv[2]))
    data = json.loads(sys.argv[3])
except Exception as exc:
    print(f"invalid inspect_running_container_baseline_norm inputs: {exc}", file=sys.stderr)
    sys.exit(1)

if not isinstance(data, list) or not data or not isinstance(data[0], dict):
    print("container inspect payload empty or malformed", file=sys.stderr)
    sys.exit(1)

cfg = data[0].get("Config")
if not isinstance(cfg, dict):
    print("container inspect Config missing", file=sys.stderr)
    sys.exit(1)

args = list(cfg.get("Args") or []) + list(cfg.get("Cmd") or [])
active_kv = None
for idx, tok in enumerate(args):
    if tok == "--kv-cache-memory-bytes":
        if idx + 1 >= len(args) or not isinstance(args[idx + 1], str):
            print("truncated --kv-cache-memory-bytes argument", file=sys.stderr)
            sys.exit(1)
        # #566 #2 P0 Fix: Validate original UNTRIMMED string (no .strip()!) so NBSP/whitespace cannot slip past
        raw_kv = args[idx + 1]
        if not (bool(raw_kv) and raw_kv.isascii() and raw_kv.isdigit()):
            print(f"non-ASCII-decimal --kv-cache-memory-bytes={raw_kv!r}", file=sys.stderr)
            sys.exit(1)
        kv_bytes = int(raw_kv, 10)
        if kv_bytes <= 0:
            print(f"non-positive --kv-cache-memory-bytes={kv_bytes}", file=sys.stderr)
            sys.exit(1)
        active_kv = float(kv_bytes) / float(1024 ** 3)
    elif isinstance(tok, str) and tok.startswith("--kv-cache-memory-bytes="):
        raw_kv = tok.split("=", 1)[1]
        if not (bool(raw_kv) and raw_kv.isascii() and raw_kv.isdigit()):
            print(f"non-ASCII-decimal {tok!r}", file=sys.stderr)
            sys.exit(1)
        kv_bytes = int(raw_kv, 10)
        if kv_bytes <= 0:
            print(f"non-positive {tok!r}", file=sys.stderr)
            sys.exit(1)
        active_kv = float(kv_bytes) / float(1024 ** 3)

raw_slru_val = None
slru_flag_val = None
for env_line in cfg.get("Env") or []:
    if not isinstance(env_line, str):
        continue
    if env_line.startswith("SPARK_ENGRAM_SLRU_BUDGET_MIB="):
        raw_slru_val = env_line.split("=", 1)[1]
    elif env_line.startswith("SPARK_ENGRAM_SLRU="):
        slru_flag_val = env_line.split("=", 1)[1].strip().lower()

# #558/#562/#566 #2 P0 Fix: Explicit SPARK_ENGRAM_SLRU=0/off/false/no unconditionally overrides
# every exported SPARK_ENGRAM_SLRU_BUDGET_MIB (native reader allocates 0 bytes when disabled).
# When enabled, validate the ORIGINAL UNTRIMMED string (`bool(s) and s.isascii() and s.isdigit()`,
# rejecting NBSP `\u00a01024`, leading/trailing whitespace, `1_024`, `+128`) and enforce `[32, 4096]` MiB!
if slru_flag_val in ("0", "off", "false", "no"):
    active_slru = 0
elif slru_flag_val in (None, "", "1", "on", "true", "yes"):
    if raw_slru_val is None:
        active_slru = None
    elif not (bool(raw_slru_val) and raw_slru_val.isascii() and raw_slru_val.isdigit()):
        print(
            f"non-ASCII-decimal enabled SPARK_ENGRAM_SLRU_BUDGET_MIB={raw_slru_val!r} (diverges from native strtod)",
            file=sys.stderr,
        )
        sys.exit(1)
    else:
        parsed_budget_mib = int(raw_slru_val, 10)
        if 32 <= parsed_budget_mib <= 4096:
            active_slru = parsed_budget_mib
        else:
            print(
                f"unsupported enabled SPARK_ENGRAM_SLRU_BUDGET_MIB={parsed_budget_mib} outside native [32, 4096] MiB contract",
                file=sys.stderr,
            )
            sys.exit(1)
else:
    print(f"unrecognized SPARK_ENGRAM_SLRU={slru_flag_val!r} on running container", file=sys.stderr)
    sys.exit(1)

if active_kv is None or active_slru is None:
    print(
        f"missing explicit KV/SLRU configuration on running container (active_kv={active_kv!r}, active_slru={active_slru!r})",
        file=sys.stderr,
    )
    sys.exit(1)

try:
    norm = normalize_running_idle_to_baseline_mib(
        raw_idle,
        active_kv_gib=active_kv,
        active_slru_mib=active_slru,
        enable_vision=enable_vision,
    )
except Exception as exc:
    print(f"baseline normalization failed: {exc}", file=sys.stderr)
    sys.exit(1)
print(f"{norm:.2f}")
PY
}

check_running_pair_drained() {
  local metrics_url="http://127.0.0.1:${PORT}/metrics"
  local metrics_txt=""
  if ! metrics_txt="$(curl -fsS --max-time 3 ${AUTH_CURL[@]+"${AUTH_CURL[@]}"} "${metrics_url}" 2>/dev/null)" || [[ -z "${metrics_txt}" ]]; then
    error "Fail-closed: unable to retrieve ${metrics_url} for positive drain verification"
    return 1
  fi
  python3 - "${metrics_txt}" <<'PY'
import re, sys
txt = sys.argv[1]
for metric in ("vllm:num_requests_running", "vllm:num_requests_waiting"):
    matches = list(re.finditer(rf"^{re.escape(metric)}(?:\{{[^}}]*\}})?\s+([0-9.eE+-]+)", txt, re.M))
    if not matches:
        sys.exit(1)
    for m in matches:
        if float(m.group(1)) > 0.0:
            sys.exit(1)
sys.exit(0)
PY
}

evaluate_uma_tier_guard_pair() {
  local phase="$1" tier_arg="$2" head_mib="$3" worker_mib="$4"
  require_uma_tier_guard_module
  local guard_out
  if ! guard_out="$(PYTHONPATH="${SCRIPT_DIR}/patches:${PYTHONPATH:-}" python3 -m spark_ds41_trellismx.uma_tier_guard \
    --phase "${phase}" \
    --format shell \
    --tier "${tier_arg}" \
    --head-idle-mib "${head_mib}" \
    --worker-idle-mib "${worker_mib}" \
    --kv-gib "${KV_CACHE_GIB}" \
    --slru-mib "${SPARK_ENGRAM_SLRU_BUDGET_MIB}" \
    --admission-floor-mib "${SPARK_UMA_ADMISSION_FLOOR_MIB}" \
    --enable-vision "${ENABLE_VISION}" \
    --apiserver-mode "${APISERVER_MODE}" \
    --kvpeer-v2 "${SPARK_V080_KVPEER_V2}" \
    --recall-slru "${SPARK_V080_RECALL_SLRU}" \
    --extra-alloc-mib "${SPARK_UMA_GUARD_EXTRA_ALLOC_MIB}")"; then
    error "Dual-node UMA Tier Guard rejected configuration (${phase}, tier=${tier_arg}, APISERVER_MODE=${APISERVER_MODE} — no offnode exemption)"
    return 1
  fi
  eval "${guard_out}"
  if [[ "${phase}" == "pre_expansion" ]]; then
    LATCHED_UMA_TIER="${UMA_GUARD_SELECTED_TIER}"
    if [[ -n "${UMA_GUARD_TARGET_KV_GIB:-}" && ( "${PROFILE}" == "ram-3.04bpw" || "${PROFILE}" == "ram-3.14bpw" ) ]]; then
      KV_CACHE_GIB="${UMA_GUARD_TARGET_KV_GIB}"
    fi
    if [[ -n "${UMA_GUARD_TARGET_SLRU_MIB:-}" ]]; then
      SPARK_ENGRAM_SLRU_BUDGET_MIB="${UMA_GUARD_TARGET_SLRU_MIB}"
    fi
    if [[ -n "${UMA_GUARD_TARGET_ADMISSION_FLOOR_MIB:-}" ]]; then
      SPARK_UMA_ADMISSION_FLOOR_MIB="${UMA_GUARD_TARGET_ADMISSION_FLOOR_MIB}"
    fi
  fi
  ok "[UMA-TIER-GUARD] ${UMA_GUARD_REASON}"
  return 0
}

has_requested_uma_expansion() {
  case "${SPARK_V080_EXPANDED_KV}" in
    ""|0|off|OFF|false|FALSE|no|NO|baseline|BASELINE) ;;
    *) return 0 ;;
  esac
  local ref_slru_mib=128
  [[ "${ENABLE_VISION}" == "1" ]] && ref_slru_mib=64
  if [[ ( "${PROFILE}" == "ram-3.04bpw" || "${PROFILE}" == "ram-3.14bpw" ) && -n "${KV_CACHE_GIB}" ]]; then
    if awk -v kv="${KV_CACHE_GIB}" 'BEGIN { exit !(kv > 1.200001) }' 2>/dev/null; then
      return 0
    fi
  fi
  if [[ "${SPARK_ENGRAM_SLRU_BUDGET_MIB}" =~ ^[0-9]+$ ]] && (( SPARK_ENGRAM_SLRU_BUDGET_MIB > ref_slru_mib )); then
    return 0
  fi
  return 1
}

resolve_and_latch_uma_tier() {
  if [[ "${UMA_TIER_RESOLVED:-0}" == "1" ]]; then
    return 0
  fi

  local norm_expanded_tier="baseline"
  case "${SPARK_V080_EXPANDED_KV}" in
    ""|0|off|OFF|false|FALSE|no|NO|baseline|BASELINE) norm_expanded_tier="baseline" ;;
    1|1.25|1.25g|1.25G|1.25gib|1.25GiB|1.25/128|tier1|TIER1) norm_expanded_tier="1.25/128" ;;
    2|1.5|1.50|1.5g|1.5G|1.50g|1.50G|1.50gib|1.50GiB|1.50/128|tier2|TIER2) norm_expanded_tier="1.50/128" ;;
    auto|AUTO) norm_expanded_tier="auto" ;;
  esac

  local has_any_expansion=0
  if has_requested_uma_expansion; then
    has_any_expansion=1
    SPARK_V071_UMA_TIER_GUARD="1"
  fi

  if [[ "${SPARK_V071_UMA_TIER_GUARD}" != "1" ]]; then
    LATCHED_UMA_TIER="baseline"
    UMA_TIER_RESOLVED="1"
    return 0
  fi

  require_uma_tier_guard_module

  local pre_head_mib="${RETAINED_UMA_PRE_HEAD_MIB:-}"
  local pre_worker_mib="${RETAINED_UMA_PRE_WORKER_MIB:-}"
  if [[ -n "${pre_head_mib}" && -n "${pre_worker_mib}" ]]; then
    :
  elif [[ -n "${SPARK_UMA_GUARD_HEAD_IDLE_MIB}" || -n "${SPARK_UMA_GUARD_WORKER_IDLE_MIB}" ]]; then
    if [[ -z "${SPARK_UMA_GUARD_HEAD_IDLE_MIB}" || -z "${SPARK_UMA_GUARD_WORKER_IDLE_MIB}" ]]; then
      error "Fail-closed: both SPARK_UMA_GUARD_HEAD_IDLE_MIB and SPARK_UMA_GUARD_WORKER_IDLE_MIB must be supplied together"
      exit 1
    fi
    pre_head_mib="${SPARK_UMA_GUARD_HEAD_IDLE_MIB}"
    pre_worker_mib="${SPARK_UMA_GUARD_WORKER_IDLE_MIB}"
  elif [[ "${DRY_RUN}" != "1" ]] \
       && docker ps --format '{{.Names}}' 2>/dev/null | grep -qx "${HEAD_CONTAINER}" \
       && worker_docker ps --format '{{.Names}}' 2>/dev/null | grep -qx "${WORKER_CONTAINER}"; then
    if ! check_running_pair_drained; then
      error "Fail-closed: running pair has active/waiting requests or unreachable /metrics; drain traffic before UMA tier reconfiguration"
      exit 1
    fi
    local raw_h raw_w
    if ! raw_h="$(read_node_memavailable_mib head)" || [[ -z "${raw_h}" ]] \
       || ! raw_w="$(read_node_memavailable_mib worker)" || [[ -z "${raw_w}" ]]; then
      error "Fail-closed: unable to read dual-node MemAvailable from running pair"
      exit 1
    fi
    if ! pre_head_mib="$(inspect_running_container_baseline_norm head "${raw_h}")" || [[ -z "${pre_head_mib}" ]] \
       || ! pre_worker_mib="$(inspect_running_container_baseline_norm worker "${raw_w}")" || [[ -z "${pre_worker_mib}" ]]; then
      error "Fail-closed: unable to normalize running container MemAvailable to baseline"
      exit 1
    fi
  elif [[ -f "${SPARK_UMA_GUARD_ATTEST_FILE}" ]]; then
    local attest_pair
    if attest_pair="$(python3 - "${SPARK_UMA_GUARD_ATTEST_FILE}" <<'PY'
import json, pathlib, sys
d = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
h = float(d["head_idle_mib"])
w = float(d["worker_idle_mib"])
print(f"{h:.2f} {w:.2f}")
PY
    2>/dev/null)"; then
      pre_head_mib="${attest_pair%% *}"
      pre_worker_mib="${attest_pair##* }"
    fi
  fi

  if [[ -n "${pre_head_mib}" && -n "${pre_worker_mib}" ]]; then
    if ! evaluate_uma_tier_guard_pair "pre_expansion" "${SPARK_V080_EXPANDED_KV}" "${pre_head_mib}" "${pre_worker_mib}"; then
      exit 1
    fi
    RETAINED_UMA_PRE_HEAD_MIB="${pre_head_mib}"
    RETAINED_UMA_PRE_WORKER_MIB="${pre_worker_mib}"
    UMA_TIER_RESOLVED="1"
    return 0
  fi

  if (( has_any_expansion == 1 )); then
    # Allow `DRY_RUN=1 ./start.sh uma-tier` preview without measured values, but NEVER allow serve/doctor/launch!
    if [[ "${DRY_RUN}" == "1" && "${ACTION:-serve}" == "uma-tier" ]]; then
      LATCHED_UMA_TIER="${norm_expanded_tier}"
      UMA_TIER_RESOLVED="1"
      return 0
    fi
    error "Fail-closed: storage expansion (tier=${SPARK_V080_EXPANDED_KV}, KV_CACHE_GIB=${KV_CACHE_GIB:-auto}, SLRU=${SPARK_ENGRAM_SLRU_BUDGET_MIB} MiB) requires measured dual-node loaded-baseline idle MemAvailable before launch (boot baseline 1.20 GiB/64 MiB and run './start.sh uma-tier --record', or set SPARK_UMA_GUARD_HEAD_IDLE_MIB & SPARK_UMA_GUARD_WORKER_IDLE_MIB)"
    exit 1
  fi

  # Baseline fresh cold boot with SPARK_V071_UMA_TIER_GUARD=1: latch baseline and enforce post-boot 3,916 MiB gate
  LATCHED_UMA_TIER="baseline"
  UMA_TIER_RESOLVED="1"
  info "[UMA-TIER-GUARD] Latched tier=baseline for cold launch; post-boot dual-node idle >= 3916 MiB will be enforced before readiness"
}

read_node_memavailable_mib() {
  local which="$1"
  if [[ "${which}" == "head" ]]; then
    awk '/MemAvailable:/ {printf "%.2f\n", $2 / 1024.0; exit}' /proc/meminfo
  else
    wrun "awk '/MemAvailable:/ {printf \"%.2f\\n\", \$2 / 1024.0; exit}' /proc/meminfo"
  fi
}

teardown_launched_pair_on_guard_failure() {
  LAUNCH_TRANSACTION_ACTIVE="0"
  warn "[UMA-TIER-GUARD] Tearing down newly launched Head & Worker containers due to launch/post-boot failure..."
  stop_memguard_local || true
  stop_memguard_worker || true
  docker stop -t 10 "${HEAD_CONTAINER}" >/dev/null 2>&1 || true
  docker rm -f "${HEAD_CONTAINER}" >/dev/null 2>&1 || true
  worker_docker stop -t 10 "${WORKER_CONTAINER}" >/dev/null 2>&1 || true
  worker_docker rm -f "${WORKER_CONTAINER}" >/dev/null 2>&1 || true
  cleanup_orphan_shm_local || true
  cleanup_orphan_shm_worker || true
  cleanup_followers || true
  rm -f "${PID_FILE}" || true
}

launch_transaction_rollback_on_exit() {
  local rc=$?
  cleanup_followers || true
  if [[ "${LAUNCH_TRANSACTION_ACTIVE:-0}" == "1" ]]; then
    teardown_launched_pair_on_guard_failure || true
  fi
  return "${rc}"
}

verify_deployed_container_tier_node() {
  local which="$1" inspect_json=""
  if [[ "${which}" == "head" ]]; then
    inspect_json="$(docker inspect "${HEAD_CONTAINER}" 2>/dev/null || echo '[]')"
  else
    inspect_json="$(worker_docker inspect "${WORKER_CONTAINER}" 2>/dev/null || echo '[]')"
  fi
  PYTHONPATH="${SCRIPT_DIR}/patches:${PYTHONPATH:-}" python3 - \
    "${LATCHED_UMA_TIER}" \
    "${KV_CACHE_GIB}" \
    "${SPARK_ENGRAM_SLRU_BUDGET_MIB}" \
    "${inspect_json}" <<'PY'
import json, sys
from spark_ds41_trellismx.uma_tier_guard import verify_deployed_tier_matches_latched
latched = sys.argv[1]
exp_kv = sys.argv[2]
exp_slru = int(sys.argv[3])
data = json.loads(sys.argv[4])
if not isinstance(data, list) or not data:
    print("container inspect payload empty", file=sys.stderr)
    sys.exit(1)
cfg = data[0].get("Config") or {}
args = list(cfg.get("Args") or []) + list(cfg.get("Cmd") or [])
kv_bytes = None
for idx, tok in enumerate(args):
    if tok == "--kv-cache-memory-bytes" and idx + 1 < len(args):
        kv_bytes = int(args[idx + 1])
insp_tier = ""
insp_slru = None
for env_line in cfg.get("Env") or []:
    if env_line.startswith("SPARK_LATCHED_UMA_TIER="):
        insp_tier = env_line.split("=", 1)[1]
    elif env_line.startswith("SPARK_ENGRAM_SLRU_BUDGET_MIB="):
        insp_slru = int(env_line.split("=", 1)[1])
ok, msg = verify_deployed_tier_matches_latched(
    latched_tier=latched,
    expected_kv_gib_str=exp_kv,
    expected_slru_mib=exp_slru,
    inspected_tier=insp_tier,
    inspected_kv_bytes=kv_bytes,
    inspected_slru_mib=insp_slru,
)
if not ok:
    print(msg, file=sys.stderr)
    sys.exit(1)
PY
}

check_uma_tier_guard_post_boot() {
  [[ "${SPARK_V071_UMA_TIER_GUARD}" == "1" ]] || return 0
  [[ "${DRY_RUN}" == "1" ]] && return 0
  if ! verify_deployed_container_tier_node head || ! verify_deployed_container_tier_node worker; then
    error "[UMA-TIER-GUARD] Deployed container configuration did not match latched tier=${LATCHED_UMA_TIER}"
    teardown_launched_pair_on_guard_failure
    exit 1
  fi
  local head_mib="" worker_mib=""
  if ! head_mib="$(read_node_memavailable_mib head)" || [[ -z "${head_mib}" ]]; then
    error "[UMA-TIER-GUARD] Failed to read post-boot MemAvailable on head"
    teardown_launched_pair_on_guard_failure
    exit 1
  fi
  if ! worker_mib="$(read_node_memavailable_mib worker)" || [[ -z "${worker_mib}" ]]; then
    error "[UMA-TIER-GUARD] Failed to read post-boot MemAvailable on worker"
    teardown_launched_pair_on_guard_failure
    exit 1
  fi
  if ! evaluate_uma_tier_guard_pair "post_expansion" "${LATCHED_UMA_TIER}" "${head_mib}" "${worker_mib}"; then
    teardown_launched_pair_on_guard_failure
    exit 1
  fi
}

# ---- ConnectX-7 RoCE / L3 TCP-Ring probe helper -----------------------------
check_cx7_rail() {
  local label="$1" head_ip="$2" worker_ip="$3" head_if="$4" worker_if="$5" head_ib="$6" worker_ib="$7"
  if ping -c 1 -W 2 "${worker_ip}" >/dev/null 2>&1; then
    ok "${label}: ${head_ip} <-> ${worker_ip} reachable"
  else
    error "${label}: cannot ping ${worker_ip} — TP=2 ${TRANSPORT_MODE} rendezvous will hang"
    exit 1
  fi

  local hmtu wmtu
  hmtu="$(cat "/sys/class/net/${head_if}/mtu" 2>/dev/null || echo 0)"
  wmtu="$(wrun "cat /sys/class/net/${worker_if}/mtu 2>/dev/null || echo 0")"
  if [[ "${REQUIRE_MTU_9000}" == "1" ]]; then
    if ping -c 1 -W 2 -M do -s 8972 "${worker_ip}" >/dev/null 2>&1; then
      ok "${label}: MTU 9000 verified end-to-end (ping -M do -s 8972)"
    else
      error "${label}: 8972-byte unfragmented ping failed to ${worker_ip} (head MTU=${hmtu}, worker MTU=${wmtu})"
      error "  fix: sudo ip link set ${head_if} mtu 9000 && ssh ${WORKER_SSH} sudo ip link set ${worker_if} mtu 9000"
      exit 1
    fi
    (( hmtu >= 9000 )) || { error "${label}: head ${head_if} MTU=${hmtu} < 9000"; exit 1; }
    (( wmtu >= 9000 )) || { error "${label}: worker ${worker_if} MTU=${wmtu} < 9000"; exit 1; }
  else
    if ping -c 1 -W 2 -M do -s 1472 "${worker_ip}" >/dev/null 2>&1; then
      if [[ "${TRANSPORT_MODE}" == "tcp-ring" ]]; then
        ok "${label}: L3 TCP-Ring MTU verified (ping -M do -s 1472; head MTU=${hmtu}, worker MTU=${wmtu})"
      else
        warn "${label}: REQUIRE_MTU_9000=0 (head MTU=${hmtu}, worker MTU=${wmtu}) — RoCE throughput reduced"
      fi
    else
      error "${label}: 1472-byte unfragmented ping failed to ${worker_ip}"
      exit 1
    fi
  fi

  if [[ "${TRANSPORT_MODE}" == "tcp-ring" ]]; then
    ok "${label}: TRANSPORT_MODE=tcp-ring — skipping ibv_devices RoCE HCA check"
    return 0
  fi

  if ibv_devices 2>/dev/null | grep -qw "${head_ib}"; then
    ok "${label}: head ibv_devices has ${head_ib}"
  else
    error "${label}: head RoCE HCA '${head_ib}' missing from ibv_devices"
    exit 1
  fi
  if wrun "ibv_devices 2>/dev/null | grep -qw '${worker_ib}'"; then
    ok "${label}: worker ibv_devices has ${worker_ib}"
  else
    error "${label}: worker RoCE HCA '${worker_ib}' missing from ibv_devices"
    exit 1
  fi
}

# ---- Strict GB10 / 2x Spark preflight (doctor) ------------------------------
preflight() {
  local mode="${1:-serve}"
  validate_config
  header "Preflight (${mode}, PROFILE=${PROFILE}, TRANSPORT=${TRANSPORT_MODE})"

  if [[ "${DRY_RUN}" == "1" ]]; then
    local ping_sz="8972"
    [[ "${REQUIRE_MTU_9000}" != "1" ]] && ping_sz="1472"
    info "[DRY_RUN] would verify on head & ${WORKER_SSH}:"
    info "  - docker daemon, curl, python3, passwordless SSH"
    info "  - GB10 GPU & UMA >= 110 GiB on both nodes"
    if [[ "${TRANSPORT_MODE}" == "tcp-ring" ]]; then
      info "  - Transport: tcp-ring (L3 200GbE TCP socket ring; NCCL_IB_DISABLE=1, NCCL_NET=Socket, threads=${NCCL_SOCKET_NTHREADS}x${NCCL_NSOCKS_PERTHREAD})"
      info "  - Ring link: ${HEAD_CX7_IP} (${HEAD_CX7_IF}) <-> ${WORKER_CX7_IP} (${WORKER_CX7_IF}), ping -M do -s ${ping_sz} (ibv_devices skipped)"
    else
      info "  - Rail 0 CX7: ${HEAD_CX7_IP} (${HEAD_CX7_IF}/${HEAD_CX7_IB}) <-> ${WORKER_CX7_IP} (${WORKER_CX7_IF}/${WORKER_CX7_IB}), ping -M do -s ${ping_sz}, ibv_devices"
      if [[ -n "${HEAD_CX7_IP_RAIL1}" && -n "${WORKER_CX7_IP_RAIL1}" ]]; then
        info "  - Rail 1 CX7: ${HEAD_CX7_IP_RAIL1} (${HEAD_CX7_IF_RAIL1}/${HEAD_CX7_IB_RAIL1}) <-> ${WORKER_CX7_IP_RAIL1} (${WORKER_CX7_IF_RAIL1}/${WORKER_CX7_IB_RAIL1}), ping -M do -s ${ping_sz}, ibv_devices"
      fi
    fi
    info "  - ulimit -l (enforces Docker --ulimit memlock=-1 --cap-add IPC_LOCK)"
    info "  - hard GB10 container memory cap: --memory ${DOCKER_MEMORY_LIMIT} --memory-swap ${DOCKER_MEMORY_LIMIT}"
    if [[ "${MEMGUARD_ENABLE}" == "1" ]]; then
      info "  - host memguard watchdog (both nodes): debounced (${MEMGUARD_SUSTAINED_POLLS}x) stop if /proc/meminfo MemAvailable < ${MEMGUARD_MIN_AVAIL_MIB} MiB (poll ${MEMGUARD_POLL_SEC}s; boot grace ${MEMGUARD_BOOT_GRACE_SEC}s @ ${MEMGUARD_BOOT_FLOOR_MIB} MiB; panic < ${MEMGUARD_PANIC_FLOOR_MIB} MiB x${MEMGUARD_PANIC_POLLS}; guards GB10 CUDA nvmap cgroup bypass)"
    fi
    info "  - io_uring_disabled == 0 on both hosts + Docker --security-opt seccomp=unconfined"
    info "  - earlyoom inactive on both hosts"
    info "  - GPU clocks & GB10 PMU latch check (clocks.max.graphics / clocks.current.graphics; matched lock ${GPU_LOCK_CLOCK:-unlocked} MHz)"
    ok "[DRY_RUN] preflight plan validated"
    return 0
  fi

  command -v docker  >/dev/null 2>&1 || { error "docker not on PATH"; exit 1; }
  command -v curl    >/dev/null 2>&1 || { error "curl not on PATH"; exit 1; }
  command -v python3 >/dev/null 2>&1 || { error "python3 not on PATH"; exit 1; }
  docker info >/dev/null 2>&1 || { error "Docker daemon unreachable on head"; exit 1; }
  ok "docker + curl + python3 (head)"

  nvidia-smi -L >/dev/null 2>&1 || { error "nvidia-smi failed on head"; exit 1; }
  local hgpu hmem_gib
  hgpu="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
  [[ "${hgpu}" == *"GB10"* ]] || warn "head GPU is '${hgpu}' — recipe targets NVIDIA GB10 (SM121a)"
  ok "head GPU: ${hgpu}"

  hmem_gib=$(( $(awk '/MemTotal/ {print $2}' /proc/meminfo) / 1024 / 1024 ))
  if (( hmem_gib < 110 )); then
    error "head UMA is ${hmem_gib} GiB (< 110 GiB minimum for 2x Spark 1214)"
    exit 1
  fi
  ok "head UMA: ${hmem_gib} GiB"

  wrun "echo ssh-ok" >/dev/null 2>&1 || {
    error "passwordless SSH to worker '${WORKER_SSH}' failed (check ~/.ssh/config or WORKER_SSH)"
    exit 1
  }
  ok "passwordless SSH to worker (${WORKER_SSH})"
  worker_docker info >/dev/null 2>&1 || { error "docker over SSH failed on worker"; exit 1; }
  ok "docker (worker)"

  local wgpu wmem_gib
  wgpu="$(wrun "nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1" || true)"
  [[ "${wgpu}" == *"GB10"* ]] || warn "worker GPU is '${wgpu:-unknown}' — expected NVIDIA GB10"
  ok "worker GPU: ${wgpu:-unknown}"

  wmem_gib="$(wrun "awk '/MemTotal/ {print \$2}' /proc/meminfo")"
  wmem_gib=$(( wmem_gib / 1024 / 1024 ))
  if (( wmem_gib < 110 )); then
    error "worker UMA is ${wmem_gib} GiB (< 110 GiB minimum)"
    exit 1
  fi
  ok "worker UMA: ${wmem_gib} GiB"

  if [[ "${TRANSPORT_MODE}" == "tcp-ring" ]]; then
    check_cx7_rail "TCP-Ring Link" \
      "${HEAD_CX7_IP}" "${WORKER_CX7_IP}" \
      "${HEAD_CX7_IF}" "${WORKER_CX7_IF}" \
      "" ""
  else
    check_cx7_rail "CX7 Rail 0" \
      "${HEAD_CX7_IP}" "${WORKER_CX7_IP}" \
      "${HEAD_CX7_IF}" "${WORKER_CX7_IF}" \
      "${HEAD_CX7_IB}" "${WORKER_CX7_IB}"

    if [[ -n "${HEAD_CX7_IP_RAIL1}" && -n "${WORKER_CX7_IP_RAIL1}" ]]; then
      check_cx7_rail "CX7 Rail 1" \
        "${HEAD_CX7_IP_RAIL1}" "${WORKER_CX7_IP_RAIL1}" \
        "${HEAD_CX7_IF_RAIL1}" "${WORKER_CX7_IF_RAIL1}" \
        "${HEAD_CX7_IB_RAIL1}" "${WORKER_CX7_IB_RAIL1}"
    else
      warn "CX7 Rail 1 unconfigured — running single-rail 200GbE RoCE"
    fi
  fi

  local hul wul
  hul="$(ulimit -l || echo unknown)"
  wul="$(wrun "ulimit -l" || echo unknown)"
  if [[ "${hul}" != "unlimited" || "${wul}" != "unlimited" ]]; then
    warn "host ulimit -l is head=${hul}, worker=${wul} — Docker launch enforces --ulimit memlock=-1 --cap-add IPC_LOCK"
  else
    ok "host ulimit -l unlimited on both nodes (Docker still enforces --ulimit memlock=-1)"
  fi

  local h_uring w_uring
  h_uring="$(cat /proc/sys/kernel/io_uring_disabled 2>/dev/null || echo 0)"
  w_uring="$(wrun "cat /proc/sys/kernel/io_uring_disabled 2>/dev/null || echo 0")"
  if [[ "${h_uring}" != "0" ]]; then
    error "head /proc/sys/kernel/io_uring_disabled=${h_uring} (must be 0 for io_uring Engram/DS41EPK2)"
    exit 1
  fi
  if [[ "${w_uring}" != "0" ]]; then
    error "worker /proc/sys/kernel/io_uring_disabled=${w_uring} (must be 0)"
    exit 1
  fi
  ok "io_uring enabled on both hosts (Docker launch enforces --security-opt seccomp=unconfined)"

  if systemctl is-active --quiet earlyoom 2>/dev/null; then
    error "earlyoom is ACTIVE on head — disable it (sudo systemctl disable --now earlyoom)"
    exit 1
  fi
  if wrun "systemctl is-active --quiet earlyoom 2>/dev/null"; then
    error "earlyoom is ACTIVE on worker — disable it (sudo systemctl disable --now earlyoom)"
    exit 1
  fi
  ok "earlyoom inactive on both nodes"

  local hclk_line wclk_line hclk_max hclk wclk_max wclk
  hclk_line="$(nvidia-smi --query-gpu=clocks.max.graphics,clocks.current.graphics --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')"
  wclk_line="$(wrun "nvidia-smi --query-gpu=clocks.max.graphics,clocks.current.graphics --format=csv,noheader,nounits 2>/dev/null | head -1" | tr -d ' ' || echo '0,0')"
  hclk_max="${hclk_line%%,*}"; hclk="${hclk_line#*,}"
  wclk_max="${wclk_line%%,*}"; wclk="${wclk_line#*,}"
  [[ "${hclk_max}" =~ ^[0-9]+$ ]] || hclk_max=0
  [[ "${hclk}"     =~ ^[0-9]+$ ]] || hclk=0
  [[ "${wclk_max}" =~ ^[0-9]+$ ]] || wclk_max=0
  [[ "${wclk}"     =~ ^[0-9]+$ ]] || wclk=0
  if (( (hclk_max > 0 && hclk_max < 1000) || (hclk > 0 && hclk < 1000) )); then
    warn "head GPU graphics clock is ${hclk} MHz (max ${hclk_max} MHz) — if latched at ~637 MHz / ~16W under load, a soft 'sudo reboot' or 'nvidia-smi -rgc' will NOT clear the GB10 Embedded Controller (EC) latch; power off and unplug AC/USB-C power for ~60s to drain the EC"
  fi
  if (( (wclk_max > 0 && wclk_max < 1000) || (wclk > 0 && wclk < 1000) )); then
    warn "worker GPU graphics clock is ${wclk} MHz (max ${wclk_max} MHz) — if latched at ~637 MHz / ~16W under load, a soft 'sudo reboot' or 'nvidia-smi -rgc' will NOT clear the GB10 Embedded Controller (EC) latch; power off and unplug AC/USB-C power for ~60s to drain the EC"
  fi
  if [[ -n "${GPU_LOCK_CLOCK}" ]]; then
    ok "GPU clocks: head=${hclk}/${hclk_max} MHz, worker=${wclk}/${wclk_max} MHz (serve locks matched 0,${GPU_LOCK_CLOCK} MHz)"
  else
    warn "GPU_LOCK_CLOCK empty (head=${hclk}/${hclk_max} MHz, worker=${wclk}/${wclk_max} MHz)"
  fi

  local hfree wfree need_gib=50
  if [[ "${mode}" == "download" ]]; then
    need_gib=520
  elif [[ "${mode}" == "quantize" ]]; then
    need_gib=220
  elif [[ "${mode}" == "pack" ]]; then
    need_gib=260
  fi
  mkdir -p "$(dirname "${MODEL_DIR}")"
  hfree=$(( $(df -Pk "$(dirname "${MODEL_DIR}")" | awk 'NR==2 {print $4}') / 1024 / 1024 ))
  wfree="$(wrun "mkdir -p '$(dirname "${WORKER_MODEL_DIR}")' && df -Pk '$(dirname "${WORKER_MODEL_DIR}")'" | awk 'NR==2 {print $4}')"
  wfree=$(( wfree / 1024 / 1024 ))
  if [[ "${mode}" != "serve" ]]; then
    (( hfree >= need_gib )) || warn "head free disk ${hfree} GiB < recommended ${need_gib} GiB for ${mode}"
    (( wfree >= need_gib )) || warn "worker free disk ${wfree} GiB < recommended ${need_gib} GiB for ${mode}"
  fi
  ok "disk free: head=${hfree} GiB, worker=${wfree} GiB"

  if [[ "${mode}" == "serve" ]]; then
    if (exec 3<>"/dev/tcp/127.0.0.1/${PORT}") >/dev/null 2>&1; then
      error "port ${PORT} already in use on head — run './start.sh stop' first or override PORT"
      exit 1
    fi
    if (exec 3<>"/dev/tcp/127.0.0.1/${DIST_PORT}") >/dev/null 2>&1; then
      warn "rendezvous port ${DIST_PORT} in use on head — override DIST_PORT if needed"
    fi
    ok "head ports ${PORT} (API) and ${DIST_PORT} (rendezvous) available"
  fi
}

# ---- Clock locking helper ---------------------------------------------------
apply_clock_lock() {
  [[ -n "${GPU_LOCK_CLOCK}" ]] || return 0
  header "GPU Clock Lock (matched ${GPU_LOCK_CLOCK} MHz)"
  if [[ "${DRY_RUN}" == "1" ]]; then
    info "[DRY_RUN] head:   sudo -n nvidia-smi -lgc 0,${GPU_LOCK_CLOCK}"
    info "[DRY_RUN] worker: ssh ${WORKER_SSH} sudo -n nvidia-smi -lgc 0,${GPU_LOCK_CLOCK}"
    return 0
  fi
  if sudo -n nvidia-smi -lgc "0,${GPU_LOCK_CLOCK}" >/dev/null 2>&1; then
    ok "head GPU clock locked to 0,${GPU_LOCK_CLOCK} MHz"
  else
    warn "head clock lock skipped (needs passwordless sudo nvidia-smi -lgc)"
  fi
  if wrun "sudo -n nvidia-smi -lgc 0,${GPU_LOCK_CLOCK} >/dev/null 2>&1"; then
    ok "worker GPU clock locked to 0,${GPU_LOCK_CLOCK} MHz"
  else
    warn "worker clock lock skipped (needs passwordless sudo nvidia-smi -lgc)"
  fi
}

# ---- Engine CLI & Docker env assembly ---------------------------------------
build_vllm_args() {
  local trellismx_container_path="/models/trellismx"
  local pack_container_path="/models/epk2"

  # Parse SERVED_MODEL_ALIASES (comma-separated) into space-separated --served-model-name args
  local aliases=()
  local alias_item
  local old_ifs="${IFS}"
  IFS=','
  for alias_item in ${SERVED_MODEL_ALIASES}; do
    alias_item="${alias_item#"${alias_item%%[![:space:]]*}"}"
    alias_item="${alias_item%"${alias_item##*[![:space:]]}"}"
    [[ -n "${alias_item}" ]] && aliases+=("${alias_item}")
  done
  IFS="${old_ifs}"
  if [[ "${#aliases[@]}" -eq 0 ]]; then
    aliases=("${SERVED_MODEL_NAME}")
  fi

  local compilation_json
  if [[ -n "${CUDAGRAPH_CAPTURE_SIZES}" ]]; then
    compilation_json="{\"cudagraph_mode\":\"${CUDAGRAPH_MODE}\",\"cudagraph_capture_sizes\":[${CUDAGRAPH_CAPTURE_SIZES}],\"max_cudagraph_capture_size\":${MAX_CUDAGRAPH_CAPTURE_SIZE}}"
  else
    compilation_json="{\"cudagraph_mode\":\"${CUDAGRAPH_MODE}\",\"max_cudagraph_capture_size\":${MAX_CUDAGRAPH_CAPTURE_SIZE}}"
  fi

  VLLM_ARGS=(
    --served-model-name "${aliases[@]}"
    --trust-remote-code
    --tensor-parallel-size "${TP_SIZE}"
    --distributed-executor-backend mp
    --load-format direct
    --dtype bfloat16
    --attention-backend TILELANG
    --linear-backend tilelang
    --moe-backend tilelang
    --block-size 256
    --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}"
    --max-model-len "${MAX_MODEL_LEN}"
    --max-num-seqs "${MAX_NUM_SEQS}"
    --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}"
    --prefix-cache-retention-interval 8192
    --enable-prompt-tokens-details
    --enable-chunked-prefill
    --async-scheduling
    --no-scheduler-reserve-full-isl
    --no-enable-flashinfer-autotune
    --mm-processor-cache-gb 0
    --renderer-num-workers 1
    --generation-config vllm
    --jit-monitor-mode off
    --compilation-config "${compilation_json}"
    --tokenizer-mode "${TOKENIZER_MODE}"
    --tool-call-parser "${TOOL_CALL_PARSER}"
    --reasoning-parser "${REASONING_PARSER}"
    --enable-auto-tool-choice
    --host "${HOST_BIND}"
    --port "${PORT}"
  )

  if (( LONG_PREFILL_TOKEN_THRESHOLD > 0 )); then
    VLLM_ARGS+=(--long-prefill-token-threshold "${LONG_PREFILL_TOKEN_THRESHOLD}")
  fi

  if [[ "${SPARK_SCHEDULER_POLICY}" == "priority" ]]; then
    VLLM_ARGS+=(--scheduling-policy priority)
  fi

  if [[ "${ENABLE_V05_ADDITIONAL_CONFIG}" == "1" ]]; then
    local additional_json
    additional_json="$(python3 - \
      "${SPARK_DS41F_DISPLAY_CARVEOUT_WEIGHTS}" \
      "${ENABLE_DRAFT_QUANTIZATION}" \
      "${SPARK_DS41F_DSPARK_DEAD_ROWS_TAU}" \
      "${ENABLE_CED_PREFIX_EXTEND}" \
      "${ENABLE_PREFILL_LAYER_SEGMENTS}" \
      "${PREFILL_LAYER_SEGMENTS_MIN_TOKENS}" \
      "${ENABLE_L2_PREFETCH_CONFIG}" \
      "${ENABLE_SINK_V2}" <<'PY'
import json, sys
cfg = {
    "display_carveout_weights": bool(int(sys.argv[1])),
    "draft_quantization": bool(int(sys.argv[2])),
    "dead_rows_tau": float(sys.argv[3]),
}
if int(sys.argv[4]):
    cfg["ced"] = {"prefix_extend": True, "replay_window": 128}
if int(sys.argv[5]):
    cfg["scheduler"] = {
        "idle_burst_coalesce_ms": 20,
        "idle_burst_quiet_ms": 0.4,
        "late_admission_layer": 30,
        "prefill_layer_segments": {
            "enabled": True,
            "min_tokens": int(sys.argv[6]),
            "boundaries": list(range(2, 40, 2)),
            "max_interleave_steps": 1,
        },
    }
if int(sys.argv[7]):
    cfg["l2_prefetch"] = {
        "enabled": True,
        "wo_mb": 18,
        "ffn_mb": 15,
        "next_mb": 15,
        "grid": 4,
        "wo_bands": "17-32=12",
    }
if int(sys.argv[8]):
    cfg["sink"] = {
        "enabled": True,
        "threshold": 70000.0,
        "low_threshold": 40000.0,
        "bos_cos_threshold": 0.7,
    }
print(json.dumps(cfg, separators=(",", ":")))
PY
)"
    VLLM_ARGS+=(--additional-config "${additional_json}")
  fi

  if [[ -n "${KV_CACHE_GIB}" ]]; then
    local kv_cache_bytes
    kv_cache_bytes="$(python3 -c 'import sys; print(int(float(sys.argv[1]) * (1024 ** 3)))' "${KV_CACHE_GIB}")"
    VLLM_ARGS+=(--kv-cache-memory-bytes "${kv_cache_bytes}")
  fi

  # SchedulerConfig forbids combining --prefill-yield with --max-parallel-prefills > 1
  if [[ -n "${MAX_PARALLEL_PREFILLS}" && "${MAX_PARALLEL_PREFILLS}" -gt 1 ]]; then
    VLLM_ARGS+=(--max-parallel-prefills "${MAX_PARALLEL_PREFILLS}")
  else
    VLLM_ARGS+=(--prefill-yield short --prefill-yield-limit-s 10)
  fi

  if [[ "${TRANSPORT_MODE}" == "tcp-ring" ]]; then
    VLLM_ARGS+=(--disable-custom-all-reduce)
  fi

  if [[ "${ENABLE_PREFIX_CACHING}" == "1" ]]; then
    VLLM_ARGS+=(--enable-prefix-caching)
  else
    VLLM_ARGS+=(--no-enable-prefix-caching)
  fi

  if [[ "${DSPARK_MODE}" != "off" ]]; then
    local adaptive_ver="false"
    [[ "${DSPARK_MODE}" == "adaptive" ]] && adaptive_ver="true"
    VLLM_ARGS+=(
      --speculative-config
      "{\"method\":\"dspark\",\"num_speculative_tokens\":${DSPARK_BLOCK_SIZE},\"draft_tensor_parallel_size\":${TP_SIZE},\"attention_backend\":\"TILELANG\",\"draft_sample_method\":\"greedy\",\"rejection_sample_method\":\"block\",\"enable_adaptive_verification\":${adaptive_ver},\"adaptive_verification_row_cost\":${ADAPTIVE_VERIFICATION_ROW_COST},\"adaptive_verification_single_req_row_cost_scale\":${ADAPTIVE_VERIFICATION_C1_SCALE},\"copy_drafts_max_drafts\":${COPY_DRAFTS_MAX_DRAFTS}}"
    )
  fi

  if [[ "${ENGRAM_NVME_DIRECT}" == "1" ]]; then
    VLLM_ARGS+=(
      --engram-config
      '{"table_memory":"disk","disk_resident_scales":false,"projection_tp":true}'
    )
  fi

  if [[ "${KV_NVME_ENABLE}" == "1" ]]; then
    local kv_cap_bytes kv_crc_bool
    kv_cap_bytes="$(python3 -c 'import sys; print(int(sys.argv[1]) * (1024 ** 3))' "${KV_NVME_CAPACITY_GIB}")"
    kv_crc_bool="true"
    [[ "${KV_NVME_VERIFY_CRC}" == "0" ]] && kv_crc_bool="false"
    VLLM_ARGS+=(
      --kv-transfer-config
      "{\"kv_connector\":\"OffloadingConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"spec_name\":\"${KV_NVME_SPEC_NAME}\",\"spec_module_path\":\"spark_ds41_trellismx.nvme_kv_connector\",\"ring_path\":\"/var/cache/deepseek-kv/kv_ring.bin\",\"capacity_bytes\":${kv_cap_bytes},\"blocks_per_chunk\":1,\"queue_depth\":${KV_NVME_QUEUE_DEPTH},\"direct\":true,\"verify_crc\":${kv_crc_bool},\"register_cuda\":true}}"
    )
  fi

  if [[ "${ENABLE_VISION}" == "0" ]]; then
    VLLM_ARGS+=(--language-model-only)
  fi

  if [[ -n "${API_KEY}" ]]; then
    VLLM_ARGS+=(--api-key "${API_KEY}")
  fi

  if [[ "${PROFILE}" == "ram-3.14bpw" || "${PROFILE}" == "ram-3.04bpw" ]]; then
    VLLM_ARGS+=(--trellismx-dir "${trellismx_container_path}")
  elif [[ -d "${EXPERT_PACK_DIR}" || "${DRY_RUN}" == "1" ]]; then
    VLLM_ARGS+=(--expert-pack-dir "${pack_container_path}")
  fi

  local extra=()
  if [[ -n "${EXTRA_ARGS}" ]]; then
    read -ra extra <<< "${EXTRA_ARGS}"
    VLLM_ARGS+=(${extra[@]+"${extra[@]}"})
  fi
  VLLM_ARGS_BUILT=1
}

build_common_docker_env_args() {
  COMMON_DOCKER_ENV=(
    -e "PROFILE=${PROFILE}"
    -e "TRANSPORT_MODE=${TRANSPORT_MODE}"
  )
  if [[ "${TRANSPORT_MODE}" == "tcp-ring" ]]; then
    COMMON_DOCKER_ENV+=(
      -e "NCCL_IB_DISABLE=1"
      -e "NCCL_NET=Socket"
      -e "NCCL_NET_PLUGIN=none"
      -e "NCCL_RUNTIME_CONNECT=0"
      -e "NCCL_ALGO=Ring"
      -e "NCCL_PROTO=^LL128"
      -e "NCCL_MIN_NCHANNELS=1"
      -e "NCCL_MAX_NCHANNELS=4"
      -e "NCCL_BUFFSIZE=${NCCL_BUFFSIZE}"
      -e "NCCL_SOCKET_NTHREADS=${NCCL_SOCKET_NTHREADS}"
      -e "NCCL_NSOCKS_PERTHREAD=${NCCL_NSOCKS_PERTHREAD}"
      -e "NCCL_NVLS_ENABLE=${NCCL_NVLS_ENABLE}"
      -e "NCCL_CUMEM_ENABLE=${NCCL_CUMEM_ENABLE}"
      -e "NCCL_IGNORE_CPU_AFFINITY=1"
      -e "NCCL_DEBUG=${NCCL_DEBUG}"
      -e "VLLM_SHARE_PYNCCL_COMMS=1"
      -e "VLLM_ENABLE_ROCE_ALLREDUCE=0"
    )
  else
    COMMON_DOCKER_ENV+=(
      -e "NCCL_IB_DISABLE=0"
      -e "NCCL_IB_ADDR_FAMILY=AF_INET"
      -e "NCCL_IB_ROCE_VERSION_NUM=2"
      -e "NCCL_IB_MERGE_NICS=1"
      -e "NCCL_IB_SUBNET_AWARE_ROUTING=1"
      -e "NCCL_NET=IB"
      -e "NCCL_NET_PLUGIN=none"
      -e "NCCL_ALGO=Ring"
      -e "NCCL_PROTO=^LL128"
      -e "NCCL_MIN_NCHANNELS=6"
      -e "NCCL_MAX_NCHANNELS=6"
      -e "NCCL_BUFFSIZE=${NCCL_BUFFSIZE}"
      -e "NCCL_P2P_DISABLE=1"
      -e "NCCL_SHM_DISABLE=1"
      -e "NCCL_COLLNET_ENABLE=0"
      -e "NCCL_GIN_ENABLE=0"
      -e "NCCL_MNNVL_ENABLE=0"
      -e "NCCL_PAT_ENABLE=0"
      -e "NCCL_RMA_DISABLE=1"
      -e "NCCL_RUNTIME_CONNECT=1"
      -e "NCCL_PROXY_CPUSET=0-4"
      -e "NCCL_NVLS_ENABLE=${NCCL_NVLS_ENABLE}"
      -e "NCCL_CUMEM_ENABLE=${NCCL_CUMEM_ENABLE}"
      -e "NCCL_CROSS_NIC=${NCCL_CROSS_NIC}"
      -e "NCCL_IGNORE_CPU_AFFINITY=1"
      -e "NCCL_DEBUG=${NCCL_DEBUG}"
      -e "VLLM_SHARE_PYNCCL_COMMS=1"
      -e "VLLM_ENABLE_PCIE_ALLREDUCE=0"
      -e "VLLM_ENABLE_ROCE_ALLREDUCE=${VLLM_ENABLE_ROCE_ALLREDUCE}"
      -e "SPARKNET_ROCE_TOPOLOGY=direct"
      -e "SPARKNET_ROCE_TIMEOUT_MS=${SPARKNET_ROCE_TIMEOUT_MS}"
      -e "SPARKNET_ROCE_ALLREDUCE_DISPATCH_MAX_BYTES=2097152"
      -e "SPARKNET_ROCE_ALLGATHER_MAX_BYTES=4194304"
      -e "SPARKNET_ROCE_HOST_WAKE=1"
      -e "SPARKNET_ROCE_IDLE_SPIN_MS=25"
      -e "SPARKNET_ROCE_PREFILL_POLL_BUSY=1"
      -e "SPARKNET_ROCE_PROXY_CPU=big"
    )
    if [[ "${ENABLE_DIRECT_MESH}" == "1" ]]; then
      COMMON_DOCKER_ENV+=(
        -e "VLLM_DISABLE_PYNCCL=1"
        -e "SPARKNET_ROCE_DIRECT_MESH_MB=${SPARKNET_ROCE_DIRECT_MESH_MB}"
        -e "SPARKNET_ROCE_ALLREDUCE_CAPACITY_BYTES=4194304"
        -e "SPARKNET_ROCE_MAX_COLLECTIVE_BYTES=16777216"
      )
    else
      COMMON_DOCKER_ENV+=(
        -e "VLLM_DISABLE_PYNCCL=0"
        -e "SPARKNET_ROCE_ALLREDUCE_CAPACITY_BYTES=2097152"
        -e "SPARKNET_ROCE_MAX_COLLECTIVE_BYTES=4194304"
      )
    fi
    if [[ -n "${ROCE_GID_INDEX}" ]]; then
      COMMON_DOCKER_ENV+=(-e "NCCL_IB_GID_INDEX=${ROCE_GID_INDEX}")
    fi
  fi
  COMMON_DOCKER_ENV+=(
    -e "TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST}"
    -e "FLASHINFER_CUDA_ARCH_LIST=${FLASHINFER_CUDA_ARCH_LIST}"
    -e "VLLM_ALLOW_LONG_MAX_MODEL_LEN=1"
    -e "VLLM_L2_PREFETCH_KERNELS=tilelang"
    -e "VLLM_L2_PREFETCH_GRID=2"
    -e "VLLM_DS41_L2_PREFETCH_FFN_MB=12"
    -e "VLLM_DS41_L2_PREFETCH_NEXT_MB=12"
    -e "VLLM_DS41_L2_PREFETCH_WO_MB=15"
    -e "VLLM_DS41_L2_PREFETCH_WO_BANDS=17-32=12"
    -e "VLLM_DS41_HEAD_DTYPE=float32"
    -e "SPARK_DS41F_DSPARK_MAIN_PROJ_TP=1"
    -e "SPARK_DS41F_DSPARK_VOCAB_PARALLEL=1"
    -e "SPARK_DS41F_DSPARK_DEAD_ROWS_TAU=${SPARK_DS41F_DSPARK_DEAD_ROWS_TAU}"
    -e "SPARK_HEADLESS_INLINE_CORE=${SPARK_HEADLESS_INLINE_CORE}"
    -e "VLLM_LATE_ADMISSION_LAYER=30"
    -e "PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.6"
    -e "MALLOC_ARENA_MAX=2"
    -e "MALLOC_MMAP_THRESHOLD_=1048576"
    -e "CUDA_DEVICE_MAX_CONNECTIONS=32"
    -e "OMP_NUM_THREADS=${OMP_NUM_THREADS}"
    -e "OMP_WAIT_POLICY=${OMP_WAIT_POLICY}"
    -e "GOMP_SPINCOUNT=${GOMP_SPINCOUNT}"
    -e "SAFETENSORS_FAST_GPU=1"
    -e "B12X_P8_UNIFORM_GEN2=${B12X_P8_UNIFORM_GEN2}"
    -e "B12X_P8_FC1_PREFILL_CTAS_PER_SM=${B12X_P8_FC1_PREFILL_CTAS_PER_SM}"
    -e "B12X_P8_SELECT_TILE_M32_MAX=${B12X_P8_SELECT_TILE_M32_MAX}"
    -e "SPARK_LM_HEAD_FP8=${SPARK_LM_HEAD_FP8}"
    -e "SPARK_ENGRAM_SLRU=${SPARK_ENGRAM_SLRU}"
    -e "SPARK_ENGRAM_SLRU_BUDGET_MIB=${SPARK_ENGRAM_SLRU_BUDGET_MIB}"
    -e "SPARK_ENGRAM_EARLY_PREFETCH=${SPARK_ENGRAM_EARLY_PREFETCH}"
    -e "SPARK_WORKSPACE_FLOOR_MIB=${SPARK_WORKSPACE_FLOOR_MIB}"
    -e "SPARK_DS41_CP_ASYNC_CACHE_HINT=${SPARK_DS41_CP_ASYNC_CACHE_HINT}"
    -e "SPARK_TRELLISMX_OVERLAP_SHARED=${SPARK_TRELLISMX_OVERLAP_SHARED}"
    -e "SPARK_TRELLISMX_FUSED_SP_DEQUANT=${SPARK_TRELLISMX_FUSED_SP_DEQUANT}"
    -e "SPARK_TRELLISMX_ALIAS_SHARED_OUT=${SPARK_TRELLISMX_ALIAS_SHARED_OUT}"
    -e "SPARK_TRELLISMX_AB_FFN=${SPARK_TRELLISMX_AB_FFN}"
    -e "SPARK_DSPARK_CHAINED=${SPARK_DSPARK_CHAINED}"
    -e "SPARK_CROSS_SESSION_COPY=${SPARK_CROSS_SESSION_COPY}"
    -e "SPARK_CROSS_SESSION_QHASH=${SPARK_CROSS_SESSION_QHASH}"
    -e "SPARK_CROSS_SESSION_NONGREEDY=${SPARK_CROSS_SESSION_NONGREEDY}"
    -e "SPARK_CROSS_SESSION_INDEX_PROMPTS=${SPARK_CROSS_SESSION_INDEX_PROMPTS}"
    -e "SPARK_CROSS_SESSION_INDEX_PROMPT_MAX_TOKENS=${SPARK_CROSS_SESSION_INDEX_PROMPT_MAX_TOKENS}"
    -e "SPARK_CROSS_SESSION_MAX_ENTRIES=${SPARK_CROSS_SESSION_MAX_ENTRIES}"
    -e "SPARK_RECALL_SINGLE_TENANT=${SPARK_RECALL_SINGLE_TENANT}"
    -e "SPARK_EXPERT_BUDGET=${SPARK_EXPERT_BUDGET}"
    -e "SPARK_EXPERT_BUDGET_P=${SPARK_EXPERT_BUDGET_P}"
    -e "SPARK_EXPERT_BUDGET_KCAP=${SPARK_EXPERT_BUDGET_KCAP}"
    -e "SPARK_EXPERT_BUDGET_MAX_M=${SPARK_EXPERT_BUDGET_MAX_M}"
    -e "SPARK_ATTACH_DIR=/tmp/spark-ds41-attach"
    -e "VLLM_DS41_EXPERT_SLOTS=${VLLM_DS41_EXPERT_SLOTS}"
    -e "VLLM_USE_BREAKABLE_CUDAGRAPH=${VLLM_USE_BREAKABLE_CUDAGRAPH}"
    -e "MAX_CUDAGRAPH_CAPTURE_SIZE=${MAX_CUDAGRAPH_CAPTURE_SIZE}"
    -e "SPARK_DS41F_DISPLAY_CARVEOUT_WEIGHTS=${SPARK_DS41F_DISPLAY_CARVEOUT_WEIGHTS}"
    -e "VLLM_DS41_PACKED_BF16_LM_HEAD=${VLLM_DS41_PACKED_BF16_LM_HEAD}"
    -e "SPARK_DS41F_ENGRAM_PACKED_DIR=${SPARK_DS41F_ENGRAM_PACKED_DIR}"
    -e "VLLM_CUDA_PREALLOC_POOL_MIB=${VLLM_CUDA_PREALLOC_POOL_MIB}"
    -e "NATIVE_MXFP4_LAYERS=${NATIVE_MXFP4_LAYERS}"
    -e "ADAPTIVE_VERIFICATION_ROW_COST=${ADAPTIVE_VERIFICATION_ROW_COST}"
    -e "COPY_DRAFTS_MAX_DRAFTS=${COPY_DRAFTS_MAX_DRAFTS}"
    -e "FLASHINFER_DISABLE_TRTLLM_SPARSE_SM121=1"
    -e "ENABLE_1214_ENCODING_PATCH=${ENABLE_1214_ENCODING_PATCH}"
    -e "VLLM_DSV41_STRUCTURAL_DSML=${VLLM_DSV41_STRUCTURAL_DSML}"
    -e "ENC_PIN_RATIO=${ENC_PIN_RATIO}"
    -e "ENABLE_E8M0_LUT2=${ENABLE_E8M0_LUT2}"
    -e "ENABLE_TWO_WAVE_MOE=${ENABLE_TWO_WAVE_MOE}"
    -e "ENABLE_L1_STREAM_RING=${ENABLE_L1_STREAM_RING}"
    -e "DSPARK_MODE=${DSPARK_MODE}"
    -e "DSPARK_BLOCK_SIZE=${DSPARK_BLOCK_SIZE}"
    -e "NVME_URING_QD=${NVME_URING_QD}"
    -e "HF_HUB_OFFLINE=1"
    -e "TRANSFORMERS_OFFLINE=1"
    -e "TRITON_CACHE_DIR=/root/.triton"
    -e "FLASHINFER_CACHE_DIR=/root/.cache/flashinfer"
    -e "TILELANG_CACHE_DIR=/cache/jit/tilelang"
    -e "CUDA_CACHE_PATH=/cache/jit/cuda"
    -e "VLLM_CACHE_DIR=/cache/jit/vllm"
    -e "VLLM_CACHE_ROOT=/cache/jit/vllm"
    -e "XDG_CACHE_HOME=/cache/jit/xdg"
  )
  if [[ "${PROFILE}" == "ram-3.14bpw" || "${PROFILE}" == "ram-3.04bpw" ]]; then
    COMMON_DOCKER_ENV+=(
      -e "SPARK_TRELLISMX_DIR=/models/trellismx"
      -e "SPARK_TRELLISMX_MTP=${SPARK_TRELLISMX_MTP}"
      -e "SPARK_TRELLISMX_CSF_INLINE_SCALES=${SPARK_TRELLISMX_CSF_INLINE_SCALES}"
      -e "SPARK_TRELLISMX_GROUPED_TILE_M=${SPARK_TRELLISMX_GROUPED_TILE_M}"
      -e "SPARK_TRELLISMX_PREFILL_CHUNK=${SPARK_TRELLISMX_PREFILL_CHUNK}"
      -e "SPARK_TRELLISMX_RP2_DIRECT_MAX_TOKENS=${SPARK_TRELLISMX_RP2_DIRECT_MAX_TOKENS}"
    )
    if [[ -n "${SPARK_TRELLISMX_MAC_OVERRIDE}" ]]; then
      COMMON_DOCKER_ENV+=(-e "SPARK_TRELLISMX_MAC_OVERRIDE=${SPARK_TRELLISMX_MAC_OVERRIDE}")
    fi
  fi
  if [[ -n "${VLLM_DP_MASTER_IP}" ]]; then
    COMMON_DOCKER_ENV+=(-e "VLLM_DP_MASTER_IP=${VLLM_DP_MASTER_IP}")
  elif [[ "${APISERVER_MODE}" == "offnode" ]]; then
    COMMON_DOCKER_ENV+=(-e "VLLM_DP_MASTER_IP=${HEAD_CX7_IP}")
  fi
  if [[ -n "${SPARK_REPLICA_ID}" ]]; then
    COMMON_DOCKER_ENV+=(-e "SPARK_REPLICA_ID=${SPARK_REPLICA_ID}")
  fi
  if [[ -n "${SPARK_KV_PEER_URLS}" ]]; then
    COMMON_DOCKER_ENV+=(-e "SPARK_KV_PEER_URLS=${SPARK_KV_PEER_URLS}")
  fi
  if [[ -n "${SPARK_KV_PEER_API_KEY}" ]]; then
    COMMON_DOCKER_ENV+=(-e "SPARK_KV_PEER_API_KEY=${SPARK_KV_PEER_API_KEY}")
  fi
  if [[ -n "${SPARK_KV_PEER_TIMEOUT_S}" ]]; then
    COMMON_DOCKER_ENV+=(-e "SPARK_KV_PEER_TIMEOUT_S=${SPARK_KV_PEER_TIMEOUT_S}")
  fi
  if [[ -n "${SPARK_KV_PEER_ASYNC_LOOKUP}" ]]; then
    COMMON_DOCKER_ENV+=(-e "SPARK_KV_PEER_ASYNC_LOOKUP=${SPARK_KV_PEER_ASYNC_LOOKUP}")
  fi
  if [[ -n "${SPARK_KV_PEER_PROBE_DEADLINE_MS}" ]]; then
    COMMON_DOCKER_ENV+=(-e "SPARK_KV_PEER_PROBE_DEADLINE_MS=${SPARK_KV_PEER_PROBE_DEADLINE_MS}")
  fi
  if [[ -n "${SPARK_NVME_KV_INDEX_MAX_INTERVAL_S}" ]]; then
    COMMON_DOCKER_ENV+=(-e "SPARK_NVME_KV_INDEX_MAX_INTERVAL_S=${SPARK_NVME_KV_INDEX_MAX_INTERVAL_S}")
  fi
  if [[ -n "${SPARK_SINK_REQUEST_ERROR_GUARD}" ]]; then
    COMMON_DOCKER_ENV+=(-e "SPARK_SINK_REQUEST_ERROR_GUARD=${SPARK_SINK_REQUEST_ERROR_GUARD}")
  fi
  if [[ -n "${SPARK_ATTACH_REPORT_URL}" ]]; then
    COMMON_DOCKER_ENV+=(-e "SPARK_ATTACH_REPORT_URL=${SPARK_ATTACH_REPORT_URL}")
  fi
  if [[ -n "${SPARK_STATUS_API_KEY}" ]]; then
    COMMON_DOCKER_ENV+=(-e "SPARK_STATUS_API_KEY=${SPARK_STATUS_API_KEY}")
  fi
  if [[ -n "${SPARK_DS41F_UTILITY_DEAD_ROWS}" ]]; then
    COMMON_DOCKER_ENV+=(-e "SPARK_DS41F_UTILITY_DEAD_ROWS=${SPARK_DS41F_UTILITY_DEAD_ROWS}")
  fi
  if [[ -n "${SPARK_DS41F_C1_ROW_COST_SCALE}" ]]; then
    COMMON_DOCKER_ENV+=(-e "SPARK_DS41F_C1_ROW_COST_SCALE=${SPARK_DS41F_C1_ROW_COST_SCALE}")
  fi
  if [[ -n "${DSPARK_ADAPTIVE_ROW_COST}" ]]; then
    COMMON_DOCKER_ENV+=(-e "DSPARK_ADAPTIVE_ROW_COST=${DSPARK_ADAPTIVE_ROW_COST}")
  fi
  if [[ -n "${SPARK_RECALL_RELAY_URL}" ]]; then
    COMMON_DOCKER_ENV+=(-e "SPARK_RECALL_RELAY_URL=${SPARK_RECALL_RELAY_URL}")
  fi
  if [[ -n "${SPARK_SPARSE_CUDAGRAPH_BUCKETS}" ]]; then
    COMMON_DOCKER_ENV+=(-e "SPARK_SPARSE_CUDAGRAPH_BUCKETS=${SPARK_SPARSE_CUDAGRAPH_BUCKETS}")
  fi
  for opt_v080_env in SPARK_V071_MAX_PRIORITY_YIELD_STREAK SPARK_V071_FG_CONTROL_TIE_WAIT_S SPARK_TENANT_ID SPARK_V080_KVPEER_STRIPES; do
    if [[ -n "${!opt_v080_env:-}" ]]; then
      COMMON_DOCKER_ENV+=(-e "${opt_v080_env}=${!opt_v080_env}")
    fi
  done
  COMMON_DOCKER_ENV+=(
    -e "SPARK_TRELLISMX_DIRECT_ROCE=${SPARK_TRELLISMX_DIRECT_ROCE}"
    -e "SPARK_TRELLISMX_BANDED_SP=${SPARK_TRELLISMX_BANDED_SP}"
    -e "SPARK_TRELLISMX_BANDED_SP_BANDS=${SPARK_TRELLISMX_BANDED_SP_BANDS}"
    -e "SPARK_TRELLISMX_PREPACK_SP=${SPARK_TRELLISMX_PREPACK_SP}"
    -e "SPARK_P8_ROCE_PDL=${SPARK_P8_ROCE_PDL}"
    -e "SPARK_DYNAMIC_MIXED_PREFILL=${SPARK_DYNAMIC_MIXED_PREFILL}"
    -e "SPARK_MIXED_PREFILL_CHUNK=${SPARK_MIXED_PREFILL_CHUNK}"
    -e "SPARK_MIXED_PREFILL_HIGH_C=${SPARK_MIXED_PREFILL_HIGH_C}"
    -e "SPARK_MIXED_PREFILL_CHUNK_HIGH_C=${SPARK_MIXED_PREFILL_CHUNK_HIGH_C}"
    -e "SPARK_SHORT_INDEXER_SKIP=${SPARK_SHORT_INDEXER_SKIP}"
    -e "SPARK_COPY_FIRST=${SPARK_COPY_FIRST}"
    -e "SPARK_COPY_FIRST_PARTIAL=${SPARK_COPY_FIRST_PARTIAL}"
    -e "SPARK_COPY_DRAFTER_DUAL_WINDOW=${SPARK_COPY_DRAFTER_DUAL_WINDOW}"
    -e "SPARK_SCHEDULER_POLICY=${SPARK_SCHEDULER_POLICY}"
    -e "SPARK_PRIORITY_AGING_S=${SPARK_PRIORITY_AGING_S}"
    -e "SPARK_UMA_ADMISSION_FLOOR_MIB=${SPARK_UMA_ADMISSION_FLOOR_MIB}"
    -e "SPARK_V070_L2_ONCE=${SPARK_V070_L2_ONCE}"
    -e "SPARK_V070_L2_PERSIST_MB=${SPARK_V070_L2_PERSIST_MB}"
    -e "SPARK_V070_PREFILL_POOL=${SPARK_V070_PREFILL_POOL}"
    -e "SPARK_V070_COPY_ELISION=${SPARK_V070_COPY_ELISION}"
    -e "SPARK_V070_RP2_HIST=${SPARK_V070_RP2_HIST}"
    -e "SPARK_V070_RESERVE_SMS=${SPARK_V070_RESERVE_SMS}"
    -e "SPARK_V070_OUTPUT_SLICE=${SPARK_V070_OUTPUT_SLICE}"
    -e "SPARK_V070_ADAPTIVE_TAU=${SPARK_V070_ADAPTIVE_TAU}"
    -e "SPARK_V070_C1_DINKELBACH_RC_SCALE=${SPARK_V070_C1_DINKELBACH_RC_SCALE}"
    -e "SPARK_V070_ROW_PRICE=${SPARK_V070_ROW_PRICE}"
    -e "SPARK_V070_ROW_PRICE_BONUS=${SPARK_V070_ROW_PRICE_BONUS}"
    -e "SPARK_V070_MTP_FRM=${SPARK_V070_MTP_FRM}"
    -e "SPARK_V070_MTP_FRM_CACHEABLE=${SPARK_V070_MTP_FRM_CACHEABLE}"
    -e "SPARK_V070_ENGRAM_RIGHTSIZE=${SPARK_V070_ENGRAM_RIGHTSIZE}"
    -e "SPARK_V070_ENGRAM_PAR_QD=${SPARK_V070_ENGRAM_PAR_QD}"
    -e "SPARK_V070_INDEX_STRIP=${SPARK_V070_INDEX_STRIP}"
    -e "SPARK_V070_FC2_STRIP=${SPARK_V070_FC2_STRIP}"
    -e "SPARK_V070_WQA_MESH=${SPARK_V070_WQA_MESH}"
    -e "SPARK_V070_COPY_524K=${SPARK_V070_COPY_524K}"
    -e "SPARK_V070_KVPEER_STREAM=${SPARK_V070_KVPEER_STREAM}"
    -e "SPARK_V071_EAGER_DIAG=${SPARK_V071_EAGER_DIAG}"
    -e "SPARK_V071_PREFIX_ROUTER=${SPARK_V071_PREFIX_ROUTER}"
    -e "SPARK_V071_SLRU_EXACT_BUDGET=${SPARK_V071_SLRU_EXACT_BUDGET}"
    -e "SPARK_V071_UMA_TIER_GUARD=${SPARK_V071_UMA_TIER_GUARD}"
    -e "SPARK_V071_PRIORITY_FAIRNESS=${SPARK_V071_PRIORITY_FAIRNESS}"
    -e "SPARK_V080_MHC_PERSIST=${SPARK_V080_MHC_PERSIST}"
    -e "SPARK_V080_MHC_DECODE=${SPARK_V080_MHC_DECODE}"
    -e "SPARK_V080_INDEX_STRIP_V2=${SPARK_V080_INDEX_STRIP_V2}"
    -e "SPARK_V080_FC2_CS=${SPARK_V080_FC2_CS}"
    -e "SPARK_V080_SMLA32=${SPARK_V080_SMLA32}"
    -e "SPARK_V080_SMLA_TAIL=${SPARK_V080_SMLA_TAIL}"
    -e "SPARK_V080_SPEC_EWMA=${SPARK_V080_SPEC_EWMA}"
    -e "SPARK_V080_COPY_V3=${SPARK_V080_COPY_V3}"
    -e "SPARK_V080_RECALL_SLRU=${SPARK_V080_RECALL_SLRU}"
    -e "SPARK_V080_KVPEER_V2=${SPARK_V080_KVPEER_V2}"
    -e "SPARK_V080_KV_ZEROCOPY=${SPARK_V080_KV_ZEROCOPY}"
    -e "SPARK_V080_NVME_QOS=${SPARK_V080_NVME_QOS}"
    -e "SPARK_V080_EXPANDED_KV=${SPARK_V080_EXPANDED_KV}"
    -e "SPARK_V080_VISION_MXFP8=${SPARK_V080_VISION_MXFP8}"
    -e "SPARK_LATCHED_UMA_TIER=${LATCHED_UMA_TIER}"
  )
}

# ---- Subcommand: download (multi-node 200GbE work-stealing ring) ------------
cmd_download() {
  preflight download
  header "Multi-Node Zero-Disk Ring Download (${MODEL_ID} via ${DOWNLOAD_SOURCE})"

  local state_dir="${MODEL_DIR%/*}/.dl-state-$(basename "${MODEL_DIR}")"
  local coord_url="http://${HEAD_CX7_IP}:${RING_PORT}"

  if [[ "${DRY_RUN}" == "1" ]]; then
    info "[DRY_RUN] Coordinator on head (${HEAD_CX7_IP}:${RING_PORT}) -> ${MODEL_DIR}"
    info "  python3 ${SCRIPT_DIR}/tools/ring_download.py --mode server --source ${DOWNLOAD_SOURCE} --repo-id ${MODEL_ID} --revision ${DOWNLOAD_REVISION} --bind 0.0.0.0 --port ${RING_PORT} --target-dir ${MODEL_DIR} --state-dir ${state_dir} --chunk-size-mb ${RING_CHUNK_SIZE_MB}"
    info "[DRY_RUN] Local worker on head -> ${coord_url}"
    info "[DRY_RUN] Zero-disk worker on ${WORKER_SSH} -> ${coord_url}"
    if [[ -n "${RING_EXTRA_WORKERS}" ]]; then
      info "[DRY_RUN] Extra zero-disk ring workers: ${RING_EXTRA_WORKERS}"
    fi
    info "[DRY_RUN] Post-verify 200GbE sync head -> ${WORKER_SSH}:${WORKER_MODEL_DIR}"
    ok "[DRY_RUN] download plan validated"
    return 0
  fi

  mkdir -p "${MODEL_DIR}" "${state_dir}"
  local server_log="${state_dir}/server.log"
  local head_worker_log="${state_dir}/worker-head.log"
  local local_server_pid=""

  cleanup_download() {
    [[ -n "${local_server_pid}" ]] && kill "${local_server_pid}" 2>/dev/null || true
    wrun "pkill -f 'ring_download.py --mode worker.*:${RING_PORT}' 2>/dev/null || true" || true
    for host in ${RING_EXTRA_WORKERS}; do
      ssh -n "${SSH_OPTS[@]}" "${host}" "pkill -f 'ring_download.py --mode worker.*:${RING_PORT}' 2>/dev/null || true" || true
    done
  }
  trap cleanup_download EXIT

  info "starting ring coordinator on head (${coord_url})..."
  python3 "${SCRIPT_DIR}/tools/ring_download.py" \
    --mode server \
    --source "${DOWNLOAD_SOURCE}" \
    --repo-id "${MODEL_ID}" \
    --revision "${DOWNLOAD_REVISION}" \
    --bind 0.0.0.0 \
    --port "${RING_PORT}" \
    --target-dir "${MODEL_DIR}" \
    --state-dir "${state_dir}" \
    --chunk-size-mb "${RING_CHUNK_SIZE_MB}" \
    --local-worker "head" \
    >"${server_log}" 2>&1 &
  local_server_pid=$!

  local tries=0
  while ! curl -fsS --max-time 3 "http://127.0.0.1:${RING_PORT}/status" >/dev/null 2>&1; do
    tries=$(( tries + 1 ))
    if (( tries > 30 )) || ! kill -0 "${local_server_pid}" 2>/dev/null; then
      error "ring coordinator failed to start — check ${server_log}"
      tail -n 40 "${server_log}" || true
      exit 1
    fi
    sleep 1
  done
  ok "ring coordinator ready (${coord_url}/status)"

  local worker_script="/dev/shm/dsv41_ring_download.py"
  scp "${SSH_OPTS[@]}" "${SCRIPT_DIR}/tools/ring_download.py" "${WORKER_SSH}:${worker_script}" >/dev/null
  info "starting zero-disk ring worker on ${WORKER_SSH}..."
  wrun "nohup python3 '${worker_script}' --mode worker --source '${DOWNLOAD_SOURCE}' --repo-id '${MODEL_ID}' --revision '${DOWNLOAD_REVISION}' --server '${coord_url}' --name 'worker' --slots '${RING_SLOTS}' --sub-conns '${RING_SUB_CONNS}' >/dev/shm/dsv41_ring_worker.log 2>&1 </dev/null &"

  for host in ${RING_EXTRA_WORKERS}; do
    scp "${SSH_OPTS[@]}" "${SCRIPT_DIR}/tools/ring_download.py" "${host}:${worker_script}" >/dev/null
    info "starting extra zero-disk ring worker on ${host}..."
    ssh -n "${SSH_OPTS[@]}" "${host}" "nohup python3 '${worker_script}' --mode worker --source '${DOWNLOAD_SOURCE}' --repo-id '${MODEL_ID}' --revision '${DOWNLOAD_REVISION}' --server '${coord_url}' --name '${host}' --slots '${RING_SLOTS}' --sub-conns '${RING_SUB_CONNS}' >/dev/shm/dsv41_ring_worker.log 2>&1 </dev/null &"
  done

  info "starting local worker on head (logs: ${head_worker_log})..."
  python3 "${SCRIPT_DIR}/tools/ring_download.py" \
    --mode worker \
    --source "${DOWNLOAD_SOURCE}" \
    --repo-id "${MODEL_ID}" \
    --revision "${DOWNLOAD_REVISION}" \
    --server "http://127.0.0.1:${RING_PORT}" \
    --name "head" \
    --slots "${RING_SLOTS}" \
    --sub-conns "${RING_SUB_CONNS}" \
    >"${head_worker_log}" 2>&1

  while true; do
    local st
    st="$(curl -fsS --max-time 5 "http://127.0.0.1:${RING_PORT}/status" 2>/dev/null || echo '{}')"
    if python3 -c "import json,sys; d=json.loads(sys.argv[1]); sys.exit(0 if d.get('complete') else 1)" "${st}"; then
      ok "all checkpoint files verified with full SHA256 on head!"
      break
    fi
    sleep 5
  done

  cleanup_download
  trap - EXIT

  header "200GbE Sync head -> worker (${WORKER_MODEL_DIR})"
  wrun "mkdir -p '${WORKER_MODEL_DIR}'"
  rsync -a --partial --info=progress2,stats1 --exclude '*.part' \
    -e "ssh ${SSH_OPTS[*]}" \
    "${MODEL_DIR}/" "${WORKER_SSH}:${WORKER_MODEL_DIR}/"
  ok "checkpoint synced to ${WORKER_SSH}:${WORKER_MODEL_DIR}"
}

# ---- Subcommand: quantize (2-Spark TrellisMX K=3 RAM-resident sidecar) ------
cmd_quantize() {
  local user_args=("$@")
  preflight quantize
  header "TrellisMX K=3 Quantization (PROFILE=${PROFILE}, native_layers='${NATIVE_MXFP4_LAYERS:-none}')"

  if [[ "${PROFILE}" == "native-4.25bpw" ]]; then
    warn "PROFILE=native-4.25bpw is zero-quantization archival mode — use './start.sh pack' instead, or pass PROFILE=ram-3.14bpw ./start.sh quantize"
  fi

  local quantizer="${SCRIPT_DIR}/tools/quantize_trellismx.py"
  local mtp_qflag=""
  local user_args_q=""
  local ua
  for ua in ${user_args[@]+"${user_args[@]}"}; do
    user_args_q+=" $(printf '%q' "${ua}")"
  done
  local common_qargs=(
    --model-dir "${MODEL_DIR}"
    --output-dir "${TRELLISMX_DIR}"
    --native-layers "${NATIVE_MXFP4_LAYERS}"
    --calib-samples "${QUANTIZE_CALIB_SAMPLES}"
    --resume
  )
  if [[ "${QUANTIZE_INCLUDE_MTP}" == "1" ]]; then
    common_qargs+=(--include-mtp)
    mtp_qflag=" --include-mtp"
  fi

  if [[ "${DRY_RUN}" == "1" ]]; then
    if [[ "${QUANTIZE_2SPARK}" == "1" ]]; then
      info "[DRY_RUN] 2-Spark parallel TrellisMX K=3 quantization (~4.2h 40L Uniform + ~6m MTP / ~3.8h 36L Hybrid, incremental resume):"
      info "  sync tools/quantize_trellismx.py + csrc/trellismx_viterbi.{h,cu,cpp} -> ${WORKER_SSH}:/tmp/dsv41_quantize/"
      info "  head (shard 0/2):   python3 ${quantizer} ${common_qargs[*]} --world-size 2 --rank 0${user_args_q}"
      info "  worker (shard 1/2): ssh ${WORKER_SSH} python3 /tmp/dsv41_quantize/tools/quantize_trellismx.py --model-dir $(printf '%q' "${WORKER_MODEL_DIR}") --output-dir $(printf '%q' "${WORKER_TRELLISMX_DIR}") --native-layers $(printf '%q' "${NATIVE_MXFP4_LAYERS}") --calib-samples $(printf '%q' "${QUANTIZE_CALIB_SAMPLES}") --resume${mtp_qflag} --world-size 2 --rank 1${user_args_q}"
      info "  200GbE pull worker sidecars (--exclude manifest.json), merge manifest-worker-{0,1}.json -> manifest.json, then sync to ${WORKER_SSH}"
    else
      info "[DRY_RUN] Single-node TrellisMX K=3 quantization:"
      info "  python3 ${quantizer} ${common_qargs[*]}${user_args_q}"
    fi
    ok "[DRY_RUN] quantize plan validated"
    return 0
  fi

  [[ -f "${quantizer}" ]] || { error "missing ${quantizer} (owned by quant-architect)"; exit 1; }
  mkdir -p "${TRELLISMX_DIR}"

  if [[ "${QUANTIZE_2SPARK}" == "1" ]]; then
    wrun "mkdir -p '${WORKER_TRELLISMX_DIR}' /tmp/dsv41_quantize/tools /tmp/dsv41_quantize/csrc /tmp/dsv41_quantize/csrc/build"
    scp "${SSH_OPTS[@]}" "${quantizer}" "${WORKER_SSH}:/tmp/dsv41_quantize/tools/quantize_trellismx.py" >/dev/null
    for qsrc in "${SCRIPT_DIR}/csrc/trellismx_viterbi.h" "${SCRIPT_DIR}/csrc/trellismx_viterbi.cu" "${SCRIPT_DIR}/csrc/trellismx_viterbi.cpp"; do
      [[ -f "${qsrc}" ]] && scp "${SSH_OPTS[@]}" "${qsrc}" "${WORKER_SSH}:/tmp/dsv41_quantize/csrc/" >/dev/null
    done
    if [[ -f "${SCRIPT_DIR}/csrc/build/libtrellismx_viterbi.so" ]]; then
      scp "${SSH_OPTS[@]}" "${SCRIPT_DIR}/csrc/build/libtrellismx_viterbi.so" "${WORKER_SSH}:/tmp/dsv41_quantize/csrc/build/" >/dev/null
    fi

    info "launching worker quantization shard (rank 1/2) on ${WORKER_SSH}..."
    local worker_qlog="${SCRIPT_DIR}/.quantize-worker.log"
    : >"${worker_qlog}"
    chmod 600 "${worker_qlog}"
    wrun "python3 /tmp/dsv41_quantize/tools/quantize_trellismx.py --model-dir $(printf '%q' "${WORKER_MODEL_DIR}") --output-dir $(printf '%q' "${WORKER_TRELLISMX_DIR}") --native-layers $(printf '%q' "${NATIVE_MXFP4_LAYERS}") --calib-samples $(printf '%q' "${QUANTIZE_CALIB_SAMPLES}") --resume${mtp_qflag} --world-size 2 --rank 1${user_args_q}" \
      >>"${worker_qlog}" 2>&1 &
    local wq_pid=$!

    info "running head quantization shard (rank 0/2) -> ${TRELLISMX_DIR}..."
    python3 "${quantizer}" \
      "${common_qargs[@]}" \
      --world-size 2 \
      --rank 0 \
      ${user_args[@]+"${user_args[@]}"}
    ok "head shard (0/2) completed; waiting for worker shard (1/2)..."
    wait "${wq_pid}" || { error "worker quantization shard failed — check ${worker_qlog}"; tail -n 60 "${worker_qlog}" || true; exit 1; }
    ok "worker shard (1/2) completed"
    wrun "rm -rf /tmp/dsv41_quantize" || true

    header "200GbE Sync & Merge TrellisMX Sidecar (head <-> worker)"
    # Exclude worker's partial manifest.json so it never clobbers head's manifest;
    # pull layer_*.safetensors + manifest-worker-*.json and merge deterministically.
    rsync -a --partial --info=progress2 --exclude 'manifest.json' -e "ssh ${SSH_OPTS[*]}" \
      "${WORKER_SSH}:${WORKER_TRELLISMX_DIR}/" "${TRELLISMX_DIR}/"
    python3 - "${TRELLISMX_DIR}" <<'PY'
import json, os, pathlib, sys
out_dir = pathlib.Path(sys.argv[1])
manifest_path = out_dir / "manifest.json"
manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
layers = manifest.setdefault("layers", {})
mtp_map = manifest.get("mtp") if isinstance(manifest.get("mtp"), dict) else {}
for wp in sorted(out_dir.glob("manifest-worker-*.json")):
    data = json.loads(wp.read_text(encoding="utf-8"))
    for k, v in data.items():
        if k not in ("layers", "mtp") and k not in manifest:
            manifest[k] = v
    w_layers = data.get("layers", {})
    if isinstance(w_layers, dict):
        for lid, entry in w_layers.items():
            if not (isinstance(entry, dict) and entry.get("skipped") and lid in layers):
                layers[str(lid)] = entry
    w_mtp = data.get("mtp", {})
    if isinstance(w_mtp, dict):
        for mid, entry in w_mtp.items():
            if not (isinstance(entry, dict) and entry.get("skipped") and mid in mtp_map):
                mtp_map[str(mid)] = entry
if mtp_map:
    manifest["mtp"] = mtp_map
tmp = manifest_path.with_suffix(f".json.tmp.{os.getpid()}")
tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
os.replace(tmp, manifest_path)
print(f"[OK] merged {len(layers)} layers + {len(mtp_map)} mtp entries into {manifest_path}")
PY
    rsync -a --partial --info=progress2 -e "ssh ${SSH_OPTS[*]}" \
      "${TRELLISMX_DIR}/" "${WORKER_SSH}:${WORKER_TRELLISMX_DIR}/"
    ok "TrellisMX K=3 TP=2 sidecar & merged manifest synced on both Sparks (${TRELLISMX_DIR})"
  else
    info "running single-node TrellisMX K=3 quantization -> ${TRELLISMX_DIR}..."
    python3 "${quantizer}" "${common_qargs[@]}" ${user_args[@]+"${user_args[@]}"}
    wrun "mkdir -p '${WORKER_TRELLISMX_DIR}'"
    rsync -a --partial --info=progress2 -e "ssh ${SSH_OPTS[*]}" \
      "${TRELLISMX_DIR}/" "${WORKER_SSH}:${WORKER_TRELLISMX_DIR}/"
    ok "TrellisMX K=3 TP=2 sidecar ready on both Sparks"
  fi
}

# ---- Subcommand: pack (DS41EPK2 archival native-4.25bpw expert store) -------
cmd_pack() {
  preflight pack
  header "Pack DS41EPK2 4 KiB-Aligned TP=2 Expert Stores (Mode-2 2-bit E8M0 LUT)"

  local packer="${SCRIPT_DIR}/tools/pack_expert_store.py"
  local extra_pack=()
  [[ -n "${HOT_ORDER_JSON}" ]] && extra_pack=(--hot-order "${HOT_ORDER_JSON}")

  if [[ "${DRY_RUN}" == "1" ]]; then
    info "[DRY_RUN] head (rank 0):   python3 ${packer} --model-dir ${MODEL_DIR} --output-dir ${EXPERT_PACK_DIR} --ranks 0 ${extra_pack[*]+"${extra_pack[*]}"}"
    info "[DRY_RUN] worker (rank 1): ssh ${WORKER_SSH} python3 ${packer} --model-dir ${WORKER_MODEL_DIR} --output-dir ${WORKER_EXPERT_PACK_DIR} --ranks 1 ${extra_pack[*]+"${extra_pack[*]}"}"
    ok "[DRY_RUN] pack plan validated"
    return 0
  fi

  [[ -f "${packer}" ]] || { error "missing ${packer} (owned by kernel-dev)"; exit 1; }
  mkdir -p "${EXPERT_PACK_DIR}"
  wrun "mkdir -p '${WORKER_EXPERT_PACK_DIR}'"

  info "packing rank 0 on head -> ${EXPERT_PACK_DIR}..."
  python3 "${packer}" \
    --model-dir "${MODEL_DIR}" \
    --output-dir "${EXPERT_PACK_DIR}" \
    --ranks 0 \
    ${extra_pack[@]+"${extra_pack[@]}"}
  ok "rank 0 DS41EPK2 store ready"

  info "packing rank 1 on worker (${WORKER_SSH}) -> ${WORKER_EXPERT_PACK_DIR}..."
  scp "${SSH_OPTS[@]}" "${packer}" "${WORKER_SSH}:/tmp/pack_expert_store.py" >/dev/null
  local worker_hot_flag=""
  if [[ -n "${HOT_ORDER_JSON}" && -f "${HOT_ORDER_JSON}" ]]; then
    scp "${SSH_OPTS[@]}" "${HOT_ORDER_JSON}" "${WORKER_SSH}:/tmp/ds41_hot_order.json" >/dev/null
    worker_hot_flag="--hot-order /tmp/ds41_hot_order.json"
  fi
  wrun "python3 /tmp/pack_expert_store.py --model-dir '${WORKER_MODEL_DIR}' --output-dir '${WORKER_EXPERT_PACK_DIR}' --ranks 1 ${worker_hot_flag} && rm -f /tmp/pack_expert_store.py /tmp/ds41_hot_order.json"
  ok "rank 1 DS41EPK2 store ready"
}

# ---- Verified orphan /dev/shm/psm_* cleanup (safe for --ipc host) -----------
# Only sweeps unreferenced /dev/shm/psm_* files when our engine container is NOT
# running, after checking /proc/[0-9]*/maps and fuser so other containers/procs
# are never disturbed. Under DOCKER_IPC_MODE=private, Docker cleans SHM itself.
cleanup_orphan_shm_local() {
  [[ "${DOCKER_IPC_MODE}" == "host" ]] || return 0
  docker ps --format '{{.Names}}' 2>/dev/null | grep -qx "${HEAD_CONTAINER}" && return 0
  python3 - <<'PY' >/dev/null 2>&1 || true
import glob, os
active = set()
for mp in glob.glob("/proc/[0-9]*/maps"):
    try:
        with open(mp, "r", errors="ignore") as fh:
            for line in fh:
                if "/dev/shm/psm_" in line:
                    idx = line.find("/dev/shm/psm_")
                    active.add(line[idx:].strip().split()[0])
    except OSError:
        pass
for path in glob.glob("/dev/shm/psm_*"):
    if path in active:
        continue
    try:
        # Only unlink files owned by current uid (safe without root)
        if os.stat(path).st_uid == os.getuid():
            os.unlink(path)
    except OSError:
        pass
PY
}

cleanup_orphan_shm_worker() {
  [[ "${DOCKER_IPC_MODE}" == "host" ]] || return 0
  worker_docker ps --format '{{.Names}}' 2>/dev/null | grep -qx "${WORKER_CONTAINER}" && return 0
  wrun "python3 - <<'PY' >/dev/null 2>&1 || true
import glob, os
active = set()
for mp in glob.glob('/proc/[0-9]*/maps'):
    try:
        with open(mp, 'r', errors='ignore') as fh:
            for line in fh:
                if '/dev/shm/psm_' in line:
                    idx = line.find('/dev/shm/psm_')
                    active.add(line[idx:].strip().split()[0])
    except OSError:
        pass
for path in glob.glob('/dev/shm/psm_*'):
    if path in active:
        continue
    try:
        if os.stat(path).st_uid == os.getuid():
            os.unlink(path)
    except OSError:
        pass
PY" >/dev/null 2>&1 || true
}

# ---- Host GB10 UMA memguard watchdog (debounced, boot-grace, container-ID bound)
stop_memguard_local() {
  if [[ -f "${MEMGUARD_HEAD_PID_FILE}" ]]; then
    local mp
    mp="$(cat "${MEMGUARD_HEAD_PID_FILE}" 2>/dev/null || true)"
    [[ -n "${mp}" ]] && kill "${mp}" 2>/dev/null || true
    rm -f "${MEMGUARD_HEAD_PID_FILE}"
  fi
}

stop_memguard_worker() {
  wrun "if [ -f '${WORKER_MEMGUARD_PID_FILE}' ]; then mp=\$(cat '${WORKER_MEMGUARD_PID_FILE}' 2>/dev/null || true); [ -n \"\${mp}\" ] && kill \"\${mp}\" 2>/dev/null || true; rm -f '${WORKER_MEMGUARD_PID_FILE}'; fi; pkill -f '${WORKER_MEMGUARD_SCRIPT}' 2>/dev/null || true; rm -f '${WORKER_MEMGUARD_SCRIPT}'" >/dev/null 2>&1 || true
}

start_memguard_local() {
  [[ "${MEMGUARD_ENABLE}" == "1" ]] || return 0
  stop_memguard_local
  local min_kb=$(( MEMGUARD_MIN_AVAIL_MIB * 1024 ))
  local boot_floor_kb=$(( MEMGUARD_BOOT_FLOOR_MIB * 1024 ))
  local panic_kb=$(( MEMGUARD_PANIC_FLOOR_MIB * 1024 ))
  local cpid cid
  cpid="$(docker inspect -f '{{.State.Pid}}' "${HEAD_CONTAINER}" 2>/dev/null || echo 0)"
  cid="$(docker inspect -f '{{.Id}}' "${HEAD_CONTAINER}" 2>/dev/null || echo "")"
  nohup bash -c '
    container="$1"; min_kb="$2"; min_mib="$3"; poll_sec="$4"; log_path="$5"; cpid="$6"
    cid="$7"; boot_grace_s="$8"; boot_floor_kb="$9"; sustained_need="${10}"; panic_kb="${11}"; panic_need="${12}"
    start_ts="$(date +%s)"
    ticks=0; low_streak=0; panic_streak=0; boot_streak=0; last_warn_ts=0
    _same_container() {
      if [[ -n "${cid}" ]]; then
        cur_cid="$(docker inspect -f "{{.Id}}" "${container}" 2>/dev/null || echo "")"
        [[ "${cur_cid}" == "${cid}" ]]
      else
        docker inspect -f "{{.State.Running}}" "${container}" 2>/dev/null | grep -qx true
      fi
    }
    while :; do
      avail_kb=0
      while IFS=$'\'': \t'\'' read -r k v _; do
        if [[ "${k}" == "MemAvailable" ]]; then
          avail_kb="${v}"
          break
        fi
      done < /proc/meminfo
      now_ts="$(date +%s)"
      elapsed=$(( now_ts - start_ts ))
      if (( avail_kb > 0 )); then
        if (( avail_kb < panic_kb )); then
          panic_streak=$(( panic_streak + 1 ))
          if (( panic_streak >= panic_need )); then
            _same_container || exit 0
            printf "[%s] [MEMGUARD] PANIC MemAvailable=%d MiB < %d MiB (%dx) — SIGKILL %s!\n" \
              "$(date -u "+%Y-%m-%dT%H:%M:%SZ")" "$(( avail_kb / 1024 ))" "$(( panic_kb / 1024 ))" "${panic_streak}" "${container}" >> "${log_path}" 2>&1 || true
            docker kill -s SIGKILL "${cid:-${container}}" >/dev/null 2>&1 || true
            exit 0
          fi
        else
          panic_streak=0
        fi
        if (( elapsed < boot_grace_s )); then
          low_streak=0
          if (( avail_kb < boot_floor_kb )); then
            boot_streak=$(( boot_streak + 1 ))
            if (( boot_streak >= panic_need )); then
              _same_container || exit 0
              printf "[%s] [MEMGUARD] BOOT-FLOOR MemAvailable=%d MiB < %d MiB (%dx, t=%ds) — stopping %s!\n" \
                "$(date -u "+%Y-%m-%dT%H:%M:%SZ")" "$(( avail_kb / 1024 ))" "$(( boot_floor_kb / 1024 ))" "${boot_streak}" "${elapsed}" "${container}" >> "${log_path}" 2>&1 || true
              docker stop -t 5 "${cid:-${container}}" >/dev/null 2>&1 || docker kill -s SIGKILL "${cid:-${container}}" >/dev/null 2>&1 || true
              exit 0
            fi
          else
            boot_streak=0
          fi
        else
          boot_streak=0
          if (( avail_kb < min_kb )); then
            low_streak=$(( low_streak + 1 ))
            if (( low_streak == 1 && (now_ts - last_warn_ts) >= 30 )); then
              last_warn_ts="${now_ts}"
              printf "[%s] [MEMGUARD] WARN MemAvailable=%d MiB < %d MiB (graceful stop after %d consecutive polls)\n" \
                "$(date -u "+%Y-%m-%dT%H:%M:%SZ")" "$(( avail_kb / 1024 ))" "${min_mib}" "${sustained_need}" >> "${log_path}" 2>&1 || true
            fi
            if (( low_streak >= sustained_need )); then
              _same_container || exit 0
              printf "[%s] [MEMGUARD] SUSTAINED MemAvailable=%d MiB < %d MiB (%dx) — graceful stop %s!\n" \
                "$(date -u "+%Y-%m-%dT%H:%M:%SZ")" "$(( avail_kb / 1024 ))" "${min_mib}" "${low_streak}" "${container}" >> "${log_path}" 2>&1 || true
              docker stop -t 5 "${cid:-${container}}" >/dev/null 2>&1 || docker kill -s SIGKILL "${cid:-${container}}" >/dev/null 2>&1 || true
              exit 0
            fi
          else
            low_streak=0
          fi
        fi
      fi
      if [[ "${cpid}" -gt 1 ]]; then
        [[ -d "/proc/${cpid}" ]] || exit 0
      else
        ticks=$(( ticks + 1 ))
        if (( ticks % 20 == 0 )); then
          _same_container || exit 0
        fi
      fi
      sleep "${poll_sec}"
    done
  ' _ "${HEAD_CONTAINER}" "${min_kb}" "${MEMGUARD_MIN_AVAIL_MIB}" "${MEMGUARD_POLL_SEC}" "${LOG_FILE}" "${cpid}" \
      "${cid}" "${MEMGUARD_BOOT_GRACE_SEC}" "${boot_floor_kb}" "${MEMGUARD_SUSTAINED_POLLS}" "${panic_kb}" "${MEMGUARD_PANIC_POLLS}" \
    </dev/null >/dev/null 2>&1 &
  echo "$!" > "${MEMGUARD_HEAD_PID_FILE}"
  chmod 600 "${MEMGUARD_HEAD_PID_FILE}" 2>/dev/null || true
  ok "head memguard armed (pid=$!, floor=${MEMGUARD_MIN_AVAIL_MIB} MiB x${MEMGUARD_SUSTAINED_POLLS}, boot_grace=${MEMGUARD_BOOT_GRACE_SEC}s@${MEMGUARD_BOOT_FLOOR_MIB} MiB, panic=${MEMGUARD_PANIC_FLOOR_MIB} MiB x${MEMGUARD_PANIC_POLLS}, poll=${MEMGUARD_POLL_SEC}s)"
}

start_memguard_worker() {
  [[ "${MEMGUARD_ENABLE}" == "1" ]] || return 0
  stop_memguard_worker
  local min_kb=$(( MEMGUARD_MIN_AVAIL_MIB * 1024 ))
  local boot_floor_kb=$(( MEMGUARD_BOOT_FLOOR_MIB * 1024 ))
  local panic_kb=$(( MEMGUARD_PANIC_FLOOR_MIB * 1024 ))
  ssh "${SSH_OPTS[@]}" "${WORKER_SSH}" "cat > '${WORKER_MEMGUARD_SCRIPT}' && chmod 700 '${WORKER_MEMGUARD_SCRIPT}'" <<'MEMGUARD_EOF'
#!/usr/bin/env bash
container="$1"; min_kb="$2"; min_mib="$3"; poll_sec="$4"; log_path="$5"; cpid="$6"
cid="$7"; boot_grace_s="$8"; boot_floor_kb="$9"; sustained_need="${10}"; panic_kb="${11}"; panic_need="${12}"
start_ts="$(date +%s)"
ticks=0; low_streak=0; panic_streak=0; boot_streak=0; last_warn_ts=0
_same_container() {
  if [[ -n "${cid}" ]]; then
    cur_cid="$(docker inspect -f '{{.Id}}' "${container}" 2>/dev/null || echo '')"
    [[ "${cur_cid}" == "${cid}" ]]
  else
    docker inspect -f '{{.State.Running}}' "${container}" 2>/dev/null | grep -qx true
  fi
}
while :; do
  avail_kb=0
  while IFS=$': \t' read -r k v _; do
    if [[ "${k}" == "MemAvailable" ]]; then
      avail_kb="${v}"
      break
    fi
  done < /proc/meminfo
  now_ts="$(date +%s)"
  elapsed=$(( now_ts - start_ts ))
  if (( avail_kb > 0 )); then
    if (( avail_kb < panic_kb )); then
      panic_streak=$(( panic_streak + 1 ))
      if (( panic_streak >= panic_need )); then
        _same_container || exit 0
        printf '[%s] [MEMGUARD] PANIC MemAvailable=%d MiB < %d MiB (%dx) — SIGKILL %s!\n' \
          "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$(( avail_kb / 1024 ))" "$(( panic_kb / 1024 ))" "${panic_streak}" "${container}" >> "${log_path}" 2>&1 || true
        docker kill -s SIGKILL "${cid:-${container}}" >/dev/null 2>&1 || true
        exit 0
      fi
    else
      panic_streak=0
    fi
    if (( elapsed < boot_grace_s )); then
      low_streak=0
      if (( avail_kb < boot_floor_kb )); then
        boot_streak=$(( boot_streak + 1 ))
        if (( boot_streak >= panic_need )); then
          _same_container || exit 0
          printf '[%s] [MEMGUARD] BOOT-FLOOR MemAvailable=%d MiB < %d MiB (%dx, t=%ds) — stopping %s!\n' \
            "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$(( avail_kb / 1024 ))" "$(( boot_floor_kb / 1024 ))" "${boot_streak}" "${elapsed}" "${container}" >> "${log_path}" 2>&1 || true
          docker stop -t 5 "${cid:-${container}}" >/dev/null 2>&1 || docker kill -s SIGKILL "${cid:-${container}}" >/dev/null 2>&1 || true
          exit 0
        fi
      else
        boot_streak=0
      fi
    else
      boot_streak=0
      if (( avail_kb < min_kb )); then
        low_streak=$(( low_streak + 1 ))
        if (( low_streak == 1 && (now_ts - last_warn_ts) >= 30 )); then
          last_warn_ts="${now_ts}"
          printf '[%s] [MEMGUARD] WARN MemAvailable=%d MiB < %d MiB (graceful stop after %d consecutive polls)\n' \
            "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$(( avail_kb / 1024 ))" "${min_mib}" "${sustained_need}" >> "${log_path}" 2>&1 || true
        fi
        if (( low_streak >= sustained_need )); then
          _same_container || exit 0
          printf '[%s] [MEMGUARD] SUSTAINED MemAvailable=%d MiB < %d MiB (%dx) — graceful stop %s!\n' \
            "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$(( avail_kb / 1024 ))" "${min_mib}" "${low_streak}" "${container}" >> "${log_path}" 2>&1 || true
          docker stop -t 5 "${cid:-${container}}" >/dev/null 2>&1 || docker kill -s SIGKILL "${cid:-${container}}" >/dev/null 2>&1 || true
          exit 0
        fi
      else
        low_streak=0
      fi
    fi
  fi
  if [[ "${cpid}" -gt 1 ]]; then
    [[ -d "/proc/${cpid}" ]] || exit 0
  else
    ticks=$(( ticks + 1 ))
    if (( ticks % 20 == 0 )); then
      _same_container || exit 0
    fi
  fi
  sleep "${poll_sec}"
done
MEMGUARD_EOF
  wrun ": > '${WORKER_MEMGUARD_LOG_FILE}'; chmod 600 '${WORKER_MEMGUARD_LOG_FILE}'; cpid=\$(docker inspect -f '{{.State.Pid}}' '${WORKER_CONTAINER}' 2>/dev/null || echo 0); cid=\$(docker inspect -f '{{.Id}}' '${WORKER_CONTAINER}' 2>/dev/null || echo ''); nohup bash '${WORKER_MEMGUARD_SCRIPT}' '${WORKER_CONTAINER}' '${min_kb}' '${MEMGUARD_MIN_AVAIL_MIB}' '${MEMGUARD_POLL_SEC}' '${WORKER_MEMGUARD_LOG_FILE}' \"\${cpid}\" \"\${cid}\" '${MEMGUARD_BOOT_GRACE_SEC}' '${boot_floor_kb}' '${MEMGUARD_SUSTAINED_POLLS}' '${panic_kb}' '${MEMGUARD_PANIC_POLLS}' </dev/null >/dev/null 2>&1 & echo \$! > '${WORKER_MEMGUARD_PID_FILE}'"
  ok "worker memguard armed on ${WORKER_SSH} (floor=${MEMGUARD_MIN_AVAIL_MIB} MiB x${MEMGUARD_SUSTAINED_POLLS}, boot_grace=${MEMGUARD_BOOT_GRACE_SEC}s@${MEMGUARD_BOOT_FLOOR_MIB} MiB, panic=${MEMGUARD_PANIC_FLOOR_MIB} MiB x${MEMGUARD_PANIC_POLLS}, poll=${MEMGUARD_POLL_SEC}s)"
}

# ---- Launch helpers (worker-first TP=2) -------------------------------------
cleanup_followers() {
  local p
  for p in "${HEAD_LOG_PID:-}" "${WORKER_LOG_PID:-}"; do
    [[ -n "${p}" ]] && kill "${p}" 2>/dev/null || true
  done
  return 0
}

launch() {
  header "Launch — PROFILE=${PROFILE}, TRANSPORT=${TRANSPORT_MODE}, TP=${TP_SIZE} across ${NNODES}x DGX Spark (image=${IMAGE})"

  build_vllm_args
  derive_effective_api_key
  build_common_docker_env_args

  local rdma_docker_flags=() worker_rdma_env=() head_rdma_env=()
  if [[ "${TRANSPORT_MODE}" == "roce" ]]; then
    local head_ib_csv worker_ib_csv head_roce_subnets worker_roce_subnets
    head_ib_csv="$(join_csv "${HEAD_CX7_IB}" "${HEAD_CX7_IB_RAIL1}")"
    worker_ib_csv="$(join_csv "${WORKER_CX7_IB}" "${WORKER_CX7_IB_RAIL1}")"
    head_roce_subnets="$(build_roce_subnets_json "${HEAD_CX7_IB}" "${HEAD_CX7_IP}" "${HEAD_CX7_IB_RAIL1}" "${HEAD_CX7_IP_RAIL1}")"
    worker_roce_subnets="$(build_roce_subnets_json "${WORKER_CX7_IB}" "${WORKER_CX7_IP}" "${WORKER_CX7_IB_RAIL1}" "${WORKER_CX7_IP_RAIL1}")"
    rdma_docker_flags=(--device /dev/infiniband)
    worker_rdma_env=(
      -e "NCCL_IB_HCA=${worker_ib_csv}"
      -e "SPARKNET_ROCE_HCA=${worker_ib_csv}"
      -e "SPARKNET_ROCE_SUBNETS=${worker_roce_subnets}"
    )
    head_rdma_env=(
      -e "NCCL_IB_HCA=${head_ib_csv}"
      -e "SPARKNET_ROCE_HCA=${head_ib_csv}"
      -e "SPARKNET_ROCE_SUBNETS=${head_roce_subnets}"
    )
  fi

  local pin=()
  [[ -n "${CPUSET}" ]] && pin=(--cpuset-cpus "${CPUSET}")

  local head_profile_vols=() worker_profile_vols=()
  if [[ "${PROFILE}" == "ram-3.14bpw" || "${PROFILE}" == "ram-3.04bpw" ]]; then
    head_profile_vols=(-v "${TRELLISMX_DIR}:/models/trellismx:ro")
    worker_profile_vols=(-v "${WORKER_TRELLISMX_DIR}:/models/trellismx:ro")
  else
    head_profile_vols=(-v "${EXPERT_PACK_DIR}:/models/epk2:ro")
    worker_profile_vols=(-v "${WORKER_EXPERT_PACK_DIR}:/models/epk2:ro")
  fi

  local head_preload=() worker_preload=()
  local head_nccl_dir="${NCCL_HOST_DIR:-${HOME}/nccl-2.32.3}"
  local worker_cache_root="${WORKER_CACHE_ROOT:-${HOME}/.cache/deepseek-v41-1214}"
  if [[ "${USE_HOST_NCCL}" == "1" && -f "${head_nccl_dir}/${NCCL_SO_NAME}" ]]; then
    head_preload=(-v "${head_nccl_dir}:/nccl:ro" -e "LD_PRELOAD=/nccl/${NCCL_SO_NAME}")
  fi

  if [[ "${DRY_RUN}" != "1" ]]; then
    local wh
    wh="$(remote_home)"
    worker_cache_root="${WORKER_CACHE_ROOT:-${wh}/.cache/deepseek-v41-1214}"
    local worker_nccl_dir="${WORKER_NCCL_HOST_DIR:-${wh}/nccl-2.32.3}"
    if [[ "${USE_HOST_NCCL}" == "1" ]] && wrun "test -f '${worker_nccl_dir}/${NCCL_SO_NAME}'" 2>/dev/null; then
      worker_preload=(-v "${worker_nccl_dir}:/nccl:ro" -e "LD_PRELOAD=/nccl/${NCCL_SO_NAME}")
    fi
  fi

  local head_kv_nvme_vol=() worker_kv_nvme_vol=()
  local worker_kv_dir="${WORKER_KV_NVME_DIR:-${worker_cache_root}/kv-nvme}"
  if [[ "${KV_NVME_ENABLE}" == "1" ]]; then
    head_kv_nvme_vol=(
      -v "${KV_NVME_DIR}:/var/cache/deepseek-kv"
      -e "SPARK_KV_NVME_RING_PATH=/var/cache/deepseek-kv/kv_ring.bin"
      -e "SPARK_NVME_KV_RING_PATH=/var/cache/deepseek-kv/kv_ring.bin"
    )
    worker_kv_nvme_vol=(
      -v "${worker_kv_dir}:/var/cache/deepseek-kv"
      -e "SPARK_KV_NVME_RING_PATH=/var/cache/deepseek-kv/kv_ring.bin"
      -e "SPARK_NVME_KV_RING_PATH=/var/cache/deepseek-kv/kv_ring.bin"
    )
  fi
  local head_kv_shared_vol=() worker_kv_shared_vol=()
  local worker_kv_shared_dir="${WORKER_KV_SHARED_DIR:-${SPARK_KV_SHARED_DIR}}"
  if [[ -n "${SPARK_KV_SHARED_DIR}" ]]; then
    head_kv_shared_vol=(-v "${SPARK_KV_SHARED_DIR}:/var/cache/deepseek-kv-shared" -e "SPARK_KV_SHARED_DIR=/var/cache/deepseek-kv-shared")
    worker_kv_shared_vol=(-v "${worker_kv_shared_dir}:/var/cache/deepseek-kv-shared" -e "SPARK_KV_SHARED_DIR=/var/cache/deepseek-kv-shared")
  fi

  local worker_attach_dir="${WORKER_ATTACH_DIR:-${worker_cache_root}/attach}"
  local head_attach_vol=(-v "${SPARK_ATTACH_DIR}:/tmp/spark-ds41-attach")
  local worker_attach_vol=(-v "${worker_attach_dir}:/tmp/spark-ds41-attach")
  local head_copy_dir_vol=()
  if [[ -n "${SPARK_CROSS_SESSION_COPY_DIR}" ]]; then
    head_copy_dir_vol=(-v "${SPARK_CROSS_SESSION_COPY_DIR}:/var/cache/deepseek-copy" -e "SPARK_CROSS_SESSION_COPY_DIR=/var/cache/deepseek-copy")
  fi
  local head_eb_ctrl_vol=() worker_eb_ctrl_vol=()
  local head_eb_ctrl_dir="" worker_eb_ctrl_dir="" eb_ctrl_base=""
  if [[ -n "${SPARK_EXPERT_BUDGET_CTRL}" ]]; then
    head_eb_ctrl_dir="$(dirname "${SPARK_EXPERT_BUDGET_CTRL}")"
    eb_ctrl_base="$(basename "${SPARK_EXPERT_BUDGET_CTRL}")"
    worker_eb_ctrl_dir="${WORKER_EXPERT_BUDGET_CTRL_DIR:-${head_eb_ctrl_dir}}"
    head_eb_ctrl_vol=(-v "${head_eb_ctrl_dir}:/var/cache/deepseek-eb-ctrl" -e "SPARK_EXPERT_BUDGET_CTRL=/var/cache/deepseek-eb-ctrl/${eb_ctrl_base}")
    worker_eb_ctrl_vol=(-v "${worker_eb_ctrl_dir}:/var/cache/deepseek-eb-ctrl" -e "SPARK_EXPERT_BUDGET_CTRL=/var/cache/deepseek-eb-ctrl/${eb_ctrl_base}")
  fi

  local head_apiserver_args=()
  if [[ "${APISERVER_MODE}" == "offnode" ]]; then
    head_apiserver_args=(
      --headless
      --data-parallel-size 1
      --data-parallel-size-local 1
      --data-parallel-address "${HEAD_CX7_IP}"
      --data-parallel-rpc-port "${DP_RPC_PORT}"
    )
  fi

  local worker_docker_cmd=(
    run -d
    --name "${WORKER_CONTAINER}"
    --network host --ipc "${DOCKER_IPC_MODE}" --gpus all
    --memory "${DOCKER_MEMORY_LIMIT}"
    --memory-swap "${DOCKER_MEMORY_LIMIT}"
    --log-opt "max-size=${DOCKER_LOG_MAX_SIZE}"
    --log-opt "max-file=${DOCKER_LOG_MAX_FILE}"
    --shm-size "${DOCKER_SHM_SIZE}"
    --security-opt seccomp=unconfined
    ${rdma_docker_flags[@]+"${rdma_docker_flags[@]}"}
    --cap-add IPC_LOCK
    --ulimit memlock=-1
    --ulimit stack=67108864
    ${pin[@]+"${pin[@]}"}
    -v "${WORKER_MODEL_DIR}:/models/raw:ro"
    ${worker_profile_vols[@]+"${worker_profile_vols[@]}"}
    ${worker_kv_nvme_vol[@]+"${worker_kv_nvme_vol[@]}"}
    ${worker_kv_shared_vol[@]+"${worker_kv_shared_vol[@]}"}
    ${worker_attach_vol[@]}
    ${worker_eb_ctrl_vol[@]+"${worker_eb_ctrl_vol[@]}"}
    -v "${worker_cache_root}/triton:/root/.triton"
    -v "${worker_cache_root}/flashinfer:/root/.cache/flashinfer"
    -v "${worker_cache_root}/jit:/cache/jit"
    -v "${worker_cache_root}/jit/engram:/cache/spark-ds41f"
    ${worker_preload[@]+"${worker_preload[@]}"}
    "${COMMON_DOCKER_ENV[@]}"
    -e "VLLM_HOST_IP=${WORKER_CX7_IP}"
    -e "MASTER_ADDR=${HEAD_CX7_IP}"
    -e "MASTER_PORT=${DIST_PORT}"
    -e "NODE_RANK=1"
    -e "NCCL_SOCKET_IFNAME=${WORKER_CX7_IF}"
    -e "GLOO_SOCKET_IFNAME=${WORKER_CX7_IF}"
    -e "TP_SOCKET_IFNAME=${WORKER_CX7_IF}"
    ${worker_rdma_env[@]+"${worker_rdma_env[@]}"}
    "${IMAGE}"
    vllm serve /models/raw
    "${VLLM_ARGS[@]}"
    --headless --nnodes "${NNODES}" --node-rank 1 --master-addr "${HEAD_CX7_IP}" --master-port "${DIST_PORT}"
  )

  local head_docker_cmd=(
    run -d
    --name "${HEAD_CONTAINER}"
    --network host --ipc "${DOCKER_IPC_MODE}" --gpus all
    --memory "${DOCKER_MEMORY_LIMIT}"
    --memory-swap "${DOCKER_MEMORY_LIMIT}"
    --log-opt "max-size=${DOCKER_LOG_MAX_SIZE}"
    --log-opt "max-file=${DOCKER_LOG_MAX_FILE}"
    --shm-size "${DOCKER_SHM_SIZE}"
    --security-opt seccomp=unconfined
    ${rdma_docker_flags[@]+"${rdma_docker_flags[@]}"}
    --cap-add IPC_LOCK
    --ulimit memlock=-1
    --ulimit stack=67108864
    ${pin[@]+"${pin[@]}"}
    -v "${MODEL_DIR}:/models/raw:ro"
    ${head_profile_vols[@]+"${head_profile_vols[@]}"}
    ${head_kv_nvme_vol[@]+"${head_kv_nvme_vol[@]}"}
    ${head_kv_shared_vol[@]+"${head_kv_shared_vol[@]}"}
    ${head_attach_vol[@]}
    ${head_copy_dir_vol[@]+"${head_copy_dir_vol[@]}"}
    ${head_eb_ctrl_vol[@]+"${head_eb_ctrl_vol[@]}"}
    -v "${TRITON_CACHE_DIR}:/root/.triton"
    -v "${FLASHINFER_CACHE_DIR}:/root/.cache/flashinfer"
    -v "${JIT_CACHE_DIR}:/cache/jit"
    -v "${JIT_CACHE_DIR}/engram:/cache/spark-ds41f"
    ${head_preload[@]+"${head_preload[@]}"}
    "${COMMON_DOCKER_ENV[@]}"
    -e "VLLM_HOST_IP=${HEAD_CX7_IP}"
    -e "MASTER_ADDR=${HEAD_CX7_IP}"
    -e "MASTER_PORT=${DIST_PORT}"
    -e "NODE_RANK=0"
    -e "NCCL_SOCKET_IFNAME=${HEAD_CX7_IF}"
    -e "GLOO_SOCKET_IFNAME=${HEAD_CX7_IF}"
    -e "TP_SOCKET_IFNAME=${HEAD_CX7_IF}"
    ${head_rdma_env[@]+"${head_rdma_env[@]}"}
    "${IMAGE}"
    vllm serve /models/raw
    "${VLLM_ARGS[@]}"
    ${head_apiserver_args[@]+"${head_apiserver_args[@]}"}
    --nnodes "${NNODES}" --node-rank 0 --master-addr "${HEAD_CX7_IP}" --master-port "${DIST_PORT}"
  )

  if [[ "${DRY_RUN}" == "1" ]]; then
    info "[DRY_RUN] Worker (rank 1 on ${WORKER_SSH}):"
    printf '  docker'
    printf ' %q' "${worker_docker_cmd[@]}"
    printf '\n'
    info "[DRY_RUN] Head (rank 0, APISERVER_MODE=${APISERVER_MODE}, API ${HOST_BIND}:${PORT}):"
    printf '  docker'
    printf ' %q' "${head_docker_cmd[@]}"
    printf '\n'
    if [[ "${APISERVER_MODE}" == "offnode" ]]; then
      local offnode_kv_shared_flags=""
      if [[ -n "${SPARK_KV_SHARED_DIR}" ]]; then
        offnode_kv_shared_flags=" -v ${SPARK_KV_SHARED_DIR}:/var/cache/deepseek-kv-shared -e SPARK_KV_SHARED_DIR=/var/cache/deepseek-kv-shared"
      fi
      if [[ -n "${SPARK_STATUS_API_KEY}" ]]; then
        offnode_kv_shared_flags="${offnode_kv_shared_flags} -e 'SPARK_STATUS_API_KEY=<set-your-key>'"
      fi
      if [[ -n "${SPARK_CROSS_SESSION_COPY_DIR}" ]]; then
        offnode_kv_shared_flags="${offnode_kv_shared_flags} -v ${SPARK_CROSS_SESSION_COPY_DIR}:/var/cache/deepseek-copy -e SPARK_CROSS_SESSION_COPY_DIR=/var/cache/deepseek-copy"
      fi
      if [[ -n "${SPARK_RECALL_RELAY_URL}" ]]; then
        offnode_kv_shared_flags="${offnode_kv_shared_flags} -e SPARK_RECALL_RELAY_URL=${SPARK_RECALL_RELAY_URL}"
      fi
      info "[DRY_RUN] Off-node CPU APIServer (run on 3rd host — --memory ${APISERVER_MEMORY_LIMIT}, 0 MiB GPU, frees +1.57 GiB UMA on head):"
      info "  docker run -d --name deepseek-v41-1214-apiserver --network host --memory ${APISERVER_MEMORY_LIMIT} --memory-swap ${APISERVER_MEMORY_LIMIT} --log-opt max-size=${DOCKER_LOG_MAX_SIZE} --log-opt max-file=${DOCKER_LOG_MAX_FILE} -e OMP_NUM_THREADS=${OMP_NUM_THREADS} -e OMP_WAIT_POLICY=${OMP_WAIT_POLICY} -e GOMP_SPINCOUNT=${GOMP_SPINCOUNT} -v ${MODEL_DIR}:/models/raw:ro${offnode_kv_shared_flags} ${IMAGE} vllm serve /models/raw --data-parallel-size 1 --data-parallel-size-local 0 --data-parallel-address ${HEAD_CX7_IP} --data-parallel-rpc-port ${DP_RPC_PORT} --host ${HOST_BIND} --port ${PORT}"
    fi
    if [[ "${MEMGUARD_ENABLE}" == "1" ]]; then
      info "[DRY_RUN] Host memguard watchdogs on head & ${WORKER_SSH}: debounced (${MEMGUARD_SUSTAINED_POLLS}x) stop if MemAvailable < ${MEMGUARD_MIN_AVAIL_MIB} MiB (poll ${MEMGUARD_POLL_SEC}s, boot grace ${MEMGUARD_BOOT_GRACE_SEC}s @ ${MEMGUARD_BOOT_FLOOR_MIB} MiB, panic < ${MEMGUARD_PANIC_FLOOR_MIB} MiB x${MEMGUARD_PANIC_POLLS})"
    fi
    ok "[DRY_RUN] launch plan validated"
    return 0
  fi

  mkdir -p "${TRITON_CACHE_DIR}" "${FLASHINFER_CACHE_DIR}" "${SPARK_ATTACH_DIR}" \
    "${JIT_CACHE_DIR}/tilelang" "${JIT_CACHE_DIR}/cuda" "${JIT_CACHE_DIR}/vllm" "${JIT_CACHE_DIR}/xdg" "${JIT_CACHE_DIR}/engram"
  wrun "mkdir -p '${worker_cache_root}/triton' '${worker_cache_root}/flashinfer' '${worker_attach_dir}' '${worker_cache_root}/jit/tilelang' '${worker_cache_root}/jit/cuda' '${worker_cache_root}/jit/vllm' '${worker_cache_root}/jit/xdg' '${worker_cache_root}/jit/engram'"
  if [[ -n "${SPARK_CROSS_SESSION_COPY_DIR}" ]]; then
    mkdir -p "${SPARK_CROSS_SESSION_COPY_DIR}"
  fi
  if [[ -n "${SPARK_EXPERT_BUDGET_CTRL}" ]]; then
    mkdir -p "${head_eb_ctrl_dir}"
    wrun "mkdir -p '${worker_eb_ctrl_dir}'"
  fi
  if [[ -n "${SPARK_KV_SHARED_DIR}" ]]; then
    mkdir -p "${SPARK_KV_SHARED_DIR}"
    wrun "mkdir -p '${worker_kv_shared_dir}'"
  fi
  if [[ "${KV_NVME_ENABLE}" == "1" ]]; then
    mkdir -p "${KV_NVME_DIR}"
    wrun "mkdir -p '${worker_kv_dir}'"
  fi

  LAUNCH_TRANSACTION_ACTIVE="1"
  trap launch_transaction_rollback_on_exit EXIT
  : >"${LOG_FILE}"
  : >"${WORKER_LOG_FILE}"
  # Logs capture launch args (which may include --api-key): keep owner-only.
  chmod 600 "${LOG_FILE}" "${WORKER_LOG_FILE}"
  printf '[%s] launching %s PROFILE=%s TRANSPORT=%s TP=%s nnodes=%s image=%s tier=%s\n' \
    "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "${MODEL_ID}" "${PROFILE}" "${TRANSPORT_MODE}" "${TP_SIZE}" "${NNODES}" "${IMAGE}" "${LATCHED_UMA_TIER}" >>"${LOG_FILE}"

  if docker ps -a --format '{{.Names}}' | grep -qx "${HEAD_CONTAINER}"; then
    warn "stopping & removing stale ${HEAD_CONTAINER}"
    docker stop -t 15 "${HEAD_CONTAINER}" >/dev/null 2>&1 || true
    docker rm -f "${HEAD_CONTAINER}" >/dev/null 2>&1 || true
  fi
  if worker_docker ps -a --format '{{.Names}}' 2>/dev/null | grep -qx "${WORKER_CONTAINER}"; then
    warn "stopping & removing stale ${WORKER_CONTAINER}"
    worker_docker stop -t 15 "${WORKER_CONTAINER}" >/dev/null 2>&1 || true
    worker_docker rm -f "${WORKER_CONTAINER}" >/dev/null 2>&1 || true
  fi
  cleanup_orphan_shm_local
  cleanup_orphan_shm_worker

  # Worker (rank 1) first, then head (rank 0 + OpenAI API)
  info "starting worker (rank 1) on ${WORKER_SSH}..."
  worker_docker "${worker_docker_cmd[@]}" >/dev/null
  start_memguard_worker
  sleep 4
  worker_docker ps --format '{{.Names}}' | grep -qx "${WORKER_CONTAINER}" || {
    error "worker container exited immediately"
    wrun "docker logs --tail 80 ${WORKER_CONTAINER}" | tee -a "${WORKER_LOG_FILE}"
    exit 1
  }
  ok "worker container started"
  wrun "docker logs -f ${WORKER_CONTAINER}" >>"${WORKER_LOG_FILE}" 2>&1 &
  WORKER_LOG_PID=$!

  info "starting head (rank 0, API on ${HOST_BIND}:${PORT})..."
  docker "${head_docker_cmd[@]}" >/dev/null
  start_memguard_local
  sleep 4
  docker ps --format '{{.Names}}' | grep -qx "${HEAD_CONTAINER}" || {
    error "head container exited immediately"
    docker logs "${HEAD_CONTAINER}" 2>&1 | tee -a "${LOG_FILE}" | tail -n 80
    exit 1
  }
  ok "head container started"
  docker inspect -f '{{.Id}}' "${HEAD_CONTAINER}" > "${PID_FILE}"
  docker logs -f "${HEAD_CONTAINER}" 2>&1 | tee -a "${LOG_FILE}" >/dev/null &
  HEAD_LOG_PID=$!
}

wait_ready() {
  if [[ "${APISERVER_MODE}" == "offnode" ]]; then
    if [[ "${DRY_RUN}" == "1" ]]; then
      info "[DRY_RUN] would poll headless EngineCore DP RPC port ${HEAD_CX7_IP}:${DP_RPC_PORT} up to ${WAIT_TIMEOUT_MIN} min"
      return 0
    fi
    header "Waiting for Headless EngineCore DP RPC (${HEAD_CX7_IP}:${DP_RPC_PORT})"
    local deadline=$(( $(date +%s) + WAIT_TIMEOUT_MIN * 60 )) start elapsed heartbeat=0
    start="$(date +%s)"
    while :; do
      if python3 -c 'import socket,sys; s=socket.create_connection((sys.argv[1], int(sys.argv[2])), 2.0); s.close()' \
           "${HEAD_CX7_IP}" "${DP_RPC_PORT}" >/dev/null 2>&1; then
        ok "Headless EngineCore DP RPC listening on ${HEAD_CX7_IP}:${DP_RPC_PORT}"
        check_uma_tier_guard_post_boot
        local offnode_kv_shared_flags=""
        if [[ -n "${SPARK_KV_SHARED_DIR}" ]]; then
          offnode_kv_shared_flags=" -v ${SPARK_KV_SHARED_DIR}:/var/cache/deepseek-kv-shared -e SPARK_KV_SHARED_DIR=/var/cache/deepseek-kv-shared"
        fi
        if [[ -n "${SPARK_STATUS_API_KEY}" ]]; then
          offnode_kv_shared_flags="${offnode_kv_shared_flags} -e 'SPARK_STATUS_API_KEY=<set-your-key>'"
        fi
        if [[ -n "${SPARK_CROSS_SESSION_COPY_DIR}" ]]; then
          offnode_kv_shared_flags="${offnode_kv_shared_flags} -v ${SPARK_CROSS_SESSION_COPY_DIR}:/var/cache/deepseek-copy -e SPARK_CROSS_SESSION_COPY_DIR=/var/cache/deepseek-copy"
        fi
        if [[ -n "${SPARK_RECALL_RELAY_URL}" ]]; then
          offnode_kv_shared_flags="${offnode_kv_shared_flags} -e SPARK_RECALL_RELAY_URL=${SPARK_RECALL_RELAY_URL}"
        fi
        info "Launch off-node CPU APIServer on your 3rd host (--memory ${APISERVER_MEMORY_LIMIT}, 0 MiB GPU, frees +1.57 GiB UMA on head):"
        info "  docker run -d --name deepseek-v41-1214-apiserver --network host --memory ${APISERVER_MEMORY_LIMIT} --memory-swap ${APISERVER_MEMORY_LIMIT} --log-opt max-size=${DOCKER_LOG_MAX_SIZE} --log-opt max-file=${DOCKER_LOG_MAX_FILE} -e OMP_NUM_THREADS=${OMP_NUM_THREADS} -e OMP_WAIT_POLICY=${OMP_WAIT_POLICY} -e GOMP_SPINCOUNT=${GOMP_SPINCOUNT} -v ${MODEL_DIR}:/models/raw:ro${offnode_kv_shared_flags} ${IMAGE} vllm serve /models/raw --data-parallel-size 1 --data-parallel-size-local 0 --data-parallel-address ${HEAD_CX7_IP} --data-parallel-rpc-port ${DP_RPC_PORT} --host ${HOST_BIND} --port ${PORT}"
        return 0
      fi
      if ! docker ps --format '{{.Names}}' | grep -qx "${HEAD_CONTAINER}"; then
        error "head container died — last log lines:"
        tail -n 100 "${LOG_FILE}" || true
        exit 1
      fi
      if (( heartbeat % 4 == 0 )); then
        if ! worker_docker ps --format '{{.Names}}' | grep -qx "${WORKER_CONTAINER}"; then
          error "worker container died — last log lines:"
          wrun "tail -n 20 '${WORKER_MEMGUARD_LOG_FILE}' 2>/dev/null || true" || true
          tail -n 100 "${WORKER_LOG_FILE}" || true
          exit 1
        fi
      fi
      if (( $(date +%s) > deadline )); then
        error "timed out waiting for DP RPC ${HEAD_CX7_IP}:${DP_RPC_PORT} after ${WAIT_TIMEOUT_MIN} min"
        tail -n 100 "${LOG_FILE}" || true
        exit 1
      fi
      if (( heartbeat % 12 == 0 )); then
        elapsed=$(( $(date +%s) - start ))
        info "still booting headless EngineCore (${elapsed}s elapsed; logs: ${LOG_FILE} / ${WORKER_LOG_FILE})"
      fi
      heartbeat=$(( heartbeat + 1 ))
      sleep 5
    done
  fi

  if [[ "${DRY_RUN}" == "1" ]]; then
    info "[DRY_RUN] would poll ${READY_URL} up to ${WAIT_TIMEOUT_MIN} min"
    return 0
  fi
  header "Waiting for API readiness (${READY_URL})"
  local deadline=$(( $(date +%s) + WAIT_TIMEOUT_MIN * 60 )) start elapsed heartbeat=0
  start="$(date +%s)"
  while :; do
    if curl -fsS ${AUTH_CURL[@]+"${AUTH_CURL[@]}"} "${READY_URL}" >/dev/null 2>&1; then
      ok "API ready at ${READY_URL}"
      check_uma_tier_guard_post_boot
      return 0
    fi
    if ! docker ps --format '{{.Names}}' | grep -qx "${HEAD_CONTAINER}"; then
      error "head container died — last log lines:"
      tail -n 100 "${LOG_FILE}" || true
      exit 1
    fi
    if (( heartbeat % 4 == 0 )); then
      if ! worker_docker ps --format '{{.Names}}' | grep -qx "${WORKER_CONTAINER}"; then
        error "worker container died — last log lines:"
        wrun "tail -n 20 '${WORKER_MEMGUARD_LOG_FILE}' 2>/dev/null || true" || true
        tail -n 100 "${WORKER_LOG_FILE}" || true
        exit 1
      fi
    fi
    if (( $(date +%s) > deadline )); then
      error "timed out after ${WAIT_TIMEOUT_MIN} min"
      tail -n 100 "${LOG_FILE}" || true
      exit 1
    fi
    if (( heartbeat % 12 == 0 )); then
      elapsed=$(( $(date +%s) - start ))
      info "still booting (${elapsed}s elapsed; logs: ${LOG_FILE} / ${WORKER_LOG_FILE})"
    fi
    heartbeat=$(( heartbeat + 1 ))
    sleep 5
  done
}

# ---- Subcommands ------------------------------------------------------------
cmd_serve() {
  if [[ "${DRY_RUN}" != "1" ]] && docker ps --format '{{.Names}}' | grep -qx "${HEAD_CONTAINER}"; then
    if worker_docker ps --format '{{.Names}}' 2>/dev/null | grep -qx "${WORKER_CONTAINER}"; then
      local want_reconfig=0
      if [[ "${SPARK_UMA_RECONFIGURE}" == "1" ]] || has_requested_uma_expansion; then
        want_reconfig=1
      fi
      if (( want_reconfig == 1 )); then
        info "[UMA-TIER-GUARD] Validating drained dual-node UMA tier reconfiguration BEFORE stopping running pair..."
        validate_config
        if verify_deployed_container_tier_node head >/dev/null 2>&1 \
           && verify_deployed_container_tier_node worker >/dev/null 2>&1 \
           && [[ "${SPARK_UMA_RECONFIGURE}" != "1" ]]; then
          ok "${HEAD_CONTAINER} + ${WORKER_CONTAINER} already running at latched tier=${LATCHED_UMA_TIER}"
          exit 0
        fi
        info "[UMA-TIER-GUARD] Pre-expansion check passed (latched tier=${LATCHED_UMA_TIER}); draining & restarting pair..."
        cmd_stop
      else
        ok "${HEAD_CONTAINER} + ${WORKER_CONTAINER} already running"
        if [[ "${APISERVER_MODE}" == "offnode" ]]; then
          ok "Headless EngineCore mode active (DP RPC ${HEAD_CX7_IP}:${DP_RPC_PORT})"
        else
          curl -fsS ${AUTH_CURL[@]+"${AUTH_CURL[@]}"} "${READY_URL}" >/dev/null 2>&1 \
            && ok "API ready: ${READY_URL}" \
            || info "API still booting — check ./start.sh logs"
        fi
        exit 0
      fi
    else
      error "half-assembled pair: head running but worker missing — run './start.sh stop && ./start.sh serve'"
      exit 1
    fi
  fi

  preflight serve
  apply_clock_lock
  launch
  wait_ready
  LAUNCH_TRANSACTION_ACTIVE="0"
  cleanup_followers
  trap - EXIT

  if [[ "${DRY_RUN}" == "1" ]]; then
    ok "[DRY_RUN] serve flow verified cleanly (PROFILE=${PROFILE})"
    return 0
  fi

  echo ""
  ok "DeepSeek-V4.1-Flash-1214 (PROFILE=${PROFILE}, TP=2) is UP on http://${HOST_BIND}:${PORT}/v1"
  info "served aliases: ${SERVED_MODEL_ALIASES}"
  info "cudagraph=${CUDAGRAPH_MODE} (cap=${MAX_CUDAGRAPH_CAPTURE_SIZE}) | max_seqs=${MAX_NUM_SEQS} | DSPARK=${DSPARK_MODE}"
  info "logs: ${LOG_FILE} (head, mode 600), ${WORKER_LOG_FILE} (worker, mode 600)"
  info "next: ./start.sh smoke   |   ./start.sh eval   |   ./start.sh bench"
}

cmd_stop() {
  header "Stopping 2x Spark Cluster"
  if [[ "${DRY_RUN}" == "1" ]]; then
    info "[DRY_RUN] stop host memguard watchdogs on head & ${WORKER_SSH}"
    info "[DRY_RUN] docker stop -t 15 && docker rm -f ${HEAD_CONTAINER} (head)"
    info "[DRY_RUN] ssh ${WORKER_SSH} docker stop -t 15 && docker rm -f ${WORKER_CONTAINER} (worker)"
    ok "[DRY_RUN] stop plan validated"
    return 0
  fi
  stop_memguard_local
  stop_memguard_worker
  local did=0
  if docker ps -a --format '{{.Names}}' | grep -qx "${HEAD_CONTAINER}"; then
    docker stop -t 15 "${HEAD_CONTAINER}" >/dev/null 2>&1 || true
    docker rm -f "${HEAD_CONTAINER}" >/dev/null 2>&1 && { ok "head stopped"; did=1; } || warn "failed to remove head container"
  fi
  if worker_docker ps -a --format '{{.Names}}' 2>/dev/null | grep -qx "${WORKER_CONTAINER}"; then
    worker_docker stop -t 15 "${WORKER_CONTAINER}" >/dev/null 2>&1 || true
    worker_docker rm -f "${WORKER_CONTAINER}" >/dev/null 2>&1 && { ok "worker stopped"; did=1; } || warn "failed to remove worker container"
  fi
  cleanup_orphan_shm_local
  cleanup_orphan_shm_worker
  cleanup_followers
  pgrep -f "docker logs -f ${HEAD_CONTAINER}" >/dev/null 2>&1 && pkill -f "docker logs -f ${HEAD_CONTAINER}" || true
  pgrep -f "docker logs -f ${WORKER_CONTAINER}" >/dev/null 2>&1 && pkill -f "docker logs -f ${WORKER_CONTAINER}" || true
  rm -f "${PID_FILE}"
  (( did )) || info "nothing to stop"
}

cmd_status() {
  header "Cluster Status"
  if [[ "${DRY_RUN}" == "1" ]]; then
    info "[DRY_RUN] would inspect ${HEAD_CONTAINER}, ${WORKER_CONTAINER}, ${READY_URL}, nvidia-smi, and MemAvailable"
    return 0
  fi
  echo "head ($(hostname)):"
  docker ps -a --filter "name=${HEAD_CONTAINER}" --format '  {{.Names}}  {{.Status}}' 2>/dev/null || true
  echo "worker (${WORKER_SSH}):"
  worker_docker ps -a --filter "name=${WORKER_CONTAINER}" --format '  {{.Names}}  {{.Status}}' 2>/dev/null || true
  if curl -fsS --max-time 3 ${AUTH_CURL[@]+"${AUTH_CURL[@]}"} "${READY_URL}" >/dev/null 2>&1; then
    ok "API ready: ${READY_URL}"
    curl -fsS --max-time 3 ${AUTH_CURL[@]+"${AUTH_CURL[@]}"} "${READY_URL}" \
      | python3 -c 'import json,sys; d=json.load(sys.stdin); print("  models:", ", ".join(m["id"] for m in d.get("data", [])))' 2>/dev/null || true
  else
    info "API not responding on ${READY_URL}"
  fi
  echo "head GPU:   $(nvidia-smi --query-gpu=utilization.gpu,clocks.gr,temperature.gpu,power.draw --format=csv,noheader 2>/dev/null | head -1 || echo n/a)"
  echo "head UMA:   $(awk '/MemAvailable/ {printf "%.2f GiB available", $2/1024/1024}' /proc/meminfo 2>/dev/null || echo n/a)"
  echo "head guard: $(if [[ -f "${MEMGUARD_HEAD_PID_FILE}" ]] && kill -0 "$(cat "${MEMGUARD_HEAD_PID_FILE}" 2>/dev/null)" 2>/dev/null; then echo "memguard active (floor=${MEMGUARD_MIN_AVAIL_MIB} MiB)"; else echo "inactive"; fi)"
  echo "worker GPU: $(wrun "nvidia-smi --query-gpu=utilization.gpu,clocks.gr,temperature.gpu,power.draw --format=csv,noheader 2>/dev/null | head -1" || echo n/a)"
  echo "worker UMA: $(wrun "awk '/MemAvailable/ {printf \"%.2f GiB available\", \$2/1024/1024}' /proc/meminfo 2>/dev/null" || echo n/a)"
  echo "worker grd: $(wrun "if [ -f '${WORKER_MEMGUARD_PID_FILE}' ] && kill -0 \$(cat '${WORKER_MEMGUARD_PID_FILE}' 2>/dev/null) 2>/dev/null; then echo 'memguard active (floor=${MEMGUARD_MIN_AVAIL_MIB} MiB)'; else echo 'inactive'; fi" || echo n/a)"
}

cmd_logs() {
  local which="${1:-head}"
  local lines="${2:-120}"
  if [[ "${DRY_RUN}" == "1" ]]; then
    info "[DRY_RUN] logs target=${which} tail=${lines}"
    return 0
  fi
  case "${which}" in
    head)   exec docker logs -f --tail "${lines}" "${HEAD_CONTAINER}" ;;
    worker) exec wrun "docker logs -f --tail ${lines} ${WORKER_CONTAINER}" ;;
    *) error "usage: ./start.sh logs [head|worker] [lines]"; exit 1 ;;
  esac
}

cmd_smoke() {
  header "Smoke Test (${READY_URL})"
  if [[ "${DRY_RUN}" == "1" ]]; then
    info "[DRY_RUN] would send greedy chat completion to http://127.0.0.1:${PORT}/v1/chat/completions (model=${SERVED_MODEL_NAME}) and guard against abort / token-0 '!' loop"
    return 0
  fi
  curl -fsS --max-time 300 ${AUTH_CURL[@]+"${AUTH_CURL[@]}"} "http://127.0.0.1:${PORT}/v1/chat/completions" \
    -H 'Content-Type: application/json' \
    -d "{\"model\":\"${SERVED_MODEL_NAME}\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply with the exact word SPARK-OK and one short sentence about RoCEv2.\"}],\"temperature\":0,\"max_tokens\":256,\"chat_template_kwargs\":{\"thinking\":false}}" \
    | python3 -c '
import json, re, sys
data = json.load(sys.stdin)
choice = data["choices"][0]
msg = choice["message"]
content = msg.get("content") or ""
reasoning = msg.get("reasoning_content") or ""
print("reasoning:", (reasoning[:160] + "...") if len(reasoning) > 160 else reasoning)
print("content:  ", content)
if choice.get("finish_reason") == "abort":
    print("SMOKE FAIL: finish_reason=abort", file=sys.stderr)
    sys.exit(1)
if re.search(r"!{16,}", reasoning + content):
    print("SMOKE FAIL: SM121 token-0 exclamation loop detected", file=sys.stderr)
    sys.exit(1)
if not content.strip():
    print("SMOKE FAIL: empty content", file=sys.stderr)
    sys.exit(1)
' || { error "smoke test failed — inspect ./start.sh logs"; exit 1; }
  ok "smoke test passed"
}

cmd_bench() {
  local extra=("$@")
  local base_url="http://127.0.0.1:${PORT}/v1"
  if [[ "${DRY_RUN}" == "1" ]]; then
    info "[DRY_RUN] python3 ${SCRIPT_DIR}/scripts/benchmark_1214.py --base-url ${base_url} --model ${SERVED_MODEL_NAME} ${extra[*]+"${extra[*]}"}"
    return 0
  fi
  local auth_args=()
  [[ -n "${EFFECTIVE_API_KEY}" ]] && auth_args=(--api-key "${EFFECTIVE_API_KEY}")
  exec python3 "${SCRIPT_DIR}/scripts/benchmark_1214.py" \
    --base-url "${base_url}" \
    --model "${SERVED_MODEL_NAME}" \
    ${auth_args[@]+"${auth_args[@]}"} \
    ${extra[@]+"${extra[@]}"}
}

cmd_eval() {
  local extra=("$@")
  local base_url="http://127.0.0.1:${PORT}"
  if [[ "${DRY_RUN}" == "1" ]]; then
    info "[DRY_RUN] python3 ${SCRIPT_DIR}/evals/eval_1214.py --base-url ${base_url} --model ${SERVED_MODEL_NAME} ${extra[*]+"${extra[*]}"}"
    return 0
  fi
  local auth_args=()
  [[ -n "${EFFECTIVE_API_KEY}" ]] && auth_args=(--api-key "${EFFECTIVE_API_KEY}")
  exec python3 "${SCRIPT_DIR}/evals/eval_1214.py" \
    --base-url "${base_url}" \
    --model "${SERVED_MODEL_NAME}" \
    ${auth_args[@]+"${auth_args[@]}"} \
    ${extra[@]+"${extra[@]}"}
}

cmd_realworld() {
  local extra=("$@")
  local base_url="http://127.0.0.1:${PORT}/v1"
  if [[ "${DRY_RUN}" == "1" ]]; then
    info "[DRY_RUN] python3 ${SCRIPT_DIR}/scripts/eval_realworld_scenarios.py --base-url ${base_url} --model ${SERVED_MODEL_NAME} ${extra[*]+"${extra[*]}"}"
    return 0
  fi
  local auth_args=()
  [[ -n "${EFFECTIVE_API_KEY}" ]] && auth_args=(--api-key "${EFFECTIVE_API_KEY}")
  exec python3 "${SCRIPT_DIR}/scripts/eval_realworld_scenarios.py" \
    --base-url "${base_url}" \
    --model "${SERVED_MODEL_NAME}" \
    ${auth_args[@]+"${auth_args[@]}"} \
    ${extra[@]+"${extra[@]}"}
}

cmd_probe() {
  local extra=("$@")
  if [[ "${DRY_RUN}" == "1" ]]; then
    info "[DRY_RUN] python3 ${SCRIPT_DIR}/scripts/spark_probe.py --repo-root ${SCRIPT_DIR} ${extra[*]+"${extra[*]}"}"
    return 0
  fi
  exec python3 "${SCRIPT_DIR}/scripts/spark_probe.py" \
    --repo-root "${SCRIPT_DIR}" \
    ${extra[@]+"${extra[@]}"}
}

cmd_attach() {
  local extra=("$@")
  local status_url="${SPARK_STATUS_URL:-http://127.0.0.1:${PORT}/v1/spark/status}"
  if [[ "${DRY_RUN}" == "1" ]]; then
    info "[DRY_RUN] python3 ${SCRIPT_DIR}/scripts/spark_probe.py --attach --status-url ${status_url} --attach-dir ${SPARK_ATTACH_DIR} ${extra[*]+"${extra[*]}"}"
    return 0
  fi
  local auth_args=()
  [[ -n "${EFFECTIVE_API_KEY}" ]] && auth_args=(--api-key "${EFFECTIVE_API_KEY}")
  exec python3 "${SCRIPT_DIR}/scripts/spark_probe.py" \
    --attach \
    --status-url "${status_url}" \
    --attach-dir "${SPARK_ATTACH_DIR}" \
    ${auth_args[@]+"${auth_args[@]}"} \
    ${extra[@]+"${extra[@]}"}
}

cmd_breakdown() {
  local extra=("$@")
  if [[ "${DRY_RUN}" == "1" ]]; then
    info "[DRY_RUN] python3 ${SCRIPT_DIR}/scripts/step_breakdown.py ${extra[*]+"${extra[*]}"}"
    return 0
  fi
  exec python3 "${SCRIPT_DIR}/scripts/step_breakdown.py" ${extra[@]+"${extra[@]}"}
}

cmd_tune() {
  local extra=("$@")
  local base_url="http://127.0.0.1:${PORT}/v1"
  if [[ "${DRY_RUN}" == "1" ]]; then
    info "[DRY_RUN] python3 ${SCRIPT_DIR}/scripts/spark_tune.py --base-url ${base_url} --model ${SERVED_MODEL_NAME} ${extra[*]+"${extra[*]}"}"
    return 0
  fi
  local auth_args=()
  [[ -n "${EFFECTIVE_API_KEY}" ]] && auth_args=(--api-key "${EFFECTIVE_API_KEY}")
  exec python3 "${SCRIPT_DIR}/scripts/spark_tune.py" \
    --base-url "${base_url}" \
    --model "${SERVED_MODEL_NAME}" \
    ${auth_args[@]+"${auth_args[@]}"} \
    ${extra[@]+"${extra[@]}"}
}

cmd_router() {
  local extra=("$@")
  local backend_args=()
  [[ -n "${ROUTER_BACKENDS}" ]] && backend_args=(--backends "${ROUTER_BACKENDS}")
  if [[ "${DRY_RUN}" == "1" ]]; then
    local shown_backends="${ROUTER_BACKENDS:-http://pair-a:8001,http://pair-b:8001}"
    info "[DRY_RUN] python3 ${SCRIPT_DIR}/scripts/prefix_router.py --host ${ROUTER_HOST} --port ${ROUTER_PORT} --max-inflight-skew ${ROUTER_MAX_INFLIGHT_SKEW} --backends ${shown_backends} ${extra[*]+"${extra[*]}"}"
    return 0
  fi
  local auth_args=()
  [[ -n "${EFFECTIVE_API_KEY}" ]] && auth_args=(--api-key "${EFFECTIVE_API_KEY}")
  exec python3 "${SCRIPT_DIR}/scripts/prefix_router.py" \
    --host "${ROUTER_HOST}" \
    --port "${ROUTER_PORT}" \
    --max-inflight-skew "${ROUTER_MAX_INFLIGHT_SKEW}" \
    ${backend_args[@]+"${backend_args[@]}"} \
    ${auth_args[@]+"${auth_args[@]}"} \
    ${extra[@]+"${extra[@]}"}
}

cmd_autoshed() {
  local extra=("$@")
  local metrics_url="${AUTOSHED_METRICS_URL:-http://127.0.0.1:${PORT}/metrics}"
  local ctrl_args=()
  [[ -n "${AUTOSHED_CTRL_PATHS}" ]] && ctrl_args=(--ctrl-paths "${AUTOSHED_CTRL_PATHS}")
  if [[ "${DRY_RUN}" == "1" ]]; then
    info "[DRY_RUN] python3 ${SCRIPT_DIR}/scripts/expert_budget_autoshed.py --metrics-url ${metrics_url} --poll-s ${AUTOSHED_POLL_S} --arm-running ${AUTOSHED_ARM_RUNNING} --arm-waiting ${AUTOSHED_ARM_WAITING} --tier2-running ${AUTOSHED_TIER2_RUNNING} --tier2-waiting ${AUTOSHED_TIER2_WAITING} --arm-hold-s ${AUTOSHED_ARM_HOLD_S} --disarm-running ${AUTOSHED_DISARM_RUNNING} --disarm-hold-s ${AUTOSHED_DISARM_HOLD_S} ${ctrl_args[*]+"${ctrl_args[*]}"} ${extra[*]+"${extra[*]}"}"
    return 0
  fi
  local auth_args=()
  [[ -n "${EFFECTIVE_API_KEY}" ]] && auth_args=(--api-key "${EFFECTIVE_API_KEY}")
  exec python3 "${SCRIPT_DIR}/scripts/expert_budget_autoshed.py" \
    --metrics-url "${metrics_url}" \
    --poll-s "${AUTOSHED_POLL_S}" \
    --arm-running "${AUTOSHED_ARM_RUNNING}" \
    --arm-waiting "${AUTOSHED_ARM_WAITING}" \
    --tier2-running "${AUTOSHED_TIER2_RUNNING}" \
    --tier2-waiting "${AUTOSHED_TIER2_WAITING}" \
    --arm-hold-s "${AUTOSHED_ARM_HOLD_S}" \
    --disarm-running "${AUTOSHED_DISARM_RUNNING}" \
    --disarm-hold-s "${AUTOSHED_DISARM_HOLD_S}" \
    ${ctrl_args[@]+"${ctrl_args[@]}"} \
    ${auth_args[@]+"${auth_args[@]}"} \
    ${extra[@]+"${extra[@]}"}
}

cmd_seed_recall() {
  local extra=("$@")
  local default_args=()
  local has_url=0 has_persist=0 has_ssh=0
  local arg
  for arg in ${extra[@]+"${extra[@]}"}; do
    case "${arg}" in
      --url|--url=*) has_url=1 ;;
      --persist-dir|--persist-dir=*) has_persist=1 ;;
      --ssh-target|--ssh-target=*) has_ssh=1 ;;
    esac
  done
  if [[ "${has_persist}" == "0" && "${has_ssh}" == "0" && "${has_url}" == "0" ]]; then
    if [[ -n "${SPARK_CROSS_SESSION_COPY_DIR}" ]]; then
      default_args+=(--persist-dir "${SPARK_CROSS_SESSION_COPY_DIR}")
    else
      default_args+=(--url "http://127.0.0.1:${PORT}")
    fi
  fi
  if [[ "${DRY_RUN}" == "1" ]]; then
    info "[DRY_RUN] python3 ${SCRIPT_DIR}/scripts/seed_recall.py ${default_args[*]+"${default_args[*]}"} ${extra[*]+"${extra[*]}"}"
    return 0
  fi
  local auth_args=()
  if [[ -n "${SPARK_STATUS_API_KEY}" ]]; then
    auth_args=(--api-key "${SPARK_STATUS_API_KEY}")
  elif [[ -n "${EFFECTIVE_API_KEY}" ]]; then
    auth_args=(--api-key "${EFFECTIVE_API_KEY}")
  fi
  exec python3 "${SCRIPT_DIR}/scripts/seed_recall.py" \
    ${default_args[@]+"${default_args[@]}"} \
    ${auth_args[@]+"${auth_args[@]}"} \
    ${extra[@]+"${extra[@]}"}
}

cmd_uma_tier() {
  local record_attest=0 passthrough=() arg
  for arg in "$@"; do
    if [[ "${arg}" == "--record" ]]; then
      record_attest=1
    else
      passthrough+=("${arg}")
    fi
  done
  require_uma_tier_guard_module
  local head_mib="${SPARK_UMA_GUARD_HEAD_IDLE_MIB:-}"
  local worker_mib="${SPARK_UMA_GUARD_WORKER_IDLE_MIB:-}"
  local phase="${SPARK_UMA_GUARD_PHASE:-pre_expansion}"
  if [[ -z "${head_mib}" || -z "${worker_mib}" ]]; then
    if [[ "${DRY_RUN}" == "1" ]]; then
      info "[DRY_RUN] PYTHONPATH=${SCRIPT_DIR}/patches python3 -m spark_ds41_trellismx.uma_tier_guard --phase ${phase} --tier ${SPARK_V080_EXPANDED_KV} --kv-gib ${KV_CACHE_GIB} --slru-mib ${SPARK_ENGRAM_SLRU_BUDGET_MIB} --admission-floor-mib ${SPARK_UMA_ADMISSION_FLOOR_MIB} --enable-vision ${ENABLE_VISION} --apiserver-mode ${APISERVER_MODE} ${passthrough[*]+"${passthrough[*]}"}"
      return 0
    fi
    local raw_h raw_w
    raw_h="$(read_node_memavailable_mib head)"
    raw_w="$(read_node_memavailable_mib worker)"
    if docker ps --format '{{.Names}}' 2>/dev/null | grep -qx "${HEAD_CONTAINER}" \
       && worker_docker ps --format '{{.Names}}' 2>/dev/null | grep -qx "${WORKER_CONTAINER}"; then
      check_running_pair_drained || {
        error "Fail-closed: running pair is not drained; wait for running=0 and waiting=0 before measuring baseline UMA headroom"
        exit 1
      }
      head_mib="$(inspect_running_container_baseline_norm head "${raw_h}")"
      worker_mib="$(inspect_running_container_baseline_norm worker "${raw_w}")"
    else
      head_mib="${raw_h}"
      worker_mib="${raw_w}"
    fi
  fi
  if (( record_attest == 1 )); then
    PYTHONPATH="${SCRIPT_DIR}/patches:${PYTHONPATH:-}" python3 -m spark_ds41_trellismx.uma_tier_guard \
      --phase "pre_expansion" \
      --tier "baseline" \
      --head-idle-mib "${head_mib}" \
      --worker-idle-mib "${worker_mib}" \
      --enable-vision "${ENABLE_VISION}" \
      --apiserver-mode "${APISERVER_MODE}" >/dev/null
    python3 - "${SPARK_UMA_GUARD_ATTEST_FILE}" "${head_mib}" "${worker_mib}" <<'PY'
import json, pathlib, sys, time
p = pathlib.Path(sys.argv[1])
p.write_text(
    json.dumps(
        {
            "head_idle_mib": round(float(sys.argv[2]), 2),
            "worker_idle_mib": round(float(sys.argv[3]), 2),
            "recorded_at": round(time.time(), 3),
        },
        indent=2,
        sort_keys=True,
    )
    + "\n",
    encoding="utf-8",
)
PY
    ok "[UMA-TIER-GUARD] Recorded drained dual-node baseline idle attestation -> ${SPARK_UMA_GUARD_ATTEST_FILE} (head=${head_mib} MiB, worker=${worker_mib} MiB)"
  fi
  PYTHONPATH="${SCRIPT_DIR}/patches:${PYTHONPATH:-}" exec python3 -m spark_ds41_trellismx.uma_tier_guard \
    --phase "${phase}" \
    --tier "${SPARK_V080_EXPANDED_KV}" \
    --head-idle-mib "${head_mib}" \
    --worker-idle-mib "${worker_mib}" \
    --kv-gib "${KV_CACHE_GIB}" \
    --slru-mib "${SPARK_ENGRAM_SLRU_BUDGET_MIB}" \
    --admission-floor-mib "${SPARK_UMA_ADMISSION_FLOOR_MIB}" \
    --enable-vision "${ENABLE_VISION}" \
    --apiserver-mode "${APISERVER_MODE}" \
    --kvpeer-v2 "${SPARK_V080_KVPEER_V2}" \
    --recall-slru "${SPARK_V080_RECALL_SLRU}" \
    --extra-alloc-mib "${SPARK_UMA_GUARD_EXTRA_ALLOC_MIB}" \
    ${passthrough[@]+"${passthrough[@]}"}
}

cmd_build_v080() {
  if [[ ! -f "${SCRIPT_DIR}/scripts/build_v080.sh" ]]; then
    error "Fail-closed (P1-19): ${SCRIPT_DIR}/scripts/build_v080.sh is missing"
    exit 1
  fi
  DRY_RUN="${DRY_RUN}" bash "${SCRIPT_DIR}/scripts/build_v080.sh" "$@"
}

# ---- CLI dispatch -----------------------------------------------------------
ACTION="${1:-serve}"
case "${ACTION}" in
  -h|--help)
    sed -n '2,${/^#/!{/^$/!q;};p;}' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
    exit 0
    ;;
  doctor|download|quantize|pack|serve|stop|status|logs|smoke|bench|eval|realworld|probe|attach|breakdown|tune|router|autoshed|seed-recall|uma-tier|build-v080) ;;
  *)
    error "unknown command: ${ACTION}"
    echo "Usage: $0 [doctor|download|quantize|pack|serve|stop|status|logs|smoke|bench|eval|realworld|probe|attach|breakdown|tune|router|autoshed|seed-recall|uma-tier|build-v080|--help]" >&2
    exit 1
    ;;
esac

derive_effective_api_key

case "${ACTION}" in
  doctor)      preflight doctor ;;
  download)    cmd_download ;;
  quantize)    shift; cmd_quantize "$@" ;;
  pack)        cmd_pack ;;
  serve)       cmd_serve ;;
  stop)        cmd_stop ;;
  status)      cmd_status ;;
  logs)        cmd_logs "${2:-head}" "${3:-120}" ;;
  smoke)       cmd_smoke ;;
  bench)       shift; cmd_bench "$@" ;;
  eval)        shift; cmd_eval "$@" ;;
  realworld)   shift; cmd_realworld "$@" ;;
  probe)       shift; cmd_probe "$@" ;;
  attach)      shift; cmd_attach "$@" ;;
  breakdown)   shift; cmd_breakdown "$@" ;;
  tune)        shift; cmd_tune "$@" ;;
  router)      shift; cmd_router "$@" ;;
  autoshed)    shift; cmd_autoshed "$@" ;;
  seed-recall) shift; cmd_seed_recall "$@" ;;
  uma-tier)    shift; validate_config; cmd_uma_tier "$@" ;;
  build-v080)  shift; cmd_build_v080 "$@" ;;
esac
