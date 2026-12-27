#!/usr/bin/env bash
# CPU-only CI validation & regression guards for deepseek-v4.1-flash-2x-spark.
# Identical gate executed by .github/workflows/validate.yml (runs cleanly on macOS & Linux).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "${ROOT}"
fail=0

ok()  { printf '  ok   %s\n' "$*"; }
bad() { printf '  FAIL %s\n' "$*" >&2; fail=1; }

echo "== 1. Shell syntax checks (bash -n) =="
for f in start.sh scripts/ci-validate.sh scripts/build_v080.sh; do
  if [[ -f "${f}" ]]; then
    if bash -n "${f}"; then
      ok "bash -n ${f}"
    else
      bad "bash -n ${f}"
    fi
  else
    bad "missing required script ${f}"
  fi
done

echo "== 2. Python syntax compile (py_compile) =="
py_files=()
while IFS= read -r pyf; do
  [[ -n "${pyf}" ]] && py_files+=("${pyf}")
done < <(find tools scripts evals patches tests csrc -maxdepth 3 -name '*.py' -not -path '*/__pycache__/*' 2>/dev/null | sort)

if [[ "${#py_files[@]}" -eq 0 ]]; then
  bad "no python files discovered"
else
  if python3 -m py_compile "${py_files[@]}"; then
    ok "py_compile (${#py_files[@]} files)"
  else
    bad "py_compile failed"
  fi
fi

echo "== 2b. Undefined-global (symtable) sweep across repo Python & embedded Dockerfile/script heredocs =="
if python3 - <<'PY'; then
import builtins
from pathlib import Path
import re
import symtable
import sys

BUILTIN_NAMES = set(dir(builtins)) | {
    "__annotations__",
    "__conditional_annotations__",
    "__annotate__",
    "__firstlineno__",
    "__static_attributes__",
    "__file__",
    "__name__",
    "__package__",
    "__doc__",
    "__spec__",
    "__loader__",
    "__builtins__",
    "__cached__",
    "__path__",
    "__class__",
}


def find_undefined_globals_in_source(src: str, label: str) -> list[str]:
    top = symtable.symtable(src, label, "exec")
    top_defined = {
        s.get_name()
        for s in top.get_symbols()
        if s.is_imported() or s.is_assigned() or s.is_namespace() or s.is_parameter()
    }
    bad: list[str] = []

    def walk(tbl: symtable.SymbolTable, enclosing_defs: set[str]) -> None:
        local_defs = set(enclosing_defs)
        if tbl.get_type() != "class":
            for sym in tbl.get_symbols():
                if (
                    sym.is_local()
                    or sym.is_imported()
                    or sym.is_parameter()
                    or sym.is_namespace()
                ):
                    local_defs.add(sym.get_name())
        for sym in tbl.get_symbols():
            name = sym.get_name()
            if (
                sym.is_global()
                and sym.is_referenced()
                and not sym.is_assigned()
                and not sym.is_imported()
            ):
                if (
                    name not in top_defined
                    and name not in local_defs
                    and name not in BUILTIN_NAMES
                ):
                    bad.append(f"{tbl.get_name()}:{name}")
        for child in tbl.get_children():
            walk(child, local_defs)

    walk(top, top_defined)
    return sorted(set(bad))


failures: dict[str, list[str]] = {}
for py_path in sorted(Path("patches").rglob("*.py")) + sorted(Path("scripts").glob("*.py")):
    src = py_path.read_text(encoding="utf-8")
    undef = find_undefined_globals_in_source(src, str(py_path))
    if undef:
        failures[str(py_path)] = undef

# Scan EVERY embedded Python heredoc (<<'PY' ... PY, including multi-line `\`
# continuations, `wrun "... <<'PY' ... PY"`, AND nested Python heredocs inside
# outer Dockerfile `<<'BUILD_EOF'` shell blocks) (#558/#562 P2)
def extract_quoted_py_heredocs(text: str, base_line: int = 1) -> list[tuple[int, str, str]]:
    lines = text.splitlines()
    blocks: list[tuple[int, str, str]] = []
    i = 0
    open_rx = re.compile(r"<<'([A-Za-z0-9_]+)'")
    while i < len(lines):
        m = open_rx.search(lines[i])
        if not m:
            i += 1
            continue
        tag = m.group(1)
        in_wrun_dq = 'wrun "' in lines[i]
        ctx_start = i
        while ctx_start > 0 and lines[ctx_start - 1].rstrip().endswith("\\"):
            ctx_start -= 1
        cmd_ctx = " ".join(lines[ctx_start : i + 1])
        is_py_block = (tag == "PY") or ("python3" in cmd_ctx)
        start_line = base_line + i
        body_lines: list[str] = []
        i += 1
        while i < len(lines):
            cur = lines[i]
            stripped = cur.strip()
            if stripped == tag or (
                in_wrun_dq and cur.lstrip().startswith(f'{tag}"')
            ):
                break
            if in_wrun_dq:
                cur = cur.replace('\\"', '"').replace("\\$", "$").replace("\\\\", "\\")
            body_lines.append(cur)
            i += 1
        body_text = "\n".join(body_lines) + "\n"
        if is_py_block:
            blocks.append((start_line, tag, body_text))
        else:
            # Outer shell heredoc (e.g. Dockerfile `RUN <<'BUILD_EOF'`): recursively extract nested Python heredocs!
            blocks.extend(extract_quoted_py_heredocs(body_text, base_line=start_line + 1))
        i += 1
    return blocks


heredoc_targets = (
    sorted(Path("docker").glob("Dockerfile*"))
    + [Path("start.sh")]
    + sorted(Path("scripts").glob("*.sh"))
)
heredoc_count = 0
per_file_counts: dict[str, int] = {}
for target in heredoc_targets:
    if not target.is_file():
        continue
    txt = target.read_text(encoding="utf-8")
    file_blocks = extract_quoted_py_heredocs(txt)
    per_file_counts[str(target)] = len(file_blocks)
    for idx, (lineno, tag, code) in enumerate(file_blocks, start=1):
        label = f"{target}:{lineno}#heredoc{idx}({tag})"
        compile(code, label, "exec")
        undef = find_undefined_globals_in_source(code, label)
        if undef:
            failures[label] = undef
        heredoc_count += 1

assert per_file_counts.get("start.sh", 0) >= 12, (
    f"Expected >=12 embedded Python heredocs in start.sh, found {per_file_counts.get('start.sh', 0)}"
)
assert per_file_counts.get("docker/Dockerfile.v080", 0) >= 5, (
    f"Expected >=5 embedded Python heredocs in docker/Dockerfile.v080, found {per_file_counts.get('docker/Dockerfile.v080', 0)}"
)
assert heredoc_count >= 17, f"Expected >=17 embedded Python heredocs across Dockerfile* + start.sh + scripts, found {heredoc_count}"
if failures:
    for k, v in sorted(failures.items()):
        print(f"  UNDEFINED GLOBALS in {k}: {v}", file=sys.stderr)
    sys.exit(1)
PY
  ok "symtable zero-undefined-global sweep (patches/, scripts/, docker/Dockerfile*, start.sh)"
else
  bad "symtable undefined-global sweep detected missing imports/globals"
fi

echo "== 3. DRY_RUN=1 ./start.sh operational CLI & Dual-Profile checks =="
for sub in doctor download quantize pack serve stop status logs smoke bench eval realworld probe attach breakdown tune router autoshed seed-recall build-v080 --help; do
  if DRY_RUN=1 ./start.sh "${sub}" >/dev/null 2>&1; then
    ok "DRY_RUN=1 ./start.sh ${sub}"
  else
    bad "DRY_RUN=1 ./start.sh ${sub} failed"
  fi
done

# 3a. Default primary profile: PROFILE=ram-3.04bpw (Uniform 40L TrellisMX K=3 + FULL 3L 5-token DSpark)
# Note: bash 3.2's `printf %q` backslash-escapes commas; strip backslashes when grepping dry-run output.
serve_304="$(DRY_RUN=1 ./start.sh serve 2>&1 | tr -d '\\' || true)"
for required_flag in \
  "PROFILE=ram-3.04bpw" \
  "--memory 112g" \
  "--memory-swap 112g" \
  "--log-opt max-size=100m" \
  "--log-opt max-file=3" \
  "--security-opt seccomp=unconfined" \
  "--ulimit memlock=-1" \
  "--cap-add IPC_LOCK" \
  "--device /dev/infiniband" \
  "vllm serve /models/raw" \
  "--load-format direct" \
  "--dtype bfloat16" \
  "--attention-backend TILELANG" \
  "--linear-backend tilelang" \
  "--moe-backend tilelang" \
  "--block-size 256" \
  "--async-scheduling" \
  "--no-scheduler-reserve-full-isl" \
  "--no-enable-flashinfer-autotune" \
  "--mm-processor-cache-gb 0" \
  "--renderer-num-workers 1" \
  "--generation-config vllm" \
  "--jit-monitor-mode off" \
  "TRANSPORT_MODE=roce" \
  "NCCL_IB_DISABLE=0" \
  "NCCL_IB_ADDR_FAMILY=AF_INET" \
  "NCCL_IB_MERGE_NICS=1" \
  "NCCL_IB_SUBNET_AWARE_ROUTING=1" \
  "NCCL_NET=IB" \
  "NCCL_BUFFSIZE=4194304" \
  "NCCL_PROXY_CPUSET=0-4" \
  "--cpuset-cpus 0-9,15-19" \
  "SPARKNET_ROCE_TOPOLOGY=direct" \
  "SPARKNET_ROCE_HCA=rocep1s0f1,roceP2p1s0f1" \
  "SPARKNET_ROCE_HCA=rocep1s0f0,roceP2p1s0f0" \
  'SPARKNET_ROCE_SUBNETS={"rocep1s0f1":"10.10.23.0/24","roceP2p1s0f1":"10.10.24.0/24"}' \
  'SPARKNET_ROCE_SUBNETS={"rocep1s0f0":"10.10.23.0/24","roceP2p1s0f0":"10.10.24.0/24"}' \
  "SPARKNET_ROCE_ALLREDUCE_CAPACITY_BYTES=4194304" \
  "SPARKNET_ROCE_MAX_COLLECTIVE_BYTES=16777216" \
  "SPARKNET_ROCE_DIRECT_MESH_MB=320" \
  "SPARKNET_ROCE_TIMEOUT_MS=300000" \
  "VLLM_DISABLE_PYNCCL=1" \
  "SPARKNET_ROCE_PROXY_CPU=big" \
  "VLLM_L2_PREFETCH_KERNELS=tilelang" \
  "SPARK_DS41F_DSPARK_MAIN_PROJ_TP=1" \
  "SPARK_DS41F_DSPARK_VOCAB_PARALLEL=1" \
  "PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.6" \
  "MALLOC_ARENA_MAX=2" \
  "TORCH_CUDA_ARCH_LIST=12.1a" \
  "FLASHINFER_CUDA_ARCH_LIST=12.1a" \
  "NCCL_NVLS_ENABLE=0" \
  "NCCL_CUMEM_ENABLE=0" \
  "VLLM_DS41_EXPERT_SLOTS=0" \
  "VLLM_USE_BREAKABLE_CUDAGRAPH=0" \
  "VLLM_DS41_PACKED_BF16_LM_HEAD=0" \
  "SPARK_DS41F_DISPLAY_CARVEOUT_WEIGHTS=1" \
  "SPARK_WORKSPACE_FLOOR_MIB=64" \
  "SPARK_ENGRAM_EARLY_PREFETCH=0" \
  "SPARK_TRELLISMX_AB_FFN=1" \
  "SPARK_DS41F_ENGRAM_PACKED_DIR=" \
  "VLLM_CUDA_PREALLOC_POOL_MIB=0" \
  "MAX_CUDAGRAPH_CAPTURE_SIZE=60" \
  "--headless" \
  "--language-model-only" \
  "--max-model-len 524288" \
  "--max-num-seqs 10" \
  "--max-num-batched-tokens 8320" \
  "--long-prefill-token-threshold 8192" \
  "--kv-cache-memory-bytes 1288490188" \
  "--additional-config" \
  '"display_carveout_weights":true' \
  '"draft_quantization":true' \
  '"prefix_extend":true' \
  '"prefill_layer_segments":{' \
  '"bos_cos_threshold":0.7' \
  "--kv-transfer-config" \
  '"spec_name":"TrellisMXNVMeOffloadingSpec"' \
  '"blocks_per_chunk":1' \
  '"queue_depth":16' \
  ":/var/cache/deepseek-kv" \
  ":/cache/spark-ds41f" \
  "SPARK_NVME_KV_RING_PATH=/var/cache/deepseek-kv/kv_ring.bin" \
  "--prefill-yield short" \
  "--prefill-yield-limit-s 10" \
  "MemAvailable < 1536 MiB (poll 0.25s" \
  "GB10 PMU latch check" \
  '"table_memory":"disk"' \
  '"draft_tensor_parallel_size":2' \
  '"attention_backend":"TILELANG"' \
  '"draft_sample_method":"greedy"' \
  '"rejection_sample_method":"block"' \
  '"enable_adaptive_verification":true' \
  '"cudagraph_mode":"FULL_DECODE_ONLY"' \
  '"cudagraph_capture_sizes":[1,2,3,4,5,6,8,10,12,16,20,24,32,40,48,60]' \
  "SPARK_SPARSE_CUDAGRAPH_BUCKETS=1,2,3,4,5,6,8,10,12,16,20,24,32,40,48,60" \
  '"min_tokens":2048' \
  "ADAPTIVE_VERIFICATION_ROW_COST=0.08" \
  "SPARK_DS41F_UTILITY_DEAD_ROWS=1" \
  "COPY_DRAFTS_MAX_DRAFTS=31" \
  "B12X_P8_UNIFORM_GEN2=1" \
  "B12X_P8_FC1_PREFILL_CTAS_PER_SM=1" \
  "B12X_P8_SELECT_TILE_M32_MAX=256" \
  "SPARK_LM_HEAD_FP8=0" \
  "SPARK_ENGRAM_SLRU=1" \
  "SPARK_ENGRAM_SLRU_BUDGET_MIB=128" \
  "SPARK_TRELLISMX_OVERLAP_SHARED=1" \
  "SPARK_TRELLISMX_FUSED_SP_DEQUANT=1" \
  "SPARK_TRELLISMX_ALIAS_SHARED_OUT=1" \
  "SPARK_TRELLISMX_DIRECT_ROCE=1" \
  "SPARK_TRELLISMX_BANDED_SP=0" \
  "SPARK_TRELLISMX_BANDED_SP_BANDS=10" \
  "SPARK_TRELLISMX_PREPACK_SP=0" \
  "SPARK_P8_ROCE_PDL=1" \
  "SPARK_DYNAMIC_MIXED_PREFILL=1" \
  "SPARK_MIXED_PREFILL_HIGH_C=3" \
  "SPARK_MIXED_PREFILL_CHUNK_HIGH_C=2048" \
  "SPARK_SHORT_INDEXER_SKIP=1" \
  "SPARK_COPY_FIRST=1" \
  "SPARK_COPY_FIRST_PARTIAL=0" \
  "SPARK_COPY_DRAFTER_DUAL_WINDOW=0" \
  "SPARK_SCHEDULER_POLICY=priority" \
  "--scheduling-policy priority" \
  "SPARK_PRIORITY_AGING_S=30" \
  "SPARK_UMA_ADMISSION_FLOOR_MIB=1536" \
  "SPARK_KV_PEER_PROBE_DEADLINE_MS=150" \
  "SPARK_V070_L2_ONCE=0" \
  "SPARK_V070_L2_PERSIST_MB=12" \
  "SPARK_V070_PREFILL_POOL=0" \
  "SPARK_V070_COPY_ELISION=0" \
  "SPARK_V070_RP2_HIST=0" \
  "SPARK_V070_RESERVE_SMS=0" \
  "SPARK_V070_OUTPUT_SLICE=0" \
  "SPARK_V070_ADAPTIVE_TAU=0" \
  "SPARK_V070_C1_DINKELBACH_RC_SCALE=2.75" \
  "SPARK_V070_ROW_PRICE=0" \
  "SPARK_V070_ROW_PRICE_BONUS=0.24" \
  "SPARK_V070_MTP_FRM=0" \
  "SPARK_V070_MTP_FRM_CACHEABLE=0" \
  "SPARK_V070_ENGRAM_RIGHTSIZE=0" \
  "SPARK_V070_ENGRAM_PAR_QD=0" \
  "SPARK_V070_INDEX_STRIP=0" \
  "SPARK_V070_FC2_STRIP=0" \
  "SPARK_V070_WQA_MESH=0" \
  "SPARK_V070_COPY_524K=0" \
  "SPARK_V070_KVPEER_STREAM=0" \
  '"adaptive_verification_single_req_row_cost_scale":1.09375' \
  "SPARK_DSPARK_CHAINED=0" \
  "SPARK_CROSS_SESSION_COPY=0" \
  "SPARK_CROSS_SESSION_QHASH=1" \
  "SPARK_CROSS_SESSION_NONGREEDY=1" \
  "SPARK_CROSS_SESSION_INDEX_PROMPTS=1" \
  "SPARK_CROSS_SESSION_INDEX_PROMPT_MAX_TOKENS=8192" \
  "SPARK_CROSS_SESSION_MAX_ENTRIES=65536" \
  "SPARK_HEADLESS_INLINE_CORE=1" \
  "SPARK_DS41F_DSPARK_DEAD_ROWS_TAU=0.2" \
  "SPARK_EXPERT_BUDGET=0" \
  "SPARK_EXPERT_BUDGET_P=0.95" \
  "SPARK_EXPERT_BUDGET_KCAP=0" \
  "SPARK_EXPERT_BUDGET_MAX_M=512" \
  "SPARK_ATTACH_DIR=/tmp/spark-ds41-attach" \
  ":/tmp/spark-ds41-attach" \
  "OMP_NUM_THREADS=1" \
  "OMP_WAIT_POLICY=PASSIVE" \
  "GOMP_SPINCOUNT=0" \
  "SPARK_TRELLISMX_MTP=auto" \
  "SPARK_TRELLISMX_CSF_INLINE_SCALES=auto" \
  "SPARK_TRELLISMX_GROUPED_TILE_M=0" \
  "SPARK_TRELLISMX_PREFILL_CHUNK=0" \
  "SPARK_TRELLISMX_RP2_DIRECT_MAX_TOKENS=16" \
  "TILELANG_CACHE_DIR=/cache/jit/tilelang" \
  "CUDA_CACHE_PATH=/cache/jit/cuda" \
  "VLLM_CACHE_DIR=/cache/jit/vllm" \
  "VLLM_CACHE_ROOT=/cache/jit/vllm" \
  "XDG_CACHE_HOME=/cache/jit/xdg" \
  ":/cache/jit" \
  "ENABLE_1214_ENCODING_PATCH=1" \
  "VLLM_DSV41_STRUCTURAL_DSML=1" \
  "FLASHINFER_DISABLE_TRTLLM_SPARSE_SM121=1" \
  "SPARK_TRELLISMX_DIR=/models/trellismx" \
  "--trellismx-dir /models/trellismx" \
  "DeepSeek-V4.1-Flash-1214" \
  "DeepSeek-V4.1-Flash-1017" \
  "DeepSeek-V4.1-Flash-TF" \
  "deepseek-v4.1-flash" \
  "deepseek-v4.1-flash-1017" \
  "deepseek-flash" \
  "NVME_URING_QD=4"
do
  if printf '%s\n' "${serve_304}" | grep -Fq -- "${required_flag}"; then
    ok "ram-3.04bpw default serve plan includes ${required_flag}"
  else
    bad "ram-3.04bpw default serve plan missing mandatory flag: ${required_flag}"
  fi
done
if printf '%s\n' "${serve_304}" | grep -Fq -- "--disable-custom-all-reduce"; then
  bad "roce serve plan unexpectedly passed --disable-custom-all-reduce"
else
  ok "roce serve plan preserves sparknet custom AllReduce"
fi
for rejected_ds41f in "--kv-cache-dtype" "--max-parallel-prefills" "max_decode_cudagraph_capture_requests" "FLASHINFER_MLA_SPARSE_DSV41" "SPARKNET_RDMA_DEVICES=" "SPARKNET_IFACES=" "SPARKNET_GID_INDEX=" "SPARKNET_ROCE_GID_INDEX=" "VLLM_IDLE_BURST_COALESCE_MS=" "VLLM_IDLE_BURST_QUIET_MS=" "VLLM_USE_V2_MODEL_RUNNER="; do
  if printf '%s\n' "${serve_304}" | grep -Fq -- "${rejected_ds41f}"; then
    bad "serve plan passed unsupported/conflicting spark-ds41f/sparknet flag: ${rejected_ds41f}"
  else
    ok "serve plan cleanly omits unsupported/conflicting flag ${rejected_ds41f}"
  fi
done
serve_par4="$(DRY_RUN=1 MAX_PARALLEL_PREFILLS=4 ./start.sh serve 2>&1 | tr -d '\\' || true)"
if printf '%s\n' "${serve_par4}" | grep -Fq -- "--max-parallel-prefills 4" \
   && ! printf '%s\n' "${serve_par4}" | grep -Fq -- "--prefill-yield"; then
  ok "MAX_PARALLEL_PREFILLS=4 switches cleanly to --max-parallel-prefills 4 (omits --prefill-yield)"
else
  bad "MAX_PARALLEL_PREFILLS=4 failed mutual-exclusion guard with --prefill-yield"
fi
stop_plan="$(DRY_RUN=1 ./start.sh stop 2>&1 || true)"
if printf '%s\n' "${stop_plan}" | grep -Fq "memguard" \
   && printf '%s\n' "${stop_plan}" | grep -Fq "docker stop -t 15"; then
  ok "stop plan cleans up host memguard watchdogs and stops containers gracefully"
else
  bad "stop plan missing memguard teardown or graceful docker stop -t 15"
fi
serve_priv_ipc="$(DRY_RUN=1 DOCKER_IPC_MODE=private DOCKER_SHM_SIZE=2g ./start.sh serve 2>&1 | tr -d '\\' || true)"
if printf '%s\n' "${serve_priv_ipc}" | grep -Fq -- "--ipc private" \
   && printf '%s\n' "${serve_priv_ipc}" | grep -Fq -- "--shm-size 2g"; then
  ok "DOCKER_IPC_MODE=private DOCKER_SHM_SIZE=2g emits isolated private /dev/shm"
else
  bad "DOCKER_IPC_MODE=private failed validation"
fi
serve_offnode="$(DRY_RUN=1 APISERVER_MODE=offnode ./start.sh serve 2>&1 | tr -d '\\' || true)"
if printf '%s\n' "${serve_offnode}" | grep -Fq -- "--data-parallel-size-local 1" \
   && printf '%s\n' "${serve_offnode}" | grep -Fq -- "--data-parallel-size-local 0" \
   && printf '%s\n' "${serve_offnode}" | grep -Fq -- "--memory 8g --memory-swap 8g" \
   && printf '%s\n' "${serve_offnode}" | grep -Fq -- "--log-opt max-size=100m --log-opt max-file=3" \
   && printf '%s\n' "${serve_offnode}" | grep -Fq -- "would poll headless EngineCore DP RPC port" \
   && ! printf '%s\n' "${serve_offnode}" | grep -Fq -- "would poll http://127.0.0.1:8001/v1/models"; then
  ok "APISERVER_MODE=offnode emits headless head + --memory 8g off-node CPU APIServer + DP RPC wait_ready"
else
  bad "APISERVER_MODE=offnode missing DP-local 1/0, --memory 8g, or DP RPC wait_ready"
fi
serve_vision="$(DRY_RUN=1 ENABLE_VISION=1 KV_CACHE_GIB=0.80 MAX_NUM_SEQS=10 MAX_NUM_BATCHED_TOKENS=4096 MEMGUARD_MIN_AVAIL_MIB=768 ./start.sh serve 2>&1 | tr -d '\\' || true)"
if ! printf '%s\n' "${serve_vision}" | grep -Fq -- "--language-model-only" \
   && printf '%s\n' "${serve_vision}" | grep -Fq -- "SPARK_ENGRAM_SLRU=1" \
   && printf '%s\n' "${serve_vision}" | grep -Fq -- "SPARK_ENGRAM_SLRU_BUDGET_MIB=64" \
   && printf '%s\n' "${serve_vision}" | grep -Fq -- "--max-num-seqs 10" \
   && printf '%s\n' "${serve_vision}" | grep -Fq -- "MemAvailable < 768 MiB"; then
  ok "ENABLE_VISION=1 multimodal recipe auto-selects SPARK_ENGRAM_SLRU_BUDGET_MIB=64 cleanly"
else
  bad "ENABLE_VISION=1 multimodal recipe failed validation"
fi
serve_v04_optin="$(DRY_RUN=1 APISERVER_MODE=offnode SPARK_CROSS_SESSION_COPY=true SPARK_EXPERT_BUDGET=on SPARK_EXPERT_BUDGET_P=0.90 SPARK_EXPERT_BUDGET_CTRL=/tmp/eb-ctrl-test/switch.json SPARK_KV_SHARED_DIR=/tmp/kv-l3-test SPARK_KV_PEER_URLS=http://pair-b:8001 SPARK_KV_PEER_API_KEY=test-peer-key SPARK_KV_PEER_TIMEOUT_S=5 SPARK_REPLICA_ID=pair-a SPARK_ATTACH_REPORT_URL=http://api-host:8001/v1/spark/status/heartbeat SPARK_STATUS_API_KEY=test-status-key SPARK_HEADLESS_INLINE_CORE=0 SPARK_DS41F_DSPARK_DEAD_ROWS_TAU=0.15 SPARK_DS41F_UTILITY_DEAD_ROWS=1 SPARK_DS41F_C1_ROW_COST_SCALE=0.8 DSPARK_ADAPTIVE_ROW_COST=0.025 SPARK_CROSS_SESSION_MAX_ENTRIES=131072 SPARK_CROSS_SESSION_INDEX_PROMPTS=0 SPARK_RECALL_RELAY_URL=http://head-host:8002 ./start.sh serve 2>&1 | tr -d '\\' || true)"
if printf '%s\n' "${serve_v04_optin}" | grep -Fq -- "SPARK_CROSS_SESSION_COPY=true" \
   && printf '%s\n' "${serve_v04_optin}" | grep -Fq -- "/tmp/eb-ctrl-test:/var/cache/deepseek-eb-ctrl" \
   && printf '%s\n' "${serve_v04_optin}" | grep -Fq -- "SPARK_EXPERT_BUDGET_CTRL=/var/cache/deepseek-eb-ctrl/switch.json" \
   && ! printf '%s\n' "${serve_v04_optin}" | grep -Fq -- "SPARK_EXPERT_BUDGET_CTRL=/tmp/eb-ctrl-test/switch.json" \
   && printf '%s\n' "${serve_v04_optin}" | grep -Fq -- "/tmp/kv-l3-test:/var/cache/deepseek-kv-shared" \
   && printf '%s\n' "${serve_v04_optin}" | grep -Fq -- "SPARK_KV_SHARED_DIR=/var/cache/deepseek-kv-shared" \
   && ! printf '%s\n' "${serve_v04_optin}" | grep -Fq -- "SPARK_KV_SHARED_DIR=/tmp/kv-l3-test" \
   && printf '%s\n' "${serve_v04_optin}" | grep -Fq -- "SPARK_KV_PEER_URLS=http://pair-b:8001" \
   && printf '%s\n' "${serve_v04_optin}" | grep -Fq -- "SPARK_KV_PEER_API_KEY=test-peer-key" \
   && printf '%s\n' "${serve_v04_optin}" | grep -Fq -- "SPARK_KV_PEER_TIMEOUT_S=5" \
   && printf '%s\n' "${serve_v04_optin}" | grep -Fq -- "SPARK_REPLICA_ID=pair-a" \
   && printf '%s\n' "${serve_v04_optin}" | grep -Fq -- "SPARK_ATTACH_REPORT_URL=http://api-host:8001/v1/spark/status/heartbeat" \
   && printf '%s\n' "${serve_v04_optin}" | grep -Fq -- "SPARK_STATUS_API_KEY=test-status-key" \
   && printf '%s\n' "${serve_v04_optin}" | grep -Fq -- "SPARK_HEADLESS_INLINE_CORE=0" \
   && printf '%s\n' "${serve_v04_optin}" | grep -Fq -- "SPARK_DS41F_DSPARK_DEAD_ROWS_TAU=0.15" \
   && printf '%s\n' "${serve_v04_optin}" | grep -Fq -- "SPARK_DS41F_UTILITY_DEAD_ROWS=1" \
   && printf '%s\n' "${serve_v04_optin}" | grep -Fq -- "SPARK_DS41F_C1_ROW_COST_SCALE=0.8" \
   && printf '%s\n' "${serve_v04_optin}" | grep -Fq -- "ADAPTIVE_VERIFICATION_ROW_COST=0.025" \
   && printf '%s\n' "${serve_v04_optin}" | grep -Fq -- "SPARK_CROSS_SESSION_MAX_ENTRIES=131072" \
   && printf '%s\n' "${serve_v04_optin}" | grep -Fq -- "SPARK_CROSS_SESSION_INDEX_PROMPTS=0" \
   && printf '%s\n' "${serve_v04_optin}" | grep -Fq -- "SPARK_RECALL_RELAY_URL=http://head-host:8002"; then
  ok "v0.4.x bool aliases, bind-mounts, inline-core, dead-rows, recall & cross-node heartbeat validated"
else
  bad "v0.4.x bool aliases, bind-mounts, inline-core, dead-rows, recall or cross-node heartbeat failed validation"
fi

# 3b. Max-SQNR Hybrid RAM-resident profile: PROFILE=ram-3.14bpw (36L TrellisMX + 4L Native MXFP4, DSPARK=off default)
serve_314="$(DRY_RUN=1 PROFILE=ram-3.14bpw ./start.sh serve 2>&1 | tr -d '\\' || true)"
for required_flag in \
  "PROFILE=ram-3.14bpw" \
  "--memory 112g" \
  "--memory-swap 112g" \
  "--log-opt max-size=100m" \
  "--log-opt max-file=3" \
  "NATIVE_MXFP4_LAYERS=0,1,20,39" \
  "DSPARK_MODE=off" \
  "VLLM_DS41_EXPERT_SLOTS=0" \
  "VLLM_USE_BREAKABLE_CUDAGRAPH=0" \
  "--trellismx-dir /models/trellismx" \
  "FULL_DECODE_ONLY"
do
  if printf '%s\n' "${serve_314}" | grep -Fq -- "${required_flag}"; then
    ok "ram-3.14bpw serve plan includes ${required_flag}"
  else
    bad "ram-3.14bpw serve plan missing mandatory flag: ${required_flag}"
  fi
done

# 3c. Zero-quantization archival profile: PROFILE=native-4.25bpw (DS41EPK2 + PIECEWISE)
serve_425="$(DRY_RUN=1 PROFILE=native-4.25bpw ./start.sh serve 2>&1 || true)"
for required_flag in \
  "PROFILE=native-4.25bpw" \
  "--memory 112g" \
  "--memory-swap 112g" \
  "--log-opt max-size=100m" \
  "--log-opt max-file=3" \
  "VLLM_USE_BREAKABLE_CUDAGRAPH=1" \
  "PIECEWISE" \
  "--expert-pack-dir /models/epk2" \
  "ENC_PIN_RATIO=1.0" \
  "ENABLE_E8M0_LUT2=1" \
  "ENABLE_TWO_WAVE_MOE=1" \
  "ENABLE_L1_STREAM_RING=1"
do
  if printf '%s\n' "${serve_425}" | grep -Fq -- "${required_flag}"; then
    ok "native-4.25bpw serve plan includes ${required_flag}"
  else
    bad "native-4.25bpw serve plan missing mandatory flag: ${required_flag}"
  fi
done

# 3d. ./start.sh quantize dry-run checks (default ram-3.04bpw includes --include-mtp; ram-3.14bpw keeps 4 native layers)
quant_plan_304="$(DRY_RUN=1 ./start.sh quantize 2>&1 || true)"
for qflag in "tools/quantize_trellismx.py" "--include-mtp" "--resume" "--world-size 2" "--exclude manifest.json" "manifest-worker-"; do
  if printf '%s\n' "${quant_plan_304}" | grep -Fq -- "${qflag}"; then
    ok "ram-3.04bpw quantize plan includes ${qflag}"
  else
    bad "ram-3.04bpw quantize plan missing ${qflag}"
  fi
done
quant_plan_314="$(DRY_RUN=1 PROFILE=ram-3.14bpw ./start.sh quantize 2>&1 || true)"
for qflag in "tools/quantize_trellismx.py" "--native-layers 0,1,20,39" "--resume" "--world-size 2"; do
  if printf '%s\n' "${quant_plan_314}" | grep -Fq -- "${qflag}"; then
    ok "ram-3.14bpw quantize plan includes ${qflag}"
  else
    bad "ram-3.14bpw quantize plan missing ${qflag}"
  fi
done

# 3e. Routed L3 200GbE TCP-Ring transport mode (`TRANSPORT_MODE=tcp-ring`) + empty Rail-1 override
serve_tcp="$(DRY_RUN=1 PROFILE=ram-3.04bpw TRANSPORT_MODE=tcp-ring HEAD_CX7_IP=10.10.23.2 WORKER_CX7_IP=10.10.23.3 HEAD_CX7_IF=enp1s0f0np0 WORKER_CX7_IF=enp1s0f1np1 ./start.sh serve 2>&1 | tr -d '\\' || true)"
for required_flag in \
  "TRANSPORT_MODE=tcp-ring" \
  "--disable-custom-all-reduce" \
  "--memory 112g" \
  "--memory-swap 112g" \
  "--log-opt max-size=100m" \
  "--log-opt max-file=3" \
  "NCCL_IB_DISABLE=1" \
  "NCCL_NET=Socket" \
  "NCCL_NET_PLUGIN=none" \
  "NCCL_RUNTIME_CONNECT=0" \
  "NCCL_ALGO=Ring" \
  "NCCL_PROTO=^LL128" \
  "NCCL_MIN_NCHANNELS=1" \
  "NCCL_MAX_NCHANNELS=4" \
  "NCCL_BUFFSIZE=2097152" \
  "NCCL_SOCKET_NTHREADS=1" \
  "NCCL_NSOCKS_PERTHREAD=2" \
  "VLLM_SHARE_PYNCCL_COMMS=1" \
  "VLLM_ENABLE_ROCE_ALLREDUCE=0" \
  "NCCL_SOCKET_IFNAME=enp1s0f0np0" \
  "NCCL_SOCKET_IFNAME=enp1s0f1np1" \
  "GLOO_SOCKET_IFNAME=enp1s0f0np0" \
  "GLOO_SOCKET_IFNAME=enp1s0f1np1" \
  "TP_SOCKET_IFNAME=enp1s0f0np0" \
  "TP_SOCKET_IFNAME=enp1s0f1np1" \
  "ping -M do -s 1472"
do
  if printf '%s\n' "${serve_tcp}" | grep -Fq -- "${required_flag}"; then
    ok "tcp-ring serve plan includes ${required_flag}"
  else
    bad "tcp-ring serve plan missing required flag: ${required_flag}"
  fi
done
for forbidden_tcp in \
  "--device /dev/infiniband" \
  "NCCL_IB_HCA=" \
  "SPARKNET_ROCE_HCA=" \
  "SPARKNET_ROCE_SUBNETS=" \
  "SPARKNET_ROCE_TOPOLOGY=" \
  "SPARKNET_ROCE_TIMEOUT_MS=" \
  "SPARKNET_ROCE_DIRECT_MESH_MB=" \
  "VLLM_DISABLE_PYNCCL=1" \
  "NCCL_NET=IB" \
  "10.10.24.2" \
  "10.10.24.3"
do
  if printf '%s\n' "${serve_tcp}" | grep -Fq -- "${forbidden_tcp}"; then
    bad "tcp-ring serve plan leaked RoCE/Rail-1 flag: ${forbidden_tcp}"
  else
    ok "tcp-ring serve plan cleanly omits ${forbidden_tcp}"
  fi
done

# 3f. Single-rail RoCE empty Rail-1 override (`HEAD_CX7_IP_RAIL1=` must NOT fall back to 10.10.24.2)
doctor_single="$(DRY_RUN=1 TRANSPORT_MODE=roce HEAD_CX7_IP_RAIL1= WORKER_CX7_IP_RAIL1= ./start.sh serve 2>&1 | tr -d '\\' || true)"
for forbidden_r1 in "10.10.24.2" "10.10.24.3" "10.10.24.0/24" "roceP2p1s0f1" "enP2p1s0f1np1"; do
  if printf '%s\n' "${doctor_single}" | grep -Fq -- "${forbidden_r1}"; then
    bad "empty Rail-1 override leaked default Rail-1 value: ${forbidden_r1}"
  else
    ok "empty Rail-1 override cleanly suppressed ${forbidden_r1}"
  fi
done
if printf '%s\n' "${doctor_single}" | grep -Fq -- 'SPARKNET_ROCE_SUBNETS={"rocep1s0f1":"10.10.23.0/24"}'; then
  ok "single-rail RoCE emits 1-key SPARKNET_ROCE_SUBNETS JSON"
else
  bad "single-rail RoCE missing 1-key SPARKNET_ROCE_SUBNETS JSON"
fi

# 3g. `cp .env.example .env` + inline override parity (`MAX_CUDAGRAPH_CAPTURE_SIZE=128`, `PROFILE=native-4.25bpw`, `CSF_INLINE_SCALES=1/0`)
env_tmp="$(mktemp -d)"
cp start.sh "${env_tmp}/start.sh"
cp .env.example "${env_tmp}/.env"
chmod +x "${env_tmp}/start.sh"
env_def="$(DRY_RUN=1 "${env_tmp}/start.sh" serve 2>&1 | tr -d '\\' || true)"
if printf '%s\n' "${env_def}" | grep -Fq '${HOME}'; then
  bad "cp .env.example .env failed to expand \${HOME}"
else
  ok "cp .env.example .env cleanly expanded \${HOME}"
fi
env_cg128="$(DRY_RUN=1 MAX_CUDAGRAPH_CAPTURE_SIZE=128 "${env_tmp}/start.sh" serve 2>&1 | tr -d '\\' || true)"
if printf '%s\n' "${env_cg128}" | grep -Fq '"max_cudagraph_capture_size":128'; then
  ok "cp .env.example .env + inline MAX_CUDAGRAPH_CAPTURE_SIZE=128 passed"
else
  bad "cp .env.example .env + inline MAX_CUDAGRAPH_CAPTURE_SIZE=128 failed"
fi
env_425="$(DRY_RUN=1 PROFILE=native-4.25bpw "${env_tmp}/start.sh" serve 2>&1 | tr -d '\\' || true)"
if printf '%s\n' "${env_425}" | grep -Fq -- "--max-num-seqs 64" \
   && printf '%s\n' "${env_425}" | grep -Fq -- "--gpu-memory-utilization 0.84" \
   && ! printf '%s\n' "${env_425}" | grep -Fq -- "--kv-cache-memory-bytes" \
   && ! printf '%s\n' "${env_425}" | grep -Fq -- "cudagraph_capture_sizes"; then
  ok "cp .env.example .env + PROFILE=native-4.25bpw cleanly inherits archival defaults"
else
  bad "cp .env.example .env + PROFILE=native-4.25bpw leaked ram-* KV/CG defaults"
fi
if DRY_RUN=1 SPARK_TRELLISMX_CSF_INLINE_SCALES=1 SPARK_TRELLISMX_MTP=on "${env_tmp}/start.sh" doctor >/dev/null 2>&1 \
   && DRY_RUN=1 SPARK_TRELLISMX_CSF_INLINE_SCALES=0 SPARK_TRELLISMX_MTP=off "${env_tmp}/start.sh" doctor >/dev/null 2>&1; then
  ok "SPARK_TRELLISMX_CSF_INLINE_SCALES & SPARK_TRELLISMX_MTP accept 0/1/on/off"
else
  bad "SPARK_TRELLISMX_CSF_INLINE_SCALES or SPARK_TRELLISMX_MTP rejected valid config.py value"
fi
rm -rf "${env_tmp}"

echo "== 4. GB10 / SM121 negative safety guards (must reject unsafe flags) =="
check_rejected() {
  local label="$1"
  shift
  if env "$@" DRY_RUN=1 ./start.sh doctor >/dev/null 2>&1; then
    bad "start.sh FAILED to reject unsafe config: ${label}"
  else
    ok "start.sh rejected unsafe config: ${label}"
  fi
}

check_rejected "expandable_segments:True" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
check_rejected "--load-format dummy" EXTRA_ARGS="--load-format dummy"
check_rejected "TRT-LLM sparse decode on SM121" EXTRA_ARGS="--attention-backend trtllm"
check_rejected "VLLM_USE_BREAKABLE_CUDAGRAPH=1 on ram-3.14bpw" PROFILE=ram-3.14bpw VLLM_USE_BREAKABLE_CUDAGRAPH=1
check_rejected "VLLM_DS41_EXPERT_SLOTS=64 on ram-3.14bpw" PROFILE=ram-3.14bpw VLLM_DS41_EXPERT_SLOTS=64
check_rejected "CUDAGRAPH_MODE=PIECEWISE on ram-3.04bpw" PROFILE=ram-3.04bpw CUDAGRAPH_MODE=PIECEWISE
check_rejected "invalid PROFILE=bogus" PROFILE=bogus
check_rejected "invalid TRANSPORT_MODE=bogus" TRANSPORT_MODE=bogus
check_rejected "NCCL_SOCKET_NTHREADS out of range" TRANSPORT_MODE=tcp-ring NCCL_SOCKET_NTHREADS=99
check_rejected "TORCH_CUDA_ARCH_LIST=12.0 (missing 12.1a)" TORCH_CUDA_ARCH_LIST=12.0
check_rejected "NCCL_NVLS_ENABLE=1" NCCL_NVLS_ENABLE=1
check_rejected "NCCL_CUMEM_ENABLE=1" NCCL_CUMEM_ENABLE=1
check_rejected "invalid DSPARK_MODE=bogus" DSPARK_MODE=bogus
check_rejected "invalid SPARK_TRELLISMX_CSF_INLINE_SCALES=bogus" SPARK_TRELLISMX_CSF_INLINE_SCALES=bogus
check_rejected "invalid SPARK_TRELLISMX_MTP=bogus" SPARK_TRELLISMX_MTP=bogus
check_rejected "invalid SPARK_TRELLISMX_GROUPED_TILE_M=128" SPARK_TRELLISMX_GROUPED_TILE_M=128
check_rejected "SPARK_TRELLISMX_PREFILL_CHUNK not multiple of 64" SPARK_TRELLISMX_PREFILL_CHUNK=100
check_rejected "SPARK_TRELLISMX_RP2_DIRECT_MAX_TOKENS > 192" SPARK_TRELLISMX_RP2_DIRECT_MAX_TOKENS=256
check_rejected "ENC_PIN_RATIO out of range" ENC_PIN_RATIO=1.5
check_rejected "DOCKER_MEMORY_LIMIT > 116g (swap-wedge risk)" DOCKER_MEMORY_LIMIT=120g
check_rejected "DOCKER_MEMORY_LIMIT=unlimited (swap-wedge risk)" DOCKER_MEMORY_LIMIT=unlimited
check_rejected "MEMGUARD_MIN_AVAIL_MIB=128 (unsafe low floor)" MEMGUARD_MIN_AVAIL_MIB=128
check_rejected "MEMGUARD_POLL_SEC=10 (too slow for GB10 swap-wedge)" MEMGUARD_POLL_SEC=10
check_rejected "VLLM_DS41_PACKED_BF16_LM_HEAD=1 with DSpark" PROFILE=ram-3.04bpw VLLM_DS41_PACKED_BF16_LM_HEAD=1
check_rejected "B12X_P8_FC1_PREFILL_CTAS_PER_SM=2 (GB10 M=4096 spill trap)" B12X_P8_FC1_PREFILL_CTAS_PER_SM=2
check_rejected "invalid APISERVER_MODE=bogus" APISERVER_MODE=bogus
check_rejected "invalid SPARK_LM_HEAD_FP8=bogus" SPARK_LM_HEAD_FP8=bogus
check_rejected "MAX_PARALLEL_PREFILLS=0" MAX_PARALLEL_PREFILLS=0
check_rejected "KV_CACHE_GIB=0.1 (too small)" KV_CACHE_GIB=0.1
check_rejected "mismatched CUDAGRAPH_CAPTURE_SIZES vs MAX_CUDAGRAPH_CAPTURE_SIZE" CUDAGRAPH_CAPTURE_SIZES=1,2,4 MAX_CUDAGRAPH_CAPTURE_SIZE=64
check_rejected "SPARK_EXPERT_BUDGET_P=0.20 (below 0.50 floor)" SPARK_EXPERT_BUDGET_P=0.20
check_rejected "SPARK_EXPERT_BUDGET_P=1.20 (above 1.00)" SPARK_EXPERT_BUDGET_P=1.20
check_rejected "SPARK_EXPERT_BUDGET_KCAP=500 (above E=384)" SPARK_EXPERT_BUDGET_KCAP=500
check_rejected "SPARK_EXPERT_BUDGET_MAX_M=0" SPARK_EXPERT_BUDGET_MAX_M=0
check_rejected "invalid SPARK_EXPERT_BUDGET=bogus" SPARK_EXPERT_BUDGET=bogus
check_rejected "invalid SPARK_CROSS_SESSION_QHASH=bogus" SPARK_CROSS_SESSION_QHASH=bogus
check_rejected "ROUTER_MAX_INFLIGHT_SKEW=0" ROUTER_MAX_INFLIGHT_SKEW=0
check_rejected "ROUTER_PORT=99999" ROUTER_PORT=99999
check_rejected "DOCKER_LOG_MAX_FILE=0" DOCKER_LOG_MAX_FILE=0
check_rejected "DOCKER_LOG_MAX_SIZE=bad" DOCKER_LOG_MAX_SIZE=bad
check_rejected "invalid SPARK_EXPERT_BUDGET_AUTOSHED=bogus" SPARK_EXPERT_BUDGET_AUTOSHED=bogus
check_rejected "invalid SPARK_HEADLESS_INLINE_CORE=bogus" SPARK_HEADLESS_INLINE_CORE=bogus
check_rejected "SPARK_CROSS_SESSION_MAX_ENTRIES > 262144" SPARK_CROSS_SESSION_MAX_ENTRIES=500000
check_rejected "SPARK_CROSS_SESSION_INDEX_PROMPT_MAX_TOKENS < 64" SPARK_CROSS_SESSION_INDEX_PROMPT_MAX_TOKENS=16
check_rejected "SPARK_DS41F_DSPARK_DEAD_ROWS_TAU > 1.0" SPARK_DS41F_DSPARK_DEAD_ROWS_TAU=2.0
check_rejected "invalid DOCKER_IPC_MODE=bogus" DOCKER_IPC_MODE=bogus
check_rejected "invalid DOCKER_SHM_SIZE=bad" DOCKER_SHM_SIZE=bad
check_rejected "MEMGUARD_SUSTAINED_POLLS=0" MEMGUARD_SUSTAINED_POLLS=0
check_rejected "aligned prefill_layer_segments with LPTT >= MAX_NUM_BATCHED_TOKENS" MAX_NUM_BATCHED_TOKENS=4096 LONG_PREFILL_TOKEN_THRESHOLD=4096
check_rejected "aligned prefill_layer_segments insufficient decode headroom" MAX_NUM_BATCHED_TOKENS=8200 LONG_PREFILL_TOKEN_THRESHOLD=8192
check_rejected "invalid KV_NVME_SPEC_NAME=bogus" KV_NVME_SPEC_NAME=bogus
check_rejected "SPARK_WORKSPACE_FLOOR_MIB out of range" SPARK_WORKSPACE_FLOOR_MIB=9999
check_rejected "SPARKNET_ROCE_DIRECT_MESH_MB out of range" SPARKNET_ROCE_DIRECT_MESH_MB=32
check_rejected "invalid SPARK_TRELLISMX_DIRECT_ROCE=bogus" SPARK_TRELLISMX_DIRECT_ROCE=bogus
check_rejected "SPARK_TRELLISMX_BANDED_SP_BANDS out of range" SPARK_TRELLISMX_BANDED_SP_BANDS=99
check_rejected "SPARK_MIXED_PREFILL_CHUNK not multiple of 256" SPARK_MIXED_PREFILL_CHUNK=3000
check_rejected "ADAPTIVE_VERIFICATION_C1_SCALE out of range" ADAPTIVE_VERIFICATION_C1_SCALE=99.0
check_rejected "invalid SPARK_V070_L2_ONCE=bogus" SPARK_V070_L2_ONCE=bogus
check_rejected "invalid SPARK_V070_RESERVE_SMS=3" SPARK_V070_RESERVE_SMS=3
check_rejected "SPARK_V070_L2_PERSIST_MB out of range" SPARK_V070_L2_PERSIST_MB=99
check_rejected "SPARK_V070_ENGRAM_PAR_QD out of range" SPARK_V070_ENGRAM_PAR_QD=512

echo "== 5. Static config & regression guards =="
env_non_comment="$(grep -vE '^[[:space:]]*#' .env.example || true)"
for forbidden in \
  "expandable_segments:True" \
  "--load-format dummy" \
  "VLLM_USE_BREAKABLE_CUDAGRAPH=1" \
  "NCCL_NVLS_ENABLE=1" \
  "NCCL_CUMEM_ENABLE=1" \
  "trtllm" \
  "use_mmap=true" \
  "LOAD_FORMAT=mmap" \
  "USE_HOST_NCCL=1" \
  "VLLM_DS41_PACKED_BF16_LM_HEAD=1"
do
  if printf '%s\n' "${env_non_comment}" | grep -Fq -- "${forbidden}"; then
    bad ".env.example contains forbidden GB10 setting: ${forbidden}"
  else
    ok ".env.example free of forbidden setting: ${forbidden}"
  fi
done

# Open-source hygiene guard: scan the ENTIRE repo (excluding .git, __pycache__, and this guard script)
if grep -rnIiE --exclude-dir=.git --exclude-dir=__pycache__ --exclude=ci-validate.sh \
  'volta|sparkforge|yee[_-]|[_-]yee|(^|[^a-z])yee([^a-z]|$)|spark-f960|spark-3a84|spark-741a|spark-aliyun|spark-0302|spark-feee|spark-198|spark-214|spark-118|spark-4307|spark-3203|spark-497f|spark-003b|spark-18f2|spark-f0e7|spark-0527|spark-b665|spark-2313|head_118|worker_214|api_198|weilan|welion|jiuhuan|卫蓝|九环|jh81|jh234|jh50|192\.168\.|10\.10\.1\.|10\.10\.23\.127|172\.19\.1\.|39\.106\.|100\.126\.|recall-dfd64de|/Users/wp|/home/voltaai' \
  . >/dev/null 2>&1; then
  bad "open-source hygiene guard found private host/user/IP/brand leak in repo"
else
  ok "open-source hygiene guard clean across entire repo (zero private hosts/users/IPs/tags/brands)"
fi

if grep -nE '(--load-format[= ]+mmap|safetensors.*mmap=True)' start.sh >/dev/null 2>&1; then
  bad "start.sh enables buffered mmap weight loading (risks GB10 page-cache OOM)"
else
  ok "start.sh avoids buffered mmap weight loading"
fi

if grep -q 'os\.fdatasync' tools/ring_download.py && grep -q 'POSIX_FADV_DONTNEED' tools/ring_download.py; then
  ok "tools/ring_download.py enforces fdatasync + POSIX_FADV_DONTNEED"
else
  bad "tools/ring_download.py missing fdatasync or POSIX_FADV_DONTNEED"
fi

echo "== 6. Offline self-tests & unit tests (no GPU) =="
if python3 scripts/benchmark_1214.py --offline-self-test; then
  ok "benchmark_1214.py --offline-self-test"
else
  bad "benchmark_1214.py --offline-self-test failed"
fi

if python3 evals/eval_1214.py --offline-self-test; then
  ok "eval_1214.py --offline-self-test"
else
  bad "eval_1214.py --offline-self-test failed"
fi

if python3 scripts/eval_realworld_scenarios.py --offline-self-test; then
  ok "eval_realworld_scenarios.py --offline-self-test"
else
  bad "eval_realworld_scenarios.py --offline-self-test failed"
fi

if python3 scripts/spark_probe.py --offline-self-test; then
  ok "spark_probe.py --offline-self-test"
else
  bad "spark_probe.py --offline-self-test failed"
fi

if python3 scripts/step_breakdown.py --offline-self-test; then
  ok "step_breakdown.py --offline-self-test"
else
  bad "step_breakdown.py --offline-self-test failed"
fi

if python3 scripts/spark_tune.py --offline-self-test; then
  ok "spark_tune.py --offline-self-test"
else
  bad "spark_tune.py --offline-self-test failed"
fi

if python3 scripts/prefix_router.py --offline-self-test; then
  ok "prefix_router.py --offline-self-test"
else
  bad "prefix_router.py --offline-self-test failed"
fi

if python3 scripts/expert_budget_autoshed.py --offline-self-test; then
  ok "expert_budget_autoshed.py --offline-self-test"
else
  bad "expert_budget_autoshed.py --offline-self-test failed"
fi

if python3 scripts/seed_recall.py --offline-self-test; then
  ok "seed_recall.py --offline-self-test"
else
  bad "seed_recall.py --offline-self-test failed"
fi

if python3 scripts/api_gateway_v062.py --offline-self-test; then
  ok "api_gateway_v062.py --offline-self-test"
else
  bad "api_gateway_v062.py --offline-self-test failed"
fi

if python3 scripts/kvpeer_v062.py --offline-self-test; then
  ok "kvpeer_v062.py --offline-self-test"
else
  bad "kvpeer_v062.py --offline-self-test failed"
fi

if python3 scripts/kvpeer_v070.py --offline-self-test; then
  ok "kvpeer_v070.py --offline-self-test"
else
  bad "kvpeer_v070.py --offline-self-test failed"
fi

if python3 -m unittest discover -s tests -p "test_repo_offline.py" -v; then
  ok "tests/test_repo_offline.py"
else
  bad "tests/test_repo_offline.py failed"
fi

if [[ -f tests/test_1214_encoding_patch.py ]]; then
  if python3 -m unittest discover -s tests -p "test_1214_encoding_patch.py" -v; then
    ok "tests/test_1214_encoding_patch.py"
  else
    bad "tests/test_1214_encoding_patch.py failed"
  fi
fi

if [[ -f tests/test_trellismx_integration.py ]]; then
  if python3 -m unittest discover -s tests -p "test_trellismx_integration.py" -v; then
    ok "tests/test_trellismx_integration.py"
  else
    bad "tests/test_trellismx_integration.py failed"
  fi
fi

if [[ -f tests/test_recall_and_inline.py ]]; then
  if python3 -m unittest discover -s tests -p "test_recall_and_inline.py" -v; then
    ok "tests/test_recall_and_inline.py"
  else
    bad "tests/test_recall_and_inline.py failed"
  fi
fi

if [[ -f tests/test_v043_fixes.py ]]; then
  if python3 -m unittest discover -s tests -p "test_v043_fixes.py" -v; then
    ok "tests/test_v043_fixes.py"
  else
    bad "tests/test_v043_fixes.py failed"
  fi
fi

if [[ -f tests/test_v050_adapter.py ]]; then
  if python3 -m unittest discover -s tests -p "test_v050_adapter.py" -v; then
    ok "tests/test_v050_adapter.py"
  else
    bad "tests/test_v050_adapter.py failed"
  fi
fi

if [[ -f tests/test_v06_hooks.py ]]; then
  if python3 -m unittest discover -s tests -p "test_v06_hooks.py" -v; then
    ok "tests/test_v06_hooks.py"
  else
    bad "tests/test_v06_hooks.py failed"
  fi
fi

for v062_suite in test_v062_kernels.py test_v062_kv_recall.py test_v062_sched_spec.py; do
  if [[ -f "tests/${v062_suite}" ]]; then
    if python3 -m unittest discover -s tests -p "${v062_suite}" -v; then
      ok "tests/${v062_suite}"
    else
      bad "tests/${v062_suite} failed"
    fi
  else
    bad "missing required v0.6.2 test suite tests/${v062_suite}"
  fi
done

for v070_suite in test_v070_l2_once.py test_v070_kernels.py test_v070_spec.py test_v070_kv_memory.py; do
  if [[ -f "tests/${v070_suite}" ]]; then
    if python3 -m unittest discover -s tests -p "${v070_suite}" -v; then
      ok "tests/${v070_suite}"
    else
      bad "tests/${v070_suite} failed"
    fi
  else
    bad "missing required v0.7.0 test suite tests/${v070_suite}"
  fi
done

for v080_suite in test_v080_integration.py test_v080_kernels.py test_v080_spec.py test_v080_kv_memory.py; do
  if [[ -f "tests/${v080_suite}" ]]; then
    if python3 -m unittest discover -s tests -p "${v080_suite}" -v; then
      ok "tests/${v080_suite}"
    else
      bad "tests/${v080_suite} failed"
    fi
  else
    bad "missing required v0.8.0 test suite tests/${v080_suite}"
  fi
done

for v080_cli in scripts/api_gateway_v071.py scripts/kvpeer_v080.py; do
  if [[ -f "${v080_cli}" ]]; then
    if python3 "${v080_cli}" --offline-self-test >/dev/null; then
      ok "${v080_cli} --offline-self-test"
    else
      bad "${v080_cli} --offline-self-test failed"
    fi
  else
    bad "missing required v0.7.1/v0.8.0 standalone daemon ${v080_cli}"
  fi
done

if python3 -c "import sys, unittest; sys.modules['numpy'] = None; sys.modules['torch'] = None; sys.path.insert(0, 'patches'); import spark_ds41_trellismx as pkg; assert pkg.attach_ledger.STACK_VERSION == 'v0.8.0'; suite = unittest.defaultTestLoader.loadTestsFromNames(['tests.test_v062_kernels', 'tests.test_v062_kv_recall', 'tests.test_v062_sched_spec', 'tests.test_v070_l2_once', 'tests.test_v070_kernels', 'tests.test_v070_spec', 'tests.test_v070_kv_memory', 'tests.test_v080_integration', 'tests.test_v080_kernels', 'tests.test_v080_spec', 'tests.test_v080_kv_memory']); res = unittest.TextTestRunner(verbosity=1).run(suite); sys.exit(0 if res.wasSuccessful() else 1)"; then
  ok "stdlib-only (numpy=None, torch=None) v0.6.2 + v0.7.0 + v0.8.0 import & unit suites"
else
  bad "stdlib-only (numpy=None, torch=None) v0.6.2 + v0.7.0 + v0.8.0 import & unit suites failed"
fi

if [[ -f tests/test_trellismx_quantizer.py ]] && python3 -c "import numpy" >/dev/null 2>&1; then
  if python3 -m unittest discover -s tests -p "test_trellismx_quantizer.py" -v; then
    ok "tests/test_trellismx_quantizer.py"
  else
    bad "tests/test_trellismx_quantizer.py failed"
  fi
fi

if [[ -f tests/kernels/test_pack_expert_store.py ]] && python3 -c "import numpy" >/dev/null 2>&1; then
  if python3 tests/kernels/test_pack_expert_store.py; then
    ok "tests/kernels/test_pack_expert_store.py"
  else
    bad "tests/kernels/test_pack_expert_store.py failed"
  fi
fi

if [[ -f tests/kernels/test_hybrid_moe_shared_alias.py ]]; then
  if python3 tests/kernels/test_hybrid_moe_shared_alias.py; then
    ok "tests/kernels/test_hybrid_moe_shared_alias.py"
  else
    bad "tests/kernels/test_hybrid_moe_shared_alias.py failed"
  fi
fi

if [[ "${fail}" -ne 0 ]]; then
  echo "CI validate FAILED" >&2
  exit 1
fi
echo ""
echo "CI validate PASSED (all CPU-only syntax, Dual-Profile DRY_RUN, safety guard, and offline unit gates passed)."
