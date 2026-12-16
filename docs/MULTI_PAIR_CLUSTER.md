# Multi-Pair DGX Spark Cluster — 3-Layer Cache Reuse & Prefix-Affinity Architecture

Scaling **DeepSeek-V4.1-Flash-1214 (763.2B, 512K context, Multimodal Vision + PyAV)** beyond a single `2× NVIDIA DGX Spark` (`TP=2`) pair is straightforward: deploy **`N` independent `2× Spark` replicas** behind a lightweight OpenAI gateway.

However, **naive Round-Robin load balancing destroys 500K context UX**: a returning 500K session or multi-turn agent loop that lands on a different Spark pair falls off a **`135×` latency cliff** (`1.02 s` hot/NVMe reload → **`138.56 s`** cold prefill).

This repository solves multi-pair cache reuse cleanly with a **3-Layer Cache Reuse Architecture** requiring zero proprietary orchestrators:

---

## 1. 3-Layer Multi-Pair Architecture

```text
                       Clients / Coding Agents / IDE / Multimodal Apps
                                             │
                                             ▼
 ┌───────────────────────────────────────────────────────────────────────────────────┐
 │ LAYER 1 — Prefix-Affinity + Bounded-Load Router (`scripts/prefix_router.py`)     │
 │   • Rendezvous (HRW) consistent hash on 256-tok-aligned system/prefix + session  │
 │   • Background `/metrics` load & KV usage scraping (`--max-inflight-skew 2`)     │
 │   • `POST /v1/kv/prewarm?fanout=all|affinity`, `GET /v1/spark/status`,           │
 │     `GET /v1/router/stats`, zero-buffer async SSE streaming & auto-failover      │
 └───────────────────┬───────────────────────────────────────┬───────────────────────┘
                     │ affinity / overflow                   │ affinity / overflow
                     ▼                                       ▼
 ┌───────────────────────────────────────┐   ┌───────────────────────────────────────┐
 │  Replica A (`SPARK_REPLICA_ID=pair-a`)│   │  Replica B (`SPARK_REPLICA_ID=pair-b`)│
 │  2× DGX Spark (TP=2 · 200GbE RoCEv2)  │◄──┼──► 2× DGX Spark (TP=2 · 200GbE RoCEv2)│
 │  • L1 RAM APC (0.68–0.90 GiB)         │   │  • L1 RAM APC (0.68–0.90 GiB)         │
 │  • L2 Local NVMe KV Ring (64 GiB)     │   │  • L2 Local NVMe KV Ring (64 GiB)     │
 │  • Peer HTTP Block Fetch (`:8001`)    │   │  • Peer HTTP Block Fetch (`:8001`)    │
 └───────────────────┬───────────────────┘   └───────────────────┬───────────────────┘
                     │                                           │
                     ▼                                           ▼
 ┌───────────────────────────────────────────────────────────────────────────────────┐
 │ LAYER 2 — Cross-Pair L3 Content-Addressed Shared KV Tier                          │
 │   • `SPARK_KV_SHARED_DIR`: write-once atomic `blocks/<prefix>/<sha256>.kv`        │
 │     on shared NVMe-oF / Lustre / NFS (CRC32 verified, zero file locks)            │
 │   • `SPARK_KV_PEER_URLS`: direct HTTP batch fetch `GET /v1/kv/blocks/{sha256}` /  │
 │     `POST /v1/kv/blocks/fetch` on local L2 miss -> auto-promoted to local L2 NVMe │
 ├───────────────────────────────────────────────────────────────────────────────────┤
 │ LAYER 3 — Multi-Replica Shared `qhash` + Cross-Session Recall Sync                │
 │   • `<SPARK_CROSS_SESSION_COPY_DIR>/replicas/<SPARK_REPLICA_ID>/`                 │
 │   • Atomic per-replica append + periodic peer scan (zero lock contention):        │
 │     Replica B automatically inherits Replica A's `qhash` first-token drafts       │
 └───────────────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Why Cross-Pair KV Reuse Is Uniquely Fast on DeepSeek-V4.1-Flash-1214

Unlike dense GQA/MHA models whose 512K KV cache exceeds `100+ GiB` and is sharded unevenly across TP ranks, DeepSeek-V4.1-Flash-1214's **packed CSA2/DSA latent KV cache** has two decisive properties:

1. **Ultra-compact (`890 B/token`):** A full **`524,288`-token** context (2,048 × 256-token blocks, `227,840 B/block` payload, `229,376 B` 4K-aligned + SWA tail) is only **`450.54 MiB`** total!
2. **100% Content-Addressed & TP-Rank-Invariant:** Every 256-token block is keyed by its exact token-prefix SHA-256 and replicated identically across `TP=2`. Replica B can fetch Replica A's exact blocks bit-for-bit without re-sharding or recomputing a single attention layer.

### Transfer Physics for a Full `524,288`-Token Context (`450.54 MiB`)

| Cache Tier / Inter-Pair Fabric | Practical BW | Raw `450.54 MiB` Transfer | Approx. Returning TTFT | Speedup vs Cold Prefill (`138.56 s`) |
|---|---:|---:|---:|---:|
| **L1 Local RAM APC** *(same pair, hot)* | `273 GB/s` UMA | `0 ms` | **`1.06 s`** *(measured)* | **`130.2×`** |
| **L2 Local NVMe Ring** *(same pair, post-restart)* | `6.59–7.16 GB/s` *(measured)* | `66.8 ms` *(measured)* | **`1.02–1.21 s`** *(measured)* | **`115.0×`–`135.4×`** |
| **L3 Peer Fetch — 200GbE** *(RoCE / multi-stream TCP)* | `~10–18 GB/s` | **`~25–45 ms`** | **`~1.1–1.2 s`** | **`~115×`–`125×`** |
| **L3 Peer Fetch — 100GbE** *(datacenter ToR)* | `~5–9 GB/s` | **`~50–90 ms`** | **`~1.1–1.3 s`** | **`~105×`–`120×`** |
| **L3 Peer Fetch — 25GbE** *(standard enterprise LAN)* | `~2.2–2.8 GB/s` | **`~160–205 ms`** | **`~1.2–1.4 s`** | **`~100×`–`115×`** |
| **L3 Peer Fetch — 10GbE** *(edge / office LAN)* | `~0.95–1.1 GB/s` | **`~410–475 ms`** | **`~1.5–1.7 s`** | **`~80×`–`90×`** |
| **L3 Shared NVMe-oF / NFS** (`SPARK_KV_SHARED_DIR`) | `~1–10 GB/s` | **`~45–450 ms`** | **`~1.1–1.6 s`** | **`~85×`–`125×`** |
| **Cold 500K Prefill (No Reuse / Naive RR Miss)** | `3,604 tok/s` *(measured)* | — | **`138.56 s`** *(measured)* | `1.0×` *(baseline)* |

> Even over a modest **10GbE** link between two Spark pairs, pulling `450.54 MiB` of content-addressed KV blocks takes **under 0.5 seconds** — turning a `138.6 s` round-robin catastrophe into a sub-2-second hit, and automatically promoting those blocks into the receiving pair's local `64 GiB` NVMe ring!

---

## 3. Customer Deployment Topologies

### Topology A — Single-Rack 2 to 8 Spark Pairs (Peer HTTP Fetch + Prefix Router)
*Zero shared filesystem required. Ideal for 4–16 DGX Sparks connected to a 25GbE / 100GbE / 200GbE ToR switch.*

1. **On Replica A (`.env`):**
   ```dotenv
   SPARK_REPLICA_ID=pair-a
   SPARK_KV_PEER_URLS=http://pair-b-api:8001,http://pair-c-api:8001
   ```
2. **On Replica B (`.env`):**
   ```dotenv
   SPARK_REPLICA_ID=pair-b
   SPARK_KV_PEER_URLS=http://pair-a-api:8001,http://pair-c-api:8001
   ```
3. **On the Gateway / CPU Host (starts Layer 1 Prefix-Affinity Router on `:8080`):**
   ```bash
   ROUTER_BACKENDS="http://pair-a-api:8001,http://pair-b-api:8001,http://pair-c-api:8001" \
   ROUTER_PORT=8080 \
   ROUTER_MAX_INFLIGHT_SKEW=2 \
   ./start.sh router
   ```

### Topology B — Shared Storage Fleet (NVMe-oF / Lustre / NFS + Off-Node APIServers)
*Best for large multi-team clusters where shared repos, company knowledge bases, and single-tenant `qhash` continuations are mounted on every pair.*

1. **On every Spark pair (`.env`):**
   ```dotenv
   APISERVER_MODE=offnode
   APISERVER_MEMORY_LIMIT=8g
   SPARK_REPLICA_ID=pair-a                  # unique per pair (pair-a, pair-b, ...)
   SPARK_KV_SHARED_DIR=/mnt/shared-nvme/deepseek-kv-l3
   SPARK_CROSS_SESSION_COPY=1               # single-tenant deployments only
   SPARK_CROSS_SESSION_COPY_DIR=/mnt/shared-nvme/deepseek-copy-l3
   ```
   `./start.sh serve` automatically bind-mounts `SPARK_KV_SHARED_DIR` → `/var/cache/deepseek-kv-shared` on both Head and Worker containers and `SPARK_CROSS_SESSION_COPY_DIR` → `/var/cache/deepseek-copy` on Head.

2. **Prewarm a shared 500K codebase across ALL pairs in one call:**
   ```bash
   curl -fsS "http://gateway:8080/v1/kv/prewarm?fanout=all" \
     -H 'Content-Type: application/json' \
     -d '{"model":"DeepSeek-V4.1-Flash-1214","messages":[{"role":"system","content":"<500k-repo-context>"}]}'
   ```

---

## 4. Operational Endpoints & Telemetry (`scripts/prefix_router.py`)

| Endpoint | Purpose |
|---|---|
| `POST /v1/chat/completions`, `/v1/completions` | Prefix-affinity SSE/HTTP proxy; injects `X-Spark-Backend`, `X-Spark-Route-Mode` (`affinity` \| `overflow` \| `fallback`), `X-Spark-Prefix-Key` (12-hex hash) |
| `POST /v1/kv/prewarm?fanout=affinity\|all` | Hydrates a 500K prefix on its Rendezvous affinity pair (`affinity`) or in parallel across every healthy pair (`all`) |
| `GET /v1/spark/status` | Aggregates per-hook `on / idle / off` status & fallback counters across all Spark pairs |
| `GET /v1/router/stats` | Live `affinity_hit_rate`, `overflow_rate`, `warm_prefixes_tracked`, and per-pair `healthy` / `inflight` / `scraped_running` / `kv_cache_usage` |
| `GET /health` | Returns `200` if `>= 1` Spark pair is healthy, `503` otherwise |

### Sizing & Bounded-Load Tuning Guidelines
- **`ROUTER_MAX_INFLIGHT_SKEW=2` (default):** Keeps returning 500K users pinned to their warm pair unless that pair has `> 2` more active requests than the least-loaded healthy pair (or its KV usage exceeds `--kv-high-water 0.92`), at which point bursts spill cleanly and fetch KV blocks from L3 / peer HTTP.
- **Explicit Session Override:** Clients may pass `X-Affinity-Key: <tenant-or-repo-id>` (or `X-Session-Id`) to override automatic 256-token-aligned system-prefix hashing.
- **Failover:** If a pair goes down, Rendezvous (HRW) hashing deterministically moves only `1/N` of keys to their exact secondary replica with zero cluster-wide cache churn.

---

## 5. `v0.4.0` Verification Status (Layers 1–3)

- **Layer 1 (`scripts/prefix_router.py`):** Verified offline across 3 async mock Spark pairs (`prefix_router.py --offline-self-test`: 256-tok-aligned Rendezvous affinity, Prometheus `/metrics` bounded-load overflow, `POST /v1/kv/prewarm?fanout=all`, aggregated `GET /v1/spark/status`, `GET /v1/router/stats`, and live failover).
- **Layer 2 (`patches/spark_ds41_trellismx/nvme_kv_connector.py` & `kv_prewarm_hook.py`):** `SharedTierKVClient` (`SKV3` write-once CRC32 L3 shared dir + `SKVB` binary HTTP batch peer fetch with circuit breaker, strict 64-hex SHA-256 validation, and local L2 NVMe ring promotion) verified in `tests/test_trellismx_integration.py` AND mounted live on `:8001` (`results/spark-status-v0.4.json`: `GET /v1/kv/blocks/{sha256}`, `POST /v1/kv/blocks/has`, `POST /v1/kv/blocks/fetch`).
- **Layer 3 (`patches/spark_ds41_trellismx/cross_session_copy_hook.py`):** Atomic per-replica `<SPARK_CROSS_SESSION_COPY_DIR>/replicas/<SPARK_REPLICA_ID>/` (`qhash_lru_v1.json` + `ngrams_v1.json`) with 2s `(mtime_ns, size)`-cached peer scan (zero file locks) verified across 2 independent replicas sharing one directory.
