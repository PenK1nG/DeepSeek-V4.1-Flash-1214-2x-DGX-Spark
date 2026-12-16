# DeepSeek-V4.1-Flash-1214 v0.3.0 + 43L LDLQ (ENABLE_VISION=1) — Real-World Scenario Evaluation (`c <= 10`, `500K` Context)

- **Engine:** `DeepSeek-V4.1-Flash-1214 v0.3.0 + 43L LDLQ (ENABLE_VISION=1)`
- **Model:** `DeepSeek-V4.1-Flash-1214`
- **Timestamp (UTC):** `2026-12-16T03:36:01Z`
- **Overall Verdict:** **PASS** (`1/1` scenarios passed)

## Executive Scorecard

| # | Scenario | Status | Key Latency / TTFT | Decode / Agg Speed | Correctness | DSpark Accept |
|---|---|---|---:|---:|---|---:|
| 5 | Vision + PyAV Video (Opt-In) | **PASS** | Multi-img `0.6087s` / Video `0.4813s` | `pyav_decoded_frames` | `3/3` checks (3-img + tool-mm + 3-frame video) | 84.4% |
