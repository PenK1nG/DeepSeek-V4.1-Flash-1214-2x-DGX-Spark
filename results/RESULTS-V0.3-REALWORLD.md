# DeepSeek-V4.1-Flash-1214 v0.3.0 + 43L LDLQ (2x DGX Spark) — Real-World Scenario Evaluation (`c <= 10`, `500K` Context)

- **Engine:** `DeepSeek-V4.1-Flash-1214 v0.3.0 + 43L LDLQ (2x DGX Spark)`
- **Model:** `DeepSeek-V4.1-Flash-1214`
- **Timestamp (UTC):** `2026-12-16T03:06:48Z`
- **Overall Verdict:** **PASS** (`4/4` scenarios passed)

## Executive Scorecard

| # | Scenario | Status | Key Latency / TTFT | Decode / Agg Speed | Correctness | DSpark Accept |
|---|---|---|---:|---:|---|---:|
| 1 | Agentic Coding + `<｜DSML｜>` Tools | **PASS** | T1 `0.4191s` / T3 `0.4332s` | Patch **`161.2 tok/s`** (`6.21 ms`) | `3/3` turns (5/5 unit tests) | 85.6% |
| 2 | 500K Codebase Deep-Dive (`498,585` tok) | **PASS** | Cold `149.2322s` → Return **`1.0594s`** (`140.87×`, prewarm `1007.41ms`) | Prefill `3,341.0 tok/s` | `3/3` facts + citations + xref | 82.2% |
| 3 | `<think>` Math + Bilingual ZH/EN | **PASS** | Free-text TPOT `21.34 ms` | Math `68.1` / Free **`47.0 tok/s`** | `3/3` tasks | 61.4% |
| 4 | 10-User Mixed Office (`c=10`) | **PASS** | TTFT p50 `1.16s` / p95 **`9.617s`**; TPOT p50 `46.4ms` / p95 `62.11ms` | Agg **`98.4 tok/s`** (E2E `90.7`) | **`10/10` (`100.0%`)**, err `0` | 85.7% |

## Scenario 4 Cohort Breakdown (`c=10` Simultaneous)

| Cohort | Users | Passed | Errors | TTFT p50 (s) | TTFT p95 (s) | TPOT p50 (ms) | TPOT p95 (ms) | Decode p50 (tok/s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `coding` | 3 | 3/3 | 0 | 1.16 | 1.16 | 60.49 | 61.56 | 16.7 |
| `rag` | 3 | 3/3 | 0 | 9.617 | 9.617 | 22.76 | 27.49 | 45.0 |
| `reasoning` | 2 | 2/2 | 0 | 1.159 | 1.159 | 45.8 | 45.91 | 21.9 |
| `tool_agent` | 2 | 2/2 | 0 | 1.59 | 1.978 | 54.67 | 61.68 | 18.9 |
