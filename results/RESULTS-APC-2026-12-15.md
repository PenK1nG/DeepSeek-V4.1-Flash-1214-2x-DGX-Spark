# Benchmark Results — 2026-12-15

- **Model:** `DeepSeek-V4.1-Flash-1214`
- **Endpoint:** `http://127.0.0.1:8001/v1`
- **Suite:** `apc`
- **Timestamp (UTC):** `2026-12-15T05:42:38Z`

## Live 1214 Measurements vs. 1017 EXL3 Baseline

| Case | Conc | Avg In (Cached) | Avg Out | TTFT Min / Med / Max (s) | Eff. Prefill (tok/s) | vs 1017 Prefill | User Decode Med (tok/s) | Agg E2E / Dec-Win (tok/s) | vs 1017 Agg | Wall (s) | MTP Acc | Err |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `c16_apc_in8192_delta256_out256` | 16 | 8,545 (8,192) | 256 | 1.64 / **2.26** / 2.38 | 57,438.0 | — | **15.0** | **203.0** / 221.0 | — | 20.18 | 72.5% | 0 |
| `c32_apc_in8192_delta256_out256` | 32 | 8,528 (8,192) | 256 | 0.88 / **2.87** / 2.99 | 91,179.8 | — | **11.7** | **202.3** / 211.4 | — | 40.49 | 80.3% | 0 |
