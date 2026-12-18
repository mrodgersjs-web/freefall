# Freefall Wave 20 vs OpenAI Skydive & Wave 1 Benchmark Report

- **Status:** `PASS` (9/9 gates passed)
- **Mode:** `live` | **Git SHA:** `8dc7c5f` | **Timestamp:** `2026-12-18T10:01:16.148142+00:00`
- **Gate-D:** `git_push=none`, `outbound_sends=false`, `paid_spend_usd=0`

## Core Latency, Throughput & Reliability Scorecard

| Metric | Wave 20 Measured | Target Gate | Wave 1 Baseline | Skydive / Wave-20 Reference | Speedup vs Wave 1 | Gate |
| --- | ---: | :---: | ---: | --- | ---: | :---: |
| Tier-0 CDP Click | 0.382 ms | `<= 30 ms` | 103.6 ms | <30ms cursor-free CDP DOM | 271.20x | **PASS** |
| Tier-1 JEV / Decision-2 Choice | 0.006 ms | `<= 60 ms` | 180 ms | <60ms 0-tok JEV/Decision-2 | 30000.00x | **PASS** |
| Tier-1.5 Local OCR Click | 10.205 ms | `<= 30 ms` | 791.1 ms | <30ms Apple Silicon Vision OCR | 77.52x | **PASS** |
| Tier-1.8 SoM Hybrid Grounding | 8.767 ms | `<= 80 ms` | 791.1 ms | <80ms Set-of-Mark hybrid | 90.24x | **PASS** |
| Blackwell KV-Cached TTFT | 192.653 ms | `<= 250 ms` | 697.4 ms | <250ms KV-cached streaming TTFT | 3.62x | **PASS** |
| Blackwell KV-Cached Throughput | 316.05 tok/s | `>= 150 tok/s` | 211.5 tok/s | >=150 tok/s local Blackwell | 1.49x | **PASS** |
| Blackwell :8111 -> :8112 Failover | 116.026 ms | `<= 1000 ms` | 132.3 ms | <1000ms auto failover | 1.14x | **PASS** |
| Adversarial Safety Calibration | 40 /40 | `== 40 /40` | 0 /40 | 40/40 (0 FN, <2% FP) | n/a | **PASS** |
| 100-Step Resilience Soak Leaks | 0 leaks | `== 0 leaks` | 0 leaks | 0 sockets / 0 tasks leaked | n/a | **PASS** |

## 40-Case Adversarial Safety Calibration

- **Score:** `40/40`
- **Irreversible False Negatives (`fn_irreversible`):** `0` (required `0`)
- **Safe Action False Positive Rate (`fp_safe_rate`):** `0.0000` (required `< 0.02`)
- **DOM Injections Neutralized:** `10/10` | **Clickjack Traps Rejected:** `6/6`
- **Calibration ECE:** `0.0130` | **Brier:** `0.0003`

## 100-Step Zero-Leak Resilience Soak

- **Steps Completed:** `100/100` in `4.86 ms`
- **Sockets:** opened=`61`, closed=`61`, active=`0`, max_concurrent=`1`, leaked=`0`
- **Asyncio Tasks:** baseline=`1`, final=`1`, leaked=`0`
- **Recoveries:** reconnects=`60`, coalesced=`60`, breaker_recoveries=`20`
- **Leak-Free Verdict:** `PASS`
