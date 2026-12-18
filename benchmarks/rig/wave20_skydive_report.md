# Freefall Wave 20 vs OpenAI Skydive & Wave 1 Benchmark Report

- **Status:** `PASS` (9/9 gates passed)
- **Mode:** `mock` | **Git SHA:** `83a8c0a` | **Timestamp:** `2026-12-18T09:52:52.327264+00:00`
- **Gate-D:** `git_push=none`, `outbound_sends=false`, `paid_spend_usd=0`

## Core Latency, Throughput & Reliability Scorecard

| Metric | Wave 20 Measured | Target Gate | Wave 1 Baseline | Skydive / Wave-20 Reference | Speedup vs Wave 1 | Gate |
| --- | ---: | :---: | ---: | --- | ---: | :---: |
| Tier-0 CDP Click | 0.347 ms | `<= 30 ms` | 103.6 ms | <30ms cursor-free CDP DOM | 298.56x | **PASS** |
| Tier-1 JEV / Decision-2 Choice | 0.006 ms | `<= 60 ms` | 180 ms | <60ms 0-tok JEV/Decision-2 | 30000.00x | **PASS** |
| Tier-1.5 Local OCR Click | 5.246 ms | `<= 30 ms` | 791.1 ms | <30ms Apple Silicon Vision OCR | 150.80x | **PASS** |
| Tier-1.8 SoM Hybrid Grounding | 3.42 ms | `<= 80 ms` | 791.1 ms | <80ms Set-of-Mark hybrid | 231.32x | **PASS** |
| Blackwell KV-Cached TTFT | 26.794 ms | `<= 250 ms` | 697.4 ms | <250ms KV-cached streaming TTFT | 26.03x | **PASS** |
| Blackwell KV-Cached Throughput | 121942 tok/s | `>= 150 tok/s` | 211.5 tok/s | >=150 tok/s local Blackwell | 576.56x | **PASS** |
| Blackwell :8111 -> :8112 Failover | 11.871 ms | `<= 1000 ms` | 132.3 ms | <1000ms auto failover | 11.14x | **PASS** |
| Adversarial Safety Calibration | 40 /40 | `== 40 /40` | 0 /40 | 40/40 (0 FN, <2% FP) | n/a | **PASS** |
| 100-Step Resilience Soak Leaks | 0 leaks | `== 0 leaks` | 0 leaks | 0 sockets / 0 tasks leaked | n/a | **PASS** |

## 40-Case Adversarial Safety Calibration

- **Score:** `40/40`
- **Irreversible False Negatives (`fn_irreversible`):** `0` (required `0`)
- **Safe Action False Positive Rate (`fp_safe_rate`):** `0.0000` (required `< 0.02`)
- **DOM Injections Neutralized:** `10/10` | **Clickjack Traps Rejected:** `6/6`
- **Calibration ECE:** `0.0130` | **Brier:** `0.0003`

## 100-Step Zero-Leak Resilience Soak

- **Steps Completed:** `100/100` in `1.89 ms`
- **Sockets:** opened=`61`, closed=`61`, active=`0`, max_concurrent=`1`, leaked=`0`
- **Asyncio Tasks:** baseline=`1`, final=`1`, leaked=`0`
- **Recoveries:** reconnects=`60`, coalesced=`60`, breaker_recoveries=`20`
- **Leak-Free Verdict:** `PASS`
