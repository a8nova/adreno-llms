# Benchmark log — Bonsai-2.5-27B on Galaxy S26+ (ternary Q2_0)

Device: Samsung Galaxy S26+, Snapdragon 8 Elite Gen 5, **Adreno 840**, 12 GB, Android 16.
Headline measured 2026-12-02, plugged in, screen on.

## Headline

Protocol: `reference/bench_prompt.txt` (77 tokens as the engine reads it), 128 new tokens, `--ignore-eos`,
greedy. 2 warm-up runs per mode, then 5 timed runs × 3 requests per mode, plain and MTP alternating, battery
cooled to ≤ 33 °C before each run; median, with the p10–p90 spread across the 15 requests.

| metric | plain | MTP (`weights/mtp.tqb`, 1 draft) |
|---|---|---|
| decode | **9.33 tok/s** (9.11 – 9.36) | **13.21 tok/s** (12.88 – 13.22) |
| prefill | 25.6 tok/s (24.3 – 25.7) | 25.6 tok/s (25.5 – 25.7) |
| TTFT | 3.01 s (2.99 – 3.17) | 3.00 s (3.00 – 3.02) |
| model load | 4.56 s | 4.89 s |
| peak memory (VmHWM) | 5798 MB | 6309 MB |
| GPU buffers | 5635 MB | 6161 MB |
| weights resident | 6.40 GB, 1.875 bit/weight, never dequantized | + 0.24 GB draft head |

All 30 timed requests produced the same 128 tokens, plain and MTP. MTP accepted 56 of 72 drafts
(1.78 tokens per verify step) on this prompt; on long technical text it accepts fewer (1.6–1.7 tokens per
step, 12.4 tok/s at ~0.9k context).

Previous headline (2026-11-29 build, same protocol): decode 7.16 tok/s (6.46 – 8.23), prefill 17.7 tok/s,
TTFT 4.35 s, load 6.57 s, peak 6459 MB.

On shorter prompts (57–71 tokens, the golden set) decode runs 119–121 ms/token (8.3 tok/s) and TTFT
2.6–3.1 s. Long answers slow down as the context grows and the phone heats: the same build gave
127 ms/token over a 441-token answer on a rested phone and 152 ms/token right after a 4-minute run.

## Correctness

Reference: llama.cpp `a9d27ac` (b11556) on the CPU, same GGUF. 12 prompts (6 public + 6 held out), 1549 scored positions.

| check | result | bar |
|---|---|---|
| tokenizer match | 1.0 | 1.0 |
| teacher-forced next-token agreement | **0.998** | ≥ 0.98 |
| top-10 overlap | 0.991 | ≥ 0.90 |
| greedy prefix (mean fraction before first divergence) | 0.969 | ≥ 0.75 |
| greedy exact, 32 tokens | 11/12 (all 6 goldens) | |

## Images

Galaxy S26+ (Adreno 840), 2026-11-30, 640x480 photo, single runs.

| image size | image tokens | vision step | prefill to first token | decode |
|---|---|---|---|---|
| default cap (131072 px) | 117 | **0.85 s** (was 4.4 - 6.1 s) | 8.1 - 12.2 s | 5.0 - 6.7 tok/s |
| full (`BONSAI_VIS_MAX_PX=1003520`) | 300 | **1.8 s** (was 9.3 - 10.1 s) | 16.6 - 18.1 s | 6.7 - 7.6 tok/s |

Vision step = image decode + tower init + encode. The tower's speed-up (own GEMM at 648-827 GFLOP/s instead
of CLBlast's ~365, weights expanded on the GPU and overlapped, cached kernel binaries, attention as two
GEMMs, fp16 activations). Prefill/decode columns are from the
earlier runs; prefill of the image tokens is now most of the wait.

Correctness: full-resolution `reference/vision/cafe.jpg`, 96 greedy tokens identical to llama.cpp `a9d27ac`
(434/434 characters). Tower output vs llama.cpp's clip encoder: mean cosine 0.99966 over 300 tokens
(0.99967 with `BONSAI_VIS_FP32=1`). The tower runs before the text weights load and is freed first; the
peak with an image was not re-measured.

## Roofline

Decode streams ~6.05 GB of packed weights per token (everything except the token embedding,
whose one row per token is decoded on the CPU). The 2026-11-29 build measured 128.7 ms/token = **47 GB/s**,
against a measured GPU read ceiling of 73 GB/s on this phone. For this access pattern the
pure-read microbenchmark tops out at 43–53 GB/s on the large matrices, so the GEMV is at its
per-launch read ceiling; small matrices (attn_k/v, 1024 rows) are launch-bound.

| decode | weight traffic | % of 73 GB/s |
|---|---|---|
| 7.2 tok/s (today, 128-token prompt) | 43 GB/s | 59% |
| 8.3 tok/s (today, short prompt) | 50 GB/s | 69% |
| 10 tok/s | 61 GB/s | 83% |

## Optimization ladder

| change | result |
|---|---|
| row-major GEMV, 16 rows/group | 80 ms per ffn_gate (0.26 GB/s) |
| K-major uint planes, 1 row/work-item, split-K | 5.6 ms |
| `dot_4x8packed_us_int` instead of char4 converts (char4 spilled, 1312 B private) | **0.49 ms = 42 GB/s** |
| activations staged in local memory (decode GEMV) | 235 → 131.5 ms/token |
| batched prefill GEMM, 8 tokens, staged activations | TTFT 16.3 → 3.15 s |
| gdn_step 48×512 → 192×128 groups | 131.5 → 128.7 ms/token |
| paired launches (gate+up, qkv+gate) | −1%, tokens identical |
| attention softmax factors once per group | 137 → 127 ms/token on long answers |

Losers: 2 or 4 rows per work-item (slower), local staging of x in the split-K GEMV (2× slower),
vector loads (no gain over the read ceiling), TB=16 prefill (rebooted the phone).
