# Bonsai-2.5-27B (ternary, Q2_0) on Adreno (Android)

Prism's Ternary-Bonsai-2.5-27B — a 27B reasoning model with **ternary** weights {-1, 0, +1} —
ported to C++/OpenCL for Adreno 8xx GPUs. The weights stay packed on the GPU at **1.875 bit/weight**
and are never dequantized: the GEMV decodes the base-3 digits in registers and feeds them to the GPU's
int8 dot product against Q8_0-quantized activations.

- **Upstream:** [prism-ml/Ternary-Bonsai-2.5-27B-GGUF](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF), `Ternary-Bonsai-2.5-27B-Q2_0.gguf`
- **Architecture:** `general.architecture = qwen35` — 64 blocks, **hybrid**: 48 Gated-DeltaNet (linear
  attention) + 16 gated full-attention (GQA), Hadamard-rotated weights. The GGUF's MTP head is not used.
- **Images:** Prism's separate vision tower (`Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf`, Qwen3-VL, 27 blocks)
  starts from bonsai-27b's code (`src/vision_model.cpp`, `kernels/vision_*.cl`) with this model's own weights
  (`vision.nnb`) and its own GEMM instead of CLBlast: 0.85 s per photo on the S26+ (117 image tokens),
  1.8 s at full resolution. Image tokens get interleaved multimodal RoPE positions.
- **Precision:** the original. Q2_0 is repacked **losslessly** to base-3 (5 trits per byte, 6.40 GB vs
  7.0 GB raw). Q8_0 activations exactly as llama.cpp's CPU path, fp32 accumulation, fp16 KV cache, fp32 logits.
- **Correctness:** against llama.cpp (CPU, same GGUF): tokenizer match 1.0, teacher-forced next-token
  agreement **99.8%**, top-10 overlap 99.1% over 1549 positions; greedy output exact on all 6 golden prompts.
- **Measured on a Galaxy S26+** (Snapdragon 8 Elite Gen 5, Adreno 840): **9.33 tok/s** plain decode, **13.21 tok/s**
  with MTP speculative decoding (same tokens), 25.6 tok/s prefill, TTFT 3.0 s (77-token prompt, 128 new) — see [BENCHMARK.md](./BENCHMARK.md)
- **Optional MTP draft head** (`weights/mtp.tqb`, 0.24 GB, from `Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf` by
  `scripts/convert_mtp.py`): greedy speculative decoding, lossless (output = plain greedy decoding). Without the
  file, or with `BONSAI_MTP=0`, the engine decodes one token at a time and allocates nothing for it.

## Not the same model as `bonsai-27b`

[`bonsai-27b`](../bonsai-27b/) is Prism's **1-bit** (Q1_0) Bonsai-27B VLM. This is the **ternary**
Bonsai-2.5 release: same `qwen35` hybrid block layout, different weights, a different weight format
(Q2_0 → base-3 instead of Q1_0) and therefore its own GEMV kernels and runtime. The 1-bit port is
smaller (3.6 GB resident); this one carries ~1.6× more bits per weight. Both take images, through the
same vision-tower code, but each has its own tower weights.

## Requirements

- **GPU memory:** 6.40 GB of packed weights go into GPU buffers; peak process memory is **5798 MB** (text), 6309 MB with the MTP draft head.
  Adreno 8xx with ≥ 12 GB RAM. It will not fit an Adreno 6xx/7xx phone.
- **Images:** +0.63 GB on disk (`vision.nnb`). The tower runs before the text weights are loaded and is
  freed after, so it adds little to the peak.
- ~7.1 GB free under `/data/local/tmp`.

## Quickstart

```bash
# 1. Fetch the weights (7.0 GB: model.tqb + tokenizer.tkb + vision.nnb; BONSAI25_NO_VISION=1 skips the tower)
../../../scripts/fetch_weights.sh bonsai-2-5-27b

# 2. Build (NDK r26d)
./scripts/build.sh --release

# 3. Deploy (binary + kernels; model.tqb is pushed once)
./scripts/deploy_android.sh

# 4. Run (raw user message; the chat template is applied for you, thinking on)
./scripts/run_android.sh "Explain quantum computing in simple terms." 256

# 5. With an image (JPEG/PNG; it goes in front of the text)
./scripts/run_android.sh --image photo.jpg "What is on the table?" 256
```

## Converting from GGUF

Not needed to run — `fetch_weights.sh` pulls the converted files. To rebuild them from Prism's release:

```bash
./scripts/convert_gguf.sh --fetch      # downloads the pinned GGUF + mmproj (7.7 GB), ~8 min, numpy only
```

The conversion is deterministic: the pinned GGUF always produces the same `model.tqb`
(sha256 `ac1ab5d5…17e3e`), which the script checks.

## Verifying a change

```bash
./scripts/check_goldens.sh
```

Runs the 6 prompts in `reference/goldens/` on the device and compares all 32 greedy tokens of each
with llama.cpp `a9d27ac` on the CPU. Run it after any change to `src/`, `kernels/`, the NDK or the weights.

```bash
./scripts/check_vision.sh
```

The image path: the tower's output on `reference/vision/cafe.jpg` against the numpy reference
(`scripts/vision_reference.py`, per-token cosine), then the whole model's answer about that image next to
llama.cpp `a9d27ac`'s (`reference/vision/expected.txt`).

## Tuning knobs

`run_android.sh` forwards these:

| env | effect |
|---|---|
| `NNOPT_PROFILE=1` | per-kernel GPU times (event profiling) |
| `NNOPT_DEBUG=1` | `clFinish` after every kernel |
| `NNOPT_PAIR=0` | launch paired matrices (ffn_gate/ffn_up, attn_qkv/attn_gate) separately |
| `NNOPT_PREFILL_BATCH=1` | prefill token by token instead of 8 per pass |
| `BONSAI_VIS_MAX_PX=N` | image size cap in pixels (default 131072 ≈ 128 image tokens; 1003520 = Qwen's full size) |
| `BONSAI_VIS_FP32=1` | run the vision tower's activations in fp32 (default fp16; weights are fp16 and sums fp32 either way) |
| `BONSAI_CTX=N` | warm-session context in tokens (default and maximum 16384; KV is 64 KB a token) |
| `BONSAI_REPLY_ROOM=N` | warm session: tokens kept free for the answer when a turn starts (default 2048, at most half the context) |
| `BONSAI_KEEP_HIST=N` | warm session: when the context fills, tokens of the most recent turns kept and re-read (default 2048; oldest turns dropped first) |
| `BONSAI_KEEP_REPLY=N` | warm session: an answer that reaches the context end goes on in a rebuilt context with its last N tokens (default 2048) |
| `BONSAI_ATTN_SPLIT_MIN=N` | contexts above N positions use the split (flash-decoding) attention, at most N the exact one (default 512) |
| `BONSAI_ATTN=exact\|split` | force one attention path (testing) |
| `BONSAI_ATTN_DEC=v5\|v4\|v3` | decode attention kernel above the split threshold (default v5 `attn_dec5`); `BONSAI_DEC_SPLITS=N` caps its splits (default 32) |
| `BONSAI_MTP=0` | do not load `weights/mtp.tqb` (plain decoding, ~0.5 GB less GPU memory); warm session: `/mtp on\|off` |
| `BONSAI_MTP_DRAFTS=N` | drafts per verify pass, 1..3 (default 1: measured best on the S26+) |
| `BONSAI_MTP_BENCH=off,1,2,3` | one-shot: decode the same prefilled prompt once per variant, print ms/token and whether the tokens match |
| `BONSAI_ATTN_SELFTEST=1`, `BONSAI_ATTN_CHECK=d1,d2,…`, `BONSAI_DEPTH_BENCH=d1,d2,…` | on-device checks: split vs exact on random data; split vs exact logits at those depths of a real prompt; decode/prefill speed at those KV depths |
| `BONSAI_RATE=N` (or `NNOPT_RATE`) | warm session: start with a speed cap of N tokens a second (0 = uncapped, the default); `/rate N` changes it live, mid-reply |
| `BONSAI_RATE_WINDOW_MS=N` | how far the cap's schedule may trail the clock, i.e. how much a slow step can be caught up (default 500) |
| `BONSAI_GPU_YIELD=1` | warm session: GPU-idle gaps between layers so the screen keeps drawing while the model runs (`/yield on\|off` live). Not `NNOPT_GPU_YIELD`: Edgi sets that for every engine |
| `NNOPT_GPU_YIELD_LAYERS=N`, `NNOPT_GPU_YIELD_MS=N` | yield every N layers (default 4) for N ms (default 4) |
| `NNOPT_RATE_LOG=1\|2` | `[rate]` lines every 10 s; 2 also prints `[tok] <epoch ms>` per token (measurements) |

Warm-session commands for agents (all in [docs/AGENT_PROTOCOL.md](../../../docs/AGENT_PROTOCOL.md)):

| stdin | effect |
|---|---|
| `/rate <tok/s>` | speed cap from now on, applied mid-reply; 0 = uncapped. MTP bursts are spaced out; Stop ends a wait at once |
| `/yield on\|off` | the GPU yield above, live |
| `/grammar choices ["a","b"]` | the next reply is exactly one of the strings |
| `/grammar json <schema>` | the next reply is compact JSON of that shape (object, array, string, integer, number, boolean, null, enum, const) |
| `/grammar off` | drop an armed grammar |

A `/grammar` reply has no reasoning block and no MTP (plain decoding with the logits masked on the host), whatever
`/think` and `/mtp` say; `/params` sets its token budget, and a reply that would run past it is steered to close
its value in time. stderr: `GRAMMAR_READY …` / `GRAMMAR_ERROR …` at once, `GRAMMAR_DONE ok|incomplete …` after
the reply.

Measured on a Galaxy S26+ (details in the protocol doc): the cap holds at 2.00 / 3.00 / 5.00 tok/s with MTP on;
off, decode speed is unchanged (11.1 tok/s vs 11.3 on origin/main, within run-to-run spread); 40/40 grammar replies valid at
2.7 s to the first token and 5.5 tok/s; Settings scrolls with 2.2% janky frames with the yield on (1.4% with no
engine).

## Known limits

- Context up to 16384 tokens. Long contexts cost speed and memory (Galaxy S26+, real text): plain decode 9.5 tok/s
  at 0.9k, 9.15 at 3.3k, 8.5 at 7.3k; with MTP (1 draft) 12.35 / 12.1 / 11.0. Prefill 21 → 12 tok/s (a 15k-token
  conversation takes ~16 min to read from scratch). The 16k context adds ~1 GB of KV; the MTP head and the GPU
  copy of the embedding table add ~0.5 GB (GPU buffers 5635 MB plain, 6161 MB with MTP at a short context).
- Full context (warm session): a turn keeps 2048 tokens free for the answer. When the conversation no longer fits,
  the engine drops the OLDEST turns and re-reads the most recent ones that fit in 2048 tokens (~2 min at prefill
  speed); an answer that reaches the context end goes on after re-reading its last 2048 tokens. The 48 recurrent
  layers cannot forget single tokens, so every drop is a re-read, not a shift.
- Prefill batches the weight matmuls 8 tokens at a time; the delta-net recurrence and attention still run
  token by token inside each batch.
- Greedy decoding only. One-shot mode reads one prompt (and at most one image) per process; `--interactive` keeps
  the model loaded across turns.
- An image costs one prefill token per 32x32 pixels after resizing: 128 tokens (~7 s) at the default cap,
  ~980 for a full-size photo.
- The first run after a deploy compiles the kernels (~0.4 s) and caches the binaries in `kernels/cache`.

## Layout

```
bonsai-2-5-27b/
├── CMakeLists.txt
├── kernels/kernels.cl        text-model kernels; split at "//@@ program" into one program each
├── kernels/vision_*.cl       vision tower kernels (shared with bonsai-27b)
├── src/
│   ├── main.cpp              host: load, forward pass (llama.cpp src/models/qwen35.cpp), decode loop
│   ├── cl_loader.cpp         dlopen()s the vendor libOpenCL.so (no link-time OpenCL)
│   ├── tokenizer.{h,cpp}     BPE + Qwen chat template, byte-exact vs llama.cpp
│   ├── vision_model.{h,cpp}  vision tower (shared with bonsai-27b; + vision_dequant.h, vision_reference.h)
│   ├── opencl_context.h      the OpenCL interface vision_model.cpp expects, over main.cpp's context
│   ├── load_image.h          stb_image decode
│   └── unicode_flags.inc     generated by scripts/gen_unicode_flags.py
├── scripts/
│   ├── build.sh  deploy_android.sh  run_android.sh  check_goldens.sh  check_vision.sh
│   ├── convert_gguf.sh       GGUFs -> weights/
│   ├── convert.py            the Q2_0 -> base-3 packer
│   ├── convert_mmproj.py     mmproj GGUF -> vision.nnb
│   ├── convert_mtp.py        MTP draft head of the -mtp GGUF -> mtp.tqb
│   └── vision_reference.py   numpy vision tower (oracle) + compare_vision.py
├── reference/goldens/        6 prompts + llama.cpp's greedy tokens
├── reference/vision/         test image + llama.cpp's greedy answer about it
├── BENCHMARK.md              measurements on the Galaxy S26+
└── weights/                  gitignored; filled by fetch_weights.sh
```

## Licensing

- **Code:** Apache 2.0 (this repo).
- **Weights:** Apache 2.0, copyright Prism ML, Inc. — built from Qwen3.8-27B (Apache 2.0, Alibaba Cloud).
  See the upstream [LICENSE](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF/blob/main/LICENSE)
  and [NOTICE](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF/blob/main/NOTICE.txt).
  Created using Bonsai by Prism ML.
