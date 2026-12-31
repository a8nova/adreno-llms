---
license: apache-2.0
tags:
  - adreno
  - android
  - opencl
  - mobile
  - on-device-inference
---

# adreno-llms-weights

Pre-converted **fp16 weights** for the model ports in [adreno-llms](https://github.com/a8nova/adreno-llms) — small language models hand-tuned for **Adreno 6xx GPUs on non-flagship Android phones**.

These binaries are NOT directly compatible with HuggingFace `transformers` or PyTorch. They use a custom layout produced by [NNOpt](mailto:a8nova@gmail.com) and are consumed by the C++/OpenCL inference binaries in the GitHub repo above.

## Usage

```bash
git clone https://github.com/a8nova/adreno-llms.git
cd adreno-llms
./scripts/fetch_weights.sh smollm2-135m-instruct   # pulls from this repo
cd src/models/smollm2-135m-instruct
NNOPT_DTYPE=fp16 ./scripts/build.sh --release
NNOPT_DTYPE=fp16 ./scripts/deploy_android.sh
NNOPT_DTYPE=fp16 ./scripts/run_android.sh "Once upon a time" 64
```

See [the GitHub repo README](https://github.com/a8nova/adreno-llms) for full setup, hardware requirements, and per-model performance numbers (5-run warm median on Motorola Razr 2020 / Adreno 618).

## Models in this repo

Decode tok/s = 5-run warm median, fp16, greedy (`temperature=0, seed=42`), 32-token generation, on Motorola Razr 2020 (Adreno 618), measured 2026-05-06.

| Path | Upstream | Params | Decode tok/s | License of upstream weights |
|---|---|---:|---:|---|
| `mamba2-130m/model.fp16.bin` | [state-spaces/mamba2-130m](https://huggingface.co/state-spaces/mamba2-130m) | 130M | 23.18 | Apache 2.0 |
| `mamba-130m/model.fp16.bin` | [state-spaces/mamba-130m-hf](https://huggingface.co/state-spaces/mamba-130m-hf) | 130M | 22.15 | Apache 2.0 |
| `smollm2-135m-instruct/model.fp16.bin` | [HuggingFaceTB/SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) | 135M | 14.57 | Apache 2.0 |
| `lfm2-5-350m-instruct/model.fp16.bin` | [LiquidAI/LFM2.5-350M](https://huggingface.co/LiquidAI/LFM2.5-350M) | 350M | 10.20 | Liquid AI Open License |
| `lfm3-1-7b-q4/model.q4.bin` | [LiquidAI/LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B) | 1.7B | 47 on Galaxy S25 Ultra, 21 on Pixel 8 Pro | LFM Open License v1.0 (see the bundled LICENSE and NOTICE.txt) |
| `qwen2-5-0-5b-instruct/model.fp16.bin` | [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) | 500M | 8.45 | Apache 2.0 |
| `whisper-tiny/model.fp16.bin` | [openai/whisper-tiny](https://huggingface.co/openai/whisper-tiny) | 39M | ASR (see repo) | Apache 2.0 |
| `kokoro-82m/model.fp16.bin` | [hexgrad/Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) | 82M | TTS (see repo) | Apache 2.0 |
| `musicgen-small/model.fp16.bin` | [facebook/musicgen-small](https://huggingface.co/facebook/musicgen-small) | ~590M | text→music (see repo) | CC-BY-NC 4.0 |
| `seamless-m4t-unity-small/model.fp16.bin` | [facebook/seamless-m4t-unity-small](https://huggingface.co/facebook/seamless-m4t-unity-small) | ~323M | S2ST/S2TT (see repo) | CC-BY-NC 4.0 |
| `openelm-270m-instruct/` (companion files only) | [apple/OpenELM-270M-Instruct](https://huggingface.co/apple/OpenELM-270M-Instruct) | 270M | 4.47 | Apple ASCL — fetch + convert locally |
| `openvoice-v2/model.fp16.bin` | [myshell-ai/OpenVoiceV2](https://huggingface.co/myshell-ai/OpenVoiceV2) | ~32M | voice cloning (see repo) | MIT |
| `pocket-tts/model.fp16.bin` | [kyutai/pocket-tts](https://huggingface.co/kyutai/pocket-tts) | ~100M | TTS (see repo) | see upstream (gated repo) |
| `moonshine-tiny/model.fp16.bin` | [UsefulSensors/moonshine-tiny](https://huggingface.co/UsefulSensors/moonshine-tiny) | ~27M | streaming ASR (see repo) | MIT |
| `tinyasr/int4/<pack>/model.int4.bin` (38 packs) | [TelegramMessenger/TinyASR](https://huggingface.co/TelegramMessenger/TinyASR) | 66M each | 73 languages, 154× real time on Galaxy S25, 20× on Galaxy A16 | Apache-2.0 (see the bundled LICENSE) |
| `tinyasr/model.fp16.bin` | [TelegramMessenger/TinyASR](https://huggingface.co/TelegramMessenger/TinyASR) | 66M | 106× real time on Galaxy S25, 21× on Galaxy A16 | Apache-2.0 (see the bundled LICENSE) |
| `depth-anything-v2-small/model.fp16.bin` | [depth-anything/Depth-Anything-V2-Small-hf](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf) | ~25M | depth estimation (see repo) | Apache 2.0 |
| `stable-audio-open-small/model.fp16.bin` | [stabilityai/stable-audio-open-small](https://huggingface.co/stabilityai/stable-audio-open-small) | ~341M | text→audio (see repo) | Stability AI Community License |
| `bonsai-2-5-27b-q2/model.tqb` | [prism-ml/Ternary-Bonsai-2.5-27B-GGUF](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF) | 27B | 9.33 (13.21 with `mtp.tqb`) on Adreno 840 (Galaxy S26+) | Apache 2.0 (Prism ML; see the bundled NOTICE.txt) |
| `bonsai-2-5-27b-q2/vision.nnb` | [prism-ml/Ternary-Bonsai-2.5-27B-GGUF](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF) (`mmproj-Q8_0`) | 0.46B vision tower | — | Apache 2.0 (Prism ML) |
| `bonsai-2-5-27b-q2/mtp.tqb` | [prism-ml/Ternary-Bonsai-2.5-27B-GGUF](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF) (`Q2_0-mtp`, blk.64) | MTP draft head (optional) | 12.4 with MTP on Adreno 840 (Galaxy S26+) | Apache 2.0 (Prism ML; see the bundled NOTICE.txt) |
| `magenta-realtime-2/` (11 files) | [google/magenta-realtime-2](https://huggingface.co/google/magenta-realtime-2) | 230M | live music, real time on Adreno 840 (see repo) | CC BY 4.0 |

**Magenta RealTime 2 attribution.** The files under `magenta-realtime-2/` are Copyright 2026 Google LLC (Google DeepMind), from [google/magenta-realtime-2](https://huggingface.co/google/magenta-realtime-2), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes made here: converted to this runtime's layout (fp16 transformer weights, fp32 SpectroStream codec, and the MusicCoCa text tower and SentencePiece vocab extracted from Google's release). They are not retrained or fine-tuned. Google's usage terms on the model card also apply. This mirror is not affiliated with or endorsed by Google.

**OpenELM-270M-Instruct is partially hosted here.** Under `openelm-270m-instruct/` you'll find only the small companion files:

```
openelm-270m-instruct/model.fp16.meta.json     # tensor layout for the C++ runtime
openelm-270m-instruct/tokenizer.json           # HuggingFace tokenizer config
openelm-270m-instruct/tokenizer_vocab.bin      # vocab + merges (binary)
```

The actual `model.fp16.bin` is **NOT redistributed** — Apple's [Apple Sample Code License](https://huggingface.co/apple/OpenELM-270M/blob/main/LICENSE) restricts that. Instead, `scripts/fetch_openelm_weights.sh` in the GitHub repo pulls `apple/OpenELM-270M`'s safetensors directly from Apple's HF and runs `scripts/convert_openelm_weights.py` to produce the binary locally using the layout described in `model.fp16.meta.json`.

## How were these produced?

Every binary in this repo was generated by **[NNOpt](mailto:a8nova@gmail.com)** — a coding agent for porting and optimizing neural networks for Android embedded targets. None of the kernels, layouts, or build tooling in the consumer repo was hand-written.

If you have a model you want running on Adreno, Snapdragon, Mali, or any Android device with this kind of polish, **try it at [nnopt.dev](https://nnopt.dev)**, open to everyone, or email a8nova@gmail.com.

## License

- These conversion artifacts: Apache 2.0 (re-publish freely, attribute the upstream model).
- Underlying model weights: each carries its upstream license (see the table above). Users are responsible for compliance.
