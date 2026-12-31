#!/usr/bin/env bash
# Download all weights/ files for one model (or all models) from the public
# HuggingFace mirror via curl. No huggingface-cli / hf_hub dependency.
# Supports resume and an HF_REPO override for forks.
#
# Usage:
#   ./scripts/fetch_weights.sh <model-name> [--quant fp16|int8|q4]
#   ./scripts/fetch_weights.sh all          [--quant fp16|int8|q4]
#
# Models:
#   granite-4-0-350m  lfm2-5-350m  lfm2-5-vl-450m  mamba-130m  mamba2-130m
#   qwen2-5-0-5b  smollm2-135m-instruct  whisper-tiny  kokoro-82m
#   musicgen-small  seamless-m4t-unity-small  openvoice-v2  smolvlm-256m-instruct
#   pocket-tts  moonshine-tiny  depth-anything-v2-small  stable-audio-open-small
#   functiongemma-270m-it  bonsai (Q1_0 1-bit; fetches 8B + 4B + 1.7B + tokenizer)
#   bonsai-27b (Q1_0 1-bit VLM)  bonsai-2-5-27b (ternary Q2_0, 6.4 GB)
#   magenta-realtime-2  lfm3-1-7b (Q4_0, 1.1 GB)
#   tinyasr (--pack <name>: one of the 38 language packs in 4 bits, about 40 MB; without it en-es-it-pt in fp16)
#
# Per model, this fetches the base set the runtime needs:
#   weights/model.fp16.bin
#   weights/model.fp16.meta.json
#   weights/tokenizer.json          (not for whisper-tiny — ASR has no tokenizer.json)
#   weights/tokenizer_vocab.bin
#
# Optional `--quant int8` also fetches model.int8.bin + model.int8.meta.json
# (currently available for lfm2-5-350m, lfm2-5-vl-450m, and smollm2-135m-instruct).
#
# Optional `--quant q4` also fetches model.q4.bin + model.q4.meta.json
# (currently available for lfm2-5-350m only).
#
# The runtime picks which weights to load at run-time via NNOPT_QUANT=int8|q4
# (see each model's README). Having multiple bundles side-by-side on disk is
# fine — they don't conflict.
#
# OpenELM is NOT here: Apple's ASCL forbids redistribution. Use
# scripts/fetch_openelm_weights.sh which pulls from apple/OpenELM-270M
# directly and converts locally.

set -euo pipefail

HF_REPO="${HF_REPO:-a8nova/adreno-llms-weights}"
HF_BRANCH="${HF_BRANCH:-main}"
HF_BASE="https://huggingface.co/${HF_REPO}/resolve/${HF_BRANCH}"


MODELS=(granite-4-0-350m lfm2-5-350m lfm2-5-vl-450m smolvlm-256m-instruct mamba-130m mamba2-130m qwen2-5-0-5b smollm2-135m-instruct whisper-tiny kokoro-82m pocket-tts musicgen-small seamless-m4t-unity-small openvoice-v2 functiongemma-270m-it moonshine-tiny depth-anything-v2-small stable-audio-open-small bonsai bonsai-27b bonsai-2-5-27b magenta-realtime-2 lfm3-1-7b tinyasr)
BASE_FILES=(model.fp16.bin model.fp16.meta.json tokenizer.json tokenizer_vocab.bin)
# whisper-tiny + moonshine-tiny (ASR), musicgen-small (text→music),
# seamless-m4t-unity-small (speech translation) and functiongemma-270m-it
# (text gen) load tokenizer_vocab.bin directly and have no tokenizer.json, so
# their base set is 3 files.
WHISPER_BASE_FILES=(model.fp16.bin model.fp16.meta.json tokenizer_vocab.bin)
# kokoro-82m (TTS) phonemizes via espeak (assets), openvoice-v2 (voice
# cloning) is audio-to-audio, and depth-anything-v2-small (vision depth)
# takes a pixel tensor — none needs a tokenizer, just model + meta.
KOKORO_BASE_FILES=(model.fp16.bin model.fp16.meta.json)
# stable-audio-open-small is three submodels (T5 conditioning + DiT + VAE):
# DiT+VAE in model.fp16.bin, the T5 encoder, its tokenizer, and the
# seconds-conditioning lookup table. It reads t5_tokenizer.bin only (no
# tokenizer_vocab.bin). Deterministic noise sets ship with the weights so the
# app can stage 4-step (fast) or 8-step (full) quality.
STABLE_AUDIO_BASE_FILES=(model.fp16.bin model.fp16.meta.json t5_encoder.fp16.bin t5_encoder.fp16.meta.json seconds_table.bin t5_tokenizer.bin \
  noise_s4/sigmas.bin noise_s4/init_noise.bin \
  noise_s4/step_noise_0.bin noise_s4/step_noise_1.bin noise_s4/step_noise_2.bin noise_s4/step_noise_3.bin \
  noise_s8/sigmas.bin noise_s8/init_noise.bin \
  noise_s8/step_noise_0.bin noise_s8/step_noise_1.bin noise_s8/step_noise_2.bin noise_s8/step_noise_3.bin \
  noise_s8/step_noise_4.bin noise_s8/step_noise_5.bin noise_s8/step_noise_6.bin noise_s8/step_noise_7.bin)
# pocket-tts (TTS): model + tokenizer_vocab + the 8 selectable v1 voices (raw audio_prompt).
POCKET_BASE_FILES=(model.fp16.bin model.fp16.meta.json tokenizer_vocab.bin \
  voices/alba.fp16.bin voices/azelma.fp16.bin voices/cosette.fp16.bin voices/eponine.fp16.bin \
  voices/fantine.fp16.bin voices/javert.fp16.bin voices/jean.fp16.bin voices/marius.fp16.bin)
# magenta-realtime-2 (live music): transformer + depthformer + style encoder in
# model.fp16.bin, the SpectroStream codec (fp32, with its index), the MusicCoCa
# text tower + SentencePiece vocab for prompts, the iSTFT window, and the two
# op-test fixtures deploy_android.sh requires. No tokenizer_vocab.bin.
MAGENTA_BASE_FILES=(model.fp16.bin model.fp16.meta.json \
  model.codec.f32.bin model.codec.f32.idx model.codec.f32.meta.json \
  musiccoca.fp16.bin musiccoca.fp16.meta.json musiccoca_spm.bin \
  istft_window.bin optest_input.bin optest_source.bin)

# Which models currently have which quant variants published on HF. Update when
# new quant bundles are uploaded.
MODELS_WITH_INT8=(lfm2-5-350m lfm2-5-vl-450m smollm2-135m-instruct)
MODELS_WITH_Q4=(lfm2-5-350m)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

usage() {
  cat <<EOF
Usage: $0 <model-name | all> [--quant fp16|int8|q4]

Models: ${MODELS[*]}

Default fetch set (always pulled): ${BASE_FILES[*]}

--quant int8 → additionally pulls model.int8.bin + model.int8.meta.json
              (available: ${MODELS_WITH_INT8[*]})
--quant q4   → additionally pulls model.q4.bin + model.q4.meta.json
              (available: ${MODELS_WITH_Q4[*]})
--quant fp16 → default behavior (no extra files)

Environment:
  HF_REPO   override the HuggingFace repo (default: a8nova/adreno-llms-weights)
  HF_BRANCH override the revision (default: main)
EOF
  exit 1
}

[ $# -ge 1 ] || usage

target="$1"
shift

QUANT="fp16"
PACK=""
while [ $# -gt 0 ]; do
  case "$1" in
    --quant)
      QUANT="${2:-}"
      shift 2
      ;;
    --quant=*)
      QUANT="${1#--quant=}"
      shift
      ;;
    --pack)
      PACK="${2:-}"
      shift 2
      ;;
    *)
      echo "ERROR: unknown arg '$1'" >&2
      usage
      ;;
  esac
done

case "${QUANT}" in
  fp16|int8|q4) ;;
  *) echo "ERROR: --quant must be one of fp16 / int8 / q4 (got '${QUANT}')" >&2; usage ;;
esac

# Return 0 if the given model is in the given array, 1 otherwise.
_in_array() {
  local needle="$1"; shift
  for m in "$@"; do
    [ "${m}" = "${needle}" ] && return 0
  done
  return 1
}

# Build the per-model file list based on --quant.
file_list_for() {
  local model="$1"
  local files
  if [ "${model}" = "stable-audio-open-small" ]; then
    files=("${STABLE_AUDIO_BASE_FILES[@]}")
  elif [ "${model}" = "kokoro-82m" ] || [ "${model}" = "openvoice-v2" ] || [ "${model}" = "depth-anything-v2-small" ]; then
    files=("${KOKORO_BASE_FILES[@]}")
  elif [ "${model}" = "pocket-tts" ]; then
    files=("${POCKET_BASE_FILES[@]}")    # model + meta + tokenizer_vocab + 8 v1 voices
  elif [ "${model}" = "magenta-realtime-2" ]; then
    files=("${MAGENTA_BASE_FILES[@]}")   # model + codec + MusicCoCa + fixtures (11 files)
  elif [ "${model}" = "whisper-tiny" ] || [ "${model}" = "musicgen-small" ] || [ "${model}" = "seamless-m4t-unity-small" ] || [ "${model}" = "functiongemma-270m-it" ] || [ "${model}" = "moonshine-tiny" ]; then
    files=("${WHISPER_BASE_FILES[@]}")   # model.fp16.bin + meta + tokenizer_vocab.bin
  else
    files=("${BASE_FILES[@]}")
  fi
  if [ "${QUANT}" = "int8" ]; then
    if _in_array "${model}" "${MODELS_WITH_INT8[@]}"; then
      files+=(model.int8.bin model.int8.meta.json)
    else
      echo "    note: ${model} has no published int8 bundle; fetching fp16 only" >&2
    fi
  elif [ "${QUANT}" = "q4" ]; then
    if _in_array "${model}" "${MODELS_WITH_Q4[@]}"; then
      files+=(model.q4.bin model.q4.meta.json)
    else
      echo "    note: ${model} has no published q4 bundle; fetching fp16 only" >&2
    fi
  fi
  printf '%s\n' "${files[@]}"
}

# Local folder name -> HF repo subdir. The instruct ports keep their generic
# local folder names but live under a -instruct path on HF for clarity.
hf_subdir_for() {
  case "$1" in
    qwen2-5-0-5b)  echo "qwen2-5-0-5b-instruct" ;;
    lfm2-5-350m)   echo "lfm2-5-350m-instruct" ;;
    openelm-270m)  echo "openelm-270m-instruct" ;;
    *)             echo "$1" ;;
  esac
}

fetch_one() {
  local model="$1"

  if [ ! -d "${REPO_ROOT}/src/models/${model}" ]; then
    echo "ERROR: unknown model '${model}'" >&2
    return 1
  fi

  local weights_dir="${REPO_ROOT}/src/models/${model}/weights"
  mkdir -p "${weights_dir}"

  # Bonsai-27B: same Q1_0 1-bit format, DIFFERENT architecture (qwen35 hybrid
  # Gated-DeltaNet), so it has its own runtime and its own fetch. Two towers:
  # the 3.8 GB text .nnb and a 630 MB vision tower. The tower is skippable —
  # BONSAI27B_NO_VISION=1 fetches text only, which is 630 MB less to pull for
  # anyone who only wants chat. It is resident-only and needs an 8xx-class GPU.
  if [ "${model}" = "bonsai-27b" ]; then
    echo ">>> bonsai-27b (Q1_0 1-bit, qwen35 hybrid — 3.8 GB text + 0.6 GB vision)"
    local _b27=("bonsai27b.nnb" "tokenizer.json")
    [ -z "${BONSAI27B_NO_VISION:-}" ] && _b27+=("bonsai27b-vision.nnb")
    local f
    for f in "${_b27[@]}"; do
      echo "    ${f}"
      curl --location --continue-at - --fail-with-body --progress-bar \
           --retry 3 --retry-delay 5 \
           --output "${weights_dir}/${f}" "${HF_BASE}/bonsai-27b-q1/${f}"
    done
    echo "    done — total $(du -sh "${weights_dir}" | awk '{print $1}')"
    return 0
  fi

  # Bonsai-2.5-27B: Prism's TERNARY release (Q2_0 repacked base-3, 1.875 bit/weight)
  # of the same qwen35 hybrid. Own runtime and own format: model.tqb + tokenizer.tkb,
  # plus its own 0.6 GB vision tower (vision.nnb — NOT the bonsai-27b one, the weights
  # differ). BONSAI25_NO_VISION=1 skips the tower. BONSAI25_MTP=1 also fetches mtp.tqb, the optional
  # 0.24 GB MTP draft head (speculative decoding). Resident-only: Adreno 8xx with ~6.4 GB of GPU memory.
  if [ "${model}" = "bonsai-2-5-27b" ]; then
    echo ">>> bonsai-2-5-27b (ternary Q2_0, qwen35 hybrid — 6.4 GB text + 0.6 GB vision)"
    local _b25=(model.tqb tokenizer.tkb)
    [ -z "${BONSAI25_NO_VISION:-}" ] && _b25+=(vision.nnb)
    [ -n "${BONSAI25_MTP:-}" ] && _b25+=(mtp.tqb)
    local f
    for f in "${_b25[@]}"; do
      echo "    ${f}"
      curl --location --continue-at - --fail-with-body --progress-bar \
           --retry 3 --retry-delay 5 \
           --output "${weights_dir}/${f}" "${HF_BASE}/bonsai-2-5-27b-q2/${f}"
    done
    echo "    done — total $(du -sh "${weights_dir}" | awk '{print $1}')"
    return 0
  fi

  # LFM3-1.7B: Liquid AI's Q4_0 release in this repo's own format, no model.fp16.*
  if [ "${model}" = "lfm3-1-7b" ]; then
    echo ">>> lfm3-1-7b (Q4_0, 1.1 GB)"
    local f
    for f in model.q4.bin model.q4.idx tokenizer.txt; do
      echo "    ${f}"
      curl --location --continue-at - --fail-with-body --progress-bar \
           --retry 3 --retry-delay 5 \
           --output "${weights_dir}/${f}" "${HF_BASE}/lfm3-1-7b-q4/${f}"
    done
    echo "    done — total $(du -sh "${weights_dir}" | awk '{print $1}')"
    return 0
  fi

  # TinyASR: this port's own index, token table and language masks instead of the meta.json and tokenizer files
  if [ "${model}" = "tinyasr" ] && [ -n "${PACK}" ]; then
    echo ">>> tinyasr ${PACK} (4 bits, about 40 MB)"
    local f
    mkdir -p "${weights_dir}/${PACK}"
    for f in model.int4.bin model.int4.idx tokens.bin mask.bin; do
      echo "    ${f}"
      curl --location --continue-at - --fail-with-body --progress-bar \
           --retry 3 --retry-delay 5 \
           --output "${weights_dir}/${PACK}/${f}" "${HF_BASE}/tinyasr/int4/${PACK}/${f}"
    done
    return 0
  fi
  if [ "${model}" = "tinyasr" ]; then
    echo ">>> tinyasr (fp16, 130 MB)"
    local f
    for f in model.fp16.bin model.fp16.idx tokens.bin mask.bin LICENSE; do
      echo "    ${f}"
      curl --location --continue-at - --fail-with-body --progress-bar \
           --retry 3 --retry-delay 5 \
           --output "${weights_dir}/${f}" "${HF_BASE}/tinyasr/${f}"
    done
    echo "    done — total $(du -sh "${weights_dir}" | awk '{print $1}')"
    return 0
  fi

  # Bonsai is Q1_0 (1-bit .nnb, not model.fp16.bin), and each size lives under
  # its own HF subdir. One dim-generic runtime reads whichever .nnb is in
  # weights/, so fetch ALL sizes (8B + 4B + 1.7B) + the shared tokenizer (every
  # Bonsai size uses the same 151669-entry vocab) — then
  # `./scripts/deploy_android.sh` (8B) and
  # `BONSAI_NNB=bonsai1.7b.nnb ./scripts/deploy_android.sh` both work without a
  # re-fetch. Bonsai-27B is NOT here: it is a different architecture (qwen35
  # hybrid Gated-DeltaNet), not a size this runtime can execute.
  if [ "${model}" = "bonsai" ]; then
    echo ">>> bonsai (Q1_0 1-bit — fetching 8B + 4B + 1.7B + shared tokenizer)"
    local _bonsai=("bonsai-8b-q1/tokenizer.json:tokenizer.json"
                   "bonsai-8b-q1/bonsai8b.nnb:bonsai8b.nnb"
                   "bonsai-4b-q1/bonsai4b.nnb:bonsai4b.nnb"
                   "bonsai-1.7b-q1/bonsai1.7b.nnb:bonsai1.7b.nnb")
    local pair
    for pair in "${_bonsai[@]}"; do
      echo "    ${pair##*:}"
      curl --location --continue-at - --fail-with-body --progress-bar \
           --retry 3 --retry-delay 5 \
           --output "${weights_dir}/${pair##*:}" "${HF_BASE}/${pair%%:*}"
    done
    echo "    done — total $(du -sh "${weights_dir}" | awk '{print $1}')"
    return 0
  fi

  echo ">>> ${model} (--quant ${QUANT})"
  while IFS= read -r f; do
    local dest="${weights_dir}/${f}"
    mkdir -p "$(dirname "${dest}")"          # files may live in a subdir (e.g. voices/<name>.fp16.bin)
    local url="${HF_BASE}/$(hf_subdir_for "${model}")/${f}"
    echo "    ${f}"
    curl --location --continue-at - --fail-with-body --progress-bar \
         --retry 3 --retry-delay 5 \
         --output "${dest}" "${url}"
  done < <(file_list_for "${model}")
  echo "    done — total $(du -sh "${weights_dir}" | awk '{print $1}')"
}

if [ "${target}" = "all" ]; then
  for m in "${MODELS[@]}"; do fetch_one "${m}"; done
else
  found=""
  for m in "${MODELS[@]}"; do
    if [ "${m}" = "${target}" ]; then found="1"; break; fi
  done
  if [ -z "${found}" ]; then
    echo "ERROR: unknown model '${target}'" >&2
    echo "Known models: ${MODELS[*]}" >&2
    exit 1
  fi
  fetch_one "${target}"
fi

echo ""
echo "All requested weights downloaded."
