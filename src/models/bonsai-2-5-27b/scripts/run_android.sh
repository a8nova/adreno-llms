#!/bin/bash
# Run Bonsai-2.5-27B on the Android device.
# Usage: ./scripts/run_android.sh [--image <file.jpg|png>] "<prompt>" [max_tokens] [--ignore-eos]
#
# --image puts the picture in front of the prompt (vision tower; needs model/vision.nnb on the device,
# which deploy_android.sh pushes when weights/vision.nnb exists).
#
# The prompt is the raw user message: the runtime applies the model's chat template (thinking on,
# the template's default system text). Greedy decoding. The answer is printed to stdout; load /
# TTFT / ms-per-token lines go to stderr. Env passes through: NNOPT_PROFILE=1 (per-kernel GPU times),
# NNOPT_DEBUG=1 (sync after every kernel), NNOPT_PAIR=0 (launch paired matrices separately).

set -e

cd "$(dirname "$0")/.."

ADB="${ADB:-adb}"
REMOTE_DIR="${REMOTE_DIR:-/data/local/tmp/bonsai25-27b}"
BINARY_NAME="bonsai25_27b_inference"

IMAGE=""
if [ "${1:-}" = "--image" ]; then
    IMAGE="${2:?--image needs a file}"; shift 2
    [ -f "$IMAGE" ] || { echo "ERROR: $IMAGE not found" >&2; exit 1; }
fi
if [ $# -lt 1 ]; then
    echo "Usage: $0 [--image <file>] \"<prompt>\" [max_tokens] [--ignore-eos]"
    exit 1
fi
PROMPT="$1"
MAX_TOKENS="${2:-128}"
EXTRA="${3:-}"

ENVS=""
for v in NNOPT_PROFILE NNOPT_DEBUG NNOPT_PAIR NNOPT_SK_GROUPS NNOPT_PREFILL_BATCH BONSAI_VIS_MAX_PX BONSAI_VIS_FP32 BONSAI_VIS_GEMM; do
    [ -n "${!v:-}" ] && ENVS="$ENVS $v=${!v}"
done

TMP=$(mktemp)
trap 'rm -f "$TMP"' EXIT
printf '%s' "$PROMPT" > "$TMP"
$ADB push "$TMP" "$REMOTE_DIR/prompt.txt" >/dev/null
IMAGE_ARG=""
if [ -n "$IMAGE" ]; then
    EXT="${IMAGE##*.}"
    $ADB push "$IMAGE" "$REMOTE_DIR/image.$EXT" >/dev/null
    IMAGE_ARG="--image image.$EXT"
fi

echo "Running on device ($MAX_TOKENS tokens max)..." >&2
$ADB shell "cd $REMOTE_DIR && \
    LD_LIBRARY_PATH=/vendor/lib64:\$LD_LIBRARY_PATH $ENVS \
    ./$BINARY_NAME --model-dir model --kernel-dir kernels \
      --prompt-file prompt.txt $IMAGE_ARG --max-new-tokens $MAX_TOKENS $EXTRA \
      --out out.json --metrics metrics.json"

$ADB pull "$REMOTE_DIR/out.json" "$TMP" >/dev/null
python3 -I -c 'import json,sys; print(json.load(open(sys.argv[1]))["text"])' "$TMP"
