#!/bin/bash
# Check the image path on the device. Run after deploy_android.sh (with weights/vision.nnb present).
#
#   1. The vision tower alone (--vision-dump) against the numpy reference (scripts/vision_reference.py,
#      transcribed from transformers' Qwen3VLVisionModel) on reference/vision/cafe.jpg at full
#      resolution (640x480 -> 15x20 = 300 image tokens): cosine per image token.
#   2. The whole model on that image + a question, printed next to llama.cpp a9d27ac's greedy answer for
#      the same input (reference/vision/expected.txt), with the length of the common prefix.
#
# Step 1 needs python3 with numpy and Pillow (the reference takes ~5 min on a laptop; it is cached in
# weights/). Usage: ./scripts/check_vision.sh [--skip-tower]

set -euo pipefail
cd "$(dirname "$0")/.."

ADB="${ADB:-adb}"
REMOTE_DIR="${REMOTE_DIR:-/data/local/tmp/bonsai25-27b}"
BINARY_NAME="bonsai25_27b_inference"
IMG=reference/vision/cafe.jpg
QUESTION="Describe this image in one sentence."
N_TOKENS=96
# Full resolution, as llama.cpp runs it. The runtime's default cap (131072 px) would give 128 tokens.
export BONSAI_VIS_MAX_PX=1003520

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

if [ "${1:-}" != "--skip-tower" ]; then
    REF=weights/vision_ref_cafe.bin
    if [ ! -f "$REF" ]; then
        echo ">>> numpy reference for $IMG (cached in $REF)"
        python3 -I scripts/vision_reference.py weights/vision.nnb "$IMG" "$REF"
    fi
    echo ">>> vision tower on the device"
    $ADB push "$IMG" "$REMOTE_DIR/cafe.jpg" >/dev/null
    $ADB shell "cd $REMOTE_DIR && LD_LIBRARY_PATH=/vendor/lib64:\$LD_LIBRARY_PATH BONSAI_VIS_MAX_PX=$BONSAI_VIS_MAX_PX \
        ./$BINARY_NAME --model-dir model --kernel-dir kernels --image cafe.jpg --vision-dump vis.bin"
    $ADB pull "$REMOTE_DIR/vis.bin" "$TMP/vis.bin" >/dev/null
    python3 -I scripts/compare_vision.py "$TMP/vis.bin" "$REF"
fi

echo ""
echo ">>> whole model: \"$QUESTION\" on $IMG ($N_TOKENS tokens, greedy)"
GOT=$(./scripts/run_android.sh --image "$IMG" "$QUESTION" "$N_TOKENS" --ignore-eos)
WANT=$(cat reference/vision/expected.txt)
python3 -I - "$GOT" "$WANT" <<'EOF'
import sys
got, want = sys.argv[1].strip(), sys.argv[2].strip()
n = 0
while n < min(len(got), len(want)) and got[n] == want[n]:
    n += 1
print("device:    " + got.replace("\n", "\\n"))
print("llama.cpp: " + want.replace("\n", "\\n"))
print(f"\nidentical for the first {n} of {len(want)} characters")
print("(the towers differ in float order, so a late divergence is expected; an early one is a bug)")
EOF
