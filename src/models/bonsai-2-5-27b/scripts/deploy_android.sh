#!/bin/bash
# Deploy Bonsai-2.5-27B to an Android device via ADB.
# The 6.40 GB model.tqb is pushed ONCE and skipped when the size already matches.
# No CLBlast: the vision tower uses its own GEMM kernel, so there is no libclblast.so to push.

set -e

cd "$(dirname "$0")/.."

ADB="${ADB:-adb}"
# Own directory: /data/local/tmp/bonsai27b belongs to the 1-bit bonsai-27b port.
REMOTE_DIR="${REMOTE_DIR:-/data/local/tmp/bonsai25-27b}"
BINARY_NAME="bonsai25_27b_inference"
BUILD_DIR="build"

if ! command -v $ADB &> /dev/null; then
    echo "ERROR: adb not found in PATH"; exit 1
fi
DEVICES=$($ADB devices | grep -v "List of devices" | grep -c "device$" || true)
if [ "$DEVICES" -eq 0 ]; then
    echo "ERROR: No Android device connected"; exit 1
fi
for f in "$BUILD_DIR/$BINARY_NAME" weights/model.tqb weights/tokenizer.tkb; do
    [ -f "$f" ] || { echo "ERROR: $f missing (build.sh / fetch_weights.sh bonsai-2-5-27b first)" >&2; exit 1; }
done

echo "Deploying $BINARY_NAME to $REMOTE_DIR ..."
$ADB shell "mkdir -p $REMOTE_DIR/kernels $REMOTE_DIR/model"
$ADB push "$BUILD_DIR/$BINARY_NAME" "$REMOTE_DIR/" >/dev/null
for k in kernels/*.cl; do $ADB push "$k" "$REMOTE_DIR/kernels/" >/dev/null; done
# A changed kernels.cl invalidates the per-program binary cache (keyed by source hash), but stale
# entries pile up; drop them on every deploy.
$ADB shell "rm -rf $REMOTE_DIR/kernels/cache"
$ADB push weights/tokenizer.tkb "$REMOTE_DIR/model/" >/dev/null

LOCAL_SIZE=$(stat -f%z weights/model.tqb 2>/dev/null || stat -c%s weights/model.tqb)
REMOTE_SIZE=$($ADB shell "stat -c%s $REMOTE_DIR/model/model.tqb 2>/dev/null" | tr -d '\r' || true)
if [ "$LOCAL_SIZE" != "$REMOTE_SIZE" ]; then
    echo "Pushing model.tqb ($((LOCAL_SIZE / 1048576)) MB, one-time)..."
    $ADB push weights/model.tqb "$REMOTE_DIR/model/"
else
    echo "Model unchanged on device — skipped."
fi

# Vision tower (optional: only needed for --image). Same one-time push rule as model.tqb.
if [ -f weights/vision.nnb ]; then
    VL=$(stat -f%z weights/vision.nnb 2>/dev/null || stat -c%s weights/vision.nnb)
    VR=$($ADB shell "stat -c%s $REMOTE_DIR/model/vision.nnb 2>/dev/null" | tr -d '\r' || true)
    if [ "$VL" != "$VR" ]; then
        echo "Pushing vision.nnb ($((VL / 1048576)) MB, one-time)..."
        $ADB push weights/vision.nnb "$REMOTE_DIR/model/"
    fi
else
    echo "No weights/vision.nnb: text only (fetch_weights.sh bonsai-2-5-27b, or convert_gguf.sh, adds it)."
fi

$ADB shell "chmod +x $REMOTE_DIR/$BINARY_NAME"

echo "==================================="
echo "Deployment complete!"
echo "==================================="
echo "To run: ./scripts/run_android.sh \"<prompt>\" [max_tokens]"
