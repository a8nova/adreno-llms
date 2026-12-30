#!/bin/bash
# Deploy LFM3-1.7B (Q4_0) to an Android device via ADB.
# The 1.1 GB model.q4.bin is pushed once and skipped when the size already matches.
# No CLBlast: every kernel is this port's own, so there is no libclblast.so to push.

set -e

cd "$(dirname "$0")/.."

ADB="${ADB:-adb}"
REMOTE_DIR="${REMOTE_DIR:-/data/local/tmp/lfm3-1-7b}"
BINARY_NAME="lfm3_1_7b_inference"

command -v "$ADB" >/dev/null || { echo "ERROR: adb not found in PATH" >&2; exit 1; }
DEVICES=$("$ADB" devices | grep -c "device$" || true)
[ "$DEVICES" -gt 0 ] || { echo "ERROR: No Android device connected" >&2; exit 1; }
for f in "build/$BINARY_NAME" weights/model.q4.bin weights/model.q4.idx weights/tokenizer.txt; do
    [ -f "$f" ] || { echo "ERROR: $f missing (scripts/build.sh here, scripts/fetch_weights.sh lfm3-1-7b in the repo root)" >&2; exit 1; }
done

echo "Deploying $BINARY_NAME to $REMOTE_DIR ..."
"$ADB" shell "mkdir -p $REMOTE_DIR/kernels $REMOTE_DIR/weights"
"$ADB" push "build/$BINARY_NAME" "$REMOTE_DIR/" >/dev/null
for k in kernels/*.cl; do "$ADB" push "$k" "$REMOTE_DIR/kernels/" >/dev/null; done
"$ADB" push weights/model.q4.idx "$REMOTE_DIR/weights/" >/dev/null
"$ADB" push weights/tokenizer.txt "$REMOTE_DIR/weights/" >/dev/null

LOCAL_SIZE=$(stat -f%z weights/model.q4.bin 2>/dev/null || stat -c%s weights/model.q4.bin)
REMOTE_SIZE=$("$ADB" shell "stat -c%s $REMOTE_DIR/weights/model.q4.bin 2>/dev/null" | tr -d '\r' || true)
if [ "$LOCAL_SIZE" != "$REMOTE_SIZE" ]; then
    echo "Pushing model.q4.bin ($((LOCAL_SIZE / 1048576)) MB, one-time)..."
    "$ADB" push weights/model.q4.bin "$REMOTE_DIR/weights/"
else
    echo "Model unchanged on device: skipped."
fi
"$ADB" shell "chmod +x $REMOTE_DIR/$BINARY_NAME"

echo "Done. To run: ./scripts/run_android.sh \"<prompt>\" [max_tokens]"
