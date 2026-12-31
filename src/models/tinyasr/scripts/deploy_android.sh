#!/bin/bash
# Deploy TinyASR and one language pack to an Android device via ADB.
# Usage: PACK=<name> ./scripts/deploy_android.sh     the 4-bit pack in weights/<name>/ (about 40 MB)
#        ./scripts/deploy_android.sh                 English, Spanish, Italian and Portuguese in fp16 from weights/ (130 MB)
# The weights are skipped when their size on the device already matches.
# No CLBlast: every kernel is this port's own, so there is no libclblast.so to push.

set -e

cd "$(dirname "$0")/.."

ADB="${ADB:-adb}"
REMOTE_DIR="${REMOTE_DIR:-/data/local/tmp/tinyasr}"
BINARY_NAME="tinyasr_inference"
PACK="${PACK:-}"
DIR="weights${PACK:+/$PACK}"
MODEL="model.$([ -n "$PACK" ] && echo int4 || echo fp16)"
FETCH="scripts/fetch_weights.sh tinyasr${PACK:+ --pack $PACK}"

command -v "$ADB" >/dev/null || { echo "ERROR: adb not found in PATH" >&2; exit 1; }
DEVICES=$("$ADB" devices | grep -c "device$" || true)
[ "$DEVICES" -gt 0 ] || { echo "ERROR: No Android device connected" >&2; exit 1; }
for f in "build/$BINARY_NAME" "$DIR/$MODEL.bin" "$DIR/$MODEL.idx" "$DIR/tokens.bin" "$DIR/mask.bin"; do
    [ -f "$f" ] || { echo "ERROR: $f missing (scripts/build.sh here, $FETCH in the repo root)" >&2; exit 1; }
done

echo "Deploying $BINARY_NAME to $REMOTE_DIR ..."
"$ADB" shell "mkdir -p $REMOTE_DIR/kernels $REMOTE_DIR/$DIR"
"$ADB" push "build/$BINARY_NAME" "$REMOTE_DIR/" >/dev/null
for k in kernels/*.cl; do "$ADB" push "$k" "$REMOTE_DIR/kernels/" >/dev/null; done
for w in "$MODEL.idx" tokens.bin mask.bin; do "$ADB" push "$DIR/$w" "$REMOTE_DIR/$DIR/" >/dev/null; done

LOCAL_SIZE=$(stat -f%z "$DIR/$MODEL.bin" 2>/dev/null || stat -c%s "$DIR/$MODEL.bin")
REMOTE_SIZE=$("$ADB" shell "stat -c%s $REMOTE_DIR/$DIR/$MODEL.bin 2>/dev/null" | tr -d '\r' || true)
if [ "$LOCAL_SIZE" != "$REMOTE_SIZE" ]; then
    echo "Pushing $MODEL.bin ($((LOCAL_SIZE / 1048576)) MB, one-time)..."
    "$ADB" push "$DIR/$MODEL.bin" "$REMOTE_DIR/$DIR/"
else
    echo "Model unchanged on device: skipped."
fi
"$ADB" shell "chmod +x $REMOTE_DIR/$BINARY_NAME"

echo "Done. To run: ${PACK:+PACK=$PACK }./scripts/run_android.sh <clip.wav> <language>"
