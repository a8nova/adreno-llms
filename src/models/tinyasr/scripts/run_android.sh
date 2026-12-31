#!/bin/bash
# Transcribe a 16 kHz WAV on the Android device.
# Usage: [PACK=<name>] ./scripts/run_android.sh <clip.wav> <language> [more options, e.g. --repeat 3]
# PACK is the language pack given to deploy_android.sh. The engine lists the pack's languages when the one asked for is
# not among them.
#
# The text goes to stdout, timings to stderr.
# Env passes through: NNOPT_GPU_YIELD=1 (give the GPU back to the screen, as in the app), NNOPT_PROFILE=1 (time per
# kernel), TINYASR_TUNE=1 (time the kernel shapes again).

set -e

ADB="${ADB:-adb}"
REMOTE_DIR="${REMOTE_DIR:-/data/local/tmp/tinyasr}"

[ $# -ge 2 ] || { echo "Usage: [PACK=<name>] $0 <clip.wav> <language> [options]" >&2; exit 1; }
"$ADB" push "$1" "$REMOTE_DIR/clip.wav" >/dev/null
LANG_CODE="$2"
shift 2

ENVS=""
for v in NNOPT_GPU_YIELD NNOPT_PROFILE TINYASR_TUNE; do
    [ -n "${!v:-}" ] && ENVS="$ENVS $v=${!v}"
done

"$ADB" shell "cd $REMOTE_DIR && env $ENVS ./tinyasr_inference --weights weights${PACK:+/$PACK} --audio clip.wav --lang $LANG_CODE $*"
