#!/bin/bash
# Run LFM3-1.7B (Q4_0) on the Android device.
# Usage: ./scripts/run_android.sh "<prompt>" [max_tokens]
#
# One chat message, greedy. The reply goes to stdout, timings to stderr.
# Env passes through: NNOPT_GPU_YIELD=1 (give the GPU back to the screen, as in the app), NNOPT_PROFILE=1 (time per
# kernel), LFM3_ROWS=0|1 (weight order), LFM3_TUNE=1 (time the kernel shapes again), BONSAI_THINK=1 (thinking on).

set -e

ADB="${ADB:-adb}"
REMOTE_DIR="${REMOTE_DIR:-/data/local/tmp/lfm3-1-7b}"

[ $# -ge 1 ] || { echo "Usage: $0 \"<prompt>\" [max_tokens]" >&2; exit 1; }
MAX_TOKENS="${2:-256}"
QUOTED="'$(printf '%s' "$1" | sed "s/'/'\\\\''/g")'"   # for the shell on the device

ENVS=""
for v in NNOPT_GPU_YIELD NNOPT_PROFILE LFM3_ROWS LFM3_TUNE BONSAI_THINK; do
    [ -n "${!v:-}" ] && ENVS="$ENVS $v=${!v}"
done

"$ADB" shell "cd $REMOTE_DIR && LD_LIBRARY_PATH=/vendor/lib64:/system/lib64 $ENVS ./lfm3_1_7b_inference $QUOTED $MAX_TOKENS --chat --temperature 0"
echo
