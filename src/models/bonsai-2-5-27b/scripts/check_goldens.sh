#!/bin/bash
# Correctness gate: run the 6 golden prompts on the device and compare token-for-token with the
# llama.cpp CPU reference (llama.cpp a9d27ac, same GGUF, greedy, 32 new tokens, --ignore-eos).
#
# Usage: ./scripts/check_goldens.sh      (after build.sh + deploy_android.sh)
#
# PASS = prompt token ids identical AND all 32 generated tokens identical on every case.
# Exit 1 on any mismatch. Run this after any change to src/, kernels/, the NDK, or model.tqb.

set -e

cd "$(dirname "$0")/.."

ADB="${ADB:-adb}"
REMOTE_DIR="${REMOTE_DIR:-/data/local/tmp/bonsai25-27b}"
BINARY_NAME="bonsai25_27b_inference"
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

fail=0
for d in reference/goldens/p*/; do
    id=$(basename "$d")
    $ADB push "$d/input.txt" "$REMOTE_DIR/golden_in.txt" >/dev/null
    $ADB shell "cd $REMOTE_DIR && LD_LIBRARY_PATH=/vendor/lib64:\$LD_LIBRARY_PATH \
        ./$BINARY_NAME --model-dir model --kernel-dir kernels --prompt-file golden_in.txt \
        --max-new-tokens 32 --ignore-eos --out golden_out.json" 2>"$TMP/$id.err" >/dev/null || true
    if ! $ADB pull "$REMOTE_DIR/golden_out.json" "$TMP/$id.json" >/dev/null 2>&1; then
        echo "FAIL $id: no output"; tail -n 5 "$TMP/$id.err"; fail=1; continue
    fi
    $ADB shell "rm -f $REMOTE_DIR/golden_out.json"
    if ! python3 -I - "$d/expected.json" "$TMP/$id.json" "$id" <<'EOF'
import json, sys
exp, got, cid = json.load(open(sys.argv[1])), json.load(open(sys.argv[2])), sys.argv[3]
if exp["prompt_tokens"] != got["prompt_tokens"]:
    print(f"FAIL {cid}: prompt tokens differ (tokenizer / chat template)"); sys.exit(1)
e, g = exp["tokens"], got["tokens"]
n = next((i for i, (a, b) in enumerate(zip(e, g)) if a != b), min(len(e), len(g)))
if n == len(e) == len(g):
    print(f"PASS {cid}: {n}/{len(e)} tokens"); sys.exit(0)
print(f"FAIL {cid}: first difference at token {n} of {len(e)} (expected {e[n:n+4]}, got {g[n:n+4]})"); sys.exit(1)
EOF
    then fail=1; fi
done

[ "$fail" = 0 ] && echo "All goldens PASS" || { echo "Goldens FAILED"; exit 1; }
