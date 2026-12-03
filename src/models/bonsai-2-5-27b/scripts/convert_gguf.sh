#!/bin/bash
# GGUF -> weights/model.tqb + weights/tokenizer.tkb, then stage the HF upload folder.
#
# Users do NOT need this: ./scripts/fetch_weights.sh bonsai-2-5-27b pulls the converted files.
# It is how those files were produced, and how to rebuild them from the official release.
#
# Usage:
#   ./scripts/convert_gguf.sh [--fetch] [path/to/Ternary-Bonsai-2.5-27B-Q2_0.gguf]
#     --fetch   download the GGUF (7.1 GB) from prism-ml at the pinned revision first
#
# Output (weights/ is gitignored):
#   weights/model.tqb       6.40 GB  every text tensor; Q2_0 ternary repacked base-3, 1.875 bit/weight
#   weights/tokenizer.tkb            vocab, merges, EOG ids from the GGUF metadata
#   weights/vision.nnb      0.63 GB  the vision tower (mmproj Q8_0 GGUF, tensors copied as they are)
#   weights/hf-upload/bonsai-2-5-27b-q2/   hard links of all three, the exact names/bytes to push to HF
#
# Conversion is deterministic: the same GGUFs always give byte-identical files (sha256 below).

set -euo pipefail
cd "$(dirname "$0")/.."

HF_SRC="prism-ml/Ternary-Bonsai-2.5-27B-GGUF"
HF_REV="28a7093cc25bc151cc2b284c5570f12ce343fdcf"
GGUF_NAME="Ternary-Bonsai-2.5-27B-Q2_0.gguf"
GGUF_SHA="84496171ca79d4d33fb45612a2afd8303ec494baf916281023b7dc9cb3b3b9fa"
# model.tqb produced from that GGUF by scripts/convert.py (the file the port was verified with).
TQB_SHA="ac1ab5d5fb9f1a0a872560c45cfe766a6f1a3f7afe9171452e80b27fdcc17e3e"
# Vision tower: Prism's mmproj for THIS model (same architecture as bonsai-27b's, different weights).
MMPROJ_NAME="Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf"
MMPROJ_SHA="6807ede61d570bb86ba34b756a0fa109edc33668604de867c6ea6d8f1d631903"
VIS_SHA="b36757b5d284d00600a64871894314acb52f1e733ba25b43653aa591a6d3ad3e"
HF_BUNDLE="bonsai-2-5-27b-q2"

FETCH=""
GGUF=""
for a in "$@"; do
    case "$a" in
        --fetch) FETCH=1 ;;
        -h|--help) sed -n 2,17p "$0"; exit 0 ;;
        *) GGUF="$a" ;;
    esac
done
GGUF="${GGUF:-weights/$GGUF_NAME}"

sha256() { (sha256sum "$1" 2>/dev/null || shasum -a 256 "$1") | cut -c1-64; }

if [ -n "$FETCH" ] && [ ! -f "$GGUF" ]; then
    mkdir -p "$(dirname "$GGUF")"
    echo ">>> fetching $GGUF_NAME from $HF_SRC @ ${HF_REV:0:12} (7.1 GB)"
    curl --location --continue-at - --fail --retry 3 --retry-delay 5 --progress-bar \
        --output "$GGUF" "https://huggingface.co/$HF_SRC/resolve/$HF_REV/$GGUF_NAME"
fi
[ -f "$GGUF" ] || { echo "ERROR: $GGUF not found (pass its path, or --fetch)" >&2; exit 1; }

echo ">>> verifying GGUF sha256"
HAVE=$(sha256 "$GGUF")
if [ "$HAVE" != "$GGUF_SHA" ]; then
    echo "ERROR: $GGUF sha256 $HAVE != pinned $GGUF_SHA (wrong file or truncated download)" >&2
    exit 1
fi

# numpy only. Isolated venv so a system numpy/pip constraint cannot change the result.
# numpy 2.2.6 needs Python >= 3.10.
VENV=".venv"
if ! "$VENV/bin/python" -c "import numpy" 2>/dev/null; then
    PY=""
    for c in python3.13 python3.12 python3.11 python3.10 python3; do
        if command -v "$c" >/dev/null && "$c" -c 'import sys; sys.exit(sys.version_info < (3, 10))'; then PY="$c"; break; fi
    done
    [ -n "$PY" ] || { echo "ERROR: need Python >= 3.10 for numpy 2.2.6" >&2; exit 1; }
    echo ">>> creating $VENV with $PY (numpy==2.2.6)"
    rm -rf "$VENV"
    "$PY" -m venv "$VENV"
    env -u PIP_CONSTRAINT -u PIP_EXTRA_INDEX_URL "$VENV/bin/python" -m pip install -q --disable-pip-version-check numpy==2.2.6
fi

echo ">>> converting (about 8 minutes)"
mkdir -p weights
"$VENV/bin/python" -I scripts/convert.py "$GGUF" weights | tail -n 2

echo ">>> verifying model.tqb"
TQB_HAVE=$(sha256 weights/model.tqb)
if [ "$TQB_HAVE" != "$TQB_SHA" ]; then
    echo "WARNING: model.tqb sha256 $TQB_HAVE differs from the verified build ($TQB_SHA)." >&2
    echo "         Do not publish it until ./scripts/check_goldens.sh passes on a device." >&2
fi

echo ">>> vision tower"
MMPROJ="$(dirname "$GGUF")/$MMPROJ_NAME"
if [ -n "$FETCH" ] && [ ! -f "$MMPROJ" ]; then
    curl --location --continue-at - --fail --retry 3 --retry-delay 5 --progress-bar \
        --output "$MMPROJ" "https://huggingface.co/$HF_SRC/resolve/$HF_REV/$MMPROJ_NAME"
fi
[ -f "$MMPROJ" ] || { echo "ERROR: $MMPROJ not found (put it next to the GGUF, or --fetch)" >&2; exit 1; }
[ "$(sha256 "$MMPROJ")" = "$MMPROJ_SHA" ] || { echo "ERROR: $MMPROJ sha256 differs from the pinned $MMPROJ_SHA" >&2; exit 1; }
"$VENV/bin/python" -I scripts/convert_mmproj.py "$MMPROJ" weights/vision.nnb | tail -n 2
[ "$(sha256 weights/vision.nnb)" = "$VIS_SHA" ] || echo "WARNING: vision.nnb sha256 differs from $VIS_SHA" >&2

# Stage the upload folder with the file names fetch_weights.sh expects. Hard links: 0 extra disk.
UP="weights/hf-upload/$HF_BUNDLE"
rm -rf "$UP"; mkdir -p "$UP"
ln weights/model.tqb "$UP/model.tqb"
ln weights/tokenizer.tkb "$UP/tokenizer.tkb"
ln weights/vision.nnb "$UP/vision.nnb"
# Apache 2.0 requires the upstream LICENSE and NOTICE to travel with redistributed weights.
for f in LICENSE NOTICE.txt; do
    curl --location --fail --retry 3 -sS --output "$UP/$f" "https://huggingface.co/$HF_SRC/resolve/$HF_REV/$f"
done
echo ""
echo "Staged for HF ($UP):"
for f in model.tqb tokenizer.tkb vision.nnb; do
    printf '  %-14s %14s B  sha256 %s\n' "$f" "$(wc -c < "$UP/$f" | tr -d ' ')" "$(sha256 "$UP/$f")"
done
echo ""
