#!/usr/bin/env bash
# Host tests for the shared constrained-decoding header (src/common/nnopt_grammar.h). No GPU, no weights.
#
#   src/common/tests/run_tests.sh                 unit cases + random walks over a synthetic vocabulary
#   src/common/tests/run_tests.sh --vocab bonsai-2-5-27b <tokenizer.tkb>
#   src/common/tests/run_tests.sh --vocab lfm2-5-350m <tokenizer_vocab.bin>
#   src/common/tests/run_tests.sh --vocab functiongemma-270m-it <tokenizer_vocab.bin>
#       also random walks over that engine's real vocabulary (built with its own tokenizer.cpp)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
CXX="${CXX:-c++}"
OUT="$(mktemp -d)"
trap 'rm -rf "$OUT"' EXIT
FLAGS=(-std=c++17 -O2 -Wall -Wextra -Wno-unused-parameter -I"$ROOT/src/common")

"$CXX" "${FLAGS[@]}" "$HERE/test_grammar.cpp" -o "$OUT/test_grammar"
"$OUT/test_grammar"

if [ "${1:-}" = "--vocab" ]; then
    model="${2:?model}"; file="${3:?tokenizer file}"
    src="$ROOT/src/models/$model/src"
    case "$model" in
        bonsai-2-5-27b) def=VOCAB_BONSAI ;;
        lfm2-5-350m) def=VOCAB_LFM ;;
        functiongemma-270m-it) def=VOCAB_GEMMA ;;
        *) echo "unknown model $model"; exit 2 ;;
    esac
    "$CXX" "${FLAGS[@]}" -w -D"$def" -I"$src" "$HERE/test_grammar.cpp" "$src/tokenizer.cpp" -o "$OUT/test_vocab"
    "$OUT/test_vocab" "$file"
fi
