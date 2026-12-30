#!/bin/bash
# Cross-compile the prompt-pass checks for Android arm64: bench_q1_gemm.cpp (GEMM vs q1_gemv4) and
# check_attn_prefill.cpp (attn_prefill.cl vs attention.cl). Usage: build_gemm_bench.sh [out-dir]
set -e
cd "$(dirname "$0")"
DEPS="${OPENCL_DEPS:-$HOME/.cache/adreno-llms/opencl}"; [ -f "$DEPS/include/CL/cl.h" ] || DEPS="$HOME/.nnopt/deps/opencl"
NDK="${ANDROID_NDK:-$HOME/Library/Android/sdk/ndk/android-ndk-r26d}"
[ -d "$NDK/toolchains" ] || NDK="$HOME/Library/Android/sdk/ndk/android-ndk-r26d"
CXX=$(ls "$NDK"/toolchains/llvm/prebuilt/*/bin/aarch64-linux-android26-clang++)
OUT="${1:-../build}"; mkdir -p "$OUT"
for s in bench_q1_gemm check_attn_prefill; do
  "$CXX" -std=c++17 -O3 -static-libstdc++ -DCL_USE_DEPRECATED_OPENCL_1_2_APIS \
    -I"$DEPS/include" $s.cpp -o "$OUT/$s" "$DEPS/lib/android-arm64-v8a/libOpenCL.so" -Wl,--allow-shlib-undefined
  echo "built $OUT/$s"
done
