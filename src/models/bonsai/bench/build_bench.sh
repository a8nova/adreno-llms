#!/bin/bash
# Cross-compile the standalone kernel benchmark for Android arm64.
set -e
cd "$(dirname "$0")"
DEPS="${OPENCL_DEPS:-$HOME/.cache/adreno-llms/opencl}"; [ -f "$DEPS/include/CL/cl.h" ] || DEPS="$HOME/.nnopt/deps/opencl"
NDK="${ANDROID_NDK:-$HOME/Library/Android/sdk/ndk/android-ndk-r26d}"
CXX=$(ls "$NDK"/toolchains/llvm/prebuilt/*/bin/aarch64-linux-android26-clang++)
OUT="${1:-../build/bench_q1_gemv}"; mkdir -p "$(dirname "$OUT")"
"$CXX" -std=c++17 -O3 -static-libstdc++ -DCL_USE_DEPRECATED_OPENCL_1_2_APIS \
  -I"$DEPS/include" -I../src bench_q1_gemv.cpp ../src/q1_mali.cpp ../src/opencl_context.cpp -o "$OUT" "$DEPS/lib/android-arm64-v8a/libOpenCL.so" \
  -Wl,--allow-shlib-undefined -llog
echo "built $OUT"
