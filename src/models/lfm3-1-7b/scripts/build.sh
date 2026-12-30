#!/bin/bash
# Build script for LFM3-1.7B (Q4_0), OpenCL.
# Cross-compiles for Android (arm64-v8a) via the NDK + CMake. Convention matches
# src/models/bonsai-2-5-27b/scripts/build.sh.
#
# Usage: ./scripts/build.sh [--clean] [--debug] [--release]
#
# The NDK MUST be r26d (the repo-wide toolchain; an older NDK links std::__ndk1 symbols that no
# modern device provides). Set ANDROID_NDK explicitly if the auto-discovery picks another one.

set -e

cd "$(dirname "$0")/.."

# ------------------------------------------------------------------ args
CLEAN=""
BUILD_TYPE="Release"
while [[ $# -gt 0 ]]; do
    case $1 in
        --clean)   CLEAN="yes"; shift ;;
        --debug)   BUILD_TYPE="Debug"; shift ;;
        --release) BUILD_TYPE="Release"; shift ;;
        *)
            echo "Unknown option: $1"
            echo "Usage: $0 [--clean] [--debug] [--release]"
            exit 1
            ;;
    esac
done
BUILD_DIR="build"
BINARY_NAME="lfm3_1_7b_inference"

if [ -f "$BUILD_DIR/CMakeCache.txt" ]; then
    CACHED_TYPE=$(grep -E "^CMAKE_BUILD_TYPE:" "$BUILD_DIR/CMakeCache.txt" | head -1 | cut -d= -f2)
    if [ -n "$CACHED_TYPE" ] && [ "$CACHED_TYPE" != "$BUILD_TYPE" ]; then
        echo "Build type changed ($CACHED_TYPE -> $BUILD_TYPE) — forcing clean reconfigure"
        CLEAN="yes"
    fi
fi

# ------------------------------------------------------------------ NDK (r26d)
# Shipping builds use r26d. An NDK older than r26 is REJECTED:
# its libc++ links std::__ndk1 symbols no modern device provides (CANNOT LINK EXECUTABLE), and
# some shells still export ANDROID_NDK=<ancient ndk-bundle>. Newer NDKs (CI's latest) build with
# a warning. With no usable ANDROID_NDK, the SDK's r26d is auto-discovered.
ndk_major() { sed -n 's/^Pkg.Revision = \([0-9]*\)\..*/\1/p' "$1/source.properties" 2>/dev/null; }
NDK_USABLE() { [ -f "$1/build/cmake/android.toolchain.cmake" ] && [ "$(ndk_major "$1")" -ge 26 ] 2>/dev/null; }
if [ -n "${ANDROID_NDK:-}" ] && ! NDK_USABLE "$ANDROID_NDK"; then
    echo "ANDROID_NDK=$ANDROID_NDK is older than r26 (or not an NDK) — ignoring it"
    ANDROID_NDK=""
fi
if [ -z "${ANDROID_NDK:-}" ]; then
    for c in "$HOME/Library/Android/sdk/ndk/android-ndk-r26d" "$HOME/Android/Sdk/ndk/android-ndk-r26d" \
             "$HOME"/Library/Android/sdk/ndk/26.* "$HOME"/Android/Sdk/ndk/26.*; do
        if NDK_USABLE "$c"; then ANDROID_NDK="$c"; break; fi
    done
fi
if [ -z "${ANDROID_NDK:-}" ]; then
    echo "ERROR: Android NDK r26d not found. Install it or set ANDROID_NDK to an r26+ NDK." >&2
    exit 1
fi
[ "$(ndk_major "$ANDROID_NDK")" = 26 ] || \
    echo "WARNING: NDK r$(ndk_major "$ANDROID_NDK") — shipping builds must use r26d; fine for a compile check."
TOOLCHAIN_FILE="$ANDROID_NDK/build/cmake/android.toolchain.cmake"
echo "Using Android NDK: $ANDROID_NDK"
echo "Target ABI: arm64-v8a / API 29"

# ------------------------------------------------------------------ OpenCL headers
# Headers only: the runtime dlopen()s the vendor libOpenCL.so, so no link stub is needed.
# Same repo-standard cache as the other ports (scripts/ci/setup_opencl_stub.sh populates it).
ADRENO_LLMS_CACHE="${ADRENO_LLMS_CACHE:-$HOME/.cache/adreno-llms}"
OPENCL_DEPS="${OPENCL_DEPS:-$ADRENO_LLMS_CACHE/opencl}"
OPENCL_INC="${OPENCL_INC:-$OPENCL_DEPS/include}"
if [ ! -f "$OPENCL_INC/CL/cl.h" ] || ! grep -q CL_VERSION_3_0 "$OPENCL_INC/CL/cl.h"; then
    echo "ERROR: OpenCL 3.0 headers not found at $OPENCL_INC (expected CL/cl.h)" >&2
    echo "  Run scripts/ci/setup_opencl_stub.sh (device-free) or set OPENCL_DEPS." >&2
    exit 1
fi
echo "Using OpenCL headers: $OPENCL_INC"

# ------------------------------------------------------------------ configure + build
[ "$CLEAN" = "yes" ] && { echo "Cleaning $BUILD_DIR..."; rm -rf "$BUILD_DIR"; }
mkdir -p "$BUILD_DIR"
PROJECT_ROOT="$(pwd)"
cd "$BUILD_DIR"

echo "Configuring with CMake for Android ($BUILD_TYPE)..."
cmake "$PROJECT_ROOT" \
    -DCMAKE_TOOLCHAIN_FILE="$TOOLCHAIN_FILE" \
    -DANDROID_ABI=arm64-v8a \
    -DANDROID_PLATFORM=android-29 \
    -DANDROID_STL=c++_static \
    -DOPENCL_INCLUDE_DIR="$OPENCL_INC" \
    -DCMAKE_BUILD_TYPE=$BUILD_TYPE

echo "Building for Android..."
CORES=$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)
cmake --build . -j$CORES
cd "$PROJECT_ROOT"

# ------------------------------------------------------------------ gates
BIN_PATH="$BUILD_DIR/$BINARY_NAME"
NM="$(find "$ANDROID_NDK/toolchains/llvm/prebuilt" -name llvm-nm 2>/dev/null | head -1)"
READELF="$(find "$ANDROID_NDK/toolchains/llvm/prebuilt" -name llvm-readelf 2>/dev/null | head -1)"
if [ -x "$NM" ]; then
    # libc++ is static: no std:: symbol may be left for the device to resolve (__cxa_atexit etc. are bionic).
    LEAK=$("$NM" -u "$BIN_PATH" | grep -E "_ZN?St|_ZNKSt" || true)
    if [ -n "$LEAK" ]; then
        echo "BUILD FAILED: unresolved C++ runtime symbols (would fail CANNOT LINK EXECUTABLE on device):" >&2
        echo "$LEAK" >&2
        exit 1
    fi
    echo "Undefined-symbol gate: clean"
fi
if [ -x "$READELF" ]; then
    BAD=$("$READELF" -lW "$BIN_PATH" | awk '$1=="LOAD" && $NF!="0x4000" {print}')
    if [ -n "$BAD" ]; then
        echo "BUILD FAILED: LOAD segments not 16 KB aligned:" >&2; echo "$BAD" >&2; exit 1
    fi
    echo "16 KB page-alignment gate: clean"
fi

echo ""
echo "==================================="
echo "Android build complete! ($BUILD_TYPE)"
echo "Binary: $BIN_PATH"
echo "==================================="
echo "Weights: scripts/fetch_weights.sh lfm3-1-7b (from the repo root)"
