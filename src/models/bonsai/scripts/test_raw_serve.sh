#!/bin/bash
# Host test for the --raw warm chat mode (src/raw_serve.h). No device, no OpenCL, no weights.
#   ./scripts/test_raw_serve.sh
set -e
cd "$(dirname "$0")/.."
mkdir -p build/host-test
${CXX:-c++} -std=c++17 -O1 -Wall -Wextra -Isrc src/test_raw_serve.cpp -o build/host-test/test_raw_serve
./build/host-test/test_raw_serve
