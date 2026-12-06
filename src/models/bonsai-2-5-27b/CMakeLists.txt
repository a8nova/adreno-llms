cmake_minimum_required(VERSION 3.18)

# CMake 4.x compat
if(CMAKE_VERSION VERSION_GREATER_EQUAL "4.0" AND NOT DEFINED CMAKE_POLICY_VERSION_MINIMUM)
  set(CMAKE_POLICY_VERSION_MINIMUM 3.5 CACHE STRING "" FORCE)
endif()

project(bonsai25_27b CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Release is -O2 with NO -ffast-math and NO -DNDEBUG: the exact flags the port was verified with
# (next-token agreement 99.8% vs llama.cpp). Host code does the Q8_0 activation rounding rules,
# argmax and the tokenizer; do not loosen float semantics here without re-running check_goldens.sh.
set(CMAKE_CXX_FLAGS_RELEASE "-O2")
set(CMAKE_CXX_FLAGS_DEBUG "-O0 -g")
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# 16 KB page alignment for Google Play (Android 15 / API 35+). NDK r26 emits 4 KB LOAD
# segments by default, which Play rejects.
if(ANDROID)
    string(APPEND CMAKE_EXE_LINKER_FLAGS " -Wl,-z,max-page-size=16384")
endif()

# OpenCL: headers only. src/cl_loader.cpp dlopen()s the vendor libOpenCL.so at run time, so
# there is no link-time OpenCL dependency at all (no stub, no ICD loader, no DT_NEEDED entry).
if(NOT DEFINED OPENCL_INCLUDE_DIR)
    message(FATAL_ERROR "OPENCL_INCLUDE_DIR not set. Run scripts/build.sh.")
endif()
include_directories(BEFORE ${OPENCL_INCLUDE_DIR})

# ── Vision tower (from the bonsai-27b port: src/vision_model.cpp, kernels/vision_*.cl) ──
# Dense Q8_0/F16 Qwen3-VL tower, run once per image. Its GEMMs are this port's own kernel
# (kernels/vision_gemm.cl), not CLBlast: CLBlast compiled itself in every process (~0.3 s an image on the
# Adreno 840), its fp16 path accumulated in half, and dropping it leaves the binary with no third-party
# GPU library at all.
include(FetchContent)
# stb_image for decoding the input image; pinned (later master moved stb_image_resize2.h).
FetchContent_Declare(stb
    GIT_REPOSITORY https://github.com/nothings/stb.git
    GIT_TAG 31c1ad37456438565541f4919958214b6e762fb4)
FetchContent_MakeAvailable(stb)

add_executable(bonsai_inference
    src/main.cpp
    src/tokenizer.cpp
    src/cl_loader.cpp
    src/vision_model.cpp
    src/third_party/stb_image_impl.cpp
)
target_compile_definitions(bonsai_inference PRIVATE BONSAI_VISION=1)
# ../../common: nnopt_grammar.h (constrained decoding shared with lfm2-5-350m and functiongemma-270m-it)
target_include_directories(bonsai_inference PRIVATE src/ ${CMAKE_SOURCE_DIR}/../../common ${stb_SOURCE_DIR})
set_target_properties(bonsai_inference PROPERTIES OUTPUT_NAME "bonsai25_27b_inference")
# The tower's TU keeps the flags it was verified with in bonsai-27b (per-block cosine 1.000000 vs
# transformers). Only this file: main.cpp stays -O2 without fast-math (see above).
set_source_files_properties(src/vision_model.cpp PROPERTIES COMPILE_OPTIONS "-O3;-ffast-math")

if(ANDROID)
    target_link_libraries(bonsai_inference dl)
    # The shipped binary does not need debug info.
    target_link_options(bonsai_inference PRIVATE "-Wl,--strip-debug")
endif()

# Copy the kernel sources next to the binary so --kernel-dir build/kernels works locally too.
file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/kernels")
file(GLOB KERNEL_FILES "${CMAKE_SOURCE_DIR}/kernels/*.cl")
foreach(KF ${KERNEL_FILES})
    get_filename_component(KN ${KF} NAME)
    configure_file("${KF}" "${CMAKE_BINARY_DIR}/kernels/${KN}" COPYONLY)
endforeach()

install(TARGETS bonsai_inference DESTINATION bin)
