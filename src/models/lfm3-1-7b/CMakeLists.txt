cmake_minimum_required(VERSION 3.18)

# CMake 4.x compat
if(CMAKE_VERSION VERSION_GREATER_EQUAL "4.0" AND NOT DEFINED CMAKE_POLICY_VERSION_MINIMUM)
  set(CMAKE_POLICY_VERSION_MINIMUM 3.5 CACHE STRING "" FORCE)
endif()

project(lfm3_1_7b CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# -O2 and nothing else. No -ffast-math.
set(CMAKE_CXX_FLAGS_RELEASE "-O2")
set(CMAKE_CXX_FLAGS_DEBUG "-O0 -g")
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# 16 KB page alignment for Google Play (NDK r26 emits 4 KB LOAD segments by default).
if(ANDROID)
    string(APPEND CMAKE_EXE_LINKER_FLAGS " -Wl,-z,max-page-size=16384")
endif()

# Headers only: src/cl_loader.h dlopen()s the vendor libOpenCL.so at run time.
if(NOT DEFINED OPENCL_INCLUDE_DIR)
    message(FATAL_ERROR "OPENCL_INCLUDE_DIR not set. Run scripts/build.sh.")
endif()
include_directories(BEFORE ${OPENCL_INCLUDE_DIR})

add_executable(lfm3_1_7b src/main.cpp)
target_compile_definitions(lfm3_1_7b PRIVATE CL_TARGET_OPENCL_VERSION=300 CL_USE_DEPRECATED_OPENCL_1_2_APIS)
target_compile_options(lfm3_1_7b PRIVATE -Wall -Wno-deprecated-declarations -Wno-unused-function)
set_target_properties(lfm3_1_7b PROPERTIES OUTPUT_NAME "lfm3_1_7b_inference")
if(ANDROID)
    target_link_libraries(lfm3_1_7b dl m)
    target_link_options(lfm3_1_7b PRIVATE "-Wl,--strip-debug")
endif()
