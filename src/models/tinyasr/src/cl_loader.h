// Minimal OpenCL loader: dlopen the vendor libOpenCL.so at run time (no ICD loader linked).
#pragma once
#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>

#define CL_FUNCS(X)                                                                                  \
    X(clGetPlatformIDs) X(clGetDeviceIDs) X(clGetDeviceInfo) X(clCreateContext)                      \
    X(clCreateCommandQueue) X(clCreateBuffer) X(clReleaseMemObject) X(clCreateProgramWithSource)    \
    X(clCreateProgramWithBinary) X(clBuildProgram) X(clGetProgramBuildInfo) X(clGetProgramInfo)     \
    X(clCreateKernel) X(clWaitForEvents) X(clSetKernelArg) X(clEnqueueNDRangeKernel) X(clEnqueueWriteBuffer)           \
    X(clEnqueueReadBuffer) X(clEnqueueCopyBuffer) X(clEnqueueFillBuffer) X(clFinish) X(clFlush)     \
    X(clGetEventProfilingInfo) X(clReleaseEvent) X(clReleaseKernel) X(clReleaseProgram)             \
    X(clReleaseCommandQueue) X(clReleaseContext) X(clGetKernelWorkGroupInfo) \
    X(clEnqueueMarkerWithWaitList) X(clGetEventInfo)

#define CL_DECL(f) static decltype(&::f) p_##f;
CL_FUNCS(CL_DECL)
#undef CL_DECL

static bool cl_load() {
    const char* names[] = {"libOpenCL.so", "/vendor/lib64/libOpenCL.so", "/system/vendor/lib64/libOpenCL.so",
                           "libOpenCL.so.1"};
    void* h = nullptr;
    for (const char* n : names)
        if ((h = dlopen(n, RTLD_NOW | RTLD_LOCAL))) break;
    if (!h) {
        fprintf(stderr, "cl_load: cannot dlopen libOpenCL.so: %s\n", dlerror());
        return false;
    }
#define CL_LOAD(f)                                                   \
    p_##f = (decltype(p_##f))dlsym(h, #f);                           \
    if (!p_##f) {                                                    \
        fprintf(stderr, "cl_load: missing symbol %s\n", #f);         \
        return false;                                                \
    }
    CL_FUNCS(CL_LOAD)
#undef CL_LOAD
    return true;
}

// The OpenCL names, calling the loaded functions, for gpu_pacer.h and the rest of the engine.
#define clGetPlatformIDs p_clGetPlatformIDs
#define clGetDeviceIDs p_clGetDeviceIDs
#define clGetDeviceInfo p_clGetDeviceInfo
#define clCreateContext p_clCreateContext
#define clCreateCommandQueue p_clCreateCommandQueue
#define clCreateBuffer p_clCreateBuffer
#define clReleaseMemObject p_clReleaseMemObject
#define clCreateProgramWithSource p_clCreateProgramWithSource
#define clCreateProgramWithBinary p_clCreateProgramWithBinary
#define clBuildProgram p_clBuildProgram
#define clGetProgramBuildInfo p_clGetProgramBuildInfo
#define clGetProgramInfo p_clGetProgramInfo
#define clCreateKernel p_clCreateKernel
#define clWaitForEvents p_clWaitForEvents
#define clSetKernelArg p_clSetKernelArg
#define clEnqueueNDRangeKernel p_clEnqueueNDRangeKernel
#define clEnqueueWriteBuffer p_clEnqueueWriteBuffer
#define clEnqueueReadBuffer p_clEnqueueReadBuffer
#define clEnqueueCopyBuffer p_clEnqueueCopyBuffer
#define clEnqueueFillBuffer p_clEnqueueFillBuffer
#define clFinish p_clFinish
#define clFlush p_clFlush
#define clGetEventProfilingInfo p_clGetEventProfilingInfo
#define clReleaseEvent p_clReleaseEvent
#define clReleaseKernel p_clReleaseKernel
#define clReleaseProgram p_clReleaseProgram
#define clReleaseCommandQueue p_clReleaseCommandQueue
#define clReleaseContext p_clReleaseContext
#define clGetKernelWorkGroupInfo p_clGetKernelWorkGroupInfo
#define clEnqueueMarkerWithWaitList p_clEnqueueMarkerWithWaitList
#define clGetEventInfo p_clGetEventInfo

#define CK(x)                                                                          \
    do {                                                                               \
        cl_int _e = (x);                                                               \
        if (_e != CL_SUCCESS) {                                                        \
            fprintf(stderr, "OpenCL error %d at %s:%d: %s\n", _e, __FILE_NAME__, __LINE__, #x); \
            exit(3);                                                                   \
        }                                                                              \
    } while (0)
