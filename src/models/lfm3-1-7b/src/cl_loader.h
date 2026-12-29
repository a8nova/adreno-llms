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
    X(clEnqueueReadBuffer) X(clEnqueueCopyBuffer) X(clEnqueueCopyBufferRect) X(clEnqueueFillBuffer) X(clFinish) X(clFlush)     \
    X(clGetEventProfilingInfo) X(clReleaseEvent) X(clReleaseKernel) X(clReleaseProgram)             \
    X(clReleaseCommandQueue) X(clReleaseContext) X(clGetKernelWorkGroupInfo) X(clCreateImage) X(clEnqueueMarkerWithWaitList) X(clGetMemObjectInfo)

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

#define CK(x)                                                                          \
    do {                                                                               \
        cl_int _e = (x);                                                               \
        if (_e != CL_SUCCESS) {                                                        \
            fprintf(stderr, "OpenCL error %d at %s:%d: %s\n", _e, __FILE__, __LINE__, #x); \
            exit(3);                                                                   \
        }                                                                              \
    } while (0)
