// OpenCL entry points resolved at run time from the vendor driver (dlopen("libOpenCL.so"), found through
// LD_LIBRARY_PATH=/vendor/lib64 in run.sh), so the build needs only the Khronos headers, no ICD loader.
#define CL_TARGET_OPENCL_VERSION 300
#define CL_USE_DEPRECATED_OPENCL_1_2_APIS
#include <CL/cl.h>
#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>

static void * cl_lib() {
    static void * h = nullptr;
    if (!h) {
        const char * names[] = {"libOpenCL.so", "/vendor/lib64/libOpenCL.so", "/system/vendor/lib64/libOpenCL.so",
                                "libOpenCL_adreno.so"};
        for (const char * n : names) if ((h = dlopen(n, RTLD_NOW | RTLD_LOCAL))) break;
        if (!h) { fprintf(stderr, "cannot dlopen libOpenCL.so: %s\n", dlerror()); exit(3); }
    }
    return h;
}

static void * cl_sym(const char * name) {
    void * p = dlsym(cl_lib(), name);
    if (!p) { fprintf(stderr, "OpenCL symbol %s missing\n", name); exit(3); }
    return p;
}

#define CL_FWD(ret, name, params, args)                                              \
    extern "C" ret CL_API_CALL name params {                                         \
        static ret (CL_API_CALL * fn) params = nullptr;                              \
        if (!fn) fn = (ret (CL_API_CALL *) params) cl_sym(#name);                    \
        return fn args;                                                              \
    }

CL_FWD(cl_int, clGetPlatformIDs, (cl_uint a, cl_platform_id * b, cl_uint * c), (a, b, c))
CL_FWD(cl_int, clGetDeviceIDs, (cl_platform_id a, cl_device_type b, cl_uint c, cl_device_id * d, cl_uint * e), (a, b, c, d, e))
CL_FWD(cl_int, clGetDeviceInfo, (cl_device_id a, cl_device_info b, size_t c, void * d, size_t * e), (a, b, c, d, e))
CL_FWD(cl_context, clCreateContext,
       (const cl_context_properties * a, cl_uint b, const cl_device_id * c,
        void (CL_CALLBACK * d)(const char *, const void *, size_t, void *), void * e, cl_int * f), (a, b, c, d, e, f))
CL_FWD(cl_command_queue, clCreateCommandQueue, (cl_context a, cl_device_id b, cl_command_queue_properties c, cl_int * d), (a, b, c, d))
CL_FWD(cl_mem, clCreateBuffer, (cl_context a, cl_mem_flags b, size_t c, void * d, cl_int * e), (a, b, c, d, e))
CL_FWD(cl_program, clCreateProgramWithSource, (cl_context a, cl_uint b, const char ** c, const size_t * d, cl_int * e), (a, b, c, d, e))
CL_FWD(cl_program, clCreateProgramWithBinary,
       (cl_context a, cl_uint b, const cl_device_id * c, const size_t * d, const unsigned char ** e, cl_int * f, cl_int * g),
       (a, b, c, d, e, f, g))
CL_FWD(cl_int, clBuildProgram,
       (cl_program a, cl_uint b, const cl_device_id * c, const char * d, void (CL_CALLBACK * e)(cl_program, void *), void * f),
       (a, b, c, d, e, f))
CL_FWD(cl_int, clGetProgramBuildInfo, (cl_program a, cl_device_id b, cl_program_build_info c, size_t d, void * e, size_t * f), (a, b, c, d, e, f))
CL_FWD(cl_int, clGetProgramInfo, (cl_program a, cl_program_info b, size_t c, void * d, size_t * e), (a, b, c, d, e))
CL_FWD(cl_kernel, clCreateKernel, (cl_program a, const char * b, cl_int * c), (a, b, c))
CL_FWD(cl_int, clCreateKernelsInProgram, (cl_program a, cl_uint b, cl_kernel * c, cl_uint * d), (a, b, c, d))
CL_FWD(cl_int, clGetKernelInfo, (cl_kernel a, cl_kernel_info b, size_t c, void * d, size_t * e), (a, b, c, d, e))
CL_FWD(cl_int, clSetKernelArg, (cl_kernel a, cl_uint b, size_t c, const void * d), (a, b, c, d))
CL_FWD(cl_int, clGetKernelWorkGroupInfo, (cl_kernel a, cl_device_id b, cl_kernel_work_group_info c, size_t d, void * e, size_t * f), (a, b, c, d, e, f))
CL_FWD(cl_int, clEnqueueNDRangeKernel,
       (cl_command_queue a, cl_kernel b, cl_uint c, const size_t * d, const size_t * e, const size_t * f, cl_uint g,
        const cl_event * h, cl_event * i), (a, b, c, d, e, f, g, h, i))
CL_FWD(cl_int, clEnqueueWriteBuffer,
       (cl_command_queue a, cl_mem b, cl_bool c, size_t d, size_t e, const void * f, cl_uint g, const cl_event * h, cl_event * i),
       (a, b, c, d, e, f, g, h, i))
CL_FWD(cl_int, clEnqueueReadBuffer,
       (cl_command_queue a, cl_mem b, cl_bool c, size_t d, size_t e, void * f, cl_uint g, const cl_event * h, cl_event * i),
       (a, b, c, d, e, f, g, h, i))
CL_FWD(cl_int, clEnqueueFillBuffer,
       (cl_command_queue a, cl_mem b, const void * c, size_t d, size_t e, size_t f, cl_uint g, const cl_event * h, cl_event * i),
       (a, b, c, d, e, f, g, h, i))
CL_FWD(void *, clEnqueueMapBuffer,
       (cl_command_queue a, cl_mem b, cl_bool c, cl_map_flags d, size_t e, size_t f, cl_uint g, const cl_event * h,
        cl_event * i, cl_int * j), (a, b, c, d, e, f, g, h, i, j))
CL_FWD(cl_int, clEnqueueUnmapMemObject, (cl_command_queue a, cl_mem b, void * c, cl_uint d, const cl_event * e, cl_event * f), (a, b, c, d, e, f))
CL_FWD(cl_int, clWaitForEvents, (cl_uint a, const cl_event * b), (a, b))
CL_FWD(cl_int, clFinish, (cl_command_queue a), (a))
CL_FWD(cl_int, clFlush, (cl_command_queue a), (a))
CL_FWD(cl_int, clGetEventProfilingInfo, (cl_event a, cl_profiling_info b, size_t c, void * d, size_t * e), (a, b, c, d, e))
CL_FWD(cl_int, clReleaseEvent, (cl_event a), (a))
CL_FWD(cl_int, clReleaseMemObject, (cl_mem a), (a))
CL_FWD(cl_int, clReleaseKernel, (cl_kernel a), (a))
CL_FWD(cl_int, clReleaseProgram, (cl_program a), (a))
CL_FWD(cl_int, clReleaseCommandQueue, (cl_command_queue a), (a))
// used by CLBlast (vision tower GEMMs)
CL_FWD(cl_int, clGetCommandQueueInfo, (cl_command_queue a, cl_command_queue_info b, size_t c, void * d, size_t * e), (a, b, c, d, e))
CL_FWD(cl_int, clGetMemObjectInfo, (cl_mem a, cl_mem_info b, size_t c, void * d, size_t * e), (a, b, c, d, e))
CL_FWD(cl_int, clEnqueueMarkerWithWaitList, (cl_command_queue a, cl_uint b, const cl_event * c, cl_event * d), (a, b, c, d))
CL_FWD(cl_int, clEnqueueCopyBuffer, (cl_command_queue a, cl_mem b, cl_mem c, size_t d, size_t e, size_t f, cl_uint g, const cl_event * h, cl_event * i), (a, b, c, d, e, f, g, h, i))
CL_FWD(cl_int, clReleaseContext, (cl_context a), (a))
