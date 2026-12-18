#pragma once
#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

// Define OpenCL version BEFORE including headers to avoid version conflicts
#define CL_TARGET_OPENCL_VERSION 120

// Always use portable Khronos headers (works for cross-compilation to Android)
#include <CL/cl.h>

// ── cl_qcom_recordable_queues extension types (PDF §9.1.3).
//   Not in stock cl_ext.h; declared inline so we can dlsym the entry points
//   at runtime. The probe in main.cpp already proves the extension loads on
//   Tab A9+ (Adreno 619 v2 / SM6375).
typedef void* cl_recording_qcom;
struct cl_array_arg_qcom {
    cl_kernel    kernel;
    cl_uint      arg_indx;
    size_t       arg_size;
    const void*  arg_value;
};
struct cl_array_kernel_exec_info_qcom {
    cl_kernel       kernel;
    cl_uint         indx;
    size_t          param_value_size;
    const void*     param_value;
};
typedef cl_recording_qcom (CL_API_CALL *clNewRecordingQCOM_fn)(cl_command_queue, cl_int*);
typedef cl_int (CL_API_CALL *clEndRecordingQCOM_fn)(cl_recording_qcom);
typedef cl_int (CL_API_CALL *clReleaseRecordingQCOM_fn)(cl_recording_qcom);
typedef cl_int (CL_API_CALL *clEnqueueRecordingQCOM_fn)(
    cl_command_queue queue,
    cl_recording_qcom recording,
    size_t num_args,
    const cl_array_arg_qcom* args,
    size_t num_global_offsets,
    const cl_array_kernel_exec_info_qcom* global_offsets,
    size_t num_global_work_sizes,
    const cl_array_kernel_exec_info_qcom* global_work_sizes,
    size_t num_local_work_sizes,
    const cl_array_kernel_exec_info_qcom* local_work_sizes,
    cl_uint num_events_in_wait_list,
    const cl_event* event_wait_list,
    cl_event* event);

uint64_t nnopt_fnv1a64(const std::string& s);

class OpenCLContext {
public:
    OpenCLContext();
    ~OpenCLContext();

    bool initialize(int platform_idx = 0, int device_idx = 0);
    cl_program build_program(const std::string& source, const std::string& options = "");
    // Builds each (file, options) once per process; later calls return the same program with one more
    // reference, so callers keep releasing what they got.
    cl_program build_program_from_file(const std::string& path, const std::string& options = "");

    // Kernel `name` of `program`, created once per process and shared by every layer that asks for it
    // (each call returns one more reference). Sharing is safe because every launch sets all of its
    // arguments right before enqueueing, from one thread. Under NNOPT_RECORD=1 each caller gets its own
    // kernel: a qcom recording patches arguments per kernel object. NNOPT_SHARE_KERNELS=0 does the same.
    cl_kernel shared_kernel(cl_program program, const char* name, cl_int* err);

    cl_context context() const { return context_; }
    cl_command_queue queue() const { return queue_; }
    cl_device_id device() const { return device_; }

    // Device info
    std::string device_name() const;
    std::string device_description() const;
    size_t max_work_group_size() const;
    size_t local_mem_size() const;

    // Build a program with the same on-device kernel-binary cache as
    // build_program(), but standalone — derives ctx + device from the queue
    // and applies the same key (source + options + device_name + driver).
    // from_binary: also on the very first build, return the program reloaded from the binary that was
    // just cached, i.e. exactly what every later start will run (used by self-checked kernels).
    static cl_program build_cached_program_from_queue(
        cl_command_queue queue,
        const std::string& source,
        const std::string& options,
        bool from_binary = false);

    // Hashes of the source + options and of the cached binary `program` was loaded from; "" if it was
    // not loaded from the binary cache.
    static std::string cached_program_identity(cl_program program);

    // ── cl_qcom_recordable_queues helpers (loaded via dlsym at init).
    bool has_recordable_queues() const { return record_fns_loaded_; }
    cl_command_queue create_recordable_queue();   // nullptr on failure
    cl_recording_qcom new_recording(cl_command_queue q) const;
    cl_int end_recording(cl_recording_qcom rec) const;
    cl_int release_recording(cl_recording_qcom rec) const;
    cl_int enqueue_recording(cl_command_queue live_q, cl_recording_qcom rec,
                             size_t num_args, const cl_array_arg_qcom* args) const;

private:
    cl_platform_id platform_ = nullptr;
    cl_device_id device_ = nullptr;
    cl_context context_ = nullptr;
    cl_command_queue queue_ = nullptr;

    std::map<std::string, cl_program> file_programs_;                        // path|options -> program
    std::map<std::pair<cl_program, std::string>, cl_kernel> shared_kernels_;

    bool record_fns_loaded_ = false;
    clNewRecordingQCOM_fn       fn_new_recording_     = nullptr;
    clEndRecordingQCOM_fn       fn_end_recording_     = nullptr;
    clReleaseRecordingQCOM_fn   fn_release_recording_ = nullptr;
    clEnqueueRecordingQCOM_fn   fn_enqueue_recording_ = nullptr;
};
