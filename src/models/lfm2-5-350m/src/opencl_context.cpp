#include "opencl_context.h"
#include "debug_utils.h"   // NNOPT_ERROR_FMT — used in build_program / build_program_from_file below.

#include <fstream>
#include <sstream>
#include <iostream>
#include <cstring>
#include <cstdint>
#include <sys/stat.h>
#include <unistd.h>
#include <dlfcn.h>
#ifdef __ANDROID__
#include <sys/system_properties.h>
#endif

// ──────────────────────────────────────────────────────────────────────
// Program binary cache — fixes the cold-start TTFT problem (~30 s
// kernel-JIT compile on first-run, observed on Adreno 6xx). On first
// build we save the binary via clGetProgramInfo(CL_PROGRAM_BINARIES);
// on subsequent builds we load via clCreateProgramWithBinary, which
// the Adreno compiler treats as already-compiled — TTFT drops to <1s.
//
// Cache directory:
//   - On Android (cwd is the deploy dir under /data/local/tmp/...),
//     we write to ./kernel_cache/ which is writable.
//   - On host development we use the same relative path.
// Cache key: 64-bit FNV-1a hash of (source + "|" + options + "|"
//   + device_name + "|" + driver_version) so any change invalidates.
// ──────────────────────────────────────────────────────────────────────
namespace {

const char* kCacheDir = "kernel_cache";

uint64_t fnv1a64(const void* data, size_t len) {
    const uint8_t* p = (const uint8_t*)data;
    uint64_t h = 0xcbf29ce484222325ULL;
    for (size_t i = 0; i < len; i++) {
        h ^= p[i];
        h *= 0x100000001b3ULL;
    }
    return h;
}

bool ensure_cache_dir() {
    struct stat st;
    if (stat(kCacheDir, &st) == 0) return true;
    return mkdir(kCacheDir, 0755) == 0;
}

std::string cache_path(uint64_t key) {
    char buf[64];
    snprintf(buf, sizeof(buf), "%s/%016llx.bin", kCacheDir, (unsigned long long)key);
    return std::string(buf);
}

bool read_file(const std::string& path, std::vector<unsigned char>* out) {
    std::ifstream f(path, std::ios::binary);
    if (!f.is_open()) return false;
    f.seekg(0, std::ios::end);
    std::streamoff sz = f.tellg();
    if (sz <= 0) return false;
    out->resize((size_t)sz);
    f.seekg(0, std::ios::beg);
    f.read(reinterpret_cast<char*>(out->data()), sz);
    return f.good() || f.eof();
}

// Written to a temporary name and renamed, so a process killed mid-write never leaves half a binary.
bool write_file(const std::string& path, const unsigned char* data, size_t len) {
    const std::string tmp = path + ".tmp";
    bool ok = false;
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f.is_open()) return false;
        f.write(reinterpret_cast<const char*>(data), (std::streamsize)len);
        f.close();
        ok = f.good();
    }
    if (!ok || rename(tmp.c_str(), path.c_str()) != 0) { unlink(tmp.c_str()); return false; }
    return true;
}

// Program from a cached binary file, nullptr if missing or rejected by the driver.
// *bin_hash gets the hash of the bytes it was created from.
cl_program load_binary(cl_context ctx, cl_device_id dev, const std::string& path,
                       const std::string& options, uint64_t* bin_hash) {
    std::vector<unsigned char> bin;
    if (!read_file(path, &bin) || bin.empty()) return nullptr;
    const unsigned char* bin_ptr = bin.data();
    size_t bin_len = bin.size();
    cl_int bin_status = CL_SUCCESS, err = CL_SUCCESS;
    cl_program prog = clCreateProgramWithBinary(ctx, 1, &dev, &bin_len, &bin_ptr, &bin_status, &err);
    if (err == CL_SUCCESS && bin_status == CL_SUCCESS && prog &&
        clBuildProgram(prog, 1, &dev, options.c_str(), nullptr, nullptr) == CL_SUCCESS) {
        *bin_hash = fnv1a64(bin.data(), bin.size());
        return prog;
    }
    if (prog) clReleaseProgram(prog);
    return nullptr;
}

// program -> (source key, binary hash) for programs running from a cached binary.
std::map<cl_program, std::pair<uint64_t, uint64_t>> g_binary_identity;

// Core: try cache → load binary; otherwise compile from source and cache.
// Used by both OpenCLContext::build_program and the static helper.
cl_program build_cached_core(cl_context ctx, cl_device_id dev,
                             const std::string& source,
                             const std::string& options,
                             bool from_binary) {
    char dev_name[256] = {0};
    char drv_ver [256] = {0};
    clGetDeviceInfo(dev, CL_DEVICE_NAME,    sizeof(dev_name), dev_name, nullptr);
    clGetDeviceInfo(dev, CL_DRIVER_VERSION, sizeof(drv_ver),  drv_ver,  nullptr);

    std::string key_str;
    key_str.reserve(source.size() + options.size() + 600);
    key_str += source;
    key_str += '|';
    key_str += options;
    key_str += '|';
    key_str += dev_name;
    key_str += '|';
    key_str += drv_ver;
    uint64_t cache_key = fnv1a64(key_str.data(), key_str.size());

    bool cache_dir_ok = ensure_cache_dir();
    std::string bin_path = cache_path(cache_key);
    cl_int err = CL_SUCCESS;

    if (cache_dir_ok) {
        uint64_t bin_hash = 0;
        if (cl_program prog = load_binary(ctx, dev, bin_path, options, &bin_hash)) {
            if (from_binary) g_binary_identity[prog] = {cache_key, bin_hash};
            return prog;
        }
    }

    const char* src_ptr = source.c_str();
    size_t src_len = source.size();
    cl_program program = clCreateProgramWithSource(ctx, 1, &src_ptr, &src_len, &err);
    if (err != CL_SUCCESS) {
        NNOPT_ERROR_FMT("clCreateProgramWithSource failed (err=%d)", (int)err);
        return nullptr;
    }
    err = clBuildProgram(program, 1, &dev, options.c_str(), nullptr, nullptr);
    if (err != CL_SUCCESS) {
        NNOPT_ERROR_FMT("clBuildProgram FAILED (err=%d)", (int)err);
        size_t log_size = 0;
        clGetProgramBuildInfo(program, dev, CL_PROGRAM_BUILD_LOG, 0, nullptr, &log_size);
        if (log_size > 0) {
            std::vector<char> log(log_size + 1, 0);
            clGetProgramBuildInfo(program, dev, CL_PROGRAM_BUILD_LOG, log_size, log.data(), nullptr);
            fprintf(stderr, "OpenCL Build Log: %s\n", log.data());
            fflush(stderr);
        }
        clReleaseProgram(program);
        return nullptr;
    }

    if (cache_dir_ok) {
        cl_uint num_devs = 0;
        clGetProgramInfo(program, CL_PROGRAM_NUM_DEVICES, sizeof(num_devs), &num_devs, nullptr);
        if (num_devs == 1) {
            size_t bin_size = 0;
            clGetProgramInfo(program, CL_PROGRAM_BINARY_SIZES, sizeof(bin_size), &bin_size, nullptr);
            if (bin_size > 0) {
                std::vector<unsigned char> bin(bin_size);
                unsigned char* bin_ptr = bin.data();
                if (clGetProgramInfo(program, CL_PROGRAM_BINARIES,
                                     sizeof(unsigned char*), &bin_ptr, nullptr) == CL_SUCCESS &&
                    write_file(bin_path, bin.data(), bin_size) && from_binary) {
                    uint64_t bin_hash = 0;
                    if (cl_program prog = load_binary(ctx, dev, bin_path, options, &bin_hash)) {
                        clReleaseProgram(program);
                        g_binary_identity[prog] = {cache_key, bin_hash};
                        return prog;
                    }
                }
            }
        }
    }
    return program;
}

}  // namespace


uint64_t nnopt_fnv1a64(const std::string& s) { return fnv1a64(s.data(), s.size()); }

OpenCLContext::OpenCLContext() {}

OpenCLContext::~OpenCLContext() {
    for (auto& kv : shared_kernels_) if (kv.second) clReleaseKernel(kv.second);
    for (auto& kv : file_programs_) if (kv.second) clReleaseProgram(kv.second);
    if (queue_) clReleaseCommandQueue(queue_);
    if (context_) clReleaseContext(context_);
}

bool OpenCLContext::initialize(int platform_idx, int device_idx) {
    cl_uint num_platforms;
    clGetPlatformIDs(0, nullptr, &num_platforms);
    if (num_platforms == 0) return false;

    std::vector<cl_platform_id> platforms(num_platforms);
    clGetPlatformIDs(num_platforms, platforms.data(), nullptr);

    if (platform_idx >= (int)num_platforms) platform_idx = 0;
    platform_ = platforms[platform_idx];

    cl_uint num_devices;
    clGetDeviceIDs(platform_, CL_DEVICE_TYPE_ALL, 0, nullptr, &num_devices);
    if (num_devices == 0) return false;

    std::vector<cl_device_id> devices(num_devices);
    clGetDeviceIDs(platform_, CL_DEVICE_TYPE_ALL, num_devices, devices.data(), nullptr);

    if (device_idx >= (int)num_devices) device_idx = 0;
    device_ = devices[device_idx];

    cl_int err;
    context_ = clCreateContext(nullptr, 1, &device_, nullptr, nullptr, &err);
    if (err != CL_SUCCESS) return false;

    // CL_QUEUE_PROFILING_ENABLE forces the GPU to record start/end timestamps
    // on every dispatch — measurable overhead (~1–3% at our 240-disp/tok rate).
    // Set it under either NNOPT_PROFILE=1 (legacy) or NNOPT_KERNEL_PROFILE=1
    // (kernel_profiler.h) so the per-label timings actually populate.
    cl_command_queue_properties q_props = 0;
    {
        const char* a = std::getenv("NNOPT_PROFILE");
        // Self-arms in a diagnostic build: the app cannot set env vars for a
        // measurement run, and the per-kernel breakdown is the only thing that
        // says WHICH shape to tune (GEMV turned out to be 96.9% of GPU time,
        // dominated by N=4608 rather than the lm_head everyone assumes).
#ifdef NNOPT_PROFILE_DEFAULT_ON
        static const char* kProfileOn = "1";
        const char* b = std::getenv("NNOPT_KERNEL_PROFILE"); if (!b) b = kProfileOn;
#else
        const char* b = std::getenv("NNOPT_KERNEL_PROFILE");
#endif
        if ((a && a[0] == '1') || (b && b[0] == '1')) q_props |= CL_QUEUE_PROFILING_ENABLE;
    }
    queue_ = clCreateCommandQueue(context_, device_, q_props, &err);
    if (err != CL_SUCCESS) return false;

    // ── CLBlast device-query probe ──────────────────────────────────────────
    // CLBlast fails on PowerVR GE8320 with "clGetDeviceInfo: -30", but every
    // query our own code makes succeeds on the same device. The difference is
    // the CALL FORM, not the parameter:
    //
    //   CLBlast (clpp11.hpp:390-396):  clGetDeviceInfo(d, p, 0, nullptr, &bytes)   <- size probe
    //                                  clGetDeviceInfo(d, p, bytes, &val, nullptr)
    //   Ours:                          clGetDeviceInfo(d, p, sizeof(v), &v, nullptr)
    //
    // A driver that rejects the size-probe form fails for CLBlast on a parameter
    // that works fine for us. This prints both forms per parameter so the failing
    // one is named instead of guessed. Enable with NNOPT_CL_PROBE=1.
    // Self-arms in the diagnostic build (same define as the dispatch tracer) because
    // the app has no known env-var plumbing to the engine process. NNOPT_CL_PROBE=0
    // forces it off.
    // Always on: ~20 lines printed once at init, negligible cost, and it is the
    // only way to see a driver's clGetDeviceInfo behaviour from a user's log.
    // NNOPT_CL_PROBE=0 forces it off.
    { const char* pv = std::getenv("NNOPT_CL_PROBE"); const bool probe_on = !(pv && pv[0] == '0');
    if (probe_on) {
        // These two are OpenCL 2.0-only and our headers are pinned to 1.2, so the
        // enum names do not exist at compile time. Define the numeric values so the
        // probe can ASK a 1.2 device for them — the whole point is to see whether a
        // 2.0-only query returns -30 here.
        #ifndef CL_DEVICE_IMAGE_PITCH_ALIGNMENT
          #define CL_DEVICE_IMAGE_PITCH_ALIGNMENT 0x104A
        #endif
        #ifndef CL_DEVICE_IMAGE_BASE_ADDRESS_ALIGNMENT
          #define CL_DEVICE_IMAGE_BASE_ADDRESS_ALIGNMENT 0x104B
        #endif
        struct Q { const char* name; cl_device_info id; size_t sz; };
        const Q qs[] = {
            {"CL_DEVICE_NAME",                    CL_DEVICE_NAME,                    0},
            {"CL_DEVICE_VENDOR",                  CL_DEVICE_VENDOR,                  0},
            {"CL_DEVICE_VERSION",                 CL_DEVICE_VERSION,                 0},
            {"CL_DEVICE_OPENCL_C_VERSION",        CL_DEVICE_OPENCL_C_VERSION,        0},
            {"CL_DEVICE_EXTENSIONS",              CL_DEVICE_EXTENSIONS,              0},
            {"CL_DRIVER_VERSION",                 CL_DRIVER_VERSION,                 0},
            {"CL_DEVICE_PLATFORM",                CL_DEVICE_PLATFORM,                sizeof(cl_platform_id)},
            {"CL_DEVICE_TYPE",                    CL_DEVICE_TYPE,                    sizeof(cl_device_type)},
            {"CL_DEVICE_MAX_COMPUTE_UNITS",       CL_DEVICE_MAX_COMPUTE_UNITS,       sizeof(cl_uint)},
            {"CL_DEVICE_MAX_CLOCK_FREQUENCY",     CL_DEVICE_MAX_CLOCK_FREQUENCY,     sizeof(cl_uint)},
            {"CL_DEVICE_MAX_WORK_GROUP_SIZE",     CL_DEVICE_MAX_WORK_GROUP_SIZE,     sizeof(size_t)},
            {"CL_DEVICE_MAX_WORK_ITEM_DIMENSIONS",CL_DEVICE_MAX_WORK_ITEM_DIMENSIONS,sizeof(cl_uint)},
            {"CL_DEVICE_MAX_WORK_ITEM_SIZES",     CL_DEVICE_MAX_WORK_ITEM_SIZES,     0},
            {"CL_DEVICE_LOCAL_MEM_SIZE",          CL_DEVICE_LOCAL_MEM_SIZE,          sizeof(cl_ulong)},
            {"CL_DEVICE_GLOBAL_MEM_SIZE",         CL_DEVICE_GLOBAL_MEM_SIZE,         sizeof(cl_ulong)},
            {"CL_DEVICE_MAX_MEM_ALLOC_SIZE",      CL_DEVICE_MAX_MEM_ALLOC_SIZE,      sizeof(cl_ulong)},
            {"CL_DEVICE_IMAGE_SUPPORT",           CL_DEVICE_IMAGE_SUPPORT,           sizeof(cl_bool)},
            {"CL_DEVICE_IMAGE_PITCH_ALIGNMENT",   CL_DEVICE_IMAGE_PITCH_ALIGNMENT,   sizeof(cl_uint)},
            {"CL_DEVICE_IMAGE_BASE_ADDRESS_ALIGNMENT", CL_DEVICE_IMAGE_BASE_ADDRESS_ALIGNMENT, sizeof(cl_uint)},
        };
        fprintf(stderr, "NNOPT_CL_PROBE: param | size-probe(CLBlast form) | direct(our form)\n");
        for (const auto& q : qs) {
            size_t bytes = 0;
            const cl_int e_size = clGetDeviceInfo(device_, q.id, 0, nullptr, &bytes);
            unsigned char buf[8192];
            cl_int e_direct = CL_SUCCESS;
            const size_t want = q.sz ? q.sz : (bytes && bytes <= sizeof(buf) ? bytes : sizeof(buf));
            e_direct = clGetDeviceInfo(device_, q.id, want, buf, nullptr);
            fprintf(stderr, "NNOPT_CL_PROBE: %-42s size=%-4d(bytes=%zu) direct=%-4d %s\n",
                    q.name, (int)e_size, bytes, (int)e_direct,
                    (e_size != CL_SUCCESS || e_direct != CL_SUCCESS) ? "<<<< FAILS" : "");
        }
        fflush(stderr);
    }
    }

    // ── One-time device banner (matches mms-tts format). Always shown — it's
    // small + useful. Debug builds additionally dump the full extensions list.
    {
        char platform_name[128] = {0};
        char device_name[128]   = {0};
        char device_version[128]= {0};
        char driver_version[256]= {0};
        char ext_buf[8192]      = {0};
        cl_uint cu = 0;
        size_t max_wg = 0;
        cl_ulong gmem = 0, lmem = 0;
        cl_uint clock_mhz = 0;
        cl_platform_id platform = nullptr;
        clGetDeviceInfo(device_, CL_DEVICE_PLATFORM, sizeof(platform), &platform, nullptr);
        if (platform) clGetPlatformInfo(platform, CL_PLATFORM_NAME, sizeof(platform_name), platform_name, nullptr);
        clGetDeviceInfo(device_, CL_DEVICE_NAME,                 sizeof(device_name),    device_name,    nullptr);
        clGetDeviceInfo(device_, CL_DEVICE_VERSION,              sizeof(device_version), device_version, nullptr);
        clGetDeviceInfo(device_, CL_DRIVER_VERSION,              sizeof(driver_version), driver_version, nullptr);
        clGetDeviceInfo(device_, CL_DEVICE_MAX_COMPUTE_UNITS,    sizeof(cu),       &cu,       nullptr);
        clGetDeviceInfo(device_, CL_DEVICE_MAX_WORK_GROUP_SIZE,  sizeof(max_wg),   &max_wg,   nullptr);
        clGetDeviceInfo(device_, CL_DEVICE_GLOBAL_MEM_SIZE,      sizeof(gmem),     &gmem,     nullptr);
        clGetDeviceInfo(device_, CL_DEVICE_LOCAL_MEM_SIZE,       sizeof(lmem),     &lmem,     nullptr);
        clGetDeviceInfo(device_, CL_DEVICE_MAX_CLOCK_FREQUENCY,  sizeof(clock_mhz),&clock_mhz,nullptr);
        clGetDeviceInfo(device_, CL_DEVICE_EXTENSIONS, sizeof(ext_buf) - 1, ext_buf, nullptr);
        const bool has_fp16    = std::strstr(ext_buf, "cl_khr_fp16")          != nullptr;
        const bool has_perfhnt = std::strstr(ext_buf, "cl_qcom_perf_hint")    != nullptr;
        const bool has_record  = std::strstr(ext_buf, "cl_qcom_recordable_queues") != nullptr;
        const bool has_dotp8   = std::strstr(ext_buf, "cl_qcom_dot_product8") != nullptr;
        // Adreno 619 (SM6375) ADVERTISES cl_qcom_reqd_sub_group_size in CL_DEVICE_EXTENSIONS but its
        // compiler rejects the pragma (clBuildProgram -11). Advertisement != usability — so compile-probe it.
        auto ext_compiles = [&](const char* src) -> bool {
            cl_int e; const char* s = src;
            cl_program p = clCreateProgramWithSource(context_, 1, &s, nullptr, &e);
            if (e != CL_SUCCESS || !p) return false;
            e = clBuildProgram(p, 1, &device_, "", nullptr, nullptr);
            clReleaseProgram(p);
            return e == CL_SUCCESS;
        };
        const bool has_reqdsg  = (std::strstr(ext_buf, "cl_qcom_reqd_sub_group_size") != nullptr) && ext_compiles(
            "#pragma OPENCL EXTENSION cl_qcom_reqd_sub_group_size : enable\n"
            "__attribute__((qcom_reqd_sub_group_size(\"full\"))) __kernel void p(){}\n");
        fprintf(stderr, "── OpenCL device ────────────────────────────────────────────\n");
        fprintf(stderr, "  platform        %s\n", platform_name);
        fprintf(stderr, "  device          %s\n", device_name);
        fprintf(stderr, "  version         %s\n", device_version);
        fprintf(stderr, "  driver          %s\n", driver_version);
        fprintf(stderr, "  compute_units   %u\n", (unsigned)cu);
        fprintf(stderr, "  max_clock_MHz   %u\n", (unsigned)clock_mhz);
        fprintf(stderr, "  max_workgroup   %zu\n", max_wg);
        fprintf(stderr, "  global_mem      %.0f MB\n", (double)gmem / (1024.0 * 1024.0));
        fprintf(stderr, "  local_mem       %.0f KB\n", (double)lmem / 1024.0);
        fprintf(stderr, "  cl_khr_fp16            %s\n", has_fp16    ? "yes" : "no");
        fprintf(stderr, "  qcom_perf_hint         %s\n", has_perfhnt ? "yes" : "no");
        fprintf(stderr, "  qcom_recordable_queues %s\n", has_record  ? "yes" : "no");
        fprintf(stderr, "  qcom_dot_product8      %s\n", has_dotp8   ? "yes" : "no");
        fprintf(stderr, "  qcom_reqd_sub_group_size %s\n", has_reqdsg ? "yes" : "no");
        fprintf(stderr, "─────────────────────────────────────────────────────────────\n");
        fprintf(stderr, "  cl_device_extensions   %s\n", ext_buf);
        fflush(stderr);
    }

    // cl_qcom_perf_hint — boost-clock hint to the Adreno KGSL driver.
    // Tells the dynamic-frequency governor to pin this context at the
    // highest available power level instead of waiting for sustained load
    // to detect a high-priority workload. Only Adreno GPUs respond.
    //
    // We load clSetPerfHintQCOM dynamically via clGetExtensionFunctionAddress
    // because vendor headers aren't part of the standard cl.h we include
    // (Qualcomm ships them with the Adreno SDK, not Khronos). Symbol name
    // and constants come from public Adreno OpenCL Programming Guide.
    //
    // Set NNOPT_NO_PERF_HINT=1 to disable (e.g. for thermal-tuning A/B).
    if (const char* off = std::getenv("NNOPT_NO_PERF_HINT"); !(off && off[0]=='1')) {
        typedef cl_int (CL_API_CALL *clSetPerfHintQCOM_fn)(cl_context, cl_uint);
        constexpr cl_uint CL_PERF_HINT_HIGH_QCOM = 0x40C3;

        auto fn = (clSetPerfHintQCOM_fn)clGetExtensionFunctionAddressForPlatform(
            platform_, "clSetPerfHintQCOM");

        // Try dlsym with RTLD_DEFAULT — searches all currently-loaded libs
        // for the symbol. Skips the ICD if the symbol is in libOpenCL.so
        // already mapped into the process. Avoids a fresh dlopen.
        if (!fn) {
            fn = (clSetPerfHintQCOM_fn)dlsym(RTLD_DEFAULT, "clSetPerfHintQCOM");
        }

        if (fn) {
            cl_int hint_err = fn(context_, CL_PERF_HINT_HIGH_QCOM);
            std::cerr << "PerfHint: clSetPerfHintQCOM(HIGH) -> err=" << hint_err << std::endl;
        } else {
            std::cerr << "PerfHint: clSetPerfHintQCOM not exposed (ICD blocks vendor symbols)" << std::endl;
        }
    }

    // cl_qcom_recordable_queues entry-point load (PDF §9.1.3). dlsym from the
    // already-loaded libOpenCL.so — same pattern as run_record_probe in main.cpp.
    fn_new_recording_     = (clNewRecordingQCOM_fn)    dlsym(RTLD_DEFAULT, "clNewRecordingQCOM");
    fn_end_recording_     = (clEndRecordingQCOM_fn)    dlsym(RTLD_DEFAULT, "clEndRecordingQCOM");
    fn_release_recording_ = (clReleaseRecordingQCOM_fn)dlsym(RTLD_DEFAULT, "clReleaseRecordingQCOM");
    fn_enqueue_recording_ = (clEnqueueRecordingQCOM_fn)dlsym(RTLD_DEFAULT, "clEnqueueRecordingQCOM");
    record_fns_loaded_ = (fn_new_recording_ && fn_end_recording_ &&
                          fn_release_recording_ && fn_enqueue_recording_);
    if (record_fns_loaded_) {
        std::cerr << "RecordQ: cl_qcom_recordable_queues entry points loaded" << std::endl;
    } else {
        std::cerr << "RecordQ: cl_qcom_recordable_queues NOT available" << std::endl;
    }

    return true;
}

cl_command_queue OpenCLContext::create_recordable_queue() {
    if (!record_fns_loaded_) return nullptr;
    constexpr cl_command_queue_properties RECORD_BIT = (cl_command_queue_properties)1 << 30;
    cl_int err = CL_SUCCESS;
    cl_command_queue q = clCreateCommandQueue(context_, device_, RECORD_BIT, &err);
    if (err != CL_SUCCESS || !q) {
        std::cerr << "RecordQ: clCreateCommandQueue(RECORD_BIT) failed err=" << err << std::endl;
        return nullptr;
    }
    return q;
}

cl_recording_qcom OpenCLContext::new_recording(cl_command_queue q) const {
    if (!fn_new_recording_) return nullptr;
    cl_int err = CL_SUCCESS;
    cl_recording_qcom rec = fn_new_recording_(q, &err);
    if (err != CL_SUCCESS) return nullptr;
    return rec;
}

cl_int OpenCLContext::end_recording(cl_recording_qcom rec) const {
    if (!fn_end_recording_) return CL_INVALID_OPERATION;
    return fn_end_recording_(rec);
}

cl_int OpenCLContext::release_recording(cl_recording_qcom rec) const {
    if (!fn_release_recording_) return CL_INVALID_OPERATION;
    return fn_release_recording_(rec);
}

cl_int OpenCLContext::enqueue_recording(cl_command_queue live_q,
                                        cl_recording_qcom rec,
                                        size_t num_args,
                                        const cl_array_arg_qcom* args) const {
    if (!fn_enqueue_recording_) return CL_INVALID_OPERATION;
    return fn_enqueue_recording_(live_q, rec, num_args, args,
                                 0, nullptr, 0, nullptr, 0, nullptr,
                                 0, nullptr, nullptr);
}

// Helper: append USE_FP16 + fast-relaxed-math to options if not present.
static std::string make_effective_options(const std::string& options) {
    std::string eff = options;
#ifdef NNOPT_USE_FP16
    if (eff.find("USE_FP16") == std::string::npos) {
        if (!eff.empty()) eff += " ";
        eff += "-D USE_FP16=1";
    }
#endif
    if (eff.find("-cl-fast-relaxed-math") == std::string::npos) {
        if (!eff.empty()) eff += " ";
        eff += "-cl-fast-relaxed-math";
    }
    return eff;
}

cl_program OpenCLContext::build_program(const std::string& source, const std::string& options) {
    return build_cached_core(context_, device_, source, make_effective_options(options), /*from_binary=*/false);
}

cl_kernel OpenCLContext::shared_kernel(cl_program program, const char* name, cl_int* err) {
    static const bool share = [] {
        const char* rec = std::getenv("NNOPT_RECORD");
        const char* off = std::getenv("NNOPT_SHARE_KERNELS");
        return !(rec && rec[0] == '1') && !(off && off[0] == '0');
    }();
    if (!share) return clCreateKernel(program, name, err);
    cl_kernel& k = shared_kernels_[{program, name}];
    *err = CL_SUCCESS;
    if (!k) {
        k = clCreateKernel(program, name, err);
        if (*err != CL_SUCCESS) k = nullptr;
    }
    if (k) clRetainKernel(k);
    return k;
}

std::string OpenCLContext::cached_program_identity(cl_program program) {
    auto it = g_binary_identity.find(program);
    if (it == g_binary_identity.end()) return "";
    char b[64];
    snprintf(b, sizeof(b), "source %016llx binary %016llx",
             (unsigned long long)it->second.first, (unsigned long long)it->second.second);
    return b;
}

cl_program OpenCLContext::build_cached_program_from_queue(
    cl_command_queue queue, const std::string& source, const std::string& options, bool from_binary) {
    cl_context  ctx = nullptr;
    cl_device_id dev = nullptr;
    if (clGetCommandQueueInfo(queue, CL_QUEUE_CONTEXT, sizeof(ctx), &ctx, nullptr) != CL_SUCCESS ||
        clGetCommandQueueInfo(queue, CL_QUEUE_DEVICE,  sizeof(dev), &dev, nullptr) != CL_SUCCESS) {
        return nullptr;
    }
    return build_cached_core(ctx, dev, source, make_effective_options(options), from_binary);
}

cl_program OpenCLContext::build_program_from_file(const std::string& path, const std::string& options) {
    const std::string key = path + "|" + options;
    if (auto it = file_programs_.find(key); it != file_programs_.end()) {
        clRetainProgram(it->second);
        return it->second;
    }
    std::ifstream file(path);
    if (!file.is_open()) {
        NNOPT_ERROR_FMT("Failed to open kernel file: %s", path.c_str());
        return nullptr;
    }

    std::stringstream buffer;
    buffer << file.rdbuf();
    std::string src = buffer.str();

    // Inline `#include "utils.cl"` — Adreno's OpenCL compiler doesn't resolve
    // relative includes from in-memory program sources. Some models (lfm2.5,
    // mamba) declare a shared dtype-preamble in kernels/utils.cl and pull it
    // in via #include; if we find that marker as a real directive (not inside
    // a // comment) we splice the file contents.
    {
        const std::string inc_marker = "#include \"utils.cl\"";
        size_t scan = 0;
        std::string utils_src;
        bool utils_loaded = false;
        while (scan < src.size()) {
            size_t found = src.find(inc_marker, scan);
            if (found == std::string::npos) break;
            // Find start of this line.
            size_t line_start = found;
            while (line_start > 0 && src[line_start - 1] != '\n') line_start--;
            // Skip if a "//" comment is open before the match on this line.
            bool in_comment = false;
            for (size_t i = line_start; i + 1 < found; i++) {
                if (src[i] == '/' && src[i + 1] == '/') { in_comment = true; break; }
            }
            if (in_comment) {
                scan = found + inc_marker.size();
                continue;
            }
            if (!utils_loaded) {
                std::ifstream uf("kernels/utils.cl");
                if (uf.is_open()) {
                    std::stringstream ub;
                    ub << uf.rdbuf();
                    utils_src = ub.str();
                    utils_loaded = true;
                }
            }
            if (utils_loaded) {
                src.replace(found, inc_marker.size(), utils_src);
                scan = found + utils_src.size();
            } else {
                break;
            }
        }
    }

    cl_program prog = build_program(src, options);
    if (!prog) {
        NNOPT_ERROR_FMT("OpenCL kernel compilation FAILED for: %s (file opened OK, but clBuildProgram returned error)", path.c_str());
        return nullptr;
    }
    file_programs_[key] = prog;
    clRetainProgram(prog);
    return prog;
}

std::string OpenCLContext::device_name() const {
    char name[256];
    clGetDeviceInfo(device_, CL_DEVICE_NAME, sizeof(name), name, nullptr);
    return std::string(name);
}

size_t OpenCLContext::max_work_group_size() const {
    size_t size;
    clGetDeviceInfo(device_, CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof(size), &size, nullptr);
    return size;
}

size_t OpenCLContext::local_mem_size() const {
    cl_ulong size;
    clGetDeviceInfo(device_, CL_DEVICE_LOCAL_MEM_SIZE, sizeof(size), &size, nullptr);
    return (size_t)size;
}

std::string OpenCLContext::device_description() const {
    auto str = [&](cl_device_info q) -> std::string {
        char buf[512] = {0};
        if (clGetDeviceInfo(device_, q, sizeof(buf), buf, nullptr) != CL_SUCCESS) return "?";
        return std::string(buf);
    };
    auto u32 = [&](cl_device_info q) -> std::string {
        cl_uint v = 0;
        if (clGetDeviceInfo(device_, q, sizeof(v), &v, nullptr) != CL_SUCCESS) return "?";
        return std::to_string(v);
    };
    auto u64_bytes = [&](cl_device_info q) -> cl_ulong {
        cl_ulong v = 0;
        if (clGetDeviceInfo(device_, q, sizeof(v), &v, nullptr) != CL_SUCCESS) return 0;
        return v;
    };

    // Adreno's KGSL driver exposes the actual GPU model at /sys/class/kgsl/...
    // Older driver builds return only "QUALCOMM Adreno(TM)" via CL_DEVICE_NAME
    // (no chip number); splice the sysfs model in when CL_DEVICE_NAME lacks digits.
    std::string name = device_name();
    bool name_has_digit = false;
    for (char c : name) if (c >= '0' && c <= '9') { name_has_digit = true; break; }
    if (!name_has_digit) {
        std::ifstream f("/sys/class/kgsl/kgsl-3d0/gpu_model");
        std::string m;
        if (f.is_open() && std::getline(f, m)) {
            while (!m.empty() && (m.back() == '\n' || m.back() == '\r' || m.back() == ' ')) m.pop_back();
            // "Adreno620v2" -> "Adreno 620v2"
            size_t apos = m.find("Adreno");
            if (apos != std::string::npos && apos + 6 < m.size() &&
                m[apos + 6] >= '0' && m[apos + 6] <= '9') {
                m.insert(apos + 6, " ");
            }
            const std::string tm_marker = "Adreno(TM)";
            size_t tm = name.find(tm_marker);
            if (!m.empty() && tm != std::string::npos) {
                name.replace(tm, tm_marker.size(), m);
            } else if (!m.empty()) {
                name += " (" + m + ")";
            }
        }
    }

    // CL_DEVICE_VERSION is "OpenCL X.Y <impl details>" — keep just "X.Y".
    std::string ver = str(CL_DEVICE_VERSION);
    if (ver.rfind("OpenCL ", 0) == 0) {
        size_t sp = ver.find(' ', 7);
        ver = (sp == std::string::npos) ? ver.substr(7) : ver.substr(7, sp - 7);
    }

    // CL_DRIVER_VERSION on Adreno is a verbose build banner. The only piece
    // that meaningfully changes between driver releases is the "Compiler EXXX..."
    // token — extract it; fall back to first whitespace-token otherwise.
    std::string drv = str(CL_DRIVER_VERSION);
    {
        size_t pos = drv.find("Compiler ");
        if (pos != std::string::npos) drv = drv.substr(pos + 9);
        size_t end = drv.find_first_of(" \t\r\n");
        if (end != std::string::npos) drv = drv.substr(0, end);
    }

    cl_ulong gmem = u64_bytes(CL_DEVICE_GLOBAL_MEM_SIZE);
    cl_ulong lmem = u64_bytes(CL_DEVICE_LOCAL_MEM_SIZE);
    char gbuf[32], lbuf[32];
    snprintf(gbuf, sizeof(gbuf), "%.1f GB", gmem / 1e9);
    snprintf(lbuf, sizeof(lbuf), "%llu KB", (unsigned long long)(lmem / 1024));

    // Android SoC model + platform codename. OpenCL exposes neither, so this
    // is the only way to surface the actual chip (e.g. SM7250 / lito).
    std::string soc;
#ifdef __ANDROID__
    {
        char model[PROP_VALUE_MAX] = {0};
        char board[PROP_VALUE_MAX] = {0};
        __system_property_get("ro.soc.model", model);
        __system_property_get("ro.board.platform", board);
        if (model[0]) {
            soc = model;
            if (board[0]) soc += " (" + std::string(board) + ")";
        } else if (board[0]) {
            soc = board;
        }
    }
#endif

    std::ostringstream os;
    os << name << "\n";
    if (!soc.empty()) os << "  SoC:    " << soc << "\n";
    os << "  Memory: " << gbuf << " global / " << lbuf << " local\n"
       << "  CUs:    " << u32(CL_DEVICE_MAX_COMPUTE_UNITS) << "\n"
       << "  Clock:  " << u32(CL_DEVICE_MAX_CLOCK_FREQUENCY) << " MHz\n"
       << "  OpenCL: " << ver << "\n"
       << "  Driver: " << drv;
    return os.str();
}
