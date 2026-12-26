#include "profiler.h"
#include "gpu_pacer.h"   // ANR fix: hand the GPU to the UI every ~50 ms (NNOPT_GPU_YIELD=1)

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <map>
#include <vector>

namespace KernelProfiler {

struct Profile {
    uint64_t total_ns = 0;
    int      count    = 0;
};

static std::map<std::string, Profile> g_profile;
static std::vector<std::pair<std::string, cl_event>> g_pending;

cl_event* event_for(const char* label) {
    if (!enabled()) return nullptr;
    g_pending.push_back({label, nullptr});
    return &g_pending.back().second;
}

void process_pending() {
    if (g_pending.empty()) return;
    for (auto& kv : g_pending) {
        if (kv.second == nullptr) continue;
        cl_ulong t_start = 0, t_end = 0;
        cl_int s1 = clGetEventProfilingInfo(kv.second, CL_PROFILING_COMMAND_START, sizeof(t_start), &t_start, nullptr);
        cl_int s2 = clGetEventProfilingInfo(kv.second, CL_PROFILING_COMMAND_END,   sizeof(t_end),   &t_end,   nullptr);
        if (s1 == CL_SUCCESS && s2 == CL_SUCCESS && t_end >= t_start) {
            auto& p = g_profile[kv.first];
            p.total_ns += (t_end - t_start);
            p.count    += 1;
        }
        clReleaseEvent(kv.second);
        kv.second = nullptr;
    }
    g_pending.clear();
}

void dump_summary() {
    process_pending();
    if (g_profile.empty()) return;

    std::vector<std::pair<std::string, Profile>> sorted(g_profile.begin(), g_profile.end());
    std::sort(sorted.begin(), sorted.end(),
              [](const std::pair<std::string, Profile>& a,
                 const std::pair<std::string, Profile>& b) {
                  return a.second.total_ns > b.second.total_ns;
              });

    uint64_t grand_total_ns = 0;
    for (const auto& kv : sorted) grand_total_ns += kv.second.total_ns;

    fprintf(stderr, "\n=== KERNEL PROFILE (env NNOPT_PROFILE=1) ===\n");
    fprintf(stderr, "%-32s %12s %8s %12s %8s\n", "label", "total_ms", "%total", "calls", "avg_us");
    fprintf(stderr, "%-32s %12s %8s %12s %8s\n", "--------------------------------",
            "------------", "--------", "------------", "--------");
    for (const auto& kv : sorted) {
        const std::string& name = kv.first;
        const Profile& p = kv.second;
        double total_ms = p.total_ns / 1.0e6;
        double pct      = grand_total_ns > 0 ? 100.0 * (double)p.total_ns / (double)grand_total_ns : 0.0;
        double avg_us   = p.count > 0 ? (p.total_ns / 1.0e3) / (double)p.count : 0.0;
        fprintf(stderr, "%-32s %12.3f %7.2f%% %12d %8.2f\n",
                name.c_str(), total_ms, pct, p.count, avg_us);
    }
    fprintf(stderr, "=== TOTAL GPU kernel time: %.3f ms ===\n\n", grand_total_ns / 1.0e6);
}

void reset() {
    for (auto& kv : g_pending) {
        if (kv.second) clReleaseEvent(kv.second);
    }
    g_pending.clear();
    g_profile.clear();
}

}  // namespace KernelProfiler

cl_int nnopt_enqueue_profiled(cl_command_queue queue, cl_kernel kernel,
                              cl_uint work_dim, const size_t* gwo,
                              const size_t* gws, const size_t* lws,
                              cl_uint num_wait, const cl_event* wait_list,
                              cl_event* evt) {
    if (!KernelProfiler::enabled() || evt != nullptr) {
        // With NNOPT_GPU_YIELD=1 (the app) kernels are paced, and long ones sliced, so the
        // phone's UI frames get the GPU in between. Otherwise a plain passthrough.
        if (evt == nullptr && num_wait == 0 && GpuPacer::get().enabled())
            return GpuPacer::get().enqueue(queue, kernel, work_dim, gwo, gws, lws);
        cl_int e = clEnqueueNDRangeKernel(queue, kernel, work_dim, gwo, gws, lws,
                                          num_wait, wait_list, evt);
        GpuPacer::get().checkpoint(queue);
        return e;
    }
    char name[160] = {0};
    clGetKernelInfo(kernel, CL_KERNEL_FUNCTION_NAME, sizeof(name) - 64, name, nullptr);
    // Append dispatch dims so different shapes of the same kernel get their
    // own profile rows (e.g. conv1d_dilated_c4x4_g32x2624).
    size_t len = strlen(name);
    if (work_dim >= 1 && gws) {
        snprintf(name + len, sizeof(name) - len, "_g%zu", gws[0]);
        len = strlen(name);
        for (cl_uint d = 1; d < work_dim && d < 3; ++d) {
            snprintf(name + len, sizeof(name) - len, "x%zu", gws[d]);
            len = strlen(name);
        }
    }
    return clEnqueueNDRangeKernel(queue, kernel, work_dim, gwo, gws, lws,
                                  num_wait, wait_list,
                                  KernelProfiler::event_for(name[0] ? name : "unknown_kernel"));
}
