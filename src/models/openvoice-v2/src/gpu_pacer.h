// gpu_pacer.h — keep long GPU runs from freezing the phone's screen.
//
// The engine runs in its own process, but it shares the GPU with the app's UI.
// When thousands of kernels are enqueued back to back, the driver submits them
// as a few huge batches and the UI's frames wait behind them. On a Razr 2020
// (Adreno 620) an OpenVoice clone made the UI wait 4-9 s for one frame, which
// Android reports as "Edgi isn't responding" (ANR, Play vitals Dec 2026).
//
// Fix: call checkpoint() after each kernel. Every `per_piece_` kernels it drains
// the queue (clFinish), so the GPU work is handed over in pieces of about
// BUDGET ms and the UI's frames get in between. The piece size recalibrates
// from the measured time of each piece, so it adapts to fast and slow GPUs.
//
// Only active when NNOPT_GPU_YIELD=1 (the Edgi app sets it; CLI runs and
// benchmarks are unchanged). Tunables:
//   NNOPT_GPU_YIELD_MS        target piece length, default 30 ms
//   NNOPT_GPU_YIELD_SLEEP_MS  extra idle gap after each piece, default 0 ms
//
// Header-only, no shared code between engines: copy it per engine.
#pragma once
#include <CL/cl.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <unordered_map>

class GpuPacer {
public:
    static GpuPacer& get() { static GpuPacer p; return p; }

    bool enabled() const { return enabled_; }

    // Call after enqueueing a kernel (or a stage). Cheap when disabled.
    inline void checkpoint(cl_command_queue q, const char* name = nullptr) {
        if (!enabled_) return;
        if (name) last_name_ = name;
        if (++count_ < per_piece_) return;
        count_ = 0;
        clFinish(q);
        auto now = clock::now();
        double ms = std::chrono::duration<double, std::milli>(now - last_).count();
        // A piece far over budget means one kernel alone is too long for the UI to get in
        // between: log it (rate-limited) so it shows in engine.log and can be split.
        if (ms > 300 && slow_logged_ < 200) {
            ++slow_logged_;
            std::fprintf(stderr, "GPU_PACER slow piece %.0f ms at +%.1f s (%d kernels, last %s)\n", ms,
                         std::chrono::duration<double>(now - born_).count(), per_piece_, last_name_ ? last_name_ : "?");
        }
        // Recalibrate: aim for budget_ms per piece. Smooth to avoid oscillation.
        if (ms > 0.05) {
            double want = per_piece_ * (budget_ms_ / ms);
            if (want < 1) want = 1;
            if (want > 100000) want = 100000;
            per_piece_ = (int)(0.5 * per_piece_ + 0.5 * want);
            if (per_piece_ < 1) per_piece_ = 1;
        }
        ++pieces_;
        if (sleep_ms_ > 0) std::this_thread::sleep_for(std::chrono::milliseconds(sleep_ms_));
        last_ = clock::now();
    }

    // One kernel can itself run for seconds on a budget GPU (OpenVoice's decoder convs: 0.3-3.5 s
    // each on Adreno 620), and nothing can get onto the GPU until it ends. This enqueues the NDRange
    // in slices along its LAST dimension (global work offset), each about budget ms, draining the
    // queue between slices. Only for kernels that index with get_global_id (an offset shifts it);
    // kernels using get_group_id/get_local_id for positions must not be sliced. `g[dim-1]` must
    // already be a multiple of `local[dim-1]` when local is given. Same results, same kernels.
    void run_sliced(cl_command_queue q, cl_kernel k, cl_uint dim, const size_t* g, const size_t* local,
                    const char* name) {
        const cl_uint d = dim - 1;
        const size_t total = g[d], unit = local ? local[d] : 1;
        size_t other = 1;
        for (cl_uint i = 0; i < d; ++i) other *= g[i];
        double& rate = rate_[name ? name : "?"];          // ns per work-item, 0 = not measured yet
        auto chunk_for = [&](double r) {
            size_t c = r > 0 ? (size_t)(budget_ms_ * 1e6 / (r * (double)other)) : 65536 / (other ? other : 1);
            c = (c / unit) * unit;
            return c < unit ? unit : c;
        };
        size_t chunk = chunk_for(rate);
        if (chunk >= total) {                            // short enough: one launch as before
            clEnqueueNDRangeKernel(q, k, dim, nullptr, g, local, 0, nullptr, nullptr);
            checkpoint(q, name);
            return;
        }
        clFinish(q);                                     // so each slice's timing is its own
        size_t off[3] = {0, 0, 0}, gs[3] = {g[0], dim > 1 ? g[1] : 1, dim > 2 ? g[2] : 1};
        for (size_t o = 0; o < total;) {
            size_t n = total - o < chunk ? total - o : chunk;
            off[d] = o; gs[d] = n;
            auto t0 = clock::now();
            clEnqueueNDRangeKernel(q, k, dim, off, gs, local, 0, nullptr, nullptr);
            clFinish(q);
            double ns = std::chrono::duration<double, std::nano>(clock::now() - t0).count();
            double r = ns / ((double)n * (double)other);
            rate = rate > 0 ? 0.5 * rate + 0.5 * r : r;
            chunk = chunk_for(rate);
            ++slices_;
            if (sleep_ms_ > 0) std::this_thread::sleep_for(std::chrono::milliseconds(sleep_ms_));
            o += n;
        }
        count_ = 0;
        last_ = clock::now();
    }

    long slices() const { return slices_; }

    // Call when the engine was idle (between requests), so idle time is not
    // counted as GPU time in the next piece.
    void reset_clock() { count_ = 0; last_ = clock::now(); }

    long pieces() const { return pieces_; }

private:
    using clock = std::chrono::steady_clock;
    GpuPacer() {
        const char* e = std::getenv("NNOPT_GPU_YIELD");
        enabled_ = e && e[0] && e[0] != '0';
        if (const char* b = std::getenv("NNOPT_GPU_YIELD_MS")) budget_ms_ = std::atof(b);
        if (budget_ms_ < 2) budget_ms_ = 2;
        if (const char* s = std::getenv("NNOPT_GPU_YIELD_SLEEP_MS")) sleep_ms_ = std::atoi(s);
        last_ = clock::now();
        if (enabled_) std::fprintf(stderr, "GPU_PACER on: %.0f ms pieces, %d ms gap (epoch %lld ms)\n", budget_ms_, sleep_ms_,
            (long long)std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count());
    }
    bool enabled_ = false;
    double budget_ms_ = 50.0;
    int sleep_ms_ = 0;
    int per_piece_ = 8;
    int count_ = 0;
    long pieces_ = 0;
    long slices_ = 0;
    std::unordered_map<std::string, double> rate_;
    clock::time_point last_;
    const char* last_name_ = nullptr;
    clock::time_point born_ = clock::now();
    int slow_logged_ = 0;
};
