// gpu_pacer.h — keep long GPU runs from freezing the phone's screen.
//
// The engine runs in its own process, but it shares the GPU with the app's UI.
// When thousands of kernels are enqueued back to back, the driver submits them
// as a few huge batches and the UI's frames wait behind them. On a Razr 2020
// (Adreno 620) an OpenVoice clone made the UI wait 4-9 s for one frame, which
// Android reports as "Edgi isn't responding" (ANR, Play vitals Dec 2026).
//
// Fix: call checkpoint() after each kernel (or layer). Every `per_piece_` kernels it drains
// the queue (clFinish), so the GPU work is handed over in pieces of about
// BUDGET ms and the UI's frames get in between. The piece size recalibrates
// from the measured time of each piece, so it adapts to fast and slow GPUs.
//
// Only active when NNOPT_GPU_YIELD=1 (the Edgi app sets it; CLI runs and
// benchmarks are unchanged). Tunables:
//   NNOPT_GPU_YIELD_MS        target piece length, default 50 ms
//   NNOPT_GPU_YIELD_SLEEP_MS  extra idle gap after each piece, default 0 ms
//   NNOPT_GPU_YIELD_PIPE=1    keep two pieces in flight (marker + wait for the one before) instead of
//                             draining: ~2% faster on Bonsai 1.7B / Adreno 650 but the screen can wait
//                             up to two pieces (seen 92-313 ms there vs 53 ms drained). Off by default.
//
// Header-only, no shared code between engines: copy it per engine.
#pragma once
#include "cl_loader.h"
#include <algorithm>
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
    double budget_ms() const { return budget_ms_; }

    // Call after enqueueing a kernel (or a stage). Cheap when disabled.
    inline void checkpoint(cl_command_queue q, const char* name = nullptr) {
        if (!enabled_) return;
        if (name) last_name_ = name;
        if (++count_ < per_piece_) return;
        count_ = 0;
        if (pipe_) {
            // Two pieces in flight: hand this one over, then wait for the one before it. The GPU
            // never waits for the host, and the screen still gets in after at most ~2 pieces.
            cl_event ev = nullptr;
            if (clEnqueueMarkerWithWaitList(q, 0, nullptr, &ev) != CL_SUCCESS) ev = nullptr;
            clFlush(q);
            if (prev_) { clWaitForEvents(1, &prev_); clReleaseEvent(prev_); }
            prev_ = ev;
        } else {
            clFinish(q);
        }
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
        ++run_pieces_;
        if (ms > run_max_ms_) run_max_ms_ = ms;
        if (sleep_ms_ > 0) std::this_thread::sleep_for(std::chrono::milliseconds(sleep_ms_));
        last_ = clock::now();
    }

    // TinyASR mixes hundreds of tiny kernels (the beam) with a few long ones (the encoder), so counting kernels makes
    // pieces of very uneven length. This hands over the queue by estimated time instead: each kernel's time per
    // work-item is measured on its first launch, and corrected by how long the pieces really take.
    void run_timed(cl_command_queue q, cl_kernel k, cl_uint dim, const size_t* g, const size_t* local, const char* name,
                   bool sliceable) {
        if (live_ms_ > 0) {
            CK(clEnqueueNDRangeKernel(q, k, dim, nullptr, g, local, 0, nullptr, nullptr));
            pending_ns_ = 1;
            if (++live_count_ % live_step_ == 0) drain(q);
            return;
        }
        double items = 1;
        for (cl_uint i = 0; i < dim; ++i) items *= (double)g[i];
        double& rate = rate_[name];
        if (sliceable && (rate > 0 ? rate * items > budget_ms_ * 1e6 : items > 65536)) {
            drain(q);
            run_sliced(q, k, dim, g, local, name);
            clFinish(q);
            pending_ns_ = 0;
            last_ = clock::now();
            return;
        }
        if (rate <= 0) {
            drain(q);
            CK(clEnqueueNDRangeKernel(q, k, dim, nullptr, g, local, 0, nullptr, nullptr));
            pending_ns_ = 1;
            const double ns = drain(q);
            rate = ns / items;
            return;
        }
        if (pending_ns_ > 0 && pending_ns_ + rate * items * scale_ > budget_ms_ * 1e6) drain(q);
        CK(clEnqueueNDRangeKernel(q, k, dim, nullptr, g, local, 0, nullptr, nullptr));
        pending_ns_ += rate * items * scale_;
    }
    // A live update always makes the same launches, so it is cut into equal numbers of them, with no estimates. Waiting
    // between pieces costs up to 30 ms each on PowerVR GE8320, so it starts with one piece and tries more, until they are
    // short enough for the screen or the update gets slower.
    void begin_live(double available_ms) {
        if (!enabled_) return;
        begin();
        pending_ns_ = 0;
        live_ms_ = available_ms;
        live_count_ = 0;
    }
    void end_live(cl_command_queue q) {
        if (!enabled_) return;
        drain(q);
        const double ms = std::chrono::duration<double, std::milli>(clock::now() - run_t0_).count(), longest = run_max_ms_;
        if (!live_settled_ && ++live_seen_ > 2) {     // the first two updates after a change do not count
            live_sum_ += ms;
            if (live_seen_ == 6) {
                const double mean = live_sum_ / 4;
                if (live_best_ > 0 && mean > 1.05 * live_best_ && mean > 0.6 * live_ms_) {
                    --live_pieces_;
                    live_settled_ = true;
                } else {
                    live_best_ = live_best_ > 0 ? std::min(live_best_, mean) : mean;
                    if (longest > 1.5 * budget_ms_ && live_pieces_ < 8) ++live_pieces_;
                    else live_settled_ = true;
                }
                live_seen_ = 0;
                live_sum_ = 0;
            }
        }
        live_step_ = std::max(1, (live_count_ + live_pieces_ - 1) / live_pieces_);
        live_ms_ = 0;
        end("chunk");
    }
    double drain(cl_command_queue q) {
        if (pending_ns_ <= 0) { last_ = clock::now(); return 0; }
        clFinish(q);
        const double ns = std::chrono::duration<double, std::nano>(clock::now() - last_).count();
        if (pending_ns_ > 1e6) {
            const double f = ns / pending_ns_;
            scale_ *= f > 2 ? 2 : f < 0.5 ? 0.5 : f;
        }
        ++run_pieces_;
        if (ns / 1e6 > run_max_ms_) run_max_ms_ = ns / 1e6;
        if (sleep_ms_ > 0) std::this_thread::sleep_for(std::chrono::milliseconds((long)sleep_ms_));
        pending_ns_ = 0;
        last_ = clock::now();
        return ns;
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
            CK(clEnqueueNDRangeKernel(q, k, dim, nullptr, g, local, 0, nullptr, nullptr));
            checkpoint(q, name);
            return;
        }
        clFinish(q);                                     // so each slice's timing is its own
        size_t off[3] = {0, 0, 0}, gs[3] = {g[0], dim > 1 ? g[1] : 1, dim > 2 ? g[2] : 1};
        for (size_t o = 0; o < total;) {
            size_t n = total - o < chunk ? total - o : chunk;
            off[d] = o; gs[d] = n;
            auto t0 = clock::now();
            CK(clEnqueueNDRangeKernel(q, k, dim, off, gs, local, 0, nullptr, nullptr));
            clFinish(q);
            double ns = std::chrono::duration<double, std::nano>(clock::now() - t0).count();
            ++run_pieces_;
            if (ns / 1e6 > run_max_ms_) run_max_ms_ = ns / 1e6;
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

    // Pipelined mode: the marker of the last piece handed over, waited for at the next checkpoint.
    void drop_marker() { if (prev_) { clReleaseEvent(prev_); prev_ = nullptr; } }

    long pieces() const { return pieces_; }

    // For engines that pace with their own scheme: record one piece they measured, so end() reports it.
    void note_piece(double ms) {
        if (!enabled_) return;
        ++run_pieces_;
        if (ms > run_max_ms_) run_max_ms_ = ms;
        if (ms > 300 && slow_logged_ < 200) {
            ++slow_logged_;
            std::fprintf(stderr, "GPU_PACER slow piece %.0f ms at +%.1f s\n", ms,
                         std::chrono::duration<double>(clock::now() - born_).count());
        }
    }

    // A stretch of paced work (one prompt read): begin() before it, end() after it has finished on
    // the GPU. end() prints one line: how many pieces, the longest (the objective number: the screen
    // waited at most about that long for the GPU), and the work's wall time.
    void begin() {
        if (!enabled_) return;
        reset_clock();
        run_pieces_ = 0; run_max_ms_ = 0; run_t0_ = clock::now();
    }
    void end(const char* what, cl_command_queue q = nullptr) {
        if (!enabled_) return;
        if (q) drain(q);
        if (q && (count_ > 0 || prev_)) {               // the last, partial piece
            clFinish(q);
            drop_marker();
            double ms = std::chrono::duration<double, std::milli>(clock::now() - last_).count();
            ++run_pieces_;
            if (ms > run_max_ms_) run_max_ms_ = ms;
            reset_clock();
        }
        if (run_pieces_ == 0) return;
        std::fprintf(stderr, "GPU_PACER %s: %ld pieces, longest %.0f ms, %.2f s\n", what, run_pieces_, run_max_ms_,
                     std::chrono::duration<double>(clock::now() - run_t0_).count());
        run_pieces_ = 0; run_max_ms_ = 0; run_t0_ = clock::now();   // the next report starts here
    }

private:
    using clock = std::chrono::steady_clock;
    GpuPacer() {
        const char* e = std::getenv("NNOPT_GPU_YIELD");
        enabled_ = e && e[0] && e[0] != '0';
        if (const char* b = std::getenv("NNOPT_GPU_YIELD_MS")) budget_ms_ = std::atof(b);
        if (budget_ms_ < 2) budget_ms_ = 2;
        if (const char* s = std::getenv("NNOPT_GPU_YIELD_SLEEP_MS")) sleep_ms_ = std::atoi(s);
        if (const char* p = std::getenv("NNOPT_GPU_YIELD_PIPE")) pipe_ = p[0] == '1';
        last_ = clock::now();
        if (enabled_) std::fprintf(stderr, "GPU_PACER on: %.0f ms pieces, %d ms gap%s (epoch %lld ms)\n", budget_ms_, sleep_ms_, pipe_ ? ", pipelined" : "",
            (long long)std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count());
    }
    bool enabled_ = false;
    bool pipe_ = false;
    cl_event prev_ = nullptr;
    double budget_ms_ = 50.0;
    int sleep_ms_ = 0;
    int per_piece_ = 8;
    int count_ = 0;
    long pieces_ = 0;
    long slices_ = 0;
    long run_pieces_ = 0;
    double run_max_ms_ = 0;
    clock::time_point run_t0_ = clock::now();
    std::unordered_map<std::string, double> rate_;
    double live_ms_ = 0;                  // begin_live: the time an update may take; 0 outside of one
    int live_count_ = 0, live_step_ = 1 << 30, live_pieces_ = 1, live_seen_ = 0;
    double live_sum_ = 0, live_best_ = 0;
    bool live_settled_ = false;
    double pending_ns_ = 0, scale_ = 1;   // run_timed: estimated work handed over since the last drain
    clock::time_point last_;
    const char* last_name_ = nullptr;
    clock::time_point born_ = clock::now();
    int slow_logged_ = 0;
};
