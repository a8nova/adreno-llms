#pragma once
// The GPU also draws the screen, and can only do that between two pieces of submitted work. Reading a
// long prompt in one go froze the app for seconds on a Razr (Adreno 620). So each operation is handed
// over in pieces of about 100 ms, split by prompt rows (the batch and the results stay the same), with at
// most one piece waiting behind the running one. Other GPUs keep whole operations, handed over every
// few layers: there the app did not freeze, and pieces made a long prompt half as slow again.
#include <CL/cl.h>
#include <algorithm>
#include <chrono>

#include "gpu_pacer.h"   // NNOPT_GPU_YIELD=1 (the app): shorter pieces + the longest one in engine.log
#include <cstring>

class PromptPieces {
public:
    struct Cost {                     // one per kind of operation
        int step = 16;                // rows are added in steps of this
        double ms = 0;                // measured GPU time per unit of work
    };

    void start() {                    // before each prompt: the last piece says nothing about this one
        if (prev_.event) clReleaseEvent(prev_.event);
        prev_ = {};
        queued_ms_ = 0;
    }

    // op(first, n) queues rows first..first+n-1 of an operation, work(first, n) is how much that is.
    template <class Work, class Op>
    bool run(cl_command_queue queue, Cost& cost, int rows, Work work, Op op) {
        if (rows <= 1 || !is_adreno(queue)) return op(0, rows);
        for (int r = 0; r < rows;) {
            int n = std::min(cost.step, rows - r);
            while (r + n < rows && cost.ms * work(r, n + cost.step) <= TARGET_MS && cost.ms > 0)
                n = std::min(n + cost.step, rows - r);
            if (!op(r, n)) return false;
            const bool alone = queued_ms_ == 0;
            queued_ms_ += cost.ms * work(r, n);
            if (cost.ms == 0 || queued_ms_ > TARGET_MS / 2) hand_over(queue, alone ? &cost : nullptr, work(r, n));
            r += n;
        }
        return true;
    }

    static bool is_adreno(cl_command_queue queue) {
        static const bool yes = [queue] {
            cl_device_id dev = nullptr;
            char vendor[128] = {0};
            clGetCommandQueueInfo(queue, CL_QUEUE_DEVICE, sizeof(dev), &dev, nullptr);
            if (dev) clGetDeviceInfo(dev, CL_DEVICE_VENDOR, sizeof(vendor) - 1, vendor, nullptr);
            return std::strstr(vendor, "QUALCOMM") || std::strstr(vendor, "Qualcomm");
        }();
        return yes;
    }

private:
    using clock = std::chrono::steady_clock;
    // In the app (NNOPT_GPU_YIELD=1) pieces of ~50 ms: with one waiting behind the running one, a frame of the
    // screen then waits ~100 ms at most instead of ~200 ms.
    const double TARGET_MS = GpuPacer::get().enabled() ? 50 : 100;
    struct Piece { cl_event event = nullptr; Cost* cost = nullptr; double work = 0; clock::time_point sent; };

    void hand_over(cl_command_queue queue, Cost* cost, double work) {
        queued_ms_ = 0;
        Piece p;
        if (clEnqueueMarkerWithWaitList(queue, 0, nullptr, &p.event) != CL_SUCCESS) p.event = nullptr;
        p.cost = cost; p.work = work; p.sent = clock::now();
        clFlush(queue);
        if (prev_.event) {
            clWaitForEvents(1, &prev_.event);
            clReleaseEvent(prev_.event);
            const auto now = clock::now();
            const double ms = std::chrono::duration<double, std::milli>(now - std::max(done_, prev_.sent)).count();
            // at most twice as much next time: a late wake-up here makes a piece look shorter than it was
            if (prev_.cost) prev_.cost->ms = std::max(ms / prev_.work, prev_.cost->ms / 2);
            GpuPacer::get().note_piece(ms);
            done_ = now;
        }
        prev_ = p;
    }

    Piece prev_;
    clock::time_point done_;
    double queued_ms_ = 0;
};

inline PromptPieces& prompt_pieces() { static PromptPieces p; return p; }
