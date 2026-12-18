// Pick the fastest of several equivalent decode paths by timing them on the
// phone, instead of guessing from the GPU name: the lane kernels that speed up a
// Mali-G57 made one model slower on a Mali-G52.
//
// The lane path also loses ground as the context grows (its attention uses few
// work-groups), so every path is timed at a short and at a long context. The
// answer is "path p up to position n, path 0 after that".
//
// The timing runs once per install (2 to 4 s on slow phones). The answer is
// stored next to the kernel binaries in kernel_cache/ and is redone when the GPU,
// its driver or the set of paths changes. Same file in smolvlm-256m-instruct and
// smollm2-135m-instruct.
//
//   NNOPT_DECODE_PATH=p    use path p, do not measure (p@n: only below position n)
//   NNOPT_DECODE_PATH=-1   measure now, ignore the stored answer
#pragma once

#include <CL/cl.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <sys/stat.h>
#include <vector>

#include "mali.h"

namespace decode_choice {

inline std::string key(cl_device_id dev, int n_paths) {
    char n[256] = {0}, v[256] = {0};
    clGetDeviceInfo(dev, CL_DEVICE_NAME, sizeof(n) - 1, n, nullptr);
    clGetDeviceInfo(dev, CL_DRIVER_VERSION, sizeof(v) - 1, v, nullptr);
    // Bump r2 when the timed kernels change.
    return std::string("r2|") + n + "|" + v + "|" + std::to_string(n_paths);
}

struct Choice {
    int path = 0;
    int until = 1 << 30;   // from this position on, path 0
    int at(int pos) const { return pos < until ? path : 0; }
};

// Path 0 is the existing one. step(path, pos) runs one greedy decode step at
// position pos and returns after the result was read back; false = unavailable.
// Another path is used only where it is at least 4 % faster than path 0.
template <class Step>
Choice pick(cl_device_id dev, int n_paths, Step&& step) {
    static const char* kFile = "kernel_cache/decode_path.txt";
    Choice c;
    const char* e = std::getenv("NNOPT_DECODE_PATH");
    if (e && *e && std::atoi(e) >= 0) {
        if (std::sscanf(e, "%d@%d", &c.path, &c.until) < 1 || c.path >= n_paths) c.path = 0;
        return c;
    }
    const std::string k = key(dev, n_paths);
    if (!e || !*e) {
        if (FILE* f = std::fopen(kFile, "r")) {
            char line[600] = {0};
            Choice s;
            const bool ok = std::fgets(line, sizeof(line), f) && std::fscanf(f, "%d %d", &s.path, &s.until) == 2;
            std::fclose(f);
            line[std::strcspn(line, "\n")] = 0;
            if (ok && k == line && s.path >= 0 && s.path < n_paths) {
                std::fprintf(stderr, "NNOPT_DECODE_PATH: %d below position %d (stored)\n", s.path, s.until);
                return s;
            }
        }
    }
    using clk = std::chrono::steady_clock;
    const int kRounds = 2, kSteps = 4, kNear = 24, kFar = 600;
    std::vector<double> ms[2];
    ms[0].assign((size_t)n_paths, 1e30);
    ms[1].assign((size_t)n_paths, 1e30);
    for (int i = 0; i < 3; ++i) step(0, 1 + i);   // bring the GPU clock up
    for (int r = 0; r < kRounds; ++r)             // interleaved: heat and clock drift hit every path alike
        for (int at = 0; at < 2; ++at)
            for (int p = 0; p < n_paths; ++p) {
                int pos = at ? kFar : kNear;
                if (!step(p, pos++)) continue;    // also the first-use compile
                const auto t0 = clk::now();
                bool ok = true;
                for (int i = 0; i < kSteps && ok; ++i) ok = step(p, pos++);
                const double t = std::chrono::duration<double, std::milli>(clk::now() - t0).count() / kSteps;
                if (ok && t < ms[at][(size_t)p]) ms[at][(size_t)p] = t;
            }
    double best = 0;
    for (int p = 1; p < n_paths; ++p) {
        // Time won per token, taken as linear in the position.
        const double near = 0.96 * ms[0][0] - ms[0][(size_t)p], far = 0.96 * ms[1][0] - ms[1][(size_t)p];
        if (ms[0][(size_t)p] > 1e29 || ms[1][(size_t)p] > 1e29 || near <= 0) continue;
        const double cross = far >= near ? 1e9 : kNear + (kFar - kNear) * near / (near - far);
        const double won = far > 0 ? near + far : near * (cross - kNear) / (kFar - kNear);
        if (won > best) {
            best = won;
            c.path = p;
            c.until = cross > 1e8 ? 1 << 30 : (int)cross;
        }
    }
    std::fprintf(stderr, "NNOPT_DECODE_PATH: %d below position %d, measured", c.path, c.until);
    for (int p = 0; p < n_paths; ++p)
        std::fprintf(stderr, "  path%d %.1f/%.1f ms", p, ms[0][(size_t)p], ms[1][(size_t)p]);
    std::fprintf(stderr, "\n");
    if (ms[0][0] < 1e29 && ms[1][0] < 1e29) {
        mkdir("kernel_cache", 0755);
        if (FILE* f = std::fopen(kFile, "w")) {
            std::fprintf(f, "%s\n%d %d\n", k.c_str(), c.path, c.until);
            std::fclose(f);
        }
    }
    return c;
}

}  // namespace decode_choice
