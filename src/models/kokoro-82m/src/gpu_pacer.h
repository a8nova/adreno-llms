// gpu_pacer.h — keep long GPU runs from freezing the phone's screen.
//
// The engine runs in its own process, but it shares the GPU with the app's UI.
// When thousands of kernels are enqueued back to back, the driver submits them
// as a few huge batches and the UI's frames wait behind them. On a Razr 2020
// (Adreno 620) Kokoro made the UI's RenderThread wait up to 0.64 s for one frame
// (Speak screen, scrolling) and ~1 s in chat with read-aloud; Play vitals show
// ANRs with Kokoro running (Dec 2026).
//
// Fix: every kernel goes through enqueue(). The pacer keeps a cost model (GPU ns
// per work-item, per kernel and shape) and ends a piece (flush + wait) before the
// queued work would exceed BUDGET ms, so the GPU work is handed over in pieces of
// about BUDGET ms and the UI's frames get in between. At most DEPTH pieces are in
// flight, so the GPU does not idle between them. A single kernel that would run
// longer than BUDGET is split along its last dimension (global work offset) when
// its source shows that is safe. Costs come from OpenCL profiling timestamps (the
// queue is created with CL_QUEUE_PROFILING_ENABLE), so time spent waiting behind
// other GPU users (a chat model, the UI) does not count; wall-clock costs did, and
// shrank Kokoro's pieces until a chat model running alongside starved it.
// Counting kernels instead (as openvoice-v2 does) let pieces reach 200+ ms here:
// Kokoro mixes 0.05 ms and 60 ms kernels.
//
// Only active when NNOPT_GPU_YIELD=1 (the Edgi app sets it; CLI runs and
// benchmarks are unchanged). Tunables:
//   NNOPT_GPU_YIELD_MS        target piece length, default 50 ms
//   NNOPT_GPU_YIELD_DEPTH     pieces in flight, default 2 (1 = wait for an idle GPU each piece)
//   NNOPT_GPU_YIELD_SLEEP_MS  extra idle gap after each piece, default 0 ms
//   NNOPT_GPU_YIELD_VERBOSE=1 print which kernels may be sliced
//   NNOPT_GPU_YIELD_TRACE_MS  debug: log kernels whose measured GPU time is over N ms
//
// Header-only, no shared code between engines: copied from openvoice-v2 and
// extended with a cost model and a source scan that decides which kernels may be sliced.
#pragma once
#include <CL/cl.h>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

class GpuPacer {
public:
    static GpuPacer& get() { static GpuPacer p; return p; }

    bool enabled() const { return enabled_; }

    // Remember a program's OpenCL C source (programs from the binary cache have no
    // CL_PROGRAM_SOURCE), so the slicing check can read each kernel's body.
    void register_program(cl_program p, const char* src) {
        if (!enabled_ || !p || !src) return;
        std::lock_guard<std::mutex> g(mu_);
        prog_src_[p] = src;
    }

    // Drop-in for clEnqueueNDRangeKernel(q, k, dim, gwo, g, local, 0, nullptr, nullptr).
    cl_int enqueue(cl_command_queue q, cl_kernel k, cl_uint dim, const size_t* gwo,
                   const size_t* g, const size_t* local) {
        if (!enabled_ || !g || dim < 1 || dim > 3)
            return clEnqueueNDRangeKernel(q, k, dim, gwo, g, local, 0, nullptr, nullptr);
        const Info& in = info(k);
        const cl_uint d = dim - 1;
        double other = 1;
        for (cl_uint i = 0; i < d; ++i) other *= (double)g[i];
        const double items = other * (double)g[d];
        double& rate = rate_[key_of(in.name, dim, g)];  // GPU ns per work-item, 0 = never measured
        const bool can_slice = !gwo && in.sliceable && (!local || g[d] % local[d] == 0);
        if (can_slice && (rate == 0 || rate * items * 1e-6 > budget_ms_))
            return run_sliced(q, k, dim, g, local, in.name.c_str(), rate);
        // Unknown cost: give it a piece of its own (no extra wait, just a piece boundary).
        add(q, rate > 0 ? rate * items * 1e-6 : budget_ms_);
        last_name_ = in.name.c_str();
        // Measure every unknown kernel and 1 in 16 known ones (tracks GPU clock changes).
        const bool measure = rate == 0 || trace_ || (++sample_ & 15) == 0;
        cl_event ev = nullptr;
        cl_int e = clEnqueueNDRangeKernel(q, k, dim, gwo, g, local, 0, nullptr, measure ? &ev : nullptr);
        if (ev) meas_.push_back({ev, &rate, items, in.name.c_str(), ++meas_seq_});
        if (rate == 0) { if (count_) drain(q); }        // end the unknown kernel's piece right away
        return e;
    }

    // For GPU work the pacer cannot see (CLBlast, raw enqueues): count it as a small piece.
    inline void checkpoint(cl_command_queue q, const char* name = nullptr) {
        if (!enabled_) return;
        add(q, budget_ms_ / 8);
        if (name) last_name_ = name;
    }

    // End the current piece: submit it, then wait until at most DEPTH-1 pieces are still queued.
    void drain(cl_command_queue q) {
        if (!enabled_) return;
        cl_event ev = nullptr;
        clEnqueueMarkerWithWaitList(q, 0, nullptr, &ev);
        clFlush(q);
        pend_.push_back({ev, count_, clock::now(), meas_seq_, acc_ms_});
        count_ = 0; acc_ms_ = 0;
        while ((int)pend_.size() >= depth_) complete_front();
        ++pieces_;
        if (sleep_ms_ > 0) std::this_thread::sleep_for(std::chrono::milliseconds(sleep_ms_));
    }

    // One kernel can itself run for longer than the budget (or seconds on a budget GPU), and
    // nothing can get onto the GPU until it ends. This enqueues the NDRange in slices along its
    // LAST dimension (global work offset), each about budget ms, each its own piece. Only for
    // kernels whose source passes sliceable(). Same results, same kernels.
    cl_int run_sliced(cl_command_queue q, cl_kernel k, cl_uint dim, const size_t* g, const size_t* local,
                      const char* name, double& rate) {
        const cl_uint d = dim - 1;
        const size_t total = g[d], unit = local ? local[d] : 1;
        size_t other = 1;
        for (cl_uint i = 0; i < d; ++i) other *= g[i];
        if (other == 0) other = 1;
        auto chunk_for = [&](double r) {
            // Unmeasured: run 1/16 first to learn the rate (a first launch must not be seconds long).
            size_t c = r > 0 ? (size_t)(budget_ms_ * 1e6 / (r * (double)other)) : (total + 15) / 16;
            c = (c / unit) * unit;
            return c < unit ? unit : c;
        };
        if (count_) drain(q);                            // work queued before this kernel = its own piece
        size_t off[3] = {0, 0, 0}, gs[3] = {g[0], dim > 1 ? g[1] : 1, dim > 2 ? g[2] : 1};
        cl_int e = CL_SUCCESS;
        last_name_ = name;
        for (size_t o = 0; o < total;) {
            const bool learn = rate == 0;
            size_t n = total - o < chunk_for(rate) ? total - o : chunk_for(rate);
            off[d] = o; gs[d] = n;
            cl_event ev = nullptr;
            e = clEnqueueNDRangeKernel(q, k, dim, off, gs, local, 0, nullptr, &ev);
            if (e != CL_SUCCESS) { if (ev) clReleaseEvent(ev); break; }
            if (ev) meas_.push_back({ev, &rate, (double)n * (double)other, name, ++meas_seq_});
            count_ = 1;
            drain(q);
            if (learn) { clFinish(q); collect(meas_seq_); }       // need its rate before sizing the next slice
            ++slices_;
            o += n;
        }
        return e;
    }

    // Call when the engine was idle (between requests): everything queued has finished.
    void reset_clock() {
        settle();
        count_ = 0; acc_ms_ = 0; prev_done_ = clock::now();
    }

    // One line per request for engine.log: how the pacing went since the last report.
    void report(const char* tag) {
        if (!enabled_) return;
        settle();
        std::fprintf(stderr, "GPU_PACER %s: %ld pieces, %ld slices, longest piece %.0f ms wall (%s), longest kernel %.0f ms (%s)\n",
                     tag ? tag : "", pieces_, slices_, max_piece_ms_, max_name_.c_str(), max_kernel_ms_, max_kernel_.c_str());
        max_piece_ms_ = 0; max_name_.clear(); max_kernel_ms_ = 0; max_kernel_.clear();
        save_rates();
    }

private:
    using clock = std::chrono::steady_clock;
    struct Info { std::string name; bool sliceable = false; };
    struct Pend { cl_event ev; int kernels; clock::time_point sub; unsigned long long meas_upto; double pred; };
    struct Meas { cl_event ev; double* rate; double items; const char* name; unsigned long long seq; };

    // Queue `ms` of predicted GPU work; if it would push the current piece past the budget,
    // first end the piece. A kernel on its own longer than the budget still runs whole.
    void add(cl_command_queue q, double ms) {
        if (count_ && acc_ms_ + ms > budget_ms_) drain(q);
        acc_ms_ += ms; ++count_;
    }

    void complete_front() {
        Pend p = pend_.front();
        pend_.pop_front();
        if (p.ev) { clWaitForEvents(1, &p.ev); clReleaseEvent(p.ev); }
        auto now = clock::now();
        auto start = p.sub > prev_done_ ? p.sub : prev_done_;
        // Wall time from submit (or the previous piece's end) to done: includes time behind other
        // GPU users, so it is an upper bound on this piece's own GPU time. Log only.
        double ms = std::chrono::duration<double, std::milli>(now - start).count();
        if (ms > max_piece_ms_) { max_piece_ms_ = ms; max_name_ = last_name_ ? last_name_ : "?"; }
        if (trace_ && ms > 2 * budget_ms_)
            std::fprintf(stderr, "GPU_PACER long piece %.0f ms wall: %d kernels, predicted %.1f ms\n", ms, p.kernels, p.pred);
        prev_done_ = now;
        collect(p.meas_upto);                             // everything measured before this piece is done
    }

    // The request is over (its output was read back, so the GPU is done): release the last
    // pieces' markers without timing them (their wall time would include idle time).
    void settle() {
        for (auto& p : pend_) if (p.ev) { clWaitForEvents(1, &p.ev); clReleaseEvent(p.ev); }
        pend_.clear();
        collect(meas_seq_);
    }

    // Read the GPU timestamps of measured kernels up to `upto` (all known finished) into the cost
    // table. (No clGetEventInfo: the app's libOpenCL shim does not export it.)
    void collect(unsigned long long upto) {
        while (!meas_.empty() && meas_.front().seq <= upto) {
            Meas& m = meas_.front();
            cl_ulong t0 = 0, t1 = 0;
            if (clGetEventProfilingInfo(m.ev, CL_PROFILING_COMMAND_START, sizeof(t0), &t0, nullptr) == CL_SUCCESS &&
                clGetEventProfilingInfo(m.ev, CL_PROFILING_COMMAND_END, sizeof(t1), &t1, nullptr) == CL_SUCCESS &&
                t1 > t0 && m.items > 0) {
                double ms = (double)(t1 - t0) / 1e6;
                double r = (double)(t1 - t0) / m.items;
                *m.rate = *m.rate > 0 ? 0.7 * *m.rate + 0.3 * r : r;
                dirty_ = true;
                if (ms > max_kernel_ms_) { max_kernel_ms_ = ms; max_kernel_ = m.name ? m.name : "?"; }
                if (ms > 300 && slow_logged_ < 200) {
                    ++slow_logged_;
                    std::fprintf(stderr, "GPU_PACER slow kernel %.0f ms at +%.1f s (%s)\n", ms,
                                 std::chrono::duration<double>(clock::now() - born_).count(), m.name ? m.name : "?");
                }
                if (trace_ && ms > trace_ms_)
                    std::fprintf(stderr, "GPU_PACER kernel %s %.1f ms (%.0f items)\n", m.name ? m.name : "?", ms, m.items);
            } else if (*m.rate == 0 && m.items > 0) {
                // No usable timestamps (driver without profiling data): count the kernel as 1/8
                // of a piece, i.e. fall back to openvoice-v2's 8-kernels-per-piece pacing.
                *m.rate = budget_ms_ * 1e6 / 8 / m.items;
                if (!noprof_logged_) { noprof_logged_ = true; std::fprintf(stderr, "GPU_PACER no GPU timestamps: counting kernels\n"); }
            }
            clReleaseEvent(m.ev);
            meas_.pop_front();
        }
    }

    // Cost key: kernel + every dim but the last (cost scales with the last dim, which is the
    // sequence length that changes from chunk to chunk).
    static std::string key_of(const std::string& name, cl_uint dim, const size_t* g) {
        std::string key = name;
        for (cl_uint i = 0; i + 1 < dim; ++i) key += "_" + std::to_string(g[i]);
        return key;
    }

    // The cost table is kept across launches in NNOPT_CACHE_DIR (the app sets it), so a fresh
    // process does not have to learn ~300 kernel costs again, each costing a piece boundary.
    std::string rates_path() const {
        const char* dir = std::getenv("NNOPT_CACHE_DIR");
        return dir && dir[0] ? std::string(dir) + "/kokoro_gpu_pacer_v2.txt" : std::string();
    }
    void load_rates() {
        std::string p = rates_path();
        if (p.empty()) return;
        FILE* f = std::fopen(p.c_str(), "r");
        if (!f) return;
        char key[256]; double r = 0; int n = 0;
        while (std::fscanf(f, "%255s %lf", key, &r) == 2)
            if (r > 0 && r < 1e9) { rate_[key] = r; ++n; }
        std::fclose(f);
        std::fprintf(stderr, "GPU_PACER loaded %d kernel costs\n", n);
    }
    void save_rates() {
        if (!dirty_) return;
        std::string p = rates_path();
        if (p.empty()) return;
        std::string tmp = p + ".tmp";
        FILE* f = std::fopen(tmp.c_str(), "w");
        if (!f) return;
        for (auto& kv : rate_) if (kv.second > 0) std::fprintf(f, "%s %.6g\n", kv.first.c_str(), kv.second);
        if (std::fclose(f) == 0) std::rename(tmp.c_str(), p.c_str());
        dirty_ = false;
    }

    const Info& info(cl_kernel k) {
        std::lock_guard<std::mutex> g(mu_);
        auto it = kinfo_.find(k);
        if (it != kinfo_.end()) return it->second;
        Info in;
        char nm[128] = {0};
        clGetKernelInfo(k, CL_KERNEL_FUNCTION_NAME, sizeof(nm) - 1, nm, nullptr);
        in.name = nm;
        cl_program p = nullptr;
        clGetKernelInfo(k, CL_KERNEL_PROGRAM, sizeof(p), &p, nullptr);
        auto ps = prog_src_.find(p);
        if (ps != prog_src_.end() && nm[0]) in.sliceable = sliceable(ps->second, nm);
        const char* v = std::getenv("NNOPT_GPU_YIELD_VERBOSE");
        if (v && v[0] == '1')
            std::fprintf(stderr, "GPU_PACER kernel %s sliceable=%d%s\n", nm, (int)in.sliceable,
                         ps == prog_src_.end() ? " (no source)" : "");
        return kinfo_.emplace(k, in).first->second;
    }

public:
    // A kernel may be sliced with a global work offset only if every position it computes comes
    // from get_global_id (which the offset shifts). get_group_id / get_local_id / get_global_size /
    // get_num_groups do not shift or change with the slice, so a kernel (or any helper function
    // or macro it uses) that reads them is never sliced. Unknown kernels are never sliced.
    static bool sliceable(const std::string& raw, const char* kname) {
        static const char* bad_tok[] = {"get_group_id", "get_local_id", "get_global_size", "get_num_groups",
                                        "get_global_offset", "get_enqueued_local_size", "get_global_linear_id",
                                        "get_local_linear_id", "get_sub_group", "sub_group_", "work_group_",
                                        "atomic_", "atom_"};
        std::string s = strip_comments(raw);
        // Split into top-level functions and macros: (name, body text).
        std::vector<std::pair<std::string, std::string>> fns;
        size_t i = 0, n = s.size(), sig = 0;
        bool bol = true;
        while (i < n) {
            char c = s[i];
            if (bol && c == '#') {                       // preprocessor line (with continuations)
                size_t e = i;
                while (e < n && !(s[e] == '\n' && s[e - 1] != '\\')) ++e;
                std::string line = s.substr(i, e - i);
                size_t dp = line.find("define");
                if (dp != std::string::npos) {
                    size_t a = dp + 6;
                    while (a < line.size() && std::isspace((unsigned char)line[a])) ++a;
                    size_t b = a;
                    while (b < line.size() && (std::isalnum((unsigned char)line[b]) || line[b] == '_')) ++b;
                    if (b > a) fns.push_back({line.substr(a, b - a), line.substr(b)});
                }
                i = e; sig = i; continue;
            }
            if (c == '\n') { bol = true; ++i; continue; }
            if (!std::isspace((unsigned char)c)) bol = false;
            if (c == ';' || c == '}') { sig = i + 1; ++i; continue; }
            if (c == '{') {
                size_t depth = 0, e = i;
                for (; e < n; ++e) {
                    if (s[e] == '{') ++depth;
                    else if (s[e] == '}' && --depth == 0) break;
                }
                // Name = identifier before the '(' that matches the LAST ')' of the header
                // (skips __attribute__((...)) in front of the return type).
                std::string head = s.substr(sig, i - sig), name;
                size_t rp = head.rfind(')');
                if (rp != std::string::npos) {
                    int dd = 0; size_t lp = rp + 1;
                    for (size_t j = rp + 1; j-- > 0;) {
                        if (head[j] == ')') ++dd;
                        else if (head[j] == '(' && --dd == 0) { lp = j; break; }
                    }
                    if (lp <= rp) {
                        size_t b = lp;
                        while (b > 0 && std::isspace((unsigned char)head[b - 1])) --b;
                        size_t a = b;
                        while (a > 0 && (std::isalnum((unsigned char)head[a - 1]) || head[a - 1] == '_')) --a;
                        name = head.substr(a, b - a);
                    }
                }
                if (!name.empty()) fns.push_back({name, s.substr(i, e - i + 1)});
                i = e < n ? e + 1 : n; sig = i; continue;
            }
            ++i;
        }
        // Fixed point: a function/macro is bad if its body has a bad token or names a bad one.
        std::set<std::string> bad;
        for (bool changed = true; changed;) {
            changed = false;
            for (auto& f : fns) {
                if (bad.count(f.first)) continue;
                bool b = false;
                for (const char* t : bad_tok) if (f.second.find(t) != std::string::npos) { b = true; break; }
                for (auto it = bad.begin(); !b && it != bad.end(); ++it) b = has_word(f.second, *it);
                if (b) { bad.insert(f.first); changed = true; }
            }
        }
        int found = 0;
        for (auto& f : fns) {
            if (f.first != kname) continue;
            ++found;
            if (bad.count(f.first)) return false;
            if (f.second.find("get_global_id") == std::string::npos) return false;  // not position-indexed
        }
        return found > 0;                                // e.g. defined through a macro: don't guess
    }

private:
    static bool has_word(const std::string& s, const std::string& w) {
        for (size_t p = s.find(w); p != std::string::npos; p = s.find(w, p + 1)) {
            bool l = p == 0 || !(std::isalnum((unsigned char)s[p - 1]) || s[p - 1] == '_');
            size_t q = p + w.size();
            bool r = q >= s.size() || !(std::isalnum((unsigned char)s[q]) || s[q] == '_');
            if (l && r) return true;
        }
        return false;
    }
    static std::string strip_comments(const std::string& s) {
        std::string o; o.reserve(s.size());
        for (size_t i = 0; i < s.size();) {
            if (s.compare(i, 2, "//") == 0) { while (i < s.size() && s[i] != '\n') ++i; }
            else if (s.compare(i, 2, "/*") == 0) {
                size_t e = s.find("*/", i + 2);
                size_t end = e == std::string::npos ? s.size() : e + 2;
                for (size_t j = i; j < end; ++j) if (s[j] == '\n') o += '\n';
                i = end;
            } else o += s[i++];
        }
        return o;
    }

    GpuPacer() {
        const char* e = std::getenv("NNOPT_GPU_YIELD");
        enabled_ = e && e[0] && e[0] != '0';
        if (const char* b = std::getenv("NNOPT_GPU_YIELD_MS")) budget_ms_ = std::atof(b);
        if (budget_ms_ < 2) budget_ms_ = 2;
        if (const char* s = std::getenv("NNOPT_GPU_YIELD_SLEEP_MS")) sleep_ms_ = std::atoi(s);
        if (const char* t = std::getenv("NNOPT_GPU_YIELD_TRACE_MS")) { trace_ = true; trace_ms_ = std::atof(t); }
        if (const char* d = std::getenv("NNOPT_GPU_YIELD_DEPTH")) depth_ = std::atoi(d);
        if (depth_ < 1) depth_ = 1;
        if (!enabled_) return;
        std::fprintf(stderr, "GPU_PACER on: %.0f ms pieces, depth %d, %d ms gap (epoch %lld ms)\n", budget_ms_, depth_, sleep_ms_,
            (long long)std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count());
        load_rates();
    }
    bool enabled_ = false;
    double budget_ms_ = 50.0;
    int depth_ = 2;               // pieces allowed in flight (1 = wait for an idle GPU each piece)
    int sleep_ms_ = 0;
    bool trace_ = false;          // NNOPT_GPU_YIELD_TRACE_MS=<ms>: measure every kernel, log those over N ms
    double trace_ms_ = 0;
    int count_ = 0;               // kernels in the current piece
    double acc_ms_ = 0;           // their predicted GPU time
    unsigned sample_ = 0;
    long pieces_ = 0;
    long slices_ = 0;
    bool dirty_ = false;          // cost table changed since the last save
    double max_piece_ms_ = 0, max_kernel_ms_ = 0;
    std::string max_name_, max_kernel_;
    std::mutex mu_;
    std::unordered_map<cl_program, std::string> prog_src_;
    std::unordered_map<cl_kernel, Info> kinfo_;
    std::unordered_map<std::string, double> rate_;   // node-based: Meas keeps pointers into it
    std::deque<Pend> pend_;
    std::deque<Meas> meas_;
    unsigned long long meas_seq_ = 0;
    clock::time_point prev_done_ = clock::now();
    const char* last_name_ = nullptr;
    clock::time_point born_ = clock::now();
    int slow_logged_ = 0;
    bool noprof_logged_ = false;
};
