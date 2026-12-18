#include "q1_mali.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <vector>

#include "q1.h"

#ifndef Q1_MALI_BUILD
#define Q1_MALI_BUILD(q, src, opts) OpenCLContext::build_cached_program_from_queue((q), (src), (opts))
#endif

static std::string dev_str(cl_device_id d, cl_device_info what) {
    size_t n = 0;
    if (clGetDeviceInfo(d, what, 0, nullptr, &n) != CL_SUCCESS || !n) return "";
    std::vector<char> b(n + 1, 0);
    clGetDeviceInfo(d, what, n, b.data(), nullptr);
    return b.data();
}

bool Q1Mali::init(cl_context ctx, cl_device_id dev, cl_command_queue q, const std::string& kernel_dir,
                  bool fp16_storage, int max_k, int max_m) {
    ctx_ = ctx; dev_ = dev; q_ = q; fp16_ = fp16_storage; max_k_ = max_k; max_m_ = max_m;
    gpu_ = dev_str(dev, CL_DEVICE_NAME);
    const std::string ext = dev_str(dev, CL_DEVICE_EXTENSIONS);
    bool want = gpu_.find("Mali") != std::string::npos;
    const char* e = getenv("BONSAI_MALI");
    if (e && e[0] == '0') want = false;
    if (e && e[0] == '1') want = true;
    if (!want) return false;
    if (const char* c = getenv("BONSAI_MALI_CFG")) forced_geom_ = sscanf(c, "%d,%d,%d", &forced_.rpl, &forced_.wg, &forced_.wpt) == 3;
    if (const char* c = getenv("BONSAI_MALI_CHECK")) check_ = c[0] != '0';
    pop_ = ext.find("cl_arm_integer_dot_product_accumulate_int8") == std::string::npos;
    if (const char* c = getenv("BONSAI_MALI_POP")) pop_ = c[0] == '1';
    if (pop_) ab_ = 12;
    size_t wg = 0;
    clGetDeviceInfo(dev, CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof(wg), &wg, nullptr);
    big_ = wg >= 1024;   // the larger Valhall cores; Mali-G57 reports 512, Mali-G52 384
    if (const char* a = getenv("BONSAI_MALI_AB")) ab_ = pop_ ? std::min(16, std::max(8, atoi(a))) : atoi(a) == 8 ? 8 : 16;

    std::ifstream f(kernel_dir + "/q1_gemv_mali.cl", std::ios::binary);
    std::stringstream ss; ss << f.rdbuf(); src_ = ss.str();
    if (!f || src_.empty()) { fprintf(stderr, "[q1mali] q1_gemv_mali.cl missing: old kernels\n"); return false; }

    cl_int err = CL_SUCCESS, err2 = CL_SUCCESS;
    const size_t K = (size_t)max_k_, M = (size_t)max_m_;
    xq_ = clCreateBuffer(ctx_, CL_MEM_READ_WRITE, K * 2 * M, nullptr, &err);
    xs_ = clCreateBuffer(ctx_, CL_MEM_READ_WRITE, K / 128 * 8 * M, nullptr, &err2);
    if (err != CL_SUCCESS || err2 != CL_SUCCESS) { fprintf(stderr, "[q1mali] scratch alloc failed: old kernels\n"); return false; }
    on_ = true;
    if (pop_) fprintf(stderr, "[q1mali] %s: bit-plane kernels, %d-bit activations\n", gpu_.c_str(), ab_);
    else      fprintf(stderr, "[q1mali] %s: integer dot product kernels, %d-bit activations\n", gpu_.c_str(), ab_);
    return true;
}

// {rows per lane, work-group size, words (or bit planes) per inner turn}. Measured with
// bench/bench_q1_gemv, all layers of a token queued back to back. More rows per lane share the
// activation loads but need more registers and leave fewer lanes in flight.
Q1Mali::Geom Q1Mali::geom(int N, int K, int M) const {
    if (forced_geom_) return forced_;
    if (pop_) return N <= 4096 && K <= 2048 ? Geom{2, 64, 11} : Geom{4, 64, 1};          // Mali-G52 MC2
    if (big_) return M >= 4 ? Geom{1, 64, 1} : M > 1 ? Geom{1, 64, 2} : Geom{1, 64, 4};   // Mali-G715
    if (M >= 4) return {3, 64, 1};                                                        // Mali-G57 MC2, MC1
    return N >= 2560 ? Geom{4, 64, 1} : Geom{2, 64, 4};
}

cl_kernel Q1Mali::kernel(const char* name, int mb, const Geom& g, bool quant) {
    char o[200];
    snprintf(o, sizeof(o), "-DPOP=%d -DAB=%d -DMB=%d -DRPL=%d -DWG=%d -DWPT=%d%s -cl-fast-relaxed-math", pop_ ? 1 : 0, ab_, mb,
             quant ? 1 : g.rpl, quant ? 64 : g.wg, quant ? 1 : g.wpt, fp16_ ? " -DUSE_FP16=1" : "");
    const std::string key = std::string(name) + o;
    auto it = kernels_.find(key);
    if (it != kernels_.end()) return it->second;
    cl_kernel k = nullptr;
    if (cl_program p = Q1_MALI_BUILD(q_, src_, o)) {
        cl_int err = CL_SUCCESS;
        k = clCreateKernel(p, name, &err);
        if (err != CL_SUCCESS) k = nullptr;
        clReleaseProgram(p);
    }
    if (k && !quant) {
        size_t wg = 0;
        clGetKernelWorkGroupInfo(k, dev_, CL_KERNEL_WORK_GROUP_SIZE, sizeof(wg), &wg, nullptr);
        if (wg < (size_t)g.wg) { clReleaseKernel(k); k = nullptr; }
    }
    return kernels_[key] = k;
}

#define Q1M_ARG(k, i, v) ok = ok && clSetKernelArg((k), (i), sizeof(v), &(v)) == CL_SUCCESS

bool Q1Mali::quantize(int mb, int m_off) {
    if (quantized_ >> m_off & 1u) return true;
    cl_kernel k = kernel(pop_ ? "q1m_planes" : "q1m_quant", mb, {}, true);
    if (!k || !x_) return false;
    bool ok = true;
    cl_uint a = 0;
    Q1M_ARG(k, a, x_); ++a;
    Q1M_ARG(k, a, xq_); ++a;
    Q1M_ARG(k, a, xs_); ++a;
    Q1M_ARG(k, a, k_); ++a;
    Q1M_ARG(k, a, m_off);
    size_t g[2] = {(size_t)k_ / 4, (size_t)mb}, l[2] = {32, 1};   // 32 lanes per unit
    ok = ok && clEnqueueNDRangeKernel(q_, k, 2, nullptr, g, l, 0, nullptr, on_launch ? on_launch(k) : nullptr) == CL_SUCCESS;
    if (ok) quantized_ |= 1u << m_off;
    return ok;
}

bool Q1Mali::launch_one(cl_mem bits, cl_mem scales, cl_mem out, int N, int K, int Ntot, int row_off, int out_off, int mb, int m_off) {
    const Geom g = geom(N, K, mb);
    if (N < g.rpl * g.wg) return false;
    cl_kernel k = kernel(pop_ ? "q1m_gemv_pop" : "q1m_gemv", mb, g, false);
    if (!k || !quantize(mb, m_off)) return false;
    bool ok = true;
    cl_uint a = 0;
    Q1M_ARG(k, a, bits); ++a;
    Q1M_ARG(k, a, scales); ++a;
    Q1M_ARG(k, a, xq_); ++a;
    Q1M_ARG(k, a, xs_); ++a;
    Q1M_ARG(k, a, out); ++a;
    for (int v : {N, K, Ntot, row_off, out_off, m_off}) { Q1M_ARG(k, a, v); ++a; }
    const size_t T = (size_t)g.rpl * g.wg, lws = (size_t)g.wg, gws = ((size_t)N + T - 1) / T * lws;
    return ok && clEnqueueNDRangeKernel(q_, k, 1, nullptr, &gws, &lws, 0, nullptr, on_launch ? on_launch(k) : nullptr) == CL_SUCCESS;
}

// M tokens as launches of 4, 2 and 1: 8 spill registers. 2 at a time lost to 1 on Mali-G57 MC2
// (49 ms against 42 ms of GPU time per token) and won on Mali-G715. The bit-plane kernels have no batched form.
bool Q1Mali::launch(cl_mem bits, cl_mem scales, cl_mem out, int N, int K, int Ntot, int row_off, int out_off, int M) {
    for (int m = 0; m < M;) {
        const int mb = pop_ ? 1 : M - m >= 4 ? 4 : big_ && M - m >= 2 ? 2 : 1;
        if (!launch_one(bits, scales, out, N, K, Ntot, row_off, out_off, mb, m)) return false;
        m += mb;
    }
    return true;
}

bool Q1Mali::gemv(cl_mem bits, cl_mem scales, cl_mem out, int N, int K, int Ntot, int row_off, int out_off, int M, const Legacy& legacy) {
    if (!on_ || K % 128 != 0 || K > max_k_ || M < 1 || M > max_m_ || M > 32 || K != k_ || M != m_) return false;
    const auto key = std::make_tuple(N, K, M);
    const auto it = state_.find(key);
    if (it != state_.end() && it->second == 0) return false;
    if (it != state_.end() || !check_) {
        if (launch(bits, scales, out, N, K, Ntot, row_off, out_off, M)) return true;
        state_[key] = 0;
        fprintf(stderr, "[q1mali] N=%d K=%d M=%d launch failed: old kernel from now on\n", N, K, M);
        return false;
    }

    // First use of this shape: run the old kernel on the same input and compare.
    auto off = [&](const char* why, double e) {
        state_[key] = 0;
        fprintf(stderr, "[q1mali] N=%d K=%d M=%d OFF (%s, rel-rms %.3g): old kernel from now on\n", N, K, M, why, e);
        return false;
    };
    const size_t es = fp16_ ? 2 : 4, cnt = (size_t)N * M;
    cl_int err = CL_SUCCESS;
    cl_mem ref = clCreateBuffer(ctx_, CL_MEM_READ_WRITE, cnt * es, nullptr, &err);
    if (err != CL_SUCCESS) return off("scratch alloc", 0);
    std::vector<uint8_t> a(cnt * es), b(cnt * es);
    const bool got = launch(bits, scales, out, N, K, Ntot, row_off, out_off, M) && clFinish(q_) == CL_SUCCESS &&
                     clEnqueueReadBuffer(q_, out, CL_TRUE, (size_t)out_off * es, cnt * es, b.data(), 0, nullptr, nullptr) == CL_SUCCESS;
    const bool have_ref = got && legacy && legacy(ref) && clFinish(q_) == CL_SUCCESS &&
                          clEnqueueReadBuffer(q_, ref, CL_TRUE, 0, cnt * es, a.data(), 0, nullptr, nullptr) == CL_SUCCESS;
    clReleaseMemObject(ref);
    if (!got) return off("launch failed", 0);
    if (!have_ref) return off("no reference", 0);
    double se = 0, sr = 0;
    for (size_t i = 0; i < cnt; ++i) {
        double r, v;
        if (fp16_) { uint16_t h; memcpy(&h, &a[i * 2], 2); r = half_to_float(h); memcpy(&h, &b[i * 2], 2); v = half_to_float(h); }
        else { float t; memcpy(&t, &a[i * 4], 4); r = t; memcpy(&t, &b[i * 4], 4); v = t; }
        se += (v - r) * (v - r); sr += r * r;
    }
    // Built with -ffast-math: compare in a form that is also false for NaN / inf inputs.
    const double e = sr > 0 ? std::sqrt(se / sr) : se;
    uint64_t eb; memcpy(&eb, &e, 8);
    const bool finite = ((eb >> 52) & 0x7FF) != 0x7FF;
    if (!finite || e > (ab_ < 12 ? 5e-2 : 5e-3)) return off("mismatch", finite ? e : -1);
    state_[key] = 1;
    const Geom g = geom(N, K, pop_ ? 1 : M >= 4 ? 4 : big_ ? std::min(M, 2) : 1);
    fprintf(stderr, "[q1mali] N=%d K=%d M=%d checked against the old kernel: rel-rms %.2e (rows/lane %d, wg %d, words/turn %d)\n",
            N, K, M, e, g.rpl, g.wg, g.wpt);
    return true;
}
