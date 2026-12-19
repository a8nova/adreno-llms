// Batched quantized matmul for prefill. See gemm_q4.h and kernels/gemm_q4.cl.
#include "gemm_q4.h"

#include "debug_utils.h"
#include "kernel_profiler.h"
#include "selfcheck.h"
#include "utils.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

enum class QKind { Q4, I8 };
struct QW { QKind kind; cl_mem W; cl_mem S; int N; int K; };

std::unordered_map<cl_mem, QW> g_w;

// 0 = not tried, 1 = ready, -1 = unavailable (build or validation failed / disabled).
int        g_state = 0;
cl_program g_prog  = nullptr;
cl_kernel  g_kq4   = nullptr;   // register-tile q4 kernel (gemm_q4_t)
cl_kernel  g_kq4l  = nullptr;   // local-memory tiled q4 kernel (gemm_q4_lds)
cl_kernel  g_ki8   = nullptr;
bool       g_use_lds = false;
int        g_kt = 1, g_lv = 0;
int        g_tm = 8, g_tn = 4, g_order = 0;           // register variant
int        g_bm = 32, g_bn = 64, g_rm = 4, g_rn = 8;  // tiled variant
size_t     g_lws = 64;

struct Geom { bool lds; int tm, tn, lws, order; int bm, bn, rm, rn; int kt, lv; };

// Default per GPU family, chosen from on-device measurements (see the prefill REPORT).
// NNOPT_QGEMM overrides:  r<TM>x<TN>[x<LWS>]  register tile,  l<BM>x<BN>x<RM>x<RN>  local tiles,
// 0/off disables the batched path (per-token prefill).
Geom default_geom(cl_device_id dev) {
  char name[256] = {0}, vend[256] = {0};
  clGetDeviceInfo(dev, CL_DEVICE_NAME, sizeof(name) - 1, name, nullptr);
  clGetDeviceInfo(dev, CL_DEVICE_VENDOR, sizeof(vend) - 1, vend, nullptr);
  std::string s = std::string(name) + " " + vend;
  for (auto& ch : s) ch = (char)std::tolower((unsigned char)ch);
  Geom g{false, 8, 4, 64, 0, 32, 64, 4, 4, 1, 0};
  // Mali: local-memory tiles 32x64, 4x4 per item (128 items, 12 KB). Galaxy A16 (G57 MC2),
  // 120-token prompt, warm: register 8x4 8.8 s, tiled 32x64x4x4 1.88 s (64x64 1.83, 32x64x4x8 2.26). build() falls back to the register tile if the device lacks the local
  // memory or work-group size.
  if (s.find("mali") != std::string::npos) { g.lds = true; return g; }
  // Adreno: register tiles. Razr (Adreno 620): register 8x4 2.5 s, every tiled shape 80+ s.
  return g;
}

bool build(cl_command_queue queue) {
  cl_device_id dev = nullptr;
  if (clGetCommandQueueInfo(queue, CL_QUEUE_DEVICE, sizeof(dev), &dev, nullptr) != CL_SUCCESS) return false;
  Geom g = default_geom(dev);
  if (const char* e = std::getenv("NNOPT_QGEMM"); e && (e[0] == 'r' || e[0] == 'l')) {
    int a = 0, b = 0, c = 0, d = 0;
    const int n = std::sscanf(e + 1, "%dx%dx%dx%d", &a, &b, &c, &d);
    if (e[0] == 'r' && n >= 2 && a > 0 && a <= 32 && b > 0 && b <= 16) {
      g.lds = false; g.tm = a; g.tn = b;
      if (n >= 3 && c > 0 && c <= 1024) g.lws = c;
      if (n >= 4) g.order = d ? 1 : 0;
    } else if (e[0] == 'l' && n == 4 && a > 0 && b > 0 && c > 0 && d > 0 && a % c == 0 && b % d == 0) {
      g.lds = true; g.bm = a; g.bn = b; g.rm = c; g.rn = d;
    }
  }
  // NNOPT_QGEMM_KT=<blocks per stage>, NNOPT_QGEMM_LV=0|1 (vector local reads): tiled-kernel knobs.
  if (const char* e = std::getenv("NNOPT_QGEMM_KT")) { const int v = std::atoi(e); if (v >= 1 && v <= 4) g.kt = v; }
  if (const char* e = std::getenv("NNOPT_QGEMM_LV")) g.lv = (e[0] == '1') ? 1 : 0;
  g_kt = g.kt; g_lv = g.lv;
  g_tm = g.tm; g_tn = g.tn; g_order = g.order; g_bm = g.bm; g_bn = g.bn; g_rm = g.rm; g_rn = g.rn;

  // The tiled kernel needs (32*BM + 32*BN floats) of local memory and BM*BN/(RM*RN)
  // work-items per group; drop to the register variant where the device cannot provide that.
  cl_ulong lmem = 0;
  size_t   maxwg = 0;
  clGetDeviceInfo(dev, CL_DEVICE_LOCAL_MEM_SIZE, sizeof(lmem), &lmem, nullptr);
  clGetDeviceInfo(dev, CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof(maxwg), &maxwg, nullptr);
  const size_t lds_bytes = ((size_t)32 * g_bm * 4 + (size_t)32 * g_bn * 4) * (size_t)g_kt;
  const size_t lds_nt = (size_t)(g_bm / g_rm) * (size_t)(g_bn / g_rn);
  bool want_lds = g.lds && lmem >= lds_bytes + 256 && maxwg >= lds_nt;

  std::ifstream f("kernels/gemm_q4.cl", std::ios::binary);
  if (!f.is_open()) { std::fprintf(stderr, "NNOPT_QGEMM: kernels/gemm_q4.cl missing\n"); return false; }
  std::string src((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  char opts[256];
  std::snprintf(opts, sizeof(opts), "-DTM=%d -DTN=%d -DORDER=%d -DKT=%d -DLV=%d -DBM=%d -DBN=%d -DRM=%d -DRN=%d%s",
                g_tm, g_tn, g_order, g_kt, g_lv, g_bm, g_bn, g_rm, g_rn, want_lds ? " -DWANT_LDS=1" : "");
  g_prog = OpenCLContext::build_cached_program_from_queue(queue, src, opts, /*from_binary=*/true);
  if (!g_prog) { std::fprintf(stderr, "NNOPT_QGEMM: build failed (%s)\n", opts); return false; }
  // Create only the kernels this model and device will run: Mali drivers do the real compilation in
  // clCreateKernel, on every start (650 ms for the unused gemm_q4_t on a Galaxy A16 4G).
  auto make = [&](const char* name) {
    cl_int err = CL_SUCCESS;
    cl_kernel k = clCreateKernel(g_prog, name, &err);
    return err == CL_SUCCESS ? k : nullptr;
  };
  bool has_q4 = false, has_i8 = false;
  for (const auto& kv : g_w) (kv.second.kind == QKind::Q4 ? has_q4 : has_i8) = true;
  if (has_q4 && want_lds) {
    g_kq4l = make("gemm_q4_lds");
    size_t kwg = 0;
    if (!g_kq4l || clGetKernelWorkGroupInfo(g_kq4l, dev, CL_KERNEL_WORK_GROUP_SIZE, sizeof(kwg), &kwg, nullptr) != CL_SUCCESS || kwg < lds_nt)
      want_lds = false;
  }
  if (has_q4 && !want_lds) g_kq4 = make("gemm_q4_t");
  if (has_i8) g_ki8 = make("gemm_i8_t");
  g_use_lds = has_q4 && want_lds;
  if (!g_kq4 && !g_kq4l && !g_ki8) return false;

  // Register variant work-group size: what the device allows for this kernel.
  size_t kwg = 0;
  cl_kernel probe = g_kq4 ? g_kq4 : g_ki8;
  if (!probe || clGetKernelWorkGroupInfo(probe, dev, CL_KERNEL_WORK_GROUP_SIZE, sizeof(kwg), &kwg, nullptr) != CL_SUCCESS || kwg == 0)
    kwg = 64;
  g_lws = std::min<size_t>((size_t)g.lws, kwg);
  if (g_lws == 0) g_lws = 1;
  if (g_use_lds)
    std::fprintf(stderr, "NNOPT_QGEMM: built tiled BM=%d BN=%d RM=%d RN=%d KT=%d LV=%d (%zu items, %zu B local of %llu)\n",
                 g_bm, g_bn, g_rm, g_rn, g_kt, g_lv, lds_nt, lds_bytes, (unsigned long long)lmem);
  else
    std::fprintf(stderr, "NNOPT_QGEMM: built register TM=%d TN=%d order=%d lws=%zu (kernel max %zu)\n", g_tm, g_tn, g_order, g_lws, kwg);
  return true;
}

bool dispatch(cl_command_queue queue, const QW& q, int M, cl_mem x, cl_mem out) {
  cl_kernel k = (q.kind == QKind::Q4) ? (g_use_lds ? g_kq4l : g_kq4) : g_ki8;
  if (!k) return false;
  const int N = q.N, K = q.K;
  cl_int e = CL_SUCCESS;
  e |= clSetKernelArg(k, 0, sizeof(cl_mem), &x);
  e |= clSetKernelArg(k, 1, sizeof(cl_mem), &q.W);
  e |= clSetKernelArg(k, 2, sizeof(cl_mem), &q.S);
  e |= clSetKernelArg(k, 3, sizeof(cl_mem), &out);
  e |= clSetKernelArg(k, 4, sizeof(int), &M);
  e |= clSetKernelArg(k, 5, sizeof(int), &N);
  e |= clSetKernelArg(k, 6, sizeof(int), &K);
  if (e != CL_SUCCESS) { NNOPT_ERROR_FMT("qgemm setArg: %d", e); return false; }
  char lbl[64];
  std::snprintf(lbl, sizeof(lbl), "qgemm_%s_M%d_N%d_K%d", q.kind == QKind::Q4 ? "q4" : "i8", M, N, K);
  if (k == g_kq4l) {
    const size_t nt = (size_t)(g_bm / g_rm) * (size_t)(g_bn / g_rn);
    size_t gws2[2] = { (size_t)((M + g_bm - 1) / g_bm) * nt, (size_t)((N + g_bn - 1) / g_bn) };
    size_t lws2[2] = { nt, 1 };
    e = clEnqueueNDRangeKernel(queue, k, 2, nullptr, gws2, lws2, 0, nullptr, KernelProfiler::event_for(lbl));
  } else {
    const size_t MG = (size_t)((M + g_tm - 1) / g_tm);
    const size_t NG = (size_t)((N + g_tn - 1) / g_tn);
    size_t gws = MG * NG;
    gws = (gws + g_lws - 1) / g_lws * g_lws;
    size_t lws = g_lws;
    e = clEnqueueNDRangeKernel(queue, k, 1, nullptr, &gws, &lws, 0, nullptr, KernelProfiler::event_for(lbl));
  }
  if (e != CL_SUCCESS) { NNOPT_ERROR_FMT("qgemm enqueue: %d (M=%d N=%d K=%d)", e, M, N, K); return false; }
  return true;
}

// Run the kernel on a real registered weight with random activations and compare with a CPU
// reference computed from the same bytes. Catches a miscompiled or misbehaving kernel before it
// can touch a real prompt.
bool validate_one(cl_command_queue queue, const QW& q) {
  cl_context ctx = nullptr;
  clGetCommandQueueInfo(queue, CL_QUEUE_CONTEXT, sizeof(ctx), &ctx, nullptr);
  const int M = 2 * std::max(g_use_lds ? g_bm : g_tm, 8) + 3;  // full tiles plus a ragged one
  const int N = q.N, K = q.K;
  const size_t wbytes = (q.kind == QKind::Q4) ? (size_t)N * K / 2 : (size_t)N * K;
  const size_t sn = (q.kind == QKind::Q4) ? (size_t)N * (K / 32) : (size_t)N;
  std::vector<uint8_t> wb(wbytes);
  std::vector<uint16_t> sb(sn);
  if (clEnqueueReadBuffer(queue, q.W, CL_TRUE, 0, wbytes, wb.data(), 0, nullptr, nullptr) != CL_SUCCESS) return false;
  if (clEnqueueReadBuffer(queue, q.S, CL_TRUE, 0, sn * 2, sb.data(), 0, nullptr, nullptr) != CL_SUCCESS) return false;

  std::mt19937 rng(1234);
  std::uniform_real_distribution<float> U(-2.0f, 2.0f);
  std::vector<uint16_t> xh((size_t)M * K);
  std::vector<float> xf((size_t)M * K);
  for (size_t i = 0; i < xh.size(); ++i) { xh[i] = nnopt_f32_to_f16(U(rng)); xf[i] = nnopt_f16_to_f32(xh[i]); }

  cl_int err = CL_SUCCESS;
  cl_mem bx = clCreateBuffer(ctx, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, xh.size() * 2, xh.data(), &err);
  if (err != CL_SUCCESS) return false;
  cl_mem bo = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (size_t)M * N * 2, nullptr, &err);
  if (err != CL_SUCCESS) { clReleaseMemObject(bx); return false; }
  std::vector<uint16_t> oh((size_t)M * N, 0x7e00);  // NaN fill: an unwritten output fails the check
  clEnqueueWriteBuffer(queue, bo, CL_TRUE, 0, oh.size() * 2, oh.data(), 0, nullptr, nullptr);
  bool ok = dispatch(queue, q, M, bx, bo);
  if (ok) ok = clFinish(queue) == CL_SUCCESS;
  if (ok) ok = clEnqueueReadBuffer(queue, bo, CL_TRUE, 0, oh.size() * 2, oh.data(), 0, nullptr, nullptr) == CL_SUCCESS;
  clReleaseMemObject(bx);
  clReleaseMemObject(bo);
  if (!ok) return false;

  double se = 0.0, sr = 0.0, maxe = 0.0;
  std::vector<float> wrow(K);
  // Every output must be finite; the fp64 reference covers the first two channel tiles, the last
  // (ragged) channels and every 7th channel in between (all M rows each), which keeps this
  // check to ~0.1 s on a budget CPU while still touching every tile position and both edges.
  for (size_t i = 0; i < oh.size(); ++i) {
    if (!std::isfinite(nnopt_f16_to_f32(oh[i]))) {
      std::fprintf(stderr, "NNOPT_QGEMM: validate N=%d K=%d: non-finite at m=%d n=%d\n", N, K, (int)(i / N), (int)(i % N));
      return false;
    }
  }
  for (int n = 0; n < N; ++n) {
    if (!(n < 128 || n >= N - 8 || n % 7 == 0)) continue;
    if (q.kind == QKind::Q4) {
      const uint8_t* r = wb.data() + (size_t)n * (K / 2);
      for (int k = 0; k < K; ++k) {
        const int nib = (k & 1) ? (r[k >> 1] >> 4) : (r[k >> 1] & 0xF);
        wrow[k] = (float)(nib - 8) * nnopt_f16_to_f32(sb[(size_t)n * (K / 32) + k / 32]);
      }
    } else {
      const int8_t* r = reinterpret_cast<const int8_t*>(wb.data()) + (size_t)n * K;
      const float s = nnopt_f16_to_f32(sb[n]);
      for (int k = 0; k < K; ++k) wrow[k] = (float)r[k] * s;
    }
    for (int m = 0; m < M; ++m) {
      double ref = 0.0;
      const float* xr = xf.data() + (size_t)m * K;
      for (int k = 0; k < K; ++k) ref += (double)xr[k] * (double)wrow[k];
      const double got = nnopt_f16_to_f32(oh[(size_t)m * N + n]);
      if (!std::isfinite(got)) { std::fprintf(stderr, "NNOPT_QGEMM: validate N=%d K=%d: non-finite at m=%d n=%d\n", N, K, m, n); return false; }
      const double d = got - ref;
      se += d * d; sr += ref * ref; maxe = std::max(maxe, std::fabs(d));
    }
  }
  const double rel = std::sqrt(se / std::max(sr, 1e-30));
  const bool pass = rel < 3e-3;
  std::fprintf(stderr, "NNOPT_QGEMM: validate %s N=%d K=%d M=%d rel_rms=%.2e max_abs=%.3e -> %s\n",
               q.kind == QKind::Q4 ? "q4" : "i8", N, K, M, rel, maxe, pass ? "ok" : "FAIL");
  return pass;
}

}  // namespace

void nnopt_qgemm_register_q4(cl_mem W, cl_mem S, int N, int K) {
  if (W && S && N > 0 && K > 0 && (K % 32) == 0) g_w[W] = {QKind::Q4, W, S, N, K};
}
void nnopt_qgemm_register_i8(cl_mem W, cl_mem S, int N, int K) {
  if (W && S && N > 0 && K > 0 && (K % 8) == 0) g_w[W] = {QKind::I8, W, S, N, K};
}

bool nnopt_qgemm_has(cl_mem W) { return g_w.find(W) != g_w.end(); }

int nnopt_qgemm_rows() { return g_use_lds ? g_bm : g_tm; }

bool nnopt_qgemm_ready(cl_command_queue queue) {
  if (g_state != 0) return g_state > 0;
  g_state = -1;
  if (const char* e = std::getenv("NNOPT_QGEMM"); e && (e[0] == '0' || e[0] == 'o' || e[0] == 'O') && e[1] != 'n') {
    std::fprintf(stderr, "NNOPT_QGEMM: disabled by env -> per-token prefill\n");
    return false;
  }
  if (g_w.empty()) return false;
  if (!build(queue)) { std::fprintf(stderr, "NNOPT_QGEMM: unavailable -> per-token prefill\n"); return false; }

  // Validate every distinct (kind, K) present, on its smallest weight (cheap: a few MB read).
  std::vector<const QW*> picks;
  for (auto& kv : g_w) {
    const QW& q = kv.second;
    bool replaced = false, seen = false;
    for (auto& p : picks) {
      if (p->kind == q.kind && p->K == q.K) {
        seen = true;
        if ((size_t)q.N < (size_t)p->N) { p = &q; replaced = true; }
        break;
      }
    }
    if (!seen && !replaced) picks.push_back(&q);
  }
  for (const QW* q : picks) {
    const bool have = q->kind == QKind::Q4 ? (g_use_lds ? g_kq4l : g_kq4) != nullptr : g_ki8 != nullptr;
    char check[160];
    std::snprintf(check, sizeof(check), "qgemm %s N=%d K=%d lds=%d lws=%zu", q->kind == QKind::Q4 ? "q4" : "i8",
                  q->N, q->K, (int)(g_use_lds && q->kind == QKind::Q4), g_lws);
    if (have && nnopt_selfcheck_passed(queue, check, g_prog)) continue;
    if (!have || !validate_one(queue, *q)) {
      std::fprintf(stderr, "NNOPT_QGEMM: validation failed -> per-token prefill\n");
      return false;
    }
    nnopt_selfcheck_store_pass(queue, check, g_prog);
  }
  g_state = 1;
  return true;
}

bool nnopt_qgemm(cl_command_queue queue, int M, int N, int K, cl_mem x, cl_mem W, cl_mem out) {
  if (g_state <= 0) return false;
  auto it = g_w.find(W);
  if (it == g_w.end()) return false;
  const QW& q = it->second;
  if (q.N != N || q.K != K) {
    NNOPT_ERROR_FMT("qgemm shape mismatch: registered N=%d K=%d, called N=%d K=%d", q.N, q.K, N, K);
    return false;
  }
  return dispatch(queue, q, M, x, out);
}
