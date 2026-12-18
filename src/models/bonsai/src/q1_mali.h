// 1-bit GEMV for Arm Mali (kernels/q1_gemv_mali.cl): kernel choice per shape, activation
// quantization, batching, and a first-use check against the old kernel.
//
// Self-contained so the engine only needs three calls:
//   init()         once, after the OpenCL context exists
//   set_input()    whenever the activation vector(s) for the next GEMV(s) have been produced
//   gemv()         instead of the old kernel; false means "run the old kernel"
// Off on every GPU that is not a Mali. Same weight layout as the old kernel, so falling back is
// always possible.
//
// Env: BONSAI_MALI=0/1 forces it off/on. BONSAI_MALI_AB=8 uses 8-bit activations (faster, coarser).
//      BONSAI_MALI_POP=0/1 picks the dot product or the bit-plane kernels.
//      BONSAI_MALI_CFG="rpl,wg,wpt" overrides the geometry. BONSAI_MALI_CHECK=0 skips the check.
#pragma once
#include <functional>
#include <map>
#include <string>
#include <tuple>

#include "opencl_context.h"

class Q1Mali {
  public:
    struct Geom { int rpl, wg, wpt; };
    // Writes the old kernel's result for the same call (M tokens) into the given buffer, [M][N] from 0.
    using Legacy = std::function<bool(cl_mem out)>;

    // fp16_storage: activations are half instead of float. max_k / max_m size the scratch buffers.
    bool init(cl_context ctx, cl_device_id dev, cl_command_queue q, const std::string& kernel_dir,
              bool fp16_storage, int max_k, int max_m);
    bool active() const { return on_; }
    void set_check(bool on) { check_ = on; }   // off when the caller has already checked the shapes
    void force_geom(const Geom& g) { forced_ = g; forced_geom_ = g.rpl > 0; }   // benchmark sweeps

    // x is [M][K]. Quantization itself runs lazily in the next gemv().
    void set_input(cl_mem x, int K, int M) { x_ = x; k_ = K; m_ = M; quantized_ = 0; }

    // out[m][out_off + n] = W[row_off + n] . x[m] for n in [0, N); W has Ntot rows.
    // For M > 1 out is [M][N] and out_off must be 0.
    bool gemv(cl_mem bits, cl_mem scales, cl_mem out, int N, int K, int Ntot, int row_off,
              int out_off, int M, const Legacy& legacy);

    // Profiling hook: returns the event pointer to use for a launch (may return nullptr).
    std::function<cl_event*(cl_kernel)> on_launch;

  private:
    struct Kern { cl_kernel k = nullptr; bool ok = false; };
    Geom geom(int N, int K, int M) const;
    cl_kernel kernel(const char* name, int mb, const Geom& g, bool quant);
    bool quantize(int mb, int m_off);
    bool launch(cl_mem bits, cl_mem scales, cl_mem out, int N, int K, int Ntot, int row_off, int out_off, int M);
    bool launch_one(cl_mem bits, cl_mem scales, cl_mem out, int N, int K, int Ntot, int row_off, int out_off, int mb, int m_off);

    cl_context ctx_ = nullptr; cl_device_id dev_ = nullptr; cl_command_queue q_ = nullptr;
    std::string src_, gpu_;
    bool on_ = false, fp16_ = false, pop_ = false, big_ = false, check_ = true, forced_geom_ = false;
    int ab_ = 16, max_k_ = 0, max_m_ = 1;
    Geom forced_{4, 64, 1};
    cl_mem x_ = nullptr, xq_ = nullptr, xs_ = nullptr;
    int k_ = 0, m_ = 0;
    unsigned quantized_ = 0;                             // bit m_off set: that chunk's activations are ready
    std::map<std::string, cl_kernel> kernels_;
    std::map<std::tuple<int, int, int>, int> state_;     // (N, K, M) -> 1 verified, 0 old kernel
};
