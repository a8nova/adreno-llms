// OpenCL vision tower for Bonsai-27B (Qwen3-VL, 27 blocks, hidden 1152).
//
// Runs ONCE per image, unlike the text tower which runs once per token. That asymmetry drives every
// design choice here: dense CLBlast GEMMs instead of the 1-bit path, weights dequantised to
// storage_t at upload instead of unpacked per use, and the whole tower freed after the image is
// encoded so text-only chat keeps its memory headroom.
//
// Structure is verified against the shipped mmproj, not assumed — see VISION_PORT.md for the tensor
// manifest and the dtype census (F32 224 / Q8_0 83 / F16 27). Numerics follow
// src/vision_reference.h, which is the CPU implementation this must agree with.
#pragma once
#ifdef BONSAI_VISION

#include <string>
#include <vector>

#include <cstdint>
#include <unordered_map>

#include "opencl_context.h"

/**
 * Loader for the vision .nnb (magic NNBVIS).
 *
 * Deliberately NOT the text Nnb: that one is NNB1BIT with kinds {Q1, F32, Q1T}, and the vision file
 * is a different container carrying {f32, f16, q8_0}. Sharing the type would mean widening an enum
 * the whole 1-bit path switches on, to describe formats it will never see.
 */
class VisionNnb {
  public:
    struct T { std::vector<int> dims; std::string kind; const uint8_t* data; size_t nbytes; };
    explicit VisionNnb(const std::string& path);
    ~VisionNnb();
    const T& get(const std::string& name) const;
    /** Drop the mmap pages for a tensor already copied to the device — see Nnb::release. */
    void release(const void* p, size_t n) const;
    std::unordered_map<std::string, std::string> meta;   // raw header meta, values as strings

  private:
    int fd_ = -1;
    const uint8_t* base_ = nullptr;
    size_t size_ = 0;
    std::unordered_map<std::string, T> tensors_;
};

/** Vision config, read from the .nnb header rather than hardcoded. */
struct VisionCfg {
    int depth = 27, hidden = 1152, ffn = 4304, heads = 16, head_dim = 72;
    int patch = 16, merge = 2, temporal_patch = 2, out_hidden = 5120, image_size = 768;
    float eps = 1e-6f;
    float mean[3] = {0.5f, 0.5f, 0.5f};
    float std[3] = {0.5f, 0.5f, 0.5f};
};

class VisionModel {
  public:
    VisionModel(const std::string& nnb_path, OpenCLContext& ocl, const std::string& kdir);
    ~VisionModel();

    const VisionCfg& cfg() const { return cfg_; }

    /**
     * Encode one RGB image into merged vision embeddings.
     *
     * `rgb` is HWC u8 at the ORIGINAL size; smart_resize + normalisation + patching happen inside.
     * Returns [n_tokens][out_hidden] in `out`, and the token grid in *gh/*gw so the caller can build
     * the mRoPE position ids — text-only mRoPE (identical T/H/W) stops being valid here.
     */
    void encode(const uint8_t* rgb, int h, int w, std::vector<float>* out, int* gh, int* gw);

    /** Tokens this image will produce, without running the tower — for prefill budgeting. */
    long token_count(int h, int w) const;

    /** Stage timings from the last encode(), for the benchmark line. */
    struct Timing { double total = 0, upload = 0, compute = 0, merger = 0; int patches = 0; };
    const Timing& timing() const { return timing_; }

  private:
    // Per-block norms and biases (storage_t), uploaded once at construction: ~60 KB a block.
    struct Small { cl_mem ln1_w, ln1_b, ln2_w, ln2_b, qkv_b, out_b, fc1_b, fc2_b; };

    // Small f32/f16 tensors (norms, biases): dequantised on the host to storage_t and uploaded.
    cl_mem upload_dequant(const std::string& name);
    // Weight matrices: the raw .nnb bytes ([N][K], f32/f16/q8_0) are copied to the GPU as they are and
    // expanded there to half, transposed to [K][N] for gemm(). Into `dst` when given, else a new buffer.
    cl_mem upload_wt(const std::string& name, cl_mem dst = nullptr);
    cl_mem upload_wt_raw(cl_kernel deq, const void* data, size_t nbytes, int N, int K, cl_mem dst);
    /** y[M,N] = act(x[M,K] . wt[K,N] + b[N]); act 0 none, 1 GELU tanh, 2 GELU erf. */
    void gemm(int M, int N, int K, cl_mem x, cl_mem wt, cl_mem b, cl_mem y, int act);
    // The general form: `batch` GEMMs (group id 2) with element offsets, per-batch strides and a Y row
    // stride; act bit 2 = no bias. yf selects the float-output build (attention scores).
    void gemm_ex(bool yf, int M, int N, int K, cl_mem x, cl_mem wt, cl_mem b, cl_mem y, int act, int ldy,
                 int xo, int wo, int yo, int sx, int sw, int sy, int batch);
    // GEMM variant: "direct,TM,TN,WX,WY" or "tiled,WX,WY,KC" (kernels/vision_gemm.cl). Returns false if it
    // does not build. bench_gemm() times every candidate on the tower's real shapes and keeps the fastest.
    bool set_gemm(const std::string& cfg);
    void bench_gemm(const std::string& kdir);
    /** pixels -> [M, hidden]: smart_resize, normalise by mean/std, 3D patchify, project, +pos_embd. */
    void patch_embed(const uint8_t* rgb, int h, int w, int rh, int rw, int M, cl_mem out);
    /** post_ln -> 2x2 spatial merge -> mm.0 -> GELU(erf) -> mm.2 -> [n/4, out_hidden] fp32. */
    void merge_and_project(cl_mem hid, int M, std::vector<float>* out);
    /** Build cos/sin for `tokens` positions of the vision rope into cos_/sin_. */
    void make_rope(int gh, int gw);
    void probe(const char* tag, cl_mem buf, size_t n);

    VisionNnb nnb_;
    OpenCLContext& ocl_;
    VisionCfg cfg_;
    std::vector<Small> small_;
    // One block's matrices, half [K][N]; refilled for every block (the GPU queue is in order, so block i+1's
    // upload runs after block i has finished reading them).
    cl_mem w_qkv_ = nullptr, w_out_ = nullptr, w_fc1_ = nullptr, w_fc2_ = nullptr;
    cl_mem patch_wt_ = nullptr, patch_b_ = nullptr;   // Conv3d folded to [768 -> hidden]
    cl_mem post_ln_w_ = nullptr, post_ln_b_ = nullptr;
    cl_mem mm0_wt_ = nullptr, mm0_b_ = nullptr, mm2_wt_ = nullptr, mm2_b_ = nullptr;   // merger

    cl_mem cos_ = nullptr, sin_ = nullptr;   // vision rope tables, rebuilt per grid
    cl_kernel k_qkv_split_ = nullptr;
    cl_kernel k_scores_t_ = nullptr, k_softmax_t_ = nullptr, k_context_t_ = nullptr;
    cl_kernel k_attn_fused_ = nullptr;   // scores+softmax+context, one row per group
    cl_kernel k_attn_qb8_ = nullptr, k_attn_qb4_ = nullptr;   // 8 / 4 rows per group
    cl_kernel k_gemm_yf_ = nullptr, k_qkv_split_t_ = nullptr, k_softmax_rows_ = nullptr;
    cl_kernel k_gemm_ = nullptr, k_deq_q8_ = nullptr, k_deq_f16_ = nullptr, k_deq_f32_ = nullptr;
    size_t gwx_ = 16, gwy_ = 4;          // gemm work-group (vision_gemm.cl WX, WY)
    int gtm_ = 4, gtn_ = 8;              // rows x columns per work-item
    std::string gemm_cfg_, kdir_, kopts_;
    size_t local_mem_ = 0;               // CL_DEVICE_LOCAL_MEM_SIZE, picks the attention path
    bool probe_on_ = false;              // VIS_DUMP_DIR or BONSAI_VIS_PROBE: per-stage readbacks
    Timing timing_;
    bool f16_ = true;   // fp16 activations (BONSAI_VIS_FP32=1 for fp32); weights are half either way
    size_t ES_ = 4;     // bytes per activation element on device
    cl_kernel k_ln_ = nullptr, k_rope_ = nullptr, k_add_ = nullptr;
};

#endif  // BONSAI_VISION
