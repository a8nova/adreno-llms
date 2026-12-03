// Vision tower forward on the GPU. Numerics must agree with src/vision_reference.h; that CPU
// implementation exists precisely so this one can be diffed against it block by block instead of
// being trusted. See VISION_PORT.md for the verified tensor manifest.
#ifdef BONSAI_VISION
#include "vision_model.h"


#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <chrono>
#include <stdexcept>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "json_mini.h"
#include "vision_dequant.h"
#include "vision_reference.h"   // smart_resize, vision_token_count — one definition, host and device

namespace {
// GEMM variant used when nothing else is configured (see VisionModel::bench_gemm).
const char* const kGemmDefault = "direct,8,4,16,4";   // Adreno 840: 648 GFLOP/s fp32, 827 fp16

/** fp32 -> IEEE half. Weights live on device as half: fp32 would be 1.84 GB and cannot fit. */
uint16_t f2h(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000;
    int32_t exp = (int32_t)((x >> 23) & 0xFF) - 127 + 15;
    uint32_t man = x & 0x7FFFFF;
    if (exp <= 0) return (uint16_t)sign;                       // underflow -> signed zero
    if (exp >= 0x1F) return (uint16_t)(sign | 0x7C00);         // overflow  -> signed inf
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (man >> 13));
}

#define VCHECK(err, what)                                                    \
    do {                                                                     \
        cl_int e_ = (err);                                                   \
        if (e_ != CL_SUCCESS) {                                              \
            fprintf(stderr, "FATAL vision CL %d at %s\n", e_, what);         \
            throw std::runtime_error(what);                                  \
        }                                                                    \
    } while (0)

}  // namespace


// ── VisionNnb ──────────────────────────────────────────────────────────────
VisionNnb::VisionNnb(const std::string& path) {
    fd_ = open(path.c_str(), O_RDONLY);
    if (fd_ < 0) throw std::runtime_error("vision nnb: cannot open " + path);
    struct stat st{};
    fstat(fd_, &st);
    size_ = (size_t)st.st_size;
    base_ = (const uint8_t*)mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (base_ == MAP_FAILED) throw std::runtime_error("vision nnb: mmap failed");
    if (memcmp(base_, "NNBVIS\x00\x00", 8) != 0)
        throw std::runtime_error("vision nnb: bad magic (is this the TEXT .nnb?)");
    uint64_t hlen;
    memcpy(&hlen, base_ + 8, 8);
    auto root = jmini::parse(std::string((const char*)base_ + 16, hlen));
    const uint8_t* blob = base_ + 16 + hlen;
    for (const auto& [k, v] : root->at("meta").obj)
        meta[k] = (v->kind == jmini::Value::STR) ? v->s() : std::to_string(v->d());
    for (const auto& [name, tv] : root->at("tensors").obj) {
        T t;
        for (const auto& d : tv->at("dims").arr) t.dims.push_back((int)d->i());
        t.kind = tv->at("kind").s();
        t.data = blob + (size_t)tv->at("offset").i();
        t.nbytes = (size_t)tv->at("nbytes").i();
        tensors_[name] = std::move(t);
    }
}

VisionNnb::~VisionNnb() {
    if (base_ && base_ != MAP_FAILED) munmap((void*)base_, size_);
    if (fd_ >= 0) close(fd_);
}

const VisionNnb::T& VisionNnb::get(const std::string& name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) throw std::runtime_error("vision nnb: missing tensor " + name);
    return it->second;
}

void VisionNnb::release(const void* p, size_t n) const {
    if (!p || !n) return;
    const uintptr_t pg = (uintptr_t)sysconf(_SC_PAGESIZE);
    const uintptr_t s = ((uintptr_t)p + pg - 1) & ~(pg - 1);
    const uintptr_t e = ((uintptr_t)p + n) & ~(pg - 1);
    if (e > s) madvise((void*)s, (size_t)(e - s), MADV_DONTNEED);
}



VisionModel::VisionModel(const std::string& nnb_path, OpenCLContext& ocl, const std::string& kdir)
    : nnb_(nnb_path), ocl_(ocl) {
    const auto t_init0 = std::chrono::steady_clock::now();
    // Config comes from the file, never from constants here — the converter already cross-checked it
    // against the ported spec and warns on divergence.
    auto mi = [&](const char* k, int dflt) {
        auto it = nnb_.meta.find(k);
        return it == nnb_.meta.end() ? dflt : (int)std::stod(it->second);
    };
    auto mf = [&](const char* k, float dflt) {
        auto it = nnb_.meta.find(k);
        return it == nnb_.meta.end() ? dflt : (float)std::stod(it->second);
    };
    cfg_.depth = mi("depth", 27);
    cfg_.hidden = mi("hidden", 1152);
    cfg_.ffn = mi("ffn", 4304);
    cfg_.heads = mi("heads", 16);
    cfg_.patch = mi("patch", 16);
    cfg_.merge = mi("merge", 2);
    cfg_.out_hidden = mi("out_hidden", 5120);
    cfg_.eps = mf("eps", 1e-6f);
    cfg_.head_dim = cfg_.hidden / cfg_.heads;
    // Activations are fp16 unless BONSAI_VIS_FP32=1; weight matrices are half either way, and gemm()
    // accumulates in float. On the S26+ fp16 is 15-25% faster and as accurate against llama.cpp's encoder
    // (mean cosine 0.99966 vs 0.99967 at 300 tokens). CLBlast, which this replaced, accumulated in half
    // and lost precision over the 27 blocks (min cosine 0.95), which is why fp16 used to be off.
    f16_ = getenv("BONSAI_VIS_FP32") == nullptr;
    ES_ = f16_ ? 2 : 4;
    probe_on_ = getenv("VIS_DUMP_DIR") || getenv("BONSAI_VIS_PROBE");

    // -DUSE_FP16 is mandatory with fp16 activations: every vision kernel types its buffers as storage_t.
    // -cl-fast-relaxed-math: the tower's output is checked by cosine, not ULP, and the conformant
    // exp/erf/tanh are in the slowest categories of Qualcomm's guide (80-NB295-11 sec. 8.2/8.3).
    const std::string base = std::string("-cl-fast-relaxed-math") + (f16_ ? " -DUSE_FP16=1" : "");
    auto kern = [&](const char* file, const char* name, const std::string& extra = "") {
        cl_program p = ocl_.build_program_from_file(kdir + "/" + file, base + extra);
        if (!p) throw std::runtime_error(std::string("vision: build ") + file);
        cl_int e;
        cl_kernel k = clCreateKernel(p, name, &e);
        VCHECK(e, name);
        return k;
    };
    k_ln_ = kern("vision_layernorm.cl", "layernorm_rows");
    k_rope_ = kern("vision_elementwise.cl", "rope_vision");
    k_add_ = kern("vision_elementwise.cl", "add");
    k_qkv_split_ = kern("vision_attention.cl", "qkv_to_head_major");
    k_attn_fused_ = kern("vision_attention.cl", "attn_fused_tile");
    k_scores_t_ = kern("vision_attention.cl", "attn_scores_tile");
    k_softmax_t_ = kern("vision_attention.cl", "attn_softmax_tile");
    k_context_t_ = kern("vision_attention.cl", "attn_context_tile");
    k_attn_qb8_ = kern("vision_attention.cl", "attn_qb", " -DQB=8");
    k_attn_qb4_ = kern("vision_attention.cl", "attn_qb", " -DQB=4");
    k_qkv_split_t_ = kern("vision_attention.cl", "qkv_split_t");
    k_softmax_rows_ = kern("vision_attention.cl", "softmax_rows_f");
    // GEMM variant: BONSAI_VIS_GEMM, else what --vision-gemm-bench chose on this phone (kernels/cache/vis_gemm.txt),
    // else the Adreno 840 winner.
    kdir_ = kdir; kopts_ = base;
    std::string gcfg = kGemmDefault;
    { std::ifstream f(kdir + "/cache/vis_gemm.txt"); std::string line; if (f && std::getline(f, line) && !line.empty()) gcfg = line; }
    if (const char* g = getenv("BONSAI_VIS_GEMM")) gcfg = g;
    if (!set_gemm(gcfg) && !set_gemm(kGemmDefault)) throw std::runtime_error("vision: gemm kernel does not build");
    k_deq_q8_ = kern("vision_dequant.cl", "deq_q8_0_t");
    k_deq_f16_ = kern("vision_dequant.cl", "deq_f16_t");
    k_deq_f32_ = kern("vision_dequant.cl", "deq_f32_t");
    clGetDeviceInfo(ocl_.device(), CL_DEVICE_LOCAL_MEM_SIZE, sizeof(local_mem_), &local_mem_, nullptr);
    if (getenv("BONSAI_VIS_GEMM_BENCH")) bench_gemm(kdir);
    const double t_kern = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_init0).count();

    // Conv3d over temporal_patch_size=2 ships as TWO [hidden][3*16*16] slices. A still image is the same
    // frame twice, so W0.x + W1.x == (W0+W1).x: sum once here and do ONE GEMM.
    {
        const VisionNnb::T& ta = nnb_.get("v.patch_embd.weight");
        const VisionNnb::T& tb = nnb_.get("v.patch_embd.weight.1");
        size_t na = 1; for (int d : ta.dims) na *= (size_t)d;
        size_t nb = 1; for (int d : tb.dims) nb *= (size_t)d;
        if (na != nb) throw std::runtime_error("vision: patch_embd slice size mismatch");
        std::vector<float> fa, fb;
        if (!vis_dequant(ta.kind, ta.data, na, &fa) || !vis_dequant(tb.kind, tb.data, nb, &fb))
            throw std::runtime_error("vision: patch_embd dequant");
        for (size_t i = 0; i < na; ++i) fa[i] += fb[i];
        const int N = ta.dims.back(), K = (int)(na / N);
        patch_wt_ = upload_wt_raw(k_deq_f32_, fa.data(), na * 4, N, K, nullptr);
        clFinish(ocl_.queue());   // fa is about to go out of scope (the copy was taken at create time anyway)
        nnb_.release(ta.data, ta.nbytes);
        nnb_.release(tb.data, tb.nbytes);
    }
    patch_b_ = upload_dequant("v.patch_embd.bias");
    post_ln_w_ = upload_dequant("v.post_ln.weight");
    post_ln_b_ = upload_dequant("v.post_ln.bias");
    mm0_wt_ = upload_wt("mm.0.weight");
    mm0_b_ = upload_dequant("mm.0.bias");
    mm2_wt_ = upload_wt("mm.2.weight");
    mm2_b_ = upload_dequant("mm.2.bias");

    small_.resize(cfg_.depth);
    for (int i = 0; i < cfg_.depth; ++i) {
        const std::string p = "v.blk." + std::to_string(i) + ".";
        Small& b = small_[i];
        b.ln1_w = upload_dequant(p + "ln1.weight");   b.ln1_b = upload_dequant(p + "ln1.bias");
        b.ln2_w = upload_dequant(p + "ln2.weight");   b.ln2_b = upload_dequant(p + "ln2.bias");
        b.qkv_b = upload_dequant(p + "attn_qkv.bias"); b.out_b = upload_dequant(p + "attn_out.bias");
        b.fc1_b = upload_dequant(p + "ffn_up.bias");  b.fc2_b = upload_dequant(p + "ffn_down.bias");
    }
    // The block matrices are NOT kept: 27 blocks are 0.8 GB as half. One block's worth (30 MB) is
    // refilled per block from the mapped file instead (see encode()).
    auto wbuf = [&](const char* nm) {
        const VisionNnb::T& t = nnb_.get(std::string("v.blk.0.") + nm);
        cl_int e;
        cl_mem b = clCreateBuffer(ocl_.context(), CL_MEM_READ_WRITE, (size_t)t.dims[0] * t.dims[1] * 2, nullptr, &e);
        VCHECK(e, nm);
        return b;
    };
    w_qkv_ = wbuf("attn_qkv.weight");
    w_out_ = wbuf("attn_out.weight");
    w_fc1_ = wbuf("ffn_up.weight");
    w_fc2_ = wbuf("ffn_down.weight");
    clFinish(ocl_.queue());
    fprintf(stderr, "[vis] init %.2fs = kernels %.2fs + head weights %.2fs (%d blocks streamed, hidden %d, head_dim %d)\n",
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t_init0).count(), t_kern,
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t_init0).count() - t_kern,
            cfg_.depth, cfg_.hidden, cfg_.head_dim);
}

VisionModel::~VisionModel() {
    auto rel = [](cl_mem m) { if (m) clReleaseMemObject(m); };
    for (Small& b : small_)
        for (cl_mem m : {b.ln1_w, b.ln1_b, b.ln2_w, b.ln2_b, b.qkv_b, b.out_b, b.fc1_b, b.fc2_b}) rel(m);
    for (cl_mem m : {w_qkv_, w_out_, w_fc1_, w_fc2_, patch_wt_, patch_b_, post_ln_w_, post_ln_b_,
                     mm0_wt_, mm0_b_, mm2_wt_, mm2_b_, cos_, sin_}) rel(m);
}

cl_mem VisionModel::upload_wt_raw(cl_kernel deq, const void* data, size_t nbytes, int N, int K, cl_mem dst) {
    cl_int e;
    cl_mem raw = clCreateBuffer(ocl_.context(), CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, nbytes, (void*)data, &e);
    VCHECK(e, "weight upload");
    if (!dst) {
        dst = clCreateBuffer(ocl_.context(), CL_MEM_READ_WRITE, (size_t)N * K * 2, nullptr, &e);
        VCHECK(e, "weight buffer");
    }
    VCHECK(clSetKernelArg(deq, 0, sizeof(cl_mem), &raw), "deq0");
    VCHECK(clSetKernelArg(deq, 1, sizeof(cl_mem), &dst), "deq1");
    VCHECK(clSetKernelArg(deq, 2, sizeof(int), &N), "deq2");
    VCHECK(clSetKernelArg(deq, 3, sizeof(int), &K), "deq3");
    const size_t g[2] = {((size_t)N + 63) / 64 * 64, (size_t)K}, l[2] = {64, 1};
    VCHECK(clEnqueueNDRangeKernel(ocl_.queue(), deq, 2, nullptr, g, l, 0, nullptr, nullptr), "deq");
    clReleaseMemObject(raw);   // freed by the driver once the kernel has run
    return dst;
}

cl_mem VisionModel::upload_wt(const std::string& name, cl_mem dst) {
    const VisionNnb::T& t = nnb_.get(name);
    if (t.dims.size() != 2) throw std::runtime_error("vision: " + name + " is not a matrix");
    const int K = t.dims[0], N = t.dims[1];
    cl_kernel deq;
    size_t want;
    if (t.kind == "q8_0") { deq = k_deq_q8_; want = (size_t)N * K / kQ8Block * kQ8Bytes;
                            if (K % kQ8Block) throw std::runtime_error("vision: q8_0 rows not whole blocks"); }
    else if (t.kind == "f16") { deq = k_deq_f16_; want = (size_t)N * K * 2; }
    else if (t.kind == "f32") { deq = k_deq_f32_; want = (size_t)N * K * 4; }
    else throw std::runtime_error("vision: unsupported matrix kind " + t.kind + " for " + name);
    if (t.nbytes != want) throw std::runtime_error("vision: " + name + " has the wrong byte size");
    cl_mem r = upload_wt_raw(deq, t.data, t.nbytes, N, K, dst);
    nnb_.release(t.data, t.nbytes);   // the driver took its copy at clCreateBuffer
    return r;
}

void VisionModel::gemm(int M, int N, int K, cl_mem x, cl_mem wt, cl_mem b, cl_mem y, int act) {
    gemm_ex(false, M, N, K, x, wt, b, y, act, N, 0, 0, 0, 0, 0, 0, 1);
}

void VisionModel::gemm_ex(bool yf, int M, int N, int K, cl_mem x, cl_mem wt, cl_mem b, cl_mem y, int act, int ldy,
                          int xo, int wo, int yo, int sx, int sw, int sy, int batch) {
    if (N % gtn_ || K % 4) throw std::runtime_error("vision: gemm needs N % TN == 0 and K % 4 == 0");
    cl_kernel k = yf ? k_gemm_yf_ : k_gemm_;
    const int iargs[11] = {M, N, K, act, ldy, xo, wo, yo, sx, sw, sy};
    VCHECK(clSetKernelArg(k, 0, sizeof(cl_mem), &x), "g0");
    VCHECK(clSetKernelArg(k, 1, sizeof(cl_mem), &wt), "g1");
    VCHECK(clSetKernelArg(k, 2, sizeof(cl_mem), &b), "g2");
    VCHECK(clSetKernelArg(k, 3, sizeof(cl_mem), &y), "g3");
    for (int a = 0; a < 11; ++a) VCHECK(clSetKernelArg(k, 4 + a, sizeof(int), &iargs[a]), "g.int");
    const size_t bn = (size_t)gtn_ * gwx_, bm = (size_t)gtm_ * gwy_;
    const size_t g[3] = {(N + bn - 1) / bn * gwx_, (M + bm - 1) / bm * gwy_, (size_t)batch}, l[3] = {gwx_, gwy_, 1};
    VCHECK(clEnqueueNDRangeKernel(ocl_.queue(), k, 3, nullptr, g, l, 0, nullptr, nullptr), "gemm");
}

bool VisionModel::set_gemm(const std::string& cfg) {
    int a[5] = {0, 0, 0, 0, 0};
    std::string kname, opts;
    if (cfg.rfind("direct,", 0) == 0 && sscanf(cfg.c_str() + 7, "%d,%d,%d,%d", &a[0], &a[1], &a[2], &a[3]) == 4) {
        kname = "gemm_direct";
        gtm_ = a[0]; gtn_ = a[1]; gwx_ = a[2]; gwy_ = a[3];
        opts = " -DTM=" + std::to_string(a[0]) + " -DTN=" + std::to_string(a[1]);
    } else if (cfg.rfind("tiled,", 0) == 0 && sscanf(cfg.c_str() + 6, "%d,%d,%d", &a[0], &a[1], &a[2]) == 3) {
        kname = "gemm_xwt";
        gtm_ = 4; gtn_ = 8; gwx_ = a[0]; gwy_ = a[1];
        opts = " -DTM=4 -DTN=8 -DKC=" + std::to_string(a[2]);
    } else {
        return false;
    }
    opts += " -DWX=" + std::to_string(gwx_) + " -DWY=" + std::to_string(gwy_);
    cl_program p = ocl_.build_program_from_file(kdir_ + "/vision_gemm.cl", kopts_ + opts);
    if (!p) return false;
    cl_program pf = ocl_.build_program_from_file(kdir_ + "/vision_gemm.cl", kopts_ + opts + " -DYF=1");
    if (!pf) return false;
    cl_int e, e2;
    cl_kernel k = clCreateKernel(p, kname.c_str(), &e);
    cl_kernel kf = clCreateKernel(pf, kname.c_str(), &e2);
    if (e != CL_SUCCESS || e2 != CL_SUCCESS) return false;
    if (k_gemm_) clReleaseKernel(k_gemm_);
    if (k_gemm_yf_) clReleaseKernel(k_gemm_yf_);
    k_gemm_ = k;
    k_gemm_yf_ = kf;
    gemm_cfg_ = cfg;
    return true;
}

// Times each GEMM candidate on one block's four shapes at the default image size (468 patches), checks
// 64 outputs of each against the host, and keeps the fastest correct one (written to cache/vis_gemm.txt so
// later runs on this phone use it). Prints private memory per work-item: >0 means registers spilled.
void VisionModel::bench_gemm(const std::string& kdir) {
    const int M = 468, H = cfg_.hidden, FF = cfg_.ffn;
    const int shapes[4][2] = {{3 * H, H}, {H, H}, {FF, H}, {H, FF}};   // {N, K}
    const int KMAX = std::max(H, FF), NMAX = std::max(3 * H, FF);
    uint32_t s = 12345;
    auto rnd = [&] { s = s * 1664525u + 1013904223u; return ((s >> 8) & 0xFFFF) / 32768.0f - 1.0f; };
    std::vector<float> x((size_t)M * KMAX), wf((size_t)KMAX * NMAX);
    std::vector<uint16_t> wh(wf.size());
    for (float& v : x) v = rnd();
    for (size_t i = 0; i < wf.size(); ++i) { wh[i] = f2h(0.05f * rnd()); wf[i] = vis_half_to_float(wh[i]); }
    std::vector<uint16_t> xh;
    if (f16_) { xh.resize(x.size()); for (size_t i = 0; i < x.size(); ++i) { xh[i] = f2h(x[i]); x[i] = vis_half_to_float(xh[i]); } }
    cl_int e;
    cl_mem bx = clCreateBuffer(ocl_.context(), CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, x.size() * ES_,
                               f16_ ? (void*)xh.data() : (void*)x.data(), &e);
    cl_mem bw = clCreateBuffer(ocl_.context(), CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, wh.size() * 2, wh.data(), &e);
    std::vector<uint8_t> zero((size_t)NMAX * ES_, 0);
    cl_mem bb = clCreateBuffer(ocl_.context(), CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, zero.size(), zero.data(), &e);
    cl_mem by = clCreateBuffer(ocl_.context(), CL_MEM_READ_WRITE, (size_t)M * NMAX * ES_, nullptr, &e);
    cl_command_queue q = ocl_.queue();
    auto now = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    double flops = 0;
    for (auto& sh : shapes) flops += 2.0 * M * sh[0] * sh[1];

    std::vector<std::string> cands;
    for (int tm : {2, 4, 8})
        for (int tn : {4, 8})
            for (auto wg : {std::make_pair(16, 4), std::make_pair(32, 2), std::make_pair(64, 1), std::make_pair(8, 8),
                            std::make_pair(32, 4), std::make_pair(16, 8), std::make_pair(128, 1)})
                cands.push_back("direct," + std::to_string(tm) + "," + std::to_string(tn) + "," +
                                std::to_string(wg.first) + "," + std::to_string(wg.second));
    for (const char* t : {"tiled,8,8,16", "tiled,16,4,16", "tiled,8,8,32", "tiled,16,8,16"}) cands.push_back(t);

    std::string best;
    double best_ms = 1e30;
    fprintf(stderr, "[gemm-bench] one block's GEMMs at M=%d (%.1f GFLOP), %s activations\n", M, flops / 1e9,
            f16_ ? "fp16" : "fp32");
    for (const std::string& c : cands) {
        if (!set_gemm(c)) { fprintf(stderr, "[gemm-bench] %-18s does not build\n", c.c_str()); continue; }
        cl_ulong priv = 0;
        clGetKernelWorkGroupInfo(k_gemm_, ocl_.device(), CL_KERNEL_PRIVATE_MEM_SIZE, sizeof(priv), &priv, nullptr);
        auto block = [&] { for (auto& sh : shapes) gemm(M, sh[0], sh[1], bx, bw, bb, by, 0); return clFinish(q); };
        double t0 = now();
        if (block() != CL_SUCCESS) { fprintf(stderr, "[gemm-bench] %-18s failed to run\n", c.c_str()); continue; }
        double warm = now() - t0;
        double ms = warm * 1e3;
        if (warm < 0.5) {   // a hopeless variant is not worth three more runs
            t0 = now();
            for (int r = 0; r < 3; ++r) block();
            ms = (now() - t0) / 3 * 1e3;
        }
        // check the last shape ({H, FF}) at 64 points
        std::vector<uint8_t> yb((size_t)M * H * ES_);
        clEnqueueReadBuffer(q, by, CL_TRUE, 0, yb.size(), yb.data(), 0, nullptr, nullptr);
        double maxrel = 0;
        for (int t = 0; t < 64; ++t) {
            const int m = (t * 7919) % M, n = (t * 104729) % H;
            double ref = 0, mag = 0;
            for (int k = 0; k < FF; ++k) { ref += (double)x[(size_t)m * FF + k] * wf[(size_t)k * H + n];
                                           mag += std::fabs((double)x[(size_t)m * FF + k] * wf[(size_t)k * H + n]); }
            const float got = f16_ ? vis_half_to_float(((uint16_t*)yb.data())[(size_t)m * H + n])
                                   : ((float*)yb.data())[(size_t)m * H + n];
            maxrel = std::max(maxrel, std::fabs(got - ref) / (mag + 1e-6));
        }
        const bool ok = maxrel < 2e-3;
        fprintf(stderr, "[gemm-bench] %-18s %8.2f ms  %6.0f GFLOP/s  private %4llu B  err %.1e %s\n", c.c_str(), ms,
                flops / (ms * 1e-3) / 1e9, (unsigned long long)priv, maxrel, ok ? "" : "WRONG");
        if (ok && ms < best_ms) { best_ms = ms; best = c; }
    }
    for (cl_mem m : {bx, bw, bb, by}) clReleaseMemObject(m);
    if (best.empty()) throw std::runtime_error("vision: no GEMM variant is correct on this device");
    fprintf(stderr, "[gemm-bench] best: %s %.2f ms (%.0f GFLOP/s)\n", best.c_str(), best_ms, flops / (best_ms * 1e-3) / 1e9);
    if (FILE* f = fopen((kdir + "/cache/vis_gemm.txt").c_str(), "w")) { fprintf(f, "%s\n", best.c_str()); fclose(f); }
    set_gemm(best);
}



// Read back a device buffer and report its finite range. The tower is a 27-block pipeline; when its
// output is all-NaN the only useful question is WHICH stage first produced one, and that cannot be
// answered from the far end. Bit-pattern test for the same -ffast-math reason as the caller's guard.
void VisionModel::probe(const char* tag, cl_mem buf, size_t n) {
    if (!probe_on_ || f16_) return;   // readbacks are fp32-only and stall the queue: off unless asked
    // Unconditional while the tower is unverified: a host app cannot set env vars, and four 1.6 MB
    // readbacks per image is nothing next to a 2-minute prefill. Gate it once output is correct.
    std::vector<float> h(n);
    clFinish(ocl_.queue());
    if (clEnqueueReadBuffer(ocl_.queue(), buf, CL_TRUE, 0, n * 4, h.data(), 0, nullptr, nullptr) != CL_SUCCESS)
        return;
    size_t bad = 0; double lo = 1e30, hi = -1e30;
    for (size_t i = 0; i < n; ++i) {
        const float v = h[i];
        uint32_t b; std::memcpy(&b, &v, 4);
        if (((b >> 23) & 0xFF) == 0xFF) { ++bad; continue; }
        lo = std::min(lo, (double)v); hi = std::max(hi, (double)v);
    }
    fprintf(stderr, "[probe] %-14s n=%zu  bad=%zu  range=[%.4g, %.4g]\n",
            tag, n, bad, bad == n ? 0.0 : lo, bad == n ? 0.0 : hi);
    fflush(stderr);

    // A range is enough to spot a NaN or a blown-up stage, but not to localise a 7% drift: two
    // tensors can share a range and still point in different directions. With VIS_DUMP_DIR set,
    // write the stage out so it can be diffed elementwise against the transformers oracle
    // (scripts/vision_oracle_hf.py) — the same per-stage dump that localised the text port's bugs.
    if (const char* dd = getenv("VIS_DUMP_DIR")) {
        char path[512];
        snprintf(path, sizeof(path), "%s/%s.f32.bin", dd, tag);
        for (char* p = path + strlen(dd) + 1; *p; ++p) if (*p == ' ') *p = '_';
        if (FILE* f = fopen(path, "wb")) { fwrite(h.data(), 4, n, f); fclose(f); }
    }
}

cl_mem VisionModel::upload_dequant(const std::string& name) {
    const VisionNnb::T& t = nnb_.get(name);
    size_t numel = 1;
    for (int d : t.dims) numel *= (size_t)d;

    std::vector<float> f32;
    if (!vis_dequant(t.kind, t.data, numel, &f32))
        throw std::runtime_error("vision: unsupported tensor kind for " + name);

    // Narrow to half on the host. Done once per tensor at load, not per use.
    std::vector<uint16_t> hb;
    if (f16_) { hb.resize(numel); for (size_t i = 0; i < numel; ++i) hb[i] = f2h(f32[i]); }
    cl_int err;
    cl_mem buf = clCreateBuffer(ocl_.context(), CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                numel * ES_, hb.empty() ? (void*)f32.data() : (void*)hb.data(), &err);
    VCHECK(err, name.c_str());
    // Give the mmap pages back: on a shared-memory GPU the device buffer and the mapped file are
    // both resident, which is what OOM-killed the text loader before Nnb::release existed.
    nnb_.release(t.data, t.nbytes);
    return buf;
}

// ── preprocessing + patch embed ────────────────────────────────────────────
// Bicubic, matching PIL's BICUBIC (a = -0.5), because that is what
// Qwen2VLImageProcessor uses. Bilinear here would be a quiet numerical drift, not an error.
static float cubic_w(float x) {
    const float a = -0.5f;
    x = std::fabs(x);
    if (x <= 1.0f) return ((a + 2.0f) * x - (a + 3.0f)) * x * x + 1.0f;
    if (x < 2.0f)  return (((x - 5.0f) * x + 8.0f) * x - 4.0f) * a;
    return 0.0f;
}

void VisionModel::patch_embed(const uint8_t* rgb, int h, int w, int rh, int rw, int M, cl_mem out) {
    const int P = cfg_.patch, G = cfg_.merge, H = cfg_.hidden;
    const int gw = rw / (P * G);
    const int in_dim = 3 * P * P;

    // Resize + normalise: (p/255 - 0.5) / 0.5  ==  p/127.5 - 1, since mean == std == 0.5.
    std::vector<float> img((size_t)rh * rw * 3);
    const float sy = (float)h / rh, sx = (float)w / rw;
    for (int y = 0; y < rh; ++y) {
        const float fy = (y + 0.5f) * sy - 0.5f;
        const int iy = (int)std::floor(fy);
        for (int x = 0; x < rw; ++x) {
            const float fx = (x + 0.5f) * sx - 0.5f;
            const int ix = (int)std::floor(fx);
            float acc[3] = {0, 0, 0}, wsum = 0;
            for (int m = -1; m <= 2; ++m) {
                const int py = std::min(std::max(iy + m, 0), h - 1);
                const float wy = cubic_w(fy - (iy + m));
                for (int n = -1; n <= 2; ++n) {
                    const int px = std::min(std::max(ix + n, 0), w - 1);
                    const float ww = wy * cubic_w(fx - (ix + n));
                    const uint8_t* s = rgb + ((size_t)py * w + px) * 3;
                    acc[0] += ww * s[0]; acc[1] += ww * s[1]; acc[2] += ww * s[2];
                    wsum += ww;
                }
            }
            float* d = &img[((size_t)y * rw + x) * 3];
            for (int c = 0; c < 3; ++c)
                d[c] = (std::min(std::max(acc[c] / (wsum ? wsum : 1.0f), 0.0f), 255.0f)) / 127.5f - 1.0f;
        }
    }

    // Patchify in MERGE-BLOCK order: each consecutive group of merge^2 patches is one 2x2
    // neighbourhood. Emitting them this way makes the later 2x2 merge a contiguous reshape instead
    // of a shuffle — and it is the order Qwen's processor produces, so the merger sees what it expects.
    std::vector<float> patches((size_t)M * in_dim);
    int idx = 0;
    for (int by = 0; by < rh / (P * G); ++by)
        for (int bx = 0; bx < gw; ++bx)
            for (int sy2 = 0; sy2 < G; ++sy2)
                for (int sx2 = 0; sx2 < G; ++sx2) {
                    const int y0 = (by * G + sy2) * P, x0 = (bx * G + sx2) * P;
                    float* d = &patches[(size_t)idx * in_dim];
                    // channel-major within the patch: [c][py][px], matching the GGUF weight layout
                    // [1152][3][16][16] (ne[0]=16 fastest).
                    for (int c = 0; c < 3; ++c)
                        for (int py = 0; py < P; ++py)
                            for (int px = 0; px < P; ++px)
                                d[(c * P + py) * P + px] = img[((size_t)(y0 + py) * rw + (x0 + px)) * 3 + c];
                    ++idx;
                }

    cl_int e;
    std::vector<uint16_t> pxh;
    if (f16_) { pxh.resize(patches.size()); for (size_t i = 0; i < patches.size(); ++i) pxh[i] = f2h(patches[i]); }
    cl_mem px = clCreateBuffer(ocl_.context(), CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                               patches.size() * ES_,
                               f16_ ? (void*)pxh.data() : (void*)patches.data(), &e);
    VCHECK(e, "vision patches");

    // patch_wt_ holds slice0+slice1 summed (a still image is the same frame twice); bias fused.
    gemm(M, H, in_dim, px, patch_wt_, patch_b_, out, 0);
    clReleaseMemObject(px);   // freed once the GEMM has run

    // Bilinear resample of the 48x48 position grid onto (prows x pcols), emitted in the SAME
    // merge-block order as the patches above so index i lines up with patch i.
    const int PG = 48;
    std::vector<float> pf((size_t)M * H);
    {
        std::vector<float> tbl;
        const VisionNnb::T& pt = nnb_.get("v.position_embd.weight");
        size_t pne = 1; for (int d : pt.dims) pne *= (size_t)d;
        vis_dequant(pt.kind, pt.data, pne, &tbl);          // [2304][H] fp32
        const int prows = rh / P, pcols = rw / P;
        int oi = 0;
        for (int by = 0; by < prows / G; ++by)
          for (int bx = 0; bx < pcols / G; ++bx)
            for (int sy2 = 0; sy2 < G; ++sy2)
              for (int sx2 = 0; sx2 < G; ++sx2) {
                const int pr = by * G + sy2, pc = bx * G + sx2;
                const float fy = prows > 1 ? (float)pr * (PG - 1) / (prows - 1) : 0.0f;
                const float fx = pcols > 1 ? (float)pc * (PG - 1) / (pcols - 1) : 0.0f;
                const int y0 = (int)fy, x0 = (int)fx;
                const int y1 = std::min(y0 + 1, PG - 1), x1 = std::min(x0 + 1, PG - 1);
                const float wy = fy - y0, wx = fx - x0;
                float* d = &pf[(size_t)oi * H];
                for (int c = 0; c < H; ++c)
                    d[c] = (1 - wy) * ((1 - wx) * tbl[((size_t)y0 * PG + x0) * H + c] +
                                             wx  * tbl[((size_t)y0 * PG + x1) * H + c]) +
                                 wy * ((1 - wx) * tbl[((size_t)y1 * PG + x0) * H + c] +
                                             wx  * tbl[((size_t)y1 * PG + x1) * H + c]);
                ++oi;
              }
    }
    std::vector<uint16_t> pfh;
    if (f16_) { pfh.resize(pf.size()); for (size_t i = 0; i < pf.size(); ++i) pfh[i] = f2h(pf[i]); }
    cl_mem pos_interp = clCreateBuffer(ocl_.context(), CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                       pf.size() * ES_,
                                       f16_ ? (void*)pfh.data() : (void*)pf.data(), &e);
    VCHECK(e, "pos interp");

    {
      // Position embeddings: the table is a 48x48 grid, interpolated above onto the real patch layout
      // (fast_pos_embed_interpolate). Adding it flat read past the buffer and NaN'd every logit once.
      cl_command_queue q = ocl_.queue();
      VCHECK(clSetKernelArg(k_add_, 0, sizeof(cl_mem), &out), "pe.p0");
      VCHECK(clSetKernelArg(k_add_, 1, sizeof(cl_mem), &pos_interp), "pe.p1");
      VCHECK(clSetKernelArg(k_add_, 2, sizeof(cl_mem), &out), "pe.p2");
      int n = M * H;
      VCHECK(clSetKernelArg(k_add_, 3, sizeof(int), &n), "pe.p3");
      size_t g2 = ((size_t)n + 63) / 64 * 64;
      VCHECK(clEnqueueNDRangeKernel(q, k_add_, 1, nullptr, &g2, nullptr, 0, nullptr, nullptr), "pe.pos");
      clReleaseMemObject(pos_interp);
    }
}

// ── vision rope tables ─────────────────────────────────────────────────────
// 2D rope over the patch grid: half the rotary dims encode the row, half the column. dim is
// head_dim/2 (=36), split h/w, then emb = cat(freqs, freqs) to fill head_dim — the rotate_half
// convention, NOT the text tower's interleaved partial rope.
void VisionModel::make_rope(int gh, int gw) {
    const int HD = cfg_.head_dim, G = cfg_.merge;
    const int rows = gh * G, cols = gw * G;      // patch grid BEFORE the merge
    const int dim = HD / 2, half_dim = dim / 2;  // 36, 18
    const int tokens = rows * cols;
    std::vector<float> c((size_t)tokens * HD), s((size_t)tokens * HD);
    const int bpr = cols / G;                    // 2x2 blocks per patch row
    for (int t = 0; t < tokens; ++t) {
        // Tokens arrive in MERGE-BLOCK order (see patch_embed), not raster order: t/cols would give
        // token 2 the coordinates (0,2) when it is really the lower-left patch of block 0, (1,0).
        // Only tokens 0 and 1 coincide, so the tables looked plausible while every rope angle past
        // the first pair was wrong — a small per-block error that compounds through all 27 blocks.
        const int bi = t / (G * G), si = t % (G * G);
        const int r = (bi / bpr) * G + si / G;
        const int col = (bi % bpr) * G + si % G;
        for (int i = 0; i < dim; ++i) {
            const int k = i % half_dim;
            const float inv = 1.0f / std::pow(10000.0f, (float)(2 * k) / (float)dim);
            const float ang = (i < half_dim ? (float)r : (float)col) * inv;
            const float cv = std::cos(ang), sv = std::sin(ang);
            c[(size_t)t * HD + i] = cv;            s[(size_t)t * HD + i] = sv;
            c[(size_t)t * HD + i + dim] = cv;      s[(size_t)t * HD + i + dim] = sv;  // cat(f, f)
        }
    }
    if (cos_) clReleaseMemObject(cos_);
    if (sin_) clReleaseMemObject(sin_);
    cl_int e;
    cos_ = clCreateBuffer(ocl_.context(), CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, c.size() * 4, c.data(), &e);
    VCHECK(e, "vision cos");
    sin_ = clCreateBuffer(ocl_.context(), CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, s.size() * 4, s.data(), &e);
    VCHECK(e, "vision sin");
}

// ── merger ─────────────────────────────────────────────────────────────────
// post_ln -> 2x2 merge (contiguous, thanks to the patchify order) -> mm.0 -> GELU(ERF) -> mm.2.
// The erf form, not the tanh one the block MLP uses. They are different functions.
void VisionModel::merge_and_project(cl_mem hid, int M, std::vector<float>* out) {
    const int H = cfg_.hidden, G = cfg_.merge * cfg_.merge, HG = H * G;
    const int groups = M / G, OUT = cfg_.out_hidden;
    cl_command_queue q = ocl_.queue();
    cl_int e;
    auto mk = [&](size_t n) { cl_mem b = clCreateBuffer(ocl_.context(), CL_MEM_READ_WRITE, n * ES_, nullptr, &e);
                              VCHECK(e, "merger scratch"); return b; };
    cl_mem nx = mk((size_t)M * H), mid = mk((size_t)groups * HG), res = mk((size_t)groups * OUT);

    VCHECK(clSetKernelArg(k_ln_, 0, sizeof(cl_mem), &hid), "mg0");
    VCHECK(clSetKernelArg(k_ln_, 1, sizeof(cl_mem), &post_ln_w_), "mg1");
    VCHECK(clSetKernelArg(k_ln_, 2, sizeof(cl_mem), &post_ln_b_), "mg2");
    VCHECK(clSetKernelArg(k_ln_, 3, sizeof(cl_mem), &nx), "mg3");
    VCHECK(clSetKernelArg(k_ln_, 4, sizeof(int), &M), "mg4");
    VCHECK(clSetKernelArg(k_ln_, 5, sizeof(int), &H), "mg5");
    VCHECK(clSetKernelArg(k_ln_, 6, sizeof(float), &cfg_.eps), "mg6");
    size_t g = ((size_t)M + 63) / 64 * 64;
    VCHECK(clEnqueueNDRangeKernel(q, k_ln_, 1, nullptr, &g, nullptr, 0, nullptr, nullptr), "mg.ln");

    // No shuffle kernel: patchify emitted merge-blocks contiguously, so [M,H] IS [M/4,4H].
    gemm(groups, HG, HG, nx, mm0_wt_, mm0_b_, mid, 2);   // + bias, GELU (erf form)
    gemm(groups, OUT, HG, mid, mm2_wt_, mm2_b_, res, 0);

    // The tower's output crosses back into fp32 here regardless: forward_embed() takes floats, and
    // these embeddings reach 200+ in magnitude where half has ~3 decimal digits. Widening at the
    // boundary costs one pass over 256x5120 and keeps the splice exact.
    out->resize((size_t)groups * OUT);
    if (f16_) {
        std::vector<uint16_t> h(out->size());
        VCHECK(clEnqueueReadBuffer(q, res, CL_TRUE, 0, h.size() * 2, h.data(), 0, nullptr, nullptr), "mg.read");
        for (size_t i = 0; i < h.size(); ++i) {
            const uint16_t v = h[i];
            const uint32_t sign = (uint32_t)(v & 0x8000) << 16;
            const uint32_t exp = (v >> 10) & 0x1F, man = v & 0x3FF;
            uint32_t f;
            if (exp == 0)        f = sign;                                    // zero/denormal -> zero
            else if (exp == 0x1F) f = sign | 0x7F800000 | (man << 13);        // inf/nan
            else                  f = sign | ((exp - 15 + 127) << 23) | (man << 13);
            std::memcpy(&(*out)[i], &f, 4);
        }
    } else {
        VCHECK(clEnqueueReadBuffer(q, res, CL_TRUE, 0, out->size() * 4, out->data(), 0, nullptr, nullptr), "mg.read");
    }
    for (cl_mem b : {nx, mid, res}) clReleaseMemObject(b);
}

// ── the forward ────────────────────────────────────────────────────────────
// Mirrors vision_reference.h op for op. Every GEMM is nn.Linear layout
// (out[M,N] = x[M,K] @ W[N,K]^T), which is why TransposeB is kYes throughout.
void VisionModel::encode(const uint8_t* rgb, int h, int w, std::vector<float>* out,
                         int* gh, int* gw) {
    const int H = cfg_.hidden, NH = cfg_.heads, HD = cfg_.head_dim, FF = cfg_.ffn;
    const int per = cfg_.patch * cfg_.merge;
    // MEMORY GUARD. Scratch grows with the patch count, and the vision tower sits on top of an
    // already-resident 3.6 GB text model. An unguarded full-resolution image once exceeded the device
    // budget and rebooted the phone — so size the image to the memory actually left, rather than
    // assuming Qwen's 1003520-pixel default always fits. Shrinking a photo degrades quality; running
    // the device out of memory loses the user's session.
    cl_ulong gmem = 0;
    clGetDeviceInfo(ocl_.device(), CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(gmem), &gmem, nullptr);
    // What the TEXT tower + state already hold. Overridable because it is not always true: the
    // standalone --vision-check runs the tower with no text model loaded, and hardcoding the
    // reservation there made "available" negative and silently clamped a 171-token image to 32
    // patches — which would have made any device-vs-oracle comparison meaningless.
    const char* rv = getenv("BONSAI_VIS_RESERVE_MB");
    const double used = (rv ? atof(rv) : (3617.0 + 922.0 + 400.0)) * 1048576.0;
    const double avail = (double)gmem - used - 200.0 * 1048576;  // 200 MB safety margin

    // QUALITY/SPEED CAP, distinct from the memory guard below. Qwen's 1003520-px default yields ~760
    // merged tokens for a landscape photo, and every one of those is a token the 27B language model
    // must prefill AND carry in its KV cache for the rest of the conversation — the tower is not the
    // expensive part, the tokens it emits are. 262144 px gives ~256 tokens: 3x less prefill and 3x
    // less tower compute, for detail loss that does not change the answer on ordinary photos.
    // Raise it with BONSAI_VIS_MAX_PX when a task genuinely needs fine detail (dense text, charts).
    // 131072 px -> ~512 patches -> 128 merged tokens. Prefill is EXACTLY linear in token count
    // (each one is an independent pass over all 3.6 GB of weights), so halving the budget from
    // 262144 halves the ~20 s image prefill. It costs resolution: 362x362 against 512x512, which is
    // fine for scene description and starts to bite on small text in screenshots.
    // BONSAI_VIS_MAX_PX overrides — the app exposes it as an image-detail setting.
    const char* mp = getenv("BONSAI_VIS_MAX_PX");
    const long cap_px = mp ? atol(mp) : 131072;
    long max_px = std::min(1003520L, cap_px);
    const long want_px = max_px;
    int rh = 0, rw = 0, M = 0;
    for (;;) {
        smart_resize(h, w, per, 56 * 56, max_px, &rh, &rw);
        M = (rh / cfg_.patch) * (rw / cfg_.patch);         // patches BEFORE the 2x2 merge
        const int qt = std::min(M, 256);
        const double need = ((double)M * H * 4) * 6 + (double)M * 3 * H * 4 +
                            (double)M * FF * 4 + (double)NH * qt * M * 4;
        if (need <= avail || max_px <= 56 * 56 * 4) {
            fprintf(stderr, "[vis] %d patches (%dx%d) -> %d tokens, scratch %.0f MB of %.0f MB\n",
                    M, rh, rw, M / (cfg_.merge * cfg_.merge), need / 1048576.0, avail / 1048576.0);
            // Downscaling is a quality decision made silently on the user's behalf, and a heavily
            // clamped image still produces a fluent, confident, WRONG description rather than any
            // visible error. Say so out loud: this clamp once reduced a 320x224 test image to 96x64
            // and the only symptom was the model describing a different picture.
            // Only warn when MEMORY forced a further cut — the quality cap above is deliberate, and
            // warning about it every image would train the reader to ignore the line that matters.
            if (max_px < want_px)
                fprintf(stderr, "[vis] WARNING: image clamped to %ld px (wanted %ld) to fit %.0f MB "
                                "— detail will be lost\n", max_px, want_px, avail / 1048576.0);
            fflush(stderr);
            break;
        }
        max_px = (long)(max_px * 0.7);                      // step down and re-fit
    }
    *gh = rh / per; *gw = rw / per;

    cl_command_queue q = ocl_.queue();
    auto buf = [&](size_t n_elems) {
        cl_int e; cl_mem b = clCreateBuffer(ocl_.context(), CL_MEM_READ_WRITE, n_elems * ES_, nullptr, &e);
        VCHECK(e, "vision scratch"); return b;
    };
    auto run = [&](cl_kernel k, size_t gws) {
        size_t g = (gws + 63) / 64 * 64;
        VCHECK(clEnqueueNDRangeKernel(q, k, 1, nullptr, &g, nullptr, 0, nullptr, nullptr), "vis kernel");
    };
    auto arg = [&](cl_kernel k, int i, size_t sz, const void* v) {
        VCHECK(clSetKernelArg(k, i, sz, v), "vis arg");
    };

    cl_mem hid = buf((size_t)M * H), nx = buf((size_t)M * H);
    cl_mem qkv = buf((size_t)M * 3 * H), tmp = buf((size_t)M * H), ffb = buf((size_t)M * FF);
    cl_mem qh = buf((size_t)M * H), kh = buf((size_t)M * H), vh = buf((size_t)M * H);
    // Attention: attn_qb takes 8 (or 4) query rows per work-group while their probability rows fit in
    // local memory; past that the one-row fused kernel, and past THAT the 3-kernel version, tiled over
    // QT query rows so its score buffer is H * QT * M rather than H * M * M.
    auto qb_need = [&](int qb) { return ((size_t)qb * M + (size_t)qb * HD + (size_t)qb * 64) * 4 + 256; };
    int QB = qb_need(8) <= local_mem_ ? 8 : qb_need(4) <= local_mem_ ? 4 : 0;
    bool fused_attn = ((size_t)M + 64 + HD) * 4 + 256 <= local_mem_;
    // Default: attention as two GEMMs through gemm_ex (needs M % TN == 0; M is a multiple of 4).
    bool gemm_attn = M % gtn_ == 0;
    if (const char* fa = getenv("BONSAI_VIS_ATTN")) {   // test hook: force another path (qb8, qb4, row, tiled)
        const std::string f = fa;
        gemm_attn = false;
        if (f == "qb4" && QB) QB = 4;
        if (f == "row" || f == "tiled") QB = 0;
        if (f == "tiled") fused_attn = false;
    }
    const int QT = std::min(M, 256);
    // Scores for HB heads at a time: S float [HB][M][M], P storage_t, bounded to ~64 MB of S.
    const int HB = std::max(1, std::min(NH, (int)((64u << 20) / ((size_t)M * M * 4))));
    fprintf(stderr, "[vis] attention: %s (local %zu KB)\n",
            gemm_attn ? "two GEMMs" : QB ? (QB == 8 ? "8 rows/group" : "4 rows/group") : fused_attn ? "1 row/group" : "3-kernel tiled",
            local_mem_ / 1024);
    cl_mem sc = (gemm_attn || QB || fused_attn) ? nullptr : buf((size_t)NH * QT * M);
    cl_mem kt = nullptr, vt = nullptr, sf = nullptr, pp = nullptr;
    if (gemm_attn) {
        cl_int e;
        kt = clCreateBuffer(ocl_.context(), CL_MEM_READ_WRITE, (size_t)M * H * 2, nullptr, &e); VCHECK(e, "kt");
        vt = clCreateBuffer(ocl_.context(), CL_MEM_READ_WRITE, (size_t)M * H * 2, nullptr, &e); VCHECK(e, "vt");
        sf = clCreateBuffer(ocl_.context(), CL_MEM_READ_WRITE, (size_t)HB * M * M * 4, nullptr, &e); VCHECK(e, "scores");
        pp = buf((size_t)HB * M * M);
    }

    auto now = [] { return std::chrono::duration<double>(
                        std::chrono::steady_clock::now().time_since_epoch()).count(); };
    const double t_pre0 = now();
    make_rope(*gh, *gw);
    patch_embed(rgb, h, w, rh, rw, M, hid);    // pixels -> [M, H], + position embeddings
    clFinish(q);
    fprintf(stderr, "[vis] resize+patch_embed %.2fs\n", now() - t_pre0);

    probe("patch_embed", hid, (size_t)M * H);
    const float scale = 1.0f / std::sqrt((float)HD);
    // BONSAI_VIS_PROFILE=1 drains the queue after every stage to attribute time to upload / gemm /
    // attention / the rest. It serialises the pipeline, so the total is slower than a normal run.
    const bool prof = getenv("BONSAI_VIS_PROFILE") != nullptr;
    double p_up = 0, p_gemm = 0, p_attn = 0, p_misc = 0, t_mark = now(), t_host_up = 0;
    auto mark = [&](double& bucket) {
        if (!prof) return;
        clFinish(q);
        const double t = now(); bucket += t - t_mark; t_mark = t;
    };
    // The host never waits for a block: block i+1's weights are copied (from the mapped file) while the GPU
    // runs block i, and expanded on the GPU after it (the queue is in order, so the shared w_* buffers are
    // safe to refill). The only wait keeps raw copies from running more than two blocks ahead.
    std::vector<cl_event> done(cfg_.depth, nullptr);
    const double t_enc0 = now();
    for (int i = 0; i < cfg_.depth; ++i) {
        if (i >= 2) { clWaitForEvents(1, &done[i - 2]); clReleaseEvent(done[i - 2]); done[i - 2] = nullptr; }
        const double tu0 = now();
        const std::string pfx = "v.blk." + std::to_string(i) + ".";
        upload_wt(pfx + "attn_qkv.weight", w_qkv_);
        upload_wt(pfx + "attn_out.weight", w_out_);
        upload_wt(pfx + "ffn_up.weight", w_fc1_);
        upload_wt(pfx + "ffn_down.weight", w_fc2_);
        t_host_up += now() - tu0;
        if (prof) t_mark = tu0;
        mark(p_up);
        const Small& b = small_[i];
        // --- attention ---
        arg(k_ln_, 0, sizeof(cl_mem), &hid);   arg(k_ln_, 1, sizeof(cl_mem), &b.ln1_w);
        arg(k_ln_, 2, sizeof(cl_mem), &b.ln1_b); arg(k_ln_, 3, sizeof(cl_mem), &nx);
        arg(k_ln_, 4, sizeof(int), &M); arg(k_ln_, 5, sizeof(int), &H);
        arg(k_ln_, 6, sizeof(float), &cfg_.eps);
        run(k_ln_, (size_t)M);
        mark(p_misc);
        gemm(M, 3 * H, H, nx, w_qkv_, b.qkv_b, qkv, 0);
        mark(p_gemm);

        // rope on q and k IN PLACE, before the split: row stride is 3H, q at 0 and k at H.
        const int stride3 = 3 * H;
        for (int off : {0, H}) {
            arg(k_rope_, 0, sizeof(cl_mem), &qkv);   arg(k_rope_, 1, sizeof(cl_mem), &cos_);
            arg(k_rope_, 2, sizeof(cl_mem), &sin_);  arg(k_rope_, 3, sizeof(int), &M);
            arg(k_rope_, 4, sizeof(int), &NH);       arg(k_rope_, 5, sizeof(int), &HD);
            arg(k_rope_, 6, sizeof(int), &stride3);  arg(k_rope_, 7, sizeof(int), &off);
            run(k_rope_, (size_t)M * NH * (HD / 2));
        }
        if (gemm_attn) {
            arg(k_qkv_split_t_, 0, sizeof(cl_mem), &qkv); arg(k_qkv_split_t_, 1, sizeof(cl_mem), &qh);
            arg(k_qkv_split_t_, 2, sizeof(cl_mem), &kt);  arg(k_qkv_split_t_, 3, sizeof(cl_mem), &vt);
            arg(k_qkv_split_t_, 4, sizeof(int), &M); arg(k_qkv_split_t_, 5, sizeof(int), &NH);
            arg(k_qkv_split_t_, 6, sizeof(int), &HD); arg(k_qkv_split_t_, 7, sizeof(float), &scale);
            run(k_qkv_split_t_, (size_t)M * H);
        } else {
            arg(k_qkv_split_, 0, sizeof(cl_mem), &qkv); arg(k_qkv_split_, 1, sizeof(cl_mem), &qh);
            arg(k_qkv_split_, 2, sizeof(cl_mem), &kh);  arg(k_qkv_split_, 3, sizeof(cl_mem), &vh);
            arg(k_qkv_split_, 4, sizeof(int), &M); arg(k_qkv_split_, 5, sizeof(int), &NH);
            arg(k_qkv_split_, 6, sizeof(int), &HD);
            run(k_qkv_split_, (size_t)M * H);
        }
        mark(p_misc);

        // NON-causal (no mask).
        if (gemm_attn) {
            for (int h0 = 0; h0 < NH; h0 += HB) {
                const int hb = std::min(HB, NH - h0);
                // S[h] = Q[h] . K[h]^T   (Q pre-scaled; float out)
                gemm_ex(true, M, M, HD, qh, kt, qh, sf, 4, M, h0 * M * HD, h0 * HD * M, 0, M * HD, HD * M, M * M, hb);
                arg(k_softmax_rows_, 0, sizeof(cl_mem), &sf); arg(k_softmax_rows_, 1, sizeof(cl_mem), &pp);
                arg(k_softmax_rows_, 2, sizeof(int), &M);
                const size_t WG = 64, gws = (size_t)hb * M * WG;
                VCHECK(clEnqueueNDRangeKernel(q, k_softmax_rows_, 1, nullptr, &gws, &WG, 0, nullptr, nullptr), "softmax");
                // ctx[:, h*hd .. ] = P[h] . V[h]   (written straight into token-major [M, H*hd])
                gemm_ex(false, M, HD, M, pp, vt, qh, tmp, 4, H, 0, h0 * M * HD, h0 * HD, M * M, M * HD, HD, hb);
            }
        } else if (QB) {
            cl_kernel ka = QB == 8 ? k_attn_qb8_ : k_attn_qb4_;
            arg(ka, 0, sizeof(cl_mem), &qh); arg(ka, 1, sizeof(cl_mem), &kh);
            arg(ka, 2, sizeof(cl_mem), &vh); arg(ka, 3, sizeof(cl_mem), &tmp);
            arg(ka, 4, (size_t)QB * M * 4, nullptr);       // __local p[QB][M]
            arg(ka, 5, (size_t)QB * HD * 4, nullptr);      // __local qs[QB][hd]
            arg(ka, 6, (size_t)QB * 64 * 4, nullptr);      // __local red[QB][64]
            arg(ka, 7, sizeof(int), &NH); arg(ka, 8, sizeof(int), &M);
            arg(ka, 9, sizeof(int), &HD); arg(ka, 10, sizeof(float), &scale);
            const size_t WG = 64, gws = (size_t)NH * ((M + QB - 1) / QB) * WG;
            VCHECK(clEnqueueNDRangeKernel(q, ka, 1, nullptr, &gws, &WG, 0, nullptr, nullptr), "attn_qb");
        } else for (int q0 = 0; q0 < M; q0 += QT) {
            const int qn = std::min(QT, M - q0);
            if (fused_attn) {
                const size_t WG = 64;
                arg(k_attn_fused_, 0, sizeof(cl_mem), &qh);
                arg(k_attn_fused_, 1, sizeof(cl_mem), &kh);
                arg(k_attn_fused_, 2, sizeof(cl_mem), &vh);
                arg(k_attn_fused_, 3, sizeof(cl_mem), &tmp);
                arg(k_attn_fused_, 4, (size_t)M * 4, nullptr);     // __local p[M]
                arg(k_attn_fused_, 5, WG * 4, nullptr);            // __local red[WG]
                arg(k_attn_fused_, 6, (size_t)HD * 4, nullptr);    // __local qs[hd]
                arg(k_attn_fused_, 7, sizeof(int), &NH);
                arg(k_attn_fused_, 8, sizeof(int), &M);
                arg(k_attn_fused_, 9, sizeof(int), &HD);
                arg(k_attn_fused_, 10, sizeof(float), &scale);
                arg(k_attn_fused_, 11, sizeof(int), &q0);
                arg(k_attn_fused_, 12, sizeof(int), &qn);
                const size_t gws = (size_t)NH * qn * WG;
                VCHECK(clEnqueueNDRangeKernel(q, k_attn_fused_, 1, nullptr, &gws, &WG,
                                              0, nullptr, nullptr), "attn_fused");
                continue;
            }
            arg(k_scores_t_, 0, sizeof(cl_mem), &qh); arg(k_scores_t_, 1, sizeof(cl_mem), &kh);
            arg(k_scores_t_, 2, sizeof(cl_mem), &sc); arg(k_scores_t_, 3, sizeof(int), &NH);
            arg(k_scores_t_, 4, sizeof(int), &M);     arg(k_scores_t_, 5, sizeof(int), &HD);
            arg(k_scores_t_, 6, sizeof(float), &scale);
            arg(k_scores_t_, 7, sizeof(int), &q0);    arg(k_scores_t_, 8, sizeof(int), &qn);
            run(k_scores_t_, (size_t)NH * qn * M);

            arg(k_softmax_t_, 0, sizeof(cl_mem), &sc); arg(k_softmax_t_, 1, sizeof(int), &NH);
            arg(k_softmax_t_, 2, sizeof(int), &M);     arg(k_softmax_t_, 3, sizeof(int), &qn);
            run(k_softmax_t_, (size_t)NH * qn);

            arg(k_context_t_, 0, sizeof(cl_mem), &sc);  arg(k_context_t_, 1, sizeof(cl_mem), &vh);
            arg(k_context_t_, 2, sizeof(cl_mem), &tmp); arg(k_context_t_, 3, sizeof(int), &NH);
            arg(k_context_t_, 4, sizeof(int), &M);      arg(k_context_t_, 5, sizeof(int), &HD);
            arg(k_context_t_, 6, sizeof(int), &q0);     arg(k_context_t_, 7, sizeof(int), &qn);
            run(k_context_t_, (size_t)qn * H);
        }
        mark(p_attn);

        gemm(M, H, H, tmp, w_out_, b.out_b, nx, 0);
        mark(p_gemm);
        arg(k_add_, 0, sizeof(cl_mem), &hid); arg(k_add_, 1, sizeof(cl_mem), &nx);
        arg(k_add_, 2, sizeof(cl_mem), &hid); { int n = M * H; arg(k_add_, 3, sizeof(int), &n); }
        run(k_add_, (size_t)M * H);

        // --- MLP: fc2(gelu_TANH(fc1(x))). The tanh form, not the merger's erf form. ---
        arg(k_ln_, 0, sizeof(cl_mem), &hid);   arg(k_ln_, 1, sizeof(cl_mem), &b.ln2_w);
        arg(k_ln_, 2, sizeof(cl_mem), &b.ln2_b); arg(k_ln_, 3, sizeof(cl_mem), &nx);
        arg(k_ln_, 4, sizeof(int), &M); arg(k_ln_, 5, sizeof(int), &H);
        arg(k_ln_, 6, sizeof(float), &cfg_.eps);
        run(k_ln_, (size_t)M);
        mark(p_misc);
        gemm(M, FF, H, nx, w_fc1_, b.fc1_b, ffb, 1);     // + bias, GELU (tanh form)
        gemm(M, H, FF, ffb, w_fc2_, b.fc2_b, nx, 0);
        mark(p_gemm);
        arg(k_add_, 0, sizeof(cl_mem), &hid); arg(k_add_, 1, sizeof(cl_mem), &nx);
        arg(k_add_, 2, sizeof(cl_mem), &hid); { int n = M * H; arg(k_add_, 3, sizeof(int), &n); }
        run(k_add_, (size_t)M * H);
        mark(p_misc);
        VCHECK(clEnqueueMarkerWithWaitList(q, 0, nullptr, &done[i]), "block marker");
        clFlush(q);
        // Every block when dumping — the drift is gradual, so the first block that diverges is only
        // visible if all of them are recorded.
        if (getenv("VIS_DUMP_DIR") || i == 0 || i == 13 || i == cfg_.depth - 1) {
            char t[24]; snprintf(t, sizeof(t), "blk%02d", i);
            probe(t, hid, (size_t)M * H);
        }
    }
    clFinish(q);
    for (cl_event& e : done) if (e) { clReleaseEvent(e); e = nullptr; }
    if (prof)
        fprintf(stderr, "[vis] profile: upload %.2fs gemm %.2fs attention %.2fs other %.2fs\n",
                p_up, p_gemm, p_attn, p_misc);
    const double t_up = prof ? p_up : t_host_up, t_cmp = (now() - t_enc0) - t_up;
    const double t_blocks = now() - t_enc0;
    const double t_mg0 = now();
    merge_and_project(hid, M, out);
    timing_.merger = now() - t_mg0;
    timing_.total = t_blocks + timing_.merger;
    timing_.upload = t_up;
    timing_.compute = t_cmp;
    timing_.patches = M;
    fprintf(stderr, "[vis] encode %.2fs = blocks %.2fs (host weight copies %.2fs, overlapped) + merger %.2fs "
                    "(%d patches, %d blocks)\n",
            timing_.total, t_blocks, t_up, timing_.merger, M, cfg_.depth);
    fflush(stderr);
    for (cl_mem b : {hid, nx, qkv, tmp, ffb, qh, kh, vh, sc, kt, vt, sf, pp}) if (b) clReleaseMemObject(b);
}

long VisionModel::token_count(int h, int w) const {
    VisionMeta vm;
    vm.patch = cfg_.patch; vm.merge = cfg_.merge;
    int oh, ow;
    // Must use the SAME cap encode() does, or the caller budgets prefill for a token count the tower
    // will never produce.
    const char* mp = getenv("BONSAI_VIS_MAX_PX");
    smart_resize(h, w, cfg_.patch * cfg_.merge, 56 * 56,
                 std::min(1003520L, mp ? atol(mp) : 131072L), &oh, &ow);
    return vision_token_count(oh, ow, vm);
}

#endif  // BONSAI_VISION
