// Ternary-Bonsai-2.5-27B (llama.cpp arch qwen35, Q2_0) on an Adreno GPU: hand-written OpenCL runtime.
// Forward pass follows llama.cpp b11556 src/models/qwen35.cpp; see kernels.cl for the per-op sources.
#define CL_TARGET_OPENCL_VERSION 300
#define CL_USE_DEPRECATED_OPENCL_1_2_APIS
#include <CL/cl.h>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include <array>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <mutex>

#include "tokenizer.h"
#include "opencl_context.h"
#include "vision_model.h"
#include "load_image.h"
#include "nnopt_grammar.h"   // src/common: constrained decoding shared with the other text engines

static const int kMaxCtx = 16384;  // longest context (KV 64 KB/token -> 1 GB at 16384)
static std::string g_cl_opts;   // build options of kernels.cl (BONSAI_ATTN_BENCH builds variants with them)
// decode (T = 1) attention: attn_dec5 (v5, default: g_dec 2), attn_dec (v4: BONSAI_ATTN_DEC=v4) or
// attn_split_q1 (v3: BONSAI_ATTN_DEC=v3). attn_dec's
// positions per lane (AD_TM, BONSAI_AD_TM 1/2/4) and q source (AD_QG, BONSAI_AD_QG 0 local / 1 global) are
// build defines; BONSAI_DEC_SPLITS caps its split count (a decode step only uses token row 0 of the
// partial buffers, so up to TB * kMaxSplits fit).
static int g_dec = 2, g_ad_tm = 2, g_ad_qg = 0, g_dec_splits = 32;   // splits cap: <= TB * kMaxSplits
static const int TB = 8;    // prefill batch (tq_gemm's TB, passed to the kernels as -DTB)
static double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
static void die(const char * fmt, const char * a = "", int b = 0) {
    fprintf(stderr, fmt, a, b);
    fprintf(stderr, "\n");
    exit(1);
}
#define CK(x) do { cl_int e_ = (x); if (e_ != CL_SUCCESS) { fprintf(stderr, "OpenCL error %d at %s:%d: %s\n", e_, __FILE__, __LINE__, #x); exit(1); } } while (0)

static std::string read_file(const std::string & p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) die("cannot read %s", p.c_str());
    std::stringstream ss; ss << f.rdbuf(); return ss.str();
}

// ------------------------------------------------------------------ minimal JSON reader (model header, score input)
struct JVal {
    enum T { NUL, NUM, STR, BOOL, ARR, OBJ } t = NUL;
    double num = 0; std::string str; bool b = false;
    std::vector<JVal> arr; std::map<std::string, JVal> obj;
    const JVal & operator[](const std::string & k) const {
        static JVal nul; auto it = obj.find(k); return it == obj.end() ? nul : it->second;
    }
    bool has(const std::string & k) const { return obj.count(k) > 0; }
};
struct JParser {
    const char * p; const char * e;
    void ws() { while (p < e && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) ++p; }
    JVal parse() {
        ws(); JVal v;
        if (p >= e) die("json: unexpected end");
        if (*p == '{') {
            v.t = JVal::OBJ; ++p; ws();
            if (*p == '}') { ++p; return v; }
            while (true) {
                ws(); JVal k = parse(); ws(); if (*p != ':') die("json: expected :"); ++p;
                v.obj[k.str] = parse(); ws();
                if (*p == ',') { ++p; continue; }
                if (*p == '}') { ++p; break; }
                die("json: expected , or }");
            }
        } else if (*p == '[') {
            v.t = JVal::ARR; ++p; ws();
            if (*p == ']') { ++p; return v; }
            while (true) {
                v.arr.push_back(parse()); ws();
                if (*p == ',') { ++p; continue; }
                if (*p == ']') { ++p; break; }
                die("json: expected , or ]");
            }
        } else if (*p == '"') {
            v.t = JVal::STR; ++p;
            while (p < e && *p != '"') {
                if (*p == '\\') { ++p; char c = *p++; if (c == 'n') v.str += '\n'; else if (c == 't') v.str += '\t'; else if (c == 'u') { p += 4; v.str += '?'; } else v.str += c; }
                else v.str += *p++;
            }
            ++p;
        } else if (!strncmp(p, "true", 4)) { v.t = JVal::BOOL; v.b = true; p += 4; }
        else if (!strncmp(p, "false", 5)) { v.t = JVal::BOOL; p += 5; }
        else if (!strncmp(p, "null", 4)) { p += 4; }
        else { v.t = JVal::NUM; char * q; v.num = strtod(p, &q); if (q == p) die("json: bad value"); p = q; }
        return v;
    }
};
static JVal parse_json(const std::string & s) { JParser jp{s.data(), s.data() + s.size()}; return jp.parse(); }

static std::string json_str(const std::string & s) {
    std::string o = "\"";
    for (unsigned char c : s) {
        if (c == '"') o += "\\\""; else if (c == '\\') o += "\\\\";
        else if (c == '\n') o += "\\n"; else if (c == '\r') o += "\\r"; else if (c == '\t') o += "\\t";
        else if (c < 0x20) { char b[8]; snprintf(b, sizeof b, "\\u%04x", c); o += b; }
        else o += (char)c;
    }
    return o + "\"";
}

// out.json text: invalid UTF-8 -> U+FFFD, a character left incomplete at the end is cut
static std::string sanitize_utf8(const std::string & s) {
    std::string o; size_t i = 0, n = s.size();
    while (i < n) {
        unsigned char c = s[i];
        int len = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 0;
        if (len == 0) { o += "\xEF\xBF\xBD"; i++; continue; }
        if (i + len > n) {
            bool prefix_ok = true;
            for (size_t k = i + 1; k < n; k++) if ((s[k] & 0xC0) != 0x80) prefix_ok = false;
            if (prefix_ok) break;
            o += "\xEF\xBF\xBD"; i++; continue;
        }
        bool ok = true;
        for (int k = 1; k < len; k++) if ((s[i + k] & 0xC0) != 0x80) ok = false;
        if (!ok) { o += "\xEF\xBF\xBD"; i++; continue; }
        o.append(s, i, len); i += len;
    }
    return o;
}

// ------------------------------------------------------------------ OpenCL state
struct CL {
    cl_platform_id plat; cl_device_id dev; cl_context ctx; cl_command_queue q;
    cl_program prog;
    std::map<std::string, cl_kernel> k;
    size_t max_alloc = 0;
};
static CL cl;

static size_t g_buf_bytes = 0;   // every buffer this file allocates (weights, KV, activations, MTP), for the log
static cl_mem make_buf(size_t bytes, cl_mem_flags fl = CL_MEM_READ_WRITE) {
    g_buf_bytes += bytes;
    cl_int err; cl_mem m = clCreateBuffer(cl.ctx, fl, bytes, nullptr, &err);
    if (err != CL_SUCCESS) { fprintf(stderr, "clCreateBuffer(%zu) failed %d\n", bytes, err); exit(1); }
    return m;
}

static uint64_t fnv(const std::string & s, uint64_t h = 1469598103934665603ull) {
    for (unsigned char c : s) { h ^= c; h *= 1099511628211ull; }
    return h;
}

static void init_cl(const std::string & src, const std::string & cache_dir) {
    cl_uint np = 0;
    CK(clGetPlatformIDs(1, &cl.plat, &np));
    CK(clGetDeviceIDs(cl.plat, CL_DEVICE_TYPE_GPU, 1, &cl.dev, nullptr));
    char name[256] = {}, drv[256] = {};
    clGetDeviceInfo(cl.dev, CL_DEVICE_NAME, sizeof name, name, nullptr);
    clGetDeviceInfo(cl.dev, CL_DRIVER_VERSION, sizeof drv, drv, nullptr);
    cl_ulong ma = 0; clGetDeviceInfo(cl.dev, CL_DEVICE_MAX_MEM_ALLOC_SIZE, sizeof ma, &ma, nullptr);
    cl_ulong gm = 0; clGetDeviceInfo(cl.dev, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof gm, &gm, nullptr);
    cl.max_alloc = ma;
    fprintf(stderr, "[cl] %s | %s | max alloc %llu MB\n", name, drv, (unsigned long long)(ma >> 20));
    fprintf(stderr, "[cl] global_mem_mb=%llu max_alloc_mb=%llu\n", (unsigned long long)(gm >> 20),
            (unsigned long long)(ma >> 20));
    cl_int err;
    cl.ctx = clCreateContext(nullptr, 1, &cl.dev, nullptr, nullptr, &err); CK(err);
    cl_command_queue_properties qp = getenv("NNOPT_PROFILE") ? CL_QUEUE_PROFILING_ENABLE : 0;
    cl.q = clCreateCommandQueue(cl.ctx, cl.dev, qp, &err); CK(err);

    cl_device_fp_config fpc = 0;
    clGetDeviceInfo(cl.dev, CL_DEVICE_SINGLE_FP_CONFIG, sizeof fpc, &fpc, nullptr);
    std::string opts = "-cl-std=CL2.0 -DTB=" + std::to_string(TB) + " -DAD_TM=" + std::to_string(g_ad_tm) +
                       " -DAD_QG=" + std::to_string(g_ad_qg);

    if (fpc & CL_FP_CORRECTLY_ROUNDED_DIVIDE_SQRT) opts += " -cl-fp32-correctly-rounded-divide-sqrt";
    // one program per kernel (the driver rejects the combined program, and registers are allocated per
    // program): kernels.cl is split at "//@@ program" lines, the part before the first one is a shared header
    g_cl_opts = opts;
    std::vector<std::string> parts;
    size_t pos = 0;
    while (true) {
        size_t m = src.find("//@@ program", pos);
        parts.push_back(src.substr(pos, m == std::string::npos ? std::string::npos : m - pos));
        if (m == std::string::npos) break;
        pos = m + 12;
    }
    mkdir(cache_dir.c_str(), 0755);   // binaries are cached here (and by the vision tower); EEXIST is fine
    double t0 = now_ms(); int n_src = 0;
    // a part marked "@@nt n1 n2 ..." is built once per token count n (-DNT=n; kernels named <name><n>)
    std::vector<std::pair<std::string, std::string>> builds;   // (source, extra options)
    for (size_t pi = 1; pi < parts.size(); ++pi) {
        const std::string & pt = parts[pi];
        if (pt.compare(0, 6, " @@nt ") == 0) {
            std::istringstream ns(pt.substr(6, pt.find('\n') - 6));
            const std::string body = pt.substr(pt.find('\n'));
            int n; while (ns >> n) builds.push_back({parts[0] + body, " -DNT=" + std::to_string(n)});
        } else builds.push_back({parts[0] + pt, ""});
    }
    for (size_t pi = 0; pi < builds.size(); ++pi) {
        const std::string & psrc = builds[pi].first;
        const std::string popts = opts + builds[pi].second;
        char key[64];
        snprintf(key, sizeof key, "%016llx", (unsigned long long)fnv(psrc + popts + name + drv));
        const std::string bin_path = cache_dir + "/k-" + key + ".bin";
        cl_program prog = nullptr;
        std::ifstream f(bin_path, std::ios::binary);
        if (f) {
            std::string bin((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
            const unsigned char * bp = (const unsigned char *)bin.data(); size_t bl = bin.size(); cl_int st;
            prog = clCreateProgramWithBinary(cl.ctx, 1, &cl.dev, &bl, &bp, &st, &err);
            if (err != CL_SUCCESS || st != CL_SUCCESS || clBuildProgram(prog, 1, &cl.dev, popts.c_str(), nullptr, nullptr) != CL_SUCCESS) {
                fprintf(stderr, "[cl] cached binary rejected, rebuilding from source\n");
                prog = nullptr;
            }
        }
        if (!prog) {
            const char * s = psrc.c_str(); size_t l = psrc.size();
            prog = clCreateProgramWithSource(cl.ctx, 1, &s, &l, &err); CK(err);
            err = clBuildProgram(prog, 1, &cl.dev, popts.c_str(), nullptr, nullptr);
            if (err != CL_SUCCESS) {
                size_t ll = 0; clGetProgramBuildInfo(prog, cl.dev, CL_PROGRAM_BUILD_LOG, 0, nullptr, &ll);
                std::string log(ll, 0); clGetProgramBuildInfo(prog, cl.dev, CL_PROGRAM_BUILD_LOG, ll, &log[0], nullptr);
                fprintf(stderr, "kernel build failed (%d) for program %zu:\n%s\n", err, pi, log.c_str()); exit(1);
            }
            ++n_src;
            size_t bs = 0; clGetProgramInfo(prog, CL_PROGRAM_BINARY_SIZES, sizeof bs, &bs, nullptr);
            std::vector<unsigned char> bin(bs); unsigned char * bp = bin.data();
            if (bs && clGetProgramInfo(prog, CL_PROGRAM_BINARIES, sizeof bp, &bp, nullptr) == CL_SUCCESS) {
                std::string tmp = bin_path + ".tmp";
                FILE * fo = fopen(tmp.c_str(), "wb");
                if (fo) { fwrite(bin.data(), 1, bs, fo); fclose(fo); rename(tmp.c_str(), bin_path.c_str()); }
            }
        }
        // By name, not clCreateKernelsInProgram: some libOpenCL.so shims (dlopened first) do not forward that
        // entry point.
        size_t nl = 0; CK(clGetProgramInfo(prog, CL_PROGRAM_KERNEL_NAMES, 0, nullptr, &nl));
        std::string names(nl, 0); CK(clGetProgramInfo(prog, CL_PROGRAM_KERNEL_NAMES, nl, &names[0], nullptr));
        names.resize(strlen(names.c_str()));
        for (size_t a = 0; a < names.size();) {
            size_t b = names.find(';', a); if (b == std::string::npos) b = names.size();
            const std::string kn = names.substr(a, b - a); a = b + 1;
            if (kn.empty()) continue;
            cl_int e; cl_kernel k = clCreateKernel(prog, kn.c_str(), &e); CK(e);
            cl.k[kn] = k;
        }
    }
    fprintf(stderr, "[cl] %zu programs ready in %.0f ms (%d built from source, %s)\n", builds.size(), now_ms() - t0, n_src, opts.c_str());
    for (const char * n : {"had_quant", "had_inv", "tq_gemv", "rmsnorm", "ab_proj", "conv_silu", "gdn_step", "rope",
                           "kv_store", "attn", "swiglu", "tq_reduce", "tq_gemm", "attn_split_q1", "attn_split_q2", "attn_split_q4", "attn_merge",
                           "attn_dec", "attn_dec5", "embed_inv", "argmax1", "argmax2", "tq_gemvn2", "tq_gemvn3", "tq_gemvn4",
                           "q4q_gemv1", "q4q_gemv2", "q4q_gemv3", "q4q_gemv4", "q4q_gemv8", "q8_quant", "mtp_concat"})
        if (!cl.k.count(n)) die("kernel %s missing from kernels.cl", n);
    for (const char * n : {"attn", "attn_split_q1", "attn_split_q2", "attn_split_q4", "attn_dec", "attn_dec5", "tq_gemv",
                           "tq_gemm", "tq_gemvn3", "q4q_gemv1", "q4q_gemv3", "gdn_step"}) {
        cl_ulong pm = 0, lm = 0;
        clGetKernelWorkGroupInfo(cl.k[n], cl.dev, CL_KERNEL_PRIVATE_MEM_SIZE, sizeof pm, &pm, nullptr);
        clGetKernelWorkGroupInfo(cl.k[n], cl.dev, CL_KERNEL_LOCAL_MEM_SIZE, sizeof lm, &lm, nullptr);
        fprintf(stderr, "[cl] %s: private %llu B, local %llu B\n", n, (unsigned long long)pm, (unsigned long long)lm);
    }
}

// kernel launch with typed arguments
template <typename T> static void set_arg(cl_kernel k, int i, const T & v) { CK(clSetKernelArg(k, i, sizeof(T), &v)); }
static void set_args(cl_kernel, int) {}
template <typename T, typename... R> static void set_args(cl_kernel k, int i, const T & v, const R &... r) {
    set_arg(k, i, v); set_args(k, i + 1, r...);
}
struct Prof { double ms = 0; int calls = 0; };
static std::map<std::string, Prof> g_prof;
static bool g_profile = false;
static int g_debug = 0;
// attention path: `attn` (exact, llama.cpp's op order) while the context is at most g_split_min positions,
// attn_split_q1/q4 + attn_merge (split, flash-decoding) above. BONSAI_ATTN_SPLIT_MIN moves the switch;
// BONSAI_ATTN=exact|split forces one (g_attn_force 1 / 2).
static int g_split_min = 512;    // S26+: split already beats exact at 1024 (8.1 vs 7.1 tok/s), equal at 128;
                                 // every golden / image check context is below 512, so those stay exact
static int g_attn_force = 0;
static int g_split_nq = 4;   // query tokens per attn_split work-group in a prefill batch (BONSAI_ATTN_NQ 2 or 4)
static const int kMaxSplits = 64;   // attn_split partial buffers hold this many splits per (token, head)
static int g_sk_groups = 2048;
static int g_pair = 1;   // paired matrices in one launch (NNOPT_PAIR=0: separate)
template <typename... A> static void launch(const char * name, size_t gsz, size_t lsz, const A &... a) {
    cl_kernel k = cl.k[name];
    set_args(k, 0, a...);
    size_t g = (gsz + lsz - 1) / lsz * lsz;
    cl_event ev = nullptr;
    CK(clEnqueueNDRangeKernel(cl.q, k, 1, nullptr, &g, &lsz, 0, nullptr, g_profile ? &ev : nullptr));
    if (g_debug) {
        double t = now_ms(); cl_int e = clFinish(cl.q);
        if (g_debug > 1 || e != CL_SUCCESS || now_ms() - t > 50) fprintf(stderr, "[dbg] %s g=%zu l=%zu %.2f ms err %d\n", name, g, lsz, now_ms() - t, e);
        if (e != CL_SUCCESS) exit(1);
    }
    if (g_profile) {
        clWaitForEvents(1, &ev);
        cl_ulong t0, t1;
        clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, sizeof t0, &t0, nullptr);
        clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, sizeof t1, &t1, nullptr);
        Prof & p = g_prof[name]; p.ms += (t1 - t0) * 1e-6; p.calls++;
        clReleaseEvent(ev);
    }
}

// 2D launch (dim 1 = token rows, local size 1 there)
template <typename... A> static void launch2(const char * name, size_t gsz, size_t rows, size_t lsz, const A &... a) {
    cl_kernel k = cl.k[name];
    set_args(k, 0, a...);
    size_t g[2] = {(gsz + lsz - 1) / lsz * lsz, rows}, l[2] = {lsz, 1};
    cl_event ev = nullptr;
    CK(clEnqueueNDRangeKernel(cl.q, k, 2, nullptr, g, l, 0, nullptr, g_profile ? &ev : nullptr));
    if (g_debug) { double t = now_ms(); CK(clFinish(cl.q)); if (g_debug > 1) fprintf(stderr, "[dbg] %s %zux%zu %.3f ms\n", name, g[0], rows, now_ms() - t); }
    if (g_profile) {
        clWaitForEvents(1, &ev);
        cl_ulong t0, t1;
        clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, sizeof t0, &t0, nullptr);
        clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, sizeof t1, &t1, nullptr);
        Prof & p = g_prof[name]; p.ms += (t1 - t0) * 1e-6; p.calls++;
        clReleaseEvent(ev);
    }
}

// ------------------------------------------------------------------ model
struct Tensor { cl_mem buf = nullptr; size_t off = 0; size_t file_off = 0; size_t nbytes = 0; bool tq = false, q4 = false;
                int K = 0, N = 0; int fd = -1; };

struct Model {
    int n_layer, n_mtp = 0, n_embd, n_ff, n_head, n_head_kv, head_dim, n_rot, vocab, interval;
    int ssm_state, ssm_groups, ssm_dt_rank, ssm_inner, conv_k;
    float eps, rope_base;
    int rope_sections[4] = {0, 0, 0, 0};
    int sb = 60;   // bytes per ternary superblock in model.tqb: 60 (TQB1, 4 fp16 scales) or 56 (TQB2, 2 scales)
    std::map<std::string, Tensor> t;
    std::vector<cl_mem> chunks;
    size_t gpu_bytes = 0;
    int fd = -1; const uint8_t * map = nullptr; size_t map_size = 0; size_t base = 0;
    const Tensor & get(const std::string & n) const {
        auto it = t.find(n); if (it == t.end()) die("missing tensor %s", n.c_str()); return it->second;
    }
    bool has(const std::string & n) const { return t.count(n) != 0; }
    bool recurrent(int il) const { return (il + 1) % interval != 0; }
};
static Model M;

// Device layout of a ternary matrix: 56-byte superblocks (14 uints: 12 main, 1 tail, 1 = the two fp16
// scales, one per 128 weights), stored superblock-major as uint4/uint2 planes: superblock s of row r ->
// uint4 planes [s*14N + p*4N + 4r] (p = 0..2) and the uint2 plane [s*14N + 12N + 2r] (LOAD_SB in kernels.cl).
// From a TQB1 file (60-byte superblocks: 4 fp16 scales) the scale pairs are checked equal and folded.
static size_t tq_dev_bytes(const Tensor & T) { return (size_t)T.N * (T.K / 256) * 56; }
static void tq_relayout(const uint32_t * src, uint32_t * dst, size_t N, size_t S, int sbu, const char * name) {
    const int nth = 8;
    std::vector<std::thread> th;
    std::atomic<bool> bad{false};
    for (int t = 0; t < nth; ++t)
        th.emplace_back([&, t]() {
            for (size_t r0 = (size_t)t * 64; r0 < N; r0 += (size_t)nth * 64)
                for (size_t s = 0; s < S; ++s) {
                    uint32_t * d = dst + s * 14 * N;
                    for (size_t r = r0; r < std::min(N, r0 + 64); ++r) {
                        const uint32_t * q = src + (r * S + s) * sbu;
                        for (int c = 0; c < 12; ++c) d[(c >> 2) * 4 * N + 4 * r + (c & 3)] = q[c];
                        d[12 * N + 2 * r] = q[12];
                        if (sbu == 15) {
                            if ((q[13] & 0xFFFF) != (q[13] >> 16) || (q[14] & 0xFFFF) != (q[14] >> 16)) bad = true;
                            d[12 * N + 2 * r + 1] = (q[13] & 0xFFFFu) | (q[14] << 16);
                        } else d[12 * N + 2 * r + 1] = q[13];
                    }
                }
        });
    for (auto & x : th) x.join();
    if (bad) die("%s: Q2_0 scales of blocks 2j and 2j+1 differ (the 56-byte layout needs them equal)", name);
}
// the packed embedding row of token id in the 56-byte superblock layout (row-major), from the file's rows
static void embed_row56(int id, uint8_t * out) {
    const Tensor & E = M.get("token_embd.weight");
    const uint8_t * r = M.map + E.file_off + (size_t)id * (M.n_embd / 256) * M.sb;
    for (int s = 0; s < M.n_embd / 256; ++s) {
        const uint8_t * p = r + s * M.sb; uint8_t * o = out + s * 56;
        memcpy(o, p, 52);
        if (M.sb == 60) { memcpy(o + 52, p + 52, 2); memcpy(o + 54, p + 56, 2); } else memcpy(o + 52, p + 52, 4);
    }
}

// Load the tensors of a .tqb file (model.tqb, or the optional MTP draft head) into device buffers of <= 1 GB.
// main: the file that defines the model (header shape keys, token_embd for the host lookup, kept mapped).
static void load_tqb(const std::string & path, bool main) {
    const int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) die("cannot open %s", path.c_str());
    struct stat st; fstat(fd, &st);
    const uint8_t * map = (const uint8_t *)mmap(nullptr, st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    if (map == MAP_FAILED) die("mmap failed");
    int sb;
    if (!memcmp(map, "TQB1", 4)) sb = 60; else if (!memcmp(map, "TQB2", 4)) sb = 56; else die("bad model file %s", path.c_str());
    uint64_t hl; memcpy(&hl, map + 4, 8);
    JVal h = parse_json(std::string((const char *)map + 12, hl));
    const size_t base = (12 + hl + 4095) / 4096 * 4096;
    if (main) {
        M.fd = fd; M.map = map; M.map_size = st.st_size; M.base = base; M.sb = sb;
        M.n_layer = (int)h["n_layer"].num; M.n_embd = (int)h["n_embd"].num; M.n_ff = (int)h["n_ff"].num;
        M.n_head = (int)h["n_head"].num; M.n_head_kv = (int)h["n_head_kv"].num; M.head_dim = (int)h["head_dim"].num;
        M.n_rot = (int)h["n_rot"].num; M.vocab = (int)h["vocab"].num; M.interval = (int)h["full_attn_interval"].num;
        M.ssm_state = (int)h["ssm_state"].num; M.ssm_groups = (int)h["ssm_groups"].num;
        M.ssm_dt_rank = (int)h["ssm_dt_rank"].num; M.ssm_inner = (int)h["ssm_inner"].num; M.conv_k = (int)h["ssm_conv"].num;
        M.eps = (float)h["eps"].num; M.rope_base = (float)h["rope_base"].num;
        for (size_t i = 0; i < 4 && i < h["rope_sections"].arr.size(); ++i) M.rope_sections[i] = (int)h["rope_sections"].arr[i].num;
        if (M.n_embd != 5120 || M.head_dim != 256 || M.n_rot != 64 || M.ssm_state != 128 || M.ssm_groups != 16 ||
            M.ssm_dt_rank != 48 || M.n_head != 24 || M.n_head_kv != 4 || M.conv_k != 4 || (int)h["hadamard_block"].num != 1024)
            die("model shape differs from what the kernels are written for");
    } else {
        if (!h.obj.count("n_mtp") || (int)h["n_mtp"].num < 1) die("%s has no MTP layer", path.c_str());
        if ((int)h["n_layer"].num != M.n_layer) die("%s is for a different model", path.c_str());
        M.n_mtp = (int)h["n_mtp"].num;
    }
    std::vector<std::pair<size_t, std::string>> order;
    for (auto & kv : h["tensors"].obj) {
        Tensor T; const JVal & e = kv.second;
        T.file_off = base + (size_t)e["offset"].num; T.nbytes = (size_t)e["nbytes"].num; T.fd = fd;
        T.tq = e["type"].str == "tq"; T.q4 = e["type"].str == "q4";
        T.K = (int)e["ne"].arr[0].num; T.N = e["ne"].arr.size() > 1 ? (int)e["ne"].arr[1].num : 1;
        if (T.tq && (size_t)T.N * (T.K / 256) * sb != T.nbytes) die("unexpected size of %s", kv.first.c_str());
        M.t[kv.first] = T;
        if (kv.first != "token_embd.weight") order.push_back({T.file_off, kv.first});   // embedding rows: host lookup
    }
    std::sort(order.begin(), order.end());
    auto dev_bytes = [&](const Tensor & T) { return ((T.tq ? tq_dev_bytes(T) : T.nbytes) + 4095) / 4096 * 4096; };
    // pack tensors into device buffers of at most 1 GB (and the device's max allocation)
    const size_t limit = std::min<size_t>(cl.max_alloc, (size_t)1 << 30);
    size_t i = 0; double t0 = now_ms(); size_t total = 0;
    std::vector<uint32_t> tmp;
    while (i < order.size()) {
        size_t sz = 0, j = i;
        while (j < order.size() && sz + dev_bytes(M.t[order[j].second]) <= limit) sz += dev_bytes(M.t[order[j++].second]);
        if (j == i) die("tensor %s too large for one buffer", order[i].second.c_str());
        cl_mem b = make_buf(sz, CL_MEM_READ_ONLY | CL_MEM_ALLOC_HOST_PTR);
        cl_int err;
        uint8_t * p = (uint8_t *)clEnqueueMapBuffer(cl.q, b, CL_TRUE, CL_MAP_WRITE_INVALIDATE_REGION, 0, sz, 0, nullptr, nullptr, &err); CK(err);
        size_t off = 0;
        for (size_t k = i; k < j; ++k) {
            Tensor & T = M.t[order[k].second];
            uint8_t * dst = p + off;
            uint8_t * rd = dst;
            if (T.tq) { tmp.resize(T.nbytes / 4); rd = (uint8_t *)tmp.data(); }
            for (size_t done = 0; done < T.nbytes;) {
                ssize_t r = pread(fd, rd + done, std::min<size_t>(T.nbytes - done, 64 << 20), T.file_off + done);
                if (r <= 0) die("read failed");
                done += r;
            }
            if (T.tq) tq_relayout(tmp.data(), (uint32_t *)dst, T.N, T.K / 256, sb / 4, order[k].second.c_str());
            T.buf = b; T.off = off;
            off += dev_bytes(T);
        }
        CK(clEnqueueUnmapMemObject(cl.q, b, p, 0, nullptr, nullptr));
        CK(clFinish(cl.q));
        M.chunks.push_back(b); total += sz;
        i = j;
    }
    M.gpu_bytes += total;
    fprintf(stderr, "[load] %s: %zu tensors in %zu buffers, %.0f MB on the GPU (%d-byte superblocks in the file), %.0f ms\n",
            path.c_str(), order.size(), M.chunks.size(), total / 1048576.0, sb, now_ms() - t0);
}
static void load_model(const std::string & path) { load_tqb(path, true); }

// token_embd on the GPU (56-byte rows) for embed_inv: decode steps whose token is only on the GPU (MTP)
static void upload_embedding() {
    Tensor & E = M.t["token_embd.weight"];
    if (E.buf) return;
    const size_t rb = (size_t)(M.n_embd / 256) * 56, sz = ((size_t)M.vocab * rb + 4095) / 4096 * 4096;
    E.buf = make_buf(sz, CL_MEM_READ_ONLY | CL_MEM_ALLOC_HOST_PTR); E.off = 0;
    cl_int err;
    uint8_t * p = (uint8_t *)clEnqueueMapBuffer(cl.q, E.buf, CL_TRUE, CL_MAP_WRITE_INVALIDATE_REGION, 0, sz, 0, nullptr, nullptr, &err); CK(err);
    const int nth = 8;
    std::vector<std::thread> th;
    for (int t = 0; t < nth; ++t)
        th.emplace_back([&, t]() { for (int id = t; id < M.vocab; id += nth) embed_row56(id, p + (size_t)id * rb); });
    for (auto & x : th) x.join();
    CK(clEnqueueUnmapMemObject(cl.q, E.buf, p, 0, nullptr, nullptr));
    CK(clFinish(cl.q));
    M.gpu_bytes += sz;
    fprintf(stderr, "[load] token_embd on the GPU: %.0f MB\n", sz / 1048576.0);
}

// ------------------------------------------------------------------ runtime buffers
struct Bufs {
    cl_mem part, x, h, emb, aq, aqd, aqs, qkv, qkvc, z, g, beta, o, o2, qf, kb, vb, att, fg, fu, fs, logits, cs, sc, pm, ps, pacc;
    cl_mem tok = nullptr, amv = nullptr, ami = nullptr;   // GPU argmax: token slots, stage-1 partials
    std::vector<cl_mem> conv, ssm, kc, vc;   // per layer (recurrent / attention)
    // MTP speculative decoding: conv states after the verify pass's tokens 0..D-1 ([k][layer]);
    // spec_accept swaps the accepted one in. rep[2]: per recurrent layer, the verify's delta-net replay records
    std::vector<std::vector<cl_mem>> convx;
    std::vector<cl_mem> rep[2];
    // draft layer: embeddings, main-model normed hidden rows (h_nextn), concat, residual, normed, its KV cache, logits
    cl_mem memb = nullptr, mh = nullptr, mcat = nullptr, mx = nullptr, mcur = nullptr, mkc = nullptr, mvc = nullptr, mlog = nullptr;
    int ctx = 0;
};
static Bufs B;

// ------------------------------------------------------------------ speed cap and GPU yield (warm session)
// Both are off by default and cost one relaxed atomic load per token / one branch per layer while off.
//
// Speed cap: "/rate N" on stdin (live, applied by the reader thread even mid-reply) or BONSAI_RATE / NNOPT_RATE
// (start value) holds the reply to at most N tokens a second; 0 = uncapped. Token k of a reply is handed out no
// earlier than t0 + k/N, where t0 is pulled forward whenever the schedule would trail the clock by more than
// BONSAI_RATE_WINDOW_MS (default 500). So over any w seconds at most N*(w + 0.5) + 1 tokens come out: the two
// tokens an MTP verify pass yields at once are spaced 1/N apart, and a slow step is made up for by at most half
// a second of catch-up. The wait is before a token is emitted, with the GPU idle; Stop (0x18) and "/rate" end it
// at once. The first token of a reply is never delayed.
//
// GPU yield: BONSAI_GPU_YIELD=1 (or "/yield on") drains the queue every NNOPT_GPU_YIELD_LAYERS layers (default 4)
// and leaves the GPU idle for NNOPT_GPU_YIELD_MS (default 4) so the compositor gets the GPU between them: the
// screen keeps drawing smoothly while the model runs (Settings scroll on a Galaxy S26+: 39% janky frames
// uncapped, 1.5% with yield at ~4 tok/s), at about a third less decode speed. NNOPT_GPU_YIELD is deliberately
// NOT read here: Edgi sets NNOPT_GPU_YIELD=1 for every engine it spawns (a light yield in the small models), so
// honouring it would slow every Bonsai chat; a caller that wants this yield asks for it by name or with /yield.
//
// NNOPT_RATE_LOG=1: "[rate] ..." every 10 s while capped; 2: also "[tok] <epoch ms>" per token (measurements).
namespace pace {
static std::atomic<double> rate{0};
static double window_ms = 500;
static double due = -1;                  // when the last token was due (now_ms clock); < 0: none yet this reply
static std::mutex mu;
static std::condition_variable cv;
static std::atomic<unsigned> wake{0};    // bumped by Stop and /rate: a waiting token re-checks at once
static int log_level = 0;
static double win_t = 0;
static long win_n = 0, total = 0;
static std::atomic<int> yield_every{0};
static int yield_layers = 4, yield_ms = 4;

static double epoch_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::system_clock::now().time_since_epoch()).count();
}
static void init() {
    const char * r = getenv("BONSAI_RATE");
    if (!r) r = getenv("NNOPT_RATE");
    if (r) rate = std::max(0.0, atof(r));
    if (const char * e = getenv("BONSAI_RATE_WINDOW_MS")) window_ms = std::max(0.0, atof(e));
    if (const char * e = getenv("NNOPT_RATE_LOG")) log_level = atoi(e);
    if (const char * e = getenv("NNOPT_GPU_YIELD_LAYERS")) yield_layers = std::max(1, atoi(e));
    if (const char * e = getenv("NNOPT_GPU_YIELD_MS")) yield_ms = std::max(0, atoi(e));
    if (const char * e = getenv("BONSAI_GPU_YIELD")) if (e[0] && e[0] != '0') yield_every = yield_layers;
    if (rate > 0 || yield_every) {
        fprintf(stderr, "[rate] cap %.2f tok/s, GPU yield %s\n", rate.load(), yield_every ? "on" : "off");
        fflush(stderr);
    }
}
static void kick() { wake.fetch_add(1); std::lock_guard<std::mutex> l(mu); cv.notify_all(); }
static void set_rate(double r) {
    rate = std::max(0.0, r);
    fprintf(stderr, "[rate] cap now %.2f tok/s\n", rate.load()); fflush(stderr);
    kick();
}
static void set_yield(bool on) {
    yield_every = on ? yield_layers : 0;
    fprintf(stderr, "[rate] GPU yield %s\n", on ? "on" : "off"); fflush(stderr);
}
static void begin_reply() { due = -1; }
// Called once per token, after it is decided and before it is emitted. Returns early if stop becomes true.
static void token(const std::atomic<bool> & stop) {
    if (rate.load(std::memory_order_relaxed) > 0) {
        for (;;) {
            const double now = now_ms(), r = rate.load();
            if (r <= 0 || due < 0) { due = now; break; }
            double d = due + 1000.0 / r;
            if (d < now - window_ms) d = now - window_ms;
            if (d <= now) { due = d; break; }
            if (stop) { due = now; break; }
            const unsigned w = wake.load();
            std::unique_lock<std::mutex> l(mu);
            cv.wait_for(l, std::chrono::microseconds((long long)((d - now) * 1000.0) + 1), [&] { return wake.load() != w; });
        }
    } else if (!log_level) return;
    else due = -1;
    if (!log_level) return;
    const double t = now_ms();
    ++total; ++win_n;
    if (log_level >= 2) fprintf(stderr, "[tok] %.1f\n", epoch_ms());
    if (win_t == 0) win_t = t;
    if (t - win_t >= 10000) {
        fprintf(stderr, "[rate] epoch %.1f tokens %ld window_tps %.2f cap %.2f\n", epoch_ms() / 1000.0, total,
                win_n * 1000.0 / (t - win_t), rate.load());
        win_t = t; win_n = 0;
    }
    fflush(stderr);
}
// after layer il of a forward pass (forward() calls this when yield is on)
static void gpu_yield(int il) {
    const int every = yield_every.load(std::memory_order_relaxed);
    if (!every || (il + 1) % every) return;
    clFinish(cl.q);
    if (yield_ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(yield_ms));
}
}  // namespace pace

// ---- MTP speculative decoding (on top of the 56-byte layout)
static bool g_mtp = false;          // draft head loaded and enabled (BONSAI_MTP, /mtp on|off)
static bool g_mtp_loaded = false;   // mtp.tqb loaded (its buffers allocated)
static const int DRAFT_VOCAB = 65536;   // the draft head scores the first 65536 (most frequent) tokens only
static const int MTP_WIN = 8;           // prompt positions the draft layer attends to (<= TB)
static int g_drafts = 1;            // drafts per verify pass (BONSAI_MTP_DRAFTS, 1..3): 1 measured best on the S26+
static int g_q4q = 1;               // draft-layer GEMVs on int8 activations (BONSAI_MTP_Q4Q=0: fp32 path)
// delta-net state during speculative decoding: S holds the committed state; the next verify first replays the
// g_nr accepted tokens recorded in B.rep[g_rep] (exact), then records its own tokens into B.rep[g_rep ^ 1]
static int g_nr = 0, g_rep = 0;
static int g_eslots[TB];            // forward(nullptr, T > 1): row t's token is B.tok[g_eslots[t]]
static int g_mtp_base = 0;          // the draft layer's KV index 0 = this absolute position
static bool g_vrf = false;          // inside a verify pass: T-row GEMVs must equal T separate decode GEMVs
static int g_cap_from = -1;         // >= 0: prompt rows at positions >= this keep their normed hidden state in B.mh


static void alloc_bufs(int ctx) {
    const int ffn = M.n_ff, qkvn = M.ssm_inner + 2 * M.ssm_groups * M.ssm_state;
    auto fb = [](size_t n) { return make_buf(n * 4 * TB); };   // activations hold TB token rows
    B.x = fb(M.n_embd); B.h = fb(M.n_embd); B.emb = fb(M.n_embd);
    B.aq = make_buf((size_t)ffn * TB); B.aqd = fb(ffn / 32); B.aqs = fb(ffn / 32);
    B.qkv = fb(qkvn); B.qkvc = fb(qkvn); B.z = fb(M.ssm_inner); B.g = fb(64); B.beta = fb(64);
    B.o = fb(M.ssm_inner); B.o2 = fb(M.ssm_inner);
    B.qf = fb(M.n_head * M.head_dim * 2); B.kb = fb(M.n_head_kv * M.head_dim); B.vb = fb(M.n_head_kv * M.head_dim);
    B.att = fb(M.n_head * M.head_dim); B.fg = fb(ffn); B.fu = fb(ffn); B.fs = fb(ffn);
    B.logits = make_buf((size_t)M.vocab * 4 * 4);   // up to 4 rows (a verify pass with 3 drafts)
    B.tok = make_buf(4 * 32); B.amv = make_buf(4 * 256); B.ami = make_buf(4 * 256);
    // split-K partials: gemv (lm_head, 2 splits at most) and gemm (8 splits x TB tokens x N)
    B.part = make_buf(4 * std::max((size_t)M.vocab * 2, (size_t)8 * TB * 2 * ffn));
    B.ctx = ctx;
    B.cs = make_buf((size_t)ctx * M.n_rot * 4);         // one rope row per KV slot (not TB copies)
    B.sc = make_buf((size_t)TB * M.n_head * ctx * 4);   // exact attention scores, one row per (token row, head)
    B.pm = make_buf((size_t)TB * M.n_head * kMaxSplits * 4);   // attn_split partials: max, sum, acc
    B.ps = make_buf((size_t)TB * M.n_head * kMaxSplits * 4);
    B.pacc = make_buf((size_t)TB * M.n_head * kMaxSplits * M.head_dim * 4);
    for (int il = 0; il < M.n_layer; ++il) {
        if (M.recurrent(il)) {
            // one state per layer, NOT fb()'s TB rows: tokens update it one after another (gdn_step /
            // conv_silu run per token), so TB copies were 1.05 GB of GPU memory never touched
            B.conv.push_back(make_buf((size_t)qkvn * (M.conv_k - 1) * 4));
            B.ssm.push_back(make_buf((size_t)M.ssm_dt_rank * M.ssm_state * M.ssm_state * 4));
            B.kc.push_back(nullptr); B.vc.push_back(nullptr);
        } else {
            B.conv.push_back(nullptr); B.ssm.push_back(nullptr);
            B.kc.push_back(make_buf((size_t)ctx * M.n_head_kv * M.head_dim * 2));
            B.vc.push_back(make_buf((size_t)ctx * M.n_head_kv * M.head_dim * 2));
        }
    }
}

// MTP buffers (only when the draft head is loaded): 3 conv snapshots per recurrent layer (~1 MB each... see
// conv_bytes), 2 replay records per recurrent layer, the draft layer's activations and its own KV cache
static void alloc_mtp_bufs() {
    if (!M.n_mtp || B.memb) return;
    const int qkvn = M.ssm_inner + 2 * M.ssm_groups * M.ssm_state;
    B.convx.assign(3, std::vector<cl_mem>());
    for (int il = 0; il < M.n_layer; ++il) {
        const bool rec = M.recurrent(il);
        for (int k = 0; k < 3; ++k) B.convx[k].push_back(rec ? make_buf((size_t)qkvn * (M.conv_k - 1) * 4) : nullptr);
        for (int k = 0; k < 2; ++k)
            B.rep[k].push_back(rec ? make_buf((size_t)4 * (M.ssm_groups * 128 + M.ssm_dt_rank * 128 + 128) * 4) : nullptr);
    }
    auto fb = [](size_t n) { return make_buf(n * 4 * TB); };
    B.memb = fb(M.n_embd); B.mh = fb(M.n_embd); B.mcat = fb(2 * M.n_embd); B.mx = fb(M.n_embd); B.mcur = fb(M.n_embd);
    B.mkc = make_buf((size_t)B.ctx * M.n_head_kv * M.head_dim * 2);
    B.mvc = make_buf((size_t)B.ctx * M.n_head_kv * M.head_dim * 2);
    B.mlog = make_buf((size_t)DRAFT_VOCAB * 4 * 4);
}

// RoPE cos/sin for every KV slot into B.cs (the rope kernel reads row `slot`).
// ggml-cpu/ops.cpp ggml_mrope_cache_init + rope_yarn (ext_factor 0, freq_scale 1, attn_factor 1). llama.cpp
// runs qwen35 as LLAMA_ROPE_TYPE_IMROPE: rotary pair i takes its angle from the temporal, height or width
// position id by i % 3, within sections [11, 11, 10]. For text t == h == w, so this is plain RoPE; image
// tokens carry their grid row and column in h and w. `thw` holds the ids of the first slots; later slots
// (generated tokens) continue one text position at a time after the last id.
static void rope_row(const std::array<int, 3> & id, float * out) {
    const int * S = M.rope_sections;
    const int sect = S[0] + S[1] + S[2] + S[3];
    if (sect != M.n_rot / 2) die("rope sections do not cover the %s%d rotary pairs", "", M.n_rot / 2);
    const float theta_scale = powf(M.rope_base, -2.0f / M.n_rot);
    float th[3] = {(float)id[0], (float)id[1], (float)id[2]};
    for (int i = 0; i < M.n_rot / 2; ++i) {
        const int sec = i % sect;
        const int a = (sec % 3 == 1 && sec < 3 * S[1]) ? 1 : (sec % 3 == 2 && sec < 3 * S[2]) ? 2 : 0;
        out[2 * i] = cosf(th[a]);
        out[2 * i + 1] = sinf(th[a]);
        for (float & t : th) t *= theta_scale;
    }
}
static void set_rope_positions(const std::vector<std::array<int, 3>> & thw) {
    int next = 0;
    for (auto & p : thw) next = std::max(next, std::max(p[0], std::max(p[1], p[2])) + 1);
    std::vector<float> cs((size_t)B.ctx * M.n_rot);
    for (int s = 0; s < B.ctx; ++s) {
        const int tp = next + (s - (int)thw.size());
        rope_row(s < (int)thw.size() ? thw[s] : std::array<int, 3>{tp, tp, tp}, &cs[(size_t)s * M.n_rot]);
    }
    CK(clEnqueueWriteBuffer(cl.q, B.cs, CL_TRUE, 0, cs.size() * 4, cs.data(), 0, nullptr, nullptr));
}
// rows slot0 .. slot0 + n - 1 only (the warm session writes each segment's positions before running it)
static void set_rope_rows(int slot0, const std::array<int, 3> * ids, int n) {
    if (n <= 0) return;
    if (slot0 + n > B.ctx) die("rope rows beyond the context %s%d", "", B.ctx);
    std::vector<float> cs((size_t)n * M.n_rot);
    for (int i = 0; i < n; ++i) rope_row(ids[i], &cs[(size_t)i * M.n_rot]);
    CK(clEnqueueWriteBuffer(cl.q, B.cs, CL_TRUE, (size_t)slot0 * M.n_rot * 4, cs.size() * 4, cs.data(), 0, nullptr, nullptr));
}

static void reset_state() {
    const float zero = 0.f;
    g_nr = 0;
    for (int il = 0; il < M.n_layer; ++il) {
        if (!M.recurrent(il)) continue;
        const int qkvn = M.ssm_inner + 2 * M.ssm_groups * M.ssm_state;
        CK(clEnqueueFillBuffer(cl.q, B.conv[il], &zero, 4, 0, (size_t)qkvn * (M.conv_k - 1) * 4, 0, nullptr, nullptr));
        CK(clEnqueueFillBuffer(cl.q, B.ssm[il], &zero, 4, 0, (size_t)M.ssm_dt_rank * M.ssm_state * M.ssm_state * 4, 0, nullptr, nullptr));
    }
}

// sign vector offsets in hadamard.signs, by input width (prism.hadamard.sign_widths order)
static int sign_off(int width) {
    if (width == 5120) return 0;
    if (width == 6144) return 5120;
    if (width == 17408) return 5120 + 6144;
    die("no Hadamard signs for width %s%d", "", width); return 0;
}

// T rows of width K starting at float x_off -> Q8_0 rows 0..T-1 of B.aq/aqd/aqs
static void had_quant(cl_mem x, int K, int perm, int T = 1, int x_off = 0) {
    const Tensor & S = M.get("hadamard.signs");
    launch("had_quant", (size_t)T * (K / 1024) * 256, 256, x, x_off, S.buf, (int)(S.off / 4 + sign_off(K)), perm, B.aq,
           B.aqd, B.aqs, K);
}

static void enq2(const char * name, size_t g0, size_t g1, size_t l0) {
    size_t g[2] = {g0, g1}, l[2] = {l0, 1};
    cl_event ev = nullptr;
    CK(clEnqueueNDRangeKernel(cl.q, cl.k[name], 2, nullptr, g, l, 0, nullptr, g_profile ? &ev : nullptr));
    if (g_debug) { double t = now_ms(); CK(clFinish(cl.q)); if (g_debug > 1) fprintf(stderr, "[dbg] %s %zux%zu %.3f ms\n", name, g0, g1, now_ms() - t); }
    if (g_profile) {
        clWaitForEvents(1, &ev);
        cl_ulong t0, t1;
        clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, sizeof t0, &t0, nullptr);
        clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, sizeof t1, &t1, nullptr);
        Prof & p = g_prof[name]; p.ms += (t1 - t0) * 1e-6; p.calls++;
        clReleaseEvent(ev);
    }
}

// y[t] (+)= W . act[t] for the T token rows quantized in B.aq (T = 1: GEMV, else the batched GEMM).
// With W2 (same K): one launch for both matrices, y2[t] (+)= W2 . act[t].
static void gemv(const std::string & name, cl_mem y, int accumulate, int T = 1,
                 const std::string & name2 = "", cl_mem y2 = nullptr, int nrows = 0) {
    const Tensor & W = M.get(name);
    if (!W.tq || W.N % 64) die("bad gemv weight %s", name.c_str());
    const Tensor & W2 = name2.empty() ? W : M.get(name2);
    if (!W2.tq || W2.N % 64 || W2.K != W.K) die("bad gemv weight %s", name2.c_str());
    // nrows: only the first nrows rows of W (the draft head's vocabulary); the planes keep W's row stride
    const int N1 = W.N, N = nrows ? nrows : name2.empty() ? W.N : W.N + W2.N, NR = nrows ? nrows : N1;
    const int S = W.K / 256, ng = N / 64;
    // split K until there are ~g_sk_groups work-groups (at most 8 splits: measured best on the Adreno 840)
    const int splits = std::max(1, std::min(8, (g_sk_groups + ng - 1) / ng));
    const int sps = (S + splits - 1) / splits;
    if (T >= 2 && T <= 4 && g_vrf) {   // a speculative verify pass: digits decoded once, each token's result = tq_gemv's
        const std::string kn = "tq_gemvn" + std::to_string(T);
        set_args(cl.k[kn], 0, W.buf, (cl_uint)(W.off / 4), W2.buf, (cl_uint)(W2.off / 4), N1, N, sps, S, W.K,
                 B.aq, B.aqd, B.aqs, B.part);
        enq2(kn.c_str(), N, splits, 64);
    } else if (T == 1) {
        set_args(cl.k["tq_gemv"], 0, W.buf, (cl_uint)(W.off / 4), W2.buf, (cl_uint)(W2.off / 4), N1, N, sps, S,
                 B.aq, B.aqd, B.aqs, B.part);
        enq2("tq_gemv", N, splits, 64);
    } else {
        set_args(cl.k["tq_gemm"], 0, W.buf, (cl_uint)(W.off / 4), W2.buf, (cl_uint)(W2.off / 4), N1, N, sps, S, T,
                 W.K, B.aq, B.aqd, B.aqs, B.part);
        enq2("tq_gemm", N, splits, 64);
    }
    set_args(cl.k["tq_reduce"], 0, B.part, N, splits, y, (int)0, accumulate, T, y2 ? y2 : y, NR);
    enq2("tq_reduce", N, T, 64);
}

static void rmsnorm(cl_mem x, int x_off, int x_stride, cl_mem y, int y_off, int y_stride, int rows, int n,
                    const Tensor * w, float eps, int mode, float post, cl_mem z) {
    cl_mem wb = w ? w->buf : x; int woff = w ? (int)(w->off / 4) : 0;
    launch("rmsnorm", (size_t)rows * 256, 256, x, x_off, x_stride, y, y_off, y_stride, n, wb, woff, eps, mode, post,
           z ? z : x, (int)0);
}

static std::string L(int il, const char * n) { return "blk." + std::to_string(il) + "." + n; }

// T (<= TB) consecutive tokens at positions pos0.. through the model; their final hidden states stay in
// rows 0..T-1 of B.x (logits() turns one into B.logits). Weight matmuls run batched over the T tokens; the
// recurrent and attention steps run token by token, in order.
// With `embd` (T rows of n_embd floats, from the vision tower) those rows are the layer-0 input instead of
// token embeddings. They go in as they are: only token_embd is stored Hadamard-rotated
// (prism.hadamard.inverse_weight_names), and had_inv below undoes that for looked-up rows only.
// split attention for query tokens pos0 .. pos0+T-1 (q in B.qf, K/V already stored) into B.att
static void attn_split(cl_mem kc, cl_mem vc, int pos0, int T) {
    const int hd = M.head_dim, qfs = 2 * M.n_head * hd, nkv = pos0 + T;
    if (T == 1 && g_dec == 2) {   // attn_dec5: splits of whole 256-position tiles, work-groups of 256
        const int sp = std::max(256, ((nkv + g_dec_splits - 1) / g_dec_splits + 255) / 256 * 256);
        const int nsplit = (nkv + sp - 1) / sp;
        launch("attn_dec5", (size_t)nsplit * M.n_head_kv * 256, 256, B.qf, kc, vc, pos0, M.n_head_kv, sp, nsplit,
               1.0f / sqrtf((float)hd), B.pm, B.ps, B.pacc, qfs, (int)1);
        launch("attn_merge", (size_t)M.n_head * 256, 256, B.pm, B.ps, B.pacc, nsplit, M.n_head, B.qf, qfs, B.att);
        return;
    }
    if (T == 1 && g_dec == 1) {   // attn_dec: splits of whole AD_TP-position tiles
        const int tp = 64 * g_ad_tm;
        const int sp = std::max(tp, ((nkv + g_dec_splits - 1) / g_dec_splits + tp - 1) / tp * tp);
        const int nsplit = (nkv + sp - 1) / sp;
        launch("attn_dec", (size_t)nsplit * M.n_head_kv * 64, 64, B.qf, kc, vc, pos0, M.n_head_kv, sp, nsplit,
               1.0f / sqrtf((float)hd), B.pm, B.ps, B.pacc);
        launch("attn_merge", (size_t)M.n_head * 256, 256, B.pm, B.ps, B.pacc, nsplit, M.n_head, B.qf, qfs, B.att);
        return;
    }
    // splits of whole 128-position tiles, at most kMaxSplits of them
    const int sp = std::max(128, ((nkv + kMaxSplits - 1) / kMaxSplits + 127) / 128 * 128);
    const int nsplit = (nkv + sp - 1) / sp;
    const int nq = T == 1 ? 1 : g_split_nq, ntg = (T + nq - 1) / nq;
    launch(nq == 1 ? "attn_split_q1" : nq == 2 ? "attn_split_q2" : "attn_split_q4", (size_t)nsplit * M.n_head_kv * ntg * 256, 256,
           B.qf, qfs, kc, vc, pos0, T, M.n_head_kv, sp, nsplit, 1.0f / sqrtf((float)hd), B.pm, B.ps, B.pacc);
    launch("attn_merge", (size_t)T * M.n_head * 256, 256, B.pm, B.ps, B.pacc, nsplit, M.n_head, B.qf, qfs, B.att);
}

// Verify rows above the exact-path threshold: every row r (position pos0 + r) gets exactly the T = 1 decode
// computation for that token (attn_dec5 with the same split size; splits past a row's end stay empty), so a
// speculative pass produces the logits plain decoding would. Rows whose split size differs (around 8192
// positions) get their own launch.
static void attn_rows(cl_mem kc, cl_mem vc, int pos0, int T) {
    const int hd = M.head_dim, qfs = 2 * M.n_head * hd;
    auto spl = [&](int nkv) { return std::max(256, ((nkv + g_dec_splits - 1) / g_dec_splits + 255) / 256 * 256); };
    if (g_dec != 2) {   // the other decode kernels have no multi-row form: one launch each would not be exact either
        attn_split(kc, vc, pos0, T);
        return;
    }
    const int sp = spl(pos0 + 1);
    if (spl(pos0 + T) == sp) {
        const int nsplit = (pos0 + T + sp - 1) / sp;
        launch("attn_dec5", (size_t)nsplit * M.n_head_kv * T * 256, 256, B.qf, kc, vc, pos0, M.n_head_kv, sp, nsplit,
               1.0f / sqrtf((float)hd), B.pm, B.ps, B.pacc, qfs, T);
        launch("attn_merge", (size_t)T * M.n_head * 256, 256, B.pm, B.ps, B.pacc, nsplit, M.n_head, B.qf, qfs, B.att);
        return;
    }
    die("verify rows straddle a split-size boundary at %s%d (not implemented)", "", pos0);
}

static void spec_flush();
// toks == nullptr: row t's token is B.tok[g_eslots[t]] (decode / verify steps whose tokens are only on the GPU)
// snap (speculative verify, T == drafts + 1): the recurrent layers keep the conv state after each token k < T-1 in
// convx[k] and record the delta-net inputs for replay instead of writing S; spec_accept picks the accepted state
static void forward(const int * toks, int T, int pos0, bool fp16acc, const float * embd = nullptr, bool snap = false) {
    if (T < 1 || T > TB) die("bad batch %s%d", "", T);
    if (pos0 + T > B.ctx) die("position %s%d beyond the context cap", "", pos0 + T);
    if (snap && (T > 4 || B.convx.empty())) die("bad speculative batch %s%d", "", T);
    if (!snap && g_nr) spec_flush();   // a plain pass after speculative ones: commit the pending accepted tokens
    if (!toks && !embd) {
        const Tensor & S = M.get("hadamard.signs");
        for (int t = 0; t < T; ++t)
            launch("embed_inv", (size_t)(M.n_embd / 1024) * 256, 256, M.get("token_embd.weight").buf, B.tok, g_eslots[t],
                   S.buf, (int)(S.off / 4), B.x, M.n_embd, t * M.n_embd);
    } else if (embd) {
        CK(clEnqueueWriteBuffer(cl.q, B.x, CL_FALSE, 0, (size_t)T * M.n_embd * 4, embd, 0, nullptr, nullptr));
    } else {
        // token embedding: host lookup of the packed latent row, inverse Hadamard on the GPU
        const Tensor & E = M.get("token_embd.weight");
        const int row_bytes = M.n_embd / 256 * M.sb;
        std::vector<float> zall((size_t)T * M.n_embd);
        for (int t = 0; t < T; ++t) {
            const uint8_t * r = M.map + E.file_off + (size_t)toks[t] * row_bytes;
            float * z = zall.data() + (size_t)t * M.n_embd;
            for (int sb = 0; sb < M.n_embd / 256; ++sb) {
                const uint8_t * p = r + sb * M.sb;
                for (int k = 0; k < 4; ++k) {
                    uint16_t hb; memcpy(&hb, p + 52 + 2 * (M.sb == 60 ? k : k >> 1), 2);
                    // fp16 -> fp32
                    uint32_t sg = (hb >> 15) & 1, e = (hb >> 10) & 31, m = hb & 1023; float d;
                    if (e == 0) d = ldexpf((float)m, -24); else if (e == 31) d = m ? NAN : INFINITY; else d = ldexpf((float)(m | 1024), (int)e - 25);
                    if (sg) d = -d;
                    float * o = z + sb * 256 + k * 64;
                    static const int P[5] = {1, 3, 9, 27, 81};
                    for (int u = 0; u < 3; ++u)
                        for (int Lb = 0; Lb < 4; ++Lb) {
                            const int b = p[12 * k + 4 * u + Lb];
                            for (int i = 0; i < 5; ++i) o[4 * (5 * u + i) + Lb] = (float)(((((b * P[i]) & 255) * 3) >> 8) - 1) * d;
                        }
                    const int tb = p[48 + k];
                    for (int i = 0; i < 4; ++i) o[60 + i] = (float)(((((tb * P[i]) & 255) * 3) >> 8) - 1) * d;
                }
            }
        }
        CK(clEnqueueWriteBuffer(cl.q, B.emb, CL_FALSE, 0, zall.size() * 4, zall.data(), 0, nullptr, nullptr));
        const Tensor & S = M.get("hadamard.signs");
        launch("had_inv", (size_t)T * (M.n_embd / 1024) * 256, 256, B.emb, S.buf, (int)(S.off / 4), B.x, M.n_embd);
    }

    const int E5 = M.n_embd;
    const int nkh = M.ssm_groups, dk = M.ssm_state, nvh = M.ssm_dt_rank;
    const int qkvn = M.ssm_inner + 2 * nkh * dk;
    const int hd = M.head_dim, qfs = 2 * M.n_head * hd, kvn = M.n_head_kv * hd;
    for (int il = 0; il < M.n_layer; ++il) {
        // inpSA = x; cur = rms_norm(x) * attn_norm
        rmsnorm(B.x, 0, E5, B.h, 0, E5, T, E5, &M.get(L(il, "attn_norm.weight")), M.eps, 0, 0.f, nullptr);
        had_quant(B.h, E5, 0, T);
        if (il == 0) clFlush(cl.q);   // start the GPU while the host enqueues the rest
        else if (pace::yield_every.load(std::memory_order_relaxed)) pace::gpu_yield(il - 1);
        if (M.recurrent(il)) {
            if (g_pair) gemv(L(il, "attn_qkv.weight"), B.qkv, 0, T, L(il, "attn_gate.weight"), B.z);
            else { gemv(L(il, "attn_qkv.weight"), B.qkv, 0, T); gemv(L(il, "attn_gate.weight"), B.z, 0, T); }
            const Tensor & Wa = M.get(L(il, "ssm_alpha.weight")), & Wb = M.get(L(il, "ssm_beta.weight"));
            const Tensor & dt = M.get(L(il, "ssm_dt.bias")), & sa = M.get(L(il, "ssm_a"));
            const Tensor & cw = M.get(L(il, "ssm_conv1d.weight"));
            // all T tokens per launch, in order inside the kernels (the same float ops as one launch per token)
            launch2("ab_proj", (size_t)2 * nvh * 64, T, 64, B.h, E5, E5, Wa.buf, (cl_uint)(Wa.off / 4), Wb.buf,
                    (cl_uint)(Wb.off / 4), dt.buf, (cl_uint)(dt.off / 4), sa.buf, (cl_uint)(sa.off / 4), nvh, B.g, B.beta, 64);
            cl_mem cx[3];
            for (int k = 0; k < 3; ++k) cx[k] = snap && k < T - 1 ? B.convx[k][il] : B.conv[il];
            cl_mem rin = snap ? B.rep[g_rep][il] : B.ssm[il], rout = snap ? B.rep[g_rep ^ 1][il] : B.ssm[il];
            launch("conv_silu", (size_t)qkvn, 256, B.qkv, B.conv[il], cw.buf, (cl_uint)(cw.off / 4), B.qkvc, qkvn, T, B.conv[il],
                   (int)snap, cx[0], cx[1], cx[2]);
            // q and k: l2 norm = rms_norm(eps/n) * 1/sqrt(n), 2*16 rows of 128 (contiguous) per token
            for (int t = 0; t < T; ++t)
                rmsnorm(B.qkvc, t * qkvn, dk, B.qkvc, t * qkvn, dk, 2 * nkh, dk, nullptr, M.eps / dk, 1, 1.0f / sqrtf((float)dk), nullptr);
            launch("gdn_step", (size_t)nvh * 4 * 128, 128, B.qkvc, B.g, B.beta, B.ssm[il], B.o, nkh, 1.0f / sqrtf((float)dk),
                   qkvn, T, M.ssm_inner, (int)snap, rin, rout, snap ? g_nr : 0);
            rmsnorm(B.o, 0, dk, B.o2, 0, dk, T * nvh, dk, &M.get(L(il, "ssm_norm.weight")), M.eps, 2, 0.f, B.z);
            had_quant(B.o2, M.ssm_inner, 1, T);
            gemv(L(il, "ssm_out.weight"), B.x, 1, T);
        } else {
            gemv(L(il, "attn_q.weight"), B.qf, 0, T);
            gemv(L(il, "attn_k.weight"), B.kb, 0, T);
            gemv(L(il, "attn_v.weight"), B.vb, 0, T);
            rmsnorm(B.qf, 0, 2 * hd, B.qf, 0, 2 * hd, T * M.n_head, hd, &M.get(L(il, "attn_q_norm.weight")), M.eps, 0, 0.f, nullptr);
            rmsnorm(B.kb, 0, hd, B.kb, 0, hd, T * M.n_head_kv, hd, &M.get(L(il, "attn_k_norm.weight")), M.eps, 0, 0.f, nullptr);
            const int nkv = pos0 + T;
            const bool split = g_attn_force == 2 || (g_attn_force == 0 && nkv > g_split_min);
            // all T rows in one launch each (row t at position pos0 + t; attention row t sees positions <= pos0 + t)
            launch2("rope", (size_t)M.n_head * 32, T, 64, B.qf, qfs, 2 * hd, M.n_head, B.cs, pos0 * M.n_rot, M.n_rot);
            launch2("rope", (size_t)M.n_head_kv * 32, T, 64, B.kb, kvn, hd, M.n_head_kv, B.cs, pos0 * M.n_rot, M.n_rot);
            launch2("kv_store", (size_t)kvn, T, 256, B.kb, B.vb, B.kc[il], B.vc[il], pos0, kvn, kvn);
            if (!split)
                launch2("attn", (size_t)M.n_head * 256, T, 256, B.qf, B.kc[il], B.vc[il], pos0 + 1, M.n_head_kv,
                        M.n_head / M.n_head_kv, 1.0f / sqrtf((float)hd), (int)(fp16acc ? 1 : 0), B.att, qfs,
                        M.n_head * hd, B.sc, B.ctx);
            else if (snap) attn_rows(B.kc[il], B.vc[il], pos0, T);   // each row exactly as a T = 1 decode step
            else attn_split(B.kc[il], B.vc[il], pos0, T);
            had_quant(B.att, M.n_head * hd, 0, T);
            gemv(L(il, "attn_output.weight"), B.x, 1, T);
        }
        // ffn_residual = x; x += down(silu(gate(norm(x))) * up(norm(x)))
        rmsnorm(B.x, 0, E5, B.h, 0, E5, T, E5, &M.get(L(il, "post_attention_norm.weight")), M.eps, 0, 0.f, nullptr);
        had_quant(B.h, E5, 0, T);
        if (g_pair) gemv(L(il, "ffn_gate.weight"), B.fg, 0, T, L(il, "ffn_up.weight"), B.fu);
        else { gemv(L(il, "ffn_gate.weight"), B.fg, 0, T); gemv(L(il, "ffn_up.weight"), B.fu, 0, T); }
        launch("swiglu", (size_t)T * M.n_ff, 256, B.fg, B.fu, B.fs, T * M.n_ff);
        had_quant(B.fs, M.n_ff, 0, T);
        gemv(L(il, "ffn_down.weight"), B.x, 1, T);
    }
}

// logits of batch row t (final norm, lm_head) into B.logits
static void logits(int t) {
    rmsnorm(B.x, t * M.n_embd, 0, B.h, 0, 0, 1, M.n_embd, &M.get("output_norm.weight"), M.eps, 0, 0.f, nullptr);
    had_quant(B.h, M.n_embd, 0);
    gemv("output.weight", B.logits, 0);
}

static void read_logits(std::vector<float> & lg) {
    lg.resize(M.vocab);
    CK(clEnqueueReadBuffer(cl.q, B.logits, CL_TRUE, 0, lg.size() * 4, lg.data(), 0, nullptr, nullptr));
}

static int argmax(const std::vector<float> & v) {
    int b = 0;
    for (int i = 1; i < (int)v.size(); ++i) if (v[i] > v[b]) b = i;
    return b;
}

// greedy token of n logits at x + off into B.tok[slot] on the GPU (ties to the lowest id, like argmax() above)
static void argmax_at(cl_mem x, int off, int n, int slot) {
    const int ng = 240;
    launch("argmax1", (size_t)ng * 256, 256, x, n, B.amv, B.ami, off);
    launch("argmax2", (size_t)256, 256, B.amv, B.ami, ng, B.tok, slot);
}
// greedy token of B.logits row 0: 4 bytes read back instead of the 1 MB of logits
static int argmax_gpu() {
    argmax_at(B.logits, 0, M.vocab, 0);
    int t = 0;
    CK(clEnqueueReadBuffer(cl.q, B.tok, CL_TRUE, 0, 4, &t, 0, nullptr, nullptr));
    return t;
}

// ------------------------------------------------------------------ MTP speculative decoding
// a verify pass at position P with T rows is exact (each row = a T = 1 decode step) when every row takes the same
// attention path: all exact (P + T <= split min) or all attn_dec5 with one split size
static bool verify_ok(int P, int T) {
    if (g_attn_force == 1 || P + T <= g_split_min) return true;
    if (P + 1 <= g_split_min || g_dec != 2) return false;
    auto spl = [&](int nkv) { return std::max(256, ((nkv + g_dec_splits - 1) / g_dec_splits + 255) / 256 * 256); };
    return spl(P + 1) == spl(P + T);
}

// main-model logits of batch rows 0..T-1 into B.logits rows; their normed hidden states (h_nextn, the draft
// layer's input) stay in B.mh rows
static void logits_rows(int T) {
    rmsnorm(B.x, 0, M.n_embd, B.mh, 0, M.n_embd, T, M.n_embd, &M.get("output_norm.weight"), M.eps, 0, 0.f, nullptr);
    had_quant(B.mh, M.n_embd, 0, T);
    gemv("output.weight", B.logits, 0, T);
}

// after a prompt batch at positions pos0..pos0+T-1: rows at positions >= g_cap_from -> B.mh row (pos - g_cap_from)
// (output_norm'd final hidden states: the draft layer's h input for the prompt window)
static void capture_h(int pos0, int T) {
    if (g_cap_from < 0) return;
    const int b = std::max(pos0, g_cap_from);
    if (b >= pos0 + T) return;
    if (pos0 + T - g_cap_from > TB) die("MTP window larger than a batch");
    rmsnorm(B.x, (b - pos0) * M.n_embd, M.n_embd, B.mh, (b - g_cap_from) * M.n_embd, M.n_embd, pos0 + T - b, M.n_embd,
            &M.get("output_norm.weight"), M.eps, 0, 0.f, nullptr);
}

// y[t] (+)= W . x[t] for T fp32 rows of x (stride K) with a Q4_0 weight of the draft layer
static void q4mm(const std::string & name, cl_mem x, cl_mem y, int accumulate, int T) {
    const Tensor & W = M.get(name);
    if (!W.q4 || W.N % 64 || W.K % 256) die("bad q4 weight %s", name.c_str());
    const int NT = T <= 4 ? T : 8;
    if (T > 8) die("bad q4 batch %s%d", "", T);
    const int S = W.K / 256, ng = W.N / 64;
    const int splits = std::max(1, std::min(8, (g_sk_groups + ng - 1) / ng)), sps = (S + splits - 1) / splits;
    std::string kn;
    if (g_q4q) {   // int8 activations into B.aq (free between the main model's GEMVs), then the integer-dot GEMV
        const int nb = T * W.K / 32;
        set_args(cl.k["q8_quant"], 0, x, nb, B.aq, B.aqd, B.aqs);
        enq2("q8_quant", (size_t)((nb + 63) / 64) * 64, 1, 64);
        kn = "q4q_gemv" + std::to_string(NT);
        set_args(cl.k[kn], 0, W.buf, (cl_uint)(W.off / 4), W.N, sps, S, W.K, B.aq, B.aqd, B.aqs, B.part);
    } else {
        kn = "q4_gemv" + std::to_string(NT);
        set_args(cl.k[kn], 0, W.buf, (cl_uint)(W.off / 4), W.N, sps, S, W.K, x, B.part);
    }
    enq2(kn.c_str(), W.N, splits, 64);
    set_args(cl.k["tq_reduce"], 0, B.part, W.N, splits, y, (int)0, accumulate, NT, y, W.N);
    enq2("tq_reduce", W.N, T, 64);
}

// The draft layer (qwen35.cpp graph_mtp) over T rows at positions pos0..: row t = (main normed hidden, row
// h_row0 + t of hbuf; embedding of the next token, row t of B.memb), its KV entry at pos0 + t (index pos -
// g_mtp_base). head_slot >= 0: the draft token of rows head_from.. (argmax over the first DRAFT_VOCAB tokens) into
// B.tok[head_slot + t - head_from].
static void mtp_forward(int T, int pos0, int h_row0, int head_slot, int head_from = 0, cl_mem hbuf = nullptr) {
    if (!hbuf) hbuf = B.mh;
    const int E5 = M.n_embd, il = M.n_layer, hd = M.head_dim, qfs = 2 * M.n_head * hd, kvn = M.n_head_kv * hd;
    if (pos0 < g_mtp_base || pos0 + T - g_mtp_base > B.ctx) die("draft position %s%d outside the cache", "", pos0 + T);
    const Tensor & we = M.get(L(il, "nextn.enorm.weight")), & wh = M.get(L(il, "nextn.hnorm.weight"));
    for (int t = 0; t < T; ++t)
        launch("mtp_concat", 256, 256, B.memb, t * E5, hbuf, (h_row0 + t) * E5, we.buf, (cl_uint)(we.off / 4), wh.buf,
               (cl_uint)(wh.off / 4), M.eps, E5, B.mcat, t * 2 * E5);
    q4mm(L(il, "nextn.eh_proj.weight"), B.mcat, B.mx, 0, T);   // inpSA
    rmsnorm(B.mx, 0, E5, B.mcur, 0, E5, T, E5, &M.get(L(il, "attn_norm.weight")), M.eps, 0, 0.f, nullptr);
    q4mm(L(il, "attn_q.weight"), B.mcur, B.qf, 0, T);
    q4mm(L(il, "attn_k.weight"), B.mcur, B.kb, 0, T);
    q4mm(L(il, "attn_v.weight"), B.mcur, B.vb, 0, T);
    rmsnorm(B.qf, 0, 2 * hd, B.qf, 0, 2 * hd, T * M.n_head, hd, &M.get(L(il, "attn_q_norm.weight")), M.eps, 0, 0.f, nullptr);
    rmsnorm(B.kb, 0, hd, B.kb, 0, hd, T * M.n_head_kv, hd, &M.get(L(il, "attn_k_norm.weight")), M.eps, 0, 0.f, nullptr);
    launch2("rope", (size_t)M.n_head * 32, T, 64, B.qf, qfs, 2 * hd, M.n_head, B.cs, pos0 * M.n_rot, M.n_rot);
    launch2("rope", (size_t)M.n_head_kv * 32, T, 64, B.kb, kvn, hd, M.n_head_kv, B.cs, pos0 * M.n_rot, M.n_rot);
    launch2("kv_store", (size_t)kvn, T, 256, B.kb, B.vb, B.mkc, B.mvc, pos0 - g_mtp_base, kvn, kvn);
    launch2("attn", (size_t)M.n_head * 256, T, 256, B.qf, B.mkc, B.mvc, pos0 - g_mtp_base + 1, M.n_head_kv,
            M.n_head / M.n_head_kv, 1.0f / sqrtf((float)hd), (int)0, B.att, qfs, M.n_head * hd, B.sc, B.ctx);
    q4mm(L(il, "attn_output.weight"), B.att, B.mx, 1, T);
    rmsnorm(B.mx, 0, E5, B.mcur, 0, E5, T, E5, &M.get(L(il, "post_attention_norm.weight")), M.eps, 0, 0.f, nullptr);
    q4mm(L(il, "ffn_gate.weight"), B.mcur, B.fg, 0, T);
    q4mm(L(il, "ffn_up.weight"), B.mcur, B.fu, 0, T);
    launch("swiglu", (size_t)T * M.n_ff, 256, B.fg, B.fu, B.fs, T * M.n_ff);
    q4mm(L(il, "ffn_down.weight"), B.fs, B.mx, 1, T);
    if (head_slot < 0) return;
    const int Th = T - head_from;
    rmsnorm(B.mx, head_from * E5, E5, B.mcur, 0, E5, Th, E5, &M.get(L(il, "nextn.shared_head_norm.weight")), M.eps, 0, 0.f, nullptr);
    had_quant(B.mcur, E5, 0, Th);
    gemv("output.weight", B.mlog, 0, Th, "", nullptr, DRAFT_VOCAB);
    for (int t = 0; t < Th; ++t) argmax_at(B.mlog, t * DRAFT_VOCAB, DRAFT_VOCAB, head_slot + t);
}

// draft-layer embedding: B.memb row = embedding of token B.tok[slot] (GPU)
static void mtp_embed_slot(int slot, int row) {
    const Tensor & S = M.get("hadamard.signs");
    launch("embed_inv", (size_t)(M.n_embd / 1024) * 256, 256, M.get("token_embd.weight").buf, B.tok, slot, S.buf,
           (int)(S.off / 4), B.memb, M.n_embd, row * M.n_embd);
}

// n drafts accepted: the recurrent state after the verify pass's token n becomes the current one
static void spec_accept(int n) {
    g_nr = n + 1; g_rep ^= 1;
    const int k = (n + 1) % (g_drafts + 1);
    if (k == 0) return;
    for (int il = 0; il < M.n_layer; ++il)
        if (M.recurrent(il)) std::swap(B.conv[il], B.convx[k - 1][il]);
}

// commit the accepted tokens of the last verify pass to the delta-net states (replay only, no new tokens)
static void spec_flush() {
    if (!g_nr) return;
    const int nkh = M.ssm_groups, dk = M.ssm_state, nvh = M.ssm_dt_rank, qkvn = M.ssm_inner + 2 * nkh * dk;
    for (int il = 0; il < M.n_layer; ++il)
        if (M.recurrent(il))
            launch("gdn_step", (size_t)nvh * 4 * 128, 128, B.qkvc, B.g, B.beta, B.ssm[il], B.o, nkh, 1.0f / sqrtf((float)dk),
                   qkvn, (int)0, M.ssm_inner, (int)1, B.rep[g_rep][il], B.rep[g_rep ^ 1][il], g_nr);
    g_nr = 0;
}

// Speculative decoding from position P (the prompt read, its last row's logits in B.logits row 0, the window's
// normed hidden rows in B.mh rows 0..W-1 for positions g_mtp_base-1 .. P-1 and the prompt tokens of positions
// g_mtp_base .. P-1 in win_toks): calls on_token(t) for each token in order until it returns false. D drafts per
// verify pass, greedy acceptance: the output is exactly plain greedy decoding's. Returns the position after the
// last token run through the model. B.tok slots: 0..D the verify argmaxes a_j, 8..8+D the draft layer's next token
// for each row, 16+k the chained drafts k = 1..D-1.
struct SpecStats { int steps = 0, accepted = 0, plain = 0; };
template <typename F> static int spec_decode(int P, const std::vector<int> & win_toks, F on_token, SpecStats & st) {
    const int D = g_drafts, T = D + 1;
    int htk[24];
    argmax_at(B.logits, 0, M.vocab, 0);
    CK(clEnqueueReadBuffer(cl.q, B.tok, CL_TRUE, 0, 4, &htk[0], 0, nullptr, nullptr));
    if (!on_token(htk[0])) return P;
    std::vector<int> dr(D);
    auto chain = [&](int n, int hrow, int Pn) {   // drafts k = 1..D-1 after the first one (slot 8 + n)
        for (int k = 1; k < D; ++k) {
            mtp_embed_slot(k == 1 ? 8 + n : 16 + k - 1, 0);
            mtp_forward(1, Pn + k, k == 1 ? hrow : 0, 16 + k, 0, B.mcur);
        }
        g_eslots[0] = n; g_eslots[1] = 8 + n;
        for (int k = 2; k <= D; ++k) g_eslots[k] = 16 + k - 1;
    };
    {   // the draft layer over the window: row i = (h of position g_mtp_base-1+i, embedding of the token after it)
        const int W = P - g_mtp_base + 1;
        if (W > 1) {
            // host lookup of the window tokens into B.memb (forward's embedding path, written to B.x first)
            std::vector<int> w(win_toks.end() - (W - 1), win_toks.end());
            const Tensor & S = M.get("hadamard.signs");
            for (int i = 0; i < W - 1; ++i) {
                CK(clEnqueueWriteBuffer(cl.q, B.tok, CL_TRUE, 4 * (24 + (i & 7)), 4, &w[i], 0, nullptr, nullptr));
                launch("embed_inv", (size_t)(M.n_embd / 1024) * 256, 256, M.get("token_embd.weight").buf, B.tok, 24 + (i & 7),
                       S.buf, (int)(S.off / 4), B.memb, M.n_embd, i * M.n_embd);
            }
        }
        mtp_embed_slot(0, W - 1);
        mtp_forward(W, g_mtp_base, 0, 8, W - 1);
        CK(clEnqueueReadBuffer(cl.q, B.tok, CL_TRUE, 32, 4, &dr[0], 0, nullptr, nullptr));
        chain(0, 0, P);
    }
    for (;;) {
        if (P + T + 1 > B.ctx) break;
        if (!verify_ok(P, T)) {   // this step's rows would take different attention paths: one plain step
            ++st.plain;
            forward(nullptr, 1, P, true);   // the pending token is B.tok[g_eslots[0]] (set by chain)
            logits_rows(1);
            argmax_at(B.logits, 0, M.vocab, 0);
            mtp_embed_slot(0, 0);
            mtp_forward(1, P + 1, 0, 8);
            CK(clEnqueueReadBuffer(cl.q, B.tok, CL_TRUE, 0, 24 * 4, htk, 0, nullptr, nullptr));
            P += 1;
            if (!on_token(htk[0])) return P;
            dr[0] = htk[8];
            chain(0, 0, P);
            continue;
        }
        g_vrf = true;
        forward(nullptr, T, P, true, nullptr, true);
        logits_rows(T);
        g_vrf = false;
        for (int j = 0; j < T; ++j) argmax_at(B.logits, j * M.vocab, M.vocab, j);
        // the draft layer on every verify row j = (h_{P+j}, a_j) at P+j+1: row n is the true next row when n drafts
        // are accepted (the rows before it then hold the accepted tokens)
        for (int j = 0; j < T; ++j) mtp_embed_slot(j, j);
        mtp_forward(T, P + 1, 0, 8);
        CK(clEnqueueReadBuffer(cl.q, B.tok, CL_TRUE, 0, 24 * 4, htk, 0, nullptr, nullptr));
        ++st.steps;
        for (int k = 1; k < D; ++k) dr[k] = htk[16 + k];
        int n = 0;
        while (n < D && dr[n] == htk[n]) ++n;
        st.accepted += n;
        // hand out a_0..a_n; if the caller stops at a_j, keep only the inputs before it (rows 0..j: the pending token
        // and a_0..a_{j-1}), as plain decoding would: a_j itself is not run through the model
        int j = 0;
        while (j <= n && on_token(htk[j])) ++j;
        if (j <= n) { spec_accept(j); return P + j + 1; }   // positions P .. P+j consumed
        spec_accept(n);
        P += n + 1;
        dr[0] = htk[8 + n];
        chain(n, n, P);
    }
    return P;
}

// chat template (GGUF tokenizer.chat_template, one user message, add_generation_prompt, thinking default on),
// split around the user content: head + content + tail. An image goes at the start of the content, as
// <|vision_start|> [image embeddings] <|vision_end|> (llama.cpp mtmd's wrapping for the qwen3vl projector).
static const char * kTemplateHead =
    "<|im_start|>system\nReasoning effort is set to xhigh. Please think carefully through the task, "
    "validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, "
    "and clarity in the final answer.<|im_end|>\n<|im_start|>user\n";
static std::string template_tail(const std::string & user) {
    size_t a = 0, b = user.size();
    auto ws = [](char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f'; };
    while (a < b && ws(user[a])) ++a;
    while (b > a && ws(user[b - 1])) --b;
    return user.substr(a, b - a) + "<|im_end|>\n<|im_start|>assistant\n<think>\n";
}
static std::string apply_template(const std::string & user) { return kTemplateHead + template_tail(user); }

static void write_file(const std::string & p, const std::string & s) {
    FILE * f = fopen(p.c_str(), "wb");
    if (!f) die("cannot write %s", p.c_str());
    fwrite(s.data(), 1, s.size(), f); fclose(f);
}

static std::string fmt_g(double v, const char * f = "%.3f") { char b[64]; snprintf(b, sizeof b, f, v); return b; }


// ================================================================== warm session (--interactive)
// Line protocol on stdin/stdout (the same as bonsai-27b's run_turn / vlm_main), plus three
// things that move work off the moment the user presses Send:
//   stdin  "/newchat"                          new conversation (restores the cached system-prompt state)
//          "/system <n>\n<n bytes>\n"          system prompt for the next new conversation
//          "/hist U|A <n>\n<n bytes>\n"        replay a prior turn into the next turn's head
//          "/params <maxTokens> [reserve]"     reply cap; tokens held back for the answer when thinking
//          "/think off|low|medium|xhigh"       reasoning mode (default: off, or xhigh with BONSAI_THINK=1);
//                                              takes effect at the next new conversation (it changes the
//                                              system preamble) and for the next reply's opening
//          "/rate <tok/s>"                     speed cap, live (applied mid-reply); 0 = uncapped (see namespace pace)
//          "/yield on|off"                     GPU yield between layers, live (BONSAI_GPU_YIELD=1 at start)
//          "/grammar choices <JSON array>"     the NEXT reply is exactly one of the strings
//          "/grammar json <JSON Schema>"       the NEXT reply is compact JSON of that shape (src/common/nnopt_grammar.h)
//          "/grammar off"                      drop an armed grammar. stderr: "GRAMMAR_READY <what>" or
//                                              "GRAMMAR_ERROR <why>" at once; after the reply "GRAMMAR_DONE ok ..."
//                                              or "GRAMMAR_DONE incomplete ...". A grammar reply has no reasoning
//                                              block and no MTP, whatever /think and /mtp say.
//          "/mtp on|off"                       MTP speculative decoding (on by default when weights/mtp.tqb is
//                                              loaded; BONSAI_MTP=0 does not load it). Same tokens either way.
//          "/reset"                            the next prompt has no image (unless an /image follows)
//          "/image <path>"                     NEW: encoded and read IMMEDIATELY, so the app should send it
//                                              when the photo is attached, not at Send. "IMAGE_READY" on stderr.
//          "/draft <n>\n<n bytes>\n"           NEW: the message as typed so far. Every finished word is read
//                                              now; at Send only the rest is. Send it whenever the text
//                                              changes (consecutive drafts are coalesced). Edits roll back.
//          "<prompt>"                          one line: the message; the reply streams on stdout
//          byte 0x18                           Stop: end the reply now and stay warm
//   stderr "VLM_READY", "SERVE_READY stop" at start; "✓ turn" after each reply; BENCHMARK lines.
// What is read early is always verified at Send: the final message is tokenized whole and compared with
// what was read; on any mismatch the session rolls back to a saved state and reads it again. So an early
// read can only save time, never change the answer.
//
// State that must be saved and restored: the 48 Gated-DeltaNet layers' conv + ssm states (~157 MB). The
// KV cache needs no copy: a position is only ever written once per conversation prefix, so restoring the
// recurrent state and the position counter is enough.
namespace serve {

struct Snap { cl_mem buf = nullptr; int pos = 0, p = 0; bool valid = false; };
static size_t conv_bytes() { return (size_t)(M.ssm_inner + 2 * M.ssm_groups * M.ssm_state) * (M.conv_k - 1) * 4; }
static size_t ssm_bytes() { return (size_t)M.ssm_dt_rank * M.ssm_state * M.ssm_state * 4; }
static void snap_save(Snap & s, int pos, int p) {
    size_t total = 0;
    for (int il = 0; il < M.n_layer; ++il) if (M.recurrent(il)) total += conv_bytes() + ssm_bytes();
    if (!s.buf) s.buf = make_buf(total);
    size_t off = 0;
    for (int il = 0; il < M.n_layer; ++il) {
        if (!M.recurrent(il)) continue;
        CK(clEnqueueCopyBuffer(cl.q, B.conv[il], s.buf, 0, off, conv_bytes(), 0, nullptr, nullptr)); off += conv_bytes();
        CK(clEnqueueCopyBuffer(cl.q, B.ssm[il], s.buf, 0, off, ssm_bytes(), 0, nullptr, nullptr)); off += ssm_bytes();
    }
    s.pos = pos; s.p = p; s.valid = true;
}
static void snap_load(const Snap & s) {
    size_t off = 0;
    for (int il = 0; il < M.n_layer; ++il) {
        if (!M.recurrent(il)) continue;
        CK(clEnqueueCopyBuffer(cl.q, s.buf, B.conv[il], off, 0, conv_bytes(), 0, nullptr, nullptr)); off += conv_bytes();
        CK(clEnqueueCopyBuffer(cl.q, s.buf, B.ssm[il], off, 0, ssm_bytes(), 0, nullptr, nullptr)); off += ssm_bytes();
    }
}

// ---- stdin: a reader thread parses commands (and the Stop byte) so Stop works mid-reply and a burst of
// drafts collapses to the latest one
enum Kind { CMD, SYSTEM, HIST, DRAFT, PROMPT, END };
struct Cmd { Kind k; std::string line, payload; double t_rx = 0; };   // t_rx: when it arrived
static std::deque<Cmd> q;
static std::mutex mu;
static std::condition_variable cv;
static std::atomic<bool> stop_flag{false};

static void reader() {
    std::string acc;
    long need = -1;   // payload bytes (+ newline) still expected
    Cmd pending{CMD, "", ""};
    char buf[4096];
    auto push = [](Cmd c) { c.t_rx = now_ms(); { std::lock_guard<std::mutex> l(mu); q.push_back(std::move(c)); } cv.notify_one(); };
    for (;;) {
        ssize_t r = read(0, buf, sizeof buf);
        if (r <= 0) break;
        for (ssize_t i = 0; i < r; ++i) {
            if (buf[i] == 0x18) { stop_flag = true; pace::kick(); continue; }
            acc.push_back(buf[i]);
        }
        for (;;) {
            if (need >= 0) {
                if ((long)acc.size() < need + 1) break;
                pending.payload = acc.substr(0, need);
                acc.erase(0, need + 1);
                need = -1;
                push(pending);
                continue;
            }
            size_t nl = acc.find('\n');
            if (nl == std::string::npos) break;
            std::string line = acc.substr(0, nl);
            acc.erase(0, nl + 1);
            if (!line.empty() && line.back() == '\r') line.pop_back();
            // live controls: applied here, so they take effect mid-reply (the main thread is busy decoding)
            if (line.rfind("/rate ", 0) == 0) { pace::set_rate(atof(line.c_str() + 6)); continue; }
            if (line.rfind("/yield ", 0) == 0) { pace::set_yield(line.find("on") != std::string::npos); continue; }
            long n = -1;
            if (line.rfind("/system ", 0) == 0) { n = atol(line.c_str() + 8); pending = {SYSTEM, line, ""}; }
            else if (line.rfind("/hist ", 0) == 0) { char role = 'U'; sscanf(line.c_str() + 6, " %c %ld", &role, &n); pending = {HIST, std::string(1, role), ""}; }
            else if (line.rfind("/draft ", 0) == 0) { n = atol(line.c_str() + 7); pending = {DRAFT, line, ""}; }
            if (n >= 0 && n < (1 << 22)) { need = n; continue; }
            push({line.size() && line[0] == '/' ? CMD : PROMPT, line, ""});
        }
    }
    push({END, "", ""});
}
static Cmd pop() {
    std::unique_lock<std::mutex> l(mu);
    cv.wait(l, [] { return !q.empty(); });
    while (q.size() >= 2 && q[0].k == DRAFT && q[1].k == DRAFT) q.pop_front();   // only the latest draft matters
    Cmd c = std::move(q.front()); q.pop_front();
    return c;
}

// ---- conversation
enum Think { OFF = 0, LOW, MEDIUM, XHIGH };
struct Session {
    int pos = 0, p = 0;                 // next KV slot; next text rope id (trails pos after an image)
    bool open_reply = false;
    std::string system, sys_key;        // system prompt; the (system, think) the cached state was built for
    int think = OFF;
    std::vector<std::pair<char, std::string>> hist;
    // the conversation so far as text (the app's /hist turns, then every finished user/assistant pair), so
    // that when the context fills the engine can drop the OLDEST turns and re-read the recent ones
    std::vector<std::pair<char, std::string>> conv;
    bool ctx_ready = false;
    // the turn being prepared
    bool turn = false, reset_pending = false;
    std::vector<int> head;              // its head tokens (close of the last reply, replayed turns, "user\n")
    std::string img_path; std::vector<float> img_emb; int gh = 0, gw = 0;
    std::vector<int> drafted;           // message tokens already read on top of snapshot B
    Snap sys, a, b;                     // after the system prompt; turn start; after head (+ image)
    int n_gen = 512, reserve = 0;
    double eager_ms = 0; int eager_tokens = 0;
    std::string img_error;
};
static Session S;
// constrained decoding (/grammar): the armed grammar and the vocabulary as output bytes (built at the first /grammar)
static nnopt_grammar::Constraint G;
static nnopt_grammar::Vocab GV;
static std::string g_model_dir, g_kernel_dir, g_vision_path;

static const char * reasoning(int t) {
    if (t == XHIGH) return "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, "
                           "consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.";
    if (t == LOW) return "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion "
                         "without unnecessary elaboration.";
    return "";   // medium and off: the template adds no instruction
}
static std::string trim(const std::string & x) {
    size_t a = 0, b = x.size();
    while (a < b && isspace((unsigned char)x[a])) ++a;
    while (b > a && isspace((unsigned char)x[b - 1])) --b;
    return x.substr(a, b - a);
}
// the app's one-line form: whitespace runs collapsed to one space
static std::string collapse(const std::string & x) {
    std::string o; bool sp = false;
    for (char c : x) { if (isspace((unsigned char)c)) sp = true; else { if (sp && !o.empty()) o += ' '; sp = false; o += c; } }
    if (sp && !o.empty()) o += ' ';
    return o;
}

// Run tokens (or image rows) at S.pos with the given rope ids; returns the batch row of the last one.
static int run(const int * toks, const float * emb, int n, const std::array<int, 3> * ids) {
    if (n <= 0) return 0;
    if (S.pos + n > B.ctx) die("context overflow");
    set_rope_rows(S.pos, ids, n);
    int last = 0;
    const double t0 = now_ms();
    for (int i = 0; i < n; i += TB) {
        const int T = std::min(TB, n - i);
        forward(toks + i, T, S.pos, n < 64, emb ? emb + (size_t)i * M.n_embd : nullptr);
        capture_h(S.pos, T);
        S.pos += T; last = T - 1;
        if (n > 64 && now_ms() - t0 > 5000 && (i / TB) % 16 == 0) { fprintf(stderr, "[prefill] %d/%d\n", i + T, n); fflush(stderr); }
    }
    return last;
}
static int run_text(const std::vector<int> & t) {
    std::vector<std::array<int, 3>> ids;
    for (size_t i = 0; i < t.size(); ++i, ++S.p) ids.push_back({S.p, S.p, S.p});
    return run(t.data(), nullptr, (int)t.size(), ids.data());
}

static void ensure_ctx(Tokenizer & tok) {
    if (S.ctx_ready) return;
    const std::string key = S.system + '\x1f' + std::to_string(S.think);
    if (S.sys.valid && S.sys_key == key) {
        snap_load(S.sys); S.pos = S.sys.pos; S.p = S.sys.p;
    } else {
        reset_state(); S.pos = 0; S.p = 0;
        const std::string ri = reasoning(S.think), sys = trim(S.system);
        std::string head;
        if (!sys.empty()) head = "<|im_start|>system\n" + (ri.empty() ? "" : ri + "\n\n") + sys + "<|im_end|>\n";
        else if (!ri.empty()) head = "<|im_start|>system\n" + ri + "<|im_end|>\n";
        const double t0 = now_ms();
        if (!head.empty()) run_text(tok.encode(head));
        snap_save(S.sys, S.pos, S.p); S.sys_key = key;
        fprintf(stderr, "[serve] system prompt: %d tokens in %.0f ms (cached for new chats)\n", S.pos, now_ms() - t0);
    }
    S.ctx_ready = true; S.open_reply = false;
}

static void begin_turn(Tokenizer & tok) {
    if (S.turn) return;
    ensure_ctx(tok);
    snap_save(S.a, S.pos, S.p);
    std::string h = S.open_reply ? "<|im_end|>\n" : "";
    for (auto & t : S.hist) {
        h += std::string("<|im_start|>") + (t.first == 'A' ? "assistant" : "user") + "\n" + t.second + "<|im_end|>\n";
        S.conv.push_back(t);
    }
    S.hist.clear();
    h += "<|im_start|>user\n";
    S.head = tok.encode(h);
    run_text(S.head);
    snap_save(S.b, S.pos, S.p);
    S.turn = true; S.drafted.clear(); S.img_path.clear(); S.img_emb.clear();
}
// back to the turn start and re-read the head (an image was removed or replaced)
static void rewind_to_head() {
    snap_load(S.a); S.pos = S.a.pos; S.p = S.a.p;
    run_text(S.head);
    snap_save(S.b, S.pos, S.p);
    S.drafted.clear(); S.img_path.clear(); S.img_emb.clear();
}
static void rewind_to_b() { snap_load(S.b); S.pos = S.b.pos; S.p = S.b.p; S.drafted.clear(); }

static void read_image_rows(Tokenizer & tok) {
    run_text(tok.encode("<|vision_start|>"));
    std::vector<std::array<int, 3>> ids;
    const int base = S.p, n = S.gh * S.gw;
    for (int i = 0; i < n; ++i) ids.push_back({base, base + i / S.gw, base + i % S.gw});
    std::vector<int> pad(n, 0);
    run(pad.data(), S.img_emb.data(), n, ids.data());
    S.p = base + std::max(S.gh, S.gw);
    run_text(tok.encode("<|vision_end|>"));
}

// encode + read an image now; false (with a message for the user) if it cannot be used
static bool set_image(Tokenizer & tok, const std::string & path, std::string * err) {
    const double t0 = now_ms();
    begin_turn(tok);
    if (!S.img_path.empty()) rewind_to_head();
    else if (!S.drafted.empty()) rewind_to_b();
    ImageBufferU8 img;
    if (!load_image_rgb_u8(path, img)) { *err = "[could not read the image: " + img.error + "]"; return false; }
    std::vector<float> emb; int gh = 0, gw = 0, out_hidden = 0;
    try {
        OpenCLContext octx(cl.ctx, cl.dev, cl.q);
        VisionModel vis(g_vision_path, octx, g_kernel_dir);   // ~0.1 s to build; freed after, so it costs no memory between images
        out_hidden = vis.cfg().out_hidden;
        vis.encode(img.data.data(), img.H, img.W, &emb, &gh, &gw);
        CK(clFinish(cl.q));
    } catch (const std::exception & e) { *err = std::string("[vision engine could not start: ") + e.what() + "]"; return false; }
    size_t bad = 0;
    for (float v : emb) { uint32_t u; memcpy(&u, &v, 4); if (((u >> 23) & 0xFF) == 0xFF) ++bad; }
    if (bad || emb.size() != (size_t)gh * gw * out_hidden) {
        *err = "[vision engine error: the image encoder produced invalid values, so this answer would not be about your image]";
        return false;
    }
    const double tv = now_ms() - t0;
    S.img_emb = std::move(emb); S.gh = gh; S.gw = gw;
    const int p0 = S.pos;
    read_image_rows(tok);
    snap_save(S.b, S.pos, S.p);
    S.img_path = path;
    CK(clFinish(cl.q));
    const double ms = now_ms() - t0;
    S.eager_ms += ms; S.eager_tokens += S.pos - p0;
    fprintf(stderr, "IMAGE_READY %dx%d -> %d tokens, vision %.0f ms + reading %.0f ms\n", img.W, img.H, gh * gw, tv, ms - tv);
    fflush(stderr);
    return true;
}

// tokens of a message prefix that cannot change as more is typed: everything up to the last space, minus
// the last token (a safety margin; the Send-time comparison is what guarantees correctness)
static void draft(Tokenizer & tok, const std::string & raw) {
    std::string t = collapse(raw);
    size_t a = 0; while (a < t.size() && t[a] == ' ') ++a;
    t = t.substr(a);
    const size_t sp = t.rfind(' ');
    if (sp == std::string::npos) return;
    std::vector<int> stable = tok.encode(t.substr(0, sp));
    if (stable.size() < 2) return;
    stable.pop_back();
    begin_turn(tok);
    bool prefix = S.drafted.size() <= stable.size() && std::equal(S.drafted.begin(), S.drafted.end(), stable.begin());
    if (!prefix) rewind_to_b();
    std::vector<int> add(stable.begin() + S.drafted.size(), stable.end());
    if (add.empty()) return;
    const double t0 = now_ms();
    run_text(add);
    CK(clFinish(cl.q));
    S.eager_ms += now_ms() - t0; S.eager_tokens += (int)add.size();
    S.drafted = stable;
}

static void emit(const std::string & x) { fwrite(x.data(), 1, x.size(), stdout); fflush(stdout); }

static void turn_done() { fprintf(stderr, "\xE2\x9C\x93 turn\n"); fflush(stderr); }

static long vm_hwm_mb() {
    FILE * f = fopen("/proc/self/status", "r"); if (!f) return -1;
    char l[256]; long kb = -1;
    while (fgets(l, sizeof l, f)) if (!strncmp(l, "VmHWM:", 6)) kb = atol(l + 6);
    fclose(f); return kb < 0 ? -1 : kb / 1024;
}
// ---- context full: keep the recent turns
// Tokens of history kept when the conversation is re-read (BONSAI_KEEP_HIST, default 2048): re-reading runs at
// prefill speed (~15-20 tokens/s on an Adreno 840), so this bounds the pause to about two minutes.
static int keep_hist_tokens() { const char * e = getenv("BONSAI_KEEP_HIST"); return e ? std::max(0, atoi(e)) : 2048; }
// Tokens kept free for the answer when a turn starts (BONSAI_REPLY_ROOM, default 2048, at most half the
// context). A longer answer does not stop at the context end: the context is rebuilt mid-reply (below).
static int reply_room() {
    const char * e = getenv("BONSAI_REPLY_ROOM");
    return std::min({S.n_gen, e ? std::max(64, atoi(e)) : 2048, B.ctx / 2});
}
// Start the turn again with the system prompt and only the most recent turns of the transcript that fit in
// `budget` tokens (oldest dropped first; the kept part starts at a user turn). Older turns are forgotten.
static void restart_with_recent(Tokenizer & tok, int budget) {
    std::vector<std::pair<char, std::string>> keep;
    int used = 0;
    for (int i = (int)S.conv.size() - 1; i >= 0; --i) {
        const auto & t = S.conv[i];
        const int n = (int)tok.encode(std::string("<|im_start|>") + (t.first == 'A' ? "assistant" : "user") + "\n" +
                                      t.second + "<|im_end|>\n").size();
        if (used + n > budget) break;
        used += n; keep.insert(keep.begin(), t);
    }
    while (!keep.empty() && keep.front().first == 'A') keep.erase(keep.begin());
    fprintf(stderr, "[serve] context full: keeping the last %zu of %zu turns, dropping the oldest\n", keep.size(), S.conv.size());
    fflush(stderr);
    S.conv.clear(); S.hist = keep;
    S.ctx_ready = false; S.turn = false;
    begin_turn(tok);
}

// t_send: when the message arrived on stdin, so anything still queued ahead of it counts against the reply
static void reply(Tokenizer & tok, const std::string & prompt, double t_send) {
    const double eager_ms = S.eager_ms; const int eager_tokens = S.eager_tokens;
    S.eager_ms = 0; S.eager_tokens = 0;
    if (S.reset_pending && !S.img_path.empty()) rewind_to_head();
    S.reset_pending = false;
    begin_turn(tok);
    // a /grammar reply: no reasoning block, no MTP (the grammar masks the main model's logits on the host; drafts
    // would be checked against it only after the verify pass, so plain decoding is used for these short replies)
    const bool constrained = G.begin_reply(S.n_gen);   // the reply cap is its token budget
    const bool thinking = S.think != OFF && !constrained;
    const std::string user = trim(collapse(prompt));
    std::vector<int> full = tok.encode(user);
    const std::vector<int> tail = tok.encode(std::string("<|im_end|>\n<|im_start|>assistant\n") + (thinking ? "<think>\n" : "<think>\n\n</think>\n\n"));
    full.insert(full.end(), tail.begin(), tail.end());
    bool prefix = S.drafted.size() <= full.size() && std::equal(S.drafted.begin(), S.drafted.end(), full.begin());
    const int reused = prefix ? (int)S.drafted.size() : 0;
    if (!prefix) rewind_to_b();
    std::vector<int> rest(full.begin() + S.drafted.size(), full.end());
    // context: keep reply_room() free for the answer; if the conversation no longer fits, start again with the
    // system prompt, the most recent turns that fit (oldest dropped) and this message (the image, if any, is
    // re-read from its stored embeddings)
    const int room = reply_room();
    if (S.pos + (int)rest.size() + room > B.ctx) {
        fprintf(stderr, "[serve] context full (%d + %zu + %d > %d)\n", S.pos, rest.size(), room, B.ctx);
        std::vector<float> emb = std::move(S.img_emb); const int gh = S.gh, gw = S.gw; const std::string ip = S.img_path;
        const int img_rows = emb.empty() ? 0 : gh * gw + 4;
        const int fixed = S.sys.pos + 8 + img_rows + (int)full.size() + room;
        restart_with_recent(tok, std::max(0, std::min(keep_hist_tokens(), B.ctx - fixed)));
        if (!emb.empty()) { S.img_emb = std::move(emb); S.gh = gh; S.gw = gw; read_image_rows(tok); S.img_path = ip; }
        rest = full;
    }
    const int n_read = (int)rest.size();
    // MTP: the draft layer reads the last W prompt rows (their normed hidden states are kept while they are read)
    const bool mtp = g_mtp && !constrained && S.pos + n_read + g_drafts + 2 < B.ctx;
    if (mtp) { const int W = std::min(MTP_WIN, n_read); g_cap_from = S.pos + n_read - W; g_mtp_base = g_cap_from + 1; }
    int last = run_text(rest);
    g_cap_from = -1;
    logits(last);
    std::vector<float> lg;
    const double t_first = now_ms();
    stop_flag = false;
    pace::begin_reply();
    if (thinking) emit("<think>\n");
    const std::vector<int> close_ids = tok.encode("</think>\n\n");
    const int reserve = (thinking && S.reserve > 0 && S.reserve < S.n_gen) ? S.reserve : 0;
    bool closed = !thinking;
    int produced = 0;
    std::string stop_why = "length";
    SpecStats st;
    std::vector<int> gen;         // this reply's tokens so far
    std::string answer;           // and its text (for the transcript)
    int rebuilds = 0;
    // The context is full mid-reply: start again with the system prompt, the recent turns that fit, this message
    // and the last BONSAI_KEEP_REPLY (default 2048) tokens of the reply so far, then go on. Only possible while
    // that leaves room to continue; false means stop here. Returns with the logits of the last token read.
    auto continue_in_new_context = [&](bool capture) -> bool {
        const char * e = getenv("BONSAI_KEEP_REPLY");
        const int keep_reply = std::min((int)gen.size(), e ? std::max(16, atoi(e)) : 2048);
        std::vector<float> emb = std::move(S.img_emb); const int gh = S.gh, gw = S.gw; const std::string ip = S.img_path;
        const int img_rows = emb.empty() ? 0 : gh * gw + 4;
        const int fixed = S.sys.pos + 8 + img_rows + (int)full.size() + keep_reply;
        if (rebuilds >= 8 || fixed + 256 > B.ctx) { S.img_emb = std::move(emb); return false; }
        ++rebuilds;
        fprintf(stderr, "[serve] context full mid-reply after %d tokens: re-reading the recent conversation and the last %d tokens of the reply\n",
                produced, keep_reply); fflush(stderr);
        restart_with_recent(tok, std::max(0, std::min(keep_hist_tokens(), B.ctx / 2 - fixed)));
        if (!emb.empty()) { S.img_emb = std::move(emb); S.gh = gh; S.gw = gw; read_image_rows(tok); S.img_path = ip; }
        run_text(full);
        const std::vector<int> rt(gen.end() - keep_reply, gen.end());
        if (capture) { const int W = std::min(MTP_WIN, (int)rt.size()); g_cap_from = S.pos + (int)rt.size() - W; g_mtp_base = g_cap_from + 1; }
        const int lr = run_text(rt);
        g_cap_from = -1;
        logits(lr);
        return true;
    };
    if (mtp) {
        // speculative decoding: tokens come from spec_decode in order; it stops when on_tok says so
        bool force_close = false, hit_len = false; int last_tok = -1;
        auto on_tok = [&](int t) -> bool {
            if (tok.is_eog(t)) { stop_why = "stop"; return false; }
            pace::token(stop_flag);
            if (stop_flag) { stop_why = "user stop"; return false; }
            if (!closed && reserve > 0 && produced >= S.n_gen - reserve) { force_close = true; return false; }
            const std::string piece = tok.piece(t);
            if (piece.find("</think>") != std::string::npos) closed = true;
            emit(piece); answer += piece; gen.push_back(t);
            ++produced; last_tok = t;
            if (produced >= S.n_gen) { hit_len = true; return false; }
            return true;
        };
        std::vector<int> win = rest;
        for (;;) {
            // rope rows for the positions this phase can reach (text positions continue from S.p)
            const int n_rows = std::min(B.ctx - S.pos, S.n_gen - produced + g_drafts + 8);
            std::vector<std::array<int, 3>> ids;
            for (int i = 0; i < n_rows; ++i) ids.push_back({S.p + i, S.p + i, S.p + i});
            set_rope_rows(S.pos, ids.data(), n_rows);
            const int P0 = S.pos;
            const int P = spec_decode(P0, win, on_tok, st);
            S.p += P - P0; S.pos = P;
            spec_flush();
            if (hit_len) {   // plain decoding runs the last token through the model before it stops: so do we
                if (S.pos + 1 <= B.ctx) run_text(std::vector<int>{last_tok});
                break;
            }
            if (!force_close) {
                // spec_decode also returns at the end of the context (the last token handed out is not read yet)
                if (stop_why == "length" && !gen.empty() && S.pos + g_drafts + 2 >= B.ctx && continue_in_new_context(true)) {
                    win.assign(gen.end() - std::min((int)gen.size(), MTP_WIN), gen.end());
                    continue;
                }
                break;
            }
            // reasoning used everything but the answer's share: close the block through the model, then go on
            force_close = false;
            if (S.pos + (int)close_ids.size() + g_drafts + 2 >= B.ctx) break;
            emit("</think>\n\n");
            closed = true;
            const int W = std::min(MTP_WIN, (int)close_ids.size());
            g_cap_from = S.pos + (int)close_ids.size() - W; g_mtp_base = g_cap_from + 1;
            const int lr = run_text(close_ids);
            g_cap_from = -1;
            logits(lr);
            win = close_ids;
        }
    } else {
        for (int i = 0; i < S.n_gen; ++i) {   // the context end is handled below (continue_in_new_context)
            int t;
            if (constrained) {   // mask the logits on the host: tokens that break the grammar -> -inf, then argmax
                read_logits(lg);
                G.mask(lg.data(), (int)lg.size(), GV);
                t = argmax(lg);
                G.accept(t, GV);
            } else t = argmax_gpu();   // 4 bytes back instead of the 1 MB of logits
            if (tok.is_eog(t)) { stop_why = "stop"; break; }
            pace::token(stop_flag);
            if (stop_flag) { stop_why = "user stop"; break; }
            if (!closed && reserve > 0 && produced >= S.n_gen - reserve) {
                // reasoning has used everything but the answer's share: close the block through the model
                if (S.pos + (int)close_ids.size() >= B.ctx) break;
                emit("</think>\n\n");
                run_text(close_ids);
                closed = true;
                logits(0);
                continue;
            }
            const std::string piece = tok.piece(t);
            if (piece.find("</think>") != std::string::npos) closed = true;
            emit(piece); answer += piece; gen.push_back(t);
            ++produced;
            if (S.pos + 1 > B.ctx) {
                if (continue_in_new_context(false)) continue;   // t is part of the re-read reply
                break;
            }
            run_text(std::vector<int>{t});
            if (constrained && G.finished()) { stop_why = "stop"; break; }   // only EOG can follow: skip that step
            logits(0);
        }
    }
    const double t_end = now_ms();
    {   // the transcript keeps the visible answer (a reasoning block is not replayed, as the chat template drops it)
        std::string vis = answer;
        const size_t ce = vis.rfind("</think>");
        if (ce != std::string::npos) vis = vis.substr(ce + 8);
        else if (thinking) vis.clear();
        S.conv.push_back({'U', user});
        S.conv.push_back({'A', trim(vis)});
    }
    S.open_reply = true; S.turn = false; S.drafted.clear(); S.img_path.clear(); S.img_emb.clear();
    fprintf(stderr, "\n[serve] turn: %d tokens read at Send (%d reused from the draft), %d read early in %.0f ms, "
                    "first token %.0f ms after Send, %d tokens, %s\n",
            n_read, reused, eager_tokens, eager_ms, t_first - t_send, produced, stop_why.c_str());
    if (constrained) { fprintf(stderr, "%s\n", G.end_reply().c_str()); fflush(stderr); }
    if (mtp) fprintf(stderr, "[mtp] %d drafts per step: %d verify steps, %d drafts accepted (%.2f tokens per step), %d plain steps\n",
                     g_drafts, st.steps, st.accepted, st.steps ? (double)(st.accepted + st.steps) / st.steps : 0.0, st.plain);
    fprintf(stderr, "BENCHMARK time_to_first_token_sec: %.3f\n", (t_first - t_send) / 1000.0);
    fprintf(stderr, "BENCHMARK prefill_tokens_per_sec: %.3f\n", t_first > t_send ? n_read / ((t_first - t_send) / 1000.0) : 0.0);
    fprintf(stderr, "BENCHMARK decode_tokens_per_sec: %.3f\n", produced > 1 && t_end > t_first ? (produced - 1) / ((t_end - t_first) / 1000.0) : 0.0);
    fprintf(stderr, "BENCHMARK context_tokens: %d\n", S.pos);
    fprintf(stderr, "BENCHMARK peak_cpu_memory_mb: %ld\n", vm_hwm_mb());
    fflush(stderr);
}

static int main_loop(Tokenizer & tok, int n_gen) {
    S.n_gen = n_gen;
    S.think = getenv("BONSAI_THINK") ? XHIGH : OFF;
    std::thread(reader).detach();
    fprintf(stderr, "VLM_READY\nSERVE_READY stop\n"); fflush(stderr);
    for (;;) {
        Cmd c = pop();
        if (c.k == END) break;
        if (c.k == SYSTEM) { if (c.payload != S.system) { S.system = c.payload; } continue; }
        if (c.k == HIST) { S.hist.push_back({c.line == "A" ? 'A' : 'U', c.payload}); continue; }
        if (c.k == DRAFT) { draft(tok, c.payload); continue; }
        if (c.k == PROMPT) {
            if (!S.img_error.empty()) {
                emit(S.img_error); S.img_error.clear();
                if (S.turn) { snap_load(S.a); S.pos = S.a.pos; S.p = S.a.p; S.turn = false; }   // drop the unanswered head
            } else reply(tok, c.line, c.t_rx);
            turn_done();
            continue;
        }
        const std::string & l = c.line;
        if (l.rfind("/newchat", 0) == 0) {
            S.ctx_ready = false; S.turn = false; S.open_reply = false; S.drafted.clear(); S.img_path.clear(); S.img_emb.clear();
            S.reset_pending = false; S.img_error.clear();
            S.hist.clear(); S.system.clear(); S.conv.clear();   // /system and /hist that follow describe the new conversation
            fprintf(stderr, "[serve] new conversation\n"); fflush(stderr);
        } else if (l.rfind("/params ", 0) == 0) {
            int mt = 0, rsv = -1;
            if (sscanf(l.c_str() + 8, "%d %d", &mt, &rsv) >= 1 && mt > 0) S.n_gen = mt;
            if (rsv >= 0) S.reserve = rsv;
        } else if (l.rfind("/grammar ", 0) == 0 || l == "/grammar") {
            if (!GV.ready) {
                const double t0 = now_ms();
                GV.build((int)tok.text.size(), [&](int i) { return tok.piece(i); },
                         [&](int i) { return tok.type[i] != 1 && tok.type[i] != 6; }, tok.eog);
                fprintf(stderr, "[grammar] vocabulary indexed in %.0f ms\n", now_ms() - t0);
            }
            std::string msg;
            if (G.command(l.size() > 9 ? l.substr(9) : "", &msg)) fprintf(stderr, "GRAMMAR_READY %s\n", msg.c_str());
            else fprintf(stderr, "GRAMMAR_ERROR %s\n", msg.c_str());
            fflush(stderr);
        } else if (l.rfind("/mtp ", 0) == 0) {
            const bool on = l.find("on") != std::string::npos;
            g_mtp = on && g_mtp_loaded;
            fprintf(stderr, "[serve] mtp %s%s\n", g_mtp ? "on" : "off", on && !g_mtp_loaded ? " (no mtp.tqb loaded)" : ""); fflush(stderr);
        } else if (l.rfind("/think ", 0) == 0) {
            const std::string m = trim(l.substr(7));
            const int t = m == "xhigh" || m == "on" || m == "1" ? XHIGH : m == "low" ? LOW : m == "medium" ? MEDIUM : OFF;
            if (t != S.think) { S.think = t; fprintf(stderr, "[serve] thinking %s (from the next new conversation)\n", m.c_str()); fflush(stderr); }
        } else if (l.rfind("/reset", 0) == 0) {
            S.reset_pending = true;
        } else if (l.rfind("/image ", 0) == 0) {
            const std::string path = trim(l.substr(7));
            S.reset_pending = false;
            if (path == S.img_path && S.turn) continue;   // already read (sent at attach time)
            std::string err;
            if (!set_image(tok, path, &err)) {
                // answer the next message with the error rather than silently about no image
                fprintf(stderr, "%s\n", err.c_str()); fflush(stderr);
                S.img_error = err;
            }
        } else if (l == "/quit") {
            break;
        } else {
            reply(tok, l, c.t_rx); turn_done();   // an unknown "/..." line is a message, as in bonsai-27b
        }
    }
    return 0;
}
}  // namespace serve

// The optional MTP draft head (weights/mtp.tqb next to model.tqb, from scripts/convert_mtp.py). BONSAI_MTP=0 skips
// it (no extra memory); BONSAI_MTP_DRAFTS = drafts per verify pass (1..3, default 1).
static void load_mtp(const std::string & model_path) {
    if (getenv("BONSAI_MTP") && !atoi(getenv("BONSAI_MTP"))) return;
    std::string p = getenv("BONSAI_MTP_FILE") ? getenv("BONSAI_MTP_FILE") : model_path.substr(0, model_path.find_last_of('/') + 1) + "mtp.tqb";
    struct stat st;
    if (stat(p.c_str(), &st) != 0) return;
    load_tqb(p, false);
    upload_embedding();
    g_mtp_loaded = g_mtp = true;
    if (getenv("BONSAI_MTP_DRAFTS")) g_drafts = std::max(1, std::min(3, atoi(getenv("BONSAI_MTP_DRAFTS"))));
    if (getenv("BONSAI_MTP_Q4Q")) g_q4q = atoi(getenv("BONSAI_MTP_Q4Q"));
    fprintf(stderr, "[mtp] draft head loaded: %d drafts per verify pass\n", g_drafts);
}

int main(int argc, char ** argv) {
    const double t_start = now_ms();
    std::string model_dir = ".", kernel_dir = ".", weights_path, prompt_file, score_file, out_path, metrics_path, tok_ids_file;
    std::string image_path, vision_path, vision_dump;
    int max_new = 32, top_k = 10, repeat = 1; bool ignore_eos = false, interactive = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) die("missing value for %s", a.c_str()); return argv[++i]; };
        if (a == "--model-dir") model_dir = next();
        else if (a == "--kernel-dir") kernel_dir = next();
        else if (a == "--weights") weights_path = next();
        else if (a == "--prompt-file") prompt_file = next();
        else if (a == "--score-tokens") score_file = next();
        else if (a == "--max-new-tokens") max_new = atoi(next().c_str());
        else if (a == "--top-k") top_k = atoi(next().c_str());
        else if (a == "--repeat") repeat = std::max(1, atoi(next().c_str()));
        else if (a == "--ignore-eos") ignore_eos = true;
        else if (a == "--out") out_path = next();
        else if (a == "--metrics") metrics_path = next();
        else if (a == "--tokenize") tok_ids_file = next();   // debug: print the prompt tokens and exit
        else if (a == "--image") image_path = next();          // put this image before the prompt text
        else if (a == "--vision") vision_path = next();        // vision tower weights (default model-dir/vision.nnb)
        else if (a == "--vision-dump") vision_dump = next();   // write the image embeddings (compare_vision.py format)
        else if (a == "--interactive") interactive = true;      // warm session, see namespace serve
        else if (a == "--max-tokens") max_new = atoi(next().c_str());
        else if (a == "--temperature" || a == "--image-size") next();   // accepted for compatibility; greedy, size via BONSAI_VIS_MAX_PX
        else die("unknown argument %s", a.c_str());
    }
    if (interactive) {
        // a work dir holding weights/ and kernels/
        auto exists = [](const std::string & f) { struct stat st; return stat(f.c_str(), &st) == 0; };
        if (!exists(model_dir + "/model.tqb") && exists("weights/model.tqb")) model_dir = "weights";
        if (!exists(kernel_dir + "/kernels.cl") && exists("kernels/kernels.cl")) kernel_dir = "kernels";
    }
    g_profile = getenv("NNOPT_PROFILE") != nullptr;
    pace::init();
    if (getenv("NNOPT_PAIR")) g_pair = atoi(getenv("NNOPT_PAIR"));
    if (getenv("NNOPT_SK_GROUPS")) g_sk_groups = atoi(getenv("NNOPT_SK_GROUPS"));
    g_debug = getenv("NNOPT_DEBUG") ? atoi(getenv("NNOPT_DEBUG")) : 0;
    if (getenv("BONSAI_ATTN_SPLIT_MIN")) g_split_min = atoi(getenv("BONSAI_ATTN_SPLIT_MIN"));
    if (getenv("BONSAI_ATTN_NQ")) g_split_nq = atoi(getenv("BONSAI_ATTN_NQ")) == 2 ? 2 : 4;
    if (const char * a = getenv("BONSAI_ATTN")) g_attn_force = !strcmp(a, "exact") ? 1 : !strcmp(a, "split") ? 2 : 0;
    if (const char * a = getenv("BONSAI_ATTN_DEC")) g_dec = !strcmp(a, "v3") ? 0 : !strcmp(a, "v4") ? 1 : 2;
    if (getenv("BONSAI_AD_TM")) { const int v = atoi(getenv("BONSAI_AD_TM")); g_ad_tm = v == 1 || v == 4 ? v : 2; }
    if (getenv("BONSAI_AD_QG")) g_ad_qg = atoi(getenv("BONSAI_AD_QG")) ? 1 : 0;
    if (getenv("BONSAI_DEC_SPLITS")) g_dec_splits = std::max(1, std::min(TB * kMaxSplits, atoi(getenv("BONSAI_DEC_SPLITS"))));
    // prompt tokens per forward pass (debug override: NNOPT_PREFILL_BATCH=1 runs the prompt token by token)
    const int PB = getenv("NNOPT_PREFILL_BATCH") ? std::max(1, std::min(TB, atoi(getenv("NNOPT_PREFILL_BATCH")))) : TB;
    Tokenizer tok;
    if (!tok.load(model_dir + "/tokenizer.tkb")) die("cannot load %s/tokenizer.tkb", model_dir.c_str());
    if (!tok_ids_file.empty()) {
        std::vector<int> ids = tok.encode(apply_template(read_file(tok_ids_file)));
        for (size_t i = 0; i < ids.size(); ++i) printf("%s%d", i ? "," : "", ids[i]);
        printf("\n");
        return 0;
    }
    if (interactive) {
        init_cl(read_file(kernel_dir + "/kernels.cl"), kernel_dir + "/cache");
        const std::string mp = weights_path.empty() ? model_dir + "/model.tqb" : weights_path;
        load_model(mp);
        load_mtp(mp);
        // context: BONSAI_CTX (the app's request) or kMaxCtx. KV is 64 KB a token (16 attention layers).
        const int want = getenv("BONSAI_CTX") ? atoi(getenv("BONSAI_CTX")) : kMaxCtx;
        alloc_bufs(std::max(512, std::min(kMaxCtx, want)) / 256 * 256);
        alloc_mtp_bufs();
        g_profile = false;
        setenv("BONSAI_VIS_RESERVE_MB", "0", 0);
        serve::g_model_dir = model_dir; serve::g_kernel_dir = kernel_dir;
        serve::g_vision_path = vision_path.empty() ? model_dir + "/vision.nnb" : vision_path;
        CK(clFinish(cl.q));
        fprintf(stderr, "[load] ready in %.0f ms, context %d, GPU buffers %.0f MB%s\n", now_ms() - t_start, B.ctx,
                g_buf_bytes / 1048576.0, g_mtp_loaded ? " (with the MTP draft head)" : ""); fflush(stderr);
        return serve::main_loop(tok, max_new > 32 ? max_new : 512);
    }
    const bool vision_only = !image_path.empty() && !vision_dump.empty() && prompt_file.empty() && score_file.empty();
    if (!vision_only && (out_path.empty() || prompt_file.empty() == score_file.empty())) {
        fprintf(stderr, "usage: bonsai (--prompt-file F [--image I] --max-new-tokens N [--ignore-eos] | --score-tokens J --top-k K) "
                        "[--repeat R] --out O [--metrics M] [--model-dir D]\n"
                        "       bonsai --image I --vision-dump O     (vision tower only)\n");
        return 2;
    }
    if (!image_path.empty() && !score_file.empty()) die("--image is not supported with --score-tokens");

    // ---- image: run the vision tower BEFORE the text model is loaded. The tower uploads one block at a time
    // and is freed when it returns, so its memory and the 6.4 GB of text weights are never resident together.
    std::vector<float> img_emb;
    int gh = 0, gw = 0;
    double vision_ms = 0;
    bool cl_ready = false;
    if (!image_path.empty()) {
        init_cl(read_file(kernel_dir + "/kernels.cl"), kernel_dir + "/cache");
        cl_ready = true;
        const double tv = now_ms();
        ImageBufferU8 img;
        if (!load_image_rgb_u8(image_path, img)) die("%s", img.error.c_str());
        fprintf(stderr, "[vision] decode %dx%d image %.0f ms\n", img.W, img.H, now_ms() - tv);
        int out_hidden = 0;
        // The tower's memory guard reserves room for a resident text model (bonsai-27b's numbers). Here the
        // text model is not loaded yet, so nothing is reserved. Resolution: BONSAI_VIS_MAX_PX (pixels,
        // default 131072 = about 128 image tokens; 1003520 is Qwen's full default).
        setenv("BONSAI_VIS_RESERVE_MB", "0", 0);
        {
            OpenCLContext octx(cl.ctx, cl.dev, cl.q);
            VisionModel vis(vision_path.empty() ? model_dir + "/vision.nnb" : vision_path, octx, kernel_dir);
            out_hidden = vis.cfg().out_hidden;
            vis.encode(img.data.data(), img.H, img.W, &img_emb, &gh, &gw);
            CK(clFinish(cl.q));
        }
        vision_ms = now_ms() - tv;
        if (img_emb.size() != (size_t)gh * gw * out_hidden) die("vision tower returned %s%d values", "", (int)img_emb.size());
        // NaN/inf by bit pattern (vision_model.cpp is built with -ffast-math, where isfinite() may fold to true).
        // One bad value poisons the recurrent state of every later token, so stop here instead.
        size_t bad = 0;
        for (float v : img_emb) { uint32_t u; memcpy(&u, &v, 4); if (((u >> 23) & 0xFF) == 0xFF) ++bad; }
        fprintf(stderr, "[vision] %dx%d image -> %dx%d grid = %d tokens in %.0f ms\n", img.W, img.H, gw, gh, gh * gw, vision_ms);
        if (bad) die("vision tower produced %s%d non-finite values", "", (int)bad);
        if (!vision_dump.empty()) {
            FILE * f = fopen(vision_dump.c_str(), "wb");
            if (!f) die("cannot write %s", vision_dump.c_str());
            const int hdr[3] = {gh, gw, out_hidden};
            fwrite(hdr, 4, 3, f); fwrite(img_emb.data(), 4, img_emb.size(), f); fclose(f);
            if (vision_only) return 0;
        }
    }
    const int n_img = gh * gw;

    std::vector<int> prompt;
    int img_at = -1;   // index of the first image position in `prompt`
    if (!prompt_file.empty() && n_img) {
        const std::vector<int> pad = tok.encode("<|image_pad|>");
        if (pad.size() != 1) die("tokenizer has no <|image_pad|> token");
        const std::vector<int> pre = tok.encode(std::string(kTemplateHead) + "<|vision_start|>");
        const std::vector<int> post = tok.encode("<|vision_end|>" + template_tail(read_file(prompt_file)));
        img_at = (int)pre.size();
        prompt = pre;
        prompt.insert(prompt.end(), n_img, pad[0]);   // placeholders: these positions take img_emb rows
        prompt.insert(prompt.end(), post.begin(), post.end());
    } else if (!prompt_file.empty()) prompt = tok.encode(apply_template(read_file(prompt_file)));
    else {
        JVal j = parse_json(read_file(score_file));
        for (auto & v : j["tokens"].arr) prompt.push_back((int)v.num);
    }
    const int Lp = (int)prompt.size();
    if (Lp == 0) die("empty input");
    for (int t : prompt) if (t < 0 || t >= (int)tok.text.size()) die("token id %s%d out of range", "", t);
    const int need = score_file.empty() ? Lp + max_new : Lp;
    const int ctx = (need + 16 + 255) / 256 * 256;
    if (ctx > kMaxCtx) die("context %s%d exceeds the 16384-token cap", "", ctx);

    // multimodal position ids (llama.cpp mtmd set_position_mrope_2d): text advances t = h = w together; image
    // tokens share t and carry their grid row / column in h / w; text after the image resumes at
    // t + max(rows, cols).
    std::vector<std::array<int, 3>> thw;
    if (n_img) {
        int p = 0;
        for (int i = 0; i < img_at; ++i, ++p) thw.push_back({p, p, p});
        for (int i = 0; i < n_img; ++i) thw.push_back({p, p + i / gw, p + i % gw});
        p += std::max(gh, gw);
        for (int i = img_at + n_img; i < Lp; ++i, ++p) thw.push_back({p, p, p});
    }

    if (!cl_ready) init_cl(read_file(kernel_dir + "/kernels.cl"), kernel_dir + "/cache");
    const std::string mpath = weights_path.empty() ? model_dir + "/model.tqb" : weights_path;
    load_model(mpath);
    if (score_file.empty()) load_mtp(mpath);
    // BONSAI_DEPTH_BENCH="1024,4096,...": decode speed at those KV depths without prefilling them (the KV
    // rows are zeros; attention costs the same whatever the values). Allocates the full kMaxCtx context,
    // so it also measures peak memory at the cap. BONSAI_DEPTH_BENCH_N decode steps per depth (default 16).
    const char * depth_bench = getenv("BONSAI_DEPTH_BENCH");
    const bool selftest = getenv("BONSAI_ATTN_SELFTEST") != nullptr;
    alloc_bufs(depth_bench || selftest ? kMaxCtx : ctx);
    alloc_mtp_bufs();
    set_rope_positions(thw);
    CK(clFinish(cl.q));
    const double load_ms = now_ms() - t_start;
    fprintf(stderr, "[load] ready in %.0f ms, %d prompt tokens, ctx %d, GPU buffers %.0f MB%s\n", load_ms, Lp, B.ctx,
            g_buf_bytes / 1048576.0, g_mtp_loaded ? " (with the MTP draft head)" : "");
    // BONSAI_ATTN_CHECK="4096,8192,15360": read the real prompt (attention path as configured) and at each of
    // those depths run the next token twice from the same state, split vs exact attention, and compare the
    // logits; then read the rest of the prompt and decode --max-new-tokens greedily.
    if (const char * chk = getenv("BONSAI_ATTN_CHECK")) {
        serve::Snap snap;
        std::vector<float> la, lb;
        int pos = 0;
        auto prefill_to = [&](int end) {
            const double t0 = now_ms(); const int from = pos;
            while (pos < end) { const int T = std::min(TB, end - pos); forward(&prompt[pos], T, pos, false); pos += T; }
            CK(clFinish(cl.q));
            if (end > from) fprintf(stderr, "[check] read %d..%d: %.1f tok/s\n", from, end, (end - from) / ((now_ms() - t0) / 1000.0));
        };
        for (const char * c = chk; *c;) {
            const int d = atoi(c);
            if (d < 2 || d > Lp) die("check depth %s%d beyond the prompt", "", d);
            prefill_to(d - 1);
            serve::snap_save(snap, pos, 0);
            const int keep = g_attn_force;
            g_attn_force = 2; forward(&prompt[d - 1], 1, d - 1, true); logits(0); read_logits(la);
            serve::snap_load(snap);
            g_attn_force = 1; forward(&prompt[d - 1], 1, d - 1, true); logits(0); read_logits(lb);
            serve::snap_load(snap);
            g_attn_force = keep;
            double dot = 0, na = 0, nb = 0, md = 0, mx = 0;
            for (int i = 0; i < M.vocab; ++i) {
                dot += (double)la[i] * lb[i]; na += (double)la[i] * la[i]; nb += (double)lb[i] * lb[i];
                md = std::max(md, (double)fabsf(la[i] - lb[i])); mx = std::max(mx, (double)fabsf(lb[i]));
            }
            auto top = [&](const std::vector<float> & v) { std::vector<int> ix(M.vocab); for (int i = 0; i < M.vocab; ++i) ix[i] = i;
                std::partial_sort(ix.begin(), ix.begin() + 5, ix.end(), [&](int x, int y) { return v[x] > v[y]; }); ix.resize(5); return ix; };
            const auto ta = top(la), tb = top(lb);
            int ov = 0; for (int x : ta) for (int y : tb) ov += x == y;
            fprintf(stderr, "[check] depth %d: cosine %.6f, argmax split %d exact %d (%s), top5 overlap %d/5, max|diff| %.3f of max|logit| %.1f\n",
                    d, dot / sqrt(na * nb), ta[0], tb[0], ta[0] == tb[0] ? "same" : "DIFFERENT", ov, md, mx);
            fflush(stderr);
            forward(&prompt[d - 1], 1, d - 1, true); pos = d;   // continue on the configured path
            while (*c && *c != ',') ++c;
            if (*c == ',') ++c;
        }
        prefill_to(Lp - 1);
        std::vector<float> lg; std::string text; int cur = prompt[Lp - 1];
        const double t0 = now_ms();
        for (int i = 0; i < max_new && pos < B.ctx; ++i) {
            forward(&cur, 1, pos, true); ++pos; logits(0); read_logits(lg);
            cur = argmax(lg); text += tok.piece(cur);
        }
        fprintf(stderr, "[check] decode at %d: %.2f tok/s\n[check] text: %s\n", pos, max_new / ((now_ms() - t0) / 1000.0), text.c_str());
        return 0;
    }
    // BONSAI_ATTN_SELFTEST: random q / K / V, the exact `attn` (fp32 path) vs the split kernels on the same
    // data, at several (pos0, T); prints the largest difference relative to the largest output.
    if (selftest) {
        const int hd = M.head_dim, qfs = 2 * M.n_head * hd, kvs = M.n_head_kv * hd;
        int il = 0; while (!B.kc[il]) ++il;
        std::mt19937 rng(7); std::normal_distribution<float> N(0.f, 1.f);
        auto f2h = [](float f) { uint32_t x; memcpy(&x, &f, 4); const uint32_t s = (x >> 16) & 0x8000; int e = ((x >> 23) & 255) - 112;
            uint32_t m = x & 0x7fffff; if (e <= 0) return (uint16_t)s; if (e >= 31) return (uint16_t)(s | 0x7c00);
            uint32_t r = ((uint32_t)e << 10) | (m >> 13); const uint32_t rem = m & 0x1fff; if (rem > 0x1000 || (rem == 0x1000 && (r & 1))) ++r; return (uint16_t)(s | r); };
        std::vector<uint16_t> kv((size_t)B.ctx * kvs);
        for (auto & x : kv) x = f2h(N(rng)); CK(clEnqueueWriteBuffer(cl.q, B.kc[il], CL_TRUE, 0, kv.size() * 2, kv.data(), 0, nullptr, nullptr));
        for (auto & x : kv) x = f2h(N(rng)); CK(clEnqueueWriteBuffer(cl.q, B.vc[il], CL_TRUE, 0, kv.size() * 2, kv.data(), 0, nullptr, nullptr));
        const int cases[][2] = {{0, 1}, {5, 1}, {0, 8}, {100, 8}, {1000, 1}, {1023, 8}, {3000, 3}, {5000, 1}, {200, 6},
                                {8191, 1}, {12000, 5}, {15871, 1}, {16376, 8}};
        double worst = 0;
        for (auto & c : cases) {
            const int pos0 = c[0], T = c[1];
            std::vector<float> q((size_t)T * qfs);
            for (auto & x : q) x = N(rng) * 2.0f;
            CK(clEnqueueWriteBuffer(cl.q, B.qf, CL_TRUE, 0, q.size() * 4, q.data(), 0, nullptr, nullptr));
            std::vector<float> a((size_t)T * M.n_head * hd), b(a.size());
            launch2("attn", (size_t)M.n_head * 256, T, 256, B.qf, B.kc[il], B.vc[il], pos0 + 1, M.n_head_kv,
                    M.n_head / M.n_head_kv, 1.0f / sqrtf((float)hd), 0, B.att, qfs, M.n_head * hd, B.sc, B.ctx);
            CK(clEnqueueReadBuffer(cl.q, B.att, CL_TRUE, 0, a.size() * 4, a.data(), 0, nullptr, nullptr));
            attn_split(B.kc[il], B.vc[il], pos0, T);
            CK(clEnqueueReadBuffer(cl.q, B.att, CL_TRUE, 0, b.size() * 4, b.data(), 0, nullptr, nullptr));
            double md = 0, mr = 0; bool fin = true;
            for (size_t i = 0; i < a.size(); ++i) { md = std::max(md, (double)fabsf(a[i] - b[i])); mr = std::max(mr, (double)fabsf(a[i])); fin = fin && std::isfinite(b[i]); }
            const double rel = mr > 0 ? md / mr : md;
            worst = std::max(worst, fin ? rel : 1e9);
            fprintf(stderr, "[selftest] pos0 %5d T %d nq %d: max|split - exact| %.2e, max|exact| %.3f, relative %.2e%s\n",
                    pos0, T, T == 1 ? 1 : g_split_nq, md, mr, rel, fin ? "" : "  NON-FINITE");
        }
        fprintf(stderr, "[selftest] worst relative %.2e -> %s\n", worst, worst < 5e-3 ? "PASS" : "FAIL");
        return 0;
    }
    // BONSAI_BW_BENCH=1: streaming-read floor (bytes of one attention layer's K+V at 1k / 8k, and a cold sweep).
    // BONSAI_ATTN_BENCH="1024,8192": attn_split_q1 (+ attn_merge) alone at those depths, base kernel and
    // variants built from kernels.cl with parts cut out (no V loop / no score passes / neither), split
    // counts 16 / 32 / 64 / 128, the exact `attn` for reference, and kernel / device limits. Needs
    // NNOPT_PROFILE (event times). Measurement only: the variants give wrong attention on purpose.
    if (getenv("BONSAI_BW_BENCH") || getenv("BONSAI_ATTN_BENCH")) {
        if (!g_profile) die("BONSAI_BW_BENCH / BONSAI_ATTN_BENCH need NNOPT_PROFILE=1%s", "");
        auto ev_ms = [](cl_event ev) {
            clWaitForEvents(1, &ev); cl_ulong a = 0, b = 0;
            clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, sizeof a, &a, nullptr);
            clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, sizeof b, &b, nullptr);
            clReleaseEvent(ev); return (b - a) * 1e-6;
        };
        cl_uint cu = 0; cl_ulong lmem = 0; size_t mwg = 0;
        clGetDeviceInfo(cl.dev, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof cu, &cu, nullptr);
        clGetDeviceInfo(cl.dev, CL_DEVICE_LOCAL_MEM_SIZE, sizeof lmem, &lmem, nullptr);
        clGetDeviceInfo(cl.dev, CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof mwg, &mwg, nullptr);
        fprintf(stderr, "[dev] compute_units %u local_mem %llu B max_wg %zu\n", cu, (unsigned long long)lmem, mwg);
        double wbytes = 0; for (auto & kv : M.t) if (kv.second.tq && kv.first != "token_embd.weight") wbytes += kv.second.nbytes;
        fprintf(stderr, "[dev] tq weight bytes read per token (all GEMV weights incl. lm_head) %.1f MB\n", wbytes / 1048576.0);
        cl_int err;
        if (getenv("BONSAI_BW_BENCH")) {
            const char * bsrc =
                "__kernel void bw_read(__global const uint4* p, int off4, int n4, __global uint* out) {\n"
                "  uint4 a = (uint4)(0); for (int i = get_global_id(0); i < n4; i += get_global_size(0)) a ^= p[off4 + i];\n"
                "  out[get_global_id(0)] = a.x ^ a.y ^ a.z ^ a.w; }\n";
            size_t bl = strlen(bsrc);
            cl_program bp = clCreateProgramWithSource(cl.ctx, 1, &bsrc, &bl, &err); CK(err);
            CK(clBuildProgram(bp, 1, &cl.dev, "-cl-std=CL2.0", nullptr, nullptr));
            cl_kernel bk = clCreateKernel(bp, "bw_read", &err); CK(err);
            const size_t region = (size_t)512 << 20;
            cl_mem big = clCreateBuffer(cl.ctx, CL_MEM_READ_WRITE, region, nullptr, &err); CK(err);
            const uint32_t pat = 0x3c003c00u;
            CK(clEnqueueFillBuffer(cl.q, big, &pat, 4, 0, region, 0, nullptr, nullptr));
            for (size_t gsz : {(size_t)16384, (size_t)65536, (size_t)262144}) {
                cl_mem out = clCreateBuffer(cl.ctx, CL_MEM_READ_WRITE, gsz * 4, nullptr, &err); CK(err);
                CK(clFinish(cl.q));
                for (size_t bytes : {(size_t)4 << 20, (size_t)32 << 20, (size_t)256 << 20}) {
                    for (int rotate = 0; rotate < 2; ++rotate) {   // 0: same bytes every rep, 1: next slice each rep
                        double tot = 0; int reps = 0;
                        for (int r = 0; r < 24; ++r) {
                            const size_t off = rotate ? ((size_t)r * bytes) % region : 0;
                            if (off + bytes > region) continue;
                            const int n4 = (int)(bytes / 16), off4 = (int)(off / 16);
                            set_args(bk, 0, big, off4, n4, out);
                            size_t l = 256; cl_event ev;
                            CK(clEnqueueNDRangeKernel(cl.q, bk, 1, nullptr, &gsz, &l, 0, nullptr, &ev));
                            const double t = ev_ms(ev);
                            if (r >= 4) { tot += t; ++reps; }
                        }
                        if (reps) fprintf(stderr, "[bw] %4zu MB %s items %6zu: %.3f ms  %.1f GB/s\n", bytes >> 20,
                                          rotate ? "rotating" : "repeated", gsz, tot / reps, bytes / (tot / reps * 1e-3) / 1e9);
                    }
                }
                clReleaseMemObject(out);
            }
            clReleaseMemObject(big); clReleaseKernel(bk); clReleaseProgram(bp);
        }
        if (const char * ab = getenv("BONSAI_ATTN_BENCH")) {
            int il0 = -1; for (int il = 0; il < M.n_layer; ++il) if (B.kc[il]) { il0 = il; break; }
            const size_t kvb = (size_t)B.ctx * M.n_head_kv * M.head_dim * 2;
            const float zero = 0.f, qv = 0.01f;
            CK(clEnqueueFillBuffer(cl.q, B.kc[il0], &zero, 4, 0, kvb, 0, nullptr, nullptr));
            CK(clEnqueueFillBuffer(cl.q, B.vc[il0], &zero, 4, 0, kvb, 0, nullptr, nullptr));
            const int hd = M.head_dim, qfs = 2 * M.n_head * hd;
            CK(clEnqueueFillBuffer(cl.q, B.qf, &qv, 4, 0, (size_t)qfs * 4, 0, nullptr, nullptr));
            const int kMS = 256;
            cl_mem pm = clCreateBuffer(cl.ctx, CL_MEM_READ_WRITE, (size_t)M.n_head * kMS * 4, nullptr, &err); CK(err);
            cl_mem ps = clCreateBuffer(cl.ctx, CL_MEM_READ_WRITE, (size_t)M.n_head * kMS * 4, nullptr, &err); CK(err);
            cl_mem pacc = clCreateBuffer(cl.ctx, CL_MEM_READ_WRITE, (size_t)M.n_head * kMS * hd * 4, nullptr, &err); CK(err);
            CK(clFinish(cl.q));
            // variants: kernels.cl's attn_split program with parts cut out
            std::string src = read_file(kernel_dir + "/kernels.cl");
            std::vector<std::string> parts; size_t p0 = 0;
            while (true) { size_t m = src.find("//@@ program", p0); parts.push_back(src.substr(p0, m == std::string::npos ? std::string::npos : m - p0)); if (m == std::string::npos) break; p0 = m + 12; }
            std::string psplit; for (size_t i = 1; i < parts.size(); ++i) if (parts[i].find("void attn_split_q1(") != std::string::npos) psplit = parts[0] + parts[i];
            if (psplit.empty()) die("attn_split program not found%s", "");
            auto patched = [&](bool skip_v, bool skip_s) {
                std::string t = psplit;
                auto rep = [&](const std::string & a, const std::string & b) {
                    size_t n = 0, q = 0; while ((q = t.find(a, q)) != std::string::npos) { t.replace(q, a.size(), b); q += b.size(); ++n; }
                    if (!n) die("patch target missing: %s", a.c_str());
                };
                if (skip_v) rep("for (int j = 0; j < jn; ++j) {", "for (int j = 0; j < 0; ++j) {");
                if (skip_s) rep("for (int pass = 0; pass < AS_TP / 32; ++pass) {", "for (int pass = 0; pass < 0; ++pass) {");
                const char * cs = t.c_str(); size_t cl_ = t.size();
                cl_program pr = clCreateProgramWithSource(cl.ctx, 1, &cs, &cl_, &err); CK(err);
                if (clBuildProgram(pr, 1, &cl.dev, g_cl_opts.c_str(), nullptr, nullptr) != CL_SUCCESS) die("variant build failed%s", "");
                cl_kernel k = clCreateKernel(pr, "attn_split_q1", &err); CK(err);
                return k;
            };
            struct V { const char * name; cl_kernel k; };
            std::vector<V> vars = {{"base", cl.k["attn_split_q1"]}, {"no_V_loop", patched(true, false)},
                                   {"no_scores", patched(false, true)}, {"no_scores_no_V", patched(true, true)}};
            auto kinfo = [&](cl_kernel k, const char * n) {
                cl_ulong pmem = 0, lm = 0; size_t wg = 0, pref = 0;
                clGetKernelWorkGroupInfo(k, cl.dev, CL_KERNEL_PRIVATE_MEM_SIZE, sizeof pmem, &pmem, nullptr);
                clGetKernelWorkGroupInfo(k, cl.dev, CL_KERNEL_LOCAL_MEM_SIZE, sizeof lm, &lm, nullptr);
                clGetKernelWorkGroupInfo(k, cl.dev, CL_KERNEL_WORK_GROUP_SIZE, sizeof wg, &wg, nullptr);
                clGetKernelWorkGroupInfo(k, cl.dev, CL_KERNEL_PREFERRED_WORK_GROUP_SIZE_MULTIPLE, sizeof pref, &pref, nullptr);
                fprintf(stderr, "[kinfo] %-16s private %llu B local %llu B max_wg %zu pref_multiple %zu\n", n,
                        (unsigned long long)pmem, (unsigned long long)lm, wg, pref);
            };
            kinfo(cl.k["attn_split_q1"], "attn_split_q1"); kinfo(cl.k["attn_merge"], "attn_merge"); kinfo(cl.k["attn"], "attn");
            const float scale = 1.0f / sqrtf((float)hd);
            const int R = 40;
            for (const char * c = ab; *c;) {
                const int nkv = atoi(c);
                // exact attn at this depth (one layer, all 24 heads)
                {
                    double tot = 0;
                    for (int r = 0; r < R + 4; ++r) {
                        cl_kernel k = cl.k["attn"];
                        set_args(k, 0, B.qf, B.kc[il0], B.vc[il0], nkv, M.n_head_kv, M.n_head / M.n_head_kv, scale, (int)1,
                                 B.att, (int)0, (int)0, B.sc, B.ctx);
                        size_t g = (size_t)M.n_head * 256, l = 256; cl_event ev;
                        CK(clEnqueueNDRangeKernel(cl.q, k, 1, nullptr, &g, &l, 0, nullptr, &ev));
                        const double t = ev_ms(ev); if (r >= 4) tot += t;
                    }
                    const double ms = tot / R, kvmb = (double)nkv * M.n_head_kv * hd * 2 * 2 / 1048576.0;
                    fprintf(stderr, "[ab] %5d exact_attn            wgs %4d  %.3f ms/layer  x16 = %.2f ms/token  K+V %.1f MB -> %.1f GB/s\n",
                            nkv, M.n_head, ms, ms * 16, kvmb, kvmb * 1048576.0 / (ms * 1e-3) / 1e9);
                }
                for (int target : {0, 16, 32, 64, 128}) {   // 0 = the engine's own choice (kMaxSplits 64)
                    const int ms_ = target ? target : kMaxSplits;
                    const int sp = std::max(128, ((nkv + ms_ - 1) / ms_ + 127) / 128 * 128);
                    const int nsplit = (nkv + sp - 1) / sp;
                    for (auto & v : vars) {
                        if (target && strcmp(v.name, "base")) continue;   // split sweep on the base kernel only
                        double tq = 0, tm = 0;
                        for (int r = 0; r < R + 4; ++r) {
                            set_args(v.k, 0, B.qf, qfs, B.kc[il0], B.vc[il0], nkv - 1, (int)1, M.n_head_kv, sp, nsplit, scale, pm, ps, pacc);
                            size_t g = (size_t)nsplit * M.n_head_kv * 256, l = 256; cl_event e1, e2;
                            CK(clEnqueueNDRangeKernel(cl.q, v.k, 1, nullptr, &g, &l, 0, nullptr, &e1));
                            cl_kernel mk = cl.k["attn_merge"];
                            set_args(mk, 0, pm, ps, pacc, nsplit, M.n_head, B.qf, qfs, B.att);
                            size_t g2 = (size_t)M.n_head * 256;
                            CK(clEnqueueNDRangeKernel(cl.q, mk, 1, nullptr, &g2, &l, 0, nullptr, &e2));
                            const double a1 = ev_ms(e1), a2 = ev_ms(e2);
                            if (r >= 4) { tq += a1; tm += a2; }
                        }
                        tq /= R; tm /= R;
                        const double kvmb = (double)nkv * M.n_head_kv * hd * 2 * 2 / 1048576.0;
                        fprintf(stderr, "[ab] %5d %-14s %s split %4d nsplit %3d wgs %4d  q1 %.3f + merge %.3f ms/layer  x16 = %.2f ms/token  K+V %.1f MB -> %.1f GB/s\n",
                                nkv, v.name, target ? "sweep " : "engine", sp, nsplit, nsplit * M.n_head_kv, tq, tm, (tq + tm) * 16, kvmb,
                                kvmb * 1048576.0 / ((tq + tm) * 1e-3) / 1e9);
                    }
                }
                while (*c && *c != ',') ++c;
                if (*c == ',') ++c;
            }
            // attn_dec (v4) variants: AD_TM x AD_QG, plus AD_NO_S / AD_NO_V cut-outs of each, at several split
            // counts; built from kernels.cl's attn_dec program with the variant's defines
            std::string pdec; for (size_t i = 1; i < parts.size(); ++i) if (parts[i].find("void attn_dec(") != std::string::npos) pdec = parts[0] + parts[i];
            if (pdec.empty()) die("attn_dec program not found%s", "");
            std::string base_opts = g_cl_opts;
            for (const char * key : {" -DAD_TM=", " -DAD_QG="}) { size_t q = base_opts.find(key); if (q != std::string::npos) base_opts.erase(q, strlen(key) + 1); }
            auto build_dec = [&](int tm, int qg, const char * extra) {
                const std::string o = base_opts + " -DAD_TM=" + std::to_string(tm) + " -DAD_QG=" + std::to_string(qg) + extra;
                const char * cs = pdec.c_str(); size_t cl_ = pdec.size();
                cl_program pr = clCreateProgramWithSource(cl.ctx, 1, &cs, &cl_, &err); CK(err);
                if (clBuildProgram(pr, 1, &cl.dev, o.c_str(), nullptr, nullptr) != CL_SUCCESS) {
                    size_t ll = 0; clGetProgramBuildInfo(pr, cl.dev, CL_PROGRAM_BUILD_LOG, 0, nullptr, &ll);
                    std::string log(ll, 0); clGetProgramBuildInfo(pr, cl.dev, CL_PROGRAM_BUILD_LOG, ll, &log[0], nullptr);
                    fprintf(stderr, "attn_dec variant build failed (%s):\n%s\n", o.c_str(), log.c_str()); exit(1);
                }
                cl_kernel k = clCreateKernel(pr, "attn_dec", &err); CK(err);
                return k;
            };
            struct DV { int tm, qg; std::string tag; cl_kernel k; };
            std::vector<DV> dvs;
            for (int qg : {0, 1})
                for (int tm : {1, 2, 4}) {
                    const std::string t = "dec_t" + std::to_string(tm) + (qg ? "g" : "l");
                    dvs.push_back({tm, qg, t, build_dec(tm, qg, "")});
                    dvs.push_back({tm, qg, t + "_noS", build_dec(tm, qg, " -DAD_NO_S")});
                    dvs.push_back({tm, qg, t + "_noV", build_dec(tm, qg, " -DAD_NO_V")});
                    kinfo(dvs[dvs.size() - 3].k, t.c_str());
                }
            for (const char * c = ab; *c;) {
                const int nkv = atoi(c);
                const double kvmb = (double)nkv * M.n_head_kv * hd * 2 * 2 / 1048576.0;
                for (auto & v : dvs) {
                    const bool cut = v.tag.find('_') != std::string::npos;
                    for (int target : {32, 64, 128, 256}) {
                        if (cut && target != 64) continue;   // cut-outs at the engine's split count only
                        const int tp = 64 * v.tm;
                        const int sp = std::max(tp, ((nkv + target - 1) / target + tp - 1) / tp * tp);
                        const int nsplit = (nkv + sp - 1) / sp;
                        if (nsplit > kMS) continue;
                        double tq = 0, tm = 0;
                        for (int r = 0; r < R + 4; ++r) {
                            set_args(v.k, 0, B.qf, B.kc[il0], B.vc[il0], nkv - 1, M.n_head_kv, sp, nsplit, scale, pm, ps, pacc);
                            size_t g = (size_t)nsplit * M.n_head_kv * 64, l = 64; cl_event e1, e2;
                            CK(clEnqueueNDRangeKernel(cl.q, v.k, 1, nullptr, &g, &l, 0, nullptr, &e1));
                            cl_kernel mk = cl.k["attn_merge"];
                            set_args(mk, 0, pm, ps, pacc, nsplit, M.n_head, B.qf, qfs, B.att);
                            size_t g2 = (size_t)M.n_head * 256, l2 = 256;
                            CK(clEnqueueNDRangeKernel(cl.q, mk, 1, nullptr, &g2, &l2, 0, nullptr, &e2));
                            const double a1 = ev_ms(e1), a2 = ev_ms(e2);
                            if (r >= 4) { tq += a1; tm += a2; }
                        }
                        tq /= R; tm /= R;
                        fprintf(stderr, "[ab] %5d %-14s split %4d nsplit %3d wgs %4d  dec %.3f + merge %.3f ms/layer  x16 = %.2f ms/token  K+V %.1f MB -> %.1f GB/s\n",
                                nkv, v.tag.c_str(), sp, nsplit, nsplit * M.n_head_kv, tq, tm, (tq + tm) * 16, kvmb,
                                kvmb * 1048576.0 / ((tq + tm) * 1e-3) / 1e9);
                    }
                }
                while (*c && *c != ',') ++c;
                if (*c == ',') ++c;
            }
            // attn_dec5 (v5): base and the no-score / no-V cut-outs, split counts 8 / 16 / 32 / 64
            std::string pd5; for (size_t i = 1; i < parts.size(); ++i) if (parts[i].find("void attn_dec5(") != std::string::npos) pd5 = parts[0] + parts[i];
            if (pd5.empty()) die("attn_dec5 program not found%s", "");
            auto build5 = [&](const char * extra) {
                const std::string o = base_opts + extra;
                const char * cs = pd5.c_str(); size_t cl_ = pd5.size();
                cl_program pr = clCreateProgramWithSource(cl.ctx, 1, &cs, &cl_, &err); CK(err);
                if (clBuildProgram(pr, 1, &cl.dev, o.c_str(), nullptr, nullptr) != CL_SUCCESS) {
                    size_t ll = 0; clGetProgramBuildInfo(pr, cl.dev, CL_PROGRAM_BUILD_LOG, 0, nullptr, &ll);
                    std::string log(ll, 0); clGetProgramBuildInfo(pr, cl.dev, CL_PROGRAM_BUILD_LOG, ll, &log[0], nullptr);
                    fprintf(stderr, "attn_dec5 variant build failed (%s):\n%s\n", o.c_str(), log.c_str()); exit(1);
                }
                cl_kernel k = clCreateKernel(pr, "attn_dec5", &err); CK(err);
                return k;
            };
            std::vector<DV> d5 = {{0, 0, "dec5", cl.k["attn_dec5"]}, {0, 0, "dec5_noS", build5(" -DA5_NO_S")},
                                  {0, 0, "dec5_noV", build5(" -DA5_NO_V")}, {0, 0, "dec5_noS_noV", build5(" -DA5_NO_S -DA5_NO_V")}};
            kinfo(cl.k["attn_dec5"], "attn_dec5");
            for (const char * c = ab; *c;) {
                const int nkv = atoi(c);
                const double kvmb = (double)nkv * M.n_head_kv * hd * 2 * 2 / 1048576.0;
                for (auto & v : d5) {
                    const bool cut = v.tag != "dec5";
                    for (int target : {8, 16, 32, 64}) {
                        if (cut && target != g_dec_splits) continue;
                        const int sp = std::max(256, ((nkv + target - 1) / target + 255) / 256 * 256);
                        const int nsplit = (nkv + sp - 1) / sp;
                        if (nsplit > kMS) continue;
                        double tq = 0, tm = 0;
                        for (int r = 0; r < R + 4; ++r) {
                            set_args(v.k, 0, B.qf, B.kc[il0], B.vc[il0], nkv - 1, M.n_head_kv, sp, nsplit, scale, pm, ps, pacc, qfs, (int)1);
                            size_t g = (size_t)nsplit * M.n_head_kv * 256, l = 256; cl_event e1, e2;
                            CK(clEnqueueNDRangeKernel(cl.q, v.k, 1, nullptr, &g, &l, 0, nullptr, &e1));
                            cl_kernel mk = cl.k["attn_merge"];
                            set_args(mk, 0, pm, ps, pacc, nsplit, M.n_head, B.qf, qfs, B.att);
                            size_t g2 = (size_t)M.n_head * 256;
                            CK(clEnqueueNDRangeKernel(cl.q, mk, 1, nullptr, &g2, &l, 0, nullptr, &e2));
                            const double a1 = ev_ms(e1), a2 = ev_ms(e2);
                            if (r >= 4) { tq += a1; tm += a2; }
                        }
                        tq /= R; tm /= R;
                        fprintf(stderr, "[ab] %5d %-14s split %4d nsplit %3d wgs %4d  dec %.3f + merge %.3f ms/layer  x16 = %.2f ms/token  K+V %.1f MB -> %.1f GB/s\n",
                                nkv, v.tag.c_str(), sp, nsplit, nsplit * M.n_head_kv, tq, tm, (tq + tm) * 16, kvmb,
                                kvmb * 1048576.0 / ((tq + tm) * 1e-3) / 1e9);
                    }
                }
                while (*c && *c != ',') ++c;
                if (*c == ',') ++c;
            }
        }
        return 0;
    }
    if (depth_bench) {
        const int n = getenv("BONSAI_DEPTH_BENCH_N") ? atoi(getenv("BONSAI_DEPTH_BENCH_N")) : 16;
        const float zero = 0.f;
        for (int il = 0; il < M.n_layer; ++il)
            if (B.kc[il]) {
                const size_t kvb = (size_t)B.ctx * M.n_head_kv * M.head_dim * 2;
                CK(clEnqueueFillBuffer(cl.q, B.kc[il], &zero, 4, 0, kvb, 0, nullptr, nullptr));
                CK(clEnqueueFillBuffer(cl.q, B.vc[il], &zero, 4, 0, kvb, 0, nullptr, nullptr));
            }
        CK(clFinish(cl.q));
        std::vector<float> lg;
        for (const char * c = depth_bench; *c;) {
            const int d = atoi(c);
            if (d + n + 2 > B.ctx) die("depth %s%d beyond the context", "", d);
            for (int i = 0; i < n + 2; ++i) {
                if (i == 2) { CK(clFinish(cl.q)); g_prof.clear(); }
                static double t0; if (i == 2) t0 = now_ms();
                forward(&prompt[0], 1, d + i, true); logits(0); read_logits(lg);
                if (i == n + 1) {
                    const double ms = (now_ms() - t0) / n;
                    if (g_profile) {   // NNOPT_PROFILE: device time per decode token, per kernel (waits per launch)
                        double tot = 0; for (auto & kv : g_prof) tot += kv.second.ms;
                        for (auto & kv : g_prof)
                            fprintf(stderr, "[dprof] %d %-14s %8.3f ms/token  %6.1f calls/token\n", d, kv.first.c_str(),
                                    kv.second.ms / n, (double)kv.second.calls / n);
                        fprintf(stderr, "[dprof] %d TOTAL_DEVICE %8.3f ms/token (wall %.1f)\n", d, tot / n, ms);
                        g_prof.clear();
                    }
                    // prefill at this depth: 4 batches of TB tokens (forward only, as a prompt is read)
                    std::vector<int> bt(TB, prompt[0]);
                    const int pb = d + n + 2;
                    if (pb + 4 * TB <= B.ctx) {
                        CK(clFinish(cl.q)); const double t1 = now_ms();
                        for (int b = 0; b < 4; ++b) forward(bt.data(), TB, pb + b * TB, false);
                        CK(clFinish(cl.q));
                        const double pf = 4 * TB / ((now_ms() - t1) / 1000.0);
                        fprintf(stderr, "[depth] %d: decode %.1f ms/token (%.2f tok/s), prefill %.1f tok/s\n", d, ms, 1000.0 / ms, pf);
                    } else fprintf(stderr, "[depth] %d: decode %.1f ms/token (%.2f tok/s)\n", d, ms, 1000.0 / ms);
                    fflush(stderr);
                }
            }
            while (*c && *c != ',') ++c;
            if (*c == ',') ++c;
        }
        return 0;
    }

    std::string out_json, runs;
    std::vector<float> lg;
    for (int rep = 0; rep < repeat; ++rep) {
        reset_state();
        const double t0 = now_ms();
        std::ostringstream run;
        // the reference decodes the prompt as one batch: flash attention takes its tiled fp32 path for >= 64
        // query tokens and the one-chunk fp16-accumulating path below that (and for every decode step)
        const bool prompt_fp16 = Lp < 64;
        if (!score_file.empty()) {
            std::ostringstream ids, lgs;
            ids << "["; lgs << "[";
            std::vector<int> idx(M.vocab);
            for (int p = 0; p < Lp; ++p) {
                const int t = p % PB;
                if (t == 0) forward(prompt.data() + p, std::min(PB, Lp - p), p, prompt_fp16);
                logits(t);
                read_logits(lg);
                for (int v = 0; v < M.vocab; ++v) idx[v] = v;
                std::partial_sort(idx.begin(), idx.begin() + top_k, idx.end(), [&](int a, int c) {
                    return lg[a] > lg[c] || (lg[a] == lg[c] && a < c); });
                ids << (p ? "," : "") << "["; lgs << (p ? "," : "") << "[";
                for (int k = 0; k < top_k; ++k) {
                    char b[32]; snprintf(b, sizeof b, "%.6g", lg[idx[k]]);
                    ids << (k ? "," : "") << idx[k]; lgs << (k ? "," : "") << b;
                }
                ids << "]"; lgs << "]";
            }
            ids << "]"; lgs << "]";
            const double total = now_ms() - t0;
            out_json = "{\"top_ids\": " + ids.str() + ", \"top_logits\": " + lgs.str() + "}\n";
            run << "{\"total_ms\": " << fmt_g(total) << ", \"prompt_tokens\": " << Lp << "}";
            fprintf(stderr, "[score] %d positions in %.0f ms\n", Lp, total);
        } else {
            std::vector<int> gen; std::vector<double> tms;
            std::string finish = "length";
            // llama.cpp (mtmd) decodes the text before the image, the image, and the text after it as three
            // batches, so each one picks its own attention path by its own length
            // The last prompt token's hidden state is row `last_row` of the LAST batch: batches restart at each
            // segment, so it is not (Lp - 1) % PB once an image splits the prompt.
            int last_row = 0;
            if (g_mtp) { g_mtp_base = std::max(1, Lp - MTP_WIN + 1); g_cap_from = g_mtp_base - 1; }
            auto prefill = [&](int a, int b, const float * emb, bool f16) {
                for (int p = a; p < b; p += PB) {
                    const int T = std::min(PB, b - p);
                    forward(prompt.data() + p, T, p, f16, emb ? emb + (size_t)(p - a) * M.n_embd : nullptr);
                    capture_h(p, T);
                    last_row = T - 1;
                }
            };
            if (n_img) {
                prefill(0, img_at, nullptr, img_at < 64);
                prefill(img_at, img_at + n_img, img_emb.data(), n_img < 64);
                prefill(img_at + n_img, Lp, nullptr, Lp - img_at - n_img < 64);
            } else prefill(0, Lp, nullptr, prompt_fp16);
            g_cap_from = -1;
            logits(last_row);
            // BONSAI_MTP_BENCH="off,1,2,3,off": decode max_new tokens from the same prefilled state once per variant
            // (plain, or MTP with that many drafts): the recurrent state, the last logits and the window's hidden
            // rows are saved after the prompt and restored before each variant, so every variant continues the same
            // context. BONSAI_MTP_BENCH_REST seconds of rest before each (default 45). Prints ms/token and whether
            // the tokens equal the first variant's.
            if (const char * mb = getenv("BONSAI_MTP_BENCH")) {
                if (!g_mtp_loaded) die("BONSAI_MTP_BENCH needs weights/mtp.tqb");
                const int rest = getenv("BONSAI_MTP_BENCH_REST") ? atoi(getenv("BONSAI_MTP_BENCH_REST")) : 45;
                const size_t cb = (size_t)(M.ssm_inner + 2 * M.ssm_groups * M.ssm_state) * (M.conv_k - 1) * 4;
                const size_t sbz = (size_t)M.ssm_dt_rank * M.ssm_state * M.ssm_state * 4;
                std::vector<cl_mem> sv;
                auto cp = [](cl_mem a, cl_mem b, size_t n) { CK(clEnqueueCopyBuffer(cl.q, a, b, 0, 0, n, 0, nullptr, nullptr)); };
                cl_mem lsave = make_buf((size_t)M.vocab * 4), hsave = make_buf((size_t)TB * M.n_embd * 4);
                cp(B.logits, lsave, (size_t)M.vocab * 4); cp(B.mh, hsave, (size_t)TB * M.n_embd * 4);
                for (int il = 0; il < M.n_layer; ++il)
                    if (M.recurrent(il)) { sv.push_back(make_buf(cb)); cp(B.conv[il], sv.back(), cb); sv.push_back(make_buf(sbz)); cp(B.ssm[il], sv.back(), sbz); }
                CK(clFinish(cl.q));
                std::vector<int> ref;
                std::string list = mb;
                for (size_t a = 0; a < list.size();) {
                    size_t b = list.find(',', a); if (b == std::string::npos) b = list.size();
                    const std::string v = list.substr(a, b - a); a = b + 1;
                    sleep(rest);
                    size_t k = 0;
                    for (int il = 0; il < M.n_layer; ++il)
                        if (M.recurrent(il)) { cp(sv[k++], B.conv[il], cb); cp(sv[k++], B.ssm[il], sbz); }
                    cp(lsave, B.logits, (size_t)M.vocab * 4); cp(hsave, B.mh, (size_t)TB * M.n_embd * 4);
                    g_nr = 0; CK(clFinish(cl.q));
                    std::vector<int> g; std::vector<double> ts;
                    SpecStats st;
                    const double tb = now_ms();
                    if (v == "off") {
                        for (int step = 0; step < max_new; ++step) {
                            if (step > 0) { forward(&g.back(), 1, Lp + step - 1, true); logits(0); }
                            g.push_back(argmax_gpu()); ts.push_back(now_ms());
                        }
                    } else {
                        g_drafts = std::max(1, std::min(3, atoi(v.c_str())));
                        auto on_tok = [&](int t) -> bool { g.push_back(t); ts.push_back(now_ms()); return (int)g.size() < max_new; };
                        spec_decode(Lp, prompt, on_tok, st);
                        spec_flush();
                    }
                    CK(clFinish(cl.q));
                    const double dms = ts.size() > 1 ? (ts.back() - ts.front()) / (ts.size() - 1) : 0;
                    if (ref.empty()) ref = g;
                    int same = 0; while (same < (int)std::min(g.size(), ref.size()) && g[same] == ref[same]) ++same;
                    fprintf(stderr, "[mbench] ctx %d variant %-3s: %zu tokens, first after %.0f ms, decode %.1f ms/token = %.2f tok/s, "
                                    "%.2f tokens/step (%d steps, %d plain), tokens equal to the first variant: %d/%zu%s\n",
                            Lp, v.c_str(), g.size(), ts.empty() ? 0.0 : ts.front() - tb, dms, dms > 0 ? 1000.0 / dms : 0.0,
                            st.steps ? (double)(st.accepted + st.steps) / st.steps : 1.0, st.steps, st.plain, same, ref.size(),
                            same == (int)ref.size() && g.size() == ref.size() ? " SAME" : " DIFFERENT");
                    std::string ids;
                    for (size_t i = 0; i < g.size(); ++i) ids += (i ? "," : "") + std::to_string(g[i]);
                    fprintf(stderr, "[mbench] ctx %d variant %s tokens: %s\n", Lp, v.c_str(), ids.c_str());
                    fflush(stderr);
                }
                exit(0);
            }
            double ttft = 0, tl = now_ms();
            if (g_mtp) {
                SpecStats st;
                auto on_tok = [&](int t) -> bool {
                    const double tn = now_ms();
                    if (gen.empty()) ttft = tn - t0; else tms.push_back(tn - tl);
                    tl = tn;
                    gen.push_back(t);
                    if (!ignore_eos && tok.is_eog(t)) { finish = "stop"; return false; }
                    return (int)gen.size() < max_new;
                };
                spec_decode(Lp, prompt, on_tok, st);
                spec_flush();
                fprintf(stderr, "[mtp] %d drafts per step: %d verify steps, %d drafts accepted (%.2f tokens per step), %d plain steps\n",
                        g_drafts, st.steps, st.accepted, st.steps ? (double)(st.accepted + st.steps) / st.steps : 0.0, st.plain);
            } else {
                int pos = Lp;
                for (int step = 0; step < max_new; ++step) {
                    if (step > 0) { forward(&gen.back(), 1, pos - 1, true); logits(0); }
                    const int best = argmax_gpu();
                    if (getenv("BONSAI_TOP2")) {   // debug: the two best logits of each step (near-ties)
                        read_logits(lg);
                        int a = 0, b = -1;
                        for (int i = 1; i < (int)lg.size(); ++i) if (lg[i] > lg[a]) a = i;
                        for (int i = 0; i < (int)lg.size(); ++i) if (i != a && (b < 0 || lg[i] > lg[b])) b = i;
                        fprintf(stderr, "[top2] step %d: %d %.6f | %d %.6f | gap %.6f\n", step, a, lg[a], b, lg[b], lg[a] - lg[b]);
                    }
                    const double tn = now_ms();
                    if (step == 0) ttft = tn - t0; else tms.push_back(tn - tl);
                    tl = tn;
                    gen.push_back(best); ++pos;
                    if (!ignore_eos && tok.is_eog(best)) { finish = "stop"; break; }
                }
            }
            const double total = now_ms() - t0;
            std::string text;
            for (int t : gen) if (!tok.is_eog(t)) text += tok.piece(t);
            text = sanitize_utf8(text);
            std::ostringstream o;
            o << "{\"prompt_tokens\": [";
            for (int i = 0; i < Lp; ++i) o << (i ? "," : "") << prompt[i];
            o << "], \"tokens\": [";
            for (size_t i = 0; i < gen.size(); ++i) o << (i ? "," : "") << gen[i];
            o << "], \"text\": " << json_str(text) << ", \"finish_reason\": \"" << finish << "\"}\n";
            out_json = o.str();
            const double dec = tms.empty() ? 0 : (total - ttft) / tms.size();
            run << "{\"total_ms\": " << fmt_g(total) << ", \"ttft_ms\": " << fmt_g(ttft) << ", \"prompt_tokens\": " << Lp
                << ", \"new_tokens\": " << gen.size() << ", \"token_ms\": [";
            for (size_t i = 0; i < tms.size(); ++i) run << (i ? "," : "") << fmt_g(tms[i], "%.2f");
            run << "], \"phases_ms\": {\"prefill\": " << fmt_g(ttft) << ", \"decode\": " << fmt_g(total - ttft) << "}}";
            fprintf(stderr, "[gen] prompt %d tok, ttft %.0f ms, %zu new tokens, %.1f ms/token decode: %s\n", Lp, ttft,
                    gen.size(), dec, text.c_str());
        }
        runs += (rep ? ", " : "") + run.str();
    }
    write_file(out_path, out_json);
    if (!metrics_path.empty())
        write_file(metrics_path, "{\"load_ms\": " + fmt_g(load_ms) + ", \"vision_ms\": " + fmt_g(vision_ms) +
                                     ", \"image_tokens\": " + std::to_string(n_img) + ", \"runs\": [" + runs + "]}\n");
    if (g_profile) {
        double tot = 0; for (auto & kv : g_prof) tot += kv.second.ms;
        for (auto & kv : g_prof)
            fprintf(stderr, "[prof] %-10s calls %7d total %9.1f ms mean %8.1f us share %5.1f%%\n", kv.first.c_str(),
                    kv.second.calls, kv.second.ms, 1000 * kv.second.ms / kv.second.calls, 100 * kv.second.ms / tot);
    }
    return 0;
}
