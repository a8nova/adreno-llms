// Opens the GPU, picks the dot-product instruction and builds every kernel.
#pragma once
#include "engine.h"

static std::string read_file(const std::string& p) {
    FILE* f = fopen(p.c_str(), "rb");
    if (!f) DIE("cannot read %s", p.c_str());
    std::string s;
    char b[65536];
    size_t n;
    while ((n = fread(b, 1, sizeof b, f)) > 0) s.append(b, n);
    fclose(f);
    return s;
}

static std::string dev_str(cl_device_info what) {
    size_t n = 0;
    if (p_clGetDeviceInfo(dev, what, 0, nullptr, &n) != CL_SUCCESS || !n) return "";
    std::string s(n, 0);
    p_clGetDeviceInfo(dev, what, n, &s[0], nullptr);
    s.resize(strlen(s.c_str()));
    return s;
}

static void gpu_setup(const std::string& kernel_dir) {
    if (!cl_load()) exit(3);
    cl_platform_id plat;
    CK(p_clGetPlatformIDs(1, &plat, nullptr));
    CK(p_clGetDeviceIDs(plat, CL_DEVICE_TYPE_GPU, 1, &dev, nullptr));
    cl_int e;
    ctx = p_clCreateContext(nullptr, 1, &dev, nullptr, nullptr, &e);
    CK(e);
    q = p_clCreateCommandQueue(ctx, dev, g_prof ? CL_QUEUE_PROFILING_ENABLE : 0, &e);
    CK(e);
    const std::string ext = dev_str(CL_DEVICE_EXTENSIONS);
    g_dot = ext.find("cl_arm_integer_dot_product_int8") != std::string::npos ? 1
            : ext.find("cl_khr_integer_dot_product") != std::string::npos    ? 2 : 0;
    if (const char* d = getenv("LFM3_DOT")) g_dot = atoi(d);
    fprintf(stderr, "[gpu] %s, dot product %s\n", dev_str(CL_DEVICE_NAME).c_str(), g_dot == 1 ? "arm" : g_dot == 2 ? "khr" : "none");

    g_ops_src = read_file(kernel_dir + "/ops.cl");
    g_q4_src = read_file(kernel_dir + "/q4.cl");
    g_src = g_ops_src;
    cl_program po = build("");
    k_rms = kern(po, "rmsnorm");
    k_qkrope = kern(po, "qk_norm_rope");
    k_attn = kern(po, "attention");
    k_convw = kern(po, "conv_write");
    k_convo = kern(po, "conv_out");
    k_silu = kern(po, "silu_mul");
    k_topk = kern(po, "topk");
    g_src = g_q4_src;
    char o[32];
    snprintf(o, sizeof o, "-DMISC -DDOT=%d", g_dot);
    cl_program pq = build(o);
    k_quant = kern(pq, "quant_x");
    k_embed = kern(pq, "embed");
    for (int v = 0; v < NMT; v++) {
        k_q4[v] = build_mm("mm_q4", SH_Q4[v], MTS[v]);
        k_i8[v] = build_mm("mm_i8", SH_I8[v], MTS[v]);
    }
}
