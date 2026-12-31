// OpenCL state shared by the parts of TinyASR: device, kernel cache, launches, buffers, weights.
#pragma once
#include "cl_loader.h"
#include "gpu_pacer.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <string>
#include <vector>

static double now_ms() {
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}
#define DIE(...)                                \
    do {                                        \
        fprintf(stderr, "error: " __VA_ARGS__); \
        fprintf(stderr, "\n");                  \
        exit(2);                                \
    } while (0)

static cl_context ctx;
static cl_command_queue q;
static cl_device_id dev;
static size_t g_max_wg = 64;
static std::string g_cache_dir;

// ---------------------------------------------------------------- profile (NNOPT_PROFILE=1)
static bool g_prof = false;
struct ProfRow { double ms = 0; int count = 0; };
static std::map<std::string, ProfRow> g_prof_rows;
static std::vector<std::pair<const char*, cl_event>> g_prof_events;

static void prof_collect() {
    for (auto& p : g_prof_events) {
        cl_ulong a = 0, b = 0;
        clGetEventProfilingInfo(p.second, CL_PROFILING_COMMAND_START, sizeof a, &a, nullptr);
        clGetEventProfilingInfo(p.second, CL_PROFILING_COMMAND_END, sizeof b, &b, nullptr);
        g_prof_rows[p.first].ms += (b - a) / 1e6;
        g_prof_rows[p.first].count++;
        clReleaseEvent(p.second);
    }
    g_prof_events.clear();
}

// ---------------------------------------------------------------- device and programs
static std::string dev_str(cl_device_info what) {
    size_t n = 0;
    if (clGetDeviceInfo(dev, what, 0, nullptr, &n) != CL_SUCCESS || !n) return "";
    std::string s(n, 0);
    clGetDeviceInfo(dev, what, n, &s[0], nullptr);
    s.resize(strlen(s.c_str()));
    return s;
}
static unsigned long long dev_num(cl_device_info what) {   // for size_t, cl_uint and cl_ulong values (little endian)
    cl_ulong v = 0;
    clGetDeviceInfo(dev, what, sizeof v, &v, nullptr);
    return v;
}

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

static uint64_t fnv(const std::string& s, uint64_t h = 1469598103934665603ull) {
    for (unsigned char c : s) h = (h ^ c) * 1099511628211ull;
    return h;
}

// Writes through a temporary file, so a killed process or a full disk never leaves half a file behind.
static void write_cache(const std::string& path, const void* data, size_t n) {
    const std::string tmp = path + ".tmp";
    FILE* f = fopen(tmp.c_str(), "wb");
    if (!f) return;
    const bool ok = fwrite(data, 1, n, f) == n;
    if (fclose(f) == 0 && ok) rename(tmp.c_str(), path.c_str());
    else unlink(tmp.c_str());
}

// Returns nullptr when the compiler refuses the source. Binaries are cached per device, driver, source and options.
static cl_program build(const std::string& src, const std::string& own, bool must = true) {
    const std::string opts = "-cl-std=CL1.2 -cl-mad-enable " + own;
    char name[64];
    snprintf(name, sizeof name, "/prog_%016llx.bin",
             (unsigned long long)fnv(src + "|" + opts + "|" + dev_str(CL_DEVICE_NAME) + "|" + dev_str(CL_DRIVER_VERSION)));
    const std::string path = g_cache_dir + name;
    cl_int e;
    auto from_binary = [&](const void* bin, size_t sz) -> cl_program {
        const unsigned char* bp = (const unsigned char*)bin;
        cl_int st = CL_SUCCESS;
        cl_program p = clCreateProgramWithBinary(ctx, 1, &dev, &sz, &bp, &st, &e);
        if (e == CL_SUCCESS && st == CL_SUCCESS && clBuildProgram(p, 1, &dev, opts.c_str(), nullptr, nullptr) == CL_SUCCESS) return p;
        if (p) clReleaseProgram(p);
        return nullptr;
    };
    if (FILE* f = g_cache_dir.empty() ? nullptr : fopen(path.c_str(), "rb")) {
        fclose(f);
        const std::string bin = read_file(path);
        if (cl_program p = from_binary(bin.data(), bin.size())) return p;
    }
    const char* s = src.c_str();
    cl_program p = clCreateProgramWithSource(ctx, 1, &s, nullptr, &e);
    CK(e);
    e = clBuildProgram(p, 1, &dev, opts.c_str(), nullptr, nullptr);
    if (e != CL_SUCCESS) {
        size_t n = 0;
        clGetProgramBuildInfo(p, dev, CL_PROGRAM_BUILD_LOG, 0, nullptr, &n);
        std::string log(n + 1, 0);
        clGetProgramBuildInfo(p, dev, CL_PROGRAM_BUILD_LOG, n, &log[0], nullptr);
        fprintf(stderr, "clBuildProgram(%s) failed %d:\n%s\n", opts.c_str(), e, log.c_str());
        if (must) exit(3);
        clReleaseProgram(p);
        return nullptr;
    }
    size_t sz = 0;
    clGetProgramInfo(p, CL_PROGRAM_BINARY_SIZES, sizeof sz, &sz, nullptr);
    std::vector<unsigned char> bin(sz);
    unsigned char* bp = bin.data();
    if (sz && clGetProgramInfo(p, CL_PROGRAM_BINARIES, sizeof bp, &bp, nullptr) == CL_SUCCESS) {
        if (!g_cache_dir.empty()) write_cache(path, bin.data(), sz);
        // PowerVR GE8320 runs a program built from source up to 10 times slower for about a minute, but not its binary
        if (cl_program b = from_binary(bin.data(), sz)) {
            clReleaseProgram(p);
            return b;
        }
    }
    return p;
}

struct Kernel { cl_kernel k = nullptr; const char* name = ""; size_t max_wg = 1; };
static Kernel kern(cl_program p, const char* name) {
    cl_int e;
    Kernel k;
    k.k = clCreateKernel(p, name, &e);
    if (e != CL_SUCCESS) DIE("clCreateKernel(%s) failed %d", name, e);
    k.name = name;
    clGetKernelWorkGroupInfo(k.k, dev, CL_KERNEL_WORK_GROUP_SIZE, sizeof k.max_wg, &k.max_wg, nullptr);
    return k;
}

static void gpu_open() {
    if (!cl_load()) exit(3);
    cl_platform_id plats[8];
    cl_uint np = 0;
    CK(clGetPlatformIDs(8, plats, &np));
    bool found = false;
    for (cl_uint i = 0; i < np && i < 8 && !found; i++) found = clGetDeviceIDs(plats[i], CL_DEVICE_TYPE_GPU, 1, &dev, nullptr) == CL_SUCCESS;
    if (!found) { fprintf(stderr, "error: no OpenCL GPU\n"); exit(3); }
    cl_int e;
    ctx = clCreateContext(nullptr, 1, &dev, nullptr, nullptr, &e);
    CK(e);
    q = clCreateCommandQueue(ctx, dev, g_prof ? CL_QUEUE_PROFILING_ENABLE : 0, &e);
    CK(e);
    g_max_wg = std::max<size_t>(1, dev_num(CL_DEVICE_MAX_WORK_GROUP_SIZE));
    // the lines the Edgi app reads its device facts from
    const std::string ext = dev_str(CL_DEVICE_EXTENSIONS);
    fprintf(stderr, "── OpenCL device ──\ndevice  %s\nversion  %s\ndriver  %s\n", dev_str(CL_DEVICE_NAME).c_str(),
            dev_str(CL_DEVICE_VERSION).c_str(), dev_str(CL_DRIVER_VERSION).c_str());
    fprintf(stderr, "compute_units  %llu\nmax_clock_MHz  %llu\nmax_workgroup  %zu\nglobal_mem  %llu MB\nlocal_mem  %llu KB\ncl_khr_fp16  %s\n",
            dev_num(CL_DEVICE_MAX_COMPUTE_UNITS), dev_num(CL_DEVICE_MAX_CLOCK_FREQUENCY), g_max_wg,
            dev_num(CL_DEVICE_GLOBAL_MEM_SIZE) >> 20, dev_num(CL_DEVICE_LOCAL_MEM_SIZE) >> 10,
            ext.find("cl_khr_fp16") != std::string::npos ? "yes" : "no");
}

// ---------------------------------------------------------------- launches
struct Args {
    cl_kernel k;
    cl_uint i = 0;
    explicit Args(const Kernel& kk) : k(kk.k) {}
    template <typename T>
    Args& operator()(const T& v) { CK(clSetKernelArg(k, i++, sizeof(T), &v)); return *this; }
};

// lws may be nullptr (the driver picks). `sliceable`: the kernel only uses get_global_id, so the pacer may cut it along
// the last dimension to let the phone's screen in between (NNOPT_GPU_YIELD=1, which the Edgi app sets).
static void launch(const Kernel& k, int dims, const size_t* gws, const size_t* lws = nullptr, bool sliceable = true) {
    if (g_prof) {
        cl_event ev;
        CK(clEnqueueNDRangeKernel(q, k.k, dims, nullptr, gws, lws, 0, nullptr, &ev));
        g_prof_events.push_back({k.name, ev});
    } else if (GpuPacer::get().enabled()) {
        GpuPacer::get().run_timed(q, k.k, dims, gws, lws, k.name, sliceable);
    } else {
        CK(clEnqueueNDRangeKernel(q, k.k, dims, nullptr, gws, lws, 0, nullptr, nullptr));
    }
}
static void run1(const Kernel& k, size_t a) { launch(k, 1, &a); }
static void run2(const Kernel& k, size_t a, size_t b) { const size_t g[2] = {a, b}; launch(k, 2, g); }
static void run3(const Kernel& k, size_t a, size_t b, size_t c) { const size_t g[3] = {a, b, c}; launch(k, 3, g); }

// ---------------------------------------------------------------- buffers
static cl_mem buf(size_t bytes, const void* host = nullptr) {
    cl_int e;
    cl_mem m = clCreateBuffer(ctx, CL_MEM_READ_WRITE | (host ? CL_MEM_COPY_HOST_PTR : 0), std::max<size_t>(bytes, 16), (void*)host, &e);
    if (e != CL_SUCCESS) DIE("clCreateBuffer(%zu) failed: %d", bytes, e);
    return m;
}

// Scratch buffers, reused as soon as their scope ends: the queue runs in order, so a later kernel may write a buffer
// that an earlier, still queued kernel reads. Sizes are rounded up so clips of similar length share buffers.
struct Pool {
    std::multimap<size_t, cl_mem> idle;
    size_t bytes = 0;
    static size_t round_up(size_t n) {
        size_t step = 1024;
        while (step * 8 < n) step *= 2;
        return (n + step - 1) / step * step;
    }
    cl_mem get(size_t& n) {
        n = round_up(n);
        auto it = idle.lower_bound(n);
        if (it != idle.end() && it->first <= n * 2) {
            cl_mem m = it->second;
            n = it->first;
            idle.erase(it);
            return m;
        }
        bytes += n;
        return buf(n);
    }
    void trim(size_t limit) {   // after a long clip: give the memory back
        if (bytes <= limit) return;
        for (auto& p : idle) { clReleaseMemObject(p.second); bytes -= p.first; }
        idle.clear();
    }
};
static Pool g_pool;
struct Scope {
    std::vector<std::pair<size_t, cl_mem>> held;
    cl_mem floats(size_t n) {
        n *= 4;
        cl_mem m = g_pool.get(n);
        held.push_back({n, m});
        return m;
    }
    ~Scope() { for (auto& h : held) g_pool.idle.insert(h); }
};

// ---------------------------------------------------------------- weights (scripts/convert_int4.py, convert_weights.py)
struct Weights {
    struct T { cl_mem m; size_t bytes; int bits; };   // bits per value
    std::map<std::string, T> t;
    std::map<std::string, std::string> cfg;
    std::map<std::string, std::vector<float>> host;   // the few small tensors the CPU prepares values from
    size_t total = 0;

    void load(const std::string& dir) {
        const std::string base = dir + (access((dir + "/model.int4.idx").c_str(), R_OK) == 0 ? "/model.int4" : "/model.fp16");
        const std::string idx = base + ".idx", bin = base + ".bin";
        FILE* f = fopen(idx.c_str(), "r");
        if (!f) DIE("cannot open %s", idx.c_str());
        const int fd = open(bin.c_str(), O_RDONLY);
        if (fd < 0) DIE("cannot open %s", bin.c_str());
        struct stat st;
        fstat(fd, &st);
        char line[1024];
        while (fgets(line, sizeof line, f)) {
            char name[256], dt[256];
            unsigned long long off, nb;
            if (sscanf(line, "cfg %255s %255s", name, dt) == 2) { cfg[name] = dt; continue; }
            if (sscanf(line, "%255s %7s %llu %llu", name, dt, &off, &nb) != 4) continue;
            if (off + nb > (unsigned long long)st.st_size) DIE("%s: %s is past the end, the download is incomplete", bin.c_str(), name);
            const size_t pg = off & ~(size_t)(sysconf(_SC_PAGESIZE) - 1), len = off + nb - pg;   // 4 KB or 16 KB pages
            void* m = mmap(nullptr, len, PROT_READ, MAP_PRIVATE, fd, pg);
            if (m == MAP_FAILED) DIE("mmap %s failed", name);
            const char* d = (const char*)m + (off - pg);
            const std::string n = name;
            if (n.find("downsample") != std::string::npos || n.find("log_scale") != std::string::npos || n.find(".host") != std::string::npos)
                host[n].assign((const float*)d, (const float*)(d + nb));
            else if (!strcmp(dt, "h32")) {   // small tensors: fp16 in the file, fp32 on the GPU
                const std::vector<float> v((const __fp16*)d, (const __fp16*)(d + nb));
                t[n] = {buf(nb * 2, v.data()), (size_t)nb * 2, 32};
            } else
                t[n] = {buf(nb, d), (size_t)nb, atoi(dt + 1)};
            munmap(m, len);
            total += nb;
        }
        fclose(f);
        close(fd);
    }
    const T& at(const std::string& n) const {
        auto it = t.find(n);
        if (it == t.end()) DIE("missing weight %s", n.c_str());
        return it->second;
    }
    cl_mem get(const std::string& n) const { return at(n).m; }
    const std::vector<float>& cpu(const std::string& n) const {
        auto it = host.find(n);
        if (it == host.end()) DIE("missing weight %s", n.c_str());
        return it->second;
    }
    int num(const std::string& k) const {
        auto it = cfg.find(k);
        if (it == cfg.end()) DIE("missing config value %s", k.c_str());
        return atoi(it->second.c_str());
    }
    int num(const std::string& k, int otherwise) const { return cfg.count(k) ? num(k) : otherwise; }
};
