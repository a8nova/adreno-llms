// The interface the vision tower (vision_model.cpp, shared with the bonsai-27b port) expects from an
// OpenCL context, implemented over the context, device and queue main.cpp already created. The tower
// and the text model run on the SAME queue, so the image embeddings never leave the device ordering.
#pragma once
#ifndef CL_TARGET_OPENCL_VERSION
#define CL_TARGET_OPENCL_VERSION 300
#endif
#ifndef CL_USE_DEPRECATED_OPENCL_1_2_APIS
#define CL_USE_DEPRECATED_OPENCL_1_2_APIS
#endif
#include <CL/cl.h>

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

class OpenCLContext {
  public:
    OpenCLContext(cl_context c, cl_device_id d, cl_command_queue q) : ctx_(c), dev_(d), q_(q) {
        char name[256] = {}, drv[256] = {};
        clGetDeviceInfo(dev_, CL_DEVICE_NAME, sizeof name, name, nullptr);
        clGetDeviceInfo(dev_, CL_DRIVER_VERSION, sizeof drv, drv, nullptr);
        dev_id_ = std::string(name) + "|" + drv;
    }
    ~OpenCLContext() { for (auto & kv : progs_) clReleaseProgram(kv.second); }

    cl_context context() const { return ctx_; }
    cl_command_queue queue() const { return q_; }
    cl_device_id device() const { return dev_; }

    // Built once per (file, options) and kept; the compiled binary is cached in <dir of path>/cache, keyed
    // by source + options + device + driver (as main.cpp does for the text kernels), so only the first run
    // on a phone compiles. A cached binary the driver rejects is rebuilt from source.
    // Returns nullptr (and prints the build log) on failure; the caller throws.
    cl_program build_program_from_file(const std::string & path, const std::string & options = "") {
        const std::string memo = path + "\n" + options;
        auto it = progs_.find(memo);
        if (it != progs_.end()) return it->second;
        std::ifstream f(path, std::ios::binary);
        if (!f) { fprintf(stderr, "[vision] cannot read %s\n", path.c_str()); return nullptr; }
        std::stringstream ss; ss << f.rdbuf();
        const std::string src = ss.str();
        uint64_t h = 1469598103934665603ull;
        for (unsigned char c : src + options + dev_id_) { h ^= c; h *= 1099511628211ull; }
        char key[32]; snprintf(key, sizeof key, "%016llx", (unsigned long long)h);
        const size_t slash = path.find_last_of('/');
        const std::string bin_path = (slash == std::string::npos ? std::string(".") : path.substr(0, slash)) +
                                     "/cache/v-" + key + ".bin";
        cl_int err;
        cl_program p = nullptr;
        std::ifstream fb(bin_path, std::ios::binary);
        if (fb) {
            std::string bin((std::istreambuf_iterator<char>(fb)), std::istreambuf_iterator<char>());
            const unsigned char * bp = (const unsigned char *)bin.data(); size_t bl = bin.size(); cl_int st;
            p = clCreateProgramWithBinary(ctx_, 1, &dev_, &bl, &bp, &st, &err);
            if (err != CL_SUCCESS || st != CL_SUCCESS ||
                clBuildProgram(p, 1, &dev_, options.c_str(), nullptr, nullptr) != CL_SUCCESS) {
                fprintf(stderr, "[vision] cached binary for %s rejected, rebuilding\n", path.c_str());
                if (p) clReleaseProgram(p);
                p = nullptr;
            }
        }
        if (!p) {
            const char * s = src.c_str(); size_t l = src.size();
            p = clCreateProgramWithSource(ctx_, 1, &s, &l, &err);
            if (err != CL_SUCCESS) return nullptr;
            err = clBuildProgram(p, 1, &dev_, options.c_str(), nullptr, nullptr);
            if (err != CL_SUCCESS) {
                size_t ll = 0; clGetProgramBuildInfo(p, dev_, CL_PROGRAM_BUILD_LOG, 0, nullptr, &ll);
                std::string log(ll, 0); clGetProgramBuildInfo(p, dev_, CL_PROGRAM_BUILD_LOG, ll, &log[0], nullptr);
                fprintf(stderr, "[vision] build of %s failed (%d):\n%s\n", path.c_str(), err, log.c_str());
                clReleaseProgram(p);
                return nullptr;
            }
            size_t bs = 0; clGetProgramInfo(p, CL_PROGRAM_BINARY_SIZES, sizeof bs, &bs, nullptr);
            std::vector<unsigned char> bin(bs); unsigned char * bp = bin.data();
            if (bs && clGetProgramInfo(p, CL_PROGRAM_BINARIES, sizeof bp, &bp, nullptr) == CL_SUCCESS) {
                const std::string tmp = bin_path + ".tmp";
                if (FILE * fo = fopen(tmp.c_str(), "wb")) {
                    fwrite(bin.data(), 1, bs, fo); fclose(fo); rename(tmp.c_str(), bin_path.c_str());
                }
            }
        }
        progs_[memo] = p;
        return p;
    }

  private:
    cl_context ctx_;
    cl_device_id dev_;
    cl_command_queue q_;
    std::string dev_id_;
    std::map<std::string, cl_program> progs_;
};
