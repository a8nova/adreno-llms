#pragma once

#include <CL/cl.h>

#include <cstring>

// ARM Mali / Immortalis. Their driver starts no work before a flush, and they are
// the GPUs where the decode path is measured (decode_choice.h).
inline bool nnopt_is_mali(cl_device_id dev) {
    static int cached = -1;
    if (cached < 0) {
        char n[256] = {0};
        clGetDeviceInfo(dev, CL_DEVICE_NAME, sizeof(n) - 1, n, nullptr);
        cached = (std::strstr(n, "Mali") || std::strstr(n, "Immortalis")) ? 1 : 0;
    }
    return cached == 1;
}
