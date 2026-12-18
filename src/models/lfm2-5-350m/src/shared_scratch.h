#pragma once
// One set of activation scratch buffers shared by every layer of the same kind.
//
// The layers run strictly one after another on one in-order queue, and everything a layer writes
// here is consumed before the next layer of the same kind runs, so they never need their own copy.
// Per-layer copies were cheap while prefill ran one token at a time; with batched prefill
// (128 rows) they cost 67 MB of GPU memory on LFM2.5-230M.
//
// The pool owns the buffers. Callers keep a borrowed handle and MUST call get() again on every
// forward(): another layer may have grown the buffer since. Releasing the old buffer while commands
// that use it are still queued is fine (OpenCL keeps it alive until they finish).

#include "opencl_context.h"

#include <algorithm>
#include <cstddef>
#include <map>
#include <string>

class SharedScratch {
 public:
  // Buffer `name` with at least `bytes`. nullptr on failure (error code in *err).
  static cl_mem get(cl_context ctx, const char* name, size_t bytes, cl_int* err) {
    Slot& s = slots()[name];
    *err = CL_SUCCESS;
    if (s.buf && s.bytes >= bytes) return s.buf;
    if (s.buf) { clReleaseMemObject(s.buf); s.buf = nullptr; s.bytes = 0; }
    s.buf = clCreateBuffer(ctx, CL_MEM_READ_WRITE, bytes, nullptr, err);
    if (*err != CL_SUCCESS) { s.buf = nullptr; return nullptr; }
    s.bytes = bytes;
    return s.buf;
  }

  // Row capacity to allocate for a `rows`-token pass: decode (1) stays exact, prompts round up to a
  // multiple of 64 so prompts of slightly different lengths do not reallocate.
  static size_t rows(int n) { return n <= 1 ? 1 : ((size_t)n + 63) / 64 * 64; }

  static void release_all() {
    for (auto& kv : slots()) if (kv.second.buf) clReleaseMemObject(kv.second.buf);
    slots().clear();
  }

 private:
  struct Slot { cl_mem buf = nullptr; size_t bytes = 0; };
  static std::map<std::string, Slot>& slots() { static std::map<std::string, Slot> m; return m; }
};
