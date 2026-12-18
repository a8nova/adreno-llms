#pragma once
// Remembers on disk that a kernel self-check passed, so it runs once instead of on every start.
//
// A result counts only if the file matches, byte for byte, a record built from everything the check
// depends on: GPU name / vendor / OpenCL version / driver version, the Android and vendor build
// fingerprints (a system update can replace the driver without a new version string), the engine's
// ELF build id, the kernel source + build options, the compiled kernel binary that was checked, the
// model file, and the check's own name and geometry. Missing, truncated, corrupt or outdated files
// never match, so the check simply runs again. Failures are never stored: the caller takes its safe
// fallback and the next start checks again. If any part of the identity is unknown, nothing is
// stored and nothing is trusted. NNOPT_SELFCHECK_CACHE=0 turns the store off (always check).

#include "opencl_context.h"

#include <string>

// Identity of the loaded model file (Weights::identity()). Empty = unknown = store disabled.
void nnopt_selfcheck_set_model(const std::string& identity);

// `check` names the check, its shape and geometry; `prog` is the program it validates (must come
// from OpenCLContext::build_cached_program_from_queue with from_binary=true).
bool nnopt_selfcheck_passed(cl_command_queue queue, const std::string& check, cl_program prog);
void nnopt_selfcheck_store_pass(cl_command_queue queue, const std::string& check, cl_program prog);

// Forget every stored result (called when inference fails at run time).
void nnopt_selfcheck_invalidate_all();
