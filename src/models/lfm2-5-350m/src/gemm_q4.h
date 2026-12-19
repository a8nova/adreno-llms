#pragma once
// Batched (M>1) matmul for quantized weights, used by PREFILL (kernels/gemm_q4.cl).
//
// Without it a q4/int8 prompt runs as one single-token forward per prompt token, so prefill
// runs at decode speed. With it the whole prompt (in chunks) goes through each layer once.
//
// Safety: nnopt_qgemm_ready() builds the kernel and checks it against a CPU reference on real
// registered weights the first time it is asked. If the build or that check fails on a device,
// it returns false for the rest of the process and the model keeps the per-token prefill.

#include "opencl_context.h"  // CL headers with the project's CL_TARGET_OPENCL_VERSION

void nnopt_qgemm_register_q4(cl_mem W, cl_mem scale, int N, int K);
void nnopt_qgemm_register_i8(cl_mem W, cl_mem scale, int N, int K);

// True if W was registered as a quantized (q4 or int8) weight.
bool nnopt_qgemm_has(cl_mem W);

// Build + validate once per process. False => the caller must use per-token prefill.
bool nnopt_qgemm_ready(cl_command_queue queue);

// Rows the batched kernel works on at a time: a prompt pass is cheapest at a multiple of this.
int nnopt_qgemm_rows();

// out[M,N] = x[M,K] @ dequant(W[N,K])^T. False on any failure (caller must not fall back to
// an fp16 GEMM on the packed bytes).
bool nnopt_qgemm(cl_command_queue queue, int M, int N, int K, cl_mem x, cl_mem W, cl_mem out);
