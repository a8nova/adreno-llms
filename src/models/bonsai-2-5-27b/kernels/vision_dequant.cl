// Weight upload for the vision tower: the raw tensor bytes from vision.nnb (row-major [N][K], ggml's
// ne[0] = K fastest) go to the GPU untouched and are expanded here to half, transposed to K-major [K][N]
// for vision_gemm.cl. Replaces a per-image fp32 dequantise on the CPU. Work-item (n, k) with n fastest,
// so the writes are contiguous.

__kernel void deq_q8_0_t(__global const uchar* raw, __global half* wt, const int N, const int K)
{
    const int n = get_global_id(0), k = get_global_id(1);
    if (n >= N || k >= K) return;
    const size_t e = (size_t)n * K + k;                       // K % 32 == 0 (host-checked)
    __global const uchar* blk = raw + (e / 32) * 34;          // [half d][32 x int8]
    const float d = vload_half(0, (__global const half*)blk);
    const float q = (float)((__global const char*)blk)[2 + (int)(e % 32)];
    vstore_half_rte(d * q, (size_t)k * N + n, wt);
}

__kernel void deq_f16_t(__global const half* raw, __global half* wt, const int N, const int K)
{
    const int n = get_global_id(0), k = get_global_id(1);
    if (n >= N || k >= K) return;
    const float v = vload_half((size_t)n * K + k, raw);
    vstore_half_rte(v, (size_t)k * N + n, wt);
}

__kernel void deq_f32_t(__global const float* raw, __global half* wt, const int N, const int K)
{
    const int n = get_global_id(0), k = get_global_id(1);
    if (n >= N || k >= K) return;
    const float v = raw[(size_t)n * K + k];
    vstore_half_rte(v, (size_t)k * N + n, wt);
}
