// Host-only study: what does quantizing the ACTIVATIONS of the 1-bit GEMV do to the real model's
// logits? Teacher-forced over given token ids; every mode is compared with the fp32 reference.
//   numerics_host model.nnb ids.txt mode[,mode...]     (one sequence of ids per line)
// mode: f32 | i<P> (P-bit, one scale per 128) | i<P>b32 (one scale per 32) | h (nibble sums in fp16)
#include "../src/q1.h"
static int g_bits = 0, g_block = 128; static bool g_half = false; static double g_errsum = 0; static long g_errn = 0;
static void q1_gemv_hook(const uint8_t* q1, const float* x, float* y, int N, int K, int nt) {
    const int U = K / 128; std::vector<float> xq(x, x + K);
    if (g_bits) for (int b = 0; b < K; b += g_block) {
        float mx = 0; for (int i = 0; i < g_block; ++i) mx = std::max(mx, fabsf(x[b + i]));
        if (mx == 0) continue; const float top = (float)((1 << (g_bits - 1)) - 1);
        for (int i = 0; i < g_block; ++i) xq[b + i] = nearbyintf(x[b + i] * (top / mx)) * (mx / top);
    }
    std::vector<float> T((size_t)U * 16 * 256);
    for (int s = 0; s < U * 16; ++s) {
        float nb[2][16];
        for (int h = 0; h < 2; ++h) for (int e = 0; e < 16; ++e) {
            float a = 0; for (int i = 0; i < 4; ++i) a += (e >> i & 1) ? xq[s * 8 + h * 4 + i] : -xq[s * 8 + h * 4 + i];
            nb[h][e] = g_half ? half_to_float(float_to_half(a)) : a;
        }
        for (int b = 0; b < 256; ++b) T[s * 256 + b] = nb[0][b & 15] + nb[1][b >> 4];
    }
    std::vector<std::thread> th;
    for (int t = 0; t < nt; ++t) th.emplace_back([&, t] {
        for (int r = (long)N * t / nt; r < (long)N * (t + 1) / nt; ++r) {
            const uint8_t* p = q1 + (size_t)r * U * 18; float acc = 0;
            for (int u = 0; u < U; ++u, p += 18) {
                uint16_t sh; memcpy(&sh, p, 2); float a = 0;
                for (int i = 0; i < 16; ++i) a += T[(size_t)(u * 16 + i) * 256 + p[2 + i]];
                acc += half_to_float(sh) * a;
            }
            y[r] = acc;
        }
    });
    for (auto& t : th) t.join();
}
#define q1_gemv q1_gemv_hook
#include <algorithm>
#include <fstream>
#include <sstream>
#include "../src/reference_model.h"
int main(int argc, char** argv) {
    Nnb nnb(argv[1]); std::vector<std::string> modes; { std::stringstream s(argv[3]); std::string t; while (std::getline(s, t, ',')) modes.push_back(t); }
    auto set = [](const std::string& m) { g_bits = 0; g_block = 128; g_half = false; if (m[0] == 'h') g_half = true; if (m[0] == 'i') { g_bits = atoi(&m[1]); if (m.find("b32") != std::string::npos) g_block = 32; } };
    std::ifstream f(argv[2]); std::string line; std::map<std::string, std::vector<double>> rel; std::map<std::string, int> flips; std::map<std::string, double> worstgap; int rows = 0;
    while (std::getline(f, line)) {
        std::stringstream s(line); std::vector<int> ids; int v; while (s >> v) ids.push_back(v);
        Model ref(nnb); std::vector<std::vector<float>> R; set("f32");
        for (size_t i = 0; i < ids.size(); ++i) R.push_back(ref.forward(ids[i], (int)i));
        rows += (int)ids.size();
        for (auto& m : modes) {
            Model md(nnb); set(m);
            for (size_t i = 0; i < ids.size(); ++i) {
                auto& l = md.forward(ids[i], (int)i); auto& r = R[i]; double e = 0, n = 0; int a = 0, b = 0;
                for (size_t j = 0; j < l.size(); ++j) { e += (double)(l[j] - r[j]) * (l[j] - r[j]); n += (double)r[j] * r[j]; if (l[j] > l[a]) a = (int)j; if (r[j] > r[b]) b = (int)j; }
                rel[m].push_back(std::sqrt(e / n));
                if (a != b) { flips[m]++; worstgap[m] = std::max(worstgap[m], (double)(r[b] - r[a])); }
            }
        }
    }
    for (auto& m : modes) { auto v = rel[m]; double s = 0; for (double x : v) s += x; std::sort(v.begin(), v.end());
        printf("%-8s rows %d  logits rel-RMS mean %.2e median %.2e worst %.2e  argmax flips %d (largest reference gap %.3f)\n", m.c_str(), rows, s / v.size(), v[v.size() / 2], v.back(), flips[m], worstgap[m]); }
}
