#include "sampler.h"

#include "debug_utils.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>

Sampler::Sampler(const SamplerConfig& config) : config_(config) {}

int Sampler::sample(std::vector<float>& logits,
                    const std::vector<int32_t>& generated_ids) const {
    // Debug: show top logit before any processing (debug-only; don't trip runtime-errors gate)
#ifdef NNOPT_DEBUG
    if (!logits.empty()) {
        auto max_it = std::max_element(logits.begin(), logits.end());
        int max_idx = static_cast<int>(max_it - logits.begin());
        bool all_zero = std::all_of(logits.begin(), logits.end(), [](float v) { return v == 0.0f; });
        NNOPT_CHECKPOINT_FMT("Sampler: max_logit=%.4f at id=%d, logits_size=%zu%s",
                             *max_it,
                             max_idx,
                             logits.size(),
                             all_zero ? " [ALL ZEROS - BROKEN!]" : "");
    }
#endif
    // 1. Apply repetition penalty
    if (config_.repetition_penalty != 1.0f && !generated_ids.empty()) {
        for (int id : generated_ids) {
            if (id >= 0 && id < static_cast<int>(logits.size())) {
                if (logits[id] > 0.0f) {
                    logits[id] /= config_.repetition_penalty;
                } else {
                    logits[id] *= config_.repetition_penalty;
                }
            }
        }
    }

    // 2. Greedy: return argmax when temperature <= 0
    if (config_.temperature <= 0.0f) {
        return static_cast<int>(
            std::max_element(logits.begin(), logits.end()) - logits.begin());
    }

    // 3+4. Top-k selection. Only the kept candidates are ever used, so find them in ONE
    // linear pass with a small sorted list instead of sorting all V=65536 indices per
    // token (the full sort cost several ms of host time per token on budget CPUs while
    // the GPU sat idle). Temperature is a positive scale, so it does not change the order
    // and is applied to the kept logits only, with the same float ops as before.
    // Ties are broken by token id (lower id first) so the result is deterministic.
    const int V = static_cast<int>(logits.size());
    int keep = V;
    if (config_.top_k > 0 && config_.top_k < keep) {
        keep = config_.top_k;
    }
    auto by_logit = [&](int a, int b) {
        return logits[a] > logits[b] || (logits[a] == logits[b] && a < b);
    };
    std::vector<int> indices;
    if (keep < V) {
        indices.reserve(keep + 1);
        float thr = -INFINITY;   // logit of the current k-th candidate once the list is full
        for (int i = 0; i < V; ++i) {
            const float v = logits[i];
            // A later index with an EQUAL logit never beats an earlier one (id tie-break).
            if ((int)indices.size() == keep && !(v > thr)) continue;
            indices.insert(std::upper_bound(indices.begin(), indices.end(), i, by_logit), i);
            if ((int)indices.size() > keep) indices.pop_back();
            if ((int)indices.size() == keep) thr = logits[indices.back()];
        }
    } else {
        indices.resize(V);
        std::iota(indices.begin(), indices.end(), 0);
        std::sort(indices.begin(), indices.end(), by_logit);
    }
    for (int i = 0; i < keep; ++i) logits[indices[i]] /= config_.temperature;

    // 6. Softmax over kept logits
    float max_val = logits[indices[0]];
    std::vector<float> probs(keep);
    float sum = 0.0f;
    for (int i = 0; i < keep; ++i) {
        probs[i] = std::exp(logits[indices[i]] - max_val);
        sum += probs[i];
    }
    for (int i = 0; i < keep; ++i) probs[i] /= sum;

    // 7. Top-p (nucleus): find cutoff where cumulative prob >= top_p
    if (config_.top_p < 1.0f) {
        float cumulative = 0.0f;
        int cutoff = keep;
        for (int i = 0; i < keep; ++i) {
            cumulative += probs[i];
            if (cumulative >= config_.top_p) {
                cutoff = i + 1;
                break;
            }
        }
        if (cutoff < keep) {
            keep = cutoff;
            // Re-normalize
            sum = 0.0f;
            for (int i = 0; i < keep; ++i) sum += probs[i];
            for (int i = 0; i < keep; ++i) probs[i] /= sum;
        }
    }

    // 8. Sample from the filtered distribution
    static thread_local std::mt19937 rng(42);
    if (config_.seed != 42) {
        rng.seed(config_.seed);
    }
    std::discrete_distribution<int> dist(probs.begin(), probs.begin() + keep);
    return indices[dist(rng)];
}
