#pragma once
// Reference: (model metadata):model.vocab
// Reference: (model metadata):model.merges
// Reference: (model metadata):decoder
//
// Starting-point tokenizer header emitted by PortTokenizer. Iterate as needed
// for your model family — same workflow as layer files. Keep at least one
// "// Reference: (model metadata):<section>" line in the first 40 lines
// (Build gate enforces this, same rule as NN layer code).

#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

class Tokenizer {
public:
    bool load(const std::string& vocab_path);

    // add_bos=true (default) prepends <|startoftext|> + an add_prefix_space " "
    // (canonical for a standalone single sequence). Chat mode passes false so
    // per-turn text segments don't repeat the BOS / leading space that the
    // ChatML scaffold already places via raw special-token IDs.
    std::vector<int32_t> encode(const std::string& text, bool add_bos = true) const;
    std::string decode(const std::vector<int32_t>& token_ids) const;

    int32_t bos_token_id() const { return bos_id_; }
    int32_t eos_token_id() const { return eos_id_; }
    int32_t pad_token_id() const { return pad_id_; }
    int32_t vocab_size() const { return static_cast<int32_t>(id_to_token_.size()); }

private:
    // Parsed vocab: index = token id, value = raw UTF-8 bytes for that token.
    std::vector<std::string> id_to_token_;
    std::unordered_map<std::string, int32_t> token_to_id_;
    // BPE merges, (left id, right id) → rank and merged id. The lowest rank is applied first.
    // Empty if neither the vocabulary file nor tokenizer.json has the merge rules.
    struct Merge { int32_t rank, id; };
    std::unordered_map<uint64_t, Merge> merges_;
    int32_t byte_id_[256] = {};
    struct Special { std::string text; int32_t id; };
    std::vector<Special> specials_;

    void set_merges(const std::vector<std::pair<std::string, std::string>>& rules);
    void encode_piece(const char* s, size_t n, std::vector<int32_t>& out) const;
    void encode_plain(const std::string& t, std::vector<int32_t>& out) const;
    void encode_longest_match(const std::string& t, std::vector<int32_t>& out) const;

    int32_t bos_id_ = -1;
    int32_t eos_id_ = -1;
    int32_t pad_id_ = -1;
};
