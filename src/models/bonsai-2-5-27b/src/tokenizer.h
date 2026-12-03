// Byte-level BPE tokenizer of the qwen35 vocabulary (llama.cpp src/llama-vocab.cpp + src/unicode.cpp).
#pragma once
#include <string>
#include <unordered_map>
#include <vector>

struct Tokenizer {
    std::vector<std::string> text;   // token text as stored in the GGUF (byte-encoded for normal tokens)
    std::vector<int> type;           // llama token type: 1 normal, 3 control, 4 user defined, 5 unused, 6 byte
    std::vector<int> eog;
    std::unordered_map<std::string, int> tok_id;
    std::unordered_map<std::string, int> merge_rank;   // "left right" -> rank
    std::vector<int> specials;       // control + user-defined ids, longest text first

    bool load(const std::string & path);
    std::vector<int> encode(const std::string & s) const;   // parse_special = true, no BOS (add_bos false)
    std::string piece(int id) const;                          // token_to_piece(special = true)
    bool is_eog(int id) const;
};
