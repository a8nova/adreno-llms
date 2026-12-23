#pragma once
// Reference: .nnport/tokenizer.json:model.vocab
// Reference: .nnport/tokenizer.json:model.merges
// Reference: .nnport/tokenizer.json:decoder
//
// Starting-point tokenizer header emitted by PortTokenizer. Iterate as needed
// for your model family — same workflow as layer files. Keep at least one
// "// Reference: .nnport/tokenizer.json:<section>" line in the first 40 lines
// (Build gate enforces this, same rule as NN layer code).

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace bpe { class Encoder; }

class Tokenizer {
public:
    bool load(const std::string& vocab_path);

    std::vector<int32_t> encode(const std::string& text) const;
    std::string decode(const std::vector<int32_t>& token_ids) const;

    // SmolVLM single-tile chat-template + image-placeholder builder.
    // image_present=true emits 64 IMAGE_TOKEN_ID placeholders inside a global-img block
    // so the on-device splice has exactly as many positions as pixel_shuffle features.
    std::vector<int32_t> build_vlm_prompt(bool image_present,
                                         const std::string& user_text) const;

    // The same prompt for a whole conversation. role: 'U' user, 'A' assistant.
    // image_turn >= 0: the photo belongs to that (user) turn.
    struct ChatTurn { char role; std::string text; };
    std::vector<int32_t> build_vlm_chat(const std::vector<ChatTurn>& turns, int image_turn) const;

    // Chat-template tokens for a follow-up user turn that continues an existing
    // conversation. Leading "\n" separates from the prior turn's <end_of_utterance>.
    // No image-placeholder block — image features only live in the very first turn's
    // KV slots; later turns are pure text.
    std::vector<int32_t> build_vlm_followup_user_turn(const std::string& user_text) const;

    int32_t bos_token_id() const { return bos_id_; }
    int32_t eos_token_id() const { return eos_id_; }
    int32_t pad_token_id() const { return pad_id_; }
    int32_t vocab_size() const { return static_cast<int32_t>(id_to_token_.size()); }

private:
    // Parsed vocab: index = token id, value = raw UTF-8 bytes for that token.
    std::vector<std::string> id_to_token_;
    std::unordered_map<std::string, int32_t> token_to_id_;
    // BPE merges (a, b) → ab. Order matters; first match in this list wins.
    std::vector<std::pair<std::string, std::string>> merges_;
    // The merge rules by id, as Hugging Face applies them. Null if they do not fit the vocabulary, then
    // encode() takes the longest match, which splits many words differently from the tokenizer the
    // model learned with.
    std::shared_ptr<bpe::Encoder> bpe_;

    int32_t bos_id_ = -1;
    int32_t eos_id_ = -1;
    int32_t pad_id_ = -1;
};
