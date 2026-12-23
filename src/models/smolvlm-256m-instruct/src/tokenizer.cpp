// Tokenizer derived from the upstream HuggingFace tokenizer.json
// (model.vocab and decoder sections). The decoder_chain below covers the
// common HuggingFace decoder steps used by this model — ByteLevel,
// Metaspace, Replace, Strip, ByteFallback, and Fuse. Add cases below if
// future tokenizers require a step type not handled here.

#include "tokenizer.h"
#include "model_config.h"
#include "special_tokens.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

// ── Step record baked from contract.decoder_chain ─────────────────────────
struct DecoderStep {
    std::string type;
    std::string from;
    std::string to;
    std::string replacement;
};

static const std::vector<DecoderStep> kDecoderChain = {
    DecoderStep{ /*type=*/"ByteLevel", /*from=*/"", /*to=*/"", /*replacement=*/"" },
};

static const std::unordered_set<int32_t> kSkipOnDecodeIds = { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 49152, 49153, 49154, 49155, 49156, 49157, 49158, 49159, 49160, 49161, 49162, 49163, 49164, 49165, 49166, 49167, 49168, 49169, 49170, 49171, 49172, 49173, 49174, 49175, 49176, 49177, 49178, 49179, 49180, 49181, 49182, 49183, 49184, 49185, 49186, 49187, 49188, 49189, 49190, 49191, 49192, 49193, 49194, 49195, 49196, 49197, 49198, 49199, 49200, 49201, 49202, 49203, 49204, 49205, 49206, 49207, 49208, 49209, 49210, 49211, 49212, 49213, 49214, 49215, 49216, 49217, 49218, 49219, 49220, 49221, 49222, 49223, 49224, 49225, 49226, 49227, 49228, 49229, 49230, 49231, 49232, 49233, 49234, 49235, 49236, 49237, 49238, 49239, 49240, 49241, 49242, 49243, 49244, 49245, 49246, 49247, 49248, 49249, 49250, 49251, 49252, 49253, 49254, 49255, 49256, 49257, 49258, 49259, 49260, 49261, 49262, 49263, 49264, 49265, 49266, 49267, 49268, 49269, 49270, 49271, 49272, 49273, 49274, 49275, 49276, 49277, 49278, 49279 };

// ── Stream-helper: read a little-endian uint32 ────────────────────────────
static bool read_u32_le(std::ifstream& in, uint32_t& v) {
    unsigned char b[4];
    in.read(reinterpret_cast<char*>(b), 4);
    if (!in) return false;
    v = static_cast<uint32_t>(b[0])
      | (static_cast<uint32_t>(b[1]) << 8)
      | (static_cast<uint32_t>(b[2]) << 16)
      | (static_cast<uint32_t>(b[3]) << 24);
    return true;
}

// ── ByteLevel decoder map (HuggingFace bytes_to_unicode inverted) ─────────
// HF maps each byte 0..255 to a unique Unicode code point so that all bytes
// can round-trip through string handling. To decode, we reverse: each Unicode
// codepoint in the chain output maps back to a byte. This is the standard
// GPT-2 / RoBERTa / Llama-BPE table.
static const std::unordered_map<uint32_t, uint8_t>& bytelevel_unicode_to_byte() {
    static const std::unordered_map<uint32_t, uint8_t> kMap = []() {
        std::unordered_map<uint32_t, uint8_t> m;
        // Bytes that are printable ASCII in HF's table map to themselves.
        std::vector<int> bs;
        for (int b = 33; b <= 126; b++) bs.push_back(b);
        for (int b = 161; b <= 172; b++) bs.push_back(b);
        for (int b = 174; b <= 255; b++) bs.push_back(b);
        std::vector<int> cs = bs;
        int n = 0;
        for (int b = 0; b < 256; b++) {
            if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
                bs.push_back(b);
                cs.push_back(256 + n);
                n++;
            }
        }
        for (size_t i = 0; i < bs.size(); i++) {
            m[static_cast<uint32_t>(cs[i])] = static_cast<uint8_t>(bs[i]);
        }
        return m;
    }();
    return kMap;
}

// Inverse map: byte → unicode codepoint (HF bytes_to_unicode). Used on ENCODE
// so that strings like "this image" become "thisĠimage" before BPE/vocab match
// against tokens stored as "Ġimage" (the GPT-2 / RoBERTa / Llama-BPE convention).
static const std::array<uint32_t, 256>& bytelevel_byte_to_codepoint() {
    static const std::array<uint32_t, 256> kMap = []() {
        std::array<uint32_t, 256> m{};
        std::vector<int> bs;
        for (int b = 33; b <= 126; b++) bs.push_back(b);
        for (int b = 161; b <= 172; b++) bs.push_back(b);
        for (int b = 174; b <= 255; b++) bs.push_back(b);
        std::vector<int> cs = bs;
        int n = 0;
        for (int b = 0; b < 256; b++) {
            if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
                bs.push_back(b);
                cs.push_back(256 + n);
                n++;
            }
        }
        for (size_t i = 0; i < bs.size(); i++) {
            m[(size_t)bs[i]] = (uint32_t)cs[i];
        }
        return m;
    }();
    return kMap;
}

// Encode a single unicode codepoint to UTF-8 and append to out.
static void append_codepoint_utf8(std::string& out, uint32_t cp) {
    if (cp < 0x80) {
        out.push_back((char)cp);
    } else if (cp < 0x800) {
        out.push_back((char)(0xC0 | (cp >> 6)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back((char)(0xE0 | (cp >> 12)));
        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    } else {
        out.push_back((char)(0xF0 | (cp >> 18)));
        out.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    }
}

// Apply HuggingFace ByteLevel ENCODE: replace each raw byte with its mapped
// printable codepoint (Ġ for space, Ċ for newline, etc.) so the vocab lookup
// matches tokens stored in their printable form.
static std::string bytelevel_encode_bytes(const std::string& text) {
    const auto& m = bytelevel_byte_to_codepoint();
    std::string out;
    out.reserve(text.size() * 2);
    for (unsigned char b : text) {
        append_codepoint_utf8(out, m[b]);
    }
    return out;
}

// Decode a UTF-8 string into a sequence of Unicode codepoints.
static std::vector<uint32_t> utf8_to_codepoints(const std::string& s) {
    std::vector<uint32_t> out;
    out.reserve(s.size());
    size_t i = 0;
    while (i < s.size()) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        uint32_t cp = 0;
        size_t len = 1;
        if (c < 0x80) { cp = c; len = 1; }
        else if ((c & 0xE0) == 0xC0) { cp = c & 0x1F; len = 2; }
        else if ((c & 0xF0) == 0xE0) { cp = c & 0x0F; len = 3; }
        else if ((c & 0xF8) == 0xF0) { cp = c & 0x07; len = 4; }
        else { i++; continue; }
        if (i + len > s.size()) break;
        for (size_t k = 1; k < len; k++) {
            unsigned char cc = static_cast<unsigned char>(s[i + k]);
            cp = (cp << 6) | (cc & 0x3F);
        }
        out.push_back(cp);
        i += len;
    }
    return out;
}

// Apply HuggingFace ByteLevel decode: codepoint sequence → byte sequence string.
static std::string apply_bytelevel(const std::string& concatenated) {
    const auto& m = bytelevel_unicode_to_byte();
    std::vector<uint32_t> cps = utf8_to_codepoints(concatenated);
    std::string out;
    out.reserve(cps.size());
    for (uint32_t cp : cps) {
        auto it = m.find(cp);
        if (it != m.end()) out.push_back(static_cast<char>(it->second));
        // Otherwise drop the codepoint silently — keeps output ASCII-clean
        // when the chain is misconfigured. Agent should diagnose if needed.
    }
    return out;
}

// Apply Metaspace decode: replace each occurrence of the replacement token
// (typically "▁", U+2581) with a space. Emitted by SentencePiece-family
// tokenizers (LLaMA, T5, etc.).
static std::string apply_metaspace(const std::string& s, const std::string& replacement) {
    if (replacement.empty()) return s;
    std::string out;
    out.reserve(s.size());
    size_t i = 0;
    while (i < s.size()) {
        if (s.compare(i, replacement.size(), replacement) == 0) {
            out.push_back(' ');
            i += replacement.size();
        } else {
            out.push_back(s[i]);
            i++;
        }
    }
    return out;
}

// Apply Replace decode: simple string replacement.
static std::string apply_replace(const std::string& s, const std::string& from, const std::string& to) {
    if (from.empty()) return s;
    std::string out;
    out.reserve(s.size());
    size_t i = 0;
    while (i < s.size()) {
        if (s.compare(i, from.size(), from) == 0) {
            out.append(to);
            i += from.size();
        } else {
            out.push_back(s[i]);
            i++;
        }
    }
    return out;
}

// Apply Strip decode: trim whitespace from one or both sides.
static std::string apply_strip(const std::string& s, const std::string& direction) {
    auto is_ws = [](unsigned char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; };
    size_t start = 0, end = s.size();
    if (direction != "right") {
        while (start < end && is_ws(static_cast<unsigned char>(s[start]))) start++;
    }
    if (direction != "left") {
        while (end > start && is_ws(static_cast<unsigned char>(s[end - 1]))) end--;
    }
    return s.substr(start, end - start);
}

// Apply ByteFallback decode: replace each occurrence of "<0xHH>" with the byte HH.
static std::string apply_byte_fallback(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    size_t i = 0;
    while (i < s.size()) {
        if (i + 6 <= s.size() && s[i] == '<' && s[i + 1] == '0' && s[i + 2] == 'x' && s[i + 5] == '>') {
            char h1 = s[i + 3], h2 = s[i + 4];
            auto hex = [](char c) -> int {
                if (c >= '0' && c <= '9') return c - '0';
                if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
                if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
                return -1;
            };
            int v1 = hex(h1), v2 = hex(h2);
            if (v1 >= 0 && v2 >= 0) {
                out.push_back(static_cast<char>((v1 << 4) | v2));
                i += 6;
                continue;
            }
        }
        out.push_back(s[i]);
        i++;
    }
    return out;
}

static std::string apply_decoder_chain(const std::string& concatenated) {
    std::string s = concatenated;
    for (const auto& step : kDecoderChain) {
        if (step.type == "ByteLevel") {
            s = apply_bytelevel(s);
        } else if (step.type == "Metaspace") {
            s = apply_metaspace(s, step.replacement);
        } else if (step.type == "Replace") {
            s = apply_replace(s, step.from, step.to);
        } else if (step.type == "Strip") {
            // step.from used as direction by some HF dumps; fallback to "both".
            s = apply_strip(s, step.from);
        } else if (step.type == "ByteFallback") {
            s = apply_byte_fallback(s);
        } else if (step.type == "Fuse") {
            // No-op for plain string concatenation.
        }
        // Unknown step types fall through. Add a case above if your contract
        // emits a step type not handled here.
    }
    return s;
}

}  // namespace

bool Tokenizer::load(const std::string& vocab_path) {
    std::ifstream in(vocab_path, std::ios::binary);
    if (!in) return false;

    uint32_t vocab_count = 0, merges_count = 0;
    if (!read_u32_le(in, vocab_count) || !read_u32_le(in, merges_count)) return false;

    id_to_token_.assign(vocab_count, std::string());
    token_to_id_.clear();
    token_to_id_.reserve(vocab_count);

    for (uint32_t k = 0; k < vocab_count; k++) {
        uint32_t id = 0, byte_len = 0;
        if (!read_u32_le(in, id)) return false;
        if (!read_u32_le(in, byte_len)) return false;
        std::string tok(byte_len, '\0');
        if (byte_len > 0) {
            in.read(&tok[0], byte_len);
            if (!in) return false;
        }
        if (id >= id_to_token_.size()) {
            id_to_token_.resize(id + 1, std::string());
        }
        id_to_token_[id] = tok;
        token_to_id_[tok] = static_cast<int32_t>(id);
    }

    merges_.clear();
    merges_.reserve(merges_count);
    for (uint32_t k = 0; k < merges_count; k++) {
        uint32_t a_len = 0, b_len = 0;
        if (!read_u32_le(in, a_len)) return false;
        std::string a(a_len, '\0');
        if (a_len > 0) { in.read(&a[0], a_len); if (!in) return false; }
        if (!read_u32_le(in, b_len)) return false;
        std::string b(b_len, '\0');
        if (b_len > 0) { in.read(&b[0], b_len); if (!in) return false; }
        merges_.emplace_back(std::move(a), std::move(b));
    }
    auto enc = std::make_shared<bpe::Encoder>();
    bpe_ = enc->build(token_to_id_, merges_, kSpecialTokens, sizeof(kSpecialTokens) / sizeof(kSpecialTokens[0]),
                      bpe::Split::kGpt2Digits) ? enc : nullptr;

    bos_id_ = 0;
    eos_id_ = 0;
    pad_id_ = 0;
    return true;
}

// Greedy longest-prefix tokenization. This is intentionally simple — it works
// well enough for the convergence loop's text-prompt mode in many models, but
// will diverge from HuggingFace's BPE / SentencePiece / WordPiece tokenizers
// on edge cases. Iterate on this method as the model family requires; the
// reference signal is reference/reference_tokens.json::input_ids.
// Detect whether the baked decoder chain treats "▁" (U+2581) as a space
// marker. If so, the matching ENCODE side must pre-process the input by
// prepending "▁" and converting interior spaces to "▁" — otherwise vocab
// lookups for tokens like "▁The", "▁teacher" will miss and the prompt
// round-trips back as "Theteacherworkedatthe" with no spaces. This is the
// standard SentencePiece convention shared by Llama / Mistral / OpenELM /
// Gemma / Phi.
static bool sentencepiece_metaspace_active() {
    for (const auto& step : kDecoderChain) {
        if ((step.type == "Metaspace") || (step.type == "Replace" && step.from == "â")) {
            return true;
        }
    }
    return false;
}

static std::string sentencepiece_preprocess(const std::string& text) {
    // Convention: prepend "▁" to the start of the string, and replace every
    // ASCII space with "▁". Internal whitespace runs collapse to one "▁"
    // each. The token vocab carries entries like "▁The"; this transform
    // makes greedy-longest-match find them.
    static const char kSpaceMarker[] = "â"; // UTF-8 for U+2581
    std::string out;
    out.reserve(text.size() + 4);
    out.append(kSpaceMarker);
    for (size_t i = 0; i < text.size(); i++) {
        if (text[i] == ' ') {
            out.append(kSpaceMarker);
        } else {
            out.push_back(text[i]);
        }
    }
    return out;
}

// Detect HF ByteLevel encoding (GPT-2/Llama-BPE/SmolVLM family). Vocab tokens
// are stored with bytes → printable codepoint mapping (Ġ for space, Ċ for \n).
// Without applying the same map on ENCODE, " image" (stored as "Ġimage") is
// never matched and the space silently drops — wrong-shaped prompt → model
// hallucinates because it sees "thisimage" instead of "this image".
static bool bytelevel_active_inner() {
    for (const auto& step : kDecoderChain) {
        if (step.type == "ByteLevel") return true;
    }
    return false;
}

std::vector<int32_t> Tokenizer::encode(const std::string& text) const {
    std::vector<int32_t> out;
    out.reserve(text.size());
    if (bpe_) { bpe_->encode(text, out); return out; }
    // Apply SentencePiece-family preprocessing when the decoder chain
    // expects metaspace markers; OR HF-ByteLevel mapping when vocab is
    // stored with byte→codepoint encoding (Ġ, Ċ, …). Critical for GPT-2 /
    // SmolVLM family — without this, ENCODE silently drops every space.
    std::string staged;
    if (sentencepiece_metaspace_active()) {
        staged = sentencepiece_preprocess(text);
    } else if (bytelevel_active_inner()) {
        staged = bytelevel_encode_bytes(text);
    } else {
        staged = text;
    }
    size_t i = 0;
    while (i < staged.size()) {
        // Greedy longest match against vocab.
        size_t best_len = 0;
        int32_t best_id = -1;
        for (size_t span = std::min<size_t>(staged.size() - i, 32); span >= 1; span--) {
            auto it = token_to_id_.find(staged.substr(i, span));
            if (it != token_to_id_.end()) {
                best_len = span;
                best_id = it->second;
                break;
            }
        }
        if (best_id < 0) {
            // Unknown byte — emit no token and advance one byte. Agent should
            // extend this with the family-appropriate fallback (ByteFallback,
            // <unk>, byte-pair merges, etc.) for production correctness.
            i++;
            continue;
        }
        out.push_back(best_id);
        i += best_len;
    }
    return out;
}

// SmolVLM chat-template + single-tile image-block builder. Verified id pattern
// against HF AutoProcessor in reference/_gen_prompt_ids.py.
//
// Image-present sequence:
//   <|im_start|> "User:" <fake> <global-img> 64x<image> <fake> <user_text> <end_of_utterance> "\n" <|im_start|> "Assistant:"
// Text-only:
//   <|im_start|> "User: " <user_text> <end_of_utterance> "\n" <|im_start|> "Assistant:"
std::vector<int32_t> Tokenizer::build_vlm_prompt(bool image_present,
                                                 const std::string& user_text) const {
    return build_vlm_chat({{'U', user_text}}, image_present ? 0 : -1);
}

// Later turns follow as "User: ..."/"Assistant: ..." lines, each closed by
// <end_of_utterance> "\n"; <|im_start|> appears once, at the very start.
std::vector<int32_t> Tokenizer::build_vlm_chat(const std::vector<ChatTurn>& turns,
                                               int image_turn) const {
    constexpr int32_t IM_START = 1;
    constexpr int32_t END_OF_UTTERANCE = 49279;
    constexpr int32_t FAKE_TOKEN_AROUND_IMAGE = 49189;
    constexpr int32_t GLOBAL_IMG = 49152;
    constexpr int32_t IMAGE_TOKEN = 49190;
    // Tracks the runtime --image-size flag: 36 placeholders at 384px (24x24 →
    // pixel-shuffle scale 4 → 6x6=36), 64 at 512px (32x32 → 8x8=64). Must
    // equal (IMAGE_SIZE/PATCH_SIZE/SCALE_FACTOR)^2 or splice op crashes on
    // count mismatch with the vision-tower output.
    const int NUM_IMAGE_PLACEHOLDERS = MODEL_CONFIG::runtime_num_image_placeholders();

    std::vector<int32_t> out;
    out.push_back(IM_START);

    auto append_encoded = [&](const std::string& s) {
        auto enc = this->encode(s);
        out.insert(out.end(), enc.begin(), enc.end());
    };

    for (size_t t = 0; t < turns.size(); ++t) {
        const std::string& text = turns[t].text;
        if (turns[t].role == 'A') {
            // The model's own replies start with a space; a host may have trimmed it.
            append_encoded("Assistant:" + (!text.empty() && text[0] == ' ' ? text : " " + text));
        } else if ((int)t == image_turn) {
            // Role+colon: ':' (no trailing space) for image, ': ' otherwise per chat template.
            append_encoded("User:");
            out.push_back(FAKE_TOKEN_AROUND_IMAGE);
            out.push_back(GLOBAL_IMG);
            for (int i = 0; i < NUM_IMAGE_PLACEHOLDERS; ++i) out.push_back(IMAGE_TOKEN);
            out.push_back(FAKE_TOKEN_AROUND_IMAGE);
            append_encoded(text);
        } else {
            append_encoded("User: " + text);  // one text: the space goes with the first word
        }
        out.push_back(END_OF_UTTERANCE);
        // HF chat template emits just a newline (token 198 = "Ċ") before
        // "Assistant:", NOT <|im_start|>. Earlier we pushed IM_START here which
        // gave the model a wrong-shaped prompt → hallucinated webpage replies.
        append_encoded("\n");
    }
    append_encoded("Assistant:");
    return out;
}

// Follow-up user turn for an in-progress conversation. Verified against the
// HF idefics3 chat template:
//
//   <|im_start|>User:<image>Q1<end_of_utterance>
//   Assistant: A1<end_of_utterance>
//   User: Q2<end_of_utterance>
//   Assistant:
//
// Two things that look like they should be here but ARE NOT:
//   - No <|im_start|> per follow-up turn. The template emits IM_START
//     exactly once at the very start of the conversation, not per turn.
//     Inserting it mid-dialogue confuses the model.
//   - The leading <end_of_utterance> closes the PRIOR assistant turn.
//     main.cpp's decode loop breaks on EOU sample WITHOUT forwarding
//     it, so the KV cache from the prior turn does not contain that
//     closing EOU. We re-supply it here so the model sees the same
//     turn-boundary token train as HF's chat-template rendering.
std::vector<int32_t> Tokenizer::build_vlm_followup_user_turn(const std::string& user_text) const {
    constexpr int32_t END_OF_UTTERANCE = 49279;

    std::vector<int32_t> out;
    out.reserve(32 + user_text.size());

    auto append_encoded = [&](const std::string& s) {
        auto enc = this->encode(s);
        out.insert(out.end(), enc.begin(), enc.end());
    };

    out.push_back(END_OF_UTTERANCE);     // close prior assistant turn (KV is missing this)
    append_encoded("\n");
    append_encoded("User: " + user_text);  // one text: the space goes with the first word
    out.push_back(END_OF_UTTERANCE);
    append_encoded("\n");
    append_encoded("Assistant:");

    return out;
}

std::string Tokenizer::decode(const std::vector<int32_t>& token_ids) const {
    std::string concatenated;
    concatenated.reserve(token_ids.size() * 4);
    for (int32_t id : token_ids) {
        if (kSkipOnDecodeIds.find(id) != kSkipOnDecodeIds.end()) continue;
        if (id < 0 || static_cast<size_t>(id) >= id_to_token_.size()) continue;
        concatenated.append(id_to_token_[static_cast<size_t>(id)]);
    }
    return apply_decoder_chain(concatenated);
}
