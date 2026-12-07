#pragma once

#include "gguf_loader.h"
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

struct ChatMessage {
    std::string role;
    std::string content;
};

class Qwen4Tokenizer {
public:
    bool init(const TokenizerData& data);

    std::vector<int32_t> encode(const std::string& text, bool allow_special = true) const;
    std::string decode_token(int32_t id) const;
    std::string decode(const std::vector<int32_t>& ids) const;

    std::string format_chat(const std::string& user_msg,
                            const std::string& system_msg = "",
                            bool enable_thinking = false) const;
    std::string format_messages(const std::vector<ChatMessage>& messages,
                                bool enable_thinking = false) const;

    int32_t eos_id() const { return eos_id_; }
    int32_t pad_id() const { return pad_id_; }
    int32_t im_end_id() const { return im_end_id_; }
    int32_t vocab_size() const { return static_cast<int32_t>(id_to_token_.size()); }

private:
    std::vector<std::string> id_to_token_;
    std::vector<std::string> id_to_raw_bytes_;
    std::vector<int32_t> token_types_;
    std::unordered_map<std::string, int32_t> token_to_id_;
    std::unordered_map<uint64_t, uint32_t> merge_ranks_;
    std::vector<std::pair<std::string, int32_t>> special_tokens_;

    std::string byte_to_utf8_[256];
    int32_t eos_id_ = 248046;
    int32_t pad_id_ = 248044;
    int32_t im_end_id_ = 248046;

    void encode_chunk(const std::string& chunk, std::vector<int32_t>& out) const;
    void bpe_encode_piece(const std::string& piece, std::vector<int32_t>& out) const;
};
