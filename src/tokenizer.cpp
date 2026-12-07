#include "tokenizer.h"

#include <algorithm>
#include <queue>
#include <cstring>

namespace {

std::string cp_to_utf8(uint32_t cp) {
    std::string s;
    if (cp < 0x80) {
        s.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        s.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        s.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        s.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    return s;
}

uint32_t next_utf8_cp(const std::string& s, size_t& i) {
    uint8_t c = static_cast<uint8_t>(s[i]);
    if (c < 0x80) { ++i; return c; }
    if ((c & 0xE0) == 0xC0 && i + 1 < s.size()) {
        uint32_t cp = ((c & 0x1Fu) << 6) | (static_cast<uint8_t>(s[i + 1]) & 0x3Fu);
        i += 2;
        return cp;
    }
    if ((c & 0xF0) == 0xE0 && i + 2 < s.size()) {
        uint32_t cp = ((c & 0x0Fu) << 12) | ((static_cast<uint8_t>(s[i + 1]) & 0x3Fu) << 6) |
                      (static_cast<uint8_t>(s[i + 2]) & 0x3Fu);
        i += 3;
        return cp;
    }
    if ((c & 0xF8) == 0xF0 && i + 3 < s.size()) {
        uint32_t cp = ((c & 0x07u) << 18) | ((static_cast<uint8_t>(s[i + 1]) & 0x3Fu) << 12) |
                      ((static_cast<uint8_t>(s[i + 2]) & 0x3Fu) << 6) | (static_cast<uint8_t>(s[i + 3]) & 0x3Fu);
        i += 4;
        return cp;
    }
    ++i;
    return c;
}

inline bool is_unicode_space(uint32_t cp) {
    return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\f' || cp == '\v' ||
           cp == 0x00A0 || (cp >= 0x2000 && cp <= 0x200A) || cp == 0x3000;
}

inline bool is_unicode_digit(uint32_t cp) {
    return (cp >= '0' && cp <= '9');
}

inline bool is_unicode_letter_or_mark(uint32_t cp) {
    if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return true;
    if (cp >= 0x00C0 && cp <= 0x02AF && cp != 0x00D7 && cp != 0x00F7) return true;
    if (cp >= 0x0300 && cp <= 0x036F) return true;
    if (cp >= 0x0370 && cp <= 0x052F) return true;
    if (cp >= 0x0590 && cp <= 0x06FF) return true;
    if (cp >= 0x0900 && cp <= 0x1FFF) return true;
    if (cp >= 0x3040 && cp <= 0x30FF) return true;
    if (cp >= 0x3400 && cp <= 0x9FFF) return true;
    if (cp >= 0xAC00 && cp <= 0xD7AF) return true;
    if (cp >= 0xF900 && cp <= 0xFAFF) return true;
    return false;
}

inline char to_lower_ascii(uint32_t cp) {
    if (cp >= 'A' && cp <= 'Z') return static_cast<char>(cp + 32);
    return static_cast<char>(cp);
}

size_t match_contraction(const std::vector<uint32_t>& cps, size_t idx) {
    if (idx + 1 >= cps.size() || cps[idx] != '\'') return 0;
    char c1 = to_lower_ascii(cps[idx + 1]);
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
    if (idx + 2 < cps.size()) {
        char c2 = to_lower_ascii(cps[idx + 2]);
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) return 3;
    }
    return 0;
}

}

bool Qwen4Tokenizer::init(const TokenizerData& data) {
    id_to_token_ = data.tokens;
    token_types_ = data.token_types;
    eos_id_ = data.eos_token_id;
    pad_id_ = data.pad_token_id;

    bool is_direct[256] = {};
    for (int b = '!'; b <= '~'; ++b) is_direct[b] = true;
    for (int b = 0xA1; b <= 0xAC; ++b) is_direct[b] = true;
    for (int b = 0xAE; b <= 0xFF; ++b) is_direct[b] = true;

    std::unordered_map<uint32_t, uint8_t> cp_to_byte;
    uint32_t extra = 256;
    for (int b = 0; b < 256; ++b) {
        uint32_t cp = is_direct[b] ? static_cast<uint32_t>(b) : extra++;
        byte_to_utf8_[b] = cp_to_utf8(cp);
        cp_to_byte[cp] = static_cast<uint8_t>(b);
    }

    token_to_id_.clear();
    token_to_id_.reserve(id_to_token_.size() * 2);
    id_to_raw_bytes_.resize(id_to_token_.size());
    special_tokens_.clear();

    for (size_t i = 0; i < id_to_token_.size(); ++i) {
        const std::string& tok = id_to_token_[i];
        token_to_id_[tok] = static_cast<int32_t>(i);
        bool is_special = (i < token_types_.size() && token_types_[i] == 3);
        if (is_special) {
            special_tokens_.emplace_back(tok, static_cast<int32_t>(i));
            id_to_raw_bytes_[i] = tok;
            if (tok == "<|im_end|>") im_end_id_ = static_cast<int32_t>(i);
        } else {
            std::string raw;
            raw.reserve(tok.size());
            size_t p = 0;
            while (p < tok.size()) {
                uint32_t cp = next_utf8_cp(tok, p);
                auto it = cp_to_byte.find(cp);
                if (it != cp_to_byte.end()) {
                    raw.push_back(static_cast<char>(it->second));
                } else {
                    raw += cp_to_utf8(cp);
                }
            }
            id_to_raw_bytes_[i] = std::move(raw);
        }
    }

    std::sort(special_tokens_.begin(), special_tokens_.end(),
              [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

    merge_ranks_.clear();
    merge_ranks_.reserve(data.merges.size() * 2);
    for (uint32_t rank = 0; rank < static_cast<uint32_t>(data.merges.size()); ++rank) {
        const std::string& m = data.merges[rank];
        size_t sp = m.find(' ');
        if (sp == std::string::npos) continue;
        auto it1 = token_to_id_.find(m.substr(0, sp));
        auto it2 = token_to_id_.find(m.substr(sp + 1));
        if (it1 != token_to_id_.end() && it2 != token_to_id_.end()) {
            uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(it1->second)) << 32) |
                           static_cast<uint32_t>(it2->second);
            merge_ranks_[key] = rank;
        }
    }
    return true;
}

void Qwen4Tokenizer::bpe_encode_piece(const std::string& piece, std::vector<int32_t>& out) const {
    if (piece.empty()) return;

    std::string encoded;
    encoded.reserve(piece.size() * 2);
    for (unsigned char b : piece) encoded += byte_to_utf8_[b];

    auto direct = token_to_id_.find(encoded);
    if (direct != token_to_id_.end()) {
        out.push_back(direct->second);
        return;
    }

    struct Sym {
        int prev;
        int next;
        int32_t id;
        bool alive;
    };
    std::vector<Sym> syms;
    syms.reserve(piece.size());
    for (size_t i = 0; i < piece.size(); ++i) {
        const std::string& bstr = byte_to_utf8_[static_cast<unsigned char>(piece[i])];
        auto it = token_to_id_.find(bstr);
        int32_t id = (it != token_to_id_.end()) ? it->second : 0;
        syms.push_back({static_cast<int>(i) - 1,
                        (i + 1 < piece.size()) ? static_cast<int>(i) + 1 : -1,
                        id, true});
    }

    struct Cand {
        uint32_t rank;
        int left;
        int right;
        bool operator>(const Cand& o) const {
            if (rank != o.rank) return rank > o.rank;
            return left > o.left;
        }
    };
    std::priority_queue<Cand, std::vector<Cand>, std::greater<Cand>> pq;

    auto try_push = [&](int l, int r) {
        if (l < 0 || r < 0) return;
        uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(syms[l].id)) << 32) |
                       static_cast<uint32_t>(syms[r].id);
        auto it = merge_ranks_.find(key);
        if (it != merge_ranks_.end()) {
            pq.push({it->second, l, r});
        }
    };

    for (int i = 0; i + 1 < static_cast<int>(syms.size()); ++i) try_push(i, i + 1);

    while (!pq.empty()) {
        Cand c = pq.top();
        pq.pop();
        if (!syms[c.left].alive || !syms[c.right].alive || syms[c.left].next != c.right) continue;
        std::string merged = id_to_token_[syms[c.left].id] + id_to_token_[syms[c.right].id];
        auto it = token_to_id_.find(merged);
        if (it == token_to_id_.end()) continue;
        syms[c.left].id = it->second;
        syms[c.right].alive = false;
        int rn = syms[c.right].next;
        syms[c.left].next = rn;
        if (rn >= 0) syms[rn].prev = c.left;
        try_push(syms[c.left].prev, c.left);
        try_push(c.left, syms[c.left].next);
    }

    for (int i = 0; i >= 0; i = syms[i].next) {
        if (syms[i].alive) out.push_back(syms[i].id);
    }
}

void Qwen4Tokenizer::encode_chunk(const std::string& chunk, std::vector<int32_t>& out) const {
    if (chunk.empty()) return;
    std::vector<uint32_t> cps;
    std::vector<size_t> offsets;
    cps.reserve(chunk.size());
    offsets.reserve(chunk.size() + 1);
    size_t p = 0;
    while (p < chunk.size()) {
        offsets.push_back(p);
        cps.push_back(next_utf8_cp(chunk, p));
    }
    offsets.push_back(chunk.size());

    const size_t n = cps.size();
    size_t i = 0;
    while (i < n) {
        size_t start = i;
        size_t clen = match_contraction(cps, i);
        if (clen > 0) {
            i += clen;
        } else if (is_unicode_letter_or_mark(cps[i])) {
            ++i;
            while (i < n && is_unicode_letter_or_mark(cps[i])) ++i;
        } else if (cps[i] != '\r' && cps[i] != '\n' && !is_unicode_digit(cps[i]) &&
                   i + 1 < n && is_unicode_letter_or_mark(cps[i + 1])) {
            i += 2;
            while (i < n && is_unicode_letter_or_mark(cps[i])) ++i;
        } else if (is_unicode_digit(cps[i])) {
            ++i;
        } else if ((cps[i] == ' ' && i + 1 < n && !is_unicode_space(cps[i + 1]) &&
                    !is_unicode_letter_or_mark(cps[i + 1]) && !is_unicode_digit(cps[i + 1])) ||
                   (!is_unicode_space(cps[i]) && !is_unicode_letter_or_mark(cps[i]) && !is_unicode_digit(cps[i]))) {
            if (cps[i] == ' ') ++i;
            while (i < n && !is_unicode_space(cps[i]) && !is_unicode_letter_or_mark(cps[i]) && !is_unicode_digit(cps[i])) ++i;
            while (i < n && (cps[i] == '\r' || cps[i] == '\n')) ++i;
        } else if (is_unicode_space(cps[i])) {
            size_t j = i;
            size_t last_nl = std::string::npos;
            while (j < n && is_unicode_space(cps[j])) {
                if (cps[j] == '\r' || cps[j] == '\n') last_nl = j;
                ++j;
            }
            if (last_nl != std::string::npos) {
                i = last_nl + 1;
            } else if (j < n && j - i > 1) {
                i = j - 1;
            } else {
                i = j;
            }
        } else {
            ++i;
        }
        bpe_encode_piece(chunk.substr(offsets[start], offsets[i] - offsets[start]), out);
    }
}

std::vector<int32_t> Qwen4Tokenizer::encode(const std::string& text, bool allow_special) const {
    std::vector<int32_t> out;
    if (!allow_special) {
        encode_chunk(text, out);
        return out;
    }

    size_t pos = 0;
    while (pos < text.size()) {
        size_t best_pos = std::string::npos;
        size_t best_len = 0;
        int32_t best_id = -1;
        for (const auto& sp : special_tokens_) {
            size_t found = text.find(sp.first, pos);
            if (found != std::string::npos &&
                (found < best_pos || (found == best_pos && sp.first.size() > best_len))) {
                best_pos = found;
                best_len = sp.first.size();
                best_id = sp.second;
                if (best_pos == pos) break;
            }
        }
        if (best_pos == std::string::npos) {
            encode_chunk(text.substr(pos), out);
            break;
        }
        if (best_pos > pos) {
            encode_chunk(text.substr(pos, best_pos - pos), out);
        }
        out.push_back(best_id);
        pos = best_pos + best_len;
    }
    return out;
}

std::string Qwen4Tokenizer::decode_token(int32_t id) const {
    if (id < 0 || static_cast<size_t>(id) >= id_to_raw_bytes_.size()) return "";
    return id_to_raw_bytes_[id];
}

std::string Qwen4Tokenizer::decode(const std::vector<int32_t>& ids) const {
    std::string out;
    for (int32_t id : ids) out += decode_token(id);
    return out;
}

std::string Qwen4Tokenizer::format_chat(const std::string& user_msg,
                                        const std::string& system_msg,
                                        bool enable_thinking) const {
    std::string s;
    if (!system_msg.empty()) {
        s += "<|im_start|>system\n" + system_msg + "<|im_end|>\n";
    }
    s += "<|im_start|>user\n" + user_msg + "<|im_end|>\n";
    s += "<|im_start|>assistant\n<think>";
    if (!enable_thinking) s += "</think>";
    return s;
}

std::string Qwen4Tokenizer::format_messages(const std::vector<ChatMessage>& messages,
                                            bool enable_thinking) const {
    std::string s;
    for (size_t i = 0; i < messages.size(); ++i) {
        std::string role = messages[i].role;
        if (role == "developer") role = "system";
        if (role.empty()) role = "user";
        bool is_last_assistant = (i + 1 == messages.size() && role == "assistant");
        if (is_last_assistant) {
            s += "<|im_start|>assistant\n" + messages[i].content;
            return s;
        }
        s += "<|im_start|>" + role + "\n" + messages[i].content + "<|im_end|>\n";
    }
    s += "<|im_start|>assistant\n<think>";
    if (!enable_thinking) s += "</think>";
    return s;
}
