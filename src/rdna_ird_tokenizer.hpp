#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef _WIN32
  #ifndef NOMINMAX
    #define NOMINMAX
  #endif
  #ifndef WIN32_LEAN_AND_MEAN
    #define WIN32_LEAN_AND_MEAN
  #endif
  #include <windows.h>
  #include <winnls.h>
#endif

// ============================================================================
// Irodori-TTS Text Normalization + Exact SentencePiece Unigram Viterbi Tokenizer
// Reads the binary UKOT table embedded inside .rird (zero external files!)
// ============================================================================

namespace ird_tok {

inline size_t decode_utf8_one(std::string_view s, size_t i, uint32_t& cp) {
    size_t n = s.size();
    unsigned char b0 = (unsigned char)s[i];
    if (b0 < 0x80u) { cp = b0; return 1; }
    if (b0 >= 0xC2u && b0 <= 0xDFu && i + 1 < n) {
        unsigned char b1 = (unsigned char)s[i + 1];
        if ((b1 & 0xC0u) == 0x80u) {
            cp = ((uint32_t)(b0 & 0x1Fu) << 6) | (uint32_t)(b1 & 0x3Fu);
            return 2;
        }
    } else if (b0 >= 0xE0u && b0 <= 0xEFu && i + 2 < n) {
        unsigned char b1 = (unsigned char)s[i + 1], b2 = (unsigned char)s[i + 2];
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u &&
            !(b0 == 0xE0u && b1 < 0xA0u) && !(b0 == 0xEDu && b1 >= 0xA0u)) {
            cp = ((uint32_t)(b0 & 0x0Fu) << 12) | ((uint32_t)(b1 & 0x3Fu) << 6) | (uint32_t)(b2 & 0x3Fu);
            return 3;
        }
    } else if (b0 >= 0xF0u && b0 <= 0xF4u && i + 3 < n) {
        unsigned char b1 = (unsigned char)s[i + 1], b2 = (unsigned char)s[i + 2], b3 = (unsigned char)s[i + 3];
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u &&
            !(b0 == 0xF0u && b1 < 0x90u) && !(b0 == 0xF4u && b1 > 0x8Fu)) {
            cp = ((uint32_t)(b0 & 0x07u) << 18) | ((uint32_t)(b1 & 0x3Fu) << 12) |
                 ((uint32_t)(b2 & 0x3Fu) << 6) | (uint32_t)(b3 & 0x3Fu);
            return 4;
        }
    }
    cp = 0xFFFDu;
    return 1;
}

inline std::vector<uint32_t> utf8_to_codepoints(std::string_view s) {
    std::vector<uint32_t> out;
    out.reserve(s.size());
    size_t i = 0, n = s.size();
    while (i < n) {
        uint32_t cp = 0;
        i += decode_utf8_one(s, i, cp);
        out.push_back(cp);
    }
    return out;
}

inline void append_codepoint_utf8(std::string& out, uint32_t cp) {
    if (cp > 0x10FFFFu || (cp >= 0xD800u && cp <= 0xDFFFu)) cp = 0xFFFDu;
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

inline std::string codepoints_to_utf8(const std::vector<uint32_t>& cps) {
    std::string out;
    out.reserve(cps.size() * 2);
    for (uint32_t cp : cps) append_codepoint_utf8(out, cp);
    return out;
}

inline void replace_all(std::string& s, std::string_view from, std::string_view to) {
    if (from.empty()) return;
    size_t pos = 0;
    while ((pos = s.find(from, pos)) != std::string::npos) {
        s.replace(pos, from.size(), to);
        pos += to.size();
    }
}

inline std::string unicode_nfkc(const std::string& utf8) {
    if (utf8.empty()) return utf8;
#ifdef _WIN32
    int wlen = MultiByteToWideChar(CP_UTF8, 0, utf8.data(), (int)utf8.size(), nullptr, 0);
    if (wlen <= 0) return utf8;
    std::wstring ws((size_t)wlen, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, utf8.data(), (int)utf8.size(), ws.data(), wlen);

    int cap = NormalizeString(NormalizationKC, ws.data(), wlen, nullptr, 0);
    if (cap <= 0) return utf8;
    std::wstring norm((size_t)cap + 4, L'\0');
    int out_wlen = NormalizeString(NormalizationKC, ws.data(), wlen, norm.data(), (int)norm.size());
    if (out_wlen <= 0 && GetLastError() == ERROR_INSUFFICIENT_BUFFER) {
        size_t retry_cap = (out_wlen < 0) ? (size_t)(-out_wlen) + 16 : (norm.size() * 2 + 16);
        if (retry_cap <= (size_t)(16 * 1024 * 1024)) {
            norm.resize(retry_cap, L'\0');
            out_wlen = NormalizeString(NormalizationKC, ws.data(), wlen, norm.data(), (int)norm.size());
        }
    }
    if (out_wlen <= 0) return utf8;

    int ulen = WideCharToMultiByte(CP_UTF8, 0, norm.data(), out_wlen, nullptr, 0, nullptr, nullptr);
    if (ulen <= 0) return utf8;
    std::string out((size_t)ulen, '\0');
    WideCharToMultiByte(CP_UTF8, 0, norm.data(), out_wlen, out.data(), ulen, nullptr, nullptr);
    return out;
#else
    return utf8;
#endif
}

// Match complete [description] or <tag> exactly like ANNOTATION_TAG_PATTERN = r"\[[^\[\]]*\]|<[^<>]*>"
inline std::vector<std::pair<size_t, size_t>> find_annotation_tags(std::string_view text) {
    std::vector<std::pair<size_t, size_t>> spans;
    size_t i = 0, n = text.size();
    while (i < n) {
        if (text[i] == '[') {
            size_t j = i + 1;
            while (j < n && text[j] != '[' && text[j] != ']') ++j;
            if (j < n && text[j] == ']') {
                spans.emplace_back(i, j + 1);
                i = j + 1;
                continue;
            }
        } else if (text[i] == '<') {
            size_t j = i + 1;
            while (j < n && text[j] != '<' && text[j] != '>') ++j;
            if (j < n && text[j] == '>') {
                spans.emplace_back(i, j + 1);
                i = j + 1;
                continue;
            }
        }
        ++i;
    }
    return spans;
}

inline std::string strip_annotation_tags(std::string_view text) {
    auto spans = find_annotation_tags(text);
    if (spans.empty()) return std::string(text);
    std::string out;
    out.reserve(text.size());
    size_t cur = 0;
    for (auto [s, e] : spans) {
        if (s > cur) out.append(text.substr(cur, s - cur));
        cur = e;
    }
    if (cur < text.size()) out.append(text.substr(cur));
    return out;
}

inline bool tag_dropout_text(std::string_view text, std::string& out_stripped) {
    out_stripped = strip_annotation_tags(text);
    if (out_stripped == text) return false;
    for (unsigned char c : out_stripped) {
        if (c > 0x20) return true;
    }
    return false;
}

inline std::string strip_outer_brackets(const std::string& utf8) {
    auto cps = utf8_to_codepoints(utf8);
    auto match_close = [](uint32_t open) -> uint32_t {
        switch (open) {
            case 0x300C: return 0x300D; // 「」
            case 0x300E: return 0x300F; // 『』
            case 0xFF08: return 0xFF09; // （）
            case 0x3010: return 0x3011; // 【】
            case '(':    return ')';
            default:     return 0;
        }
    };
    while (cps.size() >= 2) {
        uint32_t open = cps.front();
        uint32_t close = match_close(open);
        if (close == 0 || cps.back() != close) break;
        int depth = 0;
        bool encloses_all = true;
        for (size_t i = 0; i < cps.size(); ++i) {
            if (cps[i] == open) ++depth;
            else if (cps[i] == close) --depth;
            if (depth == 0 && i + 1 < cps.size()) {
                encloses_all = false;
                break;
            }
        }
        if (encloses_all && depth == 0) {
            cps.erase(cps.begin());
            cps.pop_back();
            continue;
        }
        break;
    }
    return codepoints_to_utf8(cps);
}

// Exact port of irodori_tts/text_normalization.py::normalize_text
inline std::string normalize_text(const std::string& input, bool preserve_tags = true) {
    std::string text = input;
    std::vector<std::string> tags;
    std::string marker;
    if (preserve_tags) {
        uint32_t marker_cp = 0xE000u;
        while (marker_cp <= 0xF8FFu) {
            if (marker_cp == 0xE63Eu) { ++marker_cp; continue; } // U+E63E is stripped during normalization!
            marker.clear();
            append_codepoint_utf8(marker, marker_cp);
            if (text.find(marker) == std::string::npos) break;
            ++marker_cp;
        }
        if (marker_cp > 0xF8FFu) {
            throw std::runtime_error("No available PUA marker codepoint for tag protection");
        }
        auto spans = find_annotation_tags(text);
        if (!spans.empty()) {
            std::string prot;
            prot.reserve(text.size());
            size_t cur = 0;
            for (auto [s, e] : spans) {
                if (s > cur) prot.append(text, cur, s - cur);
                size_t idx = tags.size();
                tags.push_back(text.substr(s, e - s));
                prot.append(marker);
                prot.append(std::to_string(idx));
                prot.append(marker);
                cur = e;
            }
            if (cur < text.size()) prot.append(text, cur, text.size() - cur);
            text.swap(prot);
        }
    }

    // SIMPLE_REPLACE_MAP
    replace_all(text, "\t", " ");
    replace_all(text, "\\[n\\]", "");
    replace_all(text, "[n]", "");
    replace_all(text, "\xE3\x80\x80", " ");       // Full-width space U+3000
    replace_all(text, "\xEF\xBC\x9F", "?");       // ？
    replace_all(text, "\xEF\xBC\x81", "!");       // ！
    replace_all(text, "\xE2\x99\xA5", "\xE2\x99\xA1"); // ♥ -> ♡
    replace_all(text, "\xE2\x97\x8F", "\xE2\x97\x8B"); // ● -> ○
    replace_all(text, "\xE2\x97\xAF", "\xE2\x97\x8B"); // ◯ -> ○
    replace_all(text, "\xE3\x80\x87", "\xE2\x97\x8B"); // 〇 -> ○

    // REGEX_REPLACE_MAP over codepoints
    {
        auto cps = utf8_to_codepoints(text);
        std::vector<uint32_t> out_cps;
        out_cps.reserve(cps.size());
        size_t i = 0;
        while (i < cps.size()) {
            uint32_t cp = cps[i];
            // Remove [▼♀♂《》≪≫\uE63E①②③④⑤⑥] & [\u23af\u23e4\u2500\u2501]
            if (cp == 0x25BC || cp == 0x2640 || cp == 0x2642 || cp == 0x300A || cp == 0x300B ||
                cp == 0x226A || cp == 0x226B || cp == 0xE63E || (cp >= 0x2460 && cp <= 0x2465) ||
                cp == 0x23AF || cp == 0x23E4 || cp == 0x2500 || cp == 0x2501) {
                ++i;
                continue;
            }
            if (cp == 0x02D7 || (cp >= 0x2010 && cp <= 0x2012) || cp == 0x2043 || cp == 0x2212) {
                out_cps.push_back('-');
                ++i;
                continue;
            }
            if (cp == 0x2015 || cp == 0x2E3A || cp == 0x2E3B) {
                out_cps.push_back(0x2014); // —
                ++i;
                continue;
            }
            if (cp == 0xFF5E || cp == 0x301C) {
                out_cps.push_back(0x30FC); // ー
                ++i;
                continue;
            }
            if (cp == 0x2026) { // …{3,} -> ……
                size_t j = i;
                while (j < cps.size() && cps[j] == 0x2026) ++j;
                size_t cnt = (j - i >= 3) ? 2 : (j - i);
                for (size_t k = 0; k < cnt; ++k) out_cps.push_back(0x2026);
                i = j;
                continue;
            }
            out_cps.push_back(cp);
            ++i;
        }
        text = codepoints_to_utf8(out_cps);
    }

    text = strip_outer_brackets(text);
    text = unicode_nfkc(text);
    replace_all(text, "...", "\xE2\x80\xA6");
    replace_all(text, "..", "\xE2\x80\xA6");

    if (preserve_tags && !tags.empty()) {
        // Single-pass linear placeholder restoration
        std::string restored;
        restored.reserve(text.size() + tags.size() * 16);
        size_t pos = 0;
        const size_t mlen = marker.size();
        while (pos < text.size()) {
            size_t m1 = text.find(marker, pos);
            if (m1 == std::string::npos) {
                restored.append(text, pos, text.size() - pos);
                break;
            }
            restored.append(text, pos, m1 - pos);
            size_t num_start = m1 + mlen;
            size_t m2 = text.find(marker, num_start);
            if (m2 != std::string::npos && m2 > num_start) {
                size_t idx = 0;
                bool ok_num = true;
                for (size_t k = num_start; k < m2; ++k) {
                    if (text[k] < '0' || text[k] > '9') { ok_num = false; break; }
                    idx = idx * 10 + (size_t)(text[k] - '0');
                }
                if (ok_num && idx < tags.size()) {
                    restored.append(tags[idx]);
                    pos = m2 + mlen;
                    continue;
                }
            }
            restored.append(marker);
            pos = num_start;
        }
        text.swap(restored);
    }
    return text;
}

class UnigramTokenizer {
public:
    uint32_t vocab_size = 0;
    uint32_t unk_id = 0;
    uint32_t bos_id = 1;
    uint32_t eos_id = 2;
    uint32_t pad_id = 3;

    struct TrieNode {
        // Compact sorted child table: (byte, child_node_idx)
        std::vector<std::pair<uint8_t, int32_t>> children;
        int32_t token_id = -1;
        float score = 0.0f;
    };

    struct AddedEntry {
        std::string text;
        int32_t id;
        bool is_special;
    };

    std::vector<std::string> id_to_piece;
    std::vector<float> id_to_score;
    std::vector<TrieNode> trie;
    std::vector<AddedEntry> added_tokens;
    bool added_first_byte_[256] = {};
    float unk_penalty = -10.0f;

    void load_from_blob(const uint8_t* data, size_t len) {
        if (len < 28) throw std::runtime_error("Tokenizer blob truncated");
        uint32_t hdr[7];
        std::memcpy(hdr, data, 28);
        if (hdr[0] != 0x544F4B55u) throw std::runtime_error("Invalid tokenizer blob magic");
        vocab_size = hdr[1];
        unk_id     = hdr[2];
        bos_id     = hdr[3];
        eos_id     = hdr[4];
        pad_id     = hdr[5];
        if (vocab_size == 0 || (size_t)vocab_size > (len - 28u) / 8u)
            throw std::runtime_error("Invalid tokenizer vocab_size in UKOT blob");
        if (unk_id >= vocab_size || bos_id >= vocab_size || eos_id >= vocab_size || pad_id >= vocab_size)
            throw std::runtime_error("Invalid special token ID in UKOT blob");

        id_to_piece.assign(vocab_size, {});
        id_to_score.assign(vocab_size, 0.0f);
        trie.clear();
        trie.reserve(vocab_size * 2);
        trie.emplace_back(); // root = 0
        added_tokens.clear();
        std::memset(added_first_byte_, 0, sizeof(added_first_byte_));

        float min_score = 0.0f;
        size_t pos = 28;
        for (uint32_t i = 0; i < vocab_size; ++i) {
            if (pos + 8 > len) throw std::runtime_error("Tokenizer blob entry truncated");
            float sc;
            uint16_t blen;
            uint8_t flags, resv;
            std::memcpy(&sc, data + pos, 4);
            std::memcpy(&blen, data + pos + 4, 2);
            flags = data[pos + 6];
            resv  = data[pos + 7];
            (void)resv;
            pos += 8;
            if (!std::isfinite(sc)) throw std::runtime_error("Tokenizer blob contains non-finite piece score");
            if (pos + blen > len) throw std::runtime_error("Tokenizer blob string truncated");
            std::string piece(reinterpret_cast<const char*>(data + pos), blen);
            pos += blen;
            id_to_piece[i] = piece;
            id_to_score[i] = sc;

            if (flags & 1u) {
                added_tokens.push_back({piece, (int32_t)i, (flags & 2u) != 0});
                if (!piece.empty()) added_first_byte_[(unsigned char)piece[0]] = true;
            }
            if (!piece.empty() && !(flags & 1u)) {
                if (sc < min_score) min_score = sc;
                insert_trie(piece, (int32_t)i, sc);
            }
        }
        unk_penalty = min_score - 10.0f;
        // Sort added tokens longest-first so e.g. </whisper> matches cleanly
        std::sort(added_tokens.begin(), added_tokens.end(),
                  [](const AddedEntry& a, const AddedEntry& b) {
                      return a.text.size() > b.text.size();
                  });
    }

    std::vector<int32_t> encode(const std::string& text, bool add_bos = true) const {
        std::vector<int32_t> ids;
        if (add_bos) ids.push_back((int32_t)bos_id);
        if (text.empty()) return ids;

        // 1. Split verbatim around added_tokens (matches HF tokenizers AddedVocabulary)
        size_t i = 0, n = text.size();
        size_t seg_start = 0;
        auto flush_segment = [&](size_t end_pos) {
            if (end_pos <= seg_start) return;
            std::string seg = text.substr(seg_start, end_pos - seg_start);
            // Metaspace(replacement='▁', prepend_scheme='never', split=False)
            std::string meta;
            meta.reserve(seg.size() + 16);
            for (char c : seg) {
                if (c == ' ') meta.append("\xE2\x96\x81");
                else meta.push_back(c);
            }
            encode_unigram_viterbi(meta, ids);
        };

        while (i < n) {
            int matched_idx = -1;
            // O(1) first-byte pre-filter for all added_tokens (not hardcoded to '<')
            if (added_first_byte_[(unsigned char)text[i]]) {
                for (size_t a = 0; a < added_tokens.size(); ++a) {
                    const auto& at = added_tokens[a];
                    if (!at.text.empty() && i + at.text.size() <= n &&
                        std::memcmp(text.data() + i, at.text.data(), at.text.size()) == 0) {
                        matched_idx = (int)a;
                        break;
                    }
                }
            }
            if (matched_idx >= 0) {
                flush_segment(i);
                ids.push_back(added_tokens[matched_idx].id);
                i += added_tokens[matched_idx].text.size();
                seg_start = i;
            } else {
                ++i;
            }
        }
        flush_segment(n);
        return ids;
    }

private:
    void insert_trie(const std::string& s, int32_t id, float score) {
        int32_t cur = 0;
        for (unsigned char b : s) {
            auto& ch = trie[cur].children;
            auto it = std::lower_bound(ch.begin(), ch.end(), b,
                                       [](const auto& p, uint8_t key) { return p.first < key; });
            if (it != ch.end() && it->first == b) {
                cur = it->second;
            } else {
                int32_t nxt = (int32_t)trie.size();
                ch.insert(it, {b, nxt});
                trie.emplace_back();
                cur = nxt;
            }
        }
        trie[cur].token_id = id;
        trie[cur].score = score;
    }

    int32_t find_child(int32_t node, uint8_t b) const {
        const auto& ch = trie[node].children;
        auto it = std::lower_bound(ch.begin(), ch.end(), b,
                                   [](const auto& p, uint8_t key) { return p.first < key; });
        if (it != ch.end() && it->first == b) return it->second;
        return -1;
    }

    static size_t utf8_char_len(const std::string& s, size_t pos) {
        uint32_t cp = 0;
        return decode_utf8_one(s, pos, cp);
    }

    void encode_unigram_viterbi(const std::string& s, std::vector<int32_t>& out) const {
        const size_t n = s.size();
        if (n == 0) return;

        // Forward Viterbi DP over byte positions (only valid UTF-8 boundaries are reachable)
        constexpr double NEG_INF = -1e30;
        std::vector<double> best_score(n + 1, NEG_INF);
        std::vector<int32_t> best_id(n + 1, -1);
        std::vector<size_t> best_prev(n + 1, 0);
        best_score[0] = 0.0;

        size_t i = 0;
        while (i < n) {
            size_t clen = utf8_char_len(s, i);
            if (best_score[i] > NEG_INF * 0.5) {
                bool matched_single_char = false;
                int32_t node = 0;
                for (size_t j = i; j < n; ++j) {
                    node = find_child(node, (uint8_t)s[j]);
                    if (node < 0) break;
                    if (trie[node].token_id >= 0) {
                        size_t next_pos = j + 1;
                        if (next_pos == i + clen) matched_single_char = true;
                        double cand = best_score[i] + (double)trie[node].score;
                        if (cand > best_score[next_pos]) {
                            best_score[next_pos] = cand;
                            best_id[next_pos] = trie[node].token_id;
                            best_prev[next_pos] = i;
                        }
                    }
                }
                if (!matched_single_char) {
                    size_t next_pos = i + clen;
                    double cand = best_score[i] + (double)unk_penalty;
                    if (cand > best_score[next_pos]) {
                        best_score[next_pos] = cand;
                        best_id[next_pos] = (int32_t)unk_id;
                        best_prev[next_pos] = i;
                    }
                }
            }
            i += clen;
        }

        // Backtrack & fuse consecutive <unk> (HF tokenizers fuse_unk=True default for Unigram)
        std::vector<int32_t> rev;
        size_t cur = n;
        while (cur > 0) {
            int32_t tid = best_id[cur];
            size_t prev = best_prev[cur];
            if (tid < 0 || prev >= cur) break;
            rev.push_back(tid);
            cur = prev;
        }
        bool prev_unk = false;
        for (auto it = rev.rbegin(); it != rev.rend(); ++it) {
            if (*it == (int32_t)unk_id) {
                if (!prev_unk) out.push_back(*it);
                prev_unk = true;
            } else {
                out.push_back(*it);
                prev_unk = false;
            }
        }
    }
};

} // namespace ird_tok
