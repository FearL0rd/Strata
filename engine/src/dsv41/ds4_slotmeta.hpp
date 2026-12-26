// The kept-conversation (slot) bookkeeping that needs no GPU: a slot's .meta file (identity, size, tokens, checkpoint
// positions) and the choice of which kept conversation a prompt continues, and from where.  The engine's serve loop
// (ds4_main.cpp) uses these; tests/dsv41/slot_test.cpp checks them alone.
//
// Slot .meta layout (little endian), "DS4META2":
//   u64 magic, u64 identity length, identity bytes, u64 .bin bytes, u64 token count, i32 tokens[],
//   u64 checkpoint count (0..19), i64 checkpoints[], u64 magic
//   and, when the conversation holds pictures, u64 count then that many PicNote (start, hash, span).
// A file with nothing after the closing magic is a conversation with no pictures. The magic at both ends and the
// .bin size make a half-written or foreign file refused, never read.
#pragma once

#include "ds4_marks.hpp"   // kMarksMax

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace strata::ds4::slotmeta {

constexpr uint64_t kMagic = 0x324154454d345344ull;   // "DS4META2"

// One picture the conversation holds: where its span starts, the hash of its pixels, how many tokens the span is.
// The pixels themselves stay with the request that sends them again.
struct PicNote {
    int64_t start = 0;
    uint64_t hash = 0;
    int64_t len = 0;
};

// Written under a temporary name and renamed over `path` (an interrupted write leaves no half file).
inline bool write(const std::string& path, const std::string& identity, const std::vector<int32_t>& toks,
                  uint64_t bytes, const std::vector<int64_t>& cks, const std::vector<PicNote>& pics = {}) {
    const std::string tmp = path + ".tmp";
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        const uint64_t il = identity.size(), nt = toks.size(), nc = cks.size();
        f.write((const char*) &kMagic, 8);
        f.write((const char*) &il, 8);
        f.write(identity.data(), (std::streamsize) il);
        f.write((const char*) &bytes, 8);
        f.write((const char*) &nt, 8);
        f.write((const char*) toks.data(), (std::streamsize) (nt * sizeof(int32_t)));
        f.write((const char*) &nc, 8);
        f.write((const char*) cks.data(), (std::streamsize) (nc * sizeof(int64_t)));
        f.write((const char*) &kMagic, 8);
        if (!pics.empty()) {
            const uint64_t np = pics.size();
            f.write((const char*) &np, 8);
            f.write((const char*) pics.data(), (std::streamsize) (np * sizeof(PicNote)));
        }
        f.flush();
        if (!f) return false;
    }
    std::error_code ec;
    std::filesystem::rename(tmp, path, ec);
    return !ec;
}

// false: foreign (another identity), damaged, cut short, or not plausible (no tokens, more than max_ctx, a checkpoint
// outside the tokens).
inline bool read(const std::string& path, const std::string& identity, int64_t max_ctx, std::vector<int32_t>& toks,
                 uint64_t& bytes, std::vector<int64_t>& cks, std::vector<PicNote>* pics = nullptr) {
    std::ifstream f(path, std::ios::binary);
    uint64_t m0 = 0, il = 0, nt = 0, nc = 0, m1 = 0;
    if (!f.read((char*) &m0, 8) || m0 != kMagic || !f.read((char*) &il, 8) || il != identity.size()) return false;
    std::string id(il, '\0');
    if (!f.read(id.data(), (std::streamsize) il) || id != identity) return false;
    if (!f.read((char*) &bytes, 8) || !f.read((char*) &nt, 8) || nt == 0 || nt > (uint64_t) max_ctx) return false;
    toks.resize(nt);
    if (!f.read((char*) toks.data(), (std::streamsize) (nt * sizeof(int32_t))) || !f.read((char*) &nc, 8) || nc > 3 + (uint64_t) kMarksMax)
        return false;
    cks.resize(nc);
    if (!f.read((char*) cks.data(), (std::streamsize) (nc * sizeof(int64_t))) || !f.read((char*) &m1, 8) || m1 != kMagic)
        return false;
    for (int64_t c : cks)
        if (c <= 0 || (uint64_t) c > nt) return false;
    if (pics != nullptr) pics->clear();
    uint64_t np = 0;
    if (!f.read((char*) &np, 8)) return true;   // (nothing after the magic: no pictures)
    if (np == 0 || np > 4096) return false;
    std::vector<PicNote> got(np);
    if (!f.read((char*) got.data(), (std::streamsize) (np * sizeof(PicNote)))) return false;
    for (const PicNote& p : got)
        if (p.start < 0 || p.len <= 0 || (uint64_t) (p.start + p.len) > nt) return false;
    if (pics != nullptr) *pics = std::move(got);
    return true;
}

// Shorten a token match `len` so it stops before a picture the prompt and the kept conversation disagree on, and
// before a picture the match would cut in half. The shortened match is the latest checkpoint at or before that cut
// (0: none covers it). A match that no picture disturbs is unchanged.
// `prompt_n` is the prompt's length (0: unknown). The match already leaves the prompt's last token unread, so a
// picture both sides agree on that sits fully inside the prompt is not cut for that last token.
inline size_t clip_pics(size_t len, const std::vector<PicNote>& kept, const std::vector<PicNote>& prompt,
                        const std::vector<int64_t>& cks, size_t prompt_n = 0) {
    size_t cut = len;
    const auto earlier = [&](int64_t start) {
        if (start >= 0 && (size_t) start < cut) cut = (size_t) start;
    };
    for (const PicNote& q : prompt) {
        if ((size_t) q.start >= len) continue;
        bool ok = false;
        for (const PicNote& x : kept)
            if (x.start == q.start && x.hash == q.hash && x.len > 0) ok = true;
        if (!ok) earlier(q.start);
    }
    for (const PicNote& x : kept) {
        if (x.len <= 0 || (size_t) x.start >= len) continue;
        bool ok = false;
        for (const PicNote& q : prompt)
            if (q.start == x.start && q.hash == x.hash) ok = true;
        const size_t end = (size_t) x.start + (size_t) x.len;
        const bool past_prompt = prompt_n > 0 && end > prompt_n;
        const bool split = end > len && (prompt_n == 0 || past_prompt);
        if (!ok || split) earlier(x.start);
    }
    if (cut == len) return len;
    size_t at = 0;
    for (int64_t k : cks)
        if (k > 0 && (size_t) k <= cut && (size_t) k > at) at = (size_t) k;
    return at;
}

// The kept conversation `prompt` continues the furthest, and where: *len is the number of the slot's tokens that are
// the prompt's (0: none).  A conversation the prompt continues whole comes back whole (len == its size); one the prompt
// leaves part way - a retried prompt, a history re-rendered without the earlier reasoning - comes back at its latest
// checkpoint the prompt still agrees with.  Only a match longer than `floor` (what the model itself can go back to)
// counts.  The last prompt token is never covered (a prompt always reads its last token).  Ties keep the earlier slot.
struct Cand {
    const std::vector<int32_t>* tokens;
    const std::vector<int64_t>* cks;
    const std::vector<PicNote>* pics = nullptr;   // (the pictures that conversation holds; none: text)
};
inline size_t pick(const std::vector<Cand>& slots, const std::vector<int>& prompt, size_t floor, size_t* len,
                   const std::vector<PicNote>* prompt_pics = nullptr) {
    *len = 0;
    if (prompt.size() < 2) return SIZE_MAX;
    size_t best = SIZE_MAX;
    const std::vector<PicNote> none;
    for (size_t i = 0; i < slots.size(); ++i) {
        const std::vector<int32_t>& t = *slots[i].tokens;
        const size_t lim = std::min(t.size(), prompt.size() - 1);
        size_t c = 0;
        while (c < lim && t[c] == prompt[c]) ++c;
        size_t u = c == t.size() ? c : 0;
        if (u == 0)
            for (int64_t k : *slots[i].cks)
                if ((size_t) k <= c && (size_t) k > u) u = (size_t) k;
        if (prompt_pics != nullptr)
            u = clip_pics(u, slots[i].pics != nullptr ? *slots[i].pics : none, *prompt_pics, *slots[i].cks,
                          prompt.size());
        if (u > *len && u > floor) {
            best = i;
            *len = u;
        }
    }
    return best;
}

}  // namespace strata::ds4::slotmeta
