// Live transcription, the same protocol as whisper-tiny and moonshine-tiny --stream:
//   stdin   16 kHz mono float32 PCM; the value 1e30 ends the current phrase and starts a new session
//   stdout  COMMIT  [t0-t1]: <text>   words two passes in a row agree on, append
//           PARTIAL [t0-t1]: <text>   the rest of the open phrase, replace
//           FINAL   [t0-t1]: <text>   the phrase ended: what was not committed, append
//           STREAM_RESET_ACK          everything from before the reset has been printed
//   stderr  STREAM: ready, STREAM_TIMING win= proc= rtf= ntok=
// Text is only split between words, because the app joins the pieces with a space.
#pragma once
#include "model.h"

#include <atomic>
#include <chrono>
#include <deque>
#include <mutex>
#include <thread>

struct StreamOpts { float vad = 0.01f; int step_ms = 1500, hangover_ms = 800; };

static int run_stream(TinyAsr& m, int lang, const StreamOpts& o) {
    const int SR = 16000, FRAME = SR * 30 / 1000;
    const int hang = std::max(1, o.hangover_ms / 30), soft_hang = 420 / 30, trigger = 3;
    const size_t step = (size_t)SR * o.step_ms / 1000, min_len = SR * 3 / 10, preroll = SR / 4;
    const size_t soft_len = 8 * SR, force_len = 12 * SR;   // past 8 s a short pause ends the phrase, at 12 s it is cut
    struct Phrase { std::vector<float> pcm; double t0; bool reset; };

    std::mutex mtx;                 // guards cur, cur_voiced, cur_t0, done
    std::vector<float> cur;         // the open phrase
    size_t cur_voiced = 0;          // its length up to the last frame with speech
    double cur_t0 = 0;
    std::deque<Phrase> done;
    std::atomic<bool> eof{false};

    std::thread reader([&] {
        std::vector<float> rd(4096), fb, pre;
        bool speech = false;
        int voiced_run = 0, quiet_run = 0;
        size_t pos = 0;
        auto frames = [&] {
            size_t off = 0;
            for (; fb.size() - off >= (size_t)FRAME; off += FRAME) {
                const float* f = &fb[off];
                double e = 0;
                for (int i = 0; i < FRAME; i++) e += (double)f[i] * f[i];
                const bool voiced = sqrt(e / FRAME) >= o.vad;
                voiced_run = voiced ? voiced_run + 1 : 0;
                quiet_run = voiced ? 0 : quiet_run + 1;
                pos += FRAME;
                std::lock_guard<std::mutex> lk(mtx);
                if (!speech) {   // the start of a word is quieter than the threshold: keep a quarter second before it
                    pre.insert(pre.end(), f, f + FRAME);
                    if (pre.size() > preroll) pre.erase(pre.begin(), pre.end() - preroll);
                    if (voiced_run < trigger) continue;
                    speech = true;
                    cur_t0 = (double)(pos - pre.size()) / SR;
                    cur.swap(pre);
                    pre.clear();
                } else {
                    cur.insert(cur.end(), f, f + FRAME);
                }
                if (voiced) cur_voiced = cur.size();
                if (quiet_run >= hang || (cur.size() >= soft_len && quiet_run >= soft_hang)) {
                    if (cur.size() >= min_len) done.push_back({std::move(cur), cur_t0, false});
                    cur.clear();
                    cur_voiced = 0;
                    speech = false;
                    voiced_run = quiet_run = 0;
                } else if (cur.size() >= force_len) {   // no pause at all: cut at the quietest moment of the last 3 s
                    size_t cut = cur.size();
                    double low = 1e30;
                    for (size_t p = cur.size() - 3 * SR; p + FRAME <= cur.size(); p += FRAME / 2) {
                        double s = 0;
                        for (int i = 0; i < FRAME; i++) s += (double)cur[p + i] * cur[p + i];
                        if (s < low) { low = s; cut = p + FRAME / 2; }
                    }
                    std::vector<float> rest(cur.begin() + cut, cur.end());
                    cur.resize(cut);
                    done.push_back({std::move(cur), cur_t0, false});
                    cur = std::move(rest);
                    cur_t0 += (double)cut / SR;
                    cur_voiced = cur.size();
                }
            }
            fb.erase(fb.begin(), fb.begin() + off);
        };
        size_t got;
        while ((got = fread(rd.data(), 4, rd.size(), stdin)) > 0) {
            for (size_t k = 0; k < got; k++) {
                if (rd[k] != 1.0e30f) { fb.push_back(rd[k]); continue; }
                frames();
                std::lock_guard<std::mutex> lk(mtx);
                if (cur.size() >= min_len) done.push_back({std::move(cur), cur_t0, false});
                done.push_back({{}, 0, true});
                cur.clear();
                fb.clear();
                pre.clear();
                cur_voiced = 0;
                speech = false;
                voiced_run = quiet_run = 0;
            }
            frames();
        }
        std::lock_guard<std::mutex> lk(mtx);
        if (cur.size() >= min_len) done.push_back({std::move(cur), cur_t0, false});
        cur.clear();
        cur_voiced = 0;
        eof = true;
    });

    fprintf(stderr, "STREAM: ready (vad_threshold=%.4f step=%dms hangover=%dms)\n", o.vad, o.step_ms, o.hangover_ms);
    auto decode = [&](const std::vector<float>& pcm) {
        const double t = now_ms(), win = (double)pcm.size() / SR;
        std::vector<int> y = m.transcribe(pcm.data(), (int)pcm.size(), lang);
        const double s = (now_ms() - t) / 1e3;
        fprintf(stderr, "STREAM_TIMING win=%.2f proc=%.2f rtf=%.2f ntok=%zu\n", win, s, s / win, y.size());
        return y;
    };
    auto print = [&](const char* tag, double t0, double t1, const std::vector<int>& y) {
        printf("%s [%.2f-%.2f]: %s\n", tag, t0, t1, m.text(y).c_str());
        fflush(stdout);
    };
    auto word_at = [&](const std::vector<int>& y, int words) {   // index of the token after the first `words` words
        size_t i = 0;
        for (int n = 0; i < y.size(); i++) if ((i == 0 || m.starts_word(y[i])) && n++ == words) break;
        return i;
    };
    std::vector<int> prev;     // the last pass over the open phrase
    int committed = 0;         // words of it already printed as COMMIT
    double phrase = -1;        // its cur_t0
    size_t seen = 0;           // its length at the last pass
    auto next_phrase = [&] { prev.clear(); committed = 0; phrase = -1; seen = 0; };
    for (;;) {
        Phrase p;
        bool have = false;
        {
            std::lock_guard<std::mutex> lk(mtx);
            if (!done.empty()) { p = std::move(done.front()); done.pop_front(); have = true; }
        }
        if (have) {
            if (p.reset) {
                printf("STREAM_RESET_ACK\n");
                fflush(stdout);
            } else {
                const std::vector<int> y = decode(p.pcm);
                print("FINAL", p.t0, p.t0 + (double)p.pcm.size() / SR, {y.begin() + word_at(y, p.t0 == phrase ? committed : 0), y.end()});
            }
            next_phrase();
            continue;
        }
        std::vector<float> snap;
        double t0 = 0;
        {
            std::lock_guard<std::mutex> lk(mtx);
            if (eof && done.empty()) break;
            if (phrase >= 0 && cur_t0 != phrase) next_phrase();   // that phrase was too short to be kept
            if (cur_voiced >= min_len && cur_voiced >= seen + step) {
                snap.assign(cur.begin(), cur.begin() + cur_voiced);
                t0 = cur_t0;
            }
        }
        if (snap.empty()) { std::this_thread::sleep_for(std::chrono::milliseconds(15)); continue; }
        phrase = t0;
        seen = snap.size();
        const double t1 = t0 + (double)snap.size() / SR;
        const std::vector<int> y = decode(snap);
        size_t agree = 0;
        while (agree < prev.size() && agree < y.size() && prev[agree] == y[agree]) agree++;
        while (agree > 0 && !(agree < y.size() && m.starts_word(y[agree]))) agree--;   // the last word may still grow
        const size_t from = word_at(y, committed);
        if (agree > from) {
            print("COMMIT", t0, t1, {y.begin() + from, y.begin() + agree});
            for (size_t i = from; i < agree; i++) committed += i == 0 || m.starts_word(y[i]);
        }
        print("PARTIAL", t0, t1, {y.begin() + std::max(from, agree), y.end()});
        prev = y;
    }
    reader.join();
    fprintf(stderr, "STREAM: end (stdin EOF)\n");
    return 0;
}
