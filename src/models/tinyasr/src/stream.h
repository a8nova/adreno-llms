// Live transcription, the same protocol as whisper-tiny and moonshine-tiny --stream:
//   stdin   16 kHz mono float32 PCM; the value 1e30 ends the current phrase and starts a new session
//   stdout  PARTIAL [t0-t1]: <text>   the open phrase so far, replace
//           FINAL   [t0-t1]: <text>   the phrase ended: its text, append
//           STREAM_RESET_ACK          everything from before the reset has been printed
//   stderr  STREAM: ready, STREAM_TIMING win= proc= rtf= ntok= pass= heard= (seconds: sound covered, work, sound come in by now)
// While someone speaks, the model takes in one chunk of sound at a time (model.h live_chunk). When the phrase ends, one
// pass over all of it makes the better final text. The open phrase is never committed in part (COMMIT in the other
// models), so the final text can correct every word of it and there are no joins inside a phrase.
#pragma once
#include "model.h"

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <deque>
#include <mutex>
#include <thread>
#include <unistd.h>

struct StreamOpts { float vad = 0.01f; int hangover_ms = 800; };

static int run_stream(TinyAsr& m, int lang, const StreamOpts& o) {
    const int SR = 16000, FRAME = SR * 30 / 1000;
    const int hang = std::max(1, o.hangover_ms / 30), soft_hang = 420 / 30, trigger = 3;
    const size_t min_len = SR * 3 / 10, preroll = SR / 4;
    const size_t soft_len = 8 * SR, force_len = 12 * SR;   // past 8 s a short pause ends the phrase, at 12 s it is cut
    struct Phrase { std::vector<float> pcm; double t0; bool reset; };

    std::mutex mtx;                 // guards cur, cur_voiced, cur_t0, done
    std::vector<float> cur;         // the open phrase
    size_t cur_voiced = 0;          // its length up to the last frame with speech
    double cur_t0 = 0;
    std::deque<Phrase> done;
    std::atomic<bool> eof{false};
    std::atomic<size_t> heard{0};   // samples read so far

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
        size_t part = 0;   // bytes of a sample that has not come in whole
        for (;;) {   // read(), not fread(): it hands over what is there instead of waiting for a full buffer
            const ssize_t n = read(0, (char*)rd.data() + part, rd.size() * 4 - part);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) break;
            const size_t got = (part + n) / 4;
            heard += got;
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
            part = (part + n) % 4;
            if (part) memmove(rd.data(), rd.data() + got, part);
        }
        std::lock_guard<std::mutex> lk(mtx);
        if (cur.size() >= min_len) done.push_back({std::move(cur), cur_t0, false});
        cur.clear();
        cur_voiced = 0;
        eof = true;
    });

    fprintf(stderr, "STREAM: ready (vad_threshold=%.4f step=%dms hangover=%dms)\n", o.vad, m.chunk * 20, o.hangover_ms);
    auto timing = [&](size_t samples, double since, size_t tokens, const char* pass) {
        const double win = (double)samples / SR, s = (now_ms() - since) / 1e3;
        fprintf(stderr, "STREAM_TIMING win=%.2f proc=%.3f rtf=%.2f ntok=%zu pass=%s heard=%.2f\n", win, s, s / win, tokens, pass, (double)heard / SR);
    };
    auto print = [&](const char* tag, double t0, double t1, const std::vector<int>& y) {
        printf("%s [%.2f-%.2f]: %s\n", tag, t0, t1, m.text(y).c_str());
        fflush(stdout);
    };
    double phrase = -1;        // cur_t0 of the phrase the model is in
    std::vector<int> shown;
    std::vector<float> snap;
    for (;;) {
        Phrase p;
        bool have = false, more = false;
        double t0 = 0;
        {
            std::lock_guard<std::mutex> lk(mtx);
            if (!done.empty()) {
                p = std::move(done.front());
                done.pop_front();
                have = true;
            } else if (eof) {
                break;
            } else if (cur_voiced >= min_len) {
                t0 = cur_t0;
            } else {
                t0 = -1;
            }
        }
        if (have) {
            if (p.reset) {
                printf("STREAM_RESET_ACK\n");
                fflush(stdout);
            } else {
                const double t = now_ms();
                const std::vector<int> y = m.transcribe(p.pcm.data(), (int)p.pcm.size(), lang);
                timing(p.pcm.size(), t, y.size(), "final");
                print("FINAL", p.t0, p.t0 + (double)p.pcm.size() / SR, y);
            }
            phrase = -1;
            continue;
        }
        if (t0 >= 0) {
            if (t0 != phrase) {
                m.live_start(lang);
                shown.clear();
                phrase = t0;
            }
            size_t from, to;
            m.live_window(from, to);
            std::lock_guard<std::mutex> lk(mtx);
            // chunks of silence at the end of a phrase can wait: it may be over
            if (cur_t0 == phrase && cur.size() >= to && (size_t)m.live_frames * 320 < cur_voiced && !m.live_full()) {
                snap.assign(cur.begin() + from, cur.begin() + to);
                more = true;
            }
        }
        if (!more) { std::this_thread::sleep_for(std::chrono::milliseconds(5)); continue; }
        const double t = now_ms();
        m.live_chunk(snap.data(), lang);
        const std::vector<int> y = m.live_text();
        timing((size_t)m.live_frames * 320, t, y.size(), "chunk");
        if (y != shown) print("PARTIAL", phrase, phrase + m.live_frames * 0.02, y);
        shown = y;
    }
    reader.join();
    fprintf(stderr, "STREAM: end (stdin EOF)\n");
    return 0;
}
