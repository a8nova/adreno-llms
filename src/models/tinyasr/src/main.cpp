// TinyASR speech to text on the phone's GPU.
//   tinyasr_inference --audio clip.wav --lang en            one recording: the text on stdout
//   tinyasr_inference transcribe 96 --stream --lang en      live, PCM on stdin (src/stream.h)
#include "stream.h"

static std::vector<float> read_wav(const std::string& path) {
    const std::string d = read_file(path);
    if (d.size() < 12 || d.compare(0, 4, "RIFF") || d.compare(8, 4, "WAVE")) DIE("%s is not a WAV file", path.c_str());
    int fmt = 0, ch = 0, sr = 0, bits = 0;
    std::vector<float> out;
    for (size_t p = 12; p + 8 <= d.size();) {
        uint32_t sz;
        memcpy(&sz, &d[p + 4], 4);
        const char* b = &d[p] + 8;
        const size_t have = std::min<size_t>(sz, d.size() - p - 8);
        if (!d.compare(p, 4, "fmt ") && have >= 16) {
            uint16_t v;
            uint32_t r;
            memcpy(&v, b, 2); fmt = v;
            memcpy(&v, b + 2, 2); ch = v;
            memcpy(&r, b + 4, 4); sr = (int)r;
            memcpy(&v, b + 14, 2); bits = v;
            if (fmt == 0xFFFE && have >= 26) { memcpy(&v, b + 24, 2); fmt = v; }
        } else if (!d.compare(p, 4, "data")) {
            const int bps = bits / 8;
            if (ch < 1 || !((fmt == 1 && (bits == 16 || bits == 24 || bits == 32)) || (fmt == 3 && bits == 32))) DIE("unsupported WAV format");
            out.resize(have / (bps * ch));
            for (size_t i = 0; i < out.size(); i++) {
                double acc = 0;
                for (int c = 0; c < ch; c++) {
                    const char* s = b + (i * ch + c) * bps;
                    float f = 0;
                    if (fmt == 3) memcpy(&f, s, 4);
                    else if (bits == 16) { int16_t x; memcpy(&x, s, 2); f = x / 32768.0f; }
                    else if (bits == 24) f = (float)(((uint8_t)s[0] | (uint8_t)s[1] << 8 | (int8_t)s[2] * 65536) / 8388608.0);
                    else { int32_t x; memcpy(&x, s, 4); f = (float)(x / 2147483648.0); }
                    acc += f;
                }
                out[i] = (float)(acc / ch);
            }
        }
        p += 8 + (size_t)sz + (sz & 1);
    }
    if (sr != 16000) DIE("expected 16 kHz audio, got %d Hz", sr);
    return out;
}

static long peak_rss_mb() {
    long kb = 0;
    char line[256];
    if (FILE* f = fopen("/proc/self/status", "r")) {
        while (fgets(line, sizeof line, f)) if (sscanf(line, "VmHWM: %ld", &kb) == 1) break;
        fclose(f);
    }
    return kb / 1024;
}

int main(int argc, char** argv) {
    const double t_start = now_ms();
    std::vector<std::string> audio;
    std::string lang, weights = "weights", kernels = "kernels", enc_out;
    g_cache_dir = "kernel_cache";
    int repeat = 1, beam = 4, chunk = 0;
    bool stream = false;
    StreamOpts so;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) DIE("missing value for %s", a.c_str()); return argv[++i]; };
        if (a == "--audio") audio.push_back(next());   // may be given several times
        else if (a == "--lang") lang = next();
        else if (a == "--stream") stream = true;
        else if (a == "--vad-threshold") so.vad = (float)atof(next().c_str());
        else if (a == "--step-ms") next();   // the app sends it for every model; here the chunk sets the pace
        else if (a == "--hangover-ms") so.hangover_ms = atoi(next().c_str());
        else if (a == "--chunk") chunk = atoi(next().c_str());   // 16 or 32 encoder frames of 20 ms; without --stream: the recordings go through the live path
        else if (a == "--beam") beam = atoi(next().c_str());
        else if (a == "--repeat") repeat = std::max(1, atoi(next().c_str()));
        else if (a == "--weights") weights = next();
        else if (a == "--kernels") kernels = next();
        else if (a == "--cache-dir") g_cache_dir = next();
        else if (a == "--encoder-out") enc_out = next();   // raw fp32 [T, 512], to compare with the original
        else if (a.compare(0, 2, "--") == 0) DIE("unknown option %s", a.c_str());
        // the app's positional arguments (a word and a token limit) mean nothing here
    }
    if (beam < 1 || beam > 4) DIE("--beam must be 1 to 4");
    if (!stream && audio.empty()) DIE("--audio <16 kHz wav> or --stream is required");
    if (!g_cache_dir.empty()) mkdir(g_cache_dir.c_str(), 0755);
    g_prof = getenv("NNOPT_PROFILE") && atoi(getenv("NNOPT_PROFILE"));

    gpu_open();
    static TinyAsr m;
    m.beam = beam;
    m.load(weights, kernels);
    int lid = -1;
    std::string known;
    for (size_t i = 0; i < m.langs.size(); i++) {
        if (m.langs[i] == lang) lid = (int)i;
        known += " " + m.langs[i];
    }
    if (!lang.empty() && lang != "none" && lid < 0) DIE("unknown language %s, this model knows%s", lang.c_str(), known.c_str());
    if (lid < 0) fprintf(stderr, "warning: no --lang given, the text will be poor. This model knows%s\n", known.c_str());
    CK(clFinish(q));
    fprintf(stderr, "[tinyasr] loaded in %.0f ms, %.1f MB of weights, encoder %dx%dx%d, live %dx%dx%d, beam %dx%dx%d\n", now_ms() - t_start, m.w.total / 1e6,
            g_enc.r, g_enc.lx, g_enc.ly, g_live.r, g_live.lx, g_live.ly, g_beam.r, g_beam.lx, g_beam.ly);
    if (chunk && chunk != 16 && chunk != 32) DIE("--chunk must be 16 or 32");
    if (chunk) m.chunk = chunk;
    if (stream) return run_stream(m, lid, so);

    for (const std::string& path : audio) {
        const std::vector<float> pcm = read_wav(path);
        std::string text;
        for (int r = 0; r < repeat; r++) {
            const double t = now_ms(), secs = pcm.size() / 16000.0;
            text = m.text(chunk ? m.transcribe_chunks(pcm, lid, nullptr) : m.transcribe_long(pcm, lid));
            const double ms = now_ms() - t;
            fprintf(stderr, "BENCHMARK audio_s=%.2f total_ms=%.1f encoder_ms=%.1f beam_ms=%.1f rtf=%.4f peak_cpu_memory_mb=%ld\n", secs, ms,
                    m.enc_ms, m.beam_ms, ms / 1e3 / secs, peak_rss_mb());
        }
        if (!enc_out.empty()) {
            std::vector<float> e;
            if (chunk) m.transcribe_chunks(pcm, lid, &e);
            else m.transcribe(pcm.data(), (int)pcm.size(), lid, &e);
            FILE* f = fopen(enc_out.c_str(), "wb");
            if (!f || fwrite(e.data(), 4, e.size(), f) != e.size() || fclose(f)) DIE("cannot write %s", enc_out.c_str());
        }
        printf("%s\n", text.c_str());
        fflush(stdout);
    }
    if (g_prof) {
        std::vector<std::pair<double, std::string>> rows;
        for (auto& p : g_prof_rows) rows.push_back({p.second.ms, p.first});
        std::sort(rows.rbegin(), rows.rend());
        for (auto& r : rows) fprintf(stderr, "[profile] %-22s %9.2f ms %6d calls\n", r.second.c_str(), r.first, g_prof_rows[r.second].count);
    }
    return 0;
}
