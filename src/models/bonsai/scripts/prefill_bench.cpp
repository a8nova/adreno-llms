// Prompt-reading benchmark and greedy-output check for the --raw warm chat mode, run on the phone.
// Drives `<exe> raw 0 --raw` the way the Edgi app does (start it with NNOPT_GPU_YIELD=1 for app
// pacing) and prints, per request:
//   PERF  target=<tokens> prompt=<n> reused=<k> read=<n-k> prefill_ms=.. ttfb_ms=.. gen=.. decode_ms=..
//         prefill_tok_s=.. decode_tok_s=.. vmhwm_mb=..
//   REPLY <name> <reply bytes, \n escaped>
// The replies are greedy, so two engines (or BONSAI_PREFILL_M=1 against the default) must print the
// same REPLY lines: diff them.
//
// Build (NDK r26d): $NDK/toolchains/llvm/prebuilt/*/bin/aarch64-linux-android29-clang++ -std=c++17 -O2 \
//   -static-libstdc++ scripts/prefill_bench.cpp -o prefill_bench
// Run from a dir holding weights/ and kernels/: ./prefill_bench ./bonsai_inference [perf|check|all]
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <sys/wait.h>
#include <unistd.h>

struct Child { pid_t pid; int in; int out; };
static Child spawn(const char* exe, std::vector<const char*> args) {
    int a[2], b[2];
    if (pipe(a) || pipe(b)) { perror("pipe"); exit(1); }
    pid_t p = fork();
    if (p == 0) {
        dup2(a[0], 0); dup2(b[1], 1); close(a[1]); close(b[0]);
        std::vector<char*> av; av.push_back((char*)exe);
        for (auto s : args) av.push_back((char*)s);
        av.push_back(nullptr);
        execv(exe, av.data()); _exit(127);
    }
    close(a[0]); close(b[1]);
    return {p, a[1], b[0]};
}
static void wr(int fd, const std::string& s) {
    size_t o = 0;
    while (o < s.size()) { ssize_t n = write(fd, s.data() + o, s.size() - o); if (n <= 0) return; o += n; }
}
static double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
static long vm_kb(pid_t pid, const char* key) {
    char p[64]; snprintf(p, sizeof(p), "/proc/%d/status", (int)pid);
    FILE* f = fopen(p, "r"); if (!f) return -1;
    char ln[256]; long v = -1; const size_t kl = strlen(key);
    while (fgets(ln, sizeof(ln), f)) if (!strncmp(ln, key, kl)) { sscanf(ln + kl, "%ld", &v); break; }
    fclose(f); return v;
}

struct Reply { std::string body, trailer; double ttfb = -1, total = 0; };
static Reply ask(Child& c, const std::string& prompt, int max_tok) {
    std::string f = "RAW " + std::to_string(max_tok) + " 0 40 0.95 1.0 1 " + std::to_string(prompt.size()) + "\n";
    f += "10\n<|im_end|>";
    f += prompt;
    Reply r; const double t0 = now_ms();
    wr(c.in, f);
    char ch;
    while (read(c.out, &ch, 1) == 1) {
        if (ch == 0x1E) break;
        if (r.ttfb < 0) r.ttfb = now_ms() - t0;
        r.body += ch;
    }
    while (read(c.out, &ch, 1) == 1 && ch != '\n') r.trailer += ch;
    r.total = now_ms() - t0;
    return r;
}
static long field(const std::string& tr, const char* k) {
    size_t at = tr.find(std::string(" ") + k + "=");
    return at == std::string::npos ? -1 : atol(tr.c_str() + at + strlen(k) + 2);
}
static std::string esc(const std::string& s) {
    std::string o;
    for (char c : s) { if (c == '\n') o += "\\n"; else if (c == '\\') o += "\\\\"; else o += c; }
    return o;
}

static const char* kTools[] = {
    "{\"name\":\"search_web\",\"description\":\"Search the internet and return the top results with titles, links and short snippets. Use for news, facts that change, prices and anything after the training date.\",\"parameters\":{\"query\":{\"type\":\"string\",\"description\":\"What to search for, in plain words\"},\"count\":{\"type\":\"integer\",\"description\":\"How many results, 1 to 10\"}}}",
    "{\"name\":\"read_page\",\"description\":\"Download a web page and return its readable text without menus, ads or scripts.\",\"parameters\":{\"url\":{\"type\":\"string\",\"description\":\"The full address starting with https://\"}}}",
    "{\"name\":\"set_alarm\",\"description\":\"Create an alarm on the phone's clock app at a given time, with an optional label and repeat days.\",\"parameters\":{\"time\":{\"type\":\"string\",\"description\":\"24-hour time like 07:30\"},\"label\":{\"type\":\"string\"},\"days\":{\"type\":\"array\",\"items\":{\"type\":\"string\"}}}}",
    "{\"name\":\"send_message\",\"description\":\"Write a text message to a contact. Always show the text to the user and ask before sending.\",\"parameters\":{\"to\":{\"type\":\"string\",\"description\":\"Contact name or phone number\"},\"text\":{\"type\":\"string\"}}}",
    "{\"name\":\"calendar_events\",\"description\":\"List the user's calendar events between two dates, with title, place, start and end.\",\"parameters\":{\"from\":{\"type\":\"string\",\"description\":\"ISO date\"},\"to\":{\"type\":\"string\",\"description\":\"ISO date\"}}}",
    "{\"name\":\"weather\",\"description\":\"Current weather and the forecast for the next days for a city or the phone's location.\",\"parameters\":{\"place\":{\"type\":\"string\"},\"days\":{\"type\":\"integer\"}}}",
    "{\"name\":\"calculator\",\"description\":\"Evaluate an arithmetic expression exactly. Use it for money, units and percentages instead of mental math.\",\"parameters\":{\"expression\":{\"type\":\"string\"}}}",
    "{\"name\":\"notes_search\",\"description\":\"Find the user's saved notes that mention some words; returns title, date and the first lines.\",\"parameters\":{\"words\":{\"type\":\"string\"}}}",
    "{\"name\":\"translate\",\"description\":\"Translate text between languages, keeping names and numbers as they are.\",\"parameters\":{\"text\":{\"type\":\"string\"},\"to\":{\"type\":\"string\",\"description\":\"Language name, e.g. Arabic, Hindi, Spanish\"}}}",
    "{\"name\":\"open_app\",\"description\":\"Open an installed app by its name, optionally at a screen such as settings or a chat.\",\"parameters\":{\"app\":{\"type\":\"string\"},\"screen\":{\"type\":\"string\"}}}",
};
static const int kNTools = sizeof(kTools) / sizeof(kTools[0]);

// About `tokens` tokens of tool-prompt system text (JSON reads at ~3.3 bytes per token here).
static std::string system_text(int tokens, int seed) {
    std::string s = "Session " + std::to_string(seed) + ". You are Edgi, an assistant that runs fully on this phone. "
                    "Answer briefly. When a tool helps, reply with one JSON object {\"tool\":name,\"args\":{...}} and nothing else.\n# Tools\n";
    for (int i = 0; (int)s.size() < tokens * 33 / 10; ++i)
        s += std::to_string(i + 1) + ". " + kTools[(i + seed) % kNTools] + "\n";
    return s;
}
static std::string turn(const std::string& role, const std::string& t) { return "<|im_start|>" + role + "\n" + t + "<|im_end|>\n"; }
static const std::string kGen = "<|im_start|>assistant\n<think>\n\n</think>\n\n";

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <engine> [perf|check|all]\n", argv[0]); return 2; }
    const std::string mode = argc > 2 ? argv[2] : "all";
    Child c = spawn(argv[1], {"raw", "0", "--serve", "--raw"});
    const int seeds_start = 1;
    if (mode == "perf" || mode == "all") {
        // warm-up (kernel builds, first-pass calibration)
        Reply w = ask(c, turn("system", system_text(60, 99)) + turn("user", "Say hi.") + kGen, 8);
        printf("WARM ttfb_ms=%.0f %s\n", w.ttfb, w.trailer.c_str()); fflush(stdout);
        int seed = seeds_start;
        for (int target : {100, 500, 1000, 1500}) {
            const std::string p = turn("system", system_text(target - 30, seed++)) +
                                  turn("user", "I land in Madrid at 6 tomorrow morning. What should I do first, and set an alarm for me.") + kGen;
            Reply r = ask(c, p, 64);
            const long n = field(r.trailer, "prompt"), k = field(r.trailer, "reused"), g = field(r.trailer, "gen");
            const long pm = field(r.trailer, "prefill_ms"), dm = field(r.trailer, "decode_ms");
            printf("PERF target=%d prompt=%ld reused=%ld read=%ld prefill_ms=%ld ttfb_ms=%.0f gen=%ld decode_ms=%ld prefill_tok_s=%.1f decode_tok_s=%.1f vmhwm_mb=%.0f vmrss_mb=%.0f\n",
                   target, n, k, n - k, pm, r.ttfb, g, dm, pm > 0 ? (n - k) * 1000.0 / pm : 0.0, dm > 0 ? g * 1000.0 / dm : 0.0,
                   vm_kb(c.pid, "VmHWM:") / 1024.0, vm_kb(c.pid, "VmRSS:") / 1024.0);
            printf("REPLY perf%d %s\n", target, esc(r.body).c_str());
            fflush(stdout);
        }
        char cmd[128]; snprintf(cmd, sizeof(cmd), "dumpsys meminfo %d > out/meminfo.txt 2>&1", (int)c.pid);
        system(cmd);
    }
    if (mode == "check" || mode == "all") {
        struct Q { const char* name; int sys; const char* user; };
        const Q qs[] = {
            {"short-fact", 0, "What is the capital of Australia? One sentence."},
            {"short-math", 0, "A shirt costs 24 dollars and is 15 percent off. What do I pay?"},
            {"arabic", 0, "\xd9\x85\xd8\xa7 \xd9\x87\xd9\x8a \xd8\xb9\xd8\xa7\xd8\xb5\xd9\x85\xd8\xa9 \xd9\x85\xd8\xb5\xd8\xb1\xd8\x9f"},
            {"tools-200", 200, "Wake me at 6:45 on weekdays."},
            {"tools-700", 700, "What's the weather in Cairo this weekend?"},
            {"tools-1200", 1200, "Text Sara that I'll be 10 minutes late."},
            {"tools-1600", 1600, "Search for the opening hours of the Prado museum."},
            {"story", 0, "Write the first three sentences of a story about a fox who learns to fly."},
        };
        int seed = 40;
        for (const Q& q : qs) {
            const std::string p = (q.sys ? turn("system", system_text(q.sys, seed++)) : std::string()) + turn("user", q.user) + kGen;
            Reply r = ask(c, p, 48);
            printf("CHECK %s %s ttfb_ms=%.0f\n", q.name, r.trailer.c_str(), r.ttfb);
            printf("REPLY %s %s\n", q.name, esc(r.body).c_str());
            fflush(stdout);
        }
        // Multi-turn with KV reuse: the second request repeats the first prompt + reply.
        const std::string p1 = turn("system", system_text(900, 77)) + turn("user", "Plan my Saturday in Lisbon in three steps.") + kGen;
        Reply a = ask(c, p1, 48);
        printf("CHECK turn1 %s\nREPLY turn1 %s\n", a.trailer.c_str(), esc(a.body).c_str());
        const std::string p2 = p1 + a.body + "<|im_end|>\n" + turn("user", "Make step two cheaper.") + kGen;
        Reply b = ask(c, p2, 48);
        printf("CHECK turn2 %s\nREPLY turn2 %s\n", b.trailer.c_str(), esc(b.body).c_str());
        fflush(stdout);
    }
    close(c.in);
    int st = 0; waitpid(c.pid, &st, 0);
    printf("ENGINE_EXIT %d\n", WIFEXITED(st) ? WEXITSTATUS(st) : -1);
    return 0;
}
