// Device check for the --raw warm chat mode (src/raw_serve.h): drives `<exe> raw 0 --raw` the way the
// Edgi app does. Multi-turn with KV reuse, a tool call and its result, the Stop byte, a stop string,
// and the same question through the GEN frame (greedy decode, so the replies must be identical).
// Build (NDK r26d): $NDK/toolchains/llvm/prebuilt/*/bin/aarch64-linux-android29-clang++ -std=c++17 -O2 \
//   -static-libstdc++ scripts/raw_device_check.cpp -o raw_device_check
// Run on the phone from a dir holding weights/ and kernels/: ./raw_device_check ./bonsai_inference
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <unistd.h>
#include <sys/wait.h>
#include <chrono>

struct Child { pid_t pid; int in; int out; };
static Child spawn(const char* exe, std::vector<const char*> args) {
    int a[2], b[2]; pipe(a); pipe(b);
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
static void wr(int fd, const std::string& s) { size_t o = 0; while (o < s.size()) { ssize_t n = write(fd, s.data()+o, s.size()-o); if (n <= 0) return; o += n; } }

static double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// Reads until 0x1E; if raw, also the RAW_END line. stop_after: send 0x18 after that many bytes.
static std::string read_reply(Child& c, bool raw, std::string* trailer, int stop_after = -1, double* ttfb = nullptr) {
    std::string body; char ch; bool sent = false; double t0 = now_ms(); bool first = true;
    while (read(c.out, &ch, 1) == 1) {
        if (ch == 0x1E) break;
        if (first && ttfb) { *ttfb = now_ms() - t0; first = false; }
        body += ch;
        if (stop_after >= 0 && !sent && (int)body.size() >= stop_after) { wr(c.in, "\x18"); sent = true; }
    }
    if (raw && trailer) { trailer->clear(); while (read(c.out, &ch, 1) == 1 && ch != '\n') *trailer += ch; }
    return body;
}

static std::string raw_frame(const std::string& prompt, int max, std::vector<std::string> stops) {
    std::string f = "RAW " + std::to_string(max) + " 0 40 0.95 1.0 " + std::to_string(stops.size()) + " " + std::to_string(prompt.size()) + "\n";
    for (auto& s : stops) f += std::to_string(s.size()) + "\n" + s;
    return f + prompt;
}

static const std::string TH = "<think>\n\n</think>\n\n";
static std::string turn(const std::string& role, const std::string& t) { return "<|im_start|>" + role + "\n" + t + "<|im_end|>\n"; }
static std::string gen_prompt() { return "<|im_start|>assistant\n" + TH; }

static void show(const char* name, const std::string& body, const std::string& tr, double ms) {
    printf("=== %s (%.0f ms)\n[%s]\n%s\n\n", name, ms, body.c_str(), tr.c_str()); fflush(stdout);
}

int main(int argc, char** argv) {
    const char* exe = argv[1];
    const std::string sys = "You are a helpful assistant.";
    const std::string u1 = "What is the capital of France? Answer in one short sentence.";
    std::string tr;

    Child c = spawn(exe, {"raw", "0", "--raw"});
    // T1
    std::string p1 = turn("system", sys) + turn("user", u1) + gen_prompt();
    double t = now_ms(), ttfb = 0;
    wr(c.in, raw_frame(p1, 64, {}));
    std::string r1 = read_reply(c, true, &tr, -1, &ttfb);
    printf("T1 ttfb_ms=%.0f\n", ttfb); show("T1 raw first turn", r1, tr, now_ms() - t);
    // T2: follow-up extends T1 (KV reuse expected)
    std::string p2 = p1 + r1 + "<|im_end|>\n" + turn("user", "And of Germany?") + gen_prompt();
    t = now_ms(); wr(c.in, raw_frame(p2, 64, {}));
    std::string r2 = read_reply(c, true, &tr, -1, &ttfb);
    printf("T2 ttfb_ms=%.0f\n", ttfb); show("T2 raw follow-up", r2, tr, now_ms() - t);
    // T3: tool call (Qwen3 tools block), stop at </tool_call>
    std::string tsys = sys + "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"description\": \"Current weather for a city\", \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}}, \"required\": [\"city\"]}}}\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>";
    std::string p3 = turn("system", tsys) + turn("user", "What's the weather in Paris right now?") + gen_prompt();
    t = now_ms(); wr(c.in, raw_frame(p3, 128, {"</tool_call>"}));
    std::string r3 = read_reply(c, true, &tr, -1, &ttfb);
    show("T3 raw tool call (stop </tool_call>)", r3, tr, now_ms() - t);
    // T4: tool result back
    std::string p4 = p3 + r3 + "</tool_call><|im_end|>\n" + turn("user", "<tool_response>\n{\"temp_c\": 18, \"sky\": \"cloudy\"}\n</tool_response>") + gen_prompt();
    t = now_ms(); wr(c.in, raw_frame(p4, 96, {}));
    std::string r4 = read_reply(c, true, &tr, -1, &ttfb);
    show("T4 raw tool result -> answer", r4, tr, now_ms() - t);
    // T5: Stop byte mid-reply
    std::string p5 = turn("system", sys) + turn("user", "Write a 300 word story about a lighthouse keeper.") + gen_prompt();
    t = now_ms(); wr(c.in, raw_frame(p5, 400, {}));
    std::string r5 = read_reply(c, true, &tr, 80);
    show("T5 raw Stop after 80 bytes", r5, tr, now_ms() - t);
    // T6: engine still alive after Stop; stop string test
    std::string p6 = turn("system", sys) + turn("user", "Count from 1 to 10, separated by commas.") + gen_prompt();
    t = now_ms(); wr(c.in, raw_frame(p6, 64, {"5"}));
    std::string r6 = read_reply(c, true, &tr);
    show("T6 raw stop string \"5\"", r6, tr, now_ms() - t);
    close(c.in); int st; waitpid(c.pid, &st, 0);
    printf("raw child exit status %d\n", WIFEXITED(st) ? WEXITSTATUS(st) : -1);

    // GEN equivalence: same system + user through the existing --serve GEN frame.
    Child g = spawn(exe, {"x", "64", "--chat", "--serve"});
    std::string f = "GEN 64 0 40 0.95 1.0 " + std::to_string(sys.size()) + " " + std::to_string(u1.size()) + " 0\n" + sys + u1;
    wr(g.in, f);
    std::string gr = read_reply(g, false, nullptr);
    show("GEN same question", gr, "", 0);
    printf("EQUIVALENT_TO_GEN %s\n", gr == r1 ? "yes" : "NO");
    close(g.in); waitpid(g.pid, &st, 0);
    return 0;
}
