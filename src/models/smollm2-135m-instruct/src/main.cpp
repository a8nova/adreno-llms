// Auto-generated inference entry point for HuggingFaceTB/SmolLM2-135M-Instruct
// Model type: llama

#include "model.h"
#include "tokenizer.h"
#include "sampler.h"
#include "opencl_context.h"
#include "weights.h"
#include "utils.h"
#include "debug_utils.h"
#include "benchmark.h"
#include "prof.h"
#include "team_gemv.h"
#include "model_config.h"
#include <iostream>
#include <string>
#include <cstring>
#include <cstdio>
#include <cstdint>
#include <vector>
#include <fstream>
#include <sstream>
#include <chrono>
#include <dlfcn.h>
#include "gpu_pacer.h"

// ── cl_qcom_recordable_queues probe (PDF §9.1.3).
//   Mirrors the LFM2 probe (proven on Adreno 620, driver E031.37.12.07).
//   Confirms record/replay works on this device + measures the per-dispatch
//   speedup vs sequential clEnqueueNDRangeKernel. Triggered by NNOPT_RECORD_PROBE=1.
static int run_record_probe(OpenCLContext& cl_ctx) {
    using namespace std::chrono;
    cl_context  ctx = cl_ctx.context();
    cl_command_queue q = cl_ctx.queue();
    cl_int err = CL_SUCCESS;

    typedef void* cl_recording_qcom;
    typedef cl_recording_qcom (CL_API_CALL *clNewRecordingQCOM_fn)(cl_command_queue, cl_int*);
    typedef cl_int (CL_API_CALL *clEndRecordingQCOM_fn)(cl_recording_qcom);
    typedef cl_int (CL_API_CALL *clReleaseRecordingQCOM_fn)(cl_recording_qcom);
    struct cl_array_arg_qcom {
        cl_kernel    kernel;
        cl_uint      arg_indx;
        size_t       arg_size;
        const void*  arg_value;
    };
    struct cl_array_kernel_exec_info_qcom {
        cl_kernel       kernel;
        cl_uint         indx;
        size_t          param_value_size;
        const void*     param_value;
    };
    typedef cl_int (CL_API_CALL *clEnqueueRecordingQCOM_fn)(
        cl_command_queue queue,
        cl_recording_qcom recording,
        size_t num_args,
        const cl_array_arg_qcom* args,
        size_t num_global_offsets,
        const cl_array_kernel_exec_info_qcom* global_offsets,
        size_t num_global_work_sizes,
        const cl_array_kernel_exec_info_qcom* global_work_sizes,
        size_t num_local_work_sizes,
        const cl_array_kernel_exec_info_qcom* local_work_sizes,
        cl_uint num_events_in_wait_list,
        const cl_event* event_wait_list,
        cl_event* event);

    auto fnNew     = (clNewRecordingQCOM_fn)    dlsym(RTLD_DEFAULT, "clNewRecordingQCOM");
    auto fnEnd     = (clEndRecordingQCOM_fn)    dlsym(RTLD_DEFAULT, "clEndRecordingQCOM");
    auto fnRelease = (clReleaseRecordingQCOM_fn)dlsym(RTLD_DEFAULT, "clReleaseRecordingQCOM");
    auto fnEnqueue = (clEnqueueRecordingQCOM_fn)dlsym(RTLD_DEFAULT, "clEnqueueRecordingQCOM");
    if (!fnNew || !fnEnd || !fnRelease || !fnEnqueue) {
        std::cerr << "Record: missing one or more entry points\n";
        return 1;
    }

    cl_device_id dev = cl_ctx.device();
    constexpr cl_command_queue_properties RECORD_BIT = (cl_command_queue_properties)1 << 30;
    cl_int qerr = 0;
    cl_command_queue probe_q = clCreateCommandQueue(ctx, dev, RECORD_BIT, &qerr);
    if (qerr != CL_SUCCESS || !probe_q) {
        std::cerr << "Record: clCreateCommandQueue(RECORD_BIT alone) failed err=" << qerr << "\n";
        return 1;
    }
    std::cerr << "Record: recordable queue created OK\n";

    cl_command_queue live_q = q;

    // Build probe_noop kernel from block_fused.cl.
    std::ifstream f("kernels/block_fused.cl", std::ios::binary);
    std::string src_text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    cl_program prog = cl_ctx.build_program(src_text, "");
    if (!prog) { std::cerr << "Record: build kernels fail\n"; clReleaseCommandQueue(probe_q); return 1; }
    cl_kernel k = clCreateKernel(prog, "probe_noop", &err);
    if (err != CL_SUCCESS) { std::cerr << "Record: createKernel fail " << err << "\n"; clReleaseCommandQueue(probe_q); return 1; }

    cl_mem counter = clCreateBuffer(ctx, CL_MEM_READ_WRITE, sizeof(cl_int), nullptr, &err);
    if (err != CL_SUCCESS) { std::cerr << "Record: alloc counter fail\n"; return 1; }
    int incr = 1;
    clSetKernelArg(k, 0, sizeof(cl_mem), &counter);
    clSetKernelArg(k, 1, sizeof(int),    &incr);

    constexpr int N_DISPATCH_PER_RECORDING = 240;  // approx 1 forward_decode worth
    constexpr int N_REPLAYS                = 32;   // approx 1 benchmark worth of decode steps
    constexpr int N_BASELINE_DISPATCHES    = N_DISPATCH_PER_RECORDING * N_REPLAYS;

    auto reset_counter = [&]() {
        cl_int zero = 0;
        clEnqueueWriteBuffer(live_q, counter, CL_TRUE, 0, sizeof(int), &zero, 0, nullptr, nullptr);
    };
    auto read_counter = [&]() {
        cl_int v = 0;
        clEnqueueReadBuffer(live_q, counter, CL_TRUE, 0, sizeof(int), &v, 0, nullptr, nullptr);
        return v;
    };

    reset_counter();
    size_t gws = 1, lws = 1;
    auto t0 = high_resolution_clock::now();
    for (int i = 0; i < N_BASELINE_DISPATCHES; ++i) {
        clEnqueueNDRangeKernel(live_q, k, 1, nullptr, &gws, &lws, 0, nullptr, nullptr);
    }
    clFinish(live_q);
    auto t1 = high_resolution_clock::now();
    double base_ms = duration<double, std::milli>(t1 - t0).count();
    int base_val = read_counter();
    std::cerr << "Baseline: " << N_BASELINE_DISPATCHES << " sequential dispatches -> "
              << base_ms << " ms, counter=" << base_val << "\n";

    reset_counter();
    cl_int new_err = 0;
    cl_recording_qcom rec = fnNew(probe_q, &new_err);
    if (new_err != CL_SUCCESS || !rec) {
        std::cerr << "Record: clNewRecordingQCOM failed err=" << new_err << "\n";
        return 1;
    }
    for (int i = 0; i < N_DISPATCH_PER_RECORDING; ++i) {
        cl_int e = clEnqueueNDRangeKernel(probe_q, k, 1, nullptr, &gws, &lws, 0, nullptr, nullptr);
        if (e != CL_SUCCESS) { std::cerr << "Record: enqueue during record failed err=" << e << "\n"; fnRelease(rec); return 1; }
    }
    cl_int end_err = fnEnd(rec);
    if (end_err != CL_SUCCESS) { std::cerr << "Record: end failed err=" << end_err << "\n"; fnRelease(rec); return 1; }

    reset_counter();
    auto t2 = high_resolution_clock::now();
    for (int r = 0; r < N_REPLAYS; ++r) {
        cl_int e = fnEnqueue(live_q, rec, 0, nullptr, 0, nullptr, 0, nullptr, 0, nullptr,
                             0, nullptr, nullptr);
        if (e != CL_SUCCESS) { std::cerr << "Record: replay failed err=" << e << "\n"; fnRelease(rec); return 1; }
    }
    clFinish(live_q);
    auto t3 = high_resolution_clock::now();
    double replay_ms = duration<double, std::milli>(t3 - t2).count();
    int replay_val = read_counter();
    std::cerr << "Replay: " << N_BASELINE_DISPATCHES << " dispatches -> "
              << replay_ms << " ms, counter=" << replay_val << "\n";

    if (replay_val != base_val) {
        std::cerr << "Record: COUNTER MISMATCH (replay isn't equivalent)\n";
    } else {
        double speedup = base_ms / replay_ms;
        double per_baseline = base_ms / N_BASELINE_DISPATCHES * 1000.0;
        double per_replay   = replay_ms / N_BASELINE_DISPATCHES * 1000.0;
        std::cerr << "Record: speedup = " << speedup << "x ("
                  << per_baseline << " us/dispatch baseline -> "
                  << per_replay   << " us/dispatch replay)\n";
    }

    fnRelease(rec);
    clReleaseMemObject(counter);
    clReleaseKernel(k);
    clReleaseProgram(prog);
    clReleaseCommandQueue(probe_q);
    return 0;
}

static std::vector<int> load_token_ids_from_file(const std::string& path) {
    std::vector<int> ids;
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return ids;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    int count = sz / sizeof(int32_t);
    ids.resize(count);
    fread(ids.data(), sizeof(int32_t), count, f);
    fclose(f);
    return ids;
}

// A prior conversation turn (multi-turn memory), loaded from --history.
struct ChatTurn { char role; std::string content; };  // role: 'U' user, 'A' assistant

// History file format, one record per prior turn:
//   <role 'U'|'A'> <byte-length>\n<content bytes>\n
// Length-delimited so message content needs no escaping. Empty/unreadable ⇒ no history.
static std::vector<ChatTurn> load_history(const std::string& path) {
    std::vector<ChatTurn> turns;
    if (path.empty()) return turns;
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return turns;
    while (true) {
        int role = fgetc(f);
        while (role == '\n' || role == '\r' || role == ' ') role = fgetc(f);
        if (role == EOF) break;
        long len = -1;
        if (fscanf(f, "%ld", &len) != 1 || len < 0) break;
        fgetc(f);  // consume the single '\n' before the content bytes
        std::string content((size_t)len, '\0');
        if (len > 0 && fread(&content[0], 1, (size_t)len, f) != (size_t)len) break;
        turns.push_back({ (char)role, content });
    }
    fclose(f);
    return turns;
}

static void print_usage(const char* prog) {
    std::cerr << "Usage: " << prog
              << " <prompt> [max_tokens]"
              << " [--temperature T] [--top-k K] [--top-p P]"
              << " [--repetition-penalty R] [--seed S]"
              << " [--chat] [--system \"<text>\"] [--history <file>]"
              << " [--token-ids <file>]"
              << std::endl;
}

int main(int argc, char* argv[]) {
    nnopt_install_crash_handler();
    NNOPT_CHECKPOINT("main() started");

    // Unbuffered stdout — adb shell line-buffers by default, which means
    // streaming tokens (lambda below) accumulate behind the buffer and the
    // user sees nothing until the run ends. Match the working mamba pattern:
    // stdout is unbuffered so each fflush actually reaches the user.
    std::setvbuf(stdout, nullptr, _IONBF, 0);

    if (argc < 2) {
        print_usage(argv[0]);
        return 1;
    }

    std::string prompt = argv[1];
    int max_tokens = 64;
    SamplerConfig sampler_config;
    std::string token_ids_file;
    bool chat_mode = false;
    bool serve_mode = false;    // --serve: stay resident, stream replies per stdin request (warm model)
    std::string system_prompt;  // optional system turn (chat mode); empty = none
    std::string history_file;   // optional prior-turns file (multi-turn memory); empty = none

    // Parse positional and optional args
    int arg_idx = 2;
    if (arg_idx < argc && argv[arg_idx][0] != '-') {
        max_tokens = std::stoi(argv[arg_idx++]);
    }
    while (arg_idx < argc) {
        std::string flag = argv[arg_idx++];
        if (flag == "--chat") { chat_mode = true; continue; }  // bare flag, no value
        if (flag == "--serve") { serve_mode = true; continue; } // bare flag, no value
        if (arg_idx >= argc) { print_usage(argv[0]); return 1; }
        if (flag == "--temperature")       sampler_config.temperature = std::stof(argv[arg_idx++]);
        else if (flag == "--top-k")        sampler_config.top_k = std::stoi(argv[arg_idx++]);
        else if (flag == "--top-p")        sampler_config.top_p = std::stof(argv[arg_idx++]);
        else if (flag == "--repetition-penalty") sampler_config.repetition_penalty = std::stof(argv[arg_idx++]);
        else if (flag == "--seed")         sampler_config.seed = static_cast<uint32_t>(std::stoul(argv[arg_idx++]));
        else if (flag == "--token-ids")    token_ids_file = argv[arg_idx++];
        else if (flag == "--system")       system_prompt = argv[arg_idx++];
        else if (flag == "--history")      history_file = argv[arg_idx++];
        else { std::cerr << "Unknown flag: " << flag << std::endl; print_usage(argv[0]); return 1; }
    }

    // Initialize OpenCL
    NNOPT_CHECKPOINT("initializing OpenCL");
    OpenCLContext cl_ctx;
    if (!cl_ctx.initialize()) {
        std::cerr << "Failed to initialize OpenCL" << std::endl;
        return 1;
    }
    std::cerr << "Device: " << cl_ctx.device_description() << std::endl;
    NNOPT_CHECKPOINT("OpenCL initialized");

    // cl_qcom_recordable_queues probe — exits early if NNOPT_RECORD_PROBE=1.
    if (const char* r = std::getenv("NNOPT_RECORD_PROBE"); r && r[0] == '1') {
        return run_record_probe(cl_ctx);
    }

    // Load tokenizer (still needed for decoding output)
    NNOPT_CHECKPOINT("loading tokenizer");
    Tokenizer tokenizer;
    bool tokenizer_ok = tokenizer.load("weights/tokenizer_vocab.bin");
    if (!tokenizer_ok && token_ids_file.empty()) {
        std::cerr << "Failed to load tokenizer (use --token-ids to bypass)" << std::endl;
        return 1;
    }
    if (tokenizer_ok) {
        sampler_config.eos_token_id = tokenizer.eos_token_id();
    }
    NNOPT_CHECKPOINT("tokenizer loaded");

    // Load weights — fp16 build pulls weights/model.fp16.bin (smaller, half-precision
    // storage); fp32 build uses weights/model.bin. Both written side-by-side by
    // ConvertWeights so they coexist on device and the right one loads by binary suffix.
    NNOPT_CHECKPOINT("loading weights");
    Weights weights;
#ifdef NNOPT_USE_FP16
    const char* nnopt_weights_bin  = "weights/model.fp16.bin";
    const char* nnopt_weights_meta = "weights/model.fp16.meta.json";
#else
    const char* nnopt_weights_bin  = "weights/model.bin";
    const char* nnopt_weights_meta = "weights/model.meta.json";
#endif
    // NNOPT_QUANT=int8 → mixed int8 weights (linear blocks int8, norms/lm_head fp16).
    // Quantize via scripts/quantize_weights.py. Triggers int8 image path in layers
    // when the corresponding weight tensor dtype is "int8".
    if (const char* q = std::getenv("NNOPT_QUANT"); q && std::string(q) == "int8") {
        nnopt_weights_bin  = "weights/model.int8.bin";
        nnopt_weights_meta = "weights/model.int8.meta.json";
        std::cerr << "NNOPT_QUANT=int8: using " << nnopt_weights_bin << std::endl;
    }
    if (!weights.load(nnopt_weights_bin, nnopt_weights_meta, cl_ctx.context())) {
        std::cerr << "Failed to load weights from " << nnopt_weights_bin << std::endl;
        return 1;
    }
    NNOPT_CHECKPOINT("weights loaded");

    // Create model. Constructor stores refs only — kernel builds and per-layer
    // initialize() calls live in Model::initialize() so failures can return
    // false here. NEVER skip the initialize() return check: dispatching a
    // forward() pass on un-initialized layers crashes inside the OpenCL
    // driver with kernel-arg / null cl_mem errors.
    NNOPT_CHECKPOINT("creating model");
    Model model(cl_ctx, weights);
    NNOPT_CHECKPOINT("calling Model::initialize()");
    if (!model.initialize()) {
        NNOPT_ERROR_FMT("Model::initialize() FAILED — see prior NNOPT_ERROR for the layer that failed");
        return 1;
    }
    NNOPT_CHECKPOINT("model created");
    {
        auto& tg = team_gemv::Ctx::get(cl_ctx);
        if (tg.enabled() && tg.sweep_requested()) {
            using namespace MODEL_CONFIG;
            tg.sweep(cl_ctx.queue(), HIDDEN_SIZE, INTERMEDIATE_SIZE, NUM_ATTENTION_HEADS * HEAD_DIM,
                     NUM_KEY_VALUE_HEADS * HEAD_DIM, VOCAB_SIZE);
        }
    }
#ifdef NNOPT_TEAM_BENCH
    // Diagnostic build only: per-token decode budget, printed as NNOPT_BENCH
    // lines. Uses the real decode step; the KV cache it writes is overwritten
    // by the first request (which starts at position 0).
    {
        using clk = std::chrono::steady_clock;
        auto ms = [](clk::time_point a) {
            return std::chrono::duration<double, std::milli>(clk::now() - a).count(); };
        cl_command_queue q = cl_ctx.queue();
        auto step = [&](int pos, bool logits) { return model.forward_decode(1780, pos, logits); };
        step(0, true); clFinish(q);                       // warm (first-use compiles)
        auto& tgb = team_gemv::Ctx::get(cl_ctx);
        // A/B, interleaved so thermal drift hits every variant alike:
        // v0 = tree kernel, v1 = 3-barrier kernel, v2 = v1 with 2 context splits.
        for (int p = 0; p < 300; ++p) step(p, false);
        clFinish(q);
        double tot[3] = {0, 0, 0};
        for (int rep = 0; rep < 4; ++rep)
            for (int v = 0; v < 3; ++v) {
                tgb.attn_tree = (v == 0);   // restored to the default below
                tgb.attn_splits = (v == 2) ? 2 : 0;
                step(300, false); clFinish(q);
                auto t1 = clk::now();
                for (int i = 0; i < 6; ++i) step(300, false);   // same position: cache row rewritten
                clFinish(q);
                tot[v] += ms(t1) / 6;
            }
        std::fprintf(stderr, "NNOPT_BENCH: ctx=300 layers-only  tree %.1f | 3-barrier %.1f | 3-barrier+split2 %.1f ms\n",
                     tot[0] / 4, tot[1] / 4, tot[2] / 4);
        tgb.attn_tree = true;
        tgb.attn_splits = 0;
        for (int ctx : {32, 300}) {
            for (int p = 0; p < ctx; ++p) step(p, false);
            clFinish(q);
            auto t0 = clk::now();
            for (int i = 0; i < 12; ++i) step(ctx + i, false);
            clFinish(q);
            const double body = ms(t0) / 12;
            t0 = clk::now();
            std::vector<float> lg;
            for (int i = 0; i < 12; ++i) lg = step(ctx + i, true);
            const double full = ms(t0) / 12;
            SamplerConfig sc;
            sc.temperature = 0.4f; sc.top_k = 40; sc.top_p = 0.9f; sc.repetition_penalty = 1.15f;
            Sampler smp(sc);
            std::vector<int32_t> gen(64, 1780);
            t0 = clk::now();
            for (int i = 0; i < 12; ++i) { std::vector<float> c = lg; smp.sample(c, gen); }
            const double samp = ms(t0) / 12;
            std::fprintf(stderr, "NNOPT_BENCH: ctx=%d layers-only %.1f ms | +lm_head+readback %.1f ms"
                                 " | sample(cpu) %.2f ms | => %.2f tok/s\n",
                         ctx, body, full, samp, 1000.0 / (full + samp));
        }
        std::fflush(stderr);
    }
#endif

    // ── Persistent serve mode (warm model) — port of the qwen --serve REPL ──────
    // OpenCL init + weight upload + kernel compile (all above) run ONCE; in --serve we
    // then loop reading requests from stdin so query 2+ skip the entire cold load.
    // Protocol per request (binary-safe, length-prefixed; identical to qwen):
    //   header: "GEN <max> <temp> <top_k> <top_p> <rep_pen> <sys_nbytes> <prompt_nbytes> <use_history>\n"
    //   then <sys_nbytes> system bytes, then <prompt_nbytes> prompt bytes.
    //   use_history=1 ⇒ read prior turns from "history.bin" (host rewrites it per request).
    // Reply streams to stdout; a single 0x1E byte marks end-of-reply (never in UTF-8 text).
    if (serve_mode) {
        std::cerr << "SERVE_READY" << std::endl;  // model warm; host may start sending requests
        std::string header;
        while (std::getline(std::cin, header)) {
            if (header.empty()) continue;
            int rq_max = 256, rq_topk = 40, rq_usehist = 0;
            float rq_temp = 0.7f, rq_topp = 0.95f, rq_rep = 1.1f;
            unsigned long rq_sysn = 0, rq_promptn = 0;
            if (std::sscanf(header.c_str(), "GEN %d %f %d %f %f %lu %lu %d",
                            &rq_max, &rq_temp, &rq_topk, &rq_topp, &rq_rep,
                            &rq_sysn, &rq_promptn, &rq_usehist) != 8) {
                std::cerr << "serve: bad request header: " << header << std::endl;
                std::cout << '\x1e' << std::flush;  // keep the host's reader unblocked
                continue;
            }
            std::string rq_system(rq_sysn, '\0');
            if (rq_sysn) std::cin.read(&rq_system[0], (std::streamsize)rq_sysn);
            std::string rq_prompt(rq_promptn, '\0');
            if (rq_promptn) std::cin.read(&rq_prompt[0], (std::streamsize)rq_promptn);
            if (!std::cin) break;  // stream closed mid-request → exit

            // SmolLM2 ChatML template (IM_START=1, IM_END=2) — identical to the one-shot --chat path.
            std::vector<int> ids;
            constexpr int IM_START = 1, IM_END = 2;
            auto add = [&](const std::string& s){ auto e = tokenizer.encode(s); ids.insert(ids.end(), e.begin(), e.end()); };
            if (!rq_system.empty()) { ids.push_back(IM_START); add("system\n" + rq_system); ids.push_back(IM_END); add("\n"); }
            if (rq_usehist) for (const auto& t : load_history("history.bin")) {
                ids.push_back(IM_START); add(std::string(t.role == 'U' ? "user" : "assistant") + "\n" + t.content); ids.push_back(IM_END); add("\n");
            }
            ids.push_back(IM_START); add("user\n" + rq_prompt); ids.push_back(IM_END); add("\n");
            ids.push_back(IM_START); add("assistant\n");

            SamplerConfig sc;
            sc.temperature = rq_temp; sc.top_k = rq_topk; sc.top_p = rq_topp;
            sc.repetition_penalty = rq_rep; sc.eos_token_id = IM_END;

            // Stream ONLY the reply (chat): stream_buf starts empty (mirrors the one-shot chat path),
            // accumulating generated tokens; the per-token callback emits the decode delta. We also time
            // ttft/decode so the serve path emits the SAME BENCHMARK lines as one-shot (consistent metrics).
            std::vector<int32_t> stream_buf;
            size_t streamed_chars = 0;
            const size_t prompt_toks = ids.size();
            const auto t_req = std::chrono::steady_clock::now();
            std::chrono::steady_clock::time_point t_first;
            bool got_first = false; int gen_n = 0;
            Model::TokenCallback on_token = [&](int32_t t) {
                if (!got_first) { got_first = true; t_first = std::chrono::steady_clock::now(); }
                ++gen_n;
                stream_buf.push_back(t);
                std::string text = tokenizer.decode(stream_buf);
                if (text.size() > streamed_chars) {
                    std::cout << text.substr(streamed_chars) << std::flush;
                    streamed_chars = text.size();
                }
            };
            nnopt_prof::reset();
            model.generate(ids, rq_max, sc, on_token);
            const auto t_end = std::chrono::steady_clock::now();
            nnopt_prof::dump(cl_ctx.queue());  // no-op unless profiling is on
            // Per-reply BENCHMARK lines on stderr (parsed by the host) BEFORE the 0x1E sentinel, so warm
            // replies report the same prefill/ttft/decode metrics as the one-shot path.
            auto secs = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b){
                return std::chrono::duration<double>(b - a).count(); };
            const double ttft = got_first ? secs(t_req, t_first) : 0.0;
            const double dec_s = got_first ? secs(t_first, t_end) : 0.0;
            if (ttft > 0.0) {
                GpuPacer::get().end("prompt");   // pieces since the last report, and the longest
                std::cerr << "BENCHMARK time_to_first_token_sec: " << ttft << "\n";
                std::cerr << "BENCHMARK prefill_tokens_per_sec: " << (prompt_toks / ttft) << "\n";
            }
            if (dec_s > 0.0 && gen_n > 1)
                std::cerr << "BENCHMARK decode_tokens_per_sec: " << ((gen_n - 1) / dec_s) << "\n";
            std::cerr << std::flush;
            std::cout << '\x1e' << std::flush;  // end-of-reply sentinel
        }
        return 0;
    }

    // Baseline benchmark instrumentation (emits BENCHMARK <key>: <value>
    // lines on stderr; parsed by runUtils.ts parseInferenceMetrics).
    //   inference_start = BEFORE tokenize  — TTFT numerator (matches vLLM / MLPerf / llama-bench:
    //                     TTFT is inclusive of tokenization, prefill, and first-token sampling;
    //                     exclusive of model load / OpenCL init, which are amortized setup).
    //   prefill_start   = right before model.generate() — bounds the forward-pass on the prompt
    //                     (llama-bench 'pp' convention: pure compute throughput, excludes tokenize).
    //   first_token     = stamped by NNOPT_BENCH_FIRST_TOKEN() inside generate(), immediately
    //                     after the first sampled token is appended — do NOT remove the macro
    //                     call from generate() or prefill/decode split collapses to -1.
    BenchmarkTimer& bench = BenchmarkTimer::instance();
    bench.mark_inference_start();

    // Get input token IDs: from file (bypass tokenizer) or by encoding prompt
    std::vector<int> input_ids;
    if (!token_ids_file.empty()) {
        input_ids = load_token_ids_from_file(token_ids_file);
        if (input_ids.empty()) {
            std::cerr << "Failed to load token IDs from " << token_ids_file << std::endl;
            return 1;
        }
        std::cerr << "Loaded " << input_ids.size() << " token IDs from file (tokenizer bypass)" << std::endl;
    } else if (chat_mode) {
        // SmolLM2-Instruct ChatML template (HF tokenizer chat_template). Each turn is
        //   <|im_start|>{role}\n{content}<|im_end|>\n
        // <|im_start|>/<|im_end|> go in as raw IDs (BPE treats them as substrings);
        // role labels + content go through encode(). The full conversation is:
        //   [system?] + [prior turns from --history] + [current user] + assistant opener
        // The binary streams only the assistant's reply (no template echo), so the
        // host needs no marker stripping — robust for any number of turns.
        constexpr int IM_START = 1;  // <|im_start|>
        constexpr int IM_END   = 2;  // <|im_end|>
        auto append_text = [&](const std::string& s) {
            auto ids = tokenizer.encode(s);
            input_ids.insert(input_ids.end(), ids.begin(), ids.end());
        };
        auto append_turn = [&](const std::string& role, const std::string& content) {
            input_ids.push_back(IM_START); append_text(role + "\n" + content); input_ids.push_back(IM_END);
            append_text("\n");
        };
        if (!system_prompt.empty()) append_turn("system", system_prompt);
        for (const auto& t : load_history(history_file))
            append_turn(t.role == 'U' ? "user" : "assistant", t.content);
        append_turn("user", prompt);
        // assistant opener — the model continues from here: <|im_start|>assistant\n
        input_ids.push_back(IM_START); append_text("assistant\n");
        // Stop generation at <|im_end|> (the assistant's turn-end marker).
        sampler_config.eos_token_id = IM_END;
    } else {
        input_ids = tokenizer.encode(prompt);
        // Dump encode result so FinalizePort can diff C++ tokenizer output
        // against Python's reference_tokens.json.input_ids. Piggybacks on the
        // layer_dumps/ pull plumbing — no extra infrastructure. Written only
        // on the encode path (never with --token-ids).
        {
#ifdef _WIN32
            (void)system("mkdir layer_dumps 2> NUL");
#else
            (void)system("mkdir -p layer_dumps");
#endif
            FILE* tfe = fopen("layer_dumps/tokenizer_encode.json", "w");
            if (tfe) {
                fputs("{\n  \"ids\": [", tfe);
                for (size_t i = 0; i < input_ids.size(); i++) {
                    if (i > 0) fputs(", ", tfe);
                    fprintf(tfe, "%d", input_ids[i]);
                }
                fputs("],\n  \"prompt\": \"", tfe);
                for (char c : prompt) {
                    switch (c) {
                        case '"':  fputs("\\\"", tfe); break;
                        case '\\': fputs("\\\\", tfe); break;
                        case '\n': fputs("\\n", tfe);  break;
                        case '\r': fputs("\\r", tfe);  break;
                        case '\t': fputs("\\t", tfe);  break;
                        default:
                            if ((unsigned char)c < 0x20) fprintf(tfe, "\\u%04x", c);
                            else fputc(c, tfe);
                    }
                }
                fputs("\"\n}\n", tfe);
                fclose(tfe);
            }
        }
    }
    std::cerr << "Input tokens: " << input_ids.size() << " [";
    for (size_t i = 0; i < std::min(input_ids.size(), (size_t)15); i++) {
        if (i > 0) std::cerr << ", ";
        std::cerr << input_ids[i];
    }
    if (input_ids.size() > 15) std::cerr << ", ...";
    std::cerr << "]" << std::endl;
    std::cerr << "Sampling: temp=" << sampler_config.temperature
              << " top_k=" << sampler_config.top_k
              << " top_p=" << sampler_config.top_p
              << " rep_penalty=" << sampler_config.repetition_penalty
              << " eos=" << sampler_config.eos_token_id << std::endl;

#ifdef NNOPT_DEBUG
    // EMBEDDING_VERIFY: host-side wte readback for input_ids[0]. Bypasses the
    // embedding kernel and the LAYER_CHECK readback path, so the printed values
    // come strictly from the weight upload. Compare to
    // reference/layers/embedding_wte_output.bin first 8 floats:
    //   - match  -> bug is in the embedding kernel or LAYER_CHECK dump path
    //   - differ -> bug is in weight selection/upload (wrong meta, wrong dtype,
    //               wrong row stride). Check meta.dtype, model.fp16.bin vs model.bin.
    if (!input_ids.empty()) {
        const char* embed_key_candidates[] = {
            "backbone.embeddings.weight",
            "transformer.wte.weight",
            "model.embed_tokens.weight",
            "embed_tokens.weight",
            "tok_embeddings.weight",
        };
        cl_mem wte_buf = nullptr;
        const char* wte_key = nullptr;
        for (const char* k : embed_key_candidates) {
            wte_buf = weights.get_buffer(k, true);
            if (wte_buf) { wte_key = k; break; }
        }
        if (wte_buf) {
            const int tok = input_ids[0];
            const int n = 8;
            const size_t hsz = (size_t)MODEL_CONFIG::HIDDEN_SIZE;
#ifdef NNOPT_USE_FP16
            const size_t row_off = (size_t)tok * hsz * 2;
            std::vector<uint16_t> raw(n);
            cl_int e = clEnqueueReadBuffer(cl_ctx.queue(), wte_buf, CL_TRUE,
                row_off, (size_t)n * 2, raw.data(), 0, nullptr, nullptr);
            if (e == CL_SUCCESS) {
                fprintf(stderr, "EMBEDDING_VERIFY key=%s token=%d first%d:", wte_key, tok, n);
                for (int i = 0; i < n; i++)
                    fprintf(stderr, " %.4f", _nnopt_dbg_f16_to_f32(raw[i]));
                fprintf(stderr, "\n");
            } else {
                fprintf(stderr, "EMBEDDING_VERIFY: clEnqueueReadBuffer failed err=%d\n", e);
            }
#else
            const size_t row_off = (size_t)tok * hsz * 4;
            std::vector<float> raw(n);
            cl_int e = clEnqueueReadBuffer(cl_ctx.queue(), wte_buf, CL_TRUE,
                row_off, (size_t)n * 4, raw.data(), 0, nullptr, nullptr);
            if (e == CL_SUCCESS) {
                fprintf(stderr, "EMBEDDING_VERIFY key=%s token=%d first%d:", wte_key, tok, n);
                for (int i = 0; i < n; i++) fprintf(stderr, " %.4f", raw[i]);
                fprintf(stderr, "\n");
            } else {
                fprintf(stderr, "EMBEDDING_VERIFY: clEnqueueReadBuffer failed err=%d\n", e);
            }
#endif
            fflush(stderr);
        } else {
            fprintf(stderr, "EMBEDDING_VERIFY: no embedding weight key matched any of the common candidates\n");
            fflush(stderr);
        }
    }
#endif

    // Generate
    NNOPT_CHECKPOINT("starting generation");

    // Prefill clock starts now — excludes tokenize (see comment block above the
    // mark_inference_start() call for the full metric contract).
    bench.mark_prefill_start();
    nnopt_prof::reset();  // start fresh — capture only generate() kernel time

    // Streaming: print each token as soon as it's produced. Disabled by setting
    // NNOPT_NO_STREAM=1 in the run env (benchmark runs — saves ~10 µs/token of
    // host work in the cumulative-decode path). When off, the full text is
    // printed once at the end (legacy behavior).
    //
    // The lambda decodes the cumulative buffer of generated tokens then prints
    // only the suffix — this is the universal pattern that handles both BPE
    // and SentencePiece tokenizers without per-token decoding artifacts (BPE
    // multi-byte sequences, SentencePiece "▁" prefixes, ChatML wrappers).
    const bool stream_enabled = []() {
        const char* e = std::getenv("NNOPT_NO_STREAM");
        return !(e && *e && *e != '0');
    }();
    std::vector<int32_t> stream_buf;
    size_t streamed_chars = 0;
    Model::TokenCallback on_token = nullptr;
    if (tokenizer_ok && stream_enabled) {
        // Non-chat (raw completion): echo the decoded prompt so the user sees their
        // input before the continuation. Chat mode streams ONLY the reply (stream_buf
        // starts empty, no echo) — the host shows the user's message itself, which
        // keeps multi-turn robust (no template echo to disambiguate across turns).
        if (!chat_mode) {
            stream_buf.assign(input_ids.begin(), input_ids.end());
            std::string text = tokenizer.decode(stream_buf);
            std::fputs(text.c_str(), stdout);
            std::fflush(stdout);
            streamed_chars = text.size();
        }
        on_token = [&](int32_t t) {
            stream_buf.push_back(t);
            std::string text = tokenizer.decode(stream_buf);
            if (text.size() > streamed_chars) {
                std::fputs(text.c_str() + streamed_chars, stdout);
                std::fflush(stdout);
                streamed_chars = text.size();
            }
        };
    }

    auto output_ids = model.generate(input_ids, max_tokens, sampler_config, on_token);
    nnopt_prof::dump(cl_ctx.queue());  // no-op unless NNOPT_PROFILE=1
    if (on_token) {
        std::fputc('\n', stdout);
        std::fflush(stdout);
    }
    bench.mark_end();
    int gen_tokens = output_ids.size() - input_ids.size();
    NNOPT_CHECKPOINT("generation complete");

    // Per-token id stderr trace — gated so benchmark runs (≥10 tok/s) don't
    // pay the per-token syscall cost. Enable with NNOPT_DEBUG_LAYERS=1 when
    // diagnosing token-id mismatches against the reference run.
    {
        const char* env = std::getenv("NNOPT_DEBUG_LAYERS");
        if (env != nullptr && env[0] != '0') {
            for (size_t i = input_ids.size(); i < output_ids.size(); ++i) {
                fprintf(stderr, "Generated token: %d\n", output_ids[i]);
            }
        }
    }

    // Decode and print (skipped if we already streamed).
    if (tokenizer_ok && !on_token) {
        std::string output = tokenizer.decode(output_ids);
        std::cout << output << std::endl;
    } else if (!tokenizer_ok) {
        // No tokenizer -- print raw token IDs
        std::cout << "Token IDs: ";
        for (size_t i = 0; i < output_ids.size(); ++i) {
            if (i > 0) std::cout << " ";
            std::cout << output_ids[i];
        }
        std::cout << std::endl;
    }

    // Structured baseline metrics for FinalizePort / README generation.
    bench.print_summary((int)input_ids.size(), gen_tokens);

    return 0;
}
