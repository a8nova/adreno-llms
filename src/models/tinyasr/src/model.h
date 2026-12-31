// TinyASR's network on the GPU: fbank, Conv2dSubsampling, the Zipformer2 or Zapformer encoder (one pass over the clip), the
// decoder (stateless, or with an LSTM) and joiner, and the beam search. Follows train/zapformer_v10 of
// TelegramMessenger/TinyASR.
#pragma once
#include "linear.h"

struct ConvMod { Lin in, out; cl_mem cw, cb, kw, kb, scl; };
struct Layer {
    Lin aw_in, aw_pos, ff1i, ff1o, ff2i, ff2o, ff3i, ff3o, na_in, na_out, sa1_in, sa1_out, sa2_in, sa2_out;
    ConvMod cm1, cm2;
    cl_mem norm_b, byp, byp_mid;
    float norm_scale;
    cl_mem pos = nullptr;   // aw_pos applied to the position encoding of every distance up to pos_T - 1
    int pos_T = 0;
    cl_mem past[6] = {};    // live: attention in_proj, nonlin_attention's and both self_attns' values, inputs of both convs
};
// Zapformer. A layer without a conv module has no second feed-forward module either.
struct ZapLayer {
    Lin qkp, rel, vg, out, ff1i, ff1o, ff2i, ff2o, ci, co;
    cl_mem attn_mean, conv_mean, dw;
    std::vector<float> s;   // in_norm scale, eps; norm scale, offset, ballast rms, ballast frames
    cl_mem pos = nullptr;
    int pos_T = 0;
    cl_mem past[3] = {};    // live: qkp, attention values, conv input
    cl_mem sums[3] = {};    // live: of the values, of the conv input (both per channel), of the energy
};
struct Stack {
    int dim, ds, heads, ck;
    std::vector<Layer> layers;
    cl_mem ds_w = nullptr, comb = nullptr;
    std::vector<ZapLayer> zap;
    Lin proj, proj_t;
    std::vector<float> scales;
    int at = 0;             // live: the row of the layers' `past` buffers where the next chunk goes
};

struct TinyAsr {
    Weights w;
    std::vector<std::string> langs, pieces;
    // the output layer cut down to the tokens a language may use; the last entry has them all (no language given)
    // and the decoder projection, whose bias holds the language's lang_dec vector. n tokens, then nd durations.
    struct Vocab { Lin out, dec; cl_mem ids; int n; };
    std::vector<Vocab> vocabs;
    int V = 0, beam = 4, ctx = 2, nd = 0, nd_rows = 0, nd_parts = 1;
    bool lstm = false, zap = false;   // zap: the zapformer encoder, else zipformer2
    int k2 = 0;                       // taps of the decoder's second conv
    // kernels
    Kernel fb_frame, fft_first, fft_pass, fb_mel, conv_first, patches, dwconv7x7, embed_reshape, bias_norm, attn_scores, softmax_rows, attn_apply,
        glu_tanh, glu_sigmoid, dwconv1d, bypass, downsample, upsample_bypass, copy_cols, add_row, rms_norm, dwconv_causal, block_sum, mean_gate,
        layer_energy, energy_scale, layer_out, stack_in, dec_conv, glu_silu, lstm_in, lstm_cell, pick_rows, topk, beam_step;
    size_t topk_wg = 64;
    // weights
    cl_mem fb_win, fb_tw, fb_bank, fb_rng, cw0, cb0, dww, dwb, emb_norm_b, lang_embed, out_ds_w, dec_emb, dec_emb_s, dec_conv_w, dec_dw = nullptr, dec_db = nullptr;
    Lin conv2, conv3, pw1, pw2, emb_out, enc_proj, dec_proj, out_lin, lstm_gates, dec_in2;
    float emb_norm_scale;
    std::vector<float> out_norm;      // zapformer: scale, eps
    std::vector<Stack> st;

    // ------------------------------------------------------------ setup
    void load(const std::string& weights, const std::string& kernels) {
        w.load(weights);
        zap = w.num("arch", 0) == 1;
        const bool emb8 = w.at("decoder.embedding.weight").bits == 8;
        const std::string qd = " -DQD=" + std::to_string(w.num("query_head_dim.0")) + (emb8 ? " -DEMB8" : "");
        g_lin_src = read_file(kernels + "/linear.cl");
        const std::string ops = read_file(kernels + "/ops.cl");
        topk_wg = 256;
        while (topk_wg > g_max_wg || topk_wg * 36 > dev_num(CL_DEVICE_LOCAL_MEM_SIZE)) topk_wg /= 2;
        for (;; topk_wg /= 2) {   // the limit of a kernel can be lower than the device's
            cl_program p = build(ops, "-DWG=" + std::to_string(topk_wg) + qd, topk_wg == 1);
            if (!p) continue;
            topk = kern(p, "topk4");
            if (topk.max_wg < topk_wg && topk_wg > 1) continue;
#define K_(n) n = kern(p, #n)
            K_(fb_frame); K_(fft_first); K_(fft_pass); K_(fb_mel); K_(conv_first); K_(patches); K_(dwconv7x7); K_(embed_reshape); K_(bias_norm); K_(attn_scores);
            K_(softmax_rows); K_(attn_apply); K_(glu_tanh); K_(glu_sigmoid); K_(dwconv1d); K_(bypass); K_(downsample);
            K_(upsample_bypass); K_(copy_cols); K_(add_row); K_(dec_conv);
            K_(rms_norm); K_(dwconv_causal); K_(block_sum); K_(mean_gate); K_(layer_energy); K_(energy_scale); K_(layer_out); K_(stack_in); K_(glu_silu);
            K_(lstm_in); K_(lstm_cell); K_(pick_rows); K_(beam_step);
#undef K_
            break;
        }
        load_tokens(weights);
        fbank_tables();
        cw0 = w.get("encoder_embed.conv.0.weight");
        cb0 = w.get("encoder_embed.conv.0.bias");
        conv2 = zap ? conv_as_lin("encoder_embed.conv.3", 16, 64) : conv_as_lin("encoder_embed.conv.4", 8, 32);
        conv3 = zap ? conv_as_lin("encoder_embed.conv.5", 64, 128) : conv_as_lin("encoder_embed.conv.7", 32, 128);
        dww = transposed("encoder_embed.convnext.depthwise_conv.weight", 128, 49);
        dwb = w.get("encoder_embed.convnext.depthwise_conv.bias");
        pw1 = lin(w, "encoder_embed.convnext.pointwise_conv1");
        pw2 = lin(w, "encoder_embed.convnext.pointwise_conv2");
        emb_out = lin(w, "encoder_embed.out");
        if (!zap) {
            emb_norm_b = w.get("encoder_embed.out_norm.bias");
            emb_norm_scale = expf(w.cpu("encoder_embed.out_norm.log_scale")[0]);
        }
        lang_embed = w.get("lang_embed.weight");
        st.resize(w.num("n_stacks"));
        for (int s = 0; s < (int)st.size(); s++) zap ? load_zap_stack(s) : load_stack(s);
        if (zap) out_norm = w.cpu("encoder.out_norm.host");
        else if (st.size() != 6) DIE("unsupported model configuration");
        else out_ds_w = softmaxed("encoder.downsample_output.bias");
        dec_emb = w.get("decoder.embedding.weight");
        dec_emb_s = emb8 ? w.get("decoder.embedding.weight.scale") : dec_emb;
        ctx = w.num("context");
        chunk = w.num("chunk");
        left = w.num("left_context");
        k2 = w.num("dec_conv2_k", 0);
        nd = w.num("durations", 0);
        nd_parts = w.num("duration_parts", 1);
        nd_rows = (nd * nd_parts + 3) / 4 * 4;
        lstm = w.num("lstm", 0);
        if (lstm) lstm_gates = lin(w, "decoder.lstm");
        dec_conv_w = dec_conv_weights("decoder.conv.weight", k1());
        if (k2) {
            dec_dw = w.get("decoder.conv2_dw.weight");
            dec_db = w.get("decoder.conv2_dw.bias");
            dec_in2 = lin(w, "decoder.conv2_in");
        }
        enc_proj = lin(w, "joiner.encoder_proj");
        dec_proj = lin(w, "joiner.decoder_proj");
        out_lin = lin(w, "joiner.output_linear");
        make_vocabs(weights);
        if (w.num("pos_dim", 48) != 48 || ctx > 6 || w.num("blank", 0) != 0 || enc_proj.K != 512) DIE("unsupported model configuration");
        if (tune(zap ? st[2].zap[0].ff1i : st[3].layers[0].ff2i, vocabs[0].out)) check_topk();
    }
    // At the first start on a GPU: does topk4 find the same tokens as the CPU? Compilers have got it wrong.
    void check_topk() {
        const int B = 4, F = 16, N = vocabs.back().out.N, n = vocabs.back().n;
        std::vector<float> x((size_t)B * N), v(B * 4);
        std::vector<int> s(B * F, 0), id(B * 4), o(n);
        for (int h = 0; h < B; h++) s[h * F + 10] = 1;
        cl_mem X = buf(x.size() * 4), S = buf(s.size() * 4, s.data()), V4 = buf(64), I4 = buf(64);
        uint32_t seed = 7;
        for (int round = 0; round < 32; round++) {
            for (float& y : x) { seed = seed * 1664525u + 1013904223u; y = (float)(seed >> 16) / 2048.0f - 16.0f; }   // with ties
            CK(clEnqueueWriteBuffer(q, X, CL_TRUE, 0, x.size() * 4, x.data(), 0, nullptr, nullptr));
            Args(topk)(X)(N)(n)(S)(V4)(I4);
            const size_t g = B * topk_wg;
            launch(topk, 1, &g, &topk_wg, false);
            CK(clEnqueueReadBuffer(q, V4, CL_TRUE, 0, 64, v.data(), 0, nullptr, nullptr));
            CK(clEnqueueReadBuffer(q, I4, CL_TRUE, 0, 64, id.data(), 0, nullptr, nullptr));
            for (int h = 0; h < B; h++) {
                const float* y = &x[(size_t)h * N];
                double sum = 0;
                for (int i = 0; i < n; i++) { o[i] = i; sum += exp((double)y[i]); }
                std::partial_sort(o.begin(), o.begin() + 4, o.end(), [&](int a, int b) { return y[a] > y[b] || (y[a] == y[b] && a < b); });
                for (int j = 0; j < 4; j++)
                    if (id[h * 4 + j] != o[j] || fabs(v[h * 4 + j] - (y[o[j]] - log(sum))) > 1e-3) {
                        if (!g_cache_dir.empty()) unlink((g_cache_dir + "/tune.txt").c_str());   // so that the next start checks again
                        fprintf(stderr, "error: this GPU gives wrong results for the search\n");
                        exit(3);
                    }
            }
        }
        for (cl_mem m : {X, S, V4, I4}) clReleaseMemObject(m);
    }
    int k1() const { return k2 ? ctx - k2 + 1 : ctx; }   // taps of the decoder's first conv

    // 3x3 conv weights [out/4][in][9][4] as a matrix over patches [3][3][in], packed like the other matrices
    Lin conv_as_lin(const std::string& n, int in, int out) {
        const int K = 9 * in;
        const std::vector<float> a = read_back<float>(w.get(n + ".weight"), (size_t)K * out);
        std::vector<float> b(a.size());
        for (int o = 0; o < out; o++)
            for (int t = 0; t < 9; t++)
                for (int c = 0; c < in; c++) b[(size_t)o * K + t * in + c] = a[(((size_t)(o / 4) * in + c) * 9 + t) * 4 + o % 4];
        Lin l = lin_fp16(b, out, K);
        l.b = w.get(n + ".bias");
        return l;
    }

    cl_mem transposed(const std::string& n, int rows, int cols) {
        std::vector<float> a((size_t)rows * cols), b(a.size());
        CK(clEnqueueReadBuffer(q, w.get(n), CL_TRUE, 0, a.size() * 4, a.data(), 0, nullptr, nullptr));
        for (int i = 0; i < rows; i++) for (int j = 0; j < cols; j++) b[(size_t)j * rows + i] = a[(size_t)i * cols + j];
        return buf(b.size() * 4, b.data());
    }

    // Conv1d(C, C, k, groups = C / 4) weights [C][4][k] as [C/4][k][4 inputs][4 channels]
    cl_mem dec_conv_weights(const std::string& n, int k) {
        const Weights::T& t = w.at(n);
        const int C = (int)(t.bytes / 16 / k);
        std::vector<float> a((size_t)C * 4 * k), b(a.size());
        CK(clEnqueueReadBuffer(q, t.m, CL_TRUE, 0, a.size() * 4, a.data(), 0, nullptr, nullptr));
        for (int c = 0; c < C; c++) for (int i = 0; i < 4; i++) for (int j = 0; j < k; j++) b[(((size_t)(c / 4) * k + j) * 4 + i) * 4 + c % 4] = a[((size_t)c * 4 + i) * k + j];
        return buf(b.size() * 4, b.data());
    }

    // The original adds -1e4 to the scores of the other languages' tokens, which makes their probability exactly 0 in
    // fp32. Leaving them out of the output layer gives the same sums with a part of the work. The last rows of the
    // output layer score the durations.
    void make_vocabs(const std::string& dir) {
        const std::string mask = read_file(dir + "/mask.bin");
        const int R = out_lin.N, NL = (int)langs.size();
        if (R != V + nd_rows) DIE("the output layer does not match the vocabulary");
        const std::vector<float> b = read_back<float>(out_lin.b, R);
        std::vector<float> db;
        if (w.t.count("lang_dec.bias")) {   // [languages][J], made by the converter
            db.resize((size_t)NL * dec_proj.N);
            CK(clEnqueueReadBuffer(q, w.get("lang_dec.bias"), CL_TRUE, 0, db.size() * 4, db.data(), 0, nullptr, nullptr));
        }
        std::vector<std::vector<int>> sets;
        for (int l = 0; l <= NL; l++) {
            std::vector<int> ids;
            for (int v = 0; v < V; v++) if (l == NL || mask[(size_t)l * V + v]) ids.push_back(v);
            if (ids.empty() || ids[0] != 0) DIE("mask.bin: unsupported token set");
            Vocab o;
            o.out = out_lin;
            const size_t same = std::find(sets.begin(), sets.end(), ids) - sets.begin();
            sets.push_back(ids);
            if (same < vocabs.size()) {
                o = vocabs[same];
            } else {
                const int real = (int)ids.size();
                ids.resize((real + 3) / 4 * 4, 0);   // filled up with tokens that never win
                const int n = o.n = (int)ids.size(), N = n + nd_rows;
                o.ids = buf(ids.size() * 4, ids.data());
                if (n != V) {
                    std::vector<float> cb(N);
                    std::vector<int> rows(N);
                    for (int i = 0; i < N; i++) {
                        rows[i] = i < real ? ids[i] : i < n ? -1 : V + i - n;
                        cb[i] = rows[i] < 0 ? -1e30f : b[rows[i]];
                    }
                    o.out = lin_rows(out_lin, rows);
                    o.out.b = buf(cb.size() * 4, cb.data());
                }
            }
            o.dec = dec_proj;
            if (l < NL && !db.empty()) o.dec.b = buf((size_t)dec_proj.N * 4, &db[(size_t)l * dec_proj.N]);
            vocabs.push_back(o);
        }
    }

    cl_mem softmaxed(const std::string& n) {
        std::vector<float> v = w.cpu(n);
        const float mx = *std::max_element(v.begin(), v.end());
        float s = 0;
        for (float& x : v) s += x = expf(x - mx);
        for (float& x : v) x /= s;
        return buf(v.size() * 4, v.data());
    }

    void load_stack(int s) {
        Stack& S = st[s];
        const std::string i = "." + std::to_string(s), e = "encoder.encoders" + i;
        S.dim = w.num("encoder_dim" + i);
        S.ds = w.num("downsampling_factor" + i);
        S.heads = w.num("num_heads" + i);
        S.ck = w.num("cnn_module_kernel" + i);
        if (w.num("query_head_dim" + i) != 32 || w.num("pos_head_dim" + i) != 4 || w.num("value_head_dim" + i) % 4) DIE("unsupported attention sizes");
        if (S.ds > 1) {
            S.ds_w = softmaxed(e + ".downsample.bias");
            S.comb = w.get(e + ".out_combiner.bypass_scale");
        }
        for (int l = 0; l < w.num("num_encoder_layers" + i); l++) {
            const std::string p = e + (S.ds > 1 ? ".encoder" : "") + ".layers." + std::to_string(l) + ".";
            Layer L;
            L.aw_in = lin(w, p + "self_attn_weights.in_proj");
            L.aw_pos = lin_no_bias(w, p + "self_attn_weights.linear_pos.weight", S.heads * 4);
            L.ff1i = lin(w, p + "feed_forward1.in_proj"); L.ff1o = lin(w, p + "feed_forward1.out_proj");
            L.ff2i = lin(w, p + "feed_forward2.in_proj"); L.ff2o = lin(w, p + "feed_forward2.out_proj");
            L.ff3i = lin(w, p + "feed_forward3.in_proj"); L.ff3o = lin(w, p + "feed_forward3.out_proj");
            L.na_in = lin(w, p + "nonlin_attention.in_proj"); L.na_out = lin(w, p + "nonlin_attention.out_proj");
            L.sa1_in = lin(w, p + "self_attn1.in_proj"); L.sa1_out = lin(w, p + "self_attn1.out_proj");
            L.sa2_in = lin(w, p + "self_attn2.in_proj"); L.sa2_out = lin(w, p + "self_attn2.out_proj");
            for (int c = 0; c < 2; c++) {
                const std::string cp = p + "conv_module" + std::to_string(c + 1) + ".", d = cp + "depthwise_conv.";
                ConvMod& m = c ? L.cm2 : L.cm1;
                m.in = lin(w, cp + "in_proj");
                m.out = lin(w, cp + "out_proj");
                m.cw = w.get(d + "causal_conv.weight");
                m.cb = w.get(d + "causal_conv.bias");
                m.kw = w.get(d + "chunkwise_conv.weight");
                m.kb = w.get(d + "chunkwise_conv.bias");
                m.scl = w.get(d + "chunkwise_conv_scale");
            }
            L.norm_b = w.get(p + "norm.bias");
            L.norm_scale = expf(w.cpu(p + "norm.log_scale")[0]);
            L.byp = w.get(p + "bypass.bypass_scale");
            L.byp_mid = w.get(p + "bypass_mid.bypass_scale");
            S.layers.push_back(L);
        }
    }

    void load_zap_stack(int s) {
        Stack& S = st[s];
        const std::string i = "." + std::to_string(s), e = "encoder.encoders" + i;
        S.dim = w.num("encoder_dim" + i);
        S.ds = w.num("downsampling_factor" + i);
        S.heads = w.num("num_heads" + i);
        S.ck = w.num("cnn_module_kernel" + i);
        if (w.num("query_head_dim" + i) != w.num("query_head_dim.0") || w.num("pos_head_dim" + i) != 4 || w.num("value_head_dim" + i) % 4) DIE("unsupported attention sizes");
        S.proj = lin_no_bias(w, e + ".proj.weight", S.dim);
        const std::vector<float> a = dense(S.proj);
        std::vector<float> at(a.size());
        for (int n = 0; n < S.proj.N; n++) for (int k = 0; k < S.proj.K; k++) at[(size_t)k * S.proj.N + n] = a[(size_t)n * S.proj.K + k];
        S.proj_t = lin_fp16(at, S.proj.K, S.proj.N);
        S.scales = w.cpu(e + ".scales.host");   // input_scale, then residual_scales
        for (int l = 0; l < w.num("num_encoder_layers" + i); l++) {
            const std::string p = e + ".layers." + std::to_string(l) + ".", a = p + "self_attn.";
            ZapLayer L;
            L.s = w.cpu(p + "scales.host");
            L.ff1i = lin(w, p + "feed_forward1.in_proj"); L.ff1o = lin(w, p + "feed_forward1.out_proj");
            L.qkp = lin(w, a + "qkp_in_proj"); L.vg = lin(w, a + "vg_in_proj"); L.out = lin(w, a + "out_proj");
            L.rel = lin_no_bias(w, a + "rel_pos.weight", S.heads * 4);
            L.attn_mean = w.get(a + "weighted_mean.weights");
            if (S.ck) {
                L.ff2i = lin(w, p + "feed_forward2.in_proj"); L.ff2o = lin(w, p + "feed_forward2.out_proj");
                L.ci = lin(w, p + "conv_module.in_proj"); L.co = lin(w, p + "conv_module.out_proj");
                L.dw = w.get(p + "conv_module.depthwise_conv.weight");
                L.conv_mean = w.get(p + "conv_module.weighted_mean.weights");
            }
            S.zap.push_back(L);
        }
    }

    void load_tokens(const std::string& dir) {
        const std::string t = read_file(dir + "/tokens.bin"), m = read_file(dir + "/mask.bin");
        V = w.num("vocab");
        size_t p = 4;
        while (p + 4 <= t.size()) {
            uint32_t n;
            memcpy(&n, &t[p], 4);
            pieces.push_back(t.substr(p + 4, n));
            p += 4 + n;
        }
        std::string l = w.cfg["langs"];
        for (size_t a = 0; a <= l.size();) {
            const size_t b = std::min(l.find(',', a), l.size());
            langs.push_back(l.substr(a, b - a));
            a = b + 1;
        }
        if ((int)pieces.size() != V || m.size() != langs.size() * V) DIE("tokens.bin or mask.bin does not match the model");
    }

    // lhotse / torchaudio get_mel_banks: 80 banks, 20 to 7600 Hz, 512-point FFT; povey window; FFT table
    void fbank_tables() {
        std::vector<float> win(400), tw(2 * 512), mb(80 * 256, 0.0f);
        for (int i = 0; i < 400; i++) win[i] = (float)pow(0.5 - 0.5 * cos(2 * M_PI * i / 399), 0.85);
        for (int k = 0; k < 512; k++) {
            tw[2 * k] = (float)cos(2 * M_PI * k / 512);
            tw[2 * k + 1] = (float)-sin(2 * M_PI * k / 512);
        }
        auto mel = [](double f) { return 1127.0 * log(1.0 + f / 700.0); };
        const double lo = mel(20), d = (mel(7600) - lo) / 81;
        std::vector<int> rng(160);
        for (int b = 0; b < 80; b++) {
            const float left = (float)(lo + b * d), mid = (float)(lo + (b + 1) * d), right = (float)(lo + (b + 2) * d);
            int first = 256, last = 0;
            for (int i = 0; i < 256; i++) {
                const float m = (float)mel(31.25 * i), v = std::min((m - left) / (mid - left), (right - m) / (right - mid));
                if (v <= 0) continue;
                mb[b * 256 + i] = v;
                first = std::min(first, i);
                last = i + 1;
            }
            rng[2 * b] = std::min(first, last);
            rng[2 * b + 1] = last;
        }
        fb_win = buf(win.size() * 4, win.data());
        fb_tw = buf(tw.size() * 4, tw.data());
        fb_bank = buf(mb.size() * 4, mb.data());
        fb_rng = buf(rng.size() * 4, rng.data());
    }

    // ------------------------------------------------------------ encoder
    // The position scores of a layer depend only on the distance j - i, so each layer keeps a table for the distances
    // -(Tm - 1) .. Tm - 1, made again only when a longer clip comes. Tm - 1 is its middle row.
    // zipformer.py CompactRelPositionalEncoding, the row of 48 for distance x
    static void pos_row(float x, float* o) {
        const int E = 48;
        const float cl = (float)sqrt((double)E), ls = (float)(E / (2.0 * M_PI));
        const float sg = x > 0 ? 1.f : x < 0 ? -1.f : 0.f, a = atanf(cl * sg * (logf(fabsf(x) + cl) - logf(cl)) / ls);
        for (int k = 0; k < E / 2; k++) {
            o[2 * k] = cosf(a * (k + 1));
            o[2 * k + 1] = sinf(a * (k + 1));
        }
        o[E - 1] = 1.0f;
    }
    // zapformer.py compute_angular_freq_basis_triangular(scale=False), the row of 64 cosine and 64 sine parts for t
    static void pos_row_zap(double t, float* o) {
        const int F = 64;
        static std::vector<double> f;
        if (f.empty()) {
            const double low = 0.001, a = log(low), b = log(1 + low);
            for (int i = 0; i < F; i++) f.push_back(i ? (double)(float)(M_PI * (exp(a + (b - a) * i / (F - 1)) - low)) : 0.0);
        }
        for (int i = 0; i < F; i++) {
            const double wl = i ? f[i] - f[i - 1] : f[1] - f[0], wr = i + 1 < F ? f[i + 1] - f[i] : f[F - 1] - f[F - 2], sc = 0.5 * (wl + wr);
            const double c = f[i] * t, r = (f[i] - wr) * t, l = (f[i] + wl) * t, t2 = t * t;
            o[i] = t == 0 ? 1.0f : (float)(((cos(c) - cos(r)) / (wr * t2) + (cos(c) - cos(l)) / (wl * t2)) / sc);
            o[F + i] = t == 0 ? 0.0f : (float)(((sin(c) - sin(r)) / (wr * t2) + (sin(c) - sin(l)) / (wl * t2)) / sc);
        }
    }
    cl_mem pos_basis = nullptr;
    int pos_Tm = 0;
    template <class L> cl_mem pos_table(L& y, const Lin& p, int T) {
        if (T > pos_Tm) {
            pos_Tm = (T + 127) / 128 * 128;
            std::vector<float> pe((size_t)(2 * pos_Tm - 1) * p.K);
            for (int r = 0; r < 2 * pos_Tm - 1; r++) zap ? pos_row_zap(r - (pos_Tm - 1), &pe[(size_t)r * p.K]) : pos_row((float)(r - (pos_Tm - 1)), &pe[(size_t)r * p.K]);
            if (pos_basis) clReleaseMemObject(pos_basis);
            pos_basis = buf(pe.size() * 4, pe.data());
        }
        if (T > y.pos_T) {
            if (y.pos) clReleaseMemObject(y.pos);
            y.pos_T = pos_Tm;
            y.pos = buf((size_t)(2 * pos_Tm - 1) * p.N * 4);
            linear(g_enc, pos_basis, p.K, p, y.pos, p.N, 2 * pos_Tm - 1);
        }
        return y.pos;
    }

    void copy(cl_mem S, int lds, int c0, cl_mem D, int ldd, int d0, int width, int T) {
        Args(copy_cols)(S)(lds)(c0)(D)(ldd)(d0);
        run2(copy_cols, width / 4, T);
    }

    // Zipformer2EncoderLayer.forward; x [T, D] in place
    void layer(const Stack& S, Layer& L, cl_mem x, int T, bool live) {
        const int D = S.dim, H = S.heads, hid = L.na_in.N / 3;
        const int at = live ? S.at : 0, lo = live ? std::max(0, at - left / S.ds) : 0, src = at + T - lo;   // see attn_scores in ops.cl
        auto kept = [&](Scope& s, int i, int n) { return live ? L.past[i] : s.floats((size_t)T * n); };
        Scope sc;
        cl_mem orig = sc.floats((size_t)T * D), attn = sc.floats((size_t)H * T * src);
        copy(x, D, 0, orig, D, 0, D, T);
        {
            Scope s;
            cl_mem P = pos_table(L, L.aw_pos, src), A = kept(s, 0, L.aw_in.N);
            linear(g_enc, x, D, L.aw_in, A, L.aw_in.N, T, ACT_NONE, nullptr, 0, 0, at * L.aw_in.N);
            Args(attn_scores)(A)(L.aw_in.N)(H)(at)(T)(lo)(src)(P)(L.pos_T - 1 - (src - T))(attn);
            run3(attn_scores, (src + 3) / 4, (T + 3) / 4, H);
            Args(softmax_rows)(attn)(src)(src);
            run1(softmax_rows, (size_t)H * T);
        }
        auto ff = [&](const Lin& in, const Lin& out) {
            Scope s;
            cl_mem h = s.floats((size_t)T * in.N);
            linear(g_enc, x, D, in, h, in.N, T, ACT_SWOOSHL);
            linear(g_enc, h, in.N, out, x, D, T, ACT_NONE, x, D);
        };
        auto self_attn = [&](const Lin& in, const Lin& out, int i) {
            Scope s;
            const int vd = in.N / H;
            cl_mem v = kept(s, i, in.N), o = s.floats((size_t)T * in.N);
            linear(g_enc, x, D, in, v, in.N, T, ACT_NONE, nullptr, 0, 0, at * in.N);
            Args(attn_apply)(attn)(T)(src)(v)(in.N)(lo)(vd)(o)(v)(0)(0)(0);
            run3(attn_apply, vd / 4, (T + 3) / 4, H);
            linear(g_enc, o, in.N, out, x, D, T, ACT_NONE, x, D);
        };
        auto conv = [&](const ConvMod& m, int i) {
            Scope s;
            cl_mem a = s.floats((size_t)T * 2 * D), g = kept(s, i, D), o = s.floats((size_t)T * D);
            linear(g_enc, x, D, m.in, a, 2 * D, T);
            Args(glu_sigmoid)(a)(2 * D)(D)(at)(g);
            run2(glu_sigmoid, D / 4, T);
            Args(dwconv1d)(g)(D)(at)(T)(S.ck)(m.cw)(m.cb)(m.kw)(m.kb)(m.scl)(o);
            run2(dwconv1d, D / 4, T);
            linear(g_enc, o, D, m.out, x, D, T, ACT_NONE, x, D);
        };
        ff(L.ff1i, L.ff1o);
        {   // nonlin_attention with the first head's weights
            Scope s;
            cl_mem a = s.floats((size_t)T * 3 * hid), v = kept(s, 1, hid), o = s.floats((size_t)T * hid);
            linear(g_enc, x, D, L.na_in, a, 3 * hid, T);
            Args(glu_tanh)(a)(hid)(at)(v);
            run2(glu_tanh, hid / 4, T);
            Args(attn_apply)(attn)(T)(src)(v)(hid)(lo)(hid)(o)(a)(3 * hid)(2 * hid)(1);
            run3(attn_apply, hid / 4, (T + 3) / 4, 1);
            linear(g_enc, o, hid, L.na_out, x, D, T, ACT_NONE, x, D);
        }
        self_attn(L.sa1_in, L.sa1_out, 2);
        conv(L.cm1, 4);
        ff(L.ff2i, L.ff2o);
        Args(bypass)(x)(orig)(L.byp_mid)(D);
        run2(bypass, D / 4, T);
        self_attn(L.sa2_in, L.sa2_out, 3);
        conv(L.cm2, 5);
        ff(L.ff3i, L.ff3o);
        Args(bias_norm)(x)(D)(L.norm_b)(L.norm_scale);
        run1(bias_norm, T);
        Args(bypass)(x)(orig)(L.byp)(D);
        run2(bypass, D / 4, T);
        CK(clFlush(q));
    }

    // ZapformerEncoderLayer.forward; x [T, D] in place, only the first `real` frames are sources (the rest are fill-ups).
    // Adds r * x to sum.
    void zap_layer(const Stack& S, ZapLayer& L, cl_mem x, int T, int real, float r, cl_mem sum, bool live) {
        const int D = S.dim, H = S.heads, C = L.out.K;
        const int at = live ? S.at : 0, lo = live ? std::max(0, at - left / S.ds) : 0, src = at + T - lo, seen = live ? live_frames / S.ds : -1;
        auto kept = [&](Scope& s, int i, int n) { return live ? L.past[i] : s.floats((size_t)T * n); };
        Scope sc;
        cl_mem orig = sc.floats((size_t)T * D), attn = sc.floats((size_t)H * T * src);
        copy(x, D, 0, orig, D, 0, D, T);
        {
            Scope s;
            cl_mem n = s.floats((size_t)T * D), A = kept(s, 0, L.qkp.N), P = pos_table(L, L.rel, src);
            Args(rms_norm)(x)(D)(L.s[1])(L.s[0])(n);
            run1(rms_norm, T);
            linear(g_enc, n, D, L.qkp, A, L.qkp.N, T, ACT_NONE, nullptr, 0, 0, at * L.qkp.N);
            Args(attn_scores)(A)(L.qkp.N)(H)(at)(T)(lo)(src)(P)(L.pos_T - 1 - (src - T))(attn);
            run3(attn_scores, (src + 3) / 4, (T + 3) / 4, H);
            Args(softmax_rows)(attn)(src)(src - (T - real));
            run1(softmax_rows, (size_t)H * T);
        }
        auto ff = [&](const Lin& in, const Lin& out) {
            Scope s;
            cl_mem h = s.floats((size_t)T * in.N);
            linear(g_enc, x, D, in, h, in.N, T, ACT_SILU);
            linear(g_enc, h, in.N, out, x, D, T, ACT_NONE, x, D);
        };
        auto gate = [&](cl_mem v, int n, int rows, cl_mem w, cl_mem a, int lda, int goff, int silu, cl_mem o, cl_mem sum) {
            const int blocks = (T + 31) / 32;
            Scope s;
            cl_mem b = live ? sum : s.floats((size_t)blocks * n);
            if (!live) {
                Args(block_sum)(v)(n)(n)(rows)(b);
                run2(block_sum, n / 4, blocks);
            }
            Args(mean_gate)(v)(n)(n)(at)(T)(rows)(seen)(b)(w)(a)(lda)(goff)(silu)(o);
            run2(mean_gate, n / 4, blocks);
        };
        ff(L.ff1i, L.ff1o);
        {   // values with one gate before and one after the attention
            Scope s;
            cl_mem a = s.floats((size_t)T * 3 * C), v = kept(s, 1, C), o = s.floats((size_t)T * C);
            linear(g_enc, x, D, L.vg, a, 3 * C, T);
            Args(glu_sigmoid)(a)(3 * C)(C)(at)(v);
            run2(glu_sigmoid, C / 4, T);
            Args(attn_apply)(attn)(T)(src)(v)(C)(lo)(C / H)(o)(v)(0)(0)(0);
            run3(attn_apply, C / H / 4, (T + 3) / 4, H);
            gate(v, C, T, L.attn_mean, a, 3 * C, 2 * C, 0, o, L.sums[0]);
            linear(g_enc, o, C, L.out, x, D, T, ACT_NONE, x, D);
        }
        if (S.ck) {
            {
                Scope s;
                cl_mem a = s.floats((size_t)T * 2 * D), v = kept(s, 2, D), o = s.floats((size_t)T * D);
                linear(g_enc, x, D, L.ci, a, 2 * D, T);
                copy(a, 2 * D, 0, v, D, at * D, D, T);
                Args(dwconv_causal)(v)(D)(D)(at)(real)(S.ck)(L.dw)(o);
                run2(dwconv_causal, D / 4, T);
                gate(v, D, real, L.conv_mean, a, 2 * D, D, 1, o, L.sums[1]);
                linear(g_enc, o, D, L.co, x, D, T, ACT_NONE, x, D);
            }
            ff(L.ff2i, L.ff2o);
        }
        cl_mem e = sc.floats(T), carry = live ? L.sums[2] : sc.floats(1);
        Args(layer_energy)(x)(orig)(D)(e);
        run1(layer_energy, T);
        Args(energy_scale)(e)(T)(seen)(carry)(L.s[2])(L.s[3])(L.s[4])(100.0f * fabsf(L.s[5]));
        run1(energy_scale, 1);
        Args(layer_out)(x)(e)(D)(r)(sum);
        run2(layer_out, D / 4, T);
        CK(clFlush(q));
    }

    // Zapformer.forward: x [T, D0], filled up to a multiple of the largest downsampling factor with its last frame. A
    // stack sees `ds` neighbouring frames as one row, so changing the rate needs no copy. Returns [T, D0].
    cl_mem zap_encoder(cl_mem x, int T, int D0, Scope& all, bool live) {
        int most = 1;
        for (const Stack& S : st) most = std::max(most, S.ds);
        const int Tp = (T + most - 1) / most * most;
        cl_mem full = all.floats((size_t)Tp * D0);
        copy(x, D0, 0, full, D0, 0, D0, T);
        for (int t = T; t < Tp; t++) CK(clEnqueueCopyBuffer(q, x, full, (size_t)(T - 1) * D0 * 4, (size_t)t * D0 * 4, (size_t)D0 * 4, 0, nullptr, nullptr));
        for (Stack& S : st) {
            const int n = Tp / S.ds, real = (T + S.ds - 1) / S.ds, wide = D0 * S.ds;
            Scope s;
            cl_mem y = s.floats((size_t)n * S.dim), sum = s.floats((size_t)n * S.dim);
            linear(g_enc, full, wide, S.proj, y, S.dim, n);
            Args(stack_in)(y)(S.dim)(S.scales[0])(S.scales[1])(sum);
            run2(stack_in, S.dim / 4, n);
            for (size_t l = 0; l < S.zap.size(); l++) zap_layer(S, S.zap[l], y, n, real, S.scales[l + 2], sum, live);
            linear(g_enc, sum, S.dim, S.proj_t, full, wide, n, ACT_NONE, full, wide);
        }
        return full;
    }

    // pcm -> fbank and Conv2dSubsampling: [T, D0]. fbank frame 0 starts at sample `first`; nf frames make
    // (nf - 7) / 2 rows, of which T from y0 on are computed to the end.
    cl_mem front(const float* pcm, int n, int first, int nf, int y0, int T, int lang, Scope& all) {
        const int H1 = nf - 2, H2 = (H1 - 3) / 2 + 1, W2 = 39, rows = H2 - 2, W3 = 19, P = T * W3, F = 128 * W3, D0 = st[0].dim;
        cl_mem x = nullptr;
        {
            Scope s;
            cl_mem wav = s.floats(n), fr = s.floats((size_t)nf * 400), f1 = s.floats((size_t)nf * 1024), f2 = s.floats((size_t)nf * 1024), mel = s.floats((size_t)nf * 80);
            CK(clEnqueueWriteBuffer(q, wav, CL_TRUE, 0, (size_t)n * 4, pcm, 0, nullptr, nullptr));
            Args(fb_frame)(wav)(n)(first)(fb_win)(fr);
            run1(fb_frame, nf);
            Args(fft_first)(fr)(fb_tw)(f1);
            run2(fft_first, 64, nf);
            Args(fft_pass)(f1)(fb_tw)(f2)(8);
            run2(fft_pass, 64, nf);
            Args(fft_pass)(f2)(fb_tw)(f1)(64);
            run2(fft_pass, 64, nf);
            Args(fb_mel)(f1)(fb_bank)(fb_rng)(mel);
            run2(fb_mel, 80, nf);
            // Conv2dSubsampling
            const int C1 = conv2.K / 9, C2 = conv2.N, act = zap ? ACT_SWASH : ACT_SWOOSHR;
            cl_mem a = s.floats((size_t)C1 * H1 * 80), b = s.floats((size_t)C2 * H2 * W2), c = s.floats((size_t)128 * rows * W3);
            Args(conv_first)(mel)(80)(cw0)(cb0)(C1)(zap ? 1 : 0)(a);
            run3(conv_first, C1 / 4, 80, H1);
            cl_mem p2 = s.floats((size_t)H2 * W2 * conv2.K), p3 = s.floats((size_t)rows * W3 * conv3.K);
            Args(patches)(a)(C1)(80)(W2)(2)(2)(p2);
            run3(patches, 3 * C1 / 4, 3, (size_t)H2 * W2);
            linear(g_enc, p2, conv2.K, conv2, b, C2, H2 * W2, act);
            Args(patches)(b)(C2)(W2)(W3)(1)(2)(p3);
            run3(patches, 3 * C2 / 4, 3, (size_t)rows * W3);
            linear(g_enc, p3, conv3.K, conv3, c, 128, rows * W3, act);
            cl_mem d = s.floats((size_t)P * 128), e = s.floats((size_t)P * pw1.N), r = s.floats((size_t)T * F);
            Args(dwconv7x7)(c)(128)(rows)(W3)(dww)(dwb)(y0)(d);
            run3(dwconv7x7, 32, W3, T);
            linear(g_enc, d, 128, pw1, e, pw1.N, P, zap ? ACT_SWASH : ACT_SWOOSHL);
            linear(g_enc, e, pw1.N, pw2, d, 128, P);
            Args(embed_reshape)(d)(c)(y0)(128)(W3)(r);
            run3(embed_reshape, 32, W3, T);
            x = all.floats((size_t)T * D0);
            linear(g_enc, r, F, emb_out, x, D0, T);
            if (!zap) {
                Args(bias_norm)(x)(D0)(emb_norm_b)(emb_norm_scale);
                run1(bias_norm, T);
            }
            if (lang >= 0) {
                Args(add_row)(x)(lang_embed)(lang)(D0);
                run2(add_row, D0 / 4, T);
            }
            CK(clFlush(q));
        }
        return x;
    }

    // x [T, D0] -> encoder_out [Te, 512] and joiner.encoder_proj of it, written to encp from row `to` on
    void encoder(cl_mem x, int T, Scope& all, cl_mem enc, cl_mem encp, int to, bool live) {
        const int Te = (T + 1) / 2, C = 512, D0 = st[0].dim;
        if (zap) {
            cl_mem full = zap_encoder(x, T, D0, all, live);   // two frames of 256 make one of 512
            Args(rms_norm)(full)(C)(out_norm[1])(out_norm[0])(enc);
            run1(rms_norm, Te);
        } else {
            zip_encoder(x, T, all, enc, live);
        }
        linear(g_enc, enc, C, enc_proj, encp, enc_proj.N, Te, ACT_NONE, nullptr, 0, 0, to * enc_proj.N);
        CK(clFlush(q));
    }

    // A whole recording. Returns Te, with enc and encp from `out`.
    int encode(const float* pcm, int n, int lang, Scope& out, cl_mem& enc, cl_mem& encp) {
        const int nf = (n + 80) / 160, T = (nf - 7) / 2;
        if (nf < 9 || T < 1) return 0;
        const int Te = (T + 1) / 2;
        Scope all;
        cl_mem x = front(pcm, n, -120, nf, 0, T, lang, all);
        enc = out.floats((size_t)Te * 512);
        encp = out.floats((size_t)Te * enc_proj.N);
        encoder(x, T, all, enc, encp, 0, false);
        return Te;
    }

    // Zipformer2.forward: x [T, D0] -> enc [(T + 1) / 2, 512]; convert_num_channels between the stacks
    void zip_encoder(cl_mem x, int T, Scope& all, cl_mem enc, bool live) {
        const int Te = (T + 1) / 2, C = 512;
        cl_mem outs[6];
        int dim = st[0].dim;
        for (int s = 0; s < 6; s++) {
            Stack& S = st[s];
            const int Ts = (T + S.ds - 1) / S.ds;
            if (S.dim != dim) {
                cl_mem in = all.floats((size_t)T * S.dim);
                copy(x, dim, 0, in, S.dim, 0, S.dim, T);
                x = in;
                dim = S.dim;
            }
            cl_mem xs = x;
            if (S.ds > 1) {
                xs = all.floats((size_t)Ts * dim);
                Args(downsample)(x)(dim)(T)(S.ds)(S.ds_w)(xs);
                run2(downsample, dim / 4, Ts);
            }
            for (Layer& L : S.layers) layer(S, L, xs, Ts, live);
            if (S.ds > 1) {
                cl_mem o = all.floats((size_t)T * dim);
                Args(upsample_bypass)(xs)(S.ds)(x)(S.comb)(dim)(o);
                run2(upsample_bypass, dim / 4, T);
                x = o;
            }
            outs[s] = x;
        }
        // _get_full_dim_output: stack 5 gives columns 0:256, stack 4 256:384, stack 3 384:512; then downsample by 2
        cl_mem full = all.floats((size_t)T * C);
        copy(outs[5], st[5].dim, 0, full, C, 0, st[5].dim, T);
        copy(outs[4], st[4].dim, st[5].dim, full, C, st[5].dim, st[4].dim - st[5].dim, T);
        copy(outs[3], st[3].dim, st[4].dim, full, C, st[4].dim, st[3].dim - st[4].dim, T);
        Args(downsample)(full)(C)(T)(2)(out_ds_w)(enc);
        run2(downsample, C / 4, Te);
    }

    // ------------------------------------------------------------ beam search (ops.cl beam_step)
    struct Beam {
        cl_mem st, dc, hj, logits, topv, topi, hist, c2 = nullptr, g2 = nullptr, ep = nullptr, lx = nullptr, lg = nullptr, lh = nullptr, lc = nullptr, lp = nullptr;
        const Vocab* vc;
        int most, steps, read;       // steps the history has room for, taken, and read back into H
        std::vector<int> S, H;       // the 4 hypotheses (fields: ops.cl beam_step) and the history on the CPU
    };
    enum { SLOTS = 4, FIELDS = 16 };   // 4 slots of 16 fields, `beam` of them in use

    void beam_buffers(Beam& b, Scope& s, int Te) {   // for up to Te encoder frames, any language
        const int C = 512, B = SLOTS, KD = dec_proj.K, J = dec_proj.N, R = vocabs.back().out.N;
        b.most = nd ? Te * 10 : Te;
        b.st = s.floats(B * FIELDS), b.dc = s.floats((size_t)B * KD), b.hj = s.floats((size_t)B * J), b.logits = s.floats((size_t)B * R);
        b.topv = s.floats(B * 4), b.topi = s.floats(B * 4), b.hist = s.floats((size_t)b.most * B);
        if (k2) b.c2 = s.floats((size_t)B * C), b.g2 = s.floats((size_t)B * C);
        if (nd) b.ep = s.floats((size_t)B * J);
        if (lstm) {
            b.lx = s.floats((size_t)B * 2 * C), b.lg = s.floats((size_t)B * 4 * C);
            b.lh = s.floats((size_t)B * C), b.lc = s.floats((size_t)B * C), b.lp = s.floats((size_t)B * C);
        }
    }

    void beam_start(Beam& b, int lang) {
        b.vc = &vocabs[lang >= 0 ? lang : langs.size()];
        b.steps = b.read = 0;
        b.H.clear();
        b.S.assign(SLOTS * FIELDS, 0);
        for (int i = 0; i + 1 < ctx; i++) b.S[i] = -1;
        b.S[10] = b.S[14] = 1;
        CK(clEnqueueWriteBuffer(q, b.st, CL_TRUE, 0, b.S.size() * 4, b.S.data(), 0, nullptr, nullptr));
        if (lstm) {
            const std::vector<float> zero((size_t)SLOTS * 512, 0.0f);
            CK(clEnqueueWriteBuffer(q, b.lh, CL_TRUE, 0, zero.size() * 4, zero.data(), 0, nullptr, nullptr));
            CK(clEnqueueWriteBuffer(q, b.lc, CL_TRUE, 0, zero.size() * 4, zero.data(), 0, nullptr, nullptr));
        }
    }

    void beam_one(Beam& b, cl_mem encp, int Te, bool last) {
        const Vocab& vc = *b.vc;
        const int C = 512, KD = vc.dec.K, J = vc.dec.N, B = SLOTS, t = b.steps++;
        Args(dec_conv)(b.st)(dec_emb)(dec_emb_s)(dec_conv_w)(ctx)(k1())(C)(b.dc)(KD)(k2)(k2 ? dec_dw : dec_emb)(k2 ? dec_db : dec_emb)(k2 ? b.c2 : b.hj);
        run2(dec_conv, C / 4, B);
        if (k2) {
            linear(g_beam, b.c2, C, dec_in2, b.g2, C, B);
            Args(glu_silu)(b.g2)(C / 2)(b.dc)(KD)(C);
            run2(glu_silu, C / 8, B);
        }
        if (lstm) {
            Args(lstm_in)(b.st)(dec_emb)(dec_emb_s)(b.lh)(b.lc)(ctx - 1)(C)(b.lx)(b.lp);
            run2(lstm_in, C / 4, B);
            linear(g_beam, b.lx, 2 * C, lstm_gates, b.lg, 4 * C, B);
            Args(lstm_cell)(b.st)(b.lg)(b.lx)(b.lp)(C)(b.lh)(b.lc)(b.dc);
            run2(lstm_cell, C / 4, B);
        }
        if (nd) {
            Args(pick_rows)(b.st)(encp)(Te)(J)(b.ep);
            run2(pick_rows, J / 4, B);
        }
        linear(g_beam, b.dc, KD, vc.dec, b.hj, J, B, ACT_TANH_SUM, nd ? b.ep : encp, nd ? J : 0, nd ? 0 : t * J);
        linear(g_beam, b.hj, J, vc.out, b.logits, vc.out.N, B);
        Args(topk)(b.logits)(vc.out.N)(vc.n)(b.st)(b.topv)(b.topi);
        const size_t g = B * topk_wg;
        launch(topk, 1, &g, &topk_wg, false);
        Args(beam_step)(b.topv)(b.topi)(vc.ids)(b.logits)(vc.out.N)(vc.n)(nd)(nd_parts)(b.st)(b.hist)(beam)(ctx)(Te)(last ? 1 : 0)(t);
        run1(beam_step, 1);
        if (t % 16 == 15) CK(clFlush(q));   // the GPU works while the CPU lines up the next steps
    }

    // Goes on with the search up to encoder frame Te. last: no more frames will come. Otherwise the hypotheses stop as
    // soon as one of them needs a frame that is not there yet, so the search does the same as with all frames at hand.
    void beam_run(Beam& b, cl_mem encp, int Te, bool last) {
        if (!nd) while (b.steps < std::min(Te, b.most)) beam_one(b, encp, Te, last);
        while (true) {
            int lowest = Te, highest = 0;
            for (int i = 0; i < SLOTS; i++) if (b.S[i * FIELDS + 10]) {
                lowest = std::min(lowest, b.S[i * FIELDS + 11]);
                highest = std::max(highest, b.S[i * FIELDS + 11]);
            }
            // With durations the number of steps is not known, but no step moves on by more than nd - 1 frames
            if (nd && (last ? lowest < Te : highest < Te) && b.steps < b.most) {
                const int n = last ? (Te - lowest + nd - 2) / (nd - 1) : (Te - highest + 1) / 2;
                for (int i = 0; i < n && b.steps < b.most; i++) beam_one(b, encp, Te, last);
            } else if (nd || b.read == b.steps) {
                break;
            }
            CK(clEnqueueReadBuffer(q, b.st, CL_TRUE, 0, b.S.size() * 4, b.S.data(), 0, nullptr, nullptr));
            if (!nd) break;
        }
        if (b.steps == b.read) return;
        b.H.resize((size_t)b.steps * SLOTS);
        CK(clEnqueueReadBuffer(q, b.hist, CL_TRUE, (size_t)b.read * SLOTS * 4, (size_t)(b.steps - b.read) * SLOTS * 4, &b.H[(size_t)b.read * SLOTS], 0, nullptr, nullptr));
        b.read = b.steps;
    }

    std::vector<int> beam_best(const Beam& b) const {
        int best = -1;
        float bs = 0;
        for (int i = 0; i < SLOTS; i++) {
            const int* f = &b.S[i * FIELDS];
            if (!f[10]) continue;
            float lp;
            memcpy(&lp, &f[6], 4);
            const float v = lp / (f[9] + ctx);   // icefall counts the context tokens too
            if (!std::isfinite(v)) { fprintf(stderr, "error: the GPU returned invalid scores\n"); exit(3); }
            if (best < 0 || v > bs) { best = i; bs = v; }
        }
        std::vector<int> ys;
        for (int t = b.read - 1, h = best; t >= 0; t--) {
            const int e = h < 0 ? -1 : b.H[(size_t)t * SLOTS + h];
            if (e < 0 || (e >> 16) >= SLOTS || (e & 65535) >= V) { fprintf(stderr, "error: the GPU returned an invalid search history\n"); exit(3); }
            const int tok = e & 65535;
            h = e >> 16;
            if (tok >= 3 && tok != 12) ys.push_back(tok);   // 12 is <eou>
        }
        std::reverse(ys.begin(), ys.end());
        return ys;
    }

    // ------------------------------------------------------------ live: one chunk at a time
    // The model's own streaming mode (streaming_forward in zipformer.py and zapformer.py): a chunk of 16 or 32 encoder
    // frames of 20 ms sees `left` frames of the past, so a chunk costs the same however long the phrase is. The
    // subsampling needs 137.5 ms of sound after the chunk.
    int chunk = 16, left = 128;
    int live_frames = 0;             // encoder frames of the phrase done so far
    static constexpr int LIVE_MAX = 1600;   // 32 s, more than live transcription lets a phrase grow
    Scope live_mem;                  // held as long as the engine runs
    Beam live_beam;
    cl_mem live_encp = nullptr;

    static int keep(const Stack& S, int left) { return std::max(left / S.ds, S.ck); }   // rows of the past a stack needs
    static constexpr int CHUNK_MAX = 32;

    void live_start(int lang) {
        if (!live_encp) {
            for (Stack& S : st) {
                const size_t rows = 2 * keep(S, left) + CHUNK_MAX / S.ds;
                for (Layer& L : S.layers) {
                    const int n[6] = {L.aw_in.N, L.na_in.N / 3, L.sa1_in.N, L.sa2_in.N, S.dim, S.dim};
                    for (int i = 0; i < 6; i++) L.past[i] = live_mem.floats(rows * n[i]);
                }
                for (ZapLayer& L : S.zap) {
                    const int n[3] = {L.qkp.N, L.out.K, S.dim};
                    for (int i = 0; i < (S.ck ? 3 : 2); i++) L.past[i] = live_mem.floats(rows * n[i]);
                    L.sums[0] = live_mem.floats(L.out.K), L.sums[1] = live_mem.floats(S.dim), L.sums[2] = live_mem.floats(1);
                }
            }
            live_encp = live_mem.floats((size_t)LIVE_MAX / 2 * enc_proj.N);
            beam_buffers(live_beam, live_mem, LIVE_MAX / 2);
        }
        for (Stack& S : st) S.at = 0;
        live_frames = 0;
        beam_start(live_beam, lang);
    }

    // The samples [from, to) of the phrase that the next chunk needs
    void live_window(size_t& from, size_t& to) const {
        const int mel = 2 * std::max(0, live_frames - 3), end = 2 * (live_frames + chunk) + 13;
        from = (size_t)std::max(0, 160 * mel - 120);
        to = (size_t)160 * end + 120;
    }
    bool live_full() const { return live_frames + chunk > LIVE_MAX; }

    // pcm: the samples live_window asked for. enc_out: add the encoder's output to it
    void live_chunk(const float* pcm, int lang, std::vector<float>* enc_out = nullptr) {
        const double t0 = now_ms();
        GpuPacer::get().begin();
        size_t from, to;
        live_window(from, to);
        const int y0 = std::min(3, live_frames), mel = 2 * (live_frames - y0), nf = 2 * (live_frames + chunk) + 13 - mel, done = live_frames / 2;
        for (Stack& S : st) {   // the past has reached the end of its buffers: move what is still needed to the start
            const int k = keep(S, left);
            if (S.at + chunk / S.ds <= 2 * k + CHUNK_MAX / S.ds) continue;
            auto move = [&](cl_mem m, int n) {
                CK(clEnqueueCopyBuffer(q, m, m, (size_t)(S.at - k) * n * 4, 0, (size_t)k * n * 4, 0, nullptr, nullptr));
            };
            for (Layer& L : S.layers) {
                const int n[6] = {L.aw_in.N, L.na_in.N / 3, L.sa1_in.N, L.sa2_in.N, S.dim, S.dim};
                for (int i = 0; i < 6; i++) move(L.past[i], n[i]);
            }
            for (ZapLayer& L : S.zap) {
                const int n[3] = {L.qkp.N, L.out.K, S.dim};
                for (int i = 0; i < (S.ck ? 3 : 2); i++) move(L.past[i], n[i]);
            }
            S.at = k;
        }
        {
            Scope all;
            cl_mem x = front(pcm, (int)(to - from), 160 * mel - 120 - (int)from, nf, y0, chunk, lang, all), enc = all.floats((size_t)chunk / 2 * 512);
            encoder(x, chunk, all, enc, live_encp, done, true);
            if (enc_out) {
                const size_t n = enc_out->size(), add = (size_t)chunk / 2 * 512;
                enc_out->resize(n + add);
                CK(clEnqueueReadBuffer(q, enc, CL_TRUE, 0, add * 4, enc_out->data() + n, 0, nullptr, nullptr));
            }
        }
        for (Stack& S : st) S.at += chunk / S.ds;
        live_frames += chunk;
        if (g_prof) CK(clFinish(q));
        const double t1 = now_ms();
        beam_run(live_beam, live_encp, live_frames / 2, false);
        enc_ms = t1 - t0;       // without NNOPT_PROFILE only the time to hand the work over
        beam_ms = now_ms() - t1;
        GpuPacer::get().end("chunk", q);
        if (g_prof) { CK(clFinish(q)); prof_collect(); }
    }
    std::vector<int> live_text() const { return beam_best(live_beam); }

    // A recording through the live path, to compare with the original
    std::vector<int> transcribe_chunks(const std::vector<float>& pcm, int lang, std::vector<float>* enc_out) {
        live_start(lang);
        size_t from, to;
        double worst = 0, sum = 0;
        int n = 0;
        for (live_window(from, to); to <= pcm.size() && !live_full(); live_window(from, to)) {
            const double t = now_ms();
            live_chunk(&pcm[from], lang, enc_out);
            const double ms = now_ms() - t;
            fprintf(stderr, "CHUNK at=%.2f ms=%.1f\n", live_frames * 0.02, ms);
            sum += ms, worst = std::max(worst, ms), n++;
        }
        beam_run(live_beam, live_encp, live_frames / 2, true);
        fprintf(stderr, "CHUNKS n=%d of %d ms mean_ms=%.1f worst_ms=%.1f\n", n, chunk * 20, sum / std::max(n, 1), worst);
        return live_text();
    }

    // ------------------------------------------------------------ one clip
    double enc_ms = 0, beam_ms = 0;
    std::vector<int> transcribe(const float* pcm, int n, int lang, std::vector<float>* enc_out = nullptr) {
        const double t0 = now_ms();
        GpuPacer::get().begin();
        std::vector<int> ys;
        {
            Scope s;
            cl_mem enc, encp;
            const int Te = encode(pcm, n, lang, s, enc, encp);
            if (!Te) return ys;
            CK(clFinish(q));
            enc_ms = now_ms() - t0;
            if (enc_out) {
                enc_out->resize((size_t)Te * 512);
                CK(clEnqueueReadBuffer(q, enc, CL_TRUE, 0, enc_out->size() * 4, enc_out->data(), 0, nullptr, nullptr));
            }
            const double t1 = now_ms();
            Beam bm;
            beam_buffers(bm, s, Te);
            beam_start(bm, lang);
            beam_run(bm, encp, Te, true);
            ys = beam_best(bm);
            beam_ms = now_ms() - t1;
        }
        GpuPacer::get().end("clip", q);
        if (g_prof) { CK(clFinish(q)); prof_collect(); }
        g_pool.trim((size_t)96 << 20);
        return ys;
    }

    // The encoder looks at the whole clip at once, so its memory grows with the square of the length. Longer recordings
    // are cut at the quietest moment between 16 and 24 s.
    std::vector<int> transcribe_long(const std::vector<float>& pcm, int lang) {
        const int SR = 16000, W = SR / 10;
        std::vector<int> all;
        size_t a = 0;
        double e = 0, b = 0;
        while (a < pcm.size()) {
            size_t end = pcm.size();
            if (end - a > (size_t)24 * SR) {
                float low = 1e30f;
                for (size_t p = a + 16 * SR; p + W <= a + 24 * SR; p += W / 4) {
                    float s = 0;
                    for (int i = 0; i < W; i++) s += pcm[p + i] * pcm[p + i];
                    if (s < low) { low = s; end = p + W / 2; }
                }
            }
            const std::vector<int> y = transcribe(&pcm[a], (int)(end - a), lang);
            all.insert(all.end(), y.begin(), y.end());
            e += enc_ms;
            b += beam_ms;
            a = end;
        }
        enc_ms = e;
        beam_ms = b;
        return all;
    }

    std::string text(const std::vector<int>& ys) const {
        std::string s, o;
        for (int id : ys) s += pieces[id];
        for (size_t i = 0; i < s.size(); i++) {
            if (s.compare(i, 3, "\xE2\x96\x81") == 0) { o += ' '; i += 2; }
            else o += s[i];
        }
        const size_t a = o.find_first_not_of(" \t\n\r"), b = o.find_last_not_of(" \t\n\r");
        return a == std::string::npos ? "" : o.substr(a, b - a + 1);
    }
};
