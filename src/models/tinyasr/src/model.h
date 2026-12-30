// TinyASR's network on the GPU: fbank, Conv2dSubsampling, the Zipformer2 encoder (one pass over the whole clip), the
// stateless decoder and joiner, and modified beam search. Follows train/zapformer_v10 of TelegramMessenger/TinyASR;
// structure from nnopt's port (job NN-D06DC6).
#pragma once
#include "linear.h"

struct ConvMod { Lin in, out; cl_mem cw, cb, kw, kb, scl; };
struct Layer {
    Lin aw_in, aw_pos, ff1i, ff1o, ff2i, ff2o, ff3i, ff3o, na_in, na_out, sa1_in, sa1_out, sa2_in, sa2_out;
    ConvMod cm1, cm2;
    cl_mem norm_b, byp, byp_mid;
    float norm_scale;
};
struct Stack { int dim, ds, heads, ck; std::vector<Layer> layers; cl_mem ds_w = nullptr, comb = nullptr; };

struct TinyAsr {
    Weights w;
    std::vector<std::string> langs, pieces;
    // the output layer cut down to the tokens a language may use; the last entry has them all (no language given)
    struct Vocab { Lin out; cl_mem ids; };
    std::vector<Vocab> vocabs;
    int V = 0, beam = 4;
    // kernels
    Kernel fb_frame, fft_first, fft_pass, fb_mel, conv_first, patches, dwconv7x7, embed_reshape, bias_norm, attn_scores, softmax_rows, attn_apply,
        glu_tanh, glu_sigmoid, dwconv1d, bypass, downsample, upsample_bypass, copy_cols, add_row, dec_embed_conv, topk, beam_step;
    size_t topk_wg = 64;
    // weights
    cl_mem fb_win, fb_tw, fb_bank, fb_rng, cw0, cb0, dww, dwb, emb_norm_b, lang_embed, out_ds_w, dec_emb, dec_conv;
    Lin conv2, conv3, pw1, pw2, emb_out, enc_proj, dec_proj, out_lin;
    float emb_norm_scale;
    Stack st[6];

    // ------------------------------------------------------------ setup
    void load(const std::string& weights, const std::string& kernels) {
        g_lin_src = read_file(kernels + "/linear.cl");
        const std::string ops = read_file(kernels + "/ops.cl");
        topk_wg = 256;
        while (topk_wg > g_max_wg || topk_wg * 36 > dev_num(CL_DEVICE_LOCAL_MEM_SIZE)) topk_wg /= 2;
        for (;; topk_wg /= 2) {   // the limit of a kernel can be lower than the device's
            cl_program p = build(ops, "-DWG=" + std::to_string(topk_wg), topk_wg == 1);
            if (!p) continue;
            topk = kern(p, "topk4");
            if (topk.max_wg < topk_wg && topk_wg > 1) continue;
#define K_(n) n = kern(p, #n)
            K_(fb_frame); K_(fft_first); K_(fft_pass); K_(fb_mel); K_(conv_first); K_(patches); K_(dwconv7x7); K_(embed_reshape); K_(bias_norm); K_(attn_scores);
            K_(softmax_rows); K_(attn_apply); K_(glu_tanh); K_(glu_sigmoid); K_(dwconv1d); K_(bypass); K_(downsample);
            K_(upsample_bypass); K_(copy_cols); K_(add_row); K_(dec_embed_conv); K_(beam_step);
#undef K_
            break;
        }
        w.load(weights);
        load_tokens(weights);
        fbank_tables();
        cw0 = w.get("encoder_embed.conv.0.weight");
        cb0 = w.get("encoder_embed.conv.0.bias");
        conv2 = conv_as_lin("encoder_embed.conv.4", 8, 32);
        conv3 = conv_as_lin("encoder_embed.conv.7", 32, 128);
        dww = transposed("encoder_embed.convnext.depthwise_conv.weight", 128, 49);
        dwb = w.get("encoder_embed.convnext.depthwise_conv.bias");
        pw1 = lin(w, "encoder_embed.convnext.pointwise_conv1");
        pw2 = lin(w, "encoder_embed.convnext.pointwise_conv2");
        emb_out = lin(w, "encoder_embed.out");
        emb_norm_b = w.get("encoder_embed.out_norm.bias");
        emb_norm_scale = expf(w.cpu("encoder_embed.out_norm.log_scale")[0]);
        lang_embed = w.get("lang_embed.weight");
        for (int s = 0; s < 6; s++) load_stack(s);
        out_ds_w = softmaxed("encoder.downsample_output.bias");
        dec_emb = w.get("decoder.embedding.weight");
        dec_conv = w.get("decoder.conv.weight");
        enc_proj = lin(w, "joiner.encoder_proj");
        dec_proj = lin(w, "joiner.decoder_proj");
        out_lin = lin(w, "joiner.output_linear");
        make_vocabs(weights);
        if (out_lin.N != V || w.num("pos_dim") != 48 || w.num("context") != 2 || w.num("blank") != 0) DIE("unsupported model configuration");
        tune(st[3].layers[0].ff2i, vocabs[0].out);
    }

    // 3x3 conv weights [out/4][in][9][4] as a matrix over patches [3][3][in], packed like the other matrices
    Lin conv_as_lin(const std::string& n, int in, int out) {
        const int K = 9 * in;
        std::vector<float> a((size_t)K * out);
        std::vector<__fp16> b(a.size());
        CK(clEnqueueReadBuffer(q, w.get(n + ".weight"), CL_TRUE, 0, a.size() * 4, a.data(), 0, nullptr, nullptr));
        for (int o = 0; o < out; o++)
            for (int t = 0; t < 9; t++)
                for (int c = 0; c < in; c++) {
                    const int k = t * in + c;
                    b[((size_t)(k / 4) * out + o) * 4 + k % 4] = (__fp16)a[(((size_t)(o / 4) * in + c) * 9 + t) * 4 + o % 4];
                }
        Lin l;
        l.w = buf(b.size() * 2, b.data());
        l.b = w.get(n + ".bias");
        l.N = out;
        l.K = K;
        return l;
    }

    cl_mem transposed(const std::string& n, int rows, int cols) {
        std::vector<float> a((size_t)rows * cols), b(a.size());
        CK(clEnqueueReadBuffer(q, w.get(n), CL_TRUE, 0, a.size() * 4, a.data(), 0, nullptr, nullptr));
        for (int i = 0; i < rows; i++) for (int j = 0; j < cols; j++) b[(size_t)j * rows + i] = a[(size_t)i * cols + j];
        return buf(b.size() * 4, b.data());
    }

    // The original adds -1e4 to the scores of the other languages' tokens, which makes their probability exactly 0 in
    // fp32. Leaving them out of the output layer gives the same sums with a quarter (en) to half of the work.
    void make_vocabs(const std::string& dir) {
        const std::string mask = read_file(dir + "/mask.bin");
        std::vector<__fp16> W((size_t)V * out_lin.K);
        std::vector<float> b(V);
        CK(clEnqueueReadBuffer(q, out_lin.w, CL_TRUE, 0, W.size() * 2, W.data(), 0, nullptr, nullptr));
        CK(clEnqueueReadBuffer(q, out_lin.b, CL_TRUE, 0, b.size() * 4, b.data(), 0, nullptr, nullptr));
        for (size_t l = 0; l <= langs.size(); l++) {
            std::vector<int> ids;
            for (int v = 0; v < V; v++) if (l == langs.size() || mask[l * V + v]) ids.push_back(v);
            if (ids.empty() || ids[0] != 0 || ids.size() % 4) DIE("mask.bin: unsupported token set");
            const int n = (int)ids.size();
            Vocab o;
            o.out = out_lin;
            o.ids = buf(ids.size() * 4, ids.data());
            if (l < langs.size()) {
                std::vector<__fp16> cw((size_t)n * out_lin.K);
                std::vector<float> cb(n);
                for (int i = 0; i < n; i++) cb[i] = b[ids[i]];
                for (int k = 0; k < out_lin.K / 4; k++)
                    for (int i = 0; i < n; i++) memcpy(&cw[((size_t)k * n + i) * 4], &W[((size_t)k * V + ids[i]) * 4], 8);
                o.out.w = buf(cw.size() * 2, cw.data());
                o.out.b = buf(cb.size() * 4, cb.data());
                o.out.N = n;
            }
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
            L.aw_pos.w = w.get(p + "self_attn_weights.linear_pos.weight");
            L.aw_pos.N = S.heads * 4;
            L.aw_pos.K = 48;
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
    // zipformer.py CompactRelPositionalEncoding, rows -(T-1) .. T-1; kept per T
    std::map<int, cl_mem> pos_cache;
    cl_mem pos_emb(int T) {
        auto it = pos_cache.find(T);
        if (it != pos_cache.end()) return it->second;
        if (pos_cache.size() > 64) {
            CK(clFinish(q));
            for (auto& p : pos_cache) clReleaseMemObject(p.second);
            pos_cache.clear();
        }
        const int E = 48;
        std::vector<float> pe((size_t)(2 * T - 1) * E);
        const float cl = (float)sqrt((double)E), ls = (float)(E / (2.0 * M_PI));
        for (int r = 0; r < 2 * T - 1; r++) {
            const float x = (float)(r - (T - 1)), sg = x > 0 ? 1.f : x < 0 ? -1.f : 0.f;
            const float a = atanf(cl * sg * (logf(fabsf(x) + cl) - logf(cl)) / ls);
            for (int k = 0; k < E / 2; k++) {
                pe[r * E + 2 * k] = cosf(a * (k + 1));
                pe[r * E + 2 * k + 1] = sinf(a * (k + 1));
            }
            pe[r * E + E - 1] = 1.0f;
        }
        return pos_cache[T] = buf(pe.size() * 4, pe.data());
    }

    void copy(cl_mem S, int lds, int c0, cl_mem D, int ldd, int d0, int width, int T) {
        Args(copy_cols)(S)(lds)(c0)(D)(ldd)(d0);
        run2(copy_cols, width / 4, T);
    }

    // Zipformer2EncoderLayer.forward; x [T, D] in place
    void layer(const Stack& S, const Layer& L, cl_mem x, int T, cl_mem pe) {
        const int D = S.dim, H = S.heads, hid = L.na_in.N / 3;
        Scope sc;
        cl_mem orig = sc.floats((size_t)T * D), attn = sc.floats((size_t)H * T * T);
        copy(x, D, 0, orig, D, 0, D, T);
        {
            Scope s;
            cl_mem P = s.floats((size_t)(2 * T - 1) * H * 4), A = s.floats((size_t)T * L.aw_in.N);
            linear(g_enc, pe, 48, L.aw_pos, P, H * 4, 2 * T - 1);
            linear(g_enc, x, D, L.aw_in, A, L.aw_in.N, T);
            Args(attn_scores)(A)(L.aw_in.N)(H)(T)(P)(attn);
            run3(attn_scores, (T + 3) / 4, (T + 3) / 4, H);
            Args(softmax_rows)(attn)(T);
            run1(softmax_rows, (size_t)H * T);
        }
        auto ff = [&](const Lin& in, const Lin& out) {
            Scope s;
            cl_mem h = s.floats((size_t)T * in.N);
            linear(g_enc, x, D, in, h, in.N, T, ACT_SWOOSHL);
            linear(g_enc, h, in.N, out, x, D, T, ACT_NONE, x, D);
        };
        auto self_attn = [&](const Lin& in, const Lin& out) {
            Scope s;
            const int vd = in.N / H;
            cl_mem v = s.floats((size_t)T * in.N), o = s.floats((size_t)T * in.N);
            linear(g_enc, x, D, in, v, in.N, T);
            Args(attn_apply)(attn)(T)(v)(in.N)(vd)(o)(v)(0)(0)(0);
            run3(attn_apply, vd / 4, (T + 3) / 4, H);
            linear(g_enc, o, in.N, out, x, D, T, ACT_NONE, x, D);
        };
        auto conv = [&](const ConvMod& m) {
            Scope s;
            cl_mem a = s.floats((size_t)T * 2 * D), g = s.floats((size_t)T * D), o = s.floats((size_t)T * D);
            linear(g_enc, x, D, m.in, a, 2 * D, T);
            Args(glu_sigmoid)(a)(D)(g);
            run2(glu_sigmoid, D / 4, T);
            Args(dwconv1d)(g)(D)(T)(S.ck)(m.cw)(m.cb)(m.kw)(m.kb)(m.scl)(o);
            run2(dwconv1d, D / 4, T);
            linear(g_enc, o, D, m.out, x, D, T, ACT_NONE, x, D);
        };
        ff(L.ff1i, L.ff1o);
        {   // nonlin_attention with the first head's weights
            Scope s;
            cl_mem a = s.floats((size_t)T * 3 * hid), v = s.floats((size_t)T * hid), o = s.floats((size_t)T * hid);
            linear(g_enc, x, D, L.na_in, a, 3 * hid, T);
            Args(glu_tanh)(a)(hid)(v);
            run2(glu_tanh, hid / 4, T);
            Args(attn_apply)(attn)(T)(v)(hid)(hid)(o)(a)(3 * hid)(2 * hid)(1);
            run3(attn_apply, hid / 4, (T + 3) / 4, 1);
            linear(g_enc, o, hid, L.na_out, x, D, T, ACT_NONE, x, D);
        }
        self_attn(L.sa1_in, L.sa1_out);
        conv(L.cm1);
        ff(L.ff2i, L.ff2o);
        Args(bypass)(x)(orig)(L.byp_mid)(D);
        run2(bypass, D / 4, T);
        self_attn(L.sa2_in, L.sa2_out);
        conv(L.cm2);
        ff(L.ff3i, L.ff3o);
        Args(bias_norm)(x)(D)(L.norm_b)(L.norm_scale);
        run1(bias_norm, T);
        Args(bypass)(x)(orig)(L.byp)(D);
        run2(bypass, D / 4, T);
        CK(clFlush(q));
    }

    // pcm -> encoder_out [Te, 512] (enc) and joiner.encoder_proj of it (encp), both from `out`. Returns Te.
    int encode(const float* pcm, int n, int lang, Scope& out, cl_mem& enc, cl_mem& encp) {
        const int nf = (n + 80) / 160;
        const int H1 = nf - 2, H2 = (H1 - 3) / 2 + 1, W2 = 39, T = H2 - 2, W3 = 19, P = T * W3, F = 128 * W3, D0 = st[0].dim;
        if (nf < 9 || T < 1) return 0;
        cl_mem x = nullptr;
        Scope all;
        {
            Scope s;
            cl_mem wav = s.floats(n), fr = s.floats((size_t)nf * 400), f1 = s.floats((size_t)nf * 1024), f2 = s.floats((size_t)nf * 1024), mel = s.floats((size_t)nf * 80);
            CK(clEnqueueWriteBuffer(q, wav, CL_TRUE, 0, (size_t)n * 4, pcm, 0, nullptr, nullptr));
            Args(fb_frame)(wav)(n)(fb_win)(fr);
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
            cl_mem a = s.floats((size_t)8 * H1 * 80), b = s.floats((size_t)32 * H2 * W2), c = s.floats((size_t)128 * P);
            Args(conv_first)(mel)(80)(cw0)(cb0)(a);
            run3(conv_first, 2, 80, H1);
            cl_mem p2 = s.floats((size_t)H2 * W2 * conv2.K), p3 = s.floats((size_t)P * conv3.K);
            Args(patches)(a)(8)(80)(W2)(2)(2)(p2);
            run3(patches, 6, 3, (size_t)H2 * W2);
            linear(g_enc, p2, conv2.K, conv2, b, 32, H2 * W2, ACT_SWOOSHR);
            Args(patches)(b)(32)(W2)(W3)(1)(2)(p3);
            run3(patches, 24, 3, P);
            linear(g_enc, p3, conv3.K, conv3, c, 128, P, ACT_SWOOSHR);
            cl_mem d = s.floats((size_t)P * 128), e = s.floats((size_t)P * pw1.N), r = s.floats((size_t)T * F);
            Args(dwconv7x7)(c)(128)(T)(W3)(dww)(dwb)(d);
            run3(dwconv7x7, 32, W3, T);
            linear(g_enc, d, 128, pw1, e, pw1.N, P, ACT_SWOOSHL);
            linear(g_enc, e, pw1.N, pw2, d, 128, P);
            Args(embed_reshape)(d)(c)(128)(W3)(r);
            run3(embed_reshape, 32, W3, T);
            x = all.floats((size_t)T * D0);
            linear(g_enc, r, F, emb_out, x, D0, T);
            Args(bias_norm)(x)(D0)(emb_norm_b)(emb_norm_scale);
            run1(bias_norm, T);
            if (lang >= 0) {
                Args(add_row)(x)(lang_embed)(lang)(D0);
                run2(add_row, D0 / 4, T);
            }
            CK(clFlush(q));
        }
        // Zipformer2.forward; convert_num_channels between the stacks
        cl_mem outs[6];
        int dim = D0;
        for (int s = 0; s < 6; s++) {
            const Stack& S = st[s];
            const int Ts = (T + S.ds - 1) / S.ds;
            if (S.dim != dim) {
                cl_mem in = all.floats((size_t)T * S.dim);
                copy(x, dim, 0, in, S.dim, 0, S.dim, T);
                x = in;
                dim = S.dim;
            }
            cl_mem pe = pos_emb(Ts), xs = x;
            if (S.ds > 1) {
                xs = all.floats((size_t)Ts * dim);
                Args(downsample)(x)(dim)(T)(S.ds)(S.ds_w)(xs);
                run2(downsample, dim / 4, Ts);
            }
            for (const Layer& L : S.layers) layer(S, L, xs, Ts, pe);
            if (S.ds > 1) {
                cl_mem o = all.floats((size_t)T * dim);
                Args(upsample_bypass)(xs)(S.ds)(x)(S.comb)(dim)(o);
                run2(upsample_bypass, dim / 4, T);
                x = o;
            }
            outs[s] = x;
        }
        // _get_full_dim_output: stack 5 gives columns 0:256, stack 4 256:384, stack 3 384:512; then downsample by 2
        const int Te = (T + 1) / 2, C = 512;
        cl_mem full = all.floats((size_t)T * C);
        copy(outs[5], st[5].dim, 0, full, C, 0, st[5].dim, T);
        copy(outs[4], st[4].dim, st[5].dim, full, C, st[5].dim, st[4].dim - st[5].dim, T);
        copy(outs[3], st[3].dim, st[4].dim, full, C, st[4].dim, st[3].dim - st[4].dim, T);
        enc = out.floats((size_t)Te * C);
        encp = out.floats((size_t)Te * enc_proj.N);
        Args(downsample)(full)(C)(T)(2)(out_ds_w)(enc);
        run2(downsample, C / 4, Te);
        linear(g_enc, enc, C, enc_proj, encp, enc_proj.N, Te);
        CK(clFlush(q));
        return Te;
    }

    // ------------------------------------------------------------ icefall modified_beam_search, one symbol per frame
    std::vector<int> search(cl_mem encp, int Te, int lang) {
        const Vocab& vc = vocabs[lang >= 0 ? lang : langs.size()];
        const int C = dec_proj.K, J = dec_proj.N, B = 4;   // 4 slots (ops.cl), `beam` of them in use
        Scope s;
        cl_mem st = s.floats(B * 8), dc = s.floats((size_t)B * C), hj = s.floats((size_t)B * J), logits = s.floats((size_t)B * vc.out.N);
        cl_mem topv = s.floats(B * 4), topi = s.floats(B * 4), hist = s.floats((size_t)Te * B);
        std::vector<int> S(B * 8, 0), H((size_t)Te * B);
        S[0] = -1;
        S[6] = 1;
        CK(clEnqueueWriteBuffer(q, st, CL_TRUE, 0, S.size() * 4, S.data(), 0, nullptr, nullptr));
        for (int t = 0; t < Te; t++) {
            Args(dec_embed_conv)(st)(dec_emb)(dec_conv)(dc)(C);
            run2(dec_embed_conv, C / 4, B);
            linear(g_beam, dc, C, dec_proj, hj, J, B, ACT_TANH_SUM, encp, 0, t * J);
            linear(g_beam, hj, J, vc.out, logits, vc.out.N, B);
            Args(topk)(logits)(vc.out.N)(st)(topv)(topi);
            const size_t g = B * topk_wg;
            launch(topk, 1, &g, &topk_wg, false);
            Args(beam_step)(topv)(topi)(vc.ids)(st)(hist)(beam)(t);
            run1(beam_step, 1);
            if (t % 16 == 15) CK(clFlush(q));   // the GPU works while the CPU lines up the next frames
        }
        CK(clEnqueueReadBuffer(q, st, CL_FALSE, 0, S.size() * 4, S.data(), 0, nullptr, nullptr));
        CK(clEnqueueReadBuffer(q, hist, CL_TRUE, 0, H.size() * 4, H.data(), 0, nullptr, nullptr));
        int best = -1;
        float bs = 0;
        for (int i = 0; i < B; i++) {
            if (!S[i * 8 + 6]) continue;
            float lp;
            memcpy(&lp, &S[i * 8 + 2], 4);
            const float v = lp / (S[i * 8 + 5] + 2);   // icefall counts the 2 context tokens too
            if (!std::isfinite(v)) { fprintf(stderr, "error: the GPU returned invalid scores\n"); exit(3); }
            if (best < 0 || v > bs) { best = i; bs = v; }
        }
        std::vector<int> ys;
        for (int t = Te - 1, h = best; t >= 0; t--) {
            const int e = h < 0 ? -1 : H[(size_t)t * B + h];
            if (e < 0 || (e >> 16) >= B || (e & 65535) >= V) { fprintf(stderr, "error: the GPU returned an invalid search history\n"); exit(3); }
            const int tok = e & 65535;
            h = e >> 16;
            if (tok >= 3 && tok != 12) ys.push_back(tok);   // 12 is <eou>
        }
        std::reverse(ys.begin(), ys.end());
        return ys;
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
            ys = search(encp, Te, lang);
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

    bool starts_word(int id) const { return pieces[id].compare(0, 3, "\xE2\x96\x81") == 0; }   // U+2581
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
