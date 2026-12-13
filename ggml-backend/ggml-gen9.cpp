// ggml backend "GEN9" on gen9blas kernels (docs/ggml-backend-design.md). Originally step 1 (MUL_MAT with F32 and F16 weights); it now also takes quantized weights, FLASH_ATTN_EXT and elementwise ops.
// One ACCEL device. Default buffer type = the CPU buffer type, as ggml-blas: weights stay in llama.cpp's own (mmap)
// buffers and results stay in host memory (design D0). Weights (WEIGHTS-usage buffer, op NONE, not a view, not an
// input / parameter) are packed once into GPU memory (gen9blas_pack_b) and kept in a per-backend cache; any other src0
// goes through gen9blas_gemm per call. Nodes we decline run on the CPU in place.
//
// Build: see ../CMakeLists.txt and README.md (shared, CPU-only llama.cpp build at commit 2cbe0ec; installed gen9blas).
// Use:   GGML_BACKEND_PATH=$PWD/libggml-gen9.so llama-bench ...      GEN9_INFO=1 prints the routing counter at exit.

#include "ggml-backend-impl.h"
#include "ggml-cpu.h"
#include "ggml-impl.h"   // struct ggml_cgraph
#include "gen9blas_ml.h"

#include <atomic>
#include <cfloat>
#include <chrono>
#include <climits>
#include <thread>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <unordered_map>
#include <tuple>
#include <vector>
#include <unistd.h>


// ---------------- routing counter (printed at exit with GEN9_INFO=1) ----------------

static std::atomic<long> n_graphs{0}, n_noop{0}, n_mm_cached{0}, n_mm_packed{0}, n_mm_percall{0}, n_mm_f16{0}, n_mm_f16_fallback{0},
                         n_ffn_fused{0}, n_ffn_fallback{0}, n_glu_alone{0}, n_glu_asked{0}, n_glu_declined{0};
static std::atomic<long> n_mm_batched{0}, n_epi_pack{0};
static std::atomic<long> n_mm_asked{0}, n_mm_declined_shape{0}, n_mm_declined_type{0}, n_mm_declined_batch{0},
                         n_mm_declined_hint{0}, n_mm_declined_gpu{0};

static std::atomic<long> n_mm_streamed{0};
static std::atomic<long> n_multi_groups{0}, n_multi_mm{0}, n_multi_overlap{0}, n_multi_fallback{0};
static std::atomic<long> n_ew_cpu_splits{0}, n_ew_cpu_nodes{0};
static std::atomic<long> n_ew_norm{0}, n_ew_norm_wb{0}, n_ew_gelu{0}, n_mm_f16in{0};
static std::atomic<long> n_ew_rms{0}, n_ew_rms_mul{0}, n_ew_add{0}, n_ew_mul{0}, n_ew_rope{0}, n_ew_sync_graphs{0}, n_ew_asked{0}, n_ew_declined{0};
static std::atomic<long> n_dequant{0}, n_dequant_f32{0}, n_dequant_gpu{0};
static std::atomic<long> n_epi{0}, n_epi_gelu{0}, n_epi_res{0}, n_epi_res_alias{0}, n_epi_fallback{0};
static std::atomic<long> n_normpack{0}, n_pa_used{0};
static std::atomic<double> t_dequant_s{0}, t_deq_alloc_s{0}, t_deq_cpu_s{0}, t_deq_pack_s{0}, t_deq_gpu_s{0};
// FLASH_ATTN_EXT (on by default, GEN9_ATTN=0 turns it off; docs/attention-gpu.md section 11)
static std::atomic<long> n_fa_asked{0}, n_fa_off{0}, n_fa_decl_type{0}, n_fa_decl_param{0}, n_fa_decl_shape{0}, n_fa_decl_layout{0},
                         n_fa_decl_nq{0}, n_fa_decl_mask{0}, n_fa_decl_gpu{0};
static std::atomic<long> n_fa_gpu{0}, n_fa_launch{0}, n_fa_rows{0}, n_fa_cpu_mask{0}, n_fa_cpu_rows{0}, n_fa_cpu_lib{0}, n_fa_cpu_err{0};
static std::atomic<long> n_fa_streams{0}, n_fa_streams_cpu{0}, n_fa_verify{0}, n_fa_dec{0};
static std::atomic<double> fa_verify_max{0.0};   // GEN9_ATTN_VERIFY: written from several threads
static void fa_verify_note(double nmse, std::atomic<double> & mx = fa_verify_max) {   // atomic max
    double m = mx.load(std::memory_order_relaxed);
    while (nmse > m && !mx.compare_exchange_weak(m, nmse, std::memory_order_relaxed)) {}
}
// GEN9_ATTN_VERIFY=1 (diagnostics): every FLASH_ATTN_EXT node that ran on the GPU is recomputed on ggml-cpu from the same
// inputs (same F16 K/V, mask, scale, softcap) and NMSE(GPU, CPU) is recorded per path (fa_verify). The GPU result is put back
// afterwards, so outputs are the same with and without verify. Each verified node waits for the GPU (also in GEN9_CHAIN /
// no-wait splits) and runs the attention twice: timings under verify are not representative.
enum { FAV_PLAIN, FAV_RUNS, FAV_GATHER, FAV_STREAMS, FAV_DEC, FAV_N };
static const char * fav_name[FAV_N] = { "plain (prefix mask or none)", "runs (per-sequence mask / kv_rows)", "gathered or F32 K/V",
                                        "KV streams", "decoding" };
static std::atomic<long> fav_n[FAV_N], fav_big[FAV_N];
static std::atomic<double> fav_max[FAV_N];
static const double FAV_TOL = 1e-8;   // NMSE above this is printed per node (first 20 per path) and counted
static bool fa_verify_on(void) { static const bool v = getenv("GEN9_ATTN_VERIFY") && strcmp(getenv("GEN9_ATTN_VERIFY"), "0") != 0; return v; }
static std::atomic<long> n_fa_f16gather{0}, n_ew_setrows{0}, n_nw_splits{0}, n_nw_overflow{0};
// GEN9_EW_VISION=0: CPY/CONT/DUP, UPSCALE and ROPE mode VISION stay on ggml-cpu (mtmd vision encoders, PaddleOCR-VL)
static bool vision_ops_on(void) { static const bool v = [] { const char * e = getenv("GEN9_EW_VISION"); return !(e && !strcmp(e, "0")); }(); return v; }
static bool mrope_on(void) { static const bool v = [] { const char * e = getenv("GEN9_EW_MROPE"); return e && !strcmp(e, "1"); }(); return v; }   // opt-in
static bool mm_nowait_on(void) { static const bool v = [] { const char * e = getenv("GEN9_MM_NOWAIT"); return e && !strcmp(e, "1"); }(); return v; }
// GEN9_MM_NOWAIT_M: largest M (tokens) of a no-wait split's products (default 16: decoding). Larger values queue prefill
// splits too (experiment, 2026-11-20: GPU idle between waits on Gen12); an FP16 overflow still fails the graph.
static int mm_nowait_m(void) { static const int v = [] { const char * e = getenv("GEN9_MM_NOWAIT_M"); const int m = e ? atoi(e) : 16; return m >= 1 ? m : 16; }(); return v; }   // FLASH_ATTN_EXT with F16 K/V gathered from another layout (fa_f16_gather_off)
// GEN9_CHAIN=1 (opt-in): queue all GPU work of a graph split and wait once, instead of once per MUL_MAT / attention.
// GEN9_CHAIN_BUDGET_MS (default 100): longest estimated GPU time queued in one submission (preemption timeout).
static bool chain_on(void) { static const bool v = [] { const char * e = getenv("GEN9_CHAIN"); return e && !strcmp(e, "1"); }(); return v; }
static double chain_budget_ms(void) { static const double v = [] { const char * e = getenv("GEN9_CHAIN_BUDGET_MS"); return e && atof(e) > 0 ? atof(e) : 100.0; }(); return v; }
static std::atomic<long> n_chain_splits{0}, n_chain_budget{0}, n_chain_fallback{0}, n_chain_overflow_fail{0};
static std::atomic<long> n_fa_f32kv{0}, n_mm_forced_f32{0}, n_ew_im2col{0}, n_ew_cpy{0}, n_ew_cpy_cpu{0}, n_ew_upscale{0}, n_ew_vrope{0};   // FLASH_ATTN_EXT with F32 K/V converted to FP16 (NeMo)
// GATED_DELTA_NET (Qwen3.5 linear attention): on the GPU / asked / declined / library error -> ggml-cpu. Opt-in (GEN9_GDN=1):
// on Gen9 the recurrent kernel is as fast as ggml-cpu with 8 threads (32 heads x 512 tokens: 24 vs 25 ms) and the extra
// splits made OvisOCR3 pp512 9 % slower (247 -> 226 t/s, kp 2026-11-22, results/gdn-ovisocr3-kp-2026-11-22.txt)
static std::atomic<long> n_gdn{0}, n_gdn_asked{0}, n_gdn_declined{0}, n_gdn_cpu{0}, n_ew_l2n{0};
static std::atomic<long> n_conv_pack{0}, n_conv_pack_fallback{0}, n_conv_deferred{0}, n_conv_ts{0};   // conv via gen9blas_im2col_nhwc_pack
static std::atomic<long> n_epi_act{0};   // MUL_MAT + bias + ReLU / SiLU in the epilogue
static bool gdn_off(void) { static const bool v = [] { const char * e = getenv("GEN9_GDN"); return !(e && !strcmp(e, "1")); }(); return v; }
static std::atomic<long> n_fa_tail{0}, n_fa_cpu_tail{0};   // n_k not a multiple of 16: rounded up on the GPU / V tail not finite
static std::atomic<long> n_fa_blk{0}, n_fa_blk_runs{0}, n_fa_blk_gather{0}, n_fa_cpu_blk{0};   // general masks (fa_mask_runs)
static std::atomic<double> t_fa_gpu_s{0}, t_fa_mask_s{0}, t_fa_cpu_s{0}, fa_flop{0};
// GEN9_PROF=1: wall time per graph_compute branch, with a wait after every elementwise op (as GEN9_EW_SYNC). GEMM and
// attention shares are right; elementwise ops carry their own wait (~0.2 ms each), which a normal run hides, so their
// share is overstated and the total is slower: compare PROF runs only with PROF runs (kcl's KCL_PHASES=1 for submit/wait).
enum { PR_FFN, PR_QKV, PR_EPI, PR_MM, PR_GLU, PR_RMS, PR_BINOP, PR_ROPE, PR_NORM, PR_GELU, PR_FA, PR_EWCPU, PR_GDN, PR_N };
static const char * pr_name[PR_N] = { "FFN fused", "Q/K/V group", "MUL_MAT+epilogue", "MUL_MAT", "GLU alone", "RMS_NORM(+MUL)",
                                      "ADD/MUL", "ROPE", "NORM", "GELU", "FLASH_ATTN", "elementwise on ggml-cpu",
                                      "GATED_DELTA_NET" };
static std::atomic<double> pr_t[PR_N], pr_flop[PR_N], pr_graph_s{0};
static std::atomic<long> pr_n[PR_N];
static bool prof_on(void) { static const bool v = getenv("GEN9_PROF") && atoi(getenv("GEN9_PROF")) != 0; return v; }

static void gen9_report(void) {
    fprintf(stderr, "gen9: FLASH_ATTN_EXT with KV streams on the GPU %ld (decoding kernel %ld), back to ggml-cpu %ld; GEN9_ATTN_VERIFY nodes %ld, max NMSE %.3e\n", n_fa_streams.load() + n_fa_dec.load(), n_fa_dec.load(), n_fa_streams_cpu.load(), n_fa_verify.load(), fa_verify_max.load());
    if (fa_verify_on()) {
        long tot = 0;
        for (int p = 0; p < FAV_N; p++) {
            tot += fav_n[p].load();
            fprintf(stderr, "gen9: GEN9_ATTN_VERIFY %-36s nodes %6ld  max NMSE %.3e  above %.0e: %ld\n", fav_name[p], fav_n[p].load(),
                    fav_max[p].load(), FAV_TOL, fav_big[p].load());
        }
        if (tot != n_fa_gpu.load())   // a GPU attention path without a fa_verify call
            fprintf(stderr, "gen9: WARNING GEN9_ATTN_VERIFY verified %ld of %ld FLASH_ATTN_EXT nodes run on the GPU\n", tot, n_fa_gpu.load());
    }
    fprintf(stderr, "gen9: no-wait splits (GEN9_MM_NOWAIT) %ld, failed on FP16 overflow %ld\n", n_nw_splits.load(), n_nw_overflow.load());
    if (n_chain_splits) fprintf(stderr, "gen9: chain splits (GEN9_CHAIN) %ld; budget flushes %ld; FP16 overflow: split recomputed on ggml-cpu %ld, failed %ld\n",
                               n_chain_splits.load(), n_chain_budget.load(), n_chain_fallback.load(), n_chain_overflow_fail.load());
    fprintf(stderr, "gen9: MUL_MAT groups on one input (Q/K/V) %ld covering %ld MUL_MATs; candidates refused for memory overlap %ld; "
            "outputs recomputed in F32 after FP16 overflow %ld\n", n_multi_groups.load(), n_multi_mm.load(), n_multi_overlap.load(),
            n_multi_fallback.load());
    fprintf(stderr, "gen9: splits with elementwise ops but no MUL_MAT / attention (their ops run on ggml-cpu inside GEN9) %ld, nodes %ld\n",
            n_ew_cpu_splits.load(), n_ew_cpu_nodes.load());
    fprintf(stderr, "gen9: whisper-type ops on the GPU: NORM %ld (with MUL+ADD fused %ld), GELU %ld; MUL_MAT with F16 activations %ld\n",
            n_ew_norm.load(), n_ew_norm_wb.load(), n_ew_gelu.load(), n_mm_f16in.load());
    fprintf(stderr, "gen9: MUL_MAT + bias fused in the epilogue %ld (+ GELU %ld, + residual %ld; residual left unfused because it "
            "aliases the output %ld; FP16 overflow -> unfused %ld)\n", n_epi.load(), n_epi_gelu.load(), n_epi_res.load(),
            n_epi_res_alias.load(), n_epi_fallback.load());
    fprintf(stderr, "gen9: LayerNorm writing the packed GEMM input %ld; MUL_MATs using it (no own packing) %ld\n",
            n_normpack.load(), n_pa_used.load());
    fprintf(stderr, "gen9: elementwise ops on the GPU: RMS_NORM %ld (with MUL fused %ld), ADD %ld, MUL %ld, ROPE %ld, SET_ROWS %ld; splits run with a "
            "wait per op (span not registered or GEN9_EW_SYNC) %ld; supports_op asked %ld, declined %ld\n", n_ew_rms.load(),
            n_ew_rms_mul.load(), n_ew_add.load(), n_ew_mul.load(), n_ew_rope.load(), n_ew_setrows.load(), n_ew_sync_graphs.load(), n_ew_asked.load(),
            n_ew_declined.load());
    fprintf(stderr, "gen9: graph_compute %ld; no-op nodes %ld; MUL_MAT run: cached weight %ld, packed now %ld, per call %ld; "
            "F16 weights %ld (recomputed in F32 after FP16 overflow: %ld); weights over the cache budget, packed per use %ld\n",
            n_graphs.load(), n_noop.load(), n_mm_cached.load(), n_mm_packed.load(), n_mm_percall.load(), n_mm_f16.load(), n_mm_f16_fallback.load(), n_mm_streamed.load());
    fprintf(stderr, "gen9: FFN blocks fused %ld (recomputed unfused after FP16 overflow: %ld); SWIGLU alone %ld; "
            "supports_op GLU asked %ld, declined %ld\n", n_ffn_fused.load(), n_ffn_fallback.load(), n_glu_alone.load(),
            n_glu_asked.load(), n_glu_declined.load());
    fprintf(stderr, "gen9: quantized weights dequantized %ld (on the GPU: %ld; to F32 because of FP16 range: %ld), %.2f s "
            "(GPU %.2f; CPU path: alloc %.2f, to_float+FP16 %.2f, pack_b %.2f)\n", n_dequant.load(), n_dequant_gpu.load(),
            n_dequant_f32.load(), t_dequant_s.load(), t_deq_gpu_s.load(), t_deq_alloc_s.load(), t_deq_cpu_s.load(), t_deq_pack_s.load());
    fprintf(stderr, "gen9: batched F32 MUL_MAT (one SGEMM per batch) %ld; GEMM epilogues writing the next GEMM's packed input %ld\n",
            n_mm_batched.load(), n_epi_pack.load());
    fprintf(stderr, "gen9: supports_op MUL_MAT asked %ld, declined: shape/layout %ld, type %ld, batch<32 %ld, hint %ld, no GPU %ld\n",
            n_mm_asked.load(), n_mm_declined_shape.load(), n_mm_declined_type.load(), n_mm_declined_batch.load(),
            n_mm_declined_hint.load(), n_mm_declined_gpu.load());
    fprintf(stderr, "gen9: supports_op FLASH_ATTN_EXT asked %ld, declined: GEN9_ATTN off %ld, type %ld, ALiBi/softcap/sinks %ld, "
            "shape/no binary %ld, layout %ld, n_q<min %ld, mask/kv_rows shape %ld, no GPU %ld\n", n_fa_asked.load(), n_fa_off.load(),
            n_fa_decl_type.load(), n_fa_decl_param.load(), n_fa_decl_shape.load(), n_fa_decl_layout.load(), n_fa_decl_nq.load(),
            n_fa_decl_mask.load(), n_fa_decl_gpu.load());
    if (n_mm_forced_f32) fprintf(stderr, "gen9: MUL_MAT forced to F32 (GEN9_MM_F32=1) %ld\n", n_mm_forced_f32.load());
    fprintf(stderr, "gen9: IM2COL on the GPU %ld; CPY/CONT/DUP on the GPU %ld (misaligned -> ggml-cpu %ld); UPSCALE %ld; ROPE vision %ld\n",
            n_ew_im2col.load(), n_ew_cpy.load(), n_ew_cpy_cpu.load(), n_ew_upscale.load(), n_ew_vrope.load());
    fprintf(stderr, "gen9: FLASH_ATTN_EXT with F32 K/V (converted to FP16 in the staging buffer) on the GPU %ld; F16 K/V gathered from another layout %ld\n", n_fa_f32kv.load(), n_fa_f16gather.load());
    fprintf(stderr, "gen9: FLASH_ATTN_EXT run on the GPU %ld (%ld launches, %ld with kv_rows), %.3f s, %.1f GFLOP (%.1f GFLOPS incl. "
            "pinning/submit/wait); mask analysis %.3f s; computed by ggml-cpu inside GEN9: mask not causal/full %ld, kv_rows not "
            "identity %ld, library declined %ld, GPU error %ld (%.3f s)\n", n_fa_gpu.load(), n_fa_launch.load(), n_fa_rows.load(),
            t_fa_gpu_s.load(), fa_flop.load() * 1e-9, t_fa_gpu_s.load() > 0 ? fa_flop.load() * 1e-9 / t_fa_gpu_s.load() : 0.0,
            t_fa_mask_s.load(), n_fa_cpu_mask.load(), n_fa_cpu_rows.load(), n_fa_cpu_lib.load(), n_fa_cpu_err.load(), t_fa_cpu_s.load());
    fprintf(stderr, "gen9: FLASH_ATTN_EXT with n_k not a multiple of 16: rounded up on the GPU %ld, V tail not finite -> ggml-cpu %ld\n",
            n_fa_tail.load(), n_fa_cpu_tail.load());
    fprintf(stderr, "gen9: FLASH_ATTN_EXT general masks (several sequences, wrapped cache, kv_rows not identity): on the GPU %ld "
            "(%ld runs, %ld with K/V gathered), computed by ggml-cpu %ld\n", n_fa_blk.load(), n_fa_blk_runs.load(),
            n_fa_blk_gather.load(), n_fa_cpu_blk.load());
    fprintf(stderr, "gen9: MUL_MAT + bias + ReLU/SiLU in the epilogue %ld\n", n_epi_act.load());
    fprintf(stderr, "gen9: conv as im2col packed straight into the GEMM input %ld of %ld deferred IM2COL (FP16 overflow -> unfused %ld; tap-shift %ld)\n",
            n_conv_pack.load(), n_conv_deferred.load(), n_conv_pack_fallback.load(), n_conv_ts.load());
    fprintf(stderr, "gen9: GATED_DELTA_NET on the GPU %ld (library error -> ggml-cpu %ld); supports_op asked %ld, declined %ld; L2_NORM on the GPU %ld\n",
            n_gdn.load(), n_gdn_cpu.load(), n_gdn_asked.load(), n_gdn_declined.load(), n_ew_l2n.load());
    if (prof_on()) {
        double sum = 0; for (int k = 0; k < PR_N; k++) sum += pr_t[k].load();
        fprintf(stderr, "gen9: PROF graph_compute %.3f s, of it in the branches below %.3f s (rest: loop, no-op nodes)\n",
                pr_graph_s.load(), sum);
        for (int k = 0; k < PR_N; k++) {
            if (!pr_n[k].load()) continue;
            const double t = pr_t[k].load(), f = pr_flop[k].load();
            fprintf(stderr, "gen9: PROF %-24s %7ld calls %9.3f s %5.1f %%", pr_name[k], pr_n[k].load(), t,
                    pr_graph_s.load() > 0 ? 100 * t / pr_graph_s.load() : 0.0);
            if (f > 0) fprintf(stderr, "  %9.1f GFLOP %6.1f GFLOPS", f * 1e-9, t > 0 ? f * 1e-9 / t : 0.0);
            fprintf(stderr, "\n");
        }
    }
}

// ---------------- GPU (lazy: first use) ----------------

static std::mutex gpu_mu;   // gen9blas keeps global state (work buffers, one queue)
// GEN9_CHAIN holds spans and the no-wait mode across a whole split, both process-wide: one chained split at a time.
// Taken before gpu_mu (inside a split), never after it. With -np N contexts this serializes the GEN9 splits (the GPU
// queue is serial anyway); without it a second context's span clear could invalidate the addresses of queued work.
static std::mutex chain_mu;

static bool gpu_ok(void) {
    static int state = -1;   // -1 not tried, 0 failed, 1 ready
    std::lock_guard<std::mutex> lk(gpu_mu);
    if (state < 0) {
        state = gen9blas_init() == 0;
        if (!state) fprintf(stderr, "gen9: GPU init failed (%s); declining everything\n", gen9blas_error());
    }
    return state == 1;
}

// ---------------- backend (stream) ----------------

struct wkey {
    const void * data; size_t nbytes; int type; int64_t ne0, ne1;
    bool operator<(const wkey & o) const { return std::tie(data, nbytes, type, ne0, ne1) < std::tie(o.data, o.nbytes, o.type, o.ne0, o.ne1); }
};
// Key of the conv weight-permutation caches: the weight's data pointer alone is not enough, the permutation depends on
// the geometry (a = C, b = KH*KW and c = 0 for tm_w; a = W3, b = KH, c = KW*C for tm_wg).
struct tmkey {
    const void * data; int a, b, c;
    bool operator<(const tmkey & o) const { return std::tie(data, a, b, c) < std::tie(o.data, o.a, o.b, o.c); }
};

// The cache lives until the last backend instance is freed (llama.cpp frees it with the context, before the model
// (design section 3.1): a data pointer cannot be reused for another weight while an entry exists.
struct packed_t { gen9blas_packed_b * P; int t; bool temp = false; };   // temp: not cached, free after use   // t: GEN9BLAS_S (F32 GEMM) or GEN9BLAS_HS (accurate FP16 GEMM)
// Packed weights are shared by every backend instance of the process (whisper.cpp -p N: one instance per state, same
// model): one cache, freed by the last instance. Guarded by gpu_mu like the rest of the library state.
struct gen9_wcache { std::map<wkey, packed_t> map; size_t bytes = 0; int refs = 0; };
static gen9_wcache g_wcache;
struct gen9_context {
    std::map<wkey, packed_t> & cache = g_wcache.map;
    size_t & cached_bytes = g_wcache.bytes;
    gen9_context() { std::lock_guard<std::mutex> lk(gpu_mu); g_wcache.refs++; }
    bool ew_sync = false, ew_pending = false, ew_cpu = false;   // ew_cpu: split without a waiting GPU call: elementwise ops on ggml-cpu
    bool gpu_failed = false;   // a wait failed (e.g. after a GPU reset): fail the graph instead of returning stale results
    bool spans = false;   // this split registered kcl spans (only then may it clear them: they are process-wide)
    // kcl spans are process-wide: a split that registers them must keep the span list to itself until it clears
    // them, or another backend instance's span_clear drops them under its queued work. A chained split already
    // holds chain_mu for its whole duration (chain_held); any other span-using split takes it here.
    bool chain_held = false;
    std::unique_lock<std::mutex> span_lock;
    bool nw = false;   // this split runs its products in gen9blas no-wait mode (GEN9_MM_NOWAIT=1, all MUL_MATs with M <= 16)   // ew_cpu: split without a waiting GPU call: elementwise ops on ggml-cpu
    double chain_ms = 0;   // GEN9_CHAIN: estimated GPU time queued since the last submission
    std::vector<char> done;   // per graph_compute: nodes already computed by a MUL_MAT group   // per graph_compute: wait after each elementwise op / ops queued, not waited for
    ggml_backend_t cpu = nullptr;   // ggml-cpu for FLASH_ATTN_EXT nodes whose mask turns out not to be supported (created on first use)
    // packed GEMM inputs written by LayerNorm (gen9blas_layer_norm_pack), per graph_compute; two buffers in turn: reusing
    // one drops its map entries, so a late consumer packs for itself (correct in any node order)
    struct pa_entry { gen9blas_packed_a * pa; const void * data; int M = 0, K = 0; };
    std::map<const struct ggml_tensor *, pa_entry> pa_map;
    gen9blas_packed_a * pa_pool[2] = { nullptr, nullptr };
    int pa_next = 0;
    // conv = channels-last IM2COL + MUL_MAT: the IM2COL is deferred and written straight as the packed GEMM input (K tap-major,
    // gen9blas_im2col_nhwc_pack) with the weight's K permuted to match (tm_w, kept for the cached packing); a consumer that
    // needs the real im2col tensor writes it first (materialize)
    std::set<const struct ggml_tensor *> im2col_deferred;
    std::map<tmkey, std::vector<ggml_fp16_t>> tm_w;
    std::map<tmkey, std::vector<ggml_fp16_t>> tm_wg;   // tm_w with each kernel row padded (tap-shift GEN9_CONV_TS_KPAD=1)
    gen9blas_packed_a * pa_conv[2] = { nullptr, nullptr };
    size_t pa_conv_bytes = 0;
    int pa_conv_next = 0;
    ~gen9_context() {
        for (auto * pa : pa_pool) gen9blas_packed_a_free(pa);
        for (auto * pa : pa_conv) gen9blas_packed_a_free(pa);
        if (cpu) ggml_backend_free(cpu);
        std::lock_guard<std::mutex> lk(gpu_mu);
        // Drop the cache entries keyed by this context's conv permutation vectors: those addresses die with the context,
        // and a later allocation could reuse them for another tensor of the same nbytes / type / shape (a weight of the
        // wrong model would then be reused). Only this context could have created them; queued work is assumed finished,
        // as for the packed_a buffers freed above.
        for (auto * m : { &tm_w, &tm_wg })
            for (auto & kv : *m) {
                if (!kv.second.data()) continue;
                for (auto it = cache.begin(); it != cache.end();) {
                    if (it->first.data != kv.second.data()) { ++it; continue; }
                    const wkey & k = it->first;
                    cached_bytes -= (size_t) ((k.ne1 + 15) / 16 * 16) * (size_t) ((k.ne0 + 31) / 32 * 32) * (k.type == GGML_TYPE_F32 ? 4 : 2);
                    gen9blas_packed_b_free(it->second.P);
                    it = cache.erase(it);
                }
            }
        if (--g_wcache.refs == 0) { for (auto & kv : cache) gen9blas_packed_b_free(kv.second.P); cache.clear(); cached_bytes = 0; }
    }
};

// Address inside a read-only, file-backed mapping (/proc/self/maps "r-.." with a path): such memory cannot change, so a
// packed copy of a tensor there stays valid. NeMo-Speech.cpp maps its GGUF this way without marking the buffer WEIGHTS.
// Ranges re-read when an address is not found (a model mapped later); GEN9_RO_WEIGHTS=0 turns this detection off.
static bool in_ro_file_map(const void * p) {
    static std::mutex mu; static std::vector<std::pair<uintptr_t, uintptr_t>> ro; static std::unordered_map<const void *, bool> memo;
    static const bool off = [] { const char * e = getenv("GEN9_RO_WEIGHTS"); return e && !strcmp(e, "0"); }();
    if (off || !p) return false;
    std::lock_guard<std::mutex> lk(mu);
    auto m = memo.find(p);
    if (m != memo.end()) return m->second;
    const uintptr_t a = (uintptr_t) p;
    auto find = [&] { for (auto & r : ro) if (a >= r.first && a < r.second) return true; return false; };
    bool hit = find();
    if (!hit) {
        ro.clear();
        if (FILE * f = fopen("/proc/self/maps", "r")) {
            char line[1024];
            while (fgets(line, sizeof line, f)) {
                unsigned long lo, hi; char perm[8]; unsigned long off_; char dev[16]; unsigned long ino; char path[768] = "";
                if (sscanf(line, "%lx-%lx %7s %lx %15s %lu %767s", &lo, &hi, perm, &off_, dev, &ino, path) >= 6 &&
                    perm[0] == 'r' && perm[1] == '-' && path[0] == '/' && ino != 0)
                    ro.push_back({ lo, hi });
            }
            fclose(f);
        }
        hit = find();
    }
    memo[p] = hit;
    return hit;
}
static bool is_weight(const struct ggml_tensor * w) {
    if (w->op != GGML_OP_NONE || w->view_src != nullptr || (w->flags & (GGML_TENSOR_FLAG_INPUT | GGML_TENSOR_FLAG_PARAM)) != 0 || !w->buffer)
        return false;
    return w->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS || in_ro_file_map(w->data);
}

static const char * gen9_backend_get_name(ggml_backend_t) { return "GEN9"; }

static void gen9_backend_free(ggml_backend_t backend) {
    delete (gen9_context *) backend->context;
    delete backend;
}

// Rows of w (any type with to_float: F16, quantized) as F32 or FP16 in a dense N x K buffer, 4 threads.
// Returns false if any value is not finite or (FP16 output) beyond the FP16 range.
static bool dequant_rows(const struct ggml_tensor * w, void * out, bool to_f16) {
    const int64_t K = w->ne[0], N = w->ne[1];
    const ggml_to_float_t to_float = ggml_get_type_traits(w->type)->to_float;
    std::atomic<bool> ok{true};
    auto work = [&](int64_t n0, int64_t n1) {
        std::vector<float> row(K);
        for (int64_t n = n0; n < n1; n++) {
            const void * src = (const char *) w->data + n * w->nb[1];
            float * f = to_f16 ? row.data() : (float *) out + n * K;
            to_float(src, f, K);
            for (int64_t i = 0; i < K; i++) if (!(fabsf(f[i]) <= (to_f16 ? 65504.0f : FLT_MAX))) { ok = false; break; }
            if (to_f16) ggml_fp32_to_fp16_row(f, (ggml_fp16_t *) out + n * K, K);
        }
    };
    const int nt = N >= 64 ? (int) std::min(8u, std::max(1u, std::thread::hardware_concurrency())) : 1;
    std::vector<std::thread> th;
    for (int i = 0; i < nt; i++) th.emplace_back(work, N * i / nt, N * (i + 1) / nt);
    for (auto & t : th) t.join();
    return ok;
}

// gen9blas GPU dequantization type for a ggml type, -1 if the GPU kernel does not handle it.
static int gpu_qtype(enum ggml_type t) {
    switch (t) {
        case GGML_TYPE_Q8_0: return GEN9BLAS_Q8_0;
        case GGML_TYPE_Q4_K: return GEN9BLAS_Q4_K;
        case GGML_TYPE_Q6_K: return GEN9BLAS_Q6_K;
        default: return -1;
    }
}

// Packs a weight for the GEMM: F32 -> SGEMM; F16 -> accurate FP16 GEMM; quantized -> dequantized to FP16 on the GPU (Q8_0, Q4_K,
// Q6_K; GEN9_CPU_DEQ=1: CPU) or on the CPU (step Q1, other types), or to F32 if any value does not fit FP16. Caller holds gpu_mu.
static packed_t pack_weight(const struct ggml_tensor * w) {
    const int K = (int) w->ne[0], N = (int) w->ne[1];
    if (w->type == GGML_TYPE_F32) return { gen9blas_pack_b(GEN9BLAS_S, 1, K, N, w->data, (int) (w->nb[1] / 4)), GEN9BLAS_S };
    if (w->type == GGML_TYPE_F16) return { gen9blas_pack_b(GEN9BLAS_HS, 1, K, N, w->data, (int) (w->nb[1] / 2)), GEN9BLAS_HS };
    auto now = [] { return std::chrono::steady_clock::now(); };
    auto secs = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) { return std::chrono::duration<double>(b - a).count(); };
    auto t0 = now();
    n_dequant++;
    const int qt = gpu_qtype(w->type);
    if (qt >= 0 && !getenv("GEN9_CPU_DEQ")) {   // dequantized on the GPU straight into the packed layout (bit-identical)
        int oor = 0;
        gen9blas_packed_b * P = gen9blas_pack_b_q(qt, K, N, w->data, w->nb[1], &oor);
        if (P && !oor && getenv("GEN9_DEQ_VERIFY")) {   // debug: same GEMM with the CPU-path packing must give the same bits
            std::vector<ggml_fp16_t> h((size_t) N * K);
            dequant_rows(w, h.data(), true);
            gen9blas_packed_b * P2 = gen9blas_pack_b(GEN9BLAS_HS, 1, K, N, h.data(), K);
            const int M = 32;
            std::vector<float> A((size_t) M * K), C1((size_t) M * N), C2((size_t) M * N);
            for (size_t i = 0; i < A.size(); i++) A[i] = (float) ((i * 2654435761u) % 2001) / 1000.0f - 1.0f;
            int nf = 0;
            gen9blas_gemm_pb_f16w(M, A.data(), K, P, C1.data(), N, &nf);
            gen9blas_gemm_pb_f16w(M, A.data(), K, P2, C2.data(), N, &nf);
            size_t bad = 0, first = (size_t) -1;
            for (size_t i = 0; i < C1.size(); i++) if (memcmp(&C1[i], &C2[i], 4)) { bad++; if (first == (size_t) -1) first = i; }
            fprintf(stderr, "gen9: verify %-28s %s K=%d N=%d nb1=%zu data%%64=%zu: %zu of %zu differ (first col %zu)\n", w->name,
                    ggml_type_name(w->type), K, N, (size_t) w->nb[1], (size_t) ((uintptr_t) w->data % 64), bad, C1.size(),
                    first == (size_t) -1 ? 0 : first % N);
            gen9blas_packed_b_free(P2);
        }
        if (P && !oor) {
            n_dequant_gpu++;
            const double t = secs(t0, now());
            t_deq_gpu_s = t_deq_gpu_s + t; t_dequant_s = t_dequant_s + t;
            return { P, GEN9BLAS_HS };
        }
        if (P) gen9blas_packed_b_free(P);   // beyond FP16: the CPU path below packs it as F32
        else fprintf(stderr, "gen9: GPU dequantization of %s failed (%s); CPU path\n", w->name, gen9blas_error());
        t0 = now();
    }
    std::vector<ggml_fp16_t> h((size_t) N * K);
    packed_t r;
    auto t1 = now();
    const bool fits = dequant_rows(w, h.data(), true);
    auto t2 = now();
    t_deq_alloc_s = t_deq_alloc_s + secs(t0, t1); t_deq_cpu_s = t_deq_cpu_s + secs(t1, t2);
    if (fits) {
        r = { gen9blas_pack_b(GEN9BLAS_HS, 1, K, N, h.data(), K), GEN9BLAS_HS };
        t_deq_pack_s = t_deq_pack_s + secs(t2, now());
    } else {
        h.clear(); h.shrink_to_fit();
        std::vector<float> f((size_t) N * K);
        dequant_rows(w, f.data(), false);
        r = { gen9blas_pack_b(GEN9BLAS_S, 1, K, N, f.data(), K), GEN9BLAS_S };
        n_dequant_f32++;
    }
    t_dequant_s = t_dequant_s + secs(t0, now());
    return r;
}

// Budget for packed weights kept on the GPU (they live in system RAM next to llama's mmap of the model): GEN9_CACHE_MB,
// default 40 % of physical memory. Weights are cached in first-use order until the budget is full; the rest are packed
// again on every use and freed (a forward pass touches weights cyclically, so keeping the first ones beats LRU).
static size_t cache_budget(void) {
    static size_t v = 0;
    if (!v) {
        const char * e = getenv("GEN9_CACHE_MB");
        v = e && atof(e) > 0 ? (size_t) (atof(e) * 1048576.0) : (size_t) sysconf(_SC_PHYS_PAGES) * (size_t) sysconf(_SC_PAGE_SIZE) / 10 * 4;
    }
    return v;
}

// Packed weight from the cache (packed on first use), or packed for this use only (r.temp) when over the budget.
// Caller holds gpu_mu and frees a temp result with release().
static packed_t get_packed(gen9_context * ctx, const struct ggml_tensor * w) {
    wkey k = { w->data, ggml_nbytes(w), (int) w->type, w->ne[0], w->ne[1] };
    auto it = ctx->cache.find(k);
    if (it != ctx->cache.end()) { n_mm_cached++; return it->second; }
    const size_t bytes = (size_t) ((w->ne[1] + 15) / 16 * 16) * (size_t) ((w->ne[0] + 31) / 32 * 32) * (w->type == GGML_TYPE_F32 ? 4 : 2);
    packed_t r = pack_weight(w);
    if (!r.P) { fprintf(stderr, "gen9: pack_b %s failed: %s\n", w->name, gen9blas_error()); return r; }
    if (ctx->cached_bytes + bytes > cache_budget()) { r.temp = true; n_mm_streamed++; return r; }
    ctx->cache[k] = r; ctx->cached_bytes += bytes; n_mm_packed++;
    return r;
}

// Wait for queued work. A failure (kcl reports a GPU reset only on the first wait after it, then advances its
// sequence counter) must fail the graph: the results of the lost work are stale, not an error the GPU reports later.
static bool gpu_wait(gen9_context * ctx) {
    if (!gen9blas_flush()) return true;
    fprintf(stderr, "gen9: flush failed: %s\n", gen9blas_error());
    ctx->gpu_failed = true;
    return false;
}
static void release(gen9_context * ctx, const packed_t & p) {   // flush: no-wait work may still read it
    if (p.temp && p.P) { gpu_wait(ctx); gen9blas_packed_b_free(p.P); }
}

// Batched F32 x F32 MUL_MAT (attention scores and values over heads; PP-DocLayoutV3's AIFI and decoder self-attention ran on
// ggml-cpu, ~40 ms per page with the splits around them): one SGEMM per batch, rows contiguous, any batch strides, w broadcast
// over x's batches. GEN9_MM_BATCHED=0 turns it off.
static bool mm_batched_ok(const struct ggml_tensor * op) {
    static const bool off = getenv("GEN9_MM_BATCHED") && !atoi(getenv("GEN9_MM_BATCHED"));
    const struct ggml_tensor * w = op->src[0], * x = op->src[1];
    return !off && w->type == GGML_TYPE_F32 && x->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && (w->ne[2] > 1 || x->ne[2] > 1) &&
           w->ne[3] == 1 && x->ne[3] == 1 && op->ne[3] == 1 && x->ne[2] % w->ne[2] == 0 && op->ne[2] == x->ne[2] && w->nb[0] == 4 &&
           x->nb[0] == 4 && w->nb[1] % 4 == 0 && x->nb[1] % 4 == 0 && w->nb[2] % 4 == 0 && x->nb[2] % 4 == 0 && ggml_is_contiguous(op) &&
           w->ne[0] <= INT_MAX && w->ne[1] <= INT_MAX && x->ne[1] <= INT_MAX && op->ne[0] >= 16 && op->ne[1] >= 16 && w->ne[0] >= 8 &&
           (w->ne[2] > 1 ? w->ne[2] : x->ne[2]) <= 64;
}
static bool gen9_mul_mat_batched(struct ggml_tensor * dst) {
    const struct ggml_tensor * w = dst->src[0], * x = dst->src[1];
    const int K = (int) w->ne[0], N = (int) w->ne[1], M = (int) x->ne[1], rep = (int) (x->ne[2] / w->ne[2]);
    std::lock_guard<std::mutex> lk(gpu_mu);
    // one batched SGEMM (one wait) when the batch strides are uniform: w per batch, or broadcast (stride 0)
    if (rep == 1 || w->ne[2] == 1) {
        const int64_t sb = w->ne[2] == 1 ? 0 : (int64_t) (w->nb[2] / 4);
        if (gen9blas_gemm_batched(GEN9BLAS_S, 0, 1, M, N, K, 1.0, x->data, (int) (x->nb[1] / 4), (int64_t) (x->nb[2] / 4), w->data,
                                  (int) (w->nb[1] / 4), sb, 0.0, dst->data, (int) (dst->nb[1] / 4), (int64_t) (dst->nb[2] / 4),
                                  (int) x->ne[2])) { fprintf(stderr, "gen9: batched gemm failed: %s\n", gen9blas_error()); return false; }
        n_mm_batched++;
        return true;
    }
    for (int64_t b = 0; b < x->ne[2]; b++) {
        const char * xb = (const char *) x->data + b * x->nb[2], * wb = (const char *) w->data + (b / rep) * w->nb[2];
        char * db = (char *) dst->data + b * dst->nb[2];
        if (gen9blas_gemm(GEN9BLAS_S, 0, 1, M, N, K, 1.0, xb, (int) (x->nb[1] / 4), wb, (int) (w->nb[1] / 4), 0.0, db,
                          (int) (dst->nb[1] / 4))) { fprintf(stderr, "gen9: batched gemm failed: %s\n", gen9blas_error()); return false; }
    }
    n_mm_batched++;
    return true;
}

// packed GEMM input of x (LayerNorm pack or a previous GEMM's epilogue pack): by tensor, else by data pointer for a view of
// the same rows (the runner's 1x1 conv reads reshape views of the previous conv's output)
static gen9blas_packed_a * pa_find(gen9_context * ctx, const struct ggml_tensor * x) {
    auto it = ctx->pa_map.find(x);
    // by tensor only: ggml-alloc gives freed memory to other tensors of the same shape, so a data-pointer match can be stale.
    // The shape check catches a reused tensor object whose data pointer now holds another tensor of another shape; it
    // cannot catch one of the same shape (that needs a per-graph-run id, which ggml does not provide).
    return it != ctx->pa_map.end() && it->second.data == x->data && it->second.M == (int) ggml_nrows(x) &&
           it->second.K == (int) x->ne[0] ? it->second.pa : nullptr;
}
// epilogue pack (GEN9_EPI_PACK=0 off): when a later MUL_MAT of this graph reads out's rows as its F32 input with an FP16 weight,
// the GEMM writing out also writes them as that MUL_MAT's packed input (pk_a3_f32v skipped, bit-identical)
static const struct ggml_tensor * epi_pack_reader;   // the reading MUL_MAT's src1 found by the last epi_pack_slot
static gen9blas_packed_a * epi_pack_slot(gen9_context * ctx, struct ggml_cgraph * cg, int from, const struct ggml_tensor * out) {
    epi_pack_reader = nullptr;
    // opt-in GEN9_EPI_PACK=1: correct (A/B golden) but no gain on UHD 620 (PP-DocLayoutV3: 27 of 147 packings replaced, page unchanged)
    static const bool off = !(getenv("GEN9_EPI_PACK") && atoi(getenv("GEN9_EPI_PACK")));
    if (off || !gen9blas_has(GEN9BLAS_FEAT_EPILOG_PACK) || out->type != GGML_TYPE_F32 || !ggml_is_contiguous(out)) return nullptr;
    const int64_t N = out->ne[0], M = ggml_nrows(out);
    bool found = false;
    for (int j = from; j < cg->n_nodes && !found; j++) {
        const struct ggml_tensor * n = cg->nodes[j];
        if (n->op != GGML_OP_MUL_MAT) continue;
        const struct ggml_tensor * x = n->src[1], * w = n->src[0];
        // x must be out itself or a view chain of it (not a later tensor that got out's memory)
        const struct ggml_tensor * b = x;
        while (b && b != out && (b->op == GGML_OP_RESHAPE || b->op == GGML_OP_VIEW)) b = b->src[0];
        found = b == out && x->data == out->data && x->type == GGML_TYPE_F32 && x->ne[0] == N && ggml_nrows(x) == M &&
                x->nb[1] == (size_t) N * 4 && x->ne[2] == 1 && w->type == GGML_TYPE_F16 && is_weight(w) && w->ne[0] == N;
        if (found) epi_pack_reader = x;
    }
    if (!found) return nullptr;
    const int s = ctx->pa_next++ & 1;
    if (!ctx->pa_pool[s]) ctx->pa_pool[s] = gen9blas_packed_a_create();
    gen9blas_packed_a * pa = ctx->pa_pool[s];
    for (auto it = ctx->pa_map.begin(); it != ctx->pa_map.end();) it = it->second.pa == pa ? ctx->pa_map.erase(it) : std::next(it);
    return pa;
}

// dst[M x N] = src1[M x K] . src0^T with src0 stored N x K row-major: gemm(A = src1, B = src0 transposed).
// F32 weights: SGEMM. F16 and quantized weights: accurate FP16 GEMM (gemm_pb_f16w); a call whose result overflows FP16 is
// recomputed with the weights converted to F32 (rare: largest chunk sum seen on Qwen2.5-1.5B is 25x below the limit).
static bool gen9_mul_mat(gen9_context * ctx, struct ggml_tensor * dst) {
    const struct ggml_tensor * w = dst->src[0], * x = dst->src[1];
    const int K = (int) w->ne[0], N = (int) w->ne[1], M = (int) x->ne[1];
    const bool xh = x->type == GGML_TYPE_F16;   // FP16 activations (ggml conv_1d: F16 kernel as src1, im2col as src0)
    const int lda = (int) (x->nb[1] / ggml_type_size(x->type)), ldc = (int) (dst->nb[1] / sizeof(float));
    std::vector<float> xf;   // F32 copy of FP16 activations, only for the F32 paths
    auto x_f32 = [&]() -> const float * {
        if (!xh) return (const float *) x->data;
        if (xf.empty()) { if (ctx->ew_pending) { gpu_wait(ctx); ctx->ew_pending = false; }   // x read on the CPU; gpu_mu held
            xf.resize((size_t) M * K); for (int r = 0; r < M; r++) ggml_fp16_to_fp32_row((const ggml_fp16_t *) x->data + (size_t) r * lda, xf.data() + (size_t) r * K, K); }
        return xf.data();
    };
    const int ldf = xh ? K : lda;
    if (xh) n_mm_f16in++;
    std::lock_guard<std::mutex> lk(gpu_mu);
    packed_t p;
    bool temp = false;
    if (is_weight(w)) {
        p = get_packed(ctx, w);
        if (!p.P) return false;
        temp = p.temp;
    } else {
        n_mm_percall++;
        if (w->type == GGML_TYPE_F32) {
            if (gen9blas_gemm(GEN9BLAS_S, 0, 1, M, N, K, 1.0, x_f32(), ldf, w->data, (int) (w->nb[1] / 4), 0.0, dst->data, ldc)) {
                fprintf(stderr, "gen9: gemm failed: %s\n", gen9blas_error()); return false;
            }
            return true;
        }
        if (ctx->ew_pending) { gpu_wait(ctx); ctx->ew_pending = false; }   // pack_weight reads w on the CPU; gpu_mu held
        p = pack_weight(w);
        if (!p.P) { fprintf(stderr, "gen9: pack_b failed: %s\n", gen9blas_error()); return false; }
        temp = true;
    }
    int rc;
    if (p.t == GEN9BLAS_S) rc = gen9blas_gemm_pb(0, M, 1.0, x_f32(), ldf, p.P, 0.0, dst->data, ldc);
    else {
        int nonfinite = 0;
        n_mm_f16++;
        gen9blas_packed_a * fpa = xh ? nullptr : pa_find(ctx, x);
        if (fpa) {   // input packed by the LayerNorm or the GEMM epilogue that produced it
            n_pa_used++;
            rc = gen9blas_gemm_pa_f16w_ex(fpa, p.P, (float *) dst->data, ldc, nullptr, 0, nullptr, 0, &nonfinite);
        } else
            rc = xh ? gen9blas_gemm_pb_f16w_h(M, (const uint16_t *) x->data, lda, p.P, (float *) dst->data, ldc, &nonfinite)
                    : gen9blas_gemm_pb_f16w(M, (const float *) x->data, lda, p.P, (float *) dst->data, ldc, &nonfinite);
        if (!rc && nonfinite) {   // FP16 overflow somewhere: recompute this call in F32
            n_mm_f16_fallback++;
            std::vector<float> wf((size_t) N * K);
            dequant_rows(w, wf.data(), false);
            rc = gen9blas_gemm(GEN9BLAS_S, 0, 1, M, N, K, 1.0, x_f32(), ldf, wf.data(), K, 0.0, dst->data, ldc);
        }
    }
    if (temp) { if (ctx->nw) gpu_wait(ctx); gen9blas_packed_b_free(p.P); }   // no-wait: the GPU may still read it
    if (rc) { fprintf(stderr, "gen9: MUL_MAT %s failed: %s\n", w->name, gen9blas_error()); return false; }
    return true;
}

// SWIGLU (split form: dst = silu(src0) * src1) on the CPU, for the rare node that is not fused (e.g. eval callbacks
// that hand over single nodes). Single-threaded: correct, not fast; the counter shows if it happens in normal runs.
static void gen9_glu_alone(struct ggml_tensor * dst) {
    const struct ggml_tensor * a = dst->src[0], * b = dst->src[1];
    const int64_t nc = dst->ne[0], nr = ggml_nrows(dst);
    for (int64_t r = 0; r < nr; r++) {
        const float * x = (const float *) ((const char *) a->data + r * a->nb[1]);
        const float * g = (const float *) ((const char *) b->data + r * b->nb[1]);
        float * y = (float *) ((char *) dst->data + r * dst->nb[1]);
        for (int64_t i = 0; i < nc; i++) y[i] = x[i] / (1.0f + expf(-x[i])) * g[i];
    }
    n_glu_alone++;
}

// FFN fusion is on by default since 2026-11-13 evening (GEN9_FFN=0 turns it off). It was opt-in while attention ran on
// the CPU and lost the shared 25 W budget to the GPU (results/ggml-backend-ffn-fusion-2026-11-13.txt); with GPU attention
// and quantized weights accepted it is faster in every pair and not costlier in energy
// (results/ggml-backend-ffn-quantized-2026-11-13.txt).
static bool ffn_off(void) { static const bool v = [] { const char * e = getenv("GEN9_FFN"); return e && !strcmp(e, "0"); }(); return v; }

// Weights the fused FFN takes: F16, or a quantized type with to_float (dequantized into the same HS packed layout; a
// weight that falls back to F32 because of the FP16 range is rejected later by the g/u/d .t == HS check). Until
// 2026-11-13 only F16 was accepted, so GEN9_FFN=1 never fused on Q4_K_M / Q8_0 models (GEN9_INFO "fused 0").
static bool ffn_weight_type(enum ggml_type t) {
    return t == GGML_TYPE_F16 || (ggml_is_quantized(t) && ggml_get_type_traits(t)->to_float != nullptr);
}

static bool is_f16_weight_mm(const struct ggml_tensor * n) {
    return n->op == GGML_OP_MUL_MAT && ffn_weight_type(n->src[0]->type) && is_weight(n->src[0]);
}

// Gated FFN block at nodes i..i+3: two MUL_MATs on the same input (gate, up; either order), SWIGLU of the two, MUL_MAT
// (down) of the SWIGLU; F16 weights; the three intermediates used only inside the block (ggml_node_has_n_uses counts
// over the whole graph, also when this split is a view of it). Returns true if computed fused.
static bool gen9_try_ffn(gen9_context * ctx, struct ggml_cgraph * cg, int i) {
    if (ffn_off() || i + 3 >= cg->n_nodes) return false;
    struct ggml_tensor * m0 = cg->nodes[i], * m1 = cg->nodes[i + 1], * glu = cg->nodes[i + 2], * down = cg->nodes[i + 3];
    if (!is_f16_weight_mm(m0) || !is_f16_weight_mm(m1) || !is_f16_weight_mm(down)) return false;
    if (glu->op != GGML_OP_GLU || ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || !glu->src[1]) return false;
    if (m0->src[1] != m1->src[1] || down->src[1] != glu) return false;
    struct ggml_tensor * gate = glu->src[0], * up = glu->src[1];
    if (!((gate == m0 && up == m1) || (gate == m1 && up == m0))) return false;
    if (!ggml_node_has_n_uses(cg, i, 1) || !ggml_node_has_n_uses(cg, i + 1, 1) || !ggml_node_has_n_uses(cg, i + 2, 1)) return false;
    const struct ggml_tensor * x = m0->src[1];
    if (x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || x->ne[2] != 1 || x->ne[3] != 1) return false;
    if (gate->src[0]->ne[1] != down->src[0]->ne[0] || up->src[0]->ne[1] != gate->src[0]->ne[1]) return false;
    std::lock_guard<std::mutex> lk(gpu_mu);
    const packed_t g = get_packed(ctx, gate->src[0]), u = get_packed(ctx, up->src[0]), d = get_packed(ctx, down->src[0]);
    struct rel3 { gen9_context * ctx; const packed_t & a, & b, & c; ~rel3() { release(ctx, a); release(ctx, b); release(ctx, c); } } rel{ ctx, g, u, d };
    if (!g.P || !u.P || !d.P || g.t != GEN9BLAS_HS || u.t != GEN9BLAS_HS || d.t != GEN9BLAS_HS) return false;
    gen9blas_packed_b * Pg = g.P, * Pu = u.P, * Pd = d.P;
    int nonfinite = 0;
    const int M = (int) x->ne[1];
    if (gen9blas_ffn_f16w(M, (const float *) x->data, (int) (x->nb[1] / sizeof(float)), Pg, Pu, Pd, (float *) down->data,
                          (int) (down->nb[1] / sizeof(float)), &nonfinite)) {
        fprintf(stderr, "gen9: ffn_f16w failed: %s\n", gen9blas_error()); return false;
    }
    if (nonfinite) { n_ffn_fallback++; return false; }   // the caller recomputes the four nodes one by one
    n_ffn_fused++;
    return true;
}

static void gen9_shape(const struct ggml_tensor * t, long ne[4], long nb[4]) {
    for (int k = 0; k < 4; k++) { ne[k] = (long) t->ne[k]; nb[k] = (long) t->nb[k]; }
}

// ---------------- FLASH_ATTN_EXT (docs/attention-gpu.md section 11) ----------------
// On by default (see attn_on below; GEN9_ATTN=0 turns it off). supports_op accepts what the library's kernels take: F16 K/V, F32 Q/O in llama.cpp's layouts,
// no ALiBi / soft-capping / sinks, a (D, G, H_kv) with a built-in binary, n_q >= 32. The mask contents are only known at
// compute time: the kernel masks by index (token t sees the first vis0 + dvis*t keys), so the mask must be exactly that
// pattern (0 then -inf in every row; llama.cpp's single-sequence causal mask, or no mask); with kv_rows the listed rows
// must be the identity over the visible columns. Anything else (several sequences, holes after a context shift, SWA,
// a mask with other values) is computed by ggml-cpu inside this backend (counted).
// n_k need not be a multiple of 16 when there is no mask and the KV tensor behind the views has the rows up to the next
// multiple (whisper.cpp's encoder: 1500 keys, buffer of 1536 rows); see fa_rows_behind.
// On by default since 2026-11-13 (measured on HD 530 and UHD 620, docs/attention-gpu.md section 11); GEN9_ATTN=0 turns it off.
static bool attn_on(void) { static const bool v = !getenv("GEN9_ATTN") || atoi(getenv("GEN9_ATTN")) != 0; return v; }

static float fa_param(const struct ggml_tensor * op, int i) { float v; memcpy(&v, (const float *) op->op_params + i, sizeof v); return v; }

// Key rows of K / V readable behind the view: rows up to the end of the tensor the view points into (view_src is the
// root tensor in ggml). A key count that is not a multiple of 16 (whisper.cpp's encoder: n_k = 1500 in a KV buffer
// padded to 1536 rows and zeroed at creation) is rounded up to 16 when these rows exist; the kernel masks keys >= vis0
// by substitution (-1e30 into the score lanes, asm/attn_gen.py mask()), so whatever K holds there is harmless, but
// p = 0 times a non-finite V value is NaN: the V tail is checked at compute time (gen9_flash_attn).
static int64_t fa_rows_behind(const struct ggml_tensor * t, size_t row) {
    if (!t->view_src) return t->ne[1];
    return (int64_t) ((ggml_nbytes(t->view_src) - t->view_offs) / row);
}

// Any FP16 in v[0..n) with an all-ones exponent (Inf or NaN)? Four lanes per 64-bit word: per lane the exponent
// field (x & 0x7C00) + 0x0400 carries into the sign bit exactly when it was all ones, and no lane carries into
// the next (max 0x8000 < 0x10000).
static bool any_nonfinite_f16(const uint16_t * v, size_t n) {
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        uint64_t w; memcpy(&w, v + i, sizeof w);
        const uint64_t e = w & 0x7C007C007C007C00ull;
        if ((e + 0x0400040004000400ull) & 0x8000800080008000ull) return true;
    }
    for (; i < n; i++) if ((v[i] & 0x7C00) == 0x7C00) return true;
    return false;
}

// F32 K/V (NeMo-Speech.cpp's RoPE encoder: K = RoPE output, V = a view of the fused QKV projection, both permuted):
// no mask, no kv_rows; any K/V row and head strides with contiguous D. gen9_flash_attn_f32kv converts them to FP16 in
// the kernel's layout ([key][head][d], rows padded with zeros to a multiple of 16) in the staging buffer. Q and the
// output in llama.cpp's layouts, as for F16 K/V. On by default; GEN9_ATTN_F32KV=0 turns it off. With the conversion on
// the CPU (one thread, under gpu_mu) it was slower than ggml-cpu (gp: 1 h 111 -> 134 s); on the GPU (gen9blas_cvt_f16_heads)
// and with n_q not divisible by 4 handled (NeMo's chunks of 265 / 530 rows were declined before), 1 h 99 -> 81 s.
// F16 K/V in another layout than llama.cpp's KV cache (mtmd's vision encoders: K/V cast to F16 from permuted views,
// [head][key][d]; PaddleOCR-VL): same staging path, the rows gathered by the CPU (memcpy of D halves per key and head;
// ~20 MB per layer for PaddleOCR-VL, a few ms against ~0.5 s of attention). GEN9_ATTN_F16GATHER=0 turns it off.
static bool fa_f16_gather_off(void) { static const bool v = [] { const char * e = getenv("GEN9_ATTN_F16GATHER"); return e && !strcmp(e, "0"); }(); return v; }

// Smallest query count (tokens per node) taken by FLASH_ATTN_EXT: GEN9_FA_MIN_NQ, default 32. Below it ggml-cpu computes the
// node; with llama-server's ubatches this makes a sequence's vectors depend on how the server split it (a short last
// ubatch goes to the CPU). GEN9_FA_MIN_NQ=1 keeps every node on the GPU (docs: gen9-gpu-blas docs/gen12lp.md section 13).
static int fa_min_nq(void) {
    static const int v = [] { const char * e = getenv("GEN9_FA_MIN_NQ"); const int n = e ? atoi(e) : 32; return n >= 1 ? n : 32; }();
    return v;
}
static bool fa_f32kv_ok(const struct ggml_tensor * op) {
    static const bool off32 = [] { const char * e = getenv("GEN9_ATTN_F32KV"); return e && !strcmp(e, "0"); }();
    const struct ggml_tensor * q = op->src[0], * k = op->src[1], * v = op->src[2];
    const bool off = k->type == GGML_TYPE_F16 ? fa_f16_gather_off() : off32;
    if (off || q->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32 || op->src[3] || op->src[4] || op->src[5] ||
        fa_param(op, 1) != 0.0f || fa_param(op, 2) != 0.0f) { n_fa_decl_type++; return false; }
    const int64_t D = q->ne[0], nq = q->ne[1], H = q->ne[2], nk = k->ne[1], HKV = k->ne[2];
    if (k->ne[0] != D || v->ne[0] != D || v->ne[1] != nk || v->ne[2] != HKV || q->ne[3] != 1 || k->ne[3] != 1 || v->ne[3] != 1 ||
        HKV <= 0 || H % HKV || nk > INT_MAX || !gpu_ok() || !gen9blas_attn_supported((int) D, (int) H, (int) HKV)) {
        if (!gpu_ok()) n_fa_decl_gpu++; else n_fa_decl_shape++;
        return false;
    }
    const size_t es = k->type == GGML_TYPE_F16 ? 2 : 4;
    if (q->nb[0] != 4 || q->nb[1] != (size_t) (H * D * 4) || q->nb[2] != (size_t) (D * 4) || k->nb[0] != es || v->nb[0] != es ||
        !ggml_is_contiguous(op) || op->ne[0] != D || op->ne[1] != H || op->ne[2] != nq || op->ne[3] != 1) { n_fa_decl_layout++; return false; }
    if (nq < fa_min_nq()) { n_fa_decl_nq++; return false; }
    return true;
}

// GEN9_INFO: each declined FLASH_ATTN_EXT shape once (D, H, H_kv, n_q, n_k, mask, kv_rows, K/V type and strides)
static void fa_shape_info(const struct ggml_tensor * op, const char * why) {
    if (!getenv("GEN9_INFO")) return;
    static std::set<std::string> seen; static std::mutex seen_mu;   // supports_op may be called from several threads
    const struct ggml_tensor * q = op->src[0], * k = op->src[1], * v = op->src[2];
    char b[400];
    snprintf(b, sizeof b, "gen9: FA declined (%s): D %ld H %ld HKV %ld n_q %ld n_k %ld q.ne3 %ld k.ne3 %ld mask %s rows %s K %s nb %zu/%zu/%zu V nb %zu/%zu/%zu",
             why, (long) q->ne[0], (long) q->ne[2], (long) k->ne[2], (long) q->ne[1], (long) k->ne[1], (long) q->ne[3], (long) k->ne[3],
             op->src[3] ? "yes" : "no", op->src[5] ? "yes" : "no", ggml_type_name(k->type), k->nb[1], k->nb[2], k->nb[3], v->nb[1], v->nb[2], v->nb[3]);
    { std::lock_guard<std::mutex> lk(seen_mu); if (!seen.insert(b).second) return; }
    fprintf(stderr, "%s\n", b);
}

// KV streams (llama-server -np N, ggml ne[3] = streams): F16 K/V in llama.cpp's per-stream cache layout, one F16 mask per
// stream (or one for all), no kv_rows; any n_q (decoding: 1 per stream). gen9blas_attn_f16kv_streams. Opt-in: GEN9_ATTN_STREAMS=1
// (no measured gain on whole PaddleOCR-VL pages yet: kp-docsearch docs/plan-paddle-gen9.md).
// Decoding (n_q <= 32 per stream, GEN9_ATTN_DEC_MAXQ; D 128, G <= 8; measured: n_q 32 2.4x ggml-cpu, 64 / 128 slower): gen9blas_attn_dec reads K/V in the cache layout in place (no transposed
// copy), split over keys; on by default, GEN9_ATTN_DEC=0 turns it off. Larger n_q: the streams kernel above (opt-in).
static bool fa_dec_on(void) { static const bool v = [] { const char * e = getenv("GEN9_ATTN_DEC"); return !(e && !strcmp(e, "0")); }(); return v; }
static const int64_t FA_DEC_MAXQ = [] { const char * e = getenv("GEN9_ATTN_DEC_MAXQ"); return (int64_t) (e && atoi(e) > 0 ? atoi(e) : 32); }();
static bool fa_dec_ok(const struct ggml_tensor * op) {
    const struct ggml_tensor * q = op->src[0], * k = op->src[1], * v = op->src[2], * m = op->src[3];
    const int64_t D = q->ne[0], nq = q->ne[1], H = q->ne[2], ns = q->ne[3], nk = k->ne[1], HKV = k->ne[2];
    return fa_dec_on() && nq <= FA_DEC_MAXQ && D == 128 && HKV > 0 && H % HKV == 0 && gpu_ok() && gen9blas_attn_dec_supported((int) D, (int) H, (int) HKV) &&
        k->ne[3] == ns && v->ne[3] == ns && k->ne[0] == D && v->ne[0] == D && v->ne[1] == nk && v->ne[2] == HKV && nk <= INT_MAX && ns <= 64 &&
        !op->src[5] && q->nb[0] == 4 && q->nb[1] % 4 == 0 && q->nb[2] % 4 == 0 && q->nb[3] % 4 == 0 &&
        k->nb[0] == 2 && k->nb[1] % 16 == 0 && k->nb[2] % 16 == 0 && k->nb[3] % 2 == 0 &&
        v->nb[0] == 2 && v->nb[1] % 16 == 0 && v->nb[2] % 16 == 0 && v->nb[3] % 2 == 0 &&
        ggml_is_contiguous(op) && op->ne[0] == D && op->ne[1] == H && op->ne[2] == nq && op->ne[3] == ns &&
        m && m->type == GGML_TYPE_F16 && m->nb[0] == 2 && m->ne[0] == nk && m->ne[1] >= nq && m->ne[2] == 1 &&
        (m->ne[3] == ns || m->ne[3] == 1);
}
static bool fa_streams_ok(const struct ggml_tensor * op) {
    static const bool off = [] { const char * e = getenv("GEN9_ATTN_STREAMS"); return !(e && !strcmp(e, "1")); }();   // opt-in
    if (fa_dec_ok(op)) return true;
    const struct ggml_tensor * q = op->src[0], * k = op->src[1], * v = op->src[2], * m = op->src[3];
    const int64_t D = q->ne[0], nq = q->ne[1], H = q->ne[2], ns = q->ne[3], nk = k->ne[1], HKV = k->ne[2];
    const size_t row = (size_t) (HKV * D * 2);
    const bool ok = !off && k->ne[3] == ns && v->ne[3] == ns && k->ne[0] == D && v->ne[0] == D && v->ne[1] == nk && v->ne[2] == HKV &&
        HKV > 0 && H % HKV == 0 && nk <= INT_MAX && nk % 16 == 0 && !op->src[5] && gpu_ok() &&
        gen9blas_attn_streams_supported((int) D, (int) H, (int) HKV) &&
        q->nb[0] == 4 && q->nb[1] == (size_t) (H * D * 4) && q->nb[2] == (size_t) (D * 4) && q->nb[3] % 16 == 0 &&
        k->nb[0] == 2 && k->nb[1] == row && k->nb[2] == (size_t) (D * 2) && k->nb[3] % 16 == 0 &&
        v->nb[0] == 2 && v->nb[1] == row && v->nb[2] == (size_t) (D * 2) && v->nb[3] % 16 == 0 &&
        ggml_is_contiguous(op) && op->ne[0] == D && op->ne[1] == H && op->ne[2] == nq && op->ne[3] == ns && op->nb[3] == q->nb[3] &&
        m && m->type == GGML_TYPE_F16 && m->nb[0] == 2 && m->ne[0] == nk && m->ne[1] >= nq && m->ne[2] == 1 &&
        (m->ne[3] == ns || m->ne[3] == 1);
    if (!ok) { n_fa_decl_shape++; fa_shape_info(op, "streams"); }
    return ok;
}

static bool gen9_supports_fa(const struct ggml_tensor * op) {
    n_fa_asked++;
    if (!attn_on()) { n_fa_off++; return false; }
    const struct ggml_tensor * q = op->src[0], * k = op->src[1], * v = op->src[2], * m = op->src[3], * rows = op->src[5];
    if (k->type == GGML_TYPE_F32 && v->type == GGML_TYPE_F32) return fa_f32kv_ok(op);
    if (q->type != GGML_TYPE_F32 || k->type != GGML_TYPE_F16 || v->type != GGML_TYPE_F16 || op->type != GGML_TYPE_F32) { n_fa_decl_type++; return false; }
    if (op->src[4] || fa_param(op, 1) != 0.0f || fa_param(op, 2) != 0.0f) { n_fa_decl_param++; return false; }
    const int64_t D = q->ne[0], nq = q->ne[1], H = q->ne[2], nk = k->ne[1], HKV = k->ne[2];
    if (q->ne[3] > 1 || k->ne[3] > 1) return fa_streams_ok(op);
    if (k->ne[0] != D || v->ne[0] != D || v->ne[1] != nk || v->ne[2] != HKV || q->ne[3] != 1 || k->ne[3] != 1 || v->ne[3] != 1 ||
        HKV <= 0 || H % HKV || nk > INT_MAX || !gpu_ok() || !gen9blas_attn_supported((int) D, (int) H, (int) HKV)) {
        if (!gpu_ok()) n_fa_decl_gpu++; else n_fa_decl_shape++;
        fa_shape_info(op, "shape/no binary");
        return false;
    }
    const size_t row = (size_t) (HKV * D * 2);
    if (!m && !rows && k->nb[0] == 2 && v->nb[0] == 2 &&
        (k->nb[1] != row || k->nb[2] != (size_t) (D * 2) || v->nb[1] != row || v->nb[2] != (size_t) (D * 2)))
        return fa_f32kv_ok(op);   // F16 K/V in another layout: gathered into the staging buffer
    if (nk % 16) {   // only without a mask (a mask has n_k columns) and with the rounded-up rows behind both views
        const int64_t nk16 = (nk + 15) / 16 * 16;
        if (m || rows || fa_rows_behind(k, row) < nk16 || fa_rows_behind(v, row) < nk16) { n_fa_decl_shape++; fa_shape_info(op, "n_k % 16 with mask/rows"); return false; }
    }
    if (q->nb[0] != 4 || q->nb[1] != (size_t) (H * D * 4) || q->nb[2] != (size_t) (D * 4) || k->nb[0] != 2 || k->nb[1] != row ||
        k->nb[2] != (size_t) (D * 2) || v->nb[0] != 2 || v->nb[1] != row || v->nb[2] != (size_t) (D * 2) || !ggml_is_contiguous(op) ||
        op->ne[0] != D || op->ne[1] != H || op->ne[2] != nq || op->ne[3] != 1) { n_fa_decl_layout++; return false; }
    if (nq < fa_min_nq()) { n_fa_decl_nq++; return false; }
    const int64_t ncols = rows ? rows->ne[0] : nk;
    if ((m && (m->type != GGML_TYPE_F16 || !ggml_is_contiguous(m) || m->ne[0] != ncols || m->ne[1] < nq || m->ne[2] != 1 || m->ne[3] != 1 || ncols % 16)) ||
        (rows && (!m || rows->type != GGML_TYPE_I32 || !ggml_is_contiguous(rows) || rows->ne[1] != 1 || ncols > nk))) {
        n_fa_decl_mask++; return false;
    }
    return true;
}

// Mask rows 0..nq-1: row t must be ncols values, the first n_t equal to +0 and the rest -inf, with n_t = n_0 + dvis*t,
// dvis 0 or 1, n_0 >= 1. Word-wise compare (+0 = 0x0000, -inf = 0xFC00 in F16).
static bool fa_mask_prefix_at(const void * mdata, size_t nb1, int64_t nc, int64_t nq, int & vis0, int & dvis);
static bool fa_mask_prefix(const struct ggml_tensor * m, int64_t nq, int & vis0, int & dvis) {
    return fa_mask_prefix_at(m->data, m->nb[1], m->ne[0], nq, vis0, dvis);
}
static bool fa_mask_prefix_at(const void * mdata, size_t nb1, int64_t nc, int64_t nq, int & vis0, int & dvis) {
    auto ok_row = [&](const uint16_t * r, int64_t n) {
        int64_t j = 0;
        for (; j + 4 <= n; j += 4) { uint64_t w; memcpy(&w, r + j, 8); if (w) return false; }
        for (; j < n; j++) if (r[j]) return false;
        for (; j < nc && (j & 3); j++) if (r[j] != 0xFC00) return false;
        for (; j + 4 <= nc; j += 4) { uint64_t w; memcpy(&w, r + j, 8); if (w != 0xFC00FC00FC00FC00ull) return false; }
        for (; j < nc; j++) if (r[j] != 0xFC00) return false;
        return true;
    };
    auto row = [&](int64_t t) { return (const uint16_t *) ((const char *) mdata + t * nb1); };
    int64_t n0 = 0;
    while (n0 < nc && row(0)[n0] == 0) n0++;
    if (n0 < 1 || !ok_row(row(0), n0)) return false;
    int d = 0;
    if (nq > 1) {
        if (n0 < nc && ok_row(row(1), n0 + 1)) d = 1;
        else if (!ok_row(row(1), n0)) return false;
    }
    for (int64_t t = 2; t < nq; t++) if (!ok_row(row(t), std::min(n0 + d * t, nc))) return false;
    vis0 = (int) n0; dvis = d;
    return true;
}

// General mask (several sequences in one ubatch, a ring KV cache that wrapped, kv_rows that are not the identity):
// rows t0..t0+nq-1 form a run when every mask value is +0 or -inf and each row sees the previous row's columns plus
// exactly one more (dvis 1) or the same ones (dvis 0). Softmax attention does not depend on the order of the keys, so
// a run is the single-sequence pattern over the key order "columns of the run's first row, then each newly visible
// column": col[] lists them; vis0 = |first row|. One launch per run (gen9_flash_attn_runs).
struct fa_run { int t0, nq, vis0, dvis; std::vector<int32_t> col; };
static bool fa_mask_runs(const struct ggml_tensor * m, int64_t nq, std::vector<fa_run> & runs) {
    const int64_t nc = m->ne[0];
    runs.clear();
    auto row = [&](int64_t t) { return (const uint16_t *) ((const char *) m->data + t * m->nb[1]); };
    for (int64_t t = 0; t < nq; t++) {
        const uint16_t * r = row(t), * p = t > 0 ? row(t - 1) : nullptr;
        fa_run * cur = runs.empty() ? nullptr : &runs.back();
        if (cur) {   // fast path: compare with the previous row 8 bytes at a time; the previous row was validated already, so
                     // only changed columns need a value check. Exactly one change -inf -> 0 extends a dvis 1 run, none a dvis 0 run.
            int64_t added = -1, ndiff = 0, c = 0;
            for (; c + 4 <= nc && ndiff < 2; c += 4) {
                if (c + 16 <= nc) {   // 32 bytes per step while equal
                    uint64_t x = 0;
                    for (int w = 0; w < 4; w++) { uint64_t a, b; memcpy(&a, r + c + 4 * w, 8); memcpy(&b, p + c + 4 * w, 8); x |= a ^ b; }
                    if (!x) { c += 12; continue; }
                }
                uint64_t a, b; memcpy(&a, r + c, 8); memcpy(&b, p + c, 8);
                if (a == b) continue;
                for (int64_t e = c; e < c + 4; e++) if (r[e] != p[e]) { ndiff++; added = (r[e] == 0 && p[e] == 0xFC00) ? e : -2; }
            }
            for (; c < nc && ndiff < 2; c++) if (r[c] != p[c]) { ndiff++; added = (r[c] == 0 && p[c] == 0xFC00) ? c : -2; }
            if (ndiff == 0 && (cur->nq == 1 || cur->dvis == 0)) { cur->dvis = 0; cur->nq++; continue; }
            if (ndiff == 1 && added >= 0 && (cur->nq == 1 || cur->dvis == 1)) {
                cur->dvis = 1; cur->col.push_back((int32_t) added); cur->nq++; continue;
            }
        }
        int64_t nz = 0;   // new run: full scan with value check
        for (int64_t c = 0; c < nc; c++) {
            const uint16_t x = r[c];
            if (x != 0 && x != 0xFC00) return false;
            if (x == 0) nz++;
        }
        if (nz < 1) return false;
        fa_run n{ (int) t, 1, (int) nz, 1, {} };
        n.col.reserve(nz + 64);
        for (int64_t c = 0; c < nc; c++) if (r[c] == 0) n.col.push_back((int32_t) c);
        runs.push_back(std::move(n));
    }
    return true;
}

static void ew_flush(gen9_context * ctx);
static void cpu_node(gen9_context * ctx, struct ggml_cgraph * cg, int i) {   // one node on ggml-cpu (inputs ready)
    ew_flush(ctx);   // inputs may come from queued elementwise ops
    if (!ctx->cpu) {
        ctx->cpu = ggml_backend_cpu_init();
        const char * e = getenv("GEN9_CPU_THREADS");
        ggml_backend_cpu_set_n_threads(ctx->cpu, e && atoi(e) > 0 ? atoi(e) : (int) std::max(1u, std::thread::hardware_concurrency()));
    }
    struct ggml_cgraph one = *cg;   // = ggml_graph_view(cg, i, i + 1), which libggml-base does not export
    one.size = 0; one.n_nodes = 1; one.n_leafs = 0; one.nodes = cg->nodes + i;
    one.grads = nullptr; one.grad_accs = nullptr; one.leafs = nullptr; one.uid = 0;
    GGML_ASSERT(ggml_backend_graph_compute(ctx->cpu, &one) == GGML_STATUS_SUCCESS);
}
// Mask (src[3]) and kv_rows (src[5]) are read on the CPU: wait for queued GPU work when either is computed by a node
// (in llama.cpp 2cbe0ec both are leaf inputs; a mask made with ggml_cast would be a queued CPY since 2026-11-15).
static void fa_cpu_inputs(gen9_context * ctx, const struct ggml_tensor * dst) {
    for (int s : { 3, 5 }) {
        const struct ggml_tensor * t = dst->src[s];
        if (t && (t->view_src ? t->view_src : t)->op != GGML_OP_NONE) { ew_flush(ctx); return; }
    }
}
static void fa_on_cpu(gen9_context * ctx, struct ggml_cgraph * cg, int i) {
    auto t0 = std::chrono::steady_clock::now();
    cpu_node(ctx, cg, i);
    t_fa_cpu_s = t_fa_cpu_s + std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}
static void fa_verify(gen9_context * ctx, struct ggml_cgraph * cg, int i, int path) {   // GEN9_ATTN_VERIFY, see fav_name
    struct ggml_tensor * dst = cg->nodes[i];
    const struct ggml_tensor * q = dst->src[0], * k = dst->src[1];
    if (dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst)) {
        static std::atomic<bool> warned{false};
        if (!warned.exchange(true)) fprintf(stderr, "gen9: WARNING GEN9_ATTN_VERIFY skips a non-contiguous FLASH_ATTN_EXT result (%s)\n", fav_name[path]);
        return;
    }
    ew_flush(ctx);   // queued GPU work (GEN9_CHAIN, no-wait splits, queued decoding) must land before the result is read
    const size_t n = ggml_nelements(dst);
    std::vector<float> g((const float *) dst->data, (const float *) dst->data + n);
    fa_on_cpu(ctx, cg, i);
    const float * c = (const float *) dst->data;
    double se = 0, sr = 0; size_t nonfin = 0;
    for (size_t x = 0; x < n; x++) {
        if (!std::isfinite(g[x])) { nonfin++; continue; }
        const double e = (double) g[x] - c[x]; se += e * e; sr += (double) c[x] * c[x];
    }
    const double nmse = nonfin ? INFINITY : (sr > 0 ? se / sr : se);
    memcpy(dst->data, g.data(), n * sizeof(float));   // keep the GPU result for the nodes that follow
    fav_n[path]++; n_fa_verify++;
    fa_verify_note(nmse, fav_max[path]); fa_verify_note(nmse);
    if (nmse > FAV_TOL && fav_big[path]++ < 20)
        fprintf(stderr, "gen9: ATTN_VERIFY %s: NMSE %.3e (non-finite %zu) D %d H %d HKV %d n_q %d n_k %d streams %d\n", fav_name[path], nmse, nonfin,
                (int) q->ne[0], (int) q->ne[2], (int) k->ne[2], (int) q->ne[1], (int) k->ne[1], (int) q->ne[3]);
}

// One launch per run of fa_mask_runs. A run whose key order maps to consecutive cache rows reads K/V in place (Q/O
// offset by t0 rows, K/V by the first row); otherwise its K/V rows are gathered into a reused, page-aligned staging
// buffer padded with zero rows to a multiple of 16. Any run the library cannot
// take -> the whole node on ggml-cpu (it overwrites what earlier runs wrote). kcl reuses a pinned object only for the
// exact same page range, so the varying ranges here (K/V from cr[0] to the tensor's end, staging nk rows) are pinned
// again; KCL_USERPTR_MB=2048 measured +1 % (results/attn-qwen3-prof-gp-2026-11-14.txt): left as is for now.
static void gen9_flash_attn_runs(gen9_context * ctx, struct ggml_cgraph * cg, int i, const std::vector<fa_run> & runs) {
    ew_flush(ctx);   // K/V rows are read on the CPU below: queued GPU writes (SET_ROWS into the cache) must land first
    static char * stage = nullptr; static size_t stage_bytes = 0;   // [K rows | V rows], used under gpu_mu
    struct ggml_tensor * dst = cg->nodes[i];
    const struct ggml_tensor * q = dst->src[0], * k = dst->src[1], * v = dst->src[2], * rows = dst->src[5];
    const int D = (int) q->ne[0], H = (int) q->ne[2], HKV = (int) k->ne[2];
    const size_t row = (size_t) HKV * D * 2, qrow = (size_t) H * D * 4;
    const int64_t behind = std::min(fa_rows_behind(k, row), fa_rows_behind(v, row));
    const int32_t * rr = rows ? (const int32_t *) rows->data : nullptr;
    const struct ggml_tensor * kroot = k->view_src ? k->view_src : k, * vroot = v->view_src ? v->view_src : v;
    auto t1 = std::chrono::steady_clock::now();
    int launches = 0; double fl = 0; long gathered = 0;
    for (const fa_run & r : runs) {
        const int64_t nv = (int64_t) r.col.size();             // keys the run's last row sees
        const int64_t nk = (nv + 15) / 16 * 16;
        std::vector<int64_t> cr(nv);
        bool direct = true;
        for (int64_t j = 0; j < nv; j++) {
            cr[j] = rr ? rr[r.col[j]] : r.col[j];
            if (cr[j] < 0 || cr[j] >= behind) { n_fa_cpu_blk++; fa_on_cpu(ctx, cg, i); return; }
            if (cr[j] != cr[0] + j) direct = false;
        }
        if (direct && cr[0] + nk > behind) direct = false;
        if (direct)   // keys the earlier rows of the run mask out (from the first row's visible count) and the rounding tail:
                      // p = 0 there, but 0 * Inf/NaN in V is NaN
            for (int64_t j = cr[0] + r.vis0; j < cr[0] + nk && direct; j++)
                direct = !any_nonfinite_f16((const uint16_t *) ((const char *) v->data + j * v->nb[1]), (size_t) HKV * D);
        int nl = 0, rc = 1;
        {
            std::lock_guard<std::mutex> lk(gpu_mu);
            const char * kb = nullptr, * vb = nullptr; size_t kreg = 0, vreg = 0;
            if (direct) {
                kb = (const char *) k->data + (size_t) cr[0] * row; vb = (const char *) v->data + (size_t) cr[0] * row;
                kreg = (size_t) ((const char *) kroot->data + ggml_nbytes(kroot) - kb);
                vreg = (size_t) ((const char *) vroot->data + ggml_nbytes(vroot) - vb);
            } else {
                const size_t need = 2 * (size_t) nk * row;
                if (need > stage_bytes) {   // grow in MB steps; the old pinning stays in kcl's LRU until evicted
                    gpu_wait(ctx);   // queued work of an earlier call (any context: the staging buffer is static) may still read it
                    free(stage); stage = nullptr; stage_bytes = 0;
                    const size_t sz = (need + (1u << 20) - 1) & ~(size_t) ((1u << 20) - 1);
                    if (posix_memalign((void **) &stage, 4096, sz) == 0) stage_bytes = sz; else stage = nullptr;
                }
                if (stage) {
                    char * ks = stage, * vs = stage + (size_t) nk * row;
                    for (int64_t j = 0; j < nv; j++) {
                        memcpy(ks + j * row, (const char *) k->data + cr[j] * k->nb[1], row);
                        memcpy(vs + j * row, (const char *) v->data + cr[j] * v->nb[1], row);
                    }
                    memset(ks + nv * row, 0, (size_t) (nk - nv) * row); memset(vs + nv * row, 0, (size_t) (nk - nv) * row);
                    kb = ks; vb = vs; kreg = vreg = (size_t) nk * row; gathered++;
                }
            }
            if (kb)
                rc = gen9blas_attn_f16kv(D, H, HKV, r.nq, (int) nk, (const float *) ((const char *) q->data + (size_t) r.t0 * qrow),
                                         (const uint16_t *) kb, kreg, (const uint16_t *) vb, vreg,
                                         (float *) ((char *) dst->data + (size_t) r.t0 * qrow), fa_param(dst, 0), r.vis0, r.dvis, &nl);
        }
        if (rc) {
            if (rc < 0) { n_fa_cpu_err++; fprintf(stderr, "gen9: attention on the GPU failed (%s); ggml-cpu\n", gen9blas_error()); }
            n_fa_cpu_blk++; fa_on_cpu(ctx, cg, i); return;
        }
        launches += nl;
        for (int t = 0; t < r.nq; t++) fl += 4.0 * H * D * std::min<int64_t>(r.vis0 + (int64_t) r.dvis * t, nk);
    }
    if (fa_verify_on()) fa_verify(ctx, cg, i, FAV_RUNS);
    n_fa_gpu++; n_fa_blk++; n_fa_blk_runs += (long) runs.size(); n_fa_blk_gather += gathered; n_fa_launch += launches; fa_flop = fa_flop + fl;
    if (rows) n_fa_rows++;
    t_fa_gpu_s = t_fa_gpu_s + std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
}

// F16 K/V in another layout: gathered on the GPU (gen9blas_cpy_any, queued behind the ops that wrote K/V, no wait) unless
// GEN9_ATTN_GPU_GATHER=0 (then on the CPU with a finiteness check, as before 2026-11-15). The GPU gather does not check
// for Inf/NaN. Not exact: an Inf in K can give a score of -Inf (p = 0) and a finite ggml-cpu row, while the kernel needs
// finite K/V; needs |K| > 65504 after the F32 -> F16 cast, not seen in the encoders served (Paddle's K is normalised).
// The padding rows nv..nk (only when n_k % 16 != 0) are cleared on the CPU first, so masked keys always meet finite V.
static bool fa_gpu_gather(void) { static const bool v = [] { const char * e = getenv("GEN9_ATTN_GPU_GATHER"); return !(e && !strcmp(e, "0")); }(); return v; }
static void gen9_flash_attn_f32kv(gen9_context * ctx, struct ggml_cgraph * cg, int i) {
    const bool f16 = cg->nodes[i]->src[1]->type == GGML_TYPE_F16, gg = f16 && fa_gpu_gather() && gen9blas_has(GEN9BLAS_FEAT_CPY);
    if (f16 && !gg) ew_flush(ctx);   // F16 K/V gathered on the CPU (queued SET_ROWS / CPY first)
    static char * stage = nullptr; static size_t stage_bytes = 0;   // [K rows | V rows | pad], used under gpu_mu
    struct ggml_tensor * dst = cg->nodes[i];
    const struct ggml_tensor * q = dst->src[0], * k = dst->src[1], * v = dst->src[2];
    const int D = (int) q->ne[0], nq = (int) q->ne[1], H = (int) q->ne[2], HKV = (int) k->ne[2], nv = (int) k->ne[1];
    const int nk = (nv + 15) / 16 * 16;
    const size_t row = (size_t) HKV * D * 2;
    auto t1 = std::chrono::steady_clock::now();
    int launches = 0, rc = 1;
    {
        std::lock_guard<std::mutex> lk(gpu_mu);
        const size_t need = 2 * (size_t) nk * row + 8192;   // + the kernel's read-ahead past the end of K^T (attn_gen.py: >= NK*D*16 B)
        if (need > stage_bytes) {
            // queued work of an earlier call (any context: the staging buffer is static) may still read the old buffer;
            // ctx->ew_pending covers only this context, and the flush costs only when the buffer grows
            gpu_wait(ctx);
            ctx->ew_pending = false;
            free(stage); stage = nullptr; stage_bytes = 0;
            const size_t sz = (need + (1u << 20) - 1) & ~(size_t) ((1u << 20) - 1);
            if (posix_memalign((void **) &stage, 4096, sz) == 0) { stage_bytes = sz; memset(stage, 0, sz); } else stage = nullptr;
        }
        if (stage) {
            ggml_fp16_t * ks = (ggml_fp16_t *) stage, * vs = (ggml_fp16_t *) (stage + (size_t) nk * row);
            // conversion on the GPU (gen9blas_cvt_f16_heads, saturated: no Inf), queued before the attention, which waits.
            // The staging buffer is a kcl span so the conversion's writes and the attention's reads use one GPU object
            // (else: wait after the conversion). Rows nv..nk keep older contents: always finite (zeroed at allocation or
            // saturated FP16 from an earlier call), so masked keys get p = 0 and 0 * V stays 0.
            bool fin = true;
            const bool span = gen9blas_span(stage, stage_bytes, 1) == 0;
            if (gg) {   // gather [key][head][d] rows on the GPU
                if (nk > nv) { memset(ks + (size_t) nv * HKV * D, 0, (size_t) (nk - nv) * row); memset(vs + (size_t) nv * HKV * D, 0, (size_t) (nk - nv) * row); }
                const long dnb[4] = { 2, (long) row, (long) D * 2, (long) nk * (long) row };
                long kne[4], knb[4], vne[4], vnb[4];
                gen9_shape(k, kne, knb); gen9_shape(v, vne, vnb);
                if (gen9blas_cpy_any(k->data, GEN9BLAS_H, kne, knb, ks, GEN9BLAS_H, kne, dnb, !span) || gen9blas_cpy_any(v->data, GEN9BLAS_H, vne, vnb, vs, GEN9BLAS_H, vne, dnb, !span)) {
                    fprintf(stderr, "gen9: K/V gather on the GPU failed: %s\n", gen9blas_error()); fin = false;
                }
                if (span) ctx->ew_pending = true;   // queued: a declined attention or the split end must still wait
            } else if (k->type == GGML_TYPE_F16) {   // gather [key][head][d] rows on the CPU (see fa_f16_gather_off)
                for (int t = 0; t < nv; t++)
                    for (int h = 0; h < HKV; h++) {
                        memcpy(ks + ((size_t) t * HKV + h) * D, (const char *) k->data + t * k->nb[1] + h * k->nb[2], (size_t) D * 2);
                        memcpy(vs + ((size_t) t * HKV + h) * D, (const char *) v->data + t * v->nb[1] + h * v->nb[2], (size_t) D * 2);
                    }
                for (int64_t x = 0; x < (int64_t) nv * HKV * D && fin; x++)   // the kernel needs finite K/V (no Inf/NaN)
                    if ((ks[x] & 0x7C00) == 0x7C00 || (vs[x] & 0x7C00) == 0x7C00) fin = false;
                if (!fin) {   // keep the staging invariant (rows nv..nk of a later call must be finite): clear what was copied
                    rc = 1;
                    memset(ks, 0, (size_t) nv * HKV * D * 2); memset(vs, 0, (size_t) nv * HKV * D * 2);
                }
            } else if (gen9blas_cvt_f16_heads(nv, HKV, D, (const float *) k->data, (long) (k->nb[1] / 4), (long) (k->nb[2] / 4),
                                       (uint16_t *) ks, !span) ||
                gen9blas_cvt_f16_heads(nv, HKV, D, (const float *) v->data, (long) (v->nb[1] / 4), (long) (v->nb[2] / 4),
                                       (uint16_t *) vs, !span)) {
                fprintf(stderr, "gen9: cvt_f16_heads failed: %s\n", gen9blas_error()); fin = false;
            }
            // the kernel takes n_q * G divisible by its RQ rows (4 for G 1): n_q = 265 / 530 / 750 in NeMo's chunks. Main part
            // (n_q rounded down to 4) in place; the last 4 query rows again through a small staging copy, of which the
            // rows past the main part are copied back (no mask, dvis 0: every row sees the same keys, rows independent)
            const int nq4 = nq / 4 * 4, qrow = H * D;
            const size_t kb = (size_t) nk * row + 4096;
            if (fin)
                rc = gen9blas_attn_f16kv(D, H, HKV, nq4, nk, (const float *) q->data, (const uint16_t *) ks, kb,
                                         (const uint16_t *) vs, kb, (float *) dst->data, fa_param(dst, 0), nv, 0, &launches);
            if (fin && !rc && nq4 < nq) {
                static float * qt = nullptr; static float * ot = nullptr;
                if (!qt && (posix_memalign((void **) &qt, 4096, (size_t) 4 * 64 * 1024 * 4) || posix_memalign((void **) &ot, 4096, (size_t) 4 * 64 * 1024 * 4))) qt = ot = nullptr;
                if (!qt || !ot || (size_t) qrow > 64 * 1024) rc = 1;
                else {
                    memcpy(qt, (const float *) q->data + (size_t) (nq - 4) * qrow, (size_t) 4 * qrow * 4);
                    int l2 = 0;
                    rc = gen9blas_attn_f16kv(D, H, HKV, 4, nk, qt, (const uint16_t *) ks, kb, (const uint16_t *) vs, kb, ot,
                                             fa_param(dst, 0), nv, 0, &l2);
                    launches += l2;
                    if (!rc) memcpy((float *) dst->data + (size_t) nq4 * qrow, ot + (size_t) (4 - (nq - nq4)) * qrow,
                                    (size_t) (nq - nq4) * qrow * 4);
                }
            }
        }
    }
    if (rc) {
        if (rc < 0) { n_fa_cpu_err++; fprintf(stderr, "gen9: attention on the GPU failed (%s); ggml-cpu\n", gen9blas_error()); }
        else {
            n_fa_cpu_lib++;
            static std::set<std::pair<int, int>> seen;   // GEN9_INFO: each declined (n_q, n_k) once
            if (getenv("GEN9_INFO") && seen.insert({nq, nv}).second)
                fprintf(stderr, "gen9: F32-K/V attention declined by the library: D %d H %d HKV %d n_q %d n_k %d\n", D, H, HKV, nq, nv);
        }
        fa_on_cpu(ctx, cg, i); return;
    }
    if (fa_verify_on()) fa_verify(ctx, cg, i, FAV_GATHER);
    n_fa_gpu++; if (k->type == GGML_TYPE_F16) n_fa_f16gather++; else n_fa_f32kv++; n_fa_launch += launches; fa_flop = fa_flop + 4.0 * H * D * (double) nv * nq;
    t_fa_gpu_s = t_fa_gpu_s + std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
}

static void gen9_flash_attn_streams(gen9_context * ctx, struct ggml_cgraph * cg, int i) {
    struct ggml_tensor * dst = cg->nodes[i];
    const struct ggml_tensor * q = dst->src[0], * k = dst->src[1], * v = dst->src[2], * m = dst->src[3];
    const int D = (int) q->ne[0], nq = (int) q->ne[1], H = (int) q->ne[2], ns = (int) q->ne[3], HKV = (int) k->ne[2], nk = (int) k->ne[1];
    auto t0 = std::chrono::steady_clock::now();
    fa_cpu_inputs(ctx, dst);   // the mask is analysed on the CPU
    std::vector<int> vis(ns);
    int dv = -1;
    for (int st = 0; st < ns; st++) {
        int v0, d;
        const char * mb = (const char *) m->data + (m->ne[3] > 1 ? (size_t) st * m->nb[3] : 0);
        if (!fa_mask_prefix_at(mb, m->nb[1], m->ne[0], nq, v0, d)) { n_fa_streams_cpu++; n_fa_cpu_mask++; fa_on_cpu(ctx, cg, i); return; }
        if (nq == 1) d = 0;
        if (dv < 0) dv = d; else if (dv != d) { n_fa_streams_cpu++; n_fa_cpu_mask++; fa_on_cpu(ctx, cg, i); return; }
        vis[st] = v0;
    }
    int vmax = 0;
    for (int st = 0; st < ns; st++) vmax = std::max(vmax, vis[st] + dv * (nq - 1));
    const int nkl = std::min(nk, (vmax + 15) / 16 * 16);
    auto t1 = std::chrono::steady_clock::now();
    t_fa_mask_s = t_fa_mask_s + std::chrono::duration<double>(t1 - t0).count();
    auto reg_bytes = [](const struct ggml_tensor * t) {
        const struct ggml_tensor * b = t->view_src ? t->view_src : t;
        return (size_t) ((const char *) b->data + ggml_nbytes(b) - (const char *) t->data);
    };
    if (nq <= FA_DEC_MAXQ && fa_dec_ok(dst)) {   // decoding: queued like the elementwise ops (no wait here)
        const int units = ns * nq * HKV;   // work-groups per chunk; aim at ~2 subgroups per hardware thread (24 EU x 7)
        int chunk = (int) ((int64_t) nkl * units / 336 + 15) / 16 * 16;
        chunk = std::max(64, std::min(512, chunk));
        int rc;
        { std::lock_guard<std::mutex> lk(gpu_mu);
          rc = gen9blas_attn_dec(D, H, HKV, ns, nq, nkl, (const float *) q->data, (long) (q->nb[1] / 4), (long) (q->nb[2] / 4), (long) (q->nb[3] / 4),
                                 (const uint16_t *) k->data, (long) (k->nb[1] / 2), (long) (k->nb[2] / 2), (long) (k->nb[3] / 2), reg_bytes(k),
                                 (const uint16_t *) v->data, (long) (v->nb[1] / 2), (long) (v->nb[2] / 2), (long) (v->nb[3] / 2), reg_bytes(v),
                                 (float *) dst->data, fa_param(dst, 0), vis.data(), dv, chunk, ctx->ew_sync); }
        if (rc) { fprintf(stderr, "gen9: decoding attention failed (%s); ggml-cpu\n", gen9blas_error()); n_fa_cpu_err++; n_fa_streams_cpu++; fa_on_cpu(ctx, cg, i); return; }
        ctx->ew_pending = !ctx->ew_sync;
        if (fa_verify_on()) fa_verify(ctx, cg, i, FAV_DEC);
        double fl = 0;
        for (int st = 0; st < ns; st++) for (int t = 0; t < nq; t++) fl += 4.0 * H * D * std::min(vis[st] + dv * t, nkl);
        n_fa_gpu++; n_fa_dec++; n_fa_launch += 2; fa_flop = fa_flop + fl;
        t_fa_gpu_s = t_fa_gpu_s + std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
        return;
    }
    int launches = 0, rc;
    {
        std::lock_guard<std::mutex> lk(gpu_mu);
        rc = gen9blas_attn_f16kv_streams(D, H, HKV, ns, nq, nkl, (const float *) q->data, (long) (q->nb[3] / 4),
                                         (const uint16_t *) k->data, (long) (k->nb[3] / 2), reg_bytes(k), (const uint16_t *) v->data,
                                         (long) (v->nb[3] / 2), reg_bytes(v), (float *) dst->data, fa_param(dst, 0), vis.data(), dv, &launches);
    }
    if (rc) {
        if (rc < 0) { n_fa_cpu_err++; fprintf(stderr, "gen9: stream attention on the GPU failed (%s); ggml-cpu\n", gen9blas_error()); }
        else n_fa_cpu_lib++;
        n_fa_streams_cpu++; fa_on_cpu(ctx, cg, i); return;
    }
    if (fa_verify_on()) fa_verify(ctx, cg, i, FAV_STREAMS);
    double fl = 0;
    for (int st = 0; st < ns; st++) for (int t = 0; t < nq; t++) fl += 4.0 * H * D * std::min(vis[st] + dv * t, nkl);
    n_fa_gpu++; n_fa_streams++; n_fa_launch += launches; fa_flop = fa_flop + fl;
    t_fa_gpu_s = t_fa_gpu_s + std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
}

static void gen9_flash_attn(gen9_context * ctx, struct ggml_cgraph * cg, int i) {
    struct ggml_tensor * dst = cg->nodes[i];
    if (dst->src[0]->ne[3] > 1) { gen9_flash_attn_streams(ctx, cg, i); return; }
    if (dst->src[1]->type == GGML_TYPE_F32) { gen9_flash_attn_f32kv(ctx, cg, i); return; }
    const struct ggml_tensor * q = dst->src[0], * k = dst->src[1], * v = dst->src[2], * m = dst->src[3], * rows = dst->src[5];
    const int D = (int) q->ne[0], nq = (int) q->ne[1], H = (int) q->ne[2], HKV = (int) k->ne[2];
    {   // F16 K/V outside the KV-cache layout (accepted in gen9_supports_fa only without mask / kv_rows): staging path
        const size_t row = (size_t) HKV * D * 2;
        if (!m && !rows && (k->nb[1] != row || k->nb[2] != (size_t) D * 2 || v->nb[1] != row || v->nb[2] != (size_t) D * 2)) {
            gen9_flash_attn_f32kv(ctx, cg, i); return;
        }
    }
    int vis0 = (int) k->ne[1], dvis = 0;
    fa_cpu_inputs(ctx, dst);   // mask and kv_rows are read on the CPU
    auto t0 = std::chrono::steady_clock::now();
    if (m && !fa_mask_prefix(m, nq, vis0, dvis)) {
        std::vector<fa_run> runs;
        const bool ok = fa_mask_runs(m, nq, runs) && runs.size() * 8 <= (size_t) nq;
        t_fa_mask_s = t_fa_mask_s + std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (!ok) { n_fa_cpu_mask++; fa_on_cpu(ctx, cg, i); return; }
        gen9_flash_attn_runs(ctx, cg, i, runs);
        return;
    }
    const int64_t vmax = std::min<int64_t>(vis0 + (int64_t) dvis * (nq - 1), rows ? rows->ne[0] : k->ne[1]);
    if (rows) {   // kv_rows: column c reads cache row rows[c]; identity over the visible columns = a plain view
        const int32_t * r = (const int32_t *) rows->data;
        for (int64_t c = 0; c < vmax; c++) if (r[c] != c) {   // not the identity: gather through the general path
            std::vector<fa_run> runs;
            if (m && fa_mask_runs(m, nq, runs) && runs.size() * 8 <= (size_t) nq) { gen9_flash_attn_runs(ctx, cg, i, runs); return; }
            n_fa_cpu_rows++; fa_on_cpu(ctx, cg, i); return;
        }
        n_fa_rows++;
    }
    auto t1 = std::chrono::steady_clock::now();
    t_fa_mask_s = t_fa_mask_s + std::chrono::duration<double>(t1 - t0).count();
    int nk = (int) std::min<int64_t>((vmax + 15) / 16 * 16, k->ne[1]);   // key rows the kernel reads (multiple of 16)
    if (nk % 16) {   // n_k itself not a multiple of 16 (no mask, checked in supports_op): read the rows behind the view
        nk = (nk + 15) / 16 * 16;
        ew_flush(ctx);     // the V rows below are read on the CPU (queued SET_ROWS first)
        bool fin = true;   // keys >= vis0 are masked for at least one row: p = 0 there, but 0 * Inf/NaN in V is NaN
        for (int64_t j = vis0; j < nk && fin; j++)
            fin = !any_nonfinite_f16((const uint16_t *) ((const char *) v->data + j * v->nb[1]), (size_t) HKV * D);   // exponent all ones
        if (!fin) { n_fa_cpu_tail++; fa_on_cpu(ctx, cg, i); return; }
        n_fa_tail++;
    }
    // pin the whole KV tensor behind the view (its first row is the view's first row in llama.cpp)
    auto reg_bytes = [](const struct ggml_tensor * t) {
        const struct ggml_tensor * b = t->view_src ? t->view_src : t;
        return (size_t) ((const char *) b->data + ggml_nbytes(b) - (const char *) t->data);
    };
    int launches = 0, rc;
    {
        std::lock_guard<std::mutex> lk(gpu_mu);
        // GEN9_CHAIN: queued (sync = 0) -- K/V are read in place here and no CPU-written staging buffer is reused
        rc = gen9blas_attn_f16kv_ex(D, H, HKV, nq, nk, (const float *) q->data, (const uint16_t *) k->data, reg_bytes(k),
                                    (const uint16_t *) v->data, reg_bytes(v), (float *) dst->data, fa_param(dst, 0), vis0, dvis,
                                    ctx->nw ? 0 : 1, &launches);
    }
    if (ctx->nw) ctx->ew_pending = true;   // queued (or possibly queued): a CPU reader must flush first
    if (rc) {
        if (rc < 0) { n_fa_cpu_err++; fprintf(stderr, "gen9: attention on the GPU failed (%s); ggml-cpu\n", gen9blas_error()); }
        else n_fa_cpu_lib++;
        fa_on_cpu(ctx, cg, i); return;
    }
    if (fa_verify_on()) fa_verify(ctx, cg, i, FAV_PLAIN);
    double fl = 0;
    for (int t = 0; t < nq; t++) fl += 4.0 * H * D * std::min<int64_t>(vis0 + (int64_t) dvis * t, nk);
    n_fa_gpu++; n_fa_launch += launches; fa_flop = fa_flop + fl;
    t_fa_gpu_s = t_fa_gpu_s + std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
}

// ---------------- MUL_MAT groups on one input (Q/K/V) ----------------
// At a weight MUL_MAT, later weight MUL_MATs of the same split with the same input (Q, K, V after the attention norm) are
// computed with it: input packed once, one wait (gen9blas_gemm_multi_f16w). Computing a later node early is only valid
// if its output memory is not used by any node in between (ggml-alloc may give it memory of a tensor that dies between
// the two nodes): every candidate's byte range is checked against the tensors (sources and results) of the nodes in
// between, otherwise the candidate is left for its turn. GEN9_QKV=0 turns it off.
static bool multi_off(void) { static const bool v = [] { const char * e = getenv("GEN9_QKV"); return e && !strcmp(e, "0"); }(); return v; }
static bool overlaps(const struct ggml_tensor * a, const struct ggml_tensor * b) {
    if (!a || !b || !a->data || !b->data) return false;
    const char * a0 = (const char *) a->data, * b0 = (const char *) b->data;
    return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
}
static bool mm_f32_forced(void) { static const bool v = [] { const char * e = getenv("GEN9_MM_F32"); return e && !strcmp(e, "1"); }(); return v; }
static void mm_f32_recompute(struct ggml_tensor * dst) {   // F32 weights for one MUL_MAT after FP16 overflow
    const struct ggml_tensor * w = dst->src[0], * x = dst->src[1];
    const int K = (int) w->ne[0], N = (int) w->ne[1], M = (int) x->ne[1];
    std::vector<float> wf((size_t) N * K);
    dequant_rows(w, wf.data(), false);
    std::lock_guard<std::mutex> lk(gpu_mu);
    if (gen9blas_gemm(GEN9BLAS_S, 0, 1, M, N, K, 1.0, x->data, (int) (x->nb[1] / 4), wf.data(), K, 0.0, dst->data, (int) (dst->nb[1] / 4)))
        fprintf(stderr, "gen9: F32 recompute of %s failed: %s\n", dst->name, gen9blas_error());
}
static bool gen9_try_multi(gen9_context * ctx, struct ggml_cgraph * cg, int i) {
    struct ggml_tensor * n0 = cg->nodes[i];
    if (multi_off() || !is_f16_weight_mm(n0)) return false;
    const struct ggml_tensor * x = n0->src[1];
    if (x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || x->ne[2] != 1 || x->ne[3] != 1) return false;
    std::vector<int> grp{ i };
    for (int j = i + 1; j < cg->n_nodes && j <= i + 24 && grp.size() < 4; j++) {
        struct ggml_tensor * c = cg->nodes[j];
        if (!(c->flags & GGML_TENSOR_FLAG_COMPUTE) || c->src[1] != x || !is_f16_weight_mm(c) || c->src[0]->ne[0] != n0->src[0]->ne[0] ||
            !ggml_is_contiguous(c) || c->ne[1] != n0->ne[1]) continue;
        bool clash = overlaps(c, x);
        for (int k = i; k < j && !clash; k++) {
            const struct ggml_tensor * m = cg->nodes[k];
            clash = overlaps(c, m);
            for (int s = 0; s < GGML_MAX_SRC && !clash; s++) clash = overlaps(c, m->src[s]);
        }
        if (clash) { n_multi_overlap++; continue; }
        grp.push_back(j);
    }
    if (grp.size() < 2) return false;
    const int n = (int) grp.size(), M = (int) x->ne[1];
    std::vector<packed_t> P(n);
    int rc;
    std::vector<int> nf(n), ldc(n);
    {
        std::lock_guard<std::mutex> lk(gpu_mu);
        bool ok = true;
        for (int g = 0; g < n; g++) { P[g] = get_packed(ctx, cg->nodes[grp[g]]->src[0]); ok &= P[g].P && P[g].t == GEN9BLAS_HS; }
        std::vector<const gen9blas_packed_b *> pp(n); std::vector<float *> C(n);
        for (int g = 0; g < n; g++) { pp[g] = P[g].P; C[g] = (float *) cg->nodes[grp[g]]->data; ldc[g] = (int) (cg->nodes[grp[g]]->nb[1] / 4); }
        rc = ok ? gen9blas_gemm_multi_f16w(M, (const float *) x->data, (int) (x->nb[1] / 4), n, pp.data(), C.data(), ldc.data(), nf.data()) : 1;
        for (int g = 0; g < n; g++) release(ctx, P[g]);
    }
    if (rc < 0) { fprintf(stderr, "gen9: gemm_multi_f16w failed: %s\n", gen9blas_error()); return false; }
    if (rc > 0) return false;
    if (!ctx->nw) ctx->ew_pending = false;   // the call waited for everything queued before it (not in no-wait mode)
    for (int g = 0; g < n; g++) {
        if (nf[g]) { n_multi_fallback++; mm_f32_recompute(cg->nodes[grp[g]]); }
        if (g) ctx->done[grp[g]] = 1;
    }
    n_multi_groups++; n_multi_mm += n;
    return true;
}

// ---------------- per-layer elementwise ops: RMS_NORM (+ its weight MUL), ADD, MUL, ROPE ----------------
// They only enqueue: the kernels run in the batch of the next GEMM / attention call, which waits anyway, or at the end
// of the split (gen9_graph_compute). The ggml buffers written in the split are registered as kcl spans first, so a tensor
// written by one queued op and read by the next has one GPU address (docs/no-neo.md 6g.5); if a buffer cannot be
// registered, every op of the split waits (counted). Anything in this backend that reads results on the CPU flushes first.
// GEN9_EWOPS=0 turns them off (supports_op declines), GEN9_EW_SYNC=1 forces the wait after each op (diagnostics).
static bool ew_off(void) { static const bool v = [] { const char * e = getenv("GEN9_EWOPS"); return e && !strcmp(e, "0"); }(); return v; }
static bool ew_force_sync(void) { static const bool v = getenv("GEN9_EW_SYNC") != nullptr; return v; }
static bool is_ew_op(enum ggml_op o) { return o == GGML_OP_RMS_NORM || o == GGML_OP_L2_NORM || o == GGML_OP_NORM || o == GGML_OP_ADD || o == GGML_OP_MUL || o == GGML_OP_ROPE || o == GGML_OP_UNARY || o == GGML_OP_IM2COL || o == GGML_OP_CONV_2D_DW || o == GGML_OP_CONCAT || o == GGML_OP_POOL_1D || o == GGML_OP_POOL_2D || o == GGML_OP_SET || o == GGML_OP_SET_ROWS ||
                                        o == GGML_OP_CPY || o == GGML_OP_CONT || o == GGML_OP_DUP || o == GGML_OP_UPSCALE; }

static void ew_flush(gen9_context * ctx) {
    if (!ctx->ew_pending) return;
    std::lock_guard<std::mutex> lk(gpu_mu);
    gpu_wait(ctx);
    ctx->ew_pending = false;
}
static bool ew_after(gen9_context * ctx, int rc, const char * what) {
    if (rc) { fprintf(stderr, "gen9: %s failed: %s\n", what, gen9blas_error()); return false; }
    ctx->ew_pending = !ctx->ew_sync;
    return true;
}

// RMS_NORM at node i, fused with the next node when that is MUL(norm, weight row) and the norm has no other use.
// Returns the number of nodes consumed (1 or 2), 0 on failure.
static int gen9_rms_norm(gen9_context * ctx, struct ggml_cgraph * cg, int i) {
    struct ggml_tensor * node = cg->nodes[i];
    const struct ggml_tensor * x = node->src[0];
    float eps; memcpy(&eps, node->op_params, sizeof eps);
    const int K = (int) x->ne[0], M = (int) ggml_nrows(x);
    struct ggml_tensor * out = node; const float * w = nullptr;
    if (i + 1 < cg->n_nodes) {
        struct ggml_tensor * mul = cg->nodes[i + 1];
        const struct ggml_tensor * wt = mul->src[0] == node ? mul->src[1] : mul->src[0];
        if (mul->op == GGML_OP_MUL && (mul->flags & GGML_TENSOR_FLAG_COMPUTE) && (mul->src[0] == node) != (mul->src[1] == node) &&
            wt->type == GGML_TYPE_F32 && ggml_is_contiguous(wt) && ggml_nrows(wt) == 1 && wt->ne[0] == K &&
            ggml_are_same_shape(mul, node) && ggml_is_contiguous(mul) && ggml_node_has_n_uses(cg, i, 1)) {
            out = mul; w = (const float *) wt->data;
        }
    }
    int rc;
    { std::lock_guard<std::mutex> lk(gpu_mu);
      rc = gen9blas_rms_norm(M, K, (const float *) x->data, K, w, eps, (float *) out->data, K, ctx->ew_sync); }
    if (!ew_after(ctx, rc, "RMS_NORM")) return 0;
    n_ew_rms++;
    if (w) { n_ew_rms_mul++; return 2; }
    return 1;
}

// NORM at node i, fused with MUL(norm, w row) and then ADD(that, b row) when they follow and have no other use.
static bool normpack_off(void) { static const bool v = [] { const char * e = getenv("GEN9_NORMPACK"); return e && !strcmp(e, "0"); }(); return v; }
// does a later MUL_MAT with an FP16-packed weight of width K read `out`?
static bool norm_feeds_mm(struct ggml_cgraph * cg, int from, const struct ggml_tensor * out, int K) {
    for (int j = from; j < cg->n_nodes; j++) {
        const struct ggml_tensor * n = cg->nodes[j];
        if (n->op == GGML_OP_MUL_MAT && n->src[1] == out && ffn_weight_type(n->src[0]->type) && is_weight(n->src[0]) &&
            n->src[0]->ne[0] == K && n->type == GGML_TYPE_F32) return true;
    }
    return false;
}
static int gen9_layer_norm(gen9_context * ctx, struct ggml_cgraph * cg, int i) {
    struct ggml_tensor * node = cg->nodes[i];
    const struct ggml_tensor * x = node->src[0];
    float eps; memcpy(&eps, node->op_params, sizeof eps);
    const int K = (int) x->ne[0], M = (int) ggml_nrows(x);
    auto row_operand = [&](struct ggml_tensor * n, const struct ggml_tensor * prev) -> const struct ggml_tensor * {
        if (!(n->flags & GGML_TENSOR_FLAG_COMPUTE) || (n->src[0] == prev) == (n->src[1] == prev)) return nullptr;
        const struct ggml_tensor * o = n->src[0] == prev ? n->src[1] : n->src[0];
        return o->type == GGML_TYPE_F32 && ggml_is_contiguous(o) && ggml_nrows(o) == 1 && o->ne[0] == K &&
               ggml_are_same_shape(n, prev) && ggml_is_contiguous(n) ? o : nullptr;
    };
    struct ggml_tensor * out = node; const float * w = nullptr, * b = nullptr; int used = 1;
    if (i + 1 < cg->n_nodes && cg->nodes[i + 1]->op == GGML_OP_MUL && ggml_node_has_n_uses(cg, i, 1)) {
        if (const struct ggml_tensor * wt = row_operand(cg->nodes[i + 1], node)) {
            out = cg->nodes[i + 1]; w = (const float *) wt->data; used = 2;
            if (i + 2 < cg->n_nodes && cg->nodes[i + 2]->op == GGML_OP_ADD && ggml_node_has_n_uses(cg, i + 1, 1))
                if (const struct ggml_tensor * bt = row_operand(cg->nodes[i + 2], out)) { out = cg->nodes[i + 2]; b = (const float *) bt->data; used = 3; }
        }
    }
    // the GEMM input packed by the norm itself when a MUL_MAT with an FP16-packed weight reads this output (whisper:
    // Q, K, V after norm1, fc1 after norm2); GEN9_NORMPACK=0 turns it off
    gen9blas_packed_a * pa = nullptr;
    if (!normpack_off() && gen9blas_has(GEN9BLAS_FEAT_NORM_PACK) && norm_feeds_mm(cg, i + used, out, K)) {
        const int s = ctx->pa_next++ & 1;
        if (!ctx->pa_pool[s]) ctx->pa_pool[s] = gen9blas_packed_a_create();
        pa = ctx->pa_pool[s];
        for (auto it = ctx->pa_map.begin(); it != ctx->pa_map.end();) it = it->second.pa == pa ? ctx->pa_map.erase(it) : std::next(it);
    }
    int rc;
    { std::lock_guard<std::mutex> lk(gpu_mu);
      rc = pa ? gen9blas_layer_norm_pack(M, K, (const float *) x->data, K, w, b, eps, (float *) out->data, K, pa, ctx->ew_sync)
              : gen9blas_layer_norm(M, K, (const float *) x->data, K, w, b, eps, (float *) out->data, K, ctx->ew_sync); }
    if (!ew_after(ctx, rc, "NORM")) return 0;
    if (pa) { gen9_context::pa_entry e; e.pa = pa; e.data = out->data; e.M = M; e.K = K; ctx->pa_map[out] = e; n_normpack++; }
    else ctx->pa_map.erase(out);
    n_ew_norm++;
    if (used == 3) n_ew_norm_wb++;
    return used;
}

// ggml IM2COL (conv_1d / conv_2d front end) as ggml-cpu: F32 input with contiguous rows, F32 or F16 output.
static int ew_min_rows(void);
static bool im2col_nhwc_src(const struct ggml_tensor * x) {   // [W, H, C, N] view of [C, W, H, N] data
    return x->nb[2] == 4 && x->nb[0] % 4 == 0 && x->nb[1] % 4 == 0 && x->nb[3] % 4 == 0 && x->nb[0] >= (size_t) x->ne[2] * 4;
}
static bool im2col_ok(const struct ggml_tensor * op) {
    const struct ggml_tensor * k = op->src[0], * x = op->src[1];
    const bool is2 = ggml_get_op_params_i32(op, 6) == 1;
    if (!k || !x || x->type != GGML_TYPE_F32 || (op->type != GGML_TYPE_F32 && op->type != GGML_TYPE_F16) || !ggml_is_contiguous(op)) return false;
    // channels-last source (an NHWC tensor seen through a permuted view: channel stride 1 element): gen9blas_im2col_nhwc
    if (is2 && im2col_nhwc_src(x)) {
        const int64_t KK = k->ne[0] * k->ne[1];
        return KK <= 16 && x->ne[3] == 1 && gpu_ok() && gen9blas_has(GEN9BLAS_FEAT_IM2COL_NHWC) && x->ne[2] <= INT_MAX;   // no size threshold: ggml-cpu's im2col asserts on this layout
    }
    if (x->nb[0] != 4 || (is2 && x->nb[1] != (size_t) x->ne[0] * 4)) return false;
    const int64_t N = is2 ? x->ne[3] : x->ne[2], IC = is2 ? x->ne[2] : x->ne[1], KK = (is2 ? k->ne[1] : 1) * k->ne[0];
    const int64_t OH = is2 ? op->ne[2] : 1, OW = op->ne[1];
    return (is2 || x->ne[3] == 1) && IC * KK <= INT_MAX && N * OH <= INT_MAX && OW <= INT_MAX && (size_t) (is2 ? x->nb[3] : x->nb[2]) % 4 == 0 &&
           (size_t) (is2 ? x->nb[2] : x->nb[1]) % 4 == 0 && N * OH * OW >= ew_min_rows();
}
static bool gen9_im2col(gen9_context * ctx, struct ggml_tensor * node) {
    const struct ggml_tensor * k = node->src[0], * x = node->src[1];
    const int32_t * pp = (const int32_t *) node->op_params;
    const bool is2 = pp[6] == 1;
    const int N = (int) (is2 ? x->ne[3] : x->ne[2]), IC = (int) (is2 ? x->ne[2] : x->ne[1]), IH = is2 ? (int) x->ne[1] : 1, IW = (int) x->ne[0];
    const int KH = is2 ? (int) k->ne[1] : 1, KW = (int) k->ne[0], OH = is2 ? (int) node->ne[2] : 1, OW = (int) node->ne[1];
    const long ofs0 = (long) ((is2 ? x->nb[3] : x->nb[2]) / 4), ofs1 = (long) ((is2 ? x->nb[2] : x->nb[1]) / 4);
    int rc;
    { std::lock_guard<std::mutex> lk(gpu_mu);
      if (is2 && im2col_nhwc_src(x))
          rc = gen9blas_im2col_nhwc(N, IC, IH, IW, (const float *) x->data, (int64_t) (x->nb[3] / 4), (int64_t) (x->nb[1] / 4),
                                    (int64_t) (x->nb[0] / 4), KH, KW, OH, OW, pp[0], pp[1], pp[2], pp[3], pp[4], pp[5], node->data,
                                    node->type == GGML_TYPE_F16, ctx->ew_sync);
      else
          rc = gen9blas_im2col(N, IC, IH, IW, (const float *) x->data, ofs0, ofs1, KH, KW, OH, OW, pp[0], pp[1], pp[2], pp[3], pp[4], pp[5],
                               node->data, node->type == GGML_TYPE_F16, ctx->ew_sync); }
    if (!ew_after(ctx, rc, "IM2COL")) return false;
    n_ew_im2col++;
    return true;
}

// CONV_2D_DW channels-last (CWHN: input and kernel with the channel stride 1, result as ggml makes it then): gen9blas_conv_dw_nhwc
static bool dw_ok(const struct ggml_tensor * op) {
    const struct ggml_tensor * k = op->src[0], * x = op->src[1];
    if (!k || !x || k->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
    const int64_t C = x->ne[2], KW = k->ne[0], KH = k->ne[1], OW = op->ne[0], OH = op->ne[1];
    return gpu_ok() && gen9blas_has(GEN9BLAS_FEAT_DW_NHWC) && x->nb[2] == 4 && x->nb[0] % 4 == 0 && x->nb[1] % 4 == 0 && x->nb[3] % 4 == 0 &&
           k->ne[2] == 1 && k->ne[3] == C && k->nb[3] == 4 && k->nb[0] == (size_t) C * 4 && k->nb[1] == (size_t) (KW * C * 4) &&
           op->nb[2] == 4 && op->nb[0] == (size_t) C * 4 && op->nb[1] == (size_t) (OW * C * 4) && op->nb[3] == (size_t) (OH * OW * C * 4) &&
           C <= INT_MAX && KH * KW <= 1024;
}
static std::atomic<long> n_ew_dw{0};
static bool gen9_dw(gen9_context * ctx, struct ggml_tensor * node) {
    const struct ggml_tensor * k = node->src[0], * x = node->src[1];
    const int32_t * pp = (const int32_t *) node->op_params;   // stride x, y, pad x, y, dilation x, y
    int rc;
    { std::lock_guard<std::mutex> lk(gpu_mu);
      rc = gen9blas_conv_dw_nhwc((int) x->ne[3], (int) x->ne[2], (int) x->ne[1], (int) x->ne[0], (const float *) x->data,
                                 (int64_t) (x->nb[3] / 4), (int64_t) (x->nb[1] / 4), (int64_t) (x->nb[0] / 4), (const float *) k->data,
                                 (int) k->ne[1], (int) k->ne[0], (int) node->ne[1], (int) node->ne[0], pp[0], pp[1], pp[2], pp[3], pp[4],
                                 pp[5], (float *) node->data, ctx->ew_sync); }
    if (!ew_after(ctx, rc, "CONV_2D_DW")) return false;
    n_ew_dw++;
    return true;
}

static bool gen9_gelu(gen9_context * ctx, struct ggml_tensor * node) {
    int rc;
    { std::lock_guard<std::mutex> lk(gpu_mu);
      rc = ggml_get_unary_op(node) == GGML_UNARY_OP_RELU
          ? gen9blas_relu((size_t) ggml_nelements(node), (const float *) node->src[0]->data, (float *) node->data, ctx->ew_sync)
          : ggml_get_unary_op(node) == GGML_UNARY_OP_GELU_ERF
          ? gen9blas_gelu_erf((size_t) ggml_nelements(node), (const float *) node->src[0]->data, (float *) node->data, ctx->ew_sync)
          : gen9blas_gelu((size_t) ggml_nelements(node), (const float *) node->src[0]->data, (float *) node->data, ctx->ew_sync); }
    if (!ew_after(ctx, rc, "GELU")) return false;
    n_ew_gelu++;
    return true;
}

static bool gen9_binop(gen9_context * ctx, struct ggml_tensor * node) {
    const struct ggml_tensor * a = node->src[0], * b = node->src[1];
    const int K = (int) a->ne[0], M = (int) ggml_nrows(a);
    // b: one row (ldb 0), M rows (ldb K), one value per row (conv bias [1, rows]: ldb 1, bs0 0) or a single value (scalar
    // [1]: ldb 0, bs0 0). The scalar used to take the per-row branch and read b[r] past its end (PP-DocLayoutV3: Where's
    // 0 became a neighbouring 1e8 constant, 2026-11-22)
    const bool one = b->ne[0] == 1 && ggml_nrows(b) == 1 && K > 1;
    const bool col = b->ne[0] == 1 && K > 1 && !one;
    const int ldb = col ? 1 : ggml_nrows(b) == 1 ? 0 : K, bs0 = col || one ? 0 : 1;
    const int op = node->op == GGML_OP_MUL;
    int rc;
    { std::lock_guard<std::mutex> lk(gpu_mu);
      rc = gen9blas_binop_rows(op, M, K, (const float *) a->data, K, (const float *) b->data, ldb, bs0, (float *) node->data, K, ctx->ew_sync); }
    if (!ew_after(ctx, rc, op ? "MUL" : "ADD")) return false;
    (op ? n_ew_mul : n_ew_add)++;
    return true;
}

static bool gen9_rope(gen9_context * ctx, struct ggml_tensor * node) {
    const struct ggml_tensor * x = node->src[0], * pos = node->src[1], * ff = node->src[2];
    const int32_t * pp = (const int32_t *) node->op_params;
    const int n_dims = pp[1], mode = pp[2], n_ctx_orig = pp[4];
    float freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow, corr[2];
    memcpy(&freq_base, pp + 5, 4); memcpy(&freq_scale, pp + 6, 4); memcpy(&ext_factor, pp + 7, 4);
    memcpy(&attn_factor, pp + 8, 4); memcpy(&beta_fast, pp + 9, 4); memcpy(&beta_slow, pp + 10, 4);
#ifndef GEN9_GGML_NO_ROPE_TRUNCATE
    ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow, ggml_rope_get_truncate(node), corr);
#else   // older ggml (whisper.cpp): no truncate; ROPE is declined in supports_op, this is never reached
    ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow, corr);
#endif
    int rc;
    if (mode == GGML_ROPE_TYPE_MROPE || mode == GGML_ROPE_TYPE_VISION) {   // ggml_rope_multi: sections at op_params[11..14], 4 positions per token
        int sec[4]; memcpy(sec, pp + 11, sizeof sec);
        const int vis = mode == GGML_ROPE_TYPE_VISION;
        std::lock_guard<std::mutex> lk(gpu_mu);
        rc = gen9blas_rope_multi(n_dims, (int) x->ne[1], (int) x->ne[2], (const float *) x->data, (long) (x->nb[1] / 4),
                                 (long) (x->nb[2] / 4), (float *) node->data, (long) (node->nb[1] / 4), (long) (node->nb[2] / 4),
                                 (const int *) pos->data, ff ? (const float *) ff->data : nullptr, sec, freq_base, freq_scale,
                                 ext_factor, attn_factor, corr, vis, ctx->ew_sync);
        if (!ew_after(ctx, rc, "ROPE")) return false;
        n_ew_rope++; if (vis) n_ew_vrope++;
        return true;
    }
    { std::lock_guard<std::mutex> lk(gpu_mu);
      rc = gen9blas_rope(n_dims, (int) x->ne[1], (int) x->ne[2], (const float *) x->data, (long) (x->nb[1] / 4), (long) (x->nb[2] / 4),
                         (float *) node->data, (long) (node->nb[1] / 4), (long) (node->nb[2] / 4), (const int *) pos->data,
                         ff ? (const float *) ff->data : nullptr, mode == GGML_ROPE_TYPE_NEOX, freq_base, freq_scale, ext_factor,
                         attn_factor, corr, ctx->ew_sync); }
    if (!ew_after(ctx, rc, "ROPE")) return false;
    n_ew_rope++;
    return true;
}

// CPY / CONT / DUP between F32 and F16, any strides (gen9blas_cpy_any). The kernel reads and writes whole elements, so
// the data pointers must be aligned to the element size (always the case for ggml buffers and views of whole elements);
// otherwise ggml-cpu computes the node (counted).
static bool gen9_cpy(gen9_context * ctx, struct ggml_cgraph * cg, int i) {
    struct ggml_tensor * node = cg->nodes[i];
    const struct ggml_tensor * a = node->src[0];
    const size_t ea = ggml_type_size(a->type), ed = ggml_type_size(node->type);
    if ((uintptr_t) a->data % ea || (uintptr_t) node->data % ed) { cpu_node(ctx, cg, i); n_ew_cpy_cpu++; return true; }
    // F32 copy of a view whose dims 0..1 are one contiguous run per (i2, i3) into a contiguous result (a crop such as the
    // runner's SAME_UPPER conv): rows through gen9blas_copy_rows_f32 instead of one element per work-item
    if (a->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32 && ggml_are_same_shape(a, node) && ggml_is_contiguous(node) &&
        a->nb[0] == 4 && a->nb[1] == (size_t) a->ne[0] * 4 && (a->ne[3] == 1 || a->nb[3] == (size_t) a->ne[2] * a->nb[2]) &&
        a->nb[2] % 4 == 0 && a->ne[0] * a->ne[1] <= INT_MAX && gen9blas_has(GEN9BLAS_FEAT_COPY_ROWS)) {
        const int64_t cols = a->ne[0] * a->ne[1];
        int rc;
        { std::lock_guard<std::mutex> lk(gpu_mu);
          rc = gen9blas_copy_rows_f32(a->ne[2] * a->ne[3], (int) cols, (const float *) a->data, (int64_t) (a->nb[2] / 4), (float *) node->data, cols,
                                      ctx->ew_sync); }
        if (!ew_after(ctx, rc, "CPY")) return false;
        n_ew_cpy++;
        return true;
    }
    long sne[4], snb[4], dne[4], dnb[4];
    gen9_shape(a, sne, snb); gen9_shape(node, dne, dnb);
    int rc;
    { std::lock_guard<std::mutex> lk(gpu_mu);
      rc = gen9blas_cpy_any(a->data, a->type == GGML_TYPE_F16 ? GEN9BLAS_H : GEN9BLAS_S, sne, snb, node->data, node->type == GGML_TYPE_F16 ? GEN9BLAS_H : GEN9BLAS_S, dne, dnb, ctx->ew_sync); }
    if (!ew_after(ctx, rc, "CPY")) return false;
    n_ew_cpy++;
    return true;
}
// CONCAT (F32 / F16, any strides): two gen9blas_cpy_any into the two parts of dst (PP-DocLayoutV3: 49 per page on ggml-cpu cut the
// GEN9 graph into many splits)
static std::atomic<long> n_ew_concat{0};
// opt-in GEN9_CONCAT=1: gen9blas_cpy_any moves one element per work-item (~7 GB/s), so ggml-cpu's concat is faster
// (PP-DocLayoutV3 on UHD 620: page -113..-150 ms with CONCAT back on the CPU; Fable diagnosis 2026-11-22)
static bool concat_on(void) { static const bool v = getenv("GEN9_CONCAT") && atoi(getenv("GEN9_CONCAT")); return v; }
// the row-copy path (contiguous F32) is on by default; GEN9_CONCAT=0 sends every CONCAT to ggml-cpu
static bool concat_off(void) { static const bool v = getenv("GEN9_CONCAT") && !atoi(getenv("GEN9_CONCAT")); return v; }
// fast path: F32, both inputs and the result contiguous: each input is rows of nb[d+1] bytes (its dims 0..d) going to rows of
// the result's nb[d+1] -> gen9blas_copy_rows_f32 (4 floats per work-item)
static bool concat_rows_ok(const struct ggml_tensor * op) {
    const int d = ggml_get_op_params_i32(op, 0);
    return op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
           ggml_is_contiguous(op) && ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]) && d >= 0 && d < 4 &&
           gen9blas_has(GEN9BLAS_FEAT_COPY_ROWS);
}
// SET in place (ggml_set_inplace: b written into a view of a; the runner's N-ary concat chains one per input, so each input is
// copied once): F32, b contiguous, dims 1..3 collapsed into rows where the destination strides allow (gen9blas_copy_rows_f32)
static std::atomic<long> n_ew_set{0};
static bool set_ok(const struct ggml_tensor * op) {
    const struct ggml_tensor * a = op->src[0], * b = op->src[1];
    const int32_t * pp = (const int32_t *) op->op_params;   // nb1, nb2, nb3, offset, inplace
    return a && b && a->type == GGML_TYPE_F32 && b->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && pp[4] == 1 &&
           ggml_is_contiguous(b) && pp[0] % 4 == 0 && pp[1] % 4 == 0 && pp[2] % 4 == 0 && pp[3] % 4 == 0 && b->ne[0] <= INT_MAX &&
           gpu_ok() && gen9blas_has(GEN9BLAS_FEAT_COPY_ROWS) && ggml_nelements(b) >= 4096;
}
static bool gen9_set(gen9_context * ctx, struct ggml_tensor * node) {
    const struct ggml_tensor * b = node->src[1];
    const int32_t * pp = (const int32_t *) node->op_params;
    const size_t nb1 = (size_t) pp[0], nb2 = (size_t) pp[1], nb3 = (size_t) pp[2];
    char * base = (char *) node->data + pp[3];
    const float * src = (const float *) b->data;
    const int64_t c = b->ne[0];
    int rc = 0;
    std::lock_guard<std::mutex> lk(gpu_mu);
    if (nb2 == (size_t) b->ne[1] * nb1 && nb3 == (size_t) b->ne[2] * nb2)
        rc = gen9blas_copy_rows_f32(b->ne[1] * b->ne[2] * b->ne[3], (int) c, src, c, (float *) base, (int64_t) (nb1 / 4), ctx->ew_sync);
    else
        for (int64_t i3 = 0; i3 < b->ne[3] && !rc; i3++)
            for (int64_t i2 = 0; i2 < b->ne[2] && !rc; i2++)
                rc = gen9blas_copy_rows_f32(b->ne[1], (int) c, src + (i3 * b->ne[2] + i2) * b->ne[1] * c, c,
                                            (float *) (base + i2 * nb2 + i3 * nb3), (int64_t) (nb1 / 4), ctx->ew_sync);
    if (!ew_after(ctx, rc, "SET")) return false;
    n_ew_set++;
    return true;
}
static bool gen9_concat(gen9_context * ctx, struct ggml_tensor * node) {
    const int d = ggml_get_op_params_i32(node, 0);
    if (concat_rows_ok(node)) {
        int rc = 0;
        size_t off = 0;
        const int64_t ldd = d < 3 ? (int64_t) (node->nb[d + 1] / 4) : ggml_nelements(node);
        for (int s = 0; s < 2 && !rc; s++) {
            const struct ggml_tensor * a = node->src[s];
            const int64_t cols = d < 3 ? (int64_t) (a->nb[d + 1] / 4) : ggml_nelements(a), rows = ggml_nelements(a) / cols;
            std::lock_guard<std::mutex> lk(gpu_mu);
            rc = cols > INT_MAX ? 1 : gen9blas_copy_rows_f32(rows, (int) cols, (const float *) a->data, cols, (float *) ((char *) node->data + off), ldd, ctx->ew_sync);
            off += (size_t) a->ne[d] * node->nb[d];
        }
        if (!ew_after(ctx, rc, "CONCAT")) return false;
        n_ew_concat++;
        return true;
    }
    const int tt = node->type == GGML_TYPE_F16 ? GEN9BLAS_H : GEN9BLAS_S;
    int rc = 0;
    for (int s = 0; s < 2 && !rc; s++) {
        const struct ggml_tensor * a = node->src[s];
        long sne[4], snb[4], dne[4], dnb[4];
        gen9_shape(a, sne, snb); gen9_shape(node, dne, dnb);
        for (int k = 0; k < 4; k++) dne[k] = sne[k];
        char * dst = (char *) node->data + (s ? node->src[0]->ne[d] * node->nb[d] : 0);
        std::lock_guard<std::mutex> lk(gpu_mu);
        rc = gen9blas_cpy_any(a->data, a->type == GGML_TYPE_F16 ? GEN9BLAS_H : GEN9BLAS_S, sne, snb, dst, tt, dne, dnb, ctx->ew_sync);
    }
    if (!ew_after(ctx, rc, "CONCAT")) return false;
    n_ew_concat++;
    return true;
}
// POOL_1D / POOL_2D (F32 max / avg, gen9blas_pool1d_f32 / _pool2d_f32): PP-DocLayoutV3's ReduceMax/Min over 40000-wide rows and
// its 2x2 MaxPool ran single-threaded on ggml-cpu (~0.3 s per page)
static std::atomic<long> n_ew_pool{0};
static bool pool_ok(const struct ggml_tensor * op) {
    auto fits_int = [](int64_t v) { return v >= 0 && v <= INT_MAX; };
    const struct ggml_tensor * a = op->src[0];
    const int32_t * pp = (const int32_t *) op->op_params;
    if (!a || a->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32 || !ggml_is_contiguous(op) || a->nb[0] != 4 || a->nb[1] % 4 ||
        (pp[0] != GGML_OP_POOL_MAX && pp[0] != GGML_OP_POOL_AVG) || !gpu_ok() || !gen9blas_has(GEN9BLAS_FEAT_POOL)) return false;
    if (op->op == GGML_OP_POOL_1D)
        return a->nb[2] == a->ne[1] * a->nb[1] && a->nb[3] == a->ne[2] * a->nb[2] && fits_int(a->ne[0]) && fits_int(op->ne[0]);
    return a->nb[2] % 4 == 0 && a->nb[3] == a->ne[2] * a->nb[2] && fits_int(a->ne[0]) && fits_int(a->ne[1]) && fits_int(op->ne[0]) &&
           fits_int(op->ne[1]);
}
static bool gen9_pool(gen9_context * ctx, struct ggml_tensor * node) {
    const struct ggml_tensor * a = node->src[0];
    const int32_t * pp = (const int32_t *) node->op_params;
    const int op = pp[0] == GGML_OP_POOL_MAX ? 0 : 1;
    int rc;
    { std::lock_guard<std::mutex> lk(gpu_mu);
      if (node->op == GGML_OP_POOL_1D)
          rc = gen9blas_pool1d_f32(ggml_nrows(a), (int) a->ne[0], (const float *) a->data, (int64_t) (a->nb[1] / 4), pp[1], pp[2], pp[3], op,
                                   (int) node->ne[0], (float *) node->data, ctx->ew_sync);
      else
          rc = gen9blas_pool2d_f32(a->ne[2] * a->ne[3], (int) a->ne[0], (int) a->ne[1], (const float *) a->data, (int64_t) (a->nb[2] / 4),
                                   (int64_t) (a->nb[1] / 4), pp[1], pp[2], pp[3], pp[4], pp[5], pp[6], op, (int) node->ne[0],
                                   (int) node->ne[1], (float *) node->data, ctx->ew_sync); }
    if (!ew_after(ctx, rc, "POOL")) return false;
    n_ew_pool++;
    return true;
}
static bool gen9_upscale(gen9_context * ctx, struct ggml_tensor * node) {
    const struct ggml_tensor * a = node->src[0];
    long sne[4], snb[4], dne[4], dnb[4];
    gen9_shape(a, sne, snb); gen9_shape(node, dne, dnb);
    int rc;
    { std::lock_guard<std::mutex> lk(gpu_mu);
      rc = gen9blas_upscale_f32((const float *) a->data, sne, snb, (float *) node->data, dne, dnb, ggml_get_op_params_i32(node, 0), ctx->ew_sync); }
    if (!ew_after(ctx, rc, "UPSCALE")) return false;
    n_ew_upscale++;
    return true;
}

static bool gen9_set_rows(gen9_context * ctx, struct ggml_tensor * node) {
    const struct ggml_tensor * a = node->src[0], * ix = node->src[1];
    const size_t ext = (size_t) (node->ne[1] - 1) * node->nb[1] + (size_t) (node->ne[2] - 1) * node->nb[2] +
                       (size_t) (node->ne[3] - 1) * node->nb[3] + (size_t) node->ne[0] * 2;
    const size_t iext = (size_t) (ix->ne[0] - 1) * ix->nb[0] + (size_t) (ix->ne[1] - 1) * ix->nb[1] +
                        (size_t) (ix->ne[2] - 1) * ix->nb[2] + ggml_type_size(ix->type);
    int rc, bad = 0;
    { std::lock_guard<std::mutex> lk(gpu_mu);
      rc = gen9blas_set_rows_f16((int) a->ne[0], (int) a->ne[1], (int) a->ne[2], (int) a->ne[3], (const float *) a->data,
                                 (long) (a->nb[1] / 4), (long) (a->nb[2] / 4), (long) (a->nb[3] / 4), ix->data, iext,
                                 (long) ix->nb[0], (long) ix->nb[1], (long) ix->nb[2], ix->type == GGML_TYPE_I64,
                                 (int) ix->ne[1], (int) ix->ne[2], (uint16_t *) node->data, ext, (long) (node->nb[1] / 2),
                                 (long) (node->nb[2] / 2), (long) (node->nb[3] / 2), (long) node->ne[1], ctx->ew_sync, &bad); }
    if (bad) { fprintf(stderr, "gen9: SET_ROWS index out of range\n"); return false; }
    if (!ew_after(ctx, rc, "SET_ROWS")) return false;
    n_ew_setrows++;
    return true;
}

// Start of a split: when it holds elementwise ops, register the buffers its nodes write as spans (else: wait per op).
static void ew_begin(gen9_context * ctx, struct ggml_cgraph * cg) {
    ctx->ew_sync = ew_force_sync() || prof_on(); ctx->ew_pending = false; ctx->ew_cpu = false;
    bool any = false, waits = false;
    std::set<ggml_backend_buffer_t> bufs;
    for (int i = 0; i < cg->n_nodes; i++) {
        const struct ggml_tensor * n = cg->nodes[i];
        if (!(n->flags & GGML_TENSOR_FLAG_COMPUTE)) continue;
        // stream attention may run as the queued decoding kernel: its O must live in a span like an elementwise result
        any |= is_ew_op(n->op) || (n->op == GGML_OP_FLASH_ATTN_EXT && n->src[0]->ne[3] > 1);
        waits |= n->op == GGML_OP_MUL_MAT || n->op == GGML_OP_FLASH_ATTN_EXT || n->op == GGML_OP_GATED_DELTA_NET
                 || (n->op == GGML_OP_IM2COL && im2col_nhwc_src(n->src[1]));   // ggml-cpu's im2col cannot read channels-last
        // only nodes that write: a RESHAPE/VIEW/PERMUTE/TRANSPOSE/NONE node of a weight lives in the weights' buffer,
        // which NeMo-Speech.cpp maps read-only from the GGUF without marking it WEIGHTS -> a writable span on it made
        // every execbuffer fail with EFAULT ("Bad address")
        if (ggml_op_is_empty(n->op)) continue;
        ggml_backend_buffer_t b = n->view_src ? n->view_src->buffer : n->buffer;
        if (b && b->usage != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) bufs.insert(b);
    }
    // No call in this split waits for the GPU anyway: queued ops would cost a wait of their own at the end of the split
    // (~0.2 ms), more than ggml-cpu needs for them at these sizes. (Review 2026-11-21: the original rationale, that this lone-split
    // rule fixes whisper's 6 % slower decoder prompt, was falsified: the rule touched 6 splits and changed nothing; the
    // prompt loss comes from more GPU submissions and a dearer execbuf per submission,
    // results/whisper-ewops-decoder-ab-gp-2026-11-14.txt. The rule is kept for the waits it does avoid.)
    if (any && !waits && !getenv("GEN9_EW_LONE_GPU")) { ctx->ew_cpu = true; n_ew_cpu_splits++; return; }
    if ((!any && !ctx->nw) || ctx->ew_sync) { if (ctx->ew_sync) ctx->nw = false; return; }
    if (!ctx->chain_held) ctx->span_lock = std::unique_lock<std::mutex>(chain_mu);   // see gen9_context::span_lock
    std::lock_guard<std::mutex> lk(gpu_mu);
    for (ggml_backend_buffer_t b : bufs)
        if (gen9blas_span(ggml_backend_buffer_get_base(b), ggml_backend_buffer_get_size(b), 1)) { ctx->ew_sync = true; break; }
        else ctx->spans = true;
    if (ctx->ew_sync) { if (ctx->spans) gen9blas_span_clear(); ctx->spans = false; n_ew_sync_graphs++; ctx->nw = false; }
}
static void ew_end(gen9_context * ctx) {
    ew_flush(ctx);
    if (ctx->spans) {   // nothing of this split to clear otherwise (spans are process-wide)
        std::lock_guard<std::mutex> lk(gpu_mu);
        gen9blas_span_clear();
        ctx->spans = false;
    }
    if (ctx->span_lock.owns_lock()) ctx->span_lock.unlock();
}

// Whisper encoder: MUL_MAT (F16 or quantized weight, F32 activations) -> ADD(row bias) [-> GELU | -> ADD(residual)], each
// intermediate used once: one GEMM whose epilogue adds the bias, applies GELU and adds the residual
// (gen9blas_gemm_pb_f16w_ex, bit-identical to the separate kernels; results/whisper-epilog-fusion-model-2026-11-14.txt).
// Returns the number of nodes computed (0 = not fused). GEN9_EPI=0 turns it off.
static bool epi_off(void) { static const bool v = [] { const char * e = getenv("GEN9_EPI"); return e && !strcmp(e, "0"); }(); return v; }
static bool rows_f32(const struct ggml_tensor * t) {   // 2-D F32 with contiguous rows
    return t->type == GGML_TYPE_F32 && t->ne[2] == 1 && t->ne[3] == 1 && t->nb[0] == sizeof(float);
}
static bool overlap(const struct ggml_tensor * a, const struct ggml_tensor * b) {
    const char * a0 = (const char *) a->data, * b0 = (const char *) b->data;
    return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
}
// GEN9_EPI_ACT=0: ReLU / SiLU stay separate ops (needs the library's act epilogue, gen9-gpu-blas 2026-11-22)
static bool act_epi_on(void) { static const bool v = [] { const char * e = getenv("GEN9_EPI_ACT"); return !(e && !strcmp(e, "0")); }(); return v; }
static int gen9_try_epi(gen9_context * ctx, struct ggml_cgraph * cg, int i) {
    if (epi_off() || !gen9blas_has(GEN9BLAS_FEAT_EPILOG_EXT)) return 0;
    struct ggml_tensor * mm = cg->nodes[i];
    const struct ggml_tensor * w = mm->src[0], * x = mm->src[1];
    // F16 or a quantized weight with to_float (Q8_0 model): both are packed as FP16 (HS), the epilogue is the same
    // FP16 activations (an F16 im2col: PP-DocLayoutV3 convs) through gen9blas_gemm_pb_f16w_h_ex
    const bool xh = x->type == GGML_TYPE_F16 && x->ne[2] == 1 && x->ne[3] == 1 && x->nb[0] == 2;
    if (!ffn_weight_type(w->type) || !(xh || x->type == GGML_TYPE_F32) || !is_weight(w) || !rows_f32(mm) || !(xh || rows_f32(x))) return 0;
    if (i + 1 >= cg->n_nodes || !ggml_node_has_n_uses(cg, i, 1)) return 0;
    struct ggml_tensor * add = cg->nodes[i + 1];
    if (add->op != GGML_OP_ADD || add->src[0] != mm || !ggml_are_same_shape(add, mm) || !rows_f32(add)) return 0;
    const struct ggml_tensor * bias = add->src[1];
    const int N = (int) mm->ne[0], M = (int) mm->ne[1], K = (int) w->ne[0];
    if (!rows_f32(bias) || bias->ne[0] != N || bias->ne[1] != 1 || overlap(bias, add)) return 0;
    struct ggml_tensor * out = add;
    int gelu = 0, used = 2;
    const float * R = nullptr; int ldr = 0;
    if (i + 2 < cg->n_nodes && ggml_node_has_n_uses(cg, i + 1, 1)) {
        struct ggml_tensor * nx = cg->nodes[i + 2];
        const enum ggml_unary_op uo = nx->op == GGML_OP_UNARY ? ggml_get_unary_op(nx) : GGML_UNARY_OP_COUNT;
        if ((uo == GGML_UNARY_OP_GELU || (act_epi_on() && (uo == GGML_UNARY_OP_RELU || uo == GGML_UNARY_OP_SILU))) &&
            nx->src[0] == add && ggml_are_same_shape(nx, add) && rows_f32(nx)) {
            // activation in the epilogue (gen9blas_gemm_pb_f16w_ex act): 1 GELU, 2 ReLU, 3 SiLU (PP-DocLayoutV3 convs)
            gelu = uo == GGML_UNARY_OP_GELU ? 1 : uo == GGML_UNARY_OP_RELU ? 2 : 3; out = nx; used = 3;
        } else if (nx->op == GGML_OP_ADD && (nx->src[0] == add || nx->src[1] == add) && ggml_are_same_shape(nx, add) && rows_f32(nx)) {
            const struct ggml_tensor * r = nx->src[0] == add ? nx->src[1] : nx->src[0];
            if (ggml_are_same_shape(r, add) && rows_f32(r)) {
                if (overlap(r, nx)) n_epi_res_alias++;   // in place: a fused write would destroy R before a possible
                else { R = (const float *) r->data; ldr = (int) (r->nb[1] / sizeof(float)); out = nx; used = 3; }   // F32 redo
            }
        }
    }
    int rc, nonfinite = 0;
    gen9blas_packed_a * opa = nullptr;
    const struct ggml_tensor * pack_reader = nullptr;   // set when the GEMM's packed output is kept for this reader
    {
        std::lock_guard<std::mutex> lk(gpu_mu);
        packed_t p = get_packed(ctx, w);
        if (!p.P || p.t != GEN9BLAS_HS) { if (p.P && p.temp) gen9blas_packed_b_free(p.P); return 0; }
        gen9blas_packed_a * fpa = xh ? nullptr : pa_find(ctx, x);
        opa = epi_pack_slot(ctx, cg, i + used, out);
        if (opa && opa == fpa) opa = nullptr;   // never overwrite the input being read
        if (opa) gen9blas_epilog_pack_next(opa);
        if (xh)
            rc = gen9blas_gemm_pb_f16w_h_ex(M, (const uint16_t *) x->data, (int) (x->nb[1] / 2), p.P, (float *) out->data,
                                            (int) (out->nb[1] / sizeof(float)), (const float *) bias->data, gelu, R, ldr, &nonfinite);
        else if (fpa) {
            n_pa_used++;
            rc = gen9blas_gemm_pa_f16w_ex(fpa, p.P, (float *) out->data, (int) (out->nb[1] / sizeof(float)),
                                          (const float *) bias->data, gelu, R, ldr, &nonfinite);
        } else
            rc = gen9blas_gemm_pb_f16w_ex(M, (const float *) x->data, (int) (x->nb[1] / sizeof(float)), p.P, (float *) out->data,
                                          (int) (out->nb[1] / sizeof(float)), (const float *) bias->data, gelu, R, ldr, &nonfinite);
        if (p.temp) { gpu_wait(ctx); gen9blas_packed_b_free(p.P); }
        // The library's epilogue-pack state and epi_pack_reader are process-wide: consume them under gpu_mu (another
        // context may run a GEMM between the block above and a registration done after the lock).
        const bool keep = !rc && !nonfinite && opa && gen9blas_epilog_pack_done();
        if (opa && !keep) gen9blas_epilog_pack_done();   // no packed output kept
        pack_reader = keep ? epi_pack_reader : nullptr;
    }
    (void) K;
    if (rc) { fprintf(stderr, "gen9: fused MUL_MAT %s failed: %s\n", w->name, gen9blas_error()); return 0; }
    if (nonfinite) {   // FP16 overflow: the MUL_MAT alone the usual way (it redoes it in F32), then the next nodes one by one
        n_epi_fallback++;
        return gen9_mul_mat(ctx, mm) ? 1 : -1;
    }
    if (pack_reader) {
        gen9_context::pa_entry e; e.pa = opa; e.data = out->data; e.M = (int) ggml_nrows(out); e.K = (int) out->ne[0];
        ctx->pa_map[pack_reader] = e; n_epi_pack++;
    }
    n_epi++; n_mm_f16++; if (gelu == 1) n_epi_gelu++; else if (gelu) n_epi_act++; if (R) n_epi_res++;
    return used;
}

// Deferred channels-last IM2COL (see gen9_context::im2col_deferred): IM2COL [F16] -> RESHAPE -> MUL_MAT with an F16 weight,
// each the only use of the previous, C % 16 == 0. GEN9_CONV_PACK=0 turns it off.
static bool conv_pack_off(void) { static const bool v = getenv("GEN9_CONV_PACK") && !atoi(getenv("GEN9_CONV_PACK")); return v; }
static bool im2col_pack_ok(struct ggml_cgraph * cg, int i) {
    const struct ggml_tensor * im = cg->nodes[i], * x = im->src[1];
    if (conv_pack_off() || !gen9blas_has(GEN9BLAS_FEAT_IM2COL_PACK) || im->type != GGML_TYPE_F16 || ggml_get_op_params_i32(im, 6) != 1 ||
        !im2col_nhwc_src(x) || x->ne[2] % 16 != 0 || i + 2 >= cg->n_nodes || !ggml_node_has_n_uses(cg, i, 1)) return false;
    const struct ggml_tensor * r = cg->nodes[i + 1], * mm = cg->nodes[i + 2];
    if (!(r->op == GGML_OP_RESHAPE && r->src[0] == im && mm->op == GGML_OP_MUL_MAT && mm->src[1] == r &&
          mm->src[0]->type == GGML_TYPE_F16 && is_weight(mm->src[0]) && mm->src[0]->ne[0] == im->ne[0])) return false;
    // ggml counts no uses for view nodes (RESHAPE: 0): no other node of this graph may read the reshape or the im2col
    for (int j = i + 3; j < cg->n_nodes; j++)
        for (int k = 0; k < GGML_MAX_SRC; k++) {
            const struct ggml_tensor * sj = cg->nodes[j]->src[k];
            if (sj && (sj == r || sj == im || sj->view_src == im)) return false;
        }
    return !(r->flags & GGML_TENSOR_FLAG_OUTPUT) && !(im->flags & GGML_TENSOR_FLAG_OUTPUT);
}
static const struct ggml_tensor * deferred_of(gen9_context * ctx, const struct ggml_tensor * t) {
    if (ctx->im2col_deferred.empty() || !t) return nullptr;
    const struct ggml_tensor * b = t->op == GGML_OP_RESHAPE ? t->src[0] : t->view_src ? t->view_src : t;
    return ctx->im2col_deferred.count(b) ? b : nullptr;
}
static bool gen9_im2col(gen9_context * ctx, struct ggml_tensor * node);
static bool materialize(gen9_context * ctx, const struct ggml_tensor * im) {
    ctx->im2col_deferred.erase(im);
    return gen9_im2col(ctx, (struct ggml_tensor *) im);
}
static packed_t get_packed(gen9_context * ctx, const struct ggml_tensor * w);
// the conv as one packed-input GEMM: im2col written as the packed input, weight K permuted to tap-major, bias / ReLU / SiLU in
// the epilogue when the next nodes are ADD(bias) [+ act] as in gen9_try_epi. Returns the nodes consumed (>= 1) or 0 (not done:
// the caller materializes the im2col) or -1 (error).
static int gen9_try_conv_pack(gen9_context * ctx, struct ggml_cgraph * cg, int i, const struct ggml_tensor * im) {
    struct ggml_tensor * mm = cg->nodes[i];
    const struct ggml_tensor * w = mm->src[0], * x = im->src[1];
    if (!rows_f32(mm)) return 0;
    const int32_t * pp = (const int32_t *) im->op_params;
    const int C = (int) x->ne[2], KH = (int) im->src[0]->ne[1], KW = (int) im->src[0]->ne[0], KK = KH * KW, K = (int) w->ne[0], OC = (int) w->ne[1];
    const int OW = (int) im->ne[1], OH = (int) im->ne[2], N = (int) im->ne[3], M = (int) mm->ne[1];
    if (K != C * KK || M != N * OH * OW) return 0;
    struct ggml_tensor * out = mm; const float * bias = nullptr; int gelu = 0, used = 1;
    if (i + 1 < cg->n_nodes && ggml_node_has_n_uses(cg, i, 1)) {
        struct ggml_tensor * add = cg->nodes[i + 1];
        if (add->op == GGML_OP_ADD && add->src[0] == mm && ggml_are_same_shape(add, mm) && rows_f32(add) && rows_f32(add->src[1]) &&
            add->src[1]->ne[0] == OC && add->src[1]->ne[1] == 1 && !overlap(add->src[1], add)) {
            out = add; bias = (const float *) add->src[1]->data; used = 2;
            if (i + 2 < cg->n_nodes && ggml_node_has_n_uses(cg, i + 1, 1)) {
                struct ggml_tensor * nx = cg->nodes[i + 2];
                const enum ggml_unary_op uo = nx->op == GGML_OP_UNARY ? ggml_get_unary_op(nx) : GGML_UNARY_OP_COUNT;
                if ((uo == GGML_UNARY_OP_GELU || (act_epi_on() && (uo == GGML_UNARY_OP_RELU || uo == GGML_UNARY_OP_SILU))) &&
                    nx->src[0] == add && ggml_are_same_shape(nx, add) && rows_f32(nx)) {
                    gelu = uo == GGML_UNARY_OP_GELU ? 1 : uo == GGML_UNARY_OP_RELU ? 2 : 3; out = nx; used = 3;
                }
            }
        }
    }
    auto & wt = ctx->tm_w[{ w->data, C, KK, 0 }];
    if (wt.empty()) {   // [OC][C * KK] (k = c * KK + t, ggml's IM2COL order) -> [OC][KK * C] (k = t * C + c)
        wt.resize((size_t) OC * K);
        const ggml_fp16_t * src = (const ggml_fp16_t *) w->data;
        for (int o = 0; o < OC; o++)
            for (int c = 0; c < C; c++)
                for (int t = 0; t < KK; t++) wt[(size_t) o * K + (size_t) t * C + c] = src[(size_t) o * (w->nb[1] / 2) + (size_t) c * KK + t];
    }
    struct ggml_tensor wtm = *w; wtm.data = wt.data(); wtm.nb[1] = (size_t) K * 2; wtm.nb[2] = wtm.nb[3] = (size_t) K * OC * 2;
    // tap-shift packed A (gen9blas_conv_ts_pack: KW column-shifted copies instead of the KH * KW-fold im2col, bit-identical) for
    // stride-1 convs whose GEMM rows grow by at most GEN9_CONV_TS_WASTE (default 1.2; output columns rounded up to 16 and
    // KH - 1 extra rows per 16-column strip); GEN9_CONV_TS=0 turns it off. K % 32 != 0 (C = 48: K 432) only with the opt-in
    // GEN9_CONV_TS_KPAD=1: each kernel row padded with zeros (weight K 480, tm_wg), not bit-identical (other FP16 chunk bounds)
    static const bool ts_on = !(getenv("GEN9_CONV_TS") && !atoi(getenv("GEN9_CONV_TS")));
    static const bool ts_kpad = getenv("GEN9_CONV_TS_KPAD") && atoi(getenv("GEN9_CONV_TS_KPAD"));
    static const double ts_waste = getenv("GEN9_CONV_TS_WASTE") ? atof(getenv("GEN9_CONV_TS_WASTE")) : 1.2;
    const int ts_S = (OW + 15) / 16, ts_R2 = OH + KH - 1;
    bool ts = ts_on && gelu != 1 && pp[0] == 1 && pp[1] == 1 && pp[4] == 1 && pp[5] == 1 && KH > 1 && KW <= 16 &&
              gen9blas_has(GEN9BLAS_FEAT_CONV_TAPSHIFT) && (double) ts_S * 16 * ts_R2 <= ts_waste * OH * OW;
    const int Kts = ts ? gen9blas_conv_ts_k(KH, KW, C, ts_kpad) : K, W3 = Kts / (KH > 0 ? KH : 1);
    if (ts && (Kts % 32 != 0 || W3 < KW * C)) ts = false;
    struct ggml_tensor wtg = wtm;
    if (ts && Kts != K) {   // padded rows: k = kh * W3 + kw * C + c
        auto & g = ctx->tm_wg[{ w->data, W3, KH, KW * C }];
        if (g.empty()) {
            g.assign((size_t) OC * Kts, ggml_fp16_t());
            for (int o = 0; o < OC; o++)
                for (int kh = 0; kh < KH; kh++)
                    memcpy(&g[(size_t) o * Kts + (size_t) kh * W3], &wt[(size_t) o * K + (size_t) kh * KW * C], (size_t) KW * C * 2);
        }
        wtg.data = g.data(); wtg.ne[0] = Kts; wtg.nb[1] = (size_t) Kts * 2; wtg.nb[2] = wtg.nb[3] = (size_t) Kts * OC * 2;
    }
    int rc, nonfinite = 0;
    gen9blas_packed_a * opa = nullptr;
    bool keep_pack = false;   // the GEMM's packed output is kept for pack_reader (decided under gpu_mu)
    const struct ggml_tensor * pack_reader = nullptr;
    {
        std::lock_guard<std::mutex> lk(gpu_mu);
        opa = epi_pack_slot(ctx, cg, i + used, out);
        if (opa) { ts = false; gen9blas_epilog_pack_next(opa); }
        packed_t p = get_packed(ctx, ts ? &wtg : &wtm);
        if (!p.P || p.t != GEN9BLAS_HS) { if (p.P && p.temp) gen9blas_packed_b_free(p.P); if (opa) gen9blas_epilog_pack_done(); return 0; }
        // opt-in GEN9_CONV_DIRECT=1: bit-identical, but on UHD 620 not faster (each 16-column panel reloads and converts A:
        // 279 ms of conv GEMM vs im2col_nhwc_pack + hgemm_kc_v; PP-DocLayoutV3 page 0.94-0.97 vs 0.91-0.94 s on gp)
        static const bool direct = getenv("GEN9_CONV_DIRECT") && atoi(getenv("GEN9_CONV_DIRECT"));
        if (direct && Kts == K && gen9blas_has(GEN9BLAS_FEAT_CONV_DIRECT)) {   // implicit im2col inside the GEMM kernel: no packed-A buffer
            rc = gen9blas_conv_nhwc_f16w_ex(N, C, (int) x->ne[1], (int) x->ne[0], (const float *) x->data, (int64_t) (x->nb[3] / 4),
                                            (int64_t) (x->nb[1] / 4), (int64_t) (x->nb[0] / 4), KH, KW, OH, OW, pp[0], pp[1], pp[2], pp[3],
                                            pp[4], pp[5], p.P, (float *) out->data, (int) (out->nb[1] / sizeof(float)), bias, gelu, &nonfinite);
            if (p.temp) { gpu_wait(ctx); gen9blas_packed_b_free(p.P); }
            keep_pack = !rc && !nonfinite && opa && gen9blas_epilog_pack_done();
            if (opa && !keep_pack) gen9blas_epilog_pack_done();
            pack_reader = keep_pack ? epi_pack_reader : nullptr;
            goto conv_done;
        }
        size_t need = (size_t) (M + 15) / 16 * 16 * (size_t) ((K + 63) / 64 * 64) * 2 + 4096;
        if (ts) {
            const size_t nt = (size_t) N * ts_S * ts_R2, rows = KH * ((nt + KH - 1) / KH) + KH - 1;
            need = std::max(need, rows * (size_t) W3 * 16 * 2 + 4096);
        }
        if (need > ctx->pa_conv_bytes) { gpu_wait(ctx); ctx->pa_conv_bytes = need; }   // the buffer may be reallocated: nothing in flight
        const int s = ctx->pa_conv_next++ & 1;
        if (!ctx->pa_conv[s]) ctx->pa_conv[s] = gen9blas_packed_a_create();
        gen9blas_packed_a * pa = ctx->pa_conv[s];
        rc = ts ? gen9blas_conv_ts_pack(N, C, (int) x->ne[1], (int) x->ne[0], (const float *) x->data, (int64_t) (x->nb[3] / 4),
                                        (int64_t) (x->nb[1] / 4), (int64_t) (x->nb[0] / 4), KH, KW, OH, OW, pp[2], pp[3], Kts != K, pa, 0)
                : GEN9BLAS_DECLINED;
        if (rc == 0) n_conv_ts++;
        if (rc == GEN9BLAS_DECLINED && ts && Kts != K) {   // padded weight but no tap-shift: the plain tap-major packing
            if (p.temp) { gpu_wait(ctx); gen9blas_packed_b_free(p.P); }
            p = get_packed(ctx, &wtm);
            if (!p.P || p.t != GEN9BLAS_HS) { if (p.P && p.temp) gen9blas_packed_b_free(p.P); return 0; }
        }
        if (rc == GEN9BLAS_DECLINED)
            rc = gen9blas_im2col_nhwc_pack(N, C, (int) x->ne[1], (int) x->ne[0], (const float *) x->data, (int64_t) (x->nb[3] / 4),
                                           (int64_t) (x->nb[1] / 4), (int64_t) (x->nb[0] / 4), KH, KW, OH, OW, pp[0], pp[1], pp[2], pp[3],
                                           pp[4], pp[5], pa, 0);
        if (!rc) rc = gen9blas_gemm_pa_f16w_ex(pa, p.P, (float *) out->data, (int) (out->nb[1] / sizeof(float)), bias, gelu, nullptr, 0,
                                               &nonfinite);
        if (p.temp) { gpu_wait(ctx); gen9blas_packed_b_free(p.P); }
        // process-wide epilogue-pack state and epi_pack_reader: consumed under gpu_mu (see gen9_try_epi)
        keep_pack = !rc && !nonfinite && opa && gen9blas_epilog_pack_done();
        if (opa && !keep_pack) gen9blas_epilog_pack_done();
        pack_reader = keep_pack ? epi_pack_reader : nullptr;
    }
conv_done:
    if (rc) { fprintf(stderr, "gen9: conv pack failed: %s\n", gen9blas_error()); return 0; }
    if (nonfinite) { n_conv_pack_fallback++; return 0; }   // FP16 overflow: the caller redoes it unfused (im2col materialized)
    if (pack_reader) {
        gen9_context::pa_entry e; e.pa = opa; e.data = out->data; e.M = (int) ggml_nrows(out); e.K = (int) out->ne[0];
        ctx->pa_map[pack_reader] = e; n_epi_pack++;
    }
    n_conv_pack++; n_epi++; n_mm_f16++; if (gelu) n_epi_act++;
    ctx->im2col_deferred.erase(im);
    return used;
}

// GATED_DELTA_NET (gen9blas_gated_delta_net: recurrent, the state of each head in registers for the whole batch). It waits
// for its result (one wait per linear-attention layer); a library error recomputes the node on ggml-cpu.
// L2_NORM (q / k of the linear attention, strided views), queued like RMS_NORM
static bool gen9_l2_norm(gen9_context * ctx, struct ggml_tensor * node) {
    const struct ggml_tensor * x = node->src[0];
    float eps; memcpy(&eps, node->op_params, sizeof eps);
    const int64_t ne[3] = { x->ne[1], x->ne[2], x->ne[3] };
    const int64_t xs[3] = { (int64_t) (x->nb[1] / 4), (int64_t) (x->nb[2] / 4), (int64_t) (x->nb[3] / 4) };
    const int64_t ys[3] = { (int64_t) (node->nb[1] / 4), (int64_t) (node->nb[2] / 4), (int64_t) (node->nb[3] / 4) };
    int rc;
    { std::lock_guard<std::mutex> lk(gpu_mu);
      rc = gen9blas_l2_norm((int) x->ne[0], ne, (const float *) x->data, xs, (float *) node->data, ys, eps, ctx->ew_sync); }
    if (!ew_after(ctx, rc, "L2_NORM")) return false;
    n_ew_l2n++;
    return true;
}

static void gen9_gdn(gen9_context * ctx, struct ggml_cgraph * cg, int i) {
    struct ggml_tensor * node = cg->nodes[i];
    const struct ggml_tensor * q = node->src[0], * k = node->src[1], * v = node->src[2], * g = node->src[3], * beta = node->src[4],
                             * st = node->src[5];
    const int64_t qs[3] = { (int64_t) (q->nb[1] / 4), (int64_t) (q->nb[2] / 4), (int64_t) (q->nb[3] / 4) };
    const int64_t ks[3] = { (int64_t) (k->nb[1] / 4), (int64_t) (k->nb[2] / 4), (int64_t) (k->nb[3] / 4) };
    const int64_t vs[3] = { (int64_t) (v->nb[1] / 4), (int64_t) (v->nb[2] / 4), (int64_t) (v->nb[3] / 4) };
    ew_flush(ctx);
    int rc;
    { std::lock_guard<std::mutex> lk(gpu_mu);
      rc = gen9blas_gated_delta_net((int) v->ne[0], (int) v->ne[1], (int) v->ne[2], (int) v->ne[3], ggml_get_op_params_i32(node, 0),
                                    (const float *) q->data, qs, (int) q->ne[1], (int) q->ne[3], (const float *) k->data, ks,
                                    (int) k->ne[1], (int) k->ne[3], (const float *) v->data, vs, (const float *) g->data,
                                    (const float *) beta->data, (const float *) st->data, (int64_t) (st->nb[3] / 4),
                                    (float *) node->data, 1); }
    if (rc) {
        fprintf(stderr, "gen9: GATED_DELTA_NET failed (%s), computing it on ggml-cpu\n", gen9blas_error());
        cpu_node(ctx, cg, i); n_gdn_cpu++; return;
    }
    n_gdn++;
}

// ---------------- GEN9_CHAIN: one submission per split ----------------
// Conservative GPU time of a node in ms (the 200 GFLOPS of lib/src/gemm.c est_ms on Gen12, plus a fixed cost).
static double node_est_ms(const struct ggml_tensor * n) {
    double fl = 0;
    if (n->op == GGML_OP_MUL_MAT)
        fl = 2.0 * (double) n->src[0]->ne[0] * (double) n->ne[0] * (double) n->ne[1] * (double) n->ne[2] * (double) n->ne[3];
    else if (n->op == GGML_OP_FLASH_ATTN_EXT) {
        const struct ggml_tensor * q = n->src[0], * k = n->src[1];
        fl = 4.0 * (double) q->ne[0] * (double) q->ne[2] * (double) q->ne[1] * (double) k->ne[1];
    }
    return fl / 200e6 + 0.01;
}
static bool chain_over(gen9_context * ctx, double ms) { return ctx->nw && ctx->chain_ms > 0 && ctx->chain_ms + ms > chain_budget_ms(); }
static void chain_add(gen9_context * ctx, double ms) { if (ctx->nw) ctx->chain_ms += ms; }
// Submit and wait: the budget guard must not rely on ew_pending being exactly right (a wait with nothing queued is free).
static void chain_flush(gen9_context * ctx) {
    std::lock_guard<std::mutex> lk(gpu_mu);
    gpu_wait(ctx);
    ctx->ew_pending = false;
}
// Does the split hold work this backend runs on the GPU? (Spans are only registered then.)
static bool split_has_gpu(struct ggml_cgraph * cg) {
    for (int i = 0; i < cg->n_nodes; i++) {
        const struct ggml_tensor * n = cg->nodes[i];
        if (!(n->flags & GGML_TENSOR_FLAG_COMPUTE)) continue;
        if (n->op == GGML_OP_MUL_MAT || n->op == GGML_OP_FLASH_ATTN_EXT || n->op == GGML_OP_GLU || n->op == GGML_OP_GATED_DELTA_NET) return true;
        if (is_ew_op(n->op) && !ew_off()) return true;
    }
    return false;
}
// A node that writes into memory it also reads (in place): recomputing the split would apply it twice.
static bool split_has_inplace(struct ggml_cgraph * cg) {
    for (int i = 0; i < cg->n_nodes; i++) {
        const struct ggml_tensor * n = cg->nodes[i];
        if (ggml_op_is_empty(n->op)) continue;
        for (int s = 0; s < GGML_MAX_SRC; s++) if (overlaps(n, n->src[s])) return true;
    }
    return false;
}
static bool ensure_cpu(gen9_context * ctx) {
    if (!ctx->cpu) {
        ctx->cpu = ggml_backend_cpu_init();
        const char * e = getenv("GEN9_CPU_THREADS");
        ggml_backend_cpu_set_n_threads(ctx->cpu, e && atoi(e) > 0 ? atoi(e) : (int) std::max(1u, std::thread::hardware_concurrency()));
    }
    return ctx->cpu != nullptr;
}
// After an FP16 overflow in a chained split: the GPU work is finished (flushed), so the whole split is recomputed on
// ggml-cpu. Numerics are then the CPU's (like any node this backend declines), not the GPU's.
static int cpu_rerun_split(gen9_context * ctx, struct ggml_cgraph * cg) {
    if (!ensure_cpu(ctx)) return -1;
    struct ggml_cgraph one = *cg;
    one.size = 0; one.n_nodes = cg->n_nodes; one.n_leafs = 0; one.nodes = cg->nodes;
    one.grads = nullptr; one.grad_accs = nullptr; one.leafs = nullptr; one.uid = 0;
    return ggml_backend_graph_compute(ctx->cpu, &one) == GGML_STATUS_SUCCESS ? 0 : -1;
}

static enum ggml_status gen9_graph_compute(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    gen9_context * ctx = (gen9_context *) backend->context;
    // Declared first: released last, after the spans of this split are cleared (GEN9_CHAIN only).
    std::unique_lock<std::mutex> chain_lock(chain_mu, std::defer_lock);
    n_graphs++;
    const auto pg0 = std::chrono::steady_clock::now();
    struct pr_guard { std::chrono::steady_clock::time_point t; ~pr_guard() { if (prof_on()) pr_graph_s = pr_graph_s + std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count(); } } pguard{ pg0 };
    // GEN9_MM_NOWAIT=1: a split whose products all have M <= 16 (several sequences decoded together) queues them without
    // waiting; one wait at the end, then the FP16-overflow flags: any overflow fails the graph (the caller retries without)
    ctx->nw = false;
    ctx->gpu_failed = false;
    const bool chained = chain_on() && gpu_ok() && split_has_gpu(cgraph);   // GEN9_CHAIN: any M, one wait per split
    if (chained) { chain_lock.lock(); ctx->nw = true; }   // spans / no-wait are process-wide: one chained split at a time
    ctx->chain_held = chained;
    if (!ctx->nw && mm_nowait_on()) {
        bool mm = false, small = true;
        for (int j = 0; j < cgraph->n_nodes; j++) {
            const struct ggml_tensor * n = cgraph->nodes[j];
            if (n->op != GGML_OP_MUL_MAT || !(n->flags & GGML_TENSOR_FLAG_COMPUTE)) continue;
            mm = true; small &= n->src[1]->ne[1] <= mm_nowait_m();
        }
        ctx->nw = mm && small;
    }
    ew_begin(ctx, cgraph);
    ctx->chain_ms = 0;
    if (ctx->nw && chained) n_chain_splits++;
    struct ew_guard { gen9_context * c; ~ew_guard() { ew_end(c); } } guard{ ctx };
    struct nw_guard { gen9_context * c; ~nw_guard() { if (c->nw) { std::lock_guard<std::mutex> lk(gpu_mu); gen9blas_flush(); gen9blas_nowait_pending(); gen9blas_set_nowait(0); c->nw = false; } } } nwg{ ctx };
    if (ctx->nw) { std::lock_guard<std::mutex> lk(gpu_mu); gen9blas_set_nowait(1); n_nw_splits++; }
    ctx->done.assign(cgraph->n_nodes, 0);
    // pa_map is NOT cleared per split: whisper's norm1 output feeds K, V and Q in three different splits (the K / V
    // copies into the cache run on the CPU in between); entries are checked against the tensor's data pointer
    for (int i = 0; i < cgraph->n_nodes; i++) {
        struct ggml_tensor * node = cgraph->nodes[i];
        if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) { n_noop++; continue; }
        if (ctx->done[i]) continue;
        if (chain_over(ctx, node_est_ms(node))) { chain_flush(ctx); ctx->chain_ms = 0; n_chain_budget++; }
        chain_add(ctx, node_est_ms(node));
        const bool prof = prof_on(); const int i0 = i; int pk = -1;
        std::chrono::steady_clock::time_point pt0;
        std::vector<char> done0;
        if (prof) { pt0 = std::chrono::steady_clock::now(); if (node->op == GGML_OP_MUL_MAT) done0 = ctx->done; }
        switch (node->op) {
            case GGML_OP_NONE: case GGML_OP_RESHAPE: case GGML_OP_VIEW: case GGML_OP_PERMUTE: case GGML_OP_TRANSPOSE:
                n_noop++;
                break;
            case GGML_OP_MUL_MAT:
                // GEN9_MM_F32=1 (diagnostics): weight MUL_MATs with F32 activations in full F32 (weights dequantized to F32
                // per call, SGEMM) instead of the FP16 paths -- to measure what FP16 costs in accuracy; slow
                if (mm_f32_forced() && node->src[1]->type == GGML_TYPE_F32 && node->src[0]->type != GGML_TYPE_F32 &&
                    ggml_is_contiguous(node->src[1]) && node->src[1]->ne[2] == 1 && node->src[1]->ne[3] == 1) {
                    ew_flush(ctx); mm_f32_recompute(node); n_mm_forced_f32++; if (ctx->nw) ctx->ew_pending = true; pk = PR_MM; break;
                }
                if (mm_batched_ok(node)) {
                    ew_flush(ctx);
                    if (!gen9_mul_mat_batched(node)) return GGML_STATUS_FAILED;
                    if (ctx->nw) ctx->ew_pending = true;
                    pk = PR_MM; break;
                }
                if (ctx->nw) ctx->ew_pending = true;   // no-wait products: a CPU node or the split end must flush first
                if (const struct ggml_tensor * im = deferred_of(ctx, node->src[1])) {   // conv: im2col straight into the packed input
                    const int used = gen9_try_conv_pack(ctx, cgraph, i, im);
                    if (used < 0) return GGML_STATUS_FAILED;
                    if (used > 0) { i += used - 1; pk = PR_EPI; break; }
                    if (!materialize(ctx, im)) return GGML_STATUS_FAILED;
                }
                if (gen9_try_ffn(ctx, cgraph, i)) { chain_add(ctx, 3 * node_est_ms(node)); i += 3; pk = PR_FFN; break; }
                if (gen9_try_multi(ctx, cgraph, i)) { pk = PR_QKV; break; }
                {
                    const int used = gen9_try_epi(ctx, cgraph, i);
                    if (used < 0) return GGML_STATUS_FAILED;
                    if (used > 0) { i += used - 1; pk = PR_EPI; break; }
                }
                if (!gen9_mul_mat(ctx, node)) return GGML_STATUS_FAILED;
                pk = PR_MM;
                break;
            case GGML_OP_GLU:
                ew_flush(ctx);
                gen9_glu_alone(node);
                pk = PR_GLU;
                break;
            case GGML_OP_RMS_NORM: {
                if (ctx->ew_cpu) { cpu_node(ctx, cgraph, i); n_ew_cpu_nodes++; pk = PR_EWCPU; break; }
                const int used = gen9_rms_norm(ctx, cgraph, i);
                if (!used) return GGML_STATUS_FAILED;
                i += used - 1; pk = PR_RMS;
                break;
            }
            case GGML_OP_ADD: case GGML_OP_MUL:
                if (ctx->ew_cpu) { cpu_node(ctx, cgraph, i); n_ew_cpu_nodes++; pk = PR_EWCPU; break; }
                if (!gen9_binop(ctx, node)) return GGML_STATUS_FAILED;
                pk = PR_BINOP;
                break;
            case GGML_OP_ROPE:
                if (ctx->ew_cpu) { cpu_node(ctx, cgraph, i); n_ew_cpu_nodes++; pk = PR_EWCPU; break; }
                if (!gen9_rope(ctx, node)) return GGML_STATUS_FAILED;
                pk = PR_ROPE;
                break;
            case GGML_OP_SET_ROWS:
                if (ctx->ew_cpu) { cpu_node(ctx, cgraph, i); n_ew_cpu_nodes++; pk = PR_EWCPU; break; }
                if (!gen9_set_rows(ctx, node)) return GGML_STATUS_FAILED;
                pk = PR_BINOP;   // profiled with ADD/MUL (a copy of a few rows)
                break;
            case GGML_OP_NORM: {
                if (ctx->ew_cpu) { cpu_node(ctx, cgraph, i); n_ew_cpu_nodes++; pk = PR_EWCPU; break; }
                const int used = gen9_layer_norm(ctx, cgraph, i);
                if (!used) return GGML_STATUS_FAILED;
                i += used - 1; pk = PR_NORM;
                break;
            }
            case GGML_OP_UNARY:
                if (ctx->ew_cpu || ggml_get_unary_op(node) == GGML_UNARY_OP_SILU) { cpu_node(ctx, cgraph, i); n_ew_cpu_nodes++; pk = PR_EWCPU; break; }
                if (!gen9_gelu(ctx, node)) return GGML_STATUS_FAILED;
                pk = PR_GELU;
                break;
            case GGML_OP_CONV_2D_DW:
                if (ctx->ew_cpu) { cpu_node(ctx, cgraph, i); n_ew_cpu_nodes++; pk = PR_EWCPU; break; }
                if (!gen9_dw(ctx, node)) return GGML_STATUS_FAILED;
                pk = PR_GELU;
                break;
            case GGML_OP_IM2COL:
                if (!ctx->ew_cpu && im2col_pack_ok(cgraph, i)) { ctx->im2col_deferred.insert(node); n_conv_deferred++; n_noop++; break; }
                if (ctx->ew_cpu) { cpu_node(ctx, cgraph, i); n_ew_cpu_nodes++; pk = PR_EWCPU; break; }
                if (!gen9_im2col(ctx, node)) return GGML_STATUS_FAILED;
                pk = PR_GELU;
                break;
            case GGML_OP_CPY: case GGML_OP_CONT: case GGML_OP_DUP:
                if (ctx->ew_cpu) { cpu_node(ctx, cgraph, i); n_ew_cpu_nodes++; pk = PR_EWCPU; break; }
                if (!gen9_cpy(ctx, cgraph, i)) return GGML_STATUS_FAILED;
                pk = PR_BINOP;   // profiled with ADD/MUL (memory-bound copies)
                break;
            case GGML_OP_POOL_1D: case GGML_OP_POOL_2D:
                if (ctx->ew_cpu) { cpu_node(ctx, cgraph, i); n_ew_cpu_nodes++; pk = PR_EWCPU; break; }
                if (!gen9_pool(ctx, node)) return GGML_STATUS_FAILED;
                pk = PR_BINOP;
                break;
            case GGML_OP_SET:
                if (ctx->ew_cpu) { cpu_node(ctx, cgraph, i); n_ew_cpu_nodes++; pk = PR_EWCPU; break; }
                if (!gen9_set(ctx, node)) return GGML_STATUS_FAILED;
                pk = PR_BINOP;
                break;
            case GGML_OP_CONCAT:
                if (ctx->ew_cpu) { cpu_node(ctx, cgraph, i); n_ew_cpu_nodes++; pk = PR_EWCPU; break; }
                if (!gen9_concat(ctx, node)) return GGML_STATUS_FAILED;
                pk = PR_BINOP;
                break;
            case GGML_OP_UPSCALE:
                if (ctx->ew_cpu) { cpu_node(ctx, cgraph, i); n_ew_cpu_nodes++; pk = PR_EWCPU; break; }
                if (!gen9_upscale(ctx, node)) return GGML_STATUS_FAILED;
                pk = PR_BINOP;
                break;
            case GGML_OP_FLASH_ATTN_EXT:
                gen9_flash_attn(ctx, cgraph, i);
                pk = PR_FA;
                break;
            case GGML_OP_L2_NORM:
                if (ctx->ew_cpu) { cpu_node(ctx, cgraph, i); n_ew_cpu_nodes++; pk = PR_EWCPU; break; }
                if (!gen9_l2_norm(ctx, node)) return GGML_STATUS_FAILED;
                pk = PR_RMS;
                break;
            case GGML_OP_GATED_DELTA_NET:
                gen9_gdn(ctx, cgraph, i);
                pk = PR_GDN;
                break;
            default:
                GGML_ABORT("gen9: unsupported op %s reached graph_compute", ggml_op_desc(node));
        }
        if (prof && pk >= 0) {
            if (pk != PR_FA && pk != PR_EWCPU) ew_flush(ctx);   // ew_sync waits already; GEMM paths wait in the library
            const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - pt0).count();
            double fl = 0;
            for (int j = 0; j < cgraph->n_nodes; j++) {   // MUL_MATs computed by this branch (range or marked done)
                const struct ggml_tensor * n = cgraph->nodes[j];
                if (n->op != GGML_OP_MUL_MAT || !((j >= i0 && j <= i) || (!done0.empty() && !done0[j] && ctx->done[j]))) continue;
                fl += 2.0 * (double) n->src[0]->ne[0] * (double) n->ne[0] * (double) n->ne[1] * (double) n->ne[2] * (double) n->ne[3];
            }
            if (pk == PR_FA) fl = 0;
            pr_t[pk] = pr_t[pk] + dt; pr_flop[pk] = pr_flop[pk] + fl; pr_n[pk]++;
        }
    }
    while (!ctx->im2col_deferred.empty())   // never left: its MUL_MAT is in the same graph; written anyway for any other reader
        if (!materialize(ctx, *ctx->im2col_deferred.begin())) return GGML_STATUS_FAILED;
    if (ctx->nw) {
        int bad;
        {
            std::lock_guard<std::mutex> lk(gpu_mu);
            if (gen9blas_flush()) { fprintf(stderr, "gen9: flush failed: %s\n", gen9blas_error()); return GGML_STATUS_FAILED; }
            ctx->ew_pending = false;
            bad = gen9blas_nowait_pending();
            gen9blas_set_nowait(0); ctx->nw = false;
        }
        if (bad) {
            n_nw_overflow++;
            if (chained && !split_has_inplace(cgraph)) {   // the GPU work is done and the split writes nothing in place
                n_chain_fallback++;
                fprintf(stderr, "gen9: %d chained products overflowed FP16; recomputing the split on ggml-cpu\n", bad);
                if (cpu_rerun_split(ctx, cgraph)) return GGML_STATUS_FAILED;
                // the GPU GEMM epilogues may have written packed inputs of overflowed results (GEN9_EPI_PACK): the CPU
                // rerun writes the real tensors but not those copies, so drop them (the next GEMM packs for itself)
                ctx->pa_map.clear();
            } else {
                if (chained) n_chain_overflow_fail++;
                fprintf(stderr, "gen9: %d no-wait products overflowed FP16; graph failed (rerun without GEN9_MM_NOWAIT / GEN9_CHAIN)\n", bad);
                return GGML_STATUS_FAILED;
            }
        }
    }
    ew_flush(ctx);   // the split's queued elementwise ops: ew_end waits only after the status is chosen
    if (ctx->gpu_failed) return GGML_STATUS_FAILED;   // a wait failed (e.g. a GPU reset): no stale result as success
    return GGML_STATUS_SUCCESS;
}

static struct ggml_backend_i gen9_backend_i = {
    /* .get_name            = */ gen9_backend_get_name,
    /* .free                = */ gen9_backend_free,
    /* .set_tensor_async    = */ NULL,
    /* .get_tensor_async    = */ NULL,
    /* .set_tensor_2d_async = */ NULL,
    /* .get_tensor_2d_async = */ NULL,
    /* .cpy_tensor_async    = */ NULL,
    /* .synchronize         = */ NULL,
    /* .graph_plan_create   = */ NULL,
    /* .graph_plan_free     = */ NULL,
    /* .graph_plan_update   = */ NULL,
    /* .graph_plan_compute  = */ NULL,
    /* .graph_compute       = */ gen9_graph_compute,
    /* .event_record        = */ NULL,
    /* .event_wait          = */ NULL,
    /* .graph_optimize      = */ NULL,
};

static ggml_guid_t gen9_guid(void) {
    static ggml_guid guid = { 0x67, 0x65, 0x6e, 0x39, 0x62, 0x6c, 0x61, 0x73, 0x2d, 0x75, 0x68, 0x64, 0x36, 0x32, 0x30, 0x01 };
    return &guid;
}

ggml_backend_reg_t ggml_backend_gen9_reg(void);

// Must never return NULL: llama.cpp throws for an ACCEL device that fails (llama-context.cpp:491-493).
static ggml_backend_t gen9_device_init_backend(ggml_backend_dev_t, const char *) {
    return new ggml_backend {
        /* .guid    = */ gen9_guid(),
        /* .iface   = */ gen9_backend_i,
        /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_gen9_reg(), 0),
        /* .context = */ new gen9_context,
    };
}

// ---------------- device ----------------

static const char * gen9_dev_get_name(ggml_backend_dev_t) { return "GEN9"; }
static const char * gen9_dev_get_description(ggml_backend_dev_t) { return "Intel Gen9 GPU via gen9blas (kcl, i915)"; }
static void gen9_dev_get_memory(ggml_backend_dev_t, size_t * free, size_t * total) { *free = 0; *total = 0; }   // as ggml-blas
static enum ggml_backend_dev_type gen9_dev_get_type(ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_ACCEL; }

static void gen9_dev_get_props(ggml_backend_dev_t dev, struct ggml_backend_dev_props * props) {
    props->name = gen9_dev_get_name(dev);
    props->description = gen9_dev_get_description(dev);
    gen9_dev_get_memory(dev, &props->memory_free, &props->memory_total);
    props->type = gen9_dev_get_type(dev);
    props->device_id = "0000:00:02.0";
    props->caps = {
        /* .async                = */ false,
        /* .host_buffer          = */ false,
        /* .buffer_from_host_ptr = */ true,
        /* .events               = */ false,
        /* .mmap_support         = */ true,
    };
}

// Own buffer type "GEN9_Host": ordinary CPU memory in the standard ggml layout (is_host), allocated by the CPU buffer
// type. It only exists so that llama.cpp puts it first in the weight list of an ACCEL device (llama-model.cpp:1234-1243
// skips the plain CPU type): weights whose MUL_MAT GEN9 accepts then stay in the standard layout instead of going to
// ggml-cpu's REPACK buffer, which GEN9 cannot read (Q4_K etc. were all left on the CPU before). With mmap, llama.cpp still
// wraps the file through buffer_from_host_ptr (a plain CPU buffer). The CPU reads these weights as any host buffer.
static const char * gen9_buft_get_name(ggml_backend_buffer_type_t) { return "GEN9_Host"; }
static ggml_backend_buffer_type_t gen9_buft(void);
static ggml_backend_buffer_t gen9_buft_alloc(ggml_backend_buffer_type_t, size_t size) {
    ggml_backend_buffer_t b = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size);
    if (b) b->buft = gen9_buft();
    return b;
}
static size_t gen9_buft_get_alignment(ggml_backend_buffer_type_t) { return ggml_backend_buft_get_alignment(ggml_backend_cpu_buffer_type()); }
static bool gen9_buft_is_host(ggml_backend_buffer_type_t) { return true; }

ggml_backend_reg_t ggml_backend_gen9_reg(void);
static ggml_backend_buffer_type_t gen9_buft(void) {
    static struct ggml_backend_buffer_type t = {
        /* .iface = */ {
            /* .get_name         = */ gen9_buft_get_name,
            /* .alloc_buffer     = */ gen9_buft_alloc,
            /* .alloc_buffer_n   = */ NULL,
            /* .get_alignment    = */ gen9_buft_get_alignment,
            /* .get_max_size     = */ NULL,
            /* .get_alloc_size   = */ NULL,
            /* .get_alloc_size_n = */ NULL,
            /* .is_host          = */ gen9_buft_is_host,
        },
        /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_gen9_reg(), 0),
        /* .context = */ NULL,
    };
    return &t;
}

static ggml_backend_buffer_type_t gen9_dev_get_buffer_type(ggml_backend_dev_t) {
    return getenv("GEN9_CPU_BUFT") ? ggml_backend_cpu_buffer_type() : gen9_buft();   // GEN9_CPU_BUFT: old behaviour (A/B)
}

static ggml_backend_buffer_t gen9_dev_buffer_from_host_ptr(ggml_backend_dev_t, void * ptr, size_t size, size_t) {
    return ggml_backend_cpu_buffer_from_ptr(ptr, size);
}

static bool fits_int(int64_t v) { return v > 0 && v <= INT_MAX; }

// Smallest batch (tokens, op->ne[1]) taken by MUL_MAT and the fused FFN: GEN9_MIN_BATCH, default 8. Measured crossover
// (results/ggml-backend-min-batch-2026-11-13.txt): with Q4_K_M weights the GPU wins from 5-6 tokens, with F16 from 8
// (tie at 5-7); at 4 tokens and below the CPU wins on all four models tried. Was 32 until 2026-11-13 (design choice).
static int min_batch(void) {
    static const int v = [] { const char * e = getenv("GEN9_MIN_BATCH"); const int b = e ? atoi(e) : 8; return b >= 1 ? b : 8; }();
    return v;
}

// Design section 7: F32 or F16 weights, F32 activations and result.
static bool gen9_supports_mul_mat(const struct ggml_tensor * op) {
    const struct ggml_tensor * w = op->src[0], * x = op->src[1];
    n_mm_asked++;
    const bool w_ok = w->type == GGML_TYPE_F32 || w->type == GGML_TYPE_F16 ||
                      (ggml_is_quantized(w->type) && ggml_get_type_traits(w->type)->to_float != nullptr);   // Q1: dequantized
    const bool x_ok = x->type == GGML_TYPE_F32 || (x->type == GGML_TYPE_F16 && w->type != GGML_TYPE_F32);   // F16: conv_1d (im2col)
    if (!w_ok || !x_ok || op->type != GGML_TYPE_F32) {
        n_mm_declined_type++; return false;
    }
    if (mm_batched_ok(op)) { if (!gpu_ok()) { n_mm_declined_gpu++; return false; } return true; }
    if (w->ne[2] != 1 || w->ne[3] != 1 || x->ne[2] != 1 || x->ne[3] != 1 || !ggml_is_contiguous(w) || !ggml_is_contiguous(x) ||
        !ggml_is_contiguous(op) || !fits_int(w->ne[0]) || !fits_int(w->ne[1]) || !fits_int(x->ne[1])) { n_mm_declined_shape++; return false; }
    // N or K under 32 pad the GEMM tiles; worth it only for many rows (PP-DocLayoutV3 stem: 160000 x 32 x 27 and 160000 x 16 x 128
    // ran ~36 ms on ggml-cpu per page)
    const bool narrow = op->ne[0] < 32 || x->ne[0] < 32;
    if ((narrow && !(op->ne[1] >= 4096 && op->ne[0] >= 8 && x->ne[0] >= 8)) || op->ne[1] < min_batch()) { n_mm_declined_batch++; return false; }
    if (ggml_get_op_params_i32(op, 1) == GGML_HINT_SRC0_IS_HADAMARD) { n_mm_declined_hint++; return false; }
    if (w->type != GGML_TYPE_F32) {   // FP16 chunk sums and FP16 activations: not allowed if F32 / BF16 precision is required
        const enum ggml_prec acc = ggml_prec_get_acc(op), p1 = ggml_prec_get_src(op, 1);
        if (acc == GGML_PREC_F32 || acc == GGML_PREC_BF16 || p1 == GGML_PREC_F32 || p1 == GGML_PREC_BF16) { n_mm_declined_hint++; return false; }
    }
    if (!gpu_ok()) { n_mm_declined_gpu++; return false; }
    return true;
}

// Elementwise ops (see gen9_rms_norm): F32 rows, at least GEN9_EW_MIN_ROWS rows (tokens; default GEN9_MIN_BATCH, as
// MUL_MAT). A 384-row default was tried and dropped: on llama.cpp pp256 the GPU ops win (+1-3.5 %, 3 pairs), so row count
// does not explain whisper's decoder prompt (256 rows, 6 % slower with them; under investigation).
static int ew_min_rows(void) {
    static const int v = [] { const char * e = getenv("GEN9_EW_MIN_ROWS"); return e && atoi(e) >= 1 ? atoi(e) : 0; }();
    return std::max(v, min_batch());
}
// Tokens of an elementwise op, for the GEN9_EW_MIN_ROWS threshold: rows of a 2-D tensor [n, tokens]; with dims 2 or 3 in
// use, dim 1 is heads ([d_head, heads, tokens]: per-head norms), so rows / ne[1]. Counting rows let per-head norms of a
// single decoded token through (Qwen3.5: 16-32 rows) -> ~25 GEN9 splits per token that ran on ggml-cpu anyway; OvisOCR3
// generated 12.0 t/s with GEN9 vs 18.9 on the CPU alone (results/gdn-ovisocr3-kp-2026-11-22.txt).
static int64_t ew_tokens(const struct ggml_tensor * op) {
    const int64_t r = ggml_nrows(op);
    return op->ne[2] > 1 || op->ne[3] > 1 ? r / std::max<int64_t>(op->ne[1], 1) : r;
}
// GEN9_EW_MIN_ELEMS: elementwise ops with fewer elements stay on ggml-cpu (default 0: no floor). The PP-DocLayoutV3 runner sets it
// so the decoder's 1200-element box arithmetic stays in the CPU split around it instead of ping-ponging (Fable round 2)
static int64_t ew_min_elems(void) {
    static const int64_t v = [] { const char * e = getenv("GEN9_EW_MIN_ELEMS"); return e ? (int64_t) atoll(e) : (int64_t) 0; }();
    return v;
}
static bool gen9_supports_ew(const struct ggml_tensor * op) {
    n_ew_asked++;
    if (ggml_nelements(op) < ew_min_elems()) return false;
    auto f32_rows = [](const struct ggml_tensor * t) {
        return t && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && fits_int(t->ne[0]) && fits_int(ggml_nrows(t));
    };
    bool ok = false;
    static const char * skip = getenv("GEN9_EW_SKIP");   // diagnostics: comma list of rms,add,mul,rope left to the CPU
    const char * nm = op->op == GGML_OP_RMS_NORM ? "rms" : op->op == GGML_OP_ADD ? "add" : op->op == GGML_OP_MUL ? "mul" :
                      op->op == GGML_OP_NORM ? "lnorm" : op->op == GGML_OP_UNARY ? "gelu" : op->op == GGML_OP_IM2COL ? "im2col" : op->op == GGML_OP_CONV_2D_DW ? "dw" : op->op == GGML_OP_CONCAT ? "concat" : (op->op == GGML_OP_POOL_1D || op->op == GGML_OP_POOL_2D) ? "pool" : op->op == GGML_OP_SET ? "set" :
                      op->op == GGML_OP_SET_ROWS ? "setrows" : op->op == GGML_OP_UPSCALE ? "upscale" :
                      (op->op == GGML_OP_CPY || op->op == GGML_OP_CONT || op->op == GGML_OP_DUP) ? "cpy" : "rope";
    if (!ew_off() && !(skip && strstr(skip, nm))) switch (op->op) {
        case GGML_OP_RMS_NORM: {
            float eps; memcpy(&eps, op->op_params, sizeof eps);
            ok = f32_rows(op->src[0]) && f32_rows(op) && ggml_are_same_shape(op->src[0], op) && eps >= 0.0f && ew_tokens(op) >= ew_min_rows();
            break;
        }
        case GGML_OP_NORM: {
            float eps; memcpy(&eps, op->op_params, sizeof eps);
            ok = f32_rows(op->src[0]) && f32_rows(op) && ggml_are_same_shape(op->src[0], op) && eps >= 0.0f && ew_tokens(op) >= ew_min_rows();
            break;
        }
        case GGML_OP_IM2COL:
            ok = im2col_ok(op);
            break;
        case GGML_OP_CONV_2D_DW:
            ok = dw_ok(op);
            break;
        case GGML_OP_CPY: case GGML_OP_CONT: case GGML_OP_DUP: {   // F32 / F16, any strides, same element count (gen9_cpy)
            const struct ggml_tensor * a = op->src[0];
            auto t_ok = [](const struct ggml_tensor * t) {
                if (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_F16) return false;
                const size_t es = ggml_type_size(t->type);
                for (int k = 0; k < 4; k++) if (!fits_int(t->ne[k]) || t->nb[k] % es) return false;
                return fits_int(t->ne[0] * t->ne[1]) && fits_int(t->ne[2] * t->ne[3]);
            };
            // copies of the recurrent state into llama.cpp's cache (a view of the GATED_DELTA_NET result, or of the conv-state
            // CONCAT): taken whatever their size. They sit in CPU-assigned cache buffers between the layer's MUL_MATs and
            // GATED_DELTA_NET; declined, they cut the scheduler's GEN9 expansion and GATED_DELTA_NET is never offered
            // (ggml-backend.cpp pass 2 stops at CPU nodes; pass 3 needs the same buffer type)
            const struct ggml_tensor * as = a->view_src ? a->view_src : a;
            const bool rec = (as->op == GGML_OP_GATED_DELTA_NET || as->op == GGML_OP_CONCAT) && !gdn_off() && gen9blas_has(GEN9BLAS_FEAT_GDN);
            ok = vision_ops_on() && t_ok(a) && t_ok(op) && ggml_nelements(a) == ggml_nelements(op) && gpu_ok() && gen9blas_has(GEN9BLAS_FEAT_CPY) &&
                 (rec || ew_tokens(op) >= ew_min_rows());
            break;
        }
        case GGML_OP_POOL_1D: case GGML_OP_POOL_2D:
            ok = pool_ok(op);
            break;
        case GGML_OP_SET:
            ok = set_ok(op);
            break;
        case GGML_OP_CONCAT: {
            const struct ggml_tensor * a = op->src[0], * b = op->src[1];
            const int d = ggml_get_op_params_i32(op, 0);
            auto al = [](const struct ggml_tensor * t, size_t e) { return t->nb[0] % e == 0 && t->nb[1] % e == 0 && t->nb[2] % e == 0 && t->nb[3] % e == 0; };
            ok = b && d >= 0 && d < 4 && (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16) && a->type == op->type && b->type == op->type &&
                 al(a, ggml_type_size(a->type)) && al(b, ggml_type_size(b->type)) && al(op, ggml_type_size(op->type)) &&
                 gpu_ok() && gen9blas_has(GEN9BLAS_FEAT_CPY) && ggml_nelements(op) >= 4096 && (concat_rows_ok(op) ? !concat_off() : concat_on());
            break;
        }
        case GGML_OP_UPSCALE: {
            const struct ggml_tensor * a = op->src[0];
            const int32_t mf = ggml_get_op_params_i32(op, 0);
            ok = vision_ops_on() && a->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && ((mf & 0xFF) == 0 || (mf & 0xFF) == 1) &&
                 !(mf & ~0x3FF) && a->nb[0] % 4 == 0 && a->nb[1] % 4 == 0 && a->nb[2] % 4 == 0 && a->nb[3] % 4 == 0 &&
                 op->nb[0] % 4 == 0 && op->nb[1] % 4 == 0 && op->nb[2] % 4 == 0 && op->nb[3] % 4 == 0 &&
                 fits_int(op->ne[0] * op->ne[1]) && fits_int(op->ne[2] * op->ne[3]) && gpu_ok() && gen9blas_has(GEN9BLAS_FEAT_CPY);
            break;
        }
        case GGML_OP_SET_ROWS: {   // F32 rows into an F16 tensor (llama.cpp's KV-cache writes), gen9blas_set_rows_f16
            const struct ggml_tensor * a = op->src[0], * ix = op->src[1];
            static const bool on = [] { const char * e = getenv("GEN9_EW_SETROWS"); return e && !strcmp(e, "1"); }();   // opt-in
            ok = on && a->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F16 && gpu_ok() && gen9blas_has(GEN9BLAS_FEAT_SET_ROWS) &&
                 (ix->type == GGML_TYPE_I64 || ix->type == GGML_TYPE_I32) && a->nb[0] == 4 && op->nb[0] == 2 &&
                 a->nb[1] % 4 == 0 && a->nb[2] % 4 == 0 && a->nb[3] % 4 == 0 && op->nb[1] % 2 == 0 && op->nb[2] % 2 == 0 &&
                 op->nb[3] % 2 == 0 && op->ne[0] == a->ne[0] && op->ne[2] == a->ne[2] && op->ne[3] == a->ne[3] &&
                 ix->ne[0] == a->ne[1] && a->ne[2] % ix->ne[1] == 0 && a->ne[3] % ix->ne[2] == 0 &&
                 fits_int(a->ne[0]) && fits_int(a->ne[1]) && fits_int(a->ne[2] * a->ne[3]);
            break;
        }
        case GGML_OP_UNARY:
            // SILU: only through the GEMM epilogue (gen9_try_epi / conv pack); one left alone runs on ggml-cpu inside GEN9 (cpu_node).
            // Taking it keeps the conv + SiLU in the GEN9 split (PP-DocLayoutV3: 31 lone CPU splits per page before)
            ok = (ggml_get_unary_op(op) == GGML_UNARY_OP_GELU || ggml_get_unary_op(op) == GGML_UNARY_OP_GELU_ERF ||
                  ggml_get_unary_op(op) == GGML_UNARY_OP_RELU || (ggml_get_unary_op(op) == GGML_UNARY_OP_SILU && act_epi_on())) &&
                 f32_rows(op->src[0]) && f32_rows(op) &&
                 ggml_are_same_shape(op->src[0], op) && ew_tokens(op) >= ew_min_rows();
            break;
        case GGML_OP_L2_NORM: {   // F32 rows (strided views allowed), gen9blas_l2_norm
            const struct ggml_tensor * x = op->src[0];
            auto rows = [](const struct ggml_tensor * t) {
                return t->type == GGML_TYPE_F32 && t->nb[0] == 4 && t->nb[1] % 4 == 0 && t->nb[2] % 4 == 0 && t->nb[3] % 4 == 0;
            };
            ok = !gdn_off() && rows(x) && rows(op) && ggml_are_same_shape(x, op) && fits_int(x->ne[0]) && fits_int(x->ne[1]) &&
                 fits_int(x->ne[2] * x->ne[3]) && gpu_ok() && gen9blas_has(GEN9BLAS_FEAT_GDN) && ew_tokens(op) >= ew_min_rows();
            break;
        }
        case GGML_OP_ADD: case GGML_OP_MUL: {
            const struct ggml_tensor * a = op->src[0], * b = op->src[1];
            ok = f32_rows(a) && f32_rows(b) && f32_rows(op) && ggml_are_same_shape(a, op) && (b->ne[0] == a->ne[0] || b->ne[0] == 1) &&
                 (ggml_nrows(b) == 1 || ggml_are_same_shape(a, b) ||
                  (b->ne[0] == 1 && b->ne[1] == a->ne[1] && b->ne[2] == a->ne[2] && b->ne[3] == a->ne[3])) && ew_tokens(op) >= ew_min_rows();
            break;
        }
        case GGML_OP_ROPE: {
#ifdef GEN9_GGML_NO_ROPE_TRUNCATE
            break;   // ggml without ggml_rope_get_truncate (whisper.cpp, NeMo-Speech.cpp): ROPE stays on the CPU
                     // (tried on NeMo's Nemotron 3 encoder: GPU ROPE changed the diarization by 10-34 % of frames)
#endif
            const struct ggml_tensor * x = op->src[0], * pos = op->src[1], * ff = op->src[2];
            const int32_t * pp = (const int32_t *) op->op_params;
            const int n_dims = pp[1], mode = pp[2], n_offs = pp[15];
            if (mode == GGML_ROPE_TYPE_VISION) {   // ggml_rope_multi(..., VISION): n_dims = ne0 / 2, all ne0 elements rotated
                int sec[4]; memcpy(sec, pp + 11, sizeof sec);
                ok = vision_ops_on() && x->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && ggml_is_contiguous(op) &&
                     ggml_are_same_shape(x, op) && 2 * n_dims == x->ne[0] && n_offs == 0 && sec[0] >= 0 && sec[1] >= 0 && sec[2] >= 0 &&
                     sec[3] >= 0 && sec[0] + sec[1] + sec[2] + sec[3] > 0 && x->ne[3] == 1 && x->nb[0] == 4 && x->nb[1] % 4 == 0 && x->nb[2] % 4 == 0 &&
                     x->nb[1] >= (size_t) x->ne[0] * 4 && x->nb[2] >= (x->ne[1] - 1) * x->nb[1] + (size_t) x->ne[0] * 4 &&
                     fits_int(x->ne[1]) && fits_int(x->ne[2]) && n_dims % 2 == 0 &&
                     pos && pos->type == GGML_TYPE_I32 && ggml_is_contiguous(pos) && pos->ne[0] == 4 * x->ne[2] &&
                     (!ff || (ff->type == GGML_TYPE_F32 && ggml_is_contiguous(ff) && ff->ne[0] >= n_dims)) &&
                     gpu_ok() && gen9blas_has(GEN9BLAS_FEAT_ROPE_MULTI) && x->ne[2] >= ew_min_rows();
                break;
            }
            ok = x->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && ggml_is_contiguous(op) && ggml_are_same_shape(x, op) &&
                 (mode == GGML_ROPE_TYPE_NORMAL || mode == GGML_ROPE_TYPE_NEOX ||
                  (mode == GGML_ROPE_TYPE_MROPE && mrope_on() && gpu_ok() && gen9blas_has(GEN9BLAS_FEAT_ROPE_MULTI))) && n_dims == x->ne[0] && n_offs == 0 &&
                 x->ne[3] == 1 && x->nb[0] == 4 && x->nb[1] % 4 == 0 && x->nb[2] % 4 == 0 &&
                 x->nb[1] >= (size_t) n_dims * 4 && x->nb[2] >= (x->ne[1] - 1) * x->nb[1] + (size_t) n_dims * 4 &&
                 fits_int(x->ne[1]) && fits_int(x->ne[2]) && n_dims % 2 == 0 &&
                 pos && pos->type == GGML_TYPE_I32 && ggml_is_contiguous(pos) &&
                 pos->ne[0] == (mode == GGML_ROPE_TYPE_MROPE ? 4 : 1) * x->ne[2] &&
                 (!ff || (ff->type == GGML_TYPE_F32 && ggml_is_contiguous(ff) && ff->ne[0] >= n_dims / 2)) &&
                 x->ne[2] >= ew_min_rows();
            break;
        }
        default: break;
    }
    if (ok && !gpu_ok()) ok = false;
    if (!ok) n_ew_declined++;
    static const bool dbg = getenv("GEN9_EW_DEBUG") != nullptr;
    if (dbg) fprintf(stderr, "gen9 ew: %s %s %s [%lld %lld %lld %lld] src0 %s %s contig %d\n", ok ? "take" : "decline", ggml_op_desc(op), op->name,
                     (long long) op->ne[0], (long long) op->ne[1], (long long) op->ne[2], (long long) op->ne[3], op->src[0]->name,
                     ggml_type_name(op->src[0]->type), (int) ggml_is_contiguous(op->src[0]));
    return ok;
}

// what gen9blas_gated_delta_net takes: F32, head size 128, scalar gate, q / k rows contiguous with the same broadcast
static bool gen9_supports_gdn(const struct ggml_tensor * op) {
    n_gdn_asked++;
    const struct ggml_tensor * q = op->src[0], * k = op->src[1], * v = op->src[2], * g = op->src[3], * beta = op->src[4],
                             * st = op->src[5];
    auto rows = [](const struct ggml_tensor * t) {
        return t->type == GGML_TYPE_F32 && t->nb[0] == 4 && t->nb[1] % 4 == 0 && t->nb[2] % 4 == 0 && t->nb[3] % 4 == 0;
    };
    auto f32c = [](const struct ggml_tensor * t) { return t->type == GGML_TYPE_F32 && ggml_is_contiguous(t); };
    const bool ok = !gdn_off() && rows(q) && rows(k) && rows(v) && f32c(g) && f32c(beta) && f32c(st) && f32c(op) &&
                    v->ne[0] == 128 && q->ne[0] == 128 && k->ne[0] == 128 && g->ne[0] == 1 && beta->ne[0] == 1 &&
                    q->ne[1] == k->ne[1] && q->ne[3] == k->ne[3] && q->ne[2] == v->ne[2] && k->ne[2] == v->ne[2] &&
                    v->ne[1] % q->ne[1] == 0 && v->ne[3] % q->ne[3] == 0 && ggml_get_op_params_i32(op, 0) >= 1 &&
                    fits_int(v->ne[1] * v->ne[2] * v->ne[3]) && gpu_ok() && gen9blas_has(GEN9BLAS_FEAT_GDN);
    if (!ok) n_gdn_declined++;
    return ok;
}

static bool gen9_dev_supports_op(ggml_backend_dev_t, const struct ggml_tensor * op) {
    switch (op->op) {
        case GGML_OP_NONE: case GGML_OP_RESHAPE: case GGML_OP_VIEW: case GGML_OP_PERMUTE: case GGML_OP_TRANSPOSE:
            return true;   // no-op nodes: test-backend-ops asks for every tensor of a test graph
        case GGML_OP_MUL_MAT:
            return gen9_supports_mul_mat(op);
        case GGML_OP_FLASH_ATTN_EXT:
            return gen9_supports_fa(op);
        case GGML_OP_GATED_DELTA_NET:
            return gen9_supports_gdn(op);
        case GGML_OP_RMS_NORM: case GGML_OP_ADD: case GGML_OP_MUL: case GGML_OP_ROPE: case GGML_OP_NORM: case GGML_OP_UNARY:
        case GGML_OP_IM2COL: case GGML_OP_SET_ROWS: case GGML_OP_CPY: case GGML_OP_CONT: case GGML_OP_DUP: case GGML_OP_UPSCALE:
        case GGML_OP_L2_NORM: case GGML_OP_CONV_2D_DW: case GGML_OP_CONCAT: case GGML_OP_POOL_1D: case GGML_OP_POOL_2D: case GGML_OP_SET:
            return gen9_supports_ew(op);
        case GGML_OP_GLU: {   // SWIGLU of two MUL_MAT results: computed inside a fused FFN block (gen9_try_ffn)
            n_glu_asked++;
            const struct ggml_tensor * a = op->src[0], * b = op->src[1];
            const bool ok = ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU && b && a->type == GGML_TYPE_F32 && b->type == GGML_TYPE_F32 &&
                            op->type == GGML_TYPE_F32 && ggml_is_contiguous(a) && ggml_is_contiguous(b) && ggml_is_contiguous(op) &&
                            ggml_are_same_shape(a, b) && a->ne[2] == 1 && a->ne[3] == 1 && op->ne[1] >= min_batch() &&
                            a->op == GGML_OP_MUL_MAT && b->op == GGML_OP_MUL_MAT && ffn_weight_type(a->src[0]->type) &&
                            ffn_weight_type(b->src[0]->type) && !ffn_off() && gpu_ok();   // only what gen9_try_ffn can fuse
            if (!ok) n_glu_declined++;
            return ok;
        }
        default:
            return false;
    }
}

static bool gen9_dev_supports_buft(ggml_backend_dev_t, ggml_backend_buffer_type_t buft) { return ggml_backend_buft_is_host(buft); }

static const struct ggml_backend_device_i gen9_device_i = {
    /* .get_name             = */ gen9_dev_get_name,
    /* .get_description      = */ gen9_dev_get_description,
    /* .get_memory           = */ gen9_dev_get_memory,
    /* .get_type             = */ gen9_dev_get_type,
    /* .get_props            = */ gen9_dev_get_props,
    /* .init_backend         = */ gen9_device_init_backend,
    /* .get_buffer_type      = */ gen9_dev_get_buffer_type,
    /* .get_host_buffer_type = */ NULL,
    /* .buffer_from_host_ptr = */ gen9_dev_buffer_from_host_ptr,
    /* .supports_op          = */ gen9_dev_supports_op,
    /* .supports_buft        = */ gen9_dev_supports_buft,
    /* .offload_op           = */ NULL,
    /* .event_new            = */ NULL,
    /* .event_free           = */ NULL,
    /* .event_synchronize    = */ NULL,
};

// ---------------- registry ----------------

static const char * gen9_reg_get_name(ggml_backend_reg_t) { return "GEN9"; }
static size_t gen9_reg_get_device_count(ggml_backend_reg_t) { return 1; }

static ggml_backend_dev_t gen9_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    GGML_ASSERT(index == 0);
    static ggml_backend_device dev = { /* .iface = */ gen9_device_i, /* .reg = */ reg, /* .context = */ nullptr };
    return &dev;
}

static const struct ggml_backend_reg_i gen9_reg_i = {
    /* .get_name         = */ gen9_reg_get_name,
    /* .get_device_count = */ gen9_reg_get_device_count,
    /* .get_device       = */ gen9_reg_get_device,
    /* .get_proc_address = */ NULL,
};

ggml_backend_reg_t ggml_backend_gen9_reg(void) {
    static struct ggml_backend_reg reg = { /* .api_version = */ GGML_BACKEND_API_VERSION, /* .iface = */ gen9_reg_i, /* .context = */ NULL };
    static bool once = [] { if (getenv("GEN9_INFO") || fa_verify_on()) atexit(gen9_report); return true; }();
    (void) once;
    return &reg;
}

GGML_BACKEND_DL_IMPL(ggml_backend_gen9_reg)
