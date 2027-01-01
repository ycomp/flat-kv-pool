// Does flat-kv-pool's reading path use the right rows? 512 tokens near the end of a 128K history, Qwen4-35B-A3B shapes, real fetches from normal memory.
// 1. "plain": the simple repeating data of the attention timing benchmark. 2. "spread": random rows and questions, many rows count a little. Both against
//    a 64-bit reference on the processor, and with the launches cut into the batch sizes of v1.1.
// 3. "aimed": every question points at exactly one row (all other rows get weight 0), so the answer IS that row and shows which row was read.
//    Many rounds, the pool keeps its state between them, until every selected row of every question group was asked for, in both key heads.
// 4. "late": the spread questions again after all those fetches and evictions, pool not reset. Here every selected row counts. In equal batch sizes flat
//    must equal stock bit for bit, 10 times, with other rows pushed through the pool in between.
// plant 1: one fetched row gets another row's values. plant 2: another row's keys and values. Parts 3 and 4 must both catch it.
// plant 3: as 1, but only after the aimed rounds, so nothing except part 4 can see it.
// How v1.1 and v1.2 were swapped in: in the CUDA library the two patches differ only in ggml/src/ggml-cuda/flat-kv-pool.cu. llama.cpp was built once with the
//    v1.2 patch (shared libraries, CMAKE_CUDA_ARCHITECTURES=75-real for the RTX 2060). Each version's flat-kv-pool.cu was compiled alone with the same
//    options, -DGGML_CUDA_USE_GRAPHS included, and linked as libfkv.so. LD_PRELOAD=libfkv.so puts it in front of the one in libggml-cuda.so.
//    "full build" runs have no preload.
// Usage: row-check <label> <mode 1|2> <plant 0|1|2|3> <folder for dumps> [dump of v1.1 to compare with]
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#ifdef ON_CPU
#include "ggml-cpu.h"
#else
#include "ggml-cuda.h"
#endif
#include "ggml-flat-kv-desc.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

static void require(bool ok, const char * msg) { if (!ok) throw std::runtime_error(msg); }
static uint32_t mix(uint64_t x) { x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull; x = (x ^ (x >> 27)) * 0x94d049bb133111ebull; return uint32_t((x ^ (x >> 31)) >> 9); }
static void set_desc_param(ggml_tensor * t, const ggml_flat_kv_layer_desc * d) { const int64_t a = int64_t(reinterpret_cast<intptr_t>(d)); std::memcpy(&t->op_params[GGML_INTERNAL_OP_PARAMS], &a, sizeof(a)); }

constexpr int HD = 256, NH = 16, NKV = 2, EMB = HD * NKV, GROUP = 4, SINK = 64, RING = 2048, CAP = 3528, NG = 4, STAGE = 512;
#ifdef ON_CPU
constexpr int UB = 32, KV = 32768;
#else
constexpr int UB = 512, KV = 131072;
#endif
constexpr int NGR = UB / NG, NRES = NG * 2048, GPU_ROWS = SINK + RING + CAP * GROUP + STAGE, BASE = KV - 4096;
constexpr float SCALE = 1.0f / 16.0f;
using vecf = std::vector<float>;

int main(int argc, char ** argv) try {
    require(argc >= 5, "usage: row-check <label> <mode> <plant> <folder> [v1 dump]");
    const std::string label = argv[1], dir = argv[4]; const int mode = std::atoi(argv[2]), plant = std::atoi(argv[3]); const std::string other = argc > 5 ? argv[5] : "";
    const auto t0 = std::chrono::steady_clock::now(); auto secs = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
#ifdef ON_CPU
    ggml_backend_t be = ggml_backend_cpu_init(); ggml_backend_cpu_set_n_threads(be, 8); auto gb = ggml_backend_cpu_buffer_type(), hb = gb;
#else
    ggml_backend_t be = ggml_backend_cuda_init(0); require(be, "no card"); auto gb = ggml_backend_cuda_buffer_type(0), hb = ggml_backend_cuda_host_buffer_type();
#endif
    const size_t RK = ggml_row_size(GGML_TYPE_Q8_0, EMB), RV = ggml_row_size(GGML_TYPE_Q4_0, EMB);
    ggml_flat_kv_layer_desc d = {};
    d.row_bytes_k = RK; d.row_bytes_v = RV; d.kv_size = KV; d.group_size = GROUP; d.sink_tokens = SINK; d.local_ring_tokens = RING; d.cap = CAP; d.max_groups = KV / GROUP;
    d.stage_base = SINK + RING + CAP * GROUP; d.stage_size = STAGE; d.off_lru_ids = d.max_groups; d.off_lru_slots = d.off_lru_ids + CAP; d.off_ring_cell = d.off_lru_slots + CAP;
    d.off_state = d.off_ring_cell + RING; d.off_miss_cmds = d.off_state + GGML_FLAT_KV_ST_COUNT;
    const int64_t meta_len = int64_t(d.off_miss_cmds) + 2 * CAP;
    ggml_init_params p0 = { 16 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * cg = ggml_init(p0), * ch = ggml_init(p0);
    ggml_tensor * full_k = ggml_new_tensor_2d(cg, GGML_TYPE_Q8_0, EMB, KV), * full_v = ggml_new_tensor_2d(cg, GGML_TYPE_Q4_0, EMB, KV);
    ggml_tensor * pool_k = ggml_new_tensor_2d(cg, GGML_TYPE_Q8_0, EMB, GPU_ROWS), * pool_v = ggml_new_tensor_2d(cg, GGML_TYPE_Q4_0, EMB, GPU_ROWS), * meta = ggml_new_tensor_1d(cg, GGML_TYPE_I32, meta_len);
    ggml_tensor * ak = ggml_new_tensor_2d(ch, GGML_TYPE_Q8_0, EMB, KV), * av = ggml_new_tensor_2d(ch, GGML_TYPE_Q4_0, EMB, KV);
    require(ggml_backend_alloc_ctx_tensors_from_buft(cg, gb) && ggml_backend_alloc_ctx_tensors_from_buft(ch, hb), "alloc");
    d.arch_k = (char *) ak->data; d.arch_v = (char *) av->data;

    // selections: the same recipe as the attention timing benchmark
    std::vector<std::vector<int32_t>> sel(NGR);
    const int max_cold = (BASE - RING) / GROUP;
    for (int g = 0; g < NGR; ++g) {
        std::vector<int32_t> b; for (int i = 0; i < 16; ++i) b.push_back(i);
        const int e = (BASE + UB) / GROUP; for (int i = e - 128; i < e; ++i) b.push_back(i);
        const int ns = mode == 1 ? 420 : 250, nl = mode == 1 ? 230 : 750, tok = g * NG, win = 32 + (tok / 64) * (mode == 1 ? 180 : 520);
        for (int i = 0; i < ns; ++i) b.push_back(32 + (i * 37) % std::max(1, max_cold - 64));
        for (int i = 0; i < nl; ++i) b.push_back(32 + (win + i * 13 + (tok / 8) * 7) % std::max(1, max_cold - 64));
        std::sort(b.begin(), b.end()); b.erase(std::unique(b.begin(), b.end()), b.end());
        for (int x : b) for (int r = 0; r < GROUP && int(sel[g].size()) < NRES; ++r) sel[g].push_back(x * GROUP + r);
    }
    std::vector<int32_t> meta0(meta_len, 0); std::fill_n(meta0.data(), d.max_groups, -1); std::fill_n(meta0.data() + d.off_ring_cell, RING, -1);
    for (int c = BASE + UB - RING; c < BASE + UB; ++c) meta0[d.off_ring_cell + c % RING] = c;
    auto is_cold = [&](int c) { return c >= SINK && meta0[d.off_ring_cell + c % RING] != c; };
    // the batches v1.1 makes: at most 32 groups, halved until the cold blocks fit, then doubled again
    std::vector<int> v1cut; size_t need_max = 0;
    for (int g = 0, cur = std::min(32, NGR); g < NGR; ) {
        int B = std::min(cur, NGR - g);
        for (;; B = std::max(1, B / 2)) { std::set<int> u; for (int i = g; i < g + B; ++i) for (int c : sel[i]) if (is_cold(c)) u.insert(c / GROUP); if (u.size() <= size_t(CAP)) { need_max = std::max(need_max, u.size()); break; } require(B > 1, "one group over the limit"); }
        v1cut.push_back(B); g += B; cur = std::min(32, B * 2);
    }
    std::map<int, int> hist; for (int b : v1cut) ++hist[b];
    std::printf("[%s mode %d plant %d] rows per question group %zu to %zu; v1.1 batches:", label.c_str(), mode, plant, std::min_element(sel.begin(), sel.end(), [](auto & a, auto & b) { return a.size() < b.size(); })->size(), std::max_element(sel.begin(), sel.end(), [](auto & a, auto & b) { return a.size() < b.size(); })->size());
    for (auto & [b, n] : hist) std::printf(" %dx%d", n, b);
    std::printf("; most cold blocks in one: %zu of %d\n", need_max, CAP);

    // the planted row: a fetched row of group 5, and the row whose content it wrongly gets
    int bad = -1, src = -1; { std::vector<int> c; for (int x : sel[std::min(5, NGR - 1)]) if (is_cold(x)) c.push_back(x); bad = c[c.size() / 3]; src = c[c.size() / 3 + 40]; }
    std::vector<uint8_t> bk(size_t(KV) * RK), bv(size_t(KV) * RV); vecf qh(size_t(HD) * NH * UB), kh(size_t(EMB) * UB), vh(size_t(EMB) * UB);
    vecf TK, TV; // truth: the rows as the card's float16 conversion sees them
    auto seed = [&](bool plain) {
        for (size_t o = 0; o < bk.size(); o += 34) { bk[o] = 0; bk[o + 1] = plain ? 0x34 : 0x24; for (int j = 2; j < 34; ++j) bk[o + j] = plain ? uint8_t(int((o + j) % 15) - 7) : uint8_t(mix(o + j) & 1 ? 64 : -64); }
        for (size_t o = 0; o < bv.size(); o += 18) { bv[o] = 0; bv[o + 1] = 0x34; for (int j = 2; j < 18; ++j) bv[o + j] = plain ? uint8_t(0x78 + ((o + j) & 3)) : uint8_t(mix(o + j + (1ull << 40))); }
        for (size_t i = 0; i < kh.size(); ++i) { kh[i] = plain ? 0.03f : (mix(i + (3ull << 40)) & 1 ? 1.0f : -1.0f); vh[i] = plain ? 0.02f : 0.25f * (int(mix(i + (5ull << 40)) & 15) - 8); }
        std::memcpy(d.arch_k, bk.data(), bk.size()); std::memcpy(d.arch_v, bv.data(), bv.size());
        ggml_backend_tensor_set(full_k, bk.data(), 0, bk.size()); ggml_backend_tensor_set(full_v, bv.data(), 0, bv.size());
        ggml_backend_tensor_memset(pool_k, 0x7b, 0, ggml_nbytes(pool_k)); ggml_backend_tensor_memset(pool_v, 0x7b, 0, ggml_nbytes(pool_v)); // garbage: huge values
        ggml_backend_tensor_set(pool_k, bk.data(), 0, SINK * RK); ggml_backend_tensor_set(pool_v, bv.data(), 0, SINK * RV);
        for (int c = BASE + UB - RING; c < BASE + UB; ++c) { ggml_backend_tensor_set(pool_k, &bk[c * RK], (SINK + c % RING) * RK, RK); ggml_backend_tensor_set(pool_v, &bv[c * RV], (SINK + c % RING) * RV, RV); }
        if (plant == 1 || plant == 2) { std::memcpy(d.arch_v + bad * RV, &bv[src * RV], RV); if (plant == 2) std::memcpy(d.arch_k + bad * RK, &bk[src * RK], RK); }
        ggml_backend_tensor_set(meta, meta0.data(), 0, meta0.size() * 4);
    };
    auto truth = [&] { // after stock wrote the 512 new rows
        std::vector<uint8_t> a(ggml_nbytes(full_k)), b(ggml_nbytes(full_v)); ggml_backend_tensor_get(full_k, a.data(), 0, a.size()); ggml_backend_tensor_get(full_v, b.data(), 0, b.size());
        TK.resize(size_t(KV) * EMB); TV.resize(size_t(KV) * EMB);
        auto r16 = [](float x) { return ggml_fp16_to_fp32(ggml_fp32_to_fp16(x)); };
        for (size_t i = 0, n = TK.size() / 32; i < n; ++i) { const uint8_t * p = &a[i * 34]; ggml_fp16_t h; std::memcpy(&h, p, 2); const float s = ggml_fp16_to_fp32(h); for (int j = 0; j < 32; ++j) TK[i * 32 + j] = r16(s * int8_t(p[2 + j])); }
        for (size_t i = 0, n = TV.size() / 32; i < n; ++i) { const uint8_t * p = &b[i * 18]; ggml_fp16_t h; std::memcpy(&h, p, 2); const float s = ggml_fp16_to_fp32(h); for (int j = 0; j < 16; ++j) { TV[i * 32 + j] = r16(s * (int(p[2 + j] & 15) - 8)); TV[i * 32 + 16 + j] = r16(s * (int(p[2 + j] >> 4) - 8)); } }
    };

    struct G { ggml_context * c; ggml_cgraph * gf; ggml_gallocr_t al; ggml_tensor * q, * k, * v, * kidx, * sidx, * rdst, * rows, * mask; std::vector<ggml_tensor *> outs; };
    auto build = [&](bool flat, const std::vector<int> & cut) {
        G x{}; ggml_init_params gp = { 8 * 1024 * 1024, nullptr, true }; ggml_context * c = x.c = ggml_init(gp); x.gf = ggml_new_graph_custom(c, 4096, false);
        x.q = ggml_new_tensor_3d(c, GGML_TYPE_F32, HD, NH, UB); x.k = ggml_new_tensor_2d(c, GGML_TYPE_F32, EMB, UB); x.v = ggml_new_tensor_2d(c, GGML_TYPE_F32, EMB, UB);
        x.kidx = ggml_new_tensor_1d(c, GGML_TYPE_I64, UB); x.sidx = ggml_new_tensor_1d(c, GGML_TYPE_I64, UB); x.rdst = ggml_new_tensor_1d(c, GGML_TYPE_I64, UB);
        x.rows = ggml_new_tensor_2d(c, GGML_TYPE_I32, NRES, NGR); x.mask = ggml_new_tensor_4d(c, GGML_TYPE_F16, NRES, NG, 1, NGR);
        for (ggml_tensor * t : { x.q, x.k, x.v, x.kidx, x.sidx, x.rdst, x.rows, x.mask }) ggml_set_input(t);
        ggml_tensor * qf = ggml_permute(c, ggml_view_4d(c, x.q, HD, NH, NG, NGR, x.q->nb[1], x.q->nb[2], x.q->nb[2] * NG, 0), 0, 2, 1, 3), * dep = nullptr;
        if (!flat) { ggml_build_forward_expand(x.gf, ggml_set_rows(c, full_k, x.k, x.kidx)); ggml_build_forward_expand(x.gf, ggml_set_rows(c, full_v, x.v, x.kidx)); }
        else {
            ggml_tensor * a[] = { ggml_set_rows(c, pool_k, x.k, x.sidx), ggml_set_rows(c, pool_v, x.v, x.sidx), x.kidx, x.rdst, meta };
            dep = ggml_custom_4d(c, GGML_TYPE_I32, 1, 1, 1, 1, a, 5, nullptr, GGML_N_TASKS_MAX, const_cast<char *>("ggml_internal_flat_kv_archive")); set_desc_param(dep, &d); ggml_build_forward_expand(x.gf, dep);
        }
        ggml_tensor * kk = flat ? pool_k : full_k, * vv = flat ? pool_v : full_v; const int64_t nr = flat ? GPU_ROWS : KV;
        int g = 0;
        for (int B : cut) {
            ggml_tensor * qs = ggml_view_4d(c, qf, qf->ne[0], qf->ne[1], qf->ne[2], B, qf->nb[1], qf->nb[2], qf->nb[3], g * qf->nb[3]);
            ggml_tensor * ms = ggml_view_4d(c, x.mask, NRES, NG, 1, B, x.mask->nb[1], x.mask->nb[2], x.mask->nb[3], g * x.mask->nb[3]), * rs = ggml_view_2d(c, x.rows, NRES, B, x.rows->nb[1], g * x.rows->nb[1]);
            ggml_tensor * pk = ggml_permute(c, ggml_view_4d(c, kk, HD, NKV, nr, 1, RK / NKV, RK, RK * nr, 0), 0, 2, 1, 3), * pv = ggml_permute(c, ggml_view_4d(c, vv, HD, NKV, nr, 1, RV / NKV, RV, RV * nr, 0), 0, 2, 1, 3), * o;
            if (!flat) { o = ggml_flash_attn_ext_rows(c, qs, pk, pv, ms, rs, SCALE, 0.0f, 0.0f); ggml_prec_set_acc(o, GGML_PREC_F32); }
            else {
                ggml_tensor * a[] = { qs, pk, pv, ms, rs, meta, dep }; const float z = 0.0f;
                o = ggml_custom_4d(c, GGML_TYPE_F32, HD, NH, NG, B, a, 7, nullptr, GGML_N_TASKS_MAX, const_cast<char *>("ggml_internal_flat_kv_prefill_attn")); set_desc_param(o, &d);
                std::memcpy(&o->op_params[GGML_INTERNAL_OP_PARAMS + 2], &SCALE, 4); std::memcpy(&o->op_params[GGML_INTERNAL_OP_PARAMS + 3], &z, 4); std::memcpy(&o->op_params[GGML_INTERNAL_OP_PARAMS + 4], &z, 4);
            }
            ggml_set_output(o); ggml_build_forward_expand(x.gf, o); x.outs.push_back(o); g += B;
        }
        require(g == NGR, "cut"); x.al = ggml_gallocr_new(gb); require(ggml_gallocr_alloc_graph(x.al, x.gf), "graph alloc"); return x;
    };
    std::vector<int32_t> rows; std::vector<ggml_fp16_t> mask;
    auto run = [&](G & x, bool flat, int shift) {
        const ggml_fp16_t F0 = ggml_fp32_to_fp16(0.0f), FI = ggml_fp32_to_fp16(-INFINITY);
        rows.assign(size_t(NRES) * NGR, -1); mask.assign(size_t(NRES) * NG * NGR, FI);
        for (int g = 0; g < NGR; ++g) { const auto & s = sel[(g + shift) % NGR]; std::copy(s.begin(), s.end(), &rows[size_t(g) * NRES]); for (int j = 0; j < NG; ++j) std::fill_n(&mask[(size_t(g) * NG + j) * NRES], s.size(), F0); }
        std::vector<int64_t> a(UB), b(UB), c(UB); for (int i = 0; i < UB; ++i) { a[i] = BASE + i; b[i] = d.stage_base + i; c[i] = SINK + (BASE + i) % RING; }
        ggml_backend_tensor_set(x.q, qh.data(), 0, ggml_nbytes(x.q)); ggml_backend_tensor_set(x.k, kh.data(), 0, ggml_nbytes(x.k)); ggml_backend_tensor_set(x.v, vh.data(), 0, ggml_nbytes(x.v));
        ggml_backend_tensor_set(x.kidx, a.data(), 0, ggml_nbytes(x.kidx)); if (flat) { ggml_backend_tensor_set(x.sidx, b.data(), 0, ggml_nbytes(x.sidx)); ggml_backend_tensor_set(x.rdst, c.data(), 0, ggml_nbytes(x.rdst)); }
        ggml_backend_tensor_set(x.rows, rows.data(), 0, ggml_nbytes(x.rows)); ggml_backend_tensor_set(x.mask, mask.data(), 0, ggml_nbytes(x.mask));
        require(ggml_backend_graph_compute(be, x.gf) == GGML_STATUS_SUCCESS, "compute"); ggml_backend_synchronize(be);
        vecf r(size_t(HD) * NH * UB); size_t at = 0; for (ggml_tensor * o : x.outs) { ggml_backend_tensor_get(o, r.data() + at, 0, ggml_nbytes(o)); at += ggml_nelements(o); } require(at == r.size(), "size"); return r;
    };
    auto free_g = [](G & x) { ggml_gallocr_free(x.al); ggml_free(x.c); };
    auto once = [&](bool flat, const std::vector<int> & cut) { G x = build(flat, cut); vecf o = run(x, flat, 0); free_g(x); return o; };   // one graph at a time keeps the card memory low
    auto reference = [&] { // exact attention in 64 bit
        vecf r(size_t(HD) * NH * UB);
        auto work = [&](int part) { for (int g = part; g < NGR; g += 2) { const auto & s = sel[g]; std::vector<double> w(s.size()); double o[HD];
            for (int j = 0; j < NG; ++j) for (int h = 0; h < NH; ++h) {
                const float * q = &qh[(size_t(g * NG + j) * NH + h) * HD]; const int kvh = h / (NH / NKV); double top = -1e300, sum = 0;
                for (size_t i = 0; i < s.size(); ++i) { const float * k = &TK[size_t(s[i]) * EMB + kvh * HD]; double a[8] = {}; for (int t = 0; t < HD; t += 8) for (int u = 0; u < 8; ++u) a[u] += double(q[t + u]) * k[t + u]; w[i] = (a[0] + a[1] + a[2] + a[3] + a[4] + a[5] + a[6] + a[7]) * SCALE; top = std::max(top, w[i]); }
                for (double & x : w) { x = std::exp(x - top); sum += x; } std::fill_n(o, HD, 0.0);
                for (size_t i = 0; i < s.size(); ++i) { const float * v = &TV[size_t(s[i]) * EMB + kvh * HD]; const double p = w[i] / sum; for (int t = 0; t < HD; ++t) o[t] += p * v[t]; }
                for (int t = 0; t < HD; ++t) r[(size_t(g * NG + j) * NH + h) * HD + t] = float(o[t]);
            } } };
        std::thread a(work, 0), b(work, 1); a.join(); b.join(); return r;
    };
    auto worst = [](const vecf & a, const vecf & b, int * at = nullptr) { float m = 0; for (size_t i = 0; i < a.size(); ++i) { const float e = std::fabs(a[i] - b[i]); if (!(e <= m)) { m = e; if (at) *at = int(i / (HD * NH)); if (e != e) return e; } } return m; };
    auto med = [](const vecf & a, const vecf & b) { std::vector<float> q(UB, 0); for (size_t i = 0; i < a.size(); ++i) q[i / (HD * NH)] = std::max(q[i / (HD * NH)], std::fabs(a[i] - b[i])); std::nth_element(q.begin(), q.begin() + UB / 2, q.end()); return q[UB / 2]; };
    const std::vector<int> whole = { NGR };
    auto spread_questions = [&](uint64_t n) { for (size_t i = 0; i < qh.size(); ++i) qh[i] = float(int(mix(i + ((7ull + n) << 40)) % 257) - 128) / 32.0f; };
    int fails = 0; float fresh = 0;

    for (int data = 0; data < 2; ++data) {
        const char * name = data == 0 ? "plain" : "spread";
        seed(data == 0);
        if (data == 0) std::fill(qh.begin(), qh.end(), 0.05f); else spread_questions(0);
        const vecf st = once(false, whole); truth(); const vecf st1 = once(false, v1cut), ref = reference();
        const vecf fl = once(true, whole); ggml_backend_tensor_set(meta, meta0.data(), 0, meta0.size() * 4); const vecf fl1 = once(true, v1cut);
        fresh = std::max(fresh, worst(fl1, st1));
        int q1 = 0, q2 = 0; float big = 0; for (float x : ref) big = std::max(big, std::fabs(x));
        const float es = worst(st, ref, &q1), ef = worst(fl, ref, &q2);
        std::printf("%-6s largest value %.3f | error against 64 bit: stock %.2e (question %d, median question %.2e), flat %.2e (question %d, median question %.2e), flat in v1.1's batches %.2e\n", name, big, es, q1, med(st, ref), ef, q2, med(fl, ref), worst(fl1, ref));
        std::printf("%-6s flat against stock %.2e | both in v1.1's batches %.2e | stock against itself in v1.1's batches %.2e\n", name, worst(fl, st), worst(fl1, st1), worst(st, st1));
        const std::string f = "-m" + std::to_string(mode) + "-" + name + ".bin";
        if (FILE * o = std::fopen((dir + "/" + label + f).c_str(), "wb")) { std::fwrite(fl.data(), 4, fl.size(), o); std::fclose(o); }
        if (FILE * o = other.empty() ? nullptr : std::fopen((dir + "/" + other + f).c_str(), "rb")) { vecf y(fl.size()); require(std::fread(y.data(), 4, y.size(), o) == y.size(), "dump"); std::fclose(o);
            std::printf("%-6s against the output of %s: as it is %.2e, in v1.1's batches %.2e; error of %s against 64 bit %.2e\n", name, other.c_str(), worst(fl, y), worst(fl1, y), other.c_str(), worst(y, ref)); }
        std::fflush(stdout);
    }

    // aimed: K rows are random signs, a question is 8 times the signs of its row: that row scores 128, any other row about 8 at random
    ggml_backend_tensor_memset(pool_k, 0x7b, size_t(SINK + RING) * RK, size_t(CAP * GROUP) * RK); ggml_backend_tensor_memset(pool_v, 0x7b, size_t(SINK + RING) * RV, size_t(CAP * GROUP) * RV);
    ggml_backend_tensor_set(meta, meta0.data(), 0, meta0.size() * 4);
    size_t longest = 0; for (auto & s : sel) longest = std::max(longest, s.size());
    const int per = NG * NH / NKV; int rounds = int((longest + per - 1) / per);
#ifdef ON_CPU
    if (argc > 6) rounds = std::min(rounds, std::atoi(argv[6]));
#endif
    G fg = build(true, whole), sg = build(false, whole); std::vector<int> want(size_t(UB) * NH);
    std::set<std::pair<int, int>> seen[NKV]; long asked = 0, cold = 0, wrong = 0, wrong_stock = 0, hit_bad = 0, wrong_elsewhere = 0, named = 0; float worst_ok = 0, worst_all = 0; int shown = 0;
    for (int t = 0; t < rounds; ++t) {
        const int shift = (t * 37) % NGR;
        for (int g = 0; g < NGR; ++g) { const int si = (g + shift) % NGR; const auto & s = sel[si];
            for (int j = 0; j < NG; ++j) for (int h = 0; h < NH; ++h) { const int kvh = h / (NH / NKV); const int r = s[(size_t(t) * per + size_t(j) * (NH / NKV) + h % (NH / NKV)) % s.size()];
                want[(g * NG + j) * NH + h] = r; seen[kvh].insert({ si, r }); float * q = &qh[(size_t(g * NG + j) * NH + h) * HD]; const float * k = &TK[size_t(r) * EMB + kvh * HD]; for (int x = 0; x < HD; ++x) q[x] = k[x] > 0 ? 8.0f : -8.0f; } }
        for (int arm = 0; arm < 2; ++arm) {
            if (arm == 1 && t % 10) continue;
            const vecf o = run(arm ? sg : fg, arm == 0, shift);
            for (int i = 0; i < UB * NH; ++i) { const int kvh = i % NH / (NH / NKV); const float * y = &o[size_t(i) * HD], * v = &TV[size_t(want[i]) * EMB + kvh * HD]; float e = 0; for (int x = 0; x < HD; ++x) { const float z = std::fabs(y[x] - v[x]); if (!(z <= e)) e = z; }
                if (arm) { wrong_stock += !(e < 0.01f); continue; }
                ++asked; cold += is_cold(want[i]); hit_bad += want[i] == bad; if (!(e <= worst_all)) worst_all = e;
                if (e < 0.01f) { worst_ok = std::max(worst_ok, e); continue; }
                ++wrong; wrong_elsewhere += want[i] != bad;
                if (shown < 6 || want[i] == bad) { int best = -1; float bd = 1e30f; for (int r = 0; r < KV; ++r) { const float * w = &TV[size_t(r) * EMB + kvh * HD]; float m = 0; for (int x = 0; x < HD && m < bd; ++x) m = std::max(m, std::fabs(y[x] - w[x])); if (m < bd) { bd = m; best = r; } }
                    named += bd < 0.01f && best == src; if (shown++ < 6) std::printf("WRONG round %d question %d head %d: wanted row %d, error %.2f, nearest row %d (off by %.2f)\n", t, i / NH, i % NH, want[i], e, best, bd); } }
        }
    }
    std::vector<int32_t> m1(meta_len); ggml_backend_tensor_get(meta, m1.data(), 0, m1.size() * 4); const int32_t * s = m1.data() + d.off_state;
    const int fetched = s[GGML_FLAT_KV_ST_TOTAL_MISSES_LO], evicted = s[GGML_FLAT_KV_ST_TOTAL_EVICTS_LO];
    // late: the pool stays as the aimed rounds left it
    if (plant == 3) std::memcpy(d.arch_v + bad * RV, &bv[src * RV], RV);
    free_g(sg); G fe = build(true, v1cut), sb = build(false, v1cut); float late = 0; int late_bad = 0; constexpr int LATE = 10;
    for (int t = 0; t < LATE; ++t) {
        spread_questions(100 + t);
        const float e = worst(run(fe, true, 0), run(sb, false, 0)); if (!(e <= late)) late = e; late_bad += e != 0.0f;
        run(fg, true, (t * 29 + 11) % NGR);   // other selections in another order, so the next check finds another pool
    }
    ggml_backend_tensor_get(meta, m1.data(), 0, m1.size() * 4);
    size_t all = 0; for (auto & s : sel) all += s.size();
    std::printf("aimed  %d rounds, %ld answers checked (%ld of fetched rows), %zu and %zu of %zu row and group pairs covered, %d fetches, %d evictions\n", rounds, asked, cold, seen[0].size(), seen[1].size(), all, fetched, evicted);
    std::printf("aimed  wrong rows: flat %ld, stock %ld | largest error of a right answer %.2e, of any %.2e\n", wrong, wrong_stock, worst_ok, worst_all);
    std::printf("late   spread questions after the aimed rounds, pool not reset, in v1.1's batch sizes: %d of %d checks differ from stock, largest difference %.2e (%d more fetches, %d more evictions)\n", late_bad, LATE, late, s[GGML_FLAT_KV_ST_TOTAL_MISSES_LO] - fetched, s[GGML_FLAT_KV_ST_TOTAL_EVICTS_LO] - evicted);
    if (!plant) { fails += wrong != 0 || wrong_stock != 0 || late_bad != 0 || fresh != 0.0f; std::printf("%s %s mode %d: %s (%.0f s)\n", fails ? "FAIL" : "PASS", label.c_str(), mode, !fails ? "every selected row was the right one" : wrong || wrong_stock ? "WRONG ROWS" : "flat and stock differ in equal batches", secs()); }
    else if (plant == 3) { fails += wrong != 0 || late_bad == 0; std::printf("%s %s mode %d: row %d got the content of row %d after the aimed rounds, seen in %d of %d late checks (%.0f s)\n", fails ? "MISSED" : "CAUGHT", label.c_str(), mode, bad, src, late_bad, LATE, secs()); }
    else {
        const bool caught = hit_bad > 0 && wrong == hit_bad + wrong_elsewhere && wrong - wrong_elsewhere == hit_bad && (plant == 2 || (wrong_elsewhere == 0 && named == hit_bad)) && wrong_stock == 0 && late_bad == LATE; fails += !caught;
        std::printf("%s %s mode %d: planted row %d with the content of row %d, asked %ld times, caught %ld times, named right %ld times, wrong elsewhere %ld (%.0f s)\n", caught ? "CAUGHT" : "MISSED", label.c_str(), mode, bad, src, hit_bad, wrong - wrong_elsewhere, named, wrong_elsewhere, secs());
    }
    std::fflush(stdout); std::_Exit(fails ? 1 : 0);
} catch (const std::exception & e) { std::fprintf(stderr, "ERROR %s\n", e.what()); std::_Exit(2); }
