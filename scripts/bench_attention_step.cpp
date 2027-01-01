// Real Qwen4-35B-A3B scale (DKQ=256, n_head=16, n_head_kv=2, q8_0/q4_0, ubatch=512, pool=112 MiB cap=3528)
// pure-GPU prefill attention microbenchmark comparing stock full-KV vs flat-kv-pool using CUDA events.
// One process runs every case for one build at one context and prints one JSON line per case.
// Usage: bench-flat-paths <label> <kv_size> <iters> [trace|-] [cap]
//   decode-warm   one token, every row already in the pool (normal decode)
//   decode-cold   one token, pool emptied before each run (worst decode)
//   prefill-near  512 tokens, only recent rows (no misses)
//   prefill-cold  512 tokens, pool emptied before each run (gather + dequant kernels)
// trace adds the GPU's own time per kernel (CUPTI); it slows the run, so never compare its totals.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "ggml-flat-kv-desc.h"

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef KERNEL_RECORD
#include <cupti.h>
#include <map>
#include <mutex>
static std::mutex g_trace_mutex;
static std::map<std::string, std::vector<double>> g_kernel_us;

static void CUPTIAPI trace_request(uint8_t ** buffer, size_t * size, size_t * max_records) {
    *size = 8u << 20;
    *buffer = static_cast<uint8_t *>(std::aligned_alloc(8, *size));
    *max_records = 0;
}

static void CUPTIAPI trace_done(CUcontext, uint32_t, uint8_t * buffer, size_t, size_t valid) {
    std::lock_guard<std::mutex> lock(g_trace_mutex);
    CUpti_Activity * rec = nullptr;
    while (valid > 0 && cuptiActivityGetNextRecord(buffer, valid, &rec) == CUPTI_SUCCESS) {
        if (rec->kind == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) {
            const auto * k = reinterpret_cast<const KERNEL_RECORD *>(rec);
            g_kernel_us[k->name].push_back(double(k->end - k->start) * 1e-3);
        }
    }
    std::free(buffer);
}
#endif

struct bench_case {
    const char * name;
    bool    decode;
    bool    warm;
    int32_t n_group;
    int32_t mode;
};

static void require(bool ok, const char * msg) {
    if (!ok) {
        throw std::runtime_error(msg);
    }
}

static void set_desc_param(ggml_tensor * t, const ggml_flat_kv_layer_desc * desc) {
    const int64_t addr = static_cast<int64_t>(reinterpret_cast<intptr_t>(desc));
    std::memcpy(&t->op_params[GGML_INTERNAL_OP_PARAMS], &addr, sizeof(addr));
}

static int32_t CAP = 3528; // 112 MiB at 128K and 256K; 7057 = 224 MiB, the automatic size at 512K

static void run_case(ggml_backend_t cuda, const std::string & label, int32_t kv_size, int32_t iters, bool trace,
                     const bench_case & bc) {
    const int32_t n_group  = bc.n_group;
    const int32_t mode_arg = bc.mode; // 0=early-resident, 1=realistic-cold
    const bool    decode   = bc.decode;

    constexpr int32_t HEAD_DIM   = 256;
    constexpr int32_t N_HEAD     = 16;
    constexpr int32_t N_HEAD_KV  = 2;
    constexpr int32_t N_EMBD_GQA = HEAD_DIM * N_HEAD_KV; // 512
    constexpr int32_t GROUP      = 4;
    constexpr int32_t SINK_TOK   = 64;
    constexpr int32_t RING_TOK   = 2048;
    const int32_t UBATCH = decode ? 1 : 512;
    constexpr int32_t STAGE_SIZE = 512;
    constexpr float   KQ_SCALE   = 1.0f / 16.0f;

    const int32_t n_groups  = UBATCH / n_group;
    const int32_t n_res     = n_group * 2048; // matches qwen4exp n_sel_rows(2051 -> pad 256 = 2304 or 2048)
    const int32_t total_gpu = SINK_TOK + RING_TOK + CAP * GROUP + STAGE_SIZE;
    const ggml_type TYPE_K  = GGML_TYPE_Q8_0;
    const ggml_type TYPE_V  = GGML_TYPE_Q4_0;
    const size_t RK = ggml_row_size(TYPE_K, N_EMBD_GQA);
    const size_t RV = ggml_row_size(TYPE_V, N_EMBD_GQA);

    ggml_backend_buffer_type_t gpu_buft  = ggml_backend_cuda_buffer_type(0);
    ggml_backend_buffer_type_t host_buft = ggml_backend_cuda_host_buffer_type();

    ggml_flat_kv_layer_desc desc = {};
    desc.row_bytes_k       = RK;
    desc.row_bytes_v       = RV;
    desc.kv_size           = kv_size;
    desc.group_size        = GROUP;
    desc.sink_tokens       = SINK_TOK;
    desc.local_ring_tokens = RING_TOK;
    desc.cap               = CAP;
    desc.max_groups        = (kv_size + GROUP - 1) / GROUP;
    desc.stage_base        = SINK_TOK + RING_TOK + CAP * GROUP;
    desc.stage_size        = STAGE_SIZE;
    desc.off_lru_ids       = desc.max_groups;
    desc.off_lru_slots     = desc.off_lru_ids + CAP;
    desc.off_ring_cell     = desc.off_lru_slots + CAP;
    desc.off_state         = desc.off_ring_cell + RING_TOK;
    desc.off_miss_cmds     = desc.off_state + GGML_FLAT_KV_ST_COUNT;
    const int64_t meta_len = int64_t(desc.off_miss_cmds) + 2ll * CAP;

    // Allocate persistent full KV + flat pool on GPU, archive on CUDA_Host
    ggml_init_params p_gpu = { 16 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx_gpu = ggml_init(p_gpu);
    ggml_tensor * full_k = ggml_new_tensor_2d(ctx_gpu, TYPE_K, N_EMBD_GQA, kv_size);
    ggml_tensor * full_v = ggml_new_tensor_2d(ctx_gpu, TYPE_V, N_EMBD_GQA, kv_size);
    ggml_tensor * pool_k = ggml_new_tensor_2d(ctx_gpu, TYPE_K, N_EMBD_GQA, total_gpu);
    ggml_tensor * pool_v = ggml_new_tensor_2d(ctx_gpu, TYPE_V, N_EMBD_GQA, total_gpu);
    ggml_tensor * pool_meta = ggml_new_tensor_1d(ctx_gpu, GGML_TYPE_I32, meta_len);
    ggml_backend_buffer_t buf_gpu = ggml_backend_alloc_ctx_tensors_from_buft(ctx_gpu, gpu_buft);
    require(buf_gpu != nullptr, "GPU alloc failed");
    ggml_backend_buffer_clear(buf_gpu, 0);

    ggml_init_params p_host = { 8 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx_host = ggml_init(p_host);
    ggml_tensor * arch_k = ggml_new_tensor_2d(ctx_host, TYPE_K, N_EMBD_GQA, kv_size);
    ggml_tensor * arch_v = ggml_new_tensor_2d(ctx_host, TYPE_V, N_EMBD_GQA, kv_size);
    ggml_backend_buffer_t buf_host = ggml_backend_alloc_ctx_tensors_from_buft(ctx_host, host_buft);
    require(buf_host != nullptr, "Host alloc failed");
    ggml_backend_buffer_clear(buf_host, 0);
    desc.arch_k = static_cast<char *>(arch_k->data);
    desc.arch_v = static_cast<char *>(arch_v->data);

    // Seed archive + full_k/v with deterministic non-zero quantized patterns
    {
        std::vector<uint8_t> rk_buf(size_t(kv_size) * RK);
        std::vector<uint8_t> rv_buf(size_t(kv_size) * RV);
        // Set valid small F16 scales (0x3400 = 0.25) on every 34B q8_0 / 18B q4_0 block
        for (size_t off = 0; off < rk_buf.size(); off += 34) {
            rk_buf[off] = 0x00; rk_buf[off + 1] = 0x34;
            for (int j = 2; j < 34; ++j) rk_buf[off + j] = uint8_t(((off + j) % 15) - 7);
        }
        for (size_t off = 0; off < rv_buf.size(); off += 18) {
            rv_buf[off] = 0x00; rv_buf[off + 1] = 0x34;
            for (int j = 2; j < 18; ++j) rv_buf[off + j] = uint8_t(0x78 + ((off + j) & 3));
        }
        std::memcpy(desc.arch_k, rk_buf.data(), rk_buf.size());
        std::memcpy(desc.arch_v, rv_buf.data(), rv_buf.size());
        ggml_backend_tensor_set(full_k, rk_buf.data(), 0, rk_buf.size());
        ggml_backend_tensor_set(full_v, rv_buf.data(), 0, rv_buf.size());
        // Sync sink & initial ring into pool_k/v
        ggml_backend_tensor_set(pool_k, rk_buf.data(), 0, size_t(SINK_TOK + RING_TOK) * RK);
        ggml_backend_tensor_set(pool_v, rv_buf.data(), 0, size_t(SINK_TOK + RING_TOK) * RV);
    }

    // Build realistic QSA sel_rows & mask for 512 tokens
    const ggml_fp16_t F0   = ggml_fp32_to_fp16(0.0f);
    const ggml_fp16_t FINF = ggml_fp32_to_fp16(-INFINITY);
    std::vector<int32_t>     srows(size_t(n_res) * n_groups, -1);
    std::vector<ggml_fp16_t> mask(size_t(n_res) * n_group * n_groups, FINF);

    const int32_t cur_pos_base = (mode_arg == 0) ? 1024 : (kv_size - 4096);
    std::mt19937 rng(12345 + mode_arg);
    const int32_t max_cold_grp = (cur_pos_base - RING_TOK) / GROUP;

    for (int g = 0; g < n_groups; ++g) {
        std::vector<int32_t> blks;
        // 16 sink blocks (64 tokens)
        for (int b = 0; b < 16; ++b) blks.push_back(b);
        if (mode_arg == 0) {
            // Early prefill: 100% resident (sink + local ring only)
            const int32_t ring_b0 = SINK_TOK / GROUP;
            for (int b = ring_b0; b < ring_b0 + 200; ++b) blks.push_back(b);
        } else {
            // Recent 128 blocks in local ring
            const int32_t r_end = (cur_pos_base + UBATCH) / GROUP;
            for (int b = r_end - 128; b < r_end; ++b) blks.push_back(b);
            // Cold blocks: realistic locality across adjacent groups
            // mode 1: ~650 unique cold blocks per group (80% overlap with neighbors -> ~4000-5000 unique across ubatch)
            // mode 2: ~1000 unique cold blocks per group (50% overlap -> ~8000-10000 unique across ubatch, forces multiple batches)
            const int32_t n_shared = (mode_arg == 1) ? 420 : 250;
            const int32_t n_local  = (mode_arg == 1) ? 230 : 750;
            const int32_t tok0     = g * n_group;
            const int32_t win_base = 32 + (tok0 / 64) * (mode_arg == 1 ? 180 : 520);
            for (int i = 0; i < n_shared; ++i) {
                int32_t b = 32 + ((i * 37) % std::max(1, max_cold_grp - 64));
                blks.push_back(b);
            }
            for (int i = 0; i < n_local; ++i) {
                int32_t b = 32 + ((win_base + i * 13 + (tok0 / 8) * 7) % std::max(1, max_cold_grp - 64));
                blks.push_back(b);
            }
        }
        std::sort(blks.begin(), blks.end());
        blks.erase(std::unique(blks.begin(), blks.end()), blks.end());
        int pos = 0;
        for (int32_t b : blks) {
            for (int r = 0; r < GROUP && pos < n_res; ++r) {
                srows[size_t(g) * n_res + size_t(pos)] = b * GROUP + r;
                for (int qj = 0; qj < n_group; ++qj) {
                    mask[(size_t(g) * n_group + size_t(qj)) * n_res + size_t(pos)] = F0;
                }
                ++pos;
            }
        }
    }

    std::vector<int64_t> cells(UBATCH), sidx(UBATCH), rdst(UBATCH);
    for (int i = 0; i < UBATCH; ++i) {
        int64_t c = cur_pos_base + i;
        cells[i] = c;
        sidx[i]  = desc.stage_base + i;
        rdst[i]  = (c < SINK_TOK) ? c : (SINK_TOK + (c % RING_TOK));
    }

    // Populate ring_cell for [cur_pos_base - RING_TOK + UBATCH .. cur_pos_base + UBATCH)
    std::vector<int32_t> meta_init(size_t(meta_len), 0);
    std::fill_n(meta_init.data(), desc.max_groups, -1);
    std::fill_n(meta_init.data() + desc.off_lru_ids, CAP, -1); // empty slots; only versions that keep an owner per slot read this
    std::fill_n(meta_init.data() + desc.off_ring_cell, RING_TOK, -1);
    const int32_t ring_start = std::max<int32_t>(SINK_TOK, cur_pos_base + UBATCH - RING_TOK);
    for (int32_t c = ring_start; c < cur_pos_base + UBATCH; ++c) {
        meta_init[desc.off_ring_cell + (c % RING_TOK)] = c;
        // Also copy those ring rows into pool_k/v
        const size_t dst_row = size_t(SINK_TOK + (c % RING_TOK));
        ggml_backend_tensor_set(pool_k, desc.arch_k + size_t(c) * RK, dst_row * RK, RK);
        ggml_backend_tensor_set(pool_v, desc.arch_v + size_t(c) * RV, dst_row * RV, RV);
    }

    std::vector<float> q_h(size_t(HEAD_DIM) * N_HEAD * UBATCH, 0.05f);
    std::vector<float> k_h(size_t(HEAD_DIM) * N_HEAD_KV * UBATCH, 0.03f);
    std::vector<float> v_h(size_t(HEAD_DIM) * N_HEAD_KV * UBATCH, 0.02f);

    auto run_graph = [&](bool flat, double & out_ms) -> std::vector<float> {
        ggml_backend_tensor_set(pool_meta, meta_init.data(), 0, meta_init.size() * sizeof(int32_t));
        ggml_init_params gp = { 8 * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(gp);
        ggml_cgraph * gf = ggml_new_graph(ctx);

        ggml_tensor * t_q     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, HEAD_DIM, N_HEAD, UBATCH);
        ggml_tensor * t_k_cur = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, HEAD_DIM, N_HEAD_KV, UBATCH);
        ggml_tensor * t_v_cur = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, HEAD_DIM, N_HEAD_KV, UBATCH);
        ggml_tensor * t_kidx  = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, UBATCH);
        ggml_tensor * t_sidx  = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, UBATCH);
        ggml_tensor * t_rdst  = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, UBATCH);
        ggml_tensor * t_srows = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_res, n_groups);
        ggml_tensor * t_mask  = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_res, n_group, 1, n_groups);

        ggml_tensor * k_cur_2d = ggml_view_2d(ctx, t_k_cur, N_EMBD_GQA, UBATCH, t_k_cur->nb[2], 0);
        ggml_tensor * v_cur_2d = ggml_view_2d(ctx, t_v_cur, N_EMBD_GQA, UBATCH, t_v_cur->nb[2], 0);
        ggml_tensor * q_4d = ggml_view_4d(ctx, t_q, HEAD_DIM, N_HEAD, n_group, n_groups,
                t_q->nb[1], t_q->nb[2], t_q->nb[2] * n_group, 0);
        ggml_tensor * q_fa = ggml_permute(ctx, q_4d, 0, 2, 1, 3);

        ggml_tensor * out = nullptr;
        if (!flat) {
            ggml_build_forward_expand(gf, ggml_set_rows(ctx, full_k, k_cur_2d, t_kidx));
            ggml_build_forward_expand(gf, ggml_set_rows(ctx, full_v, v_cur_2d, t_kidx));
            ggml_tensor * kv_k = ggml_permute(ctx, ggml_view_4d(ctx, full_k, HEAD_DIM, N_HEAD_KV, kv_size, 1,
                    ggml_row_size(TYPE_K, HEAD_DIM), RK, RK * kv_size, 0), 0, 2, 1, 3);
            ggml_tensor * kv_v = ggml_permute(ctx, ggml_view_4d(ctx, full_v, HEAD_DIM, N_HEAD_KV, kv_size, 1,
                    ggml_row_size(TYPE_V, HEAD_DIM), RV, RV * kv_size, 0), 0, 2, 1, 3);
            out = ggml_flash_attn_ext_rows(ctx, q_fa, kv_k, kv_v, t_mask, t_srows, KQ_SCALE, 0.0f, 0.0f);
            ggml_prec_set_acc(out, GGML_PREC_F32);
        } else {
            ggml_tensor * ck = ggml_set_rows(ctx, pool_k, k_cur_2d, t_sidx);
            ggml_tensor * cv = ggml_set_rows(ctx, pool_v, v_cur_2d, t_sidx);
            ggml_tensor * a_args[] = { ck, cv, t_kidx, t_rdst, pool_meta };
            ggml_tensor * dep = ggml_custom_4d(ctx, GGML_TYPE_I32, 1, 1, 1, 1, a_args, 5,
                    nullptr, GGML_N_TASKS_MAX, const_cast<char *>("ggml_internal_flat_kv_archive"));
            set_desc_param(dep, &desc);
            ggml_build_forward_expand(gf, dep);
            ggml_tensor * pk = ggml_permute(ctx, ggml_view_4d(ctx, pool_k, HEAD_DIM, N_HEAD_KV, total_gpu, 1,
                    ggml_row_size(TYPE_K, HEAD_DIM), RK, RK * total_gpu, 0), 0, 2, 1, 3);
            ggml_tensor * pv = ggml_permute(ctx, ggml_view_4d(ctx, pool_v, HEAD_DIM, N_HEAD_KV, total_gpu, 1,
                    ggml_row_size(TYPE_V, HEAD_DIM), RV, RV * total_gpu, 0), 0, 2, 1, 3);
            if (decode) {
                ggml_tensor * map_args[] = { t_srows, pool_k, pool_v, pool_meta, dep };
                ggml_tensor * mapped = ggml_custom_4d(ctx, GGML_TYPE_I32, n_res, n_groups, 1, 1, map_args, 5,
                        nullptr, GGML_N_TASKS_MAX, const_cast<char *>("ggml_internal_flat_kv_pool_map"));
                set_desc_param(mapped, &desc);
                out = ggml_flash_attn_ext_rows(ctx, q_fa, pk, pv, t_mask, mapped, KQ_SCALE, 0.0f, 0.0f);
                ggml_prec_set_acc(out, GGML_PREC_F32);
            } else {
            ggml_tensor * pf_args[] = { q_fa, pk, pv, t_mask, t_srows, pool_meta, dep };
            out = ggml_custom_4d(ctx, GGML_TYPE_F32, pv->ne[0], q_fa->ne[2], q_fa->ne[1], q_fa->ne[3],
                    pf_args, 7, nullptr, GGML_N_TASKS_MAX, const_cast<char *>("ggml_internal_flat_kv_prefill_attn"));
            set_desc_param(out, &desc);
            float zero = 0.0f;
            std::memcpy(&out->op_params[GGML_INTERNAL_OP_PARAMS + 2], &KQ_SCALE, sizeof(float));
            std::memcpy(&out->op_params[GGML_INTERNAL_OP_PARAMS + 3], &zero, sizeof(float));
            std::memcpy(&out->op_params[GGML_INTERNAL_OP_PARAMS + 4], &zero, sizeof(float));
            }
        }
        ggml_build_forward_expand(gf, out);

        ggml_gallocr_t allocr = ggml_gallocr_new(gpu_buft);
        require(ggml_gallocr_alloc_graph(allocr, gf), "gallocr failed");
        ggml_backend_tensor_set(t_q, q_h.data(), 0, q_h.size() * sizeof(float));
        ggml_backend_tensor_set(t_k_cur, k_h.data(), 0, k_h.size() * sizeof(float));
        ggml_backend_tensor_set(t_v_cur, v_h.data(), 0, v_h.size() * sizeof(float));
        ggml_backend_tensor_set(t_kidx, cells.data(), 0, cells.size() * sizeof(int64_t));
        if (flat) {
            ggml_backend_tensor_set(t_sidx, sidx.data(), 0, sidx.size() * sizeof(int64_t));
            ggml_backend_tensor_set(t_rdst, rdst.data(), 0, rdst.size() * sizeof(int64_t));
        }
        ggml_backend_tensor_set(t_srows, srows.data(), 0, srows.size() * sizeof(int32_t));
        ggml_backend_tensor_set(t_mask, mask.data(), 0, mask.size() * sizeof(ggml_fp16_t));

        // Warmup 2 runs
        for (int w = 0; w < 2; ++w) {
            ggml_backend_tensor_set(pool_meta, meta_init.data(), 0, meta_init.size() * sizeof(int32_t));
            ggml_backend_graph_compute(cuda, gf);
        }
        ggml_backend_synchronize(cuda);
#ifdef KERNEL_RECORD
        if (trace) {
            cuptiActivityFlushAll(1);
            std::lock_guard<std::mutex> lock(g_trace_mutex);
            g_kernel_us.clear(); // drop warmup and the stock graph
        }
#endif

        cudaEvent_t ev0, ev1;
        cudaEventCreate(&ev0);
        cudaEventCreate(&ev1);
        float total_ms = 0.0f;
        for (int it = 0; it < iters; ++it) {
            if (flat && !bc.warm) {
                // Reset pool_meta so every iter measures a cold-prefill ubatch with real PCIe misses!
                ggml_backend_tensor_set(pool_meta, meta_init.data(), 0, meta_init.size() * sizeof(int32_t));
            }
            cudaDeviceSynchronize();
            cudaEventRecord(ev0);
            ggml_backend_graph_compute(cuda, gf);
            cudaEventRecord(ev1);
            cudaEventSynchronize(ev1);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, ev0, ev1);
            total_ms += ms;
        }
        out_ms = total_ms / double(iters);
        cudaEventDestroy(ev0);
        cudaEventDestroy(ev1);

        std::vector<float> res(size_t(ggml_nelements(out)));
        ggml_backend_tensor_get(out, res.data(), 0, res.size() * sizeof(float));
        ggml_gallocr_free(allocr);
        ggml_free(ctx);
        return res;
    };

    double stock_ms = 0.0, flat_ms = 0.0;
    auto ref = run_graph(false, stock_ms);
    auto flt = run_graph(true, flat_ms);
    float max_diff = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) {
        max_diff = std::max(max_diff, std::fabs(ref[i] - flt[i]));
    }
    uint64_t hash = 1469598103934665603ull; // FNV-1a over the raw output, to compare builds bit for bit
    bool finite = true;
    for (float v : flt) {
        uint32_t bits;
        std::memcpy(&bits, &v, sizeof(bits));
        hash = (hash ^ bits) * 1099511628211ull;
        finite = finite && std::isfinite(v);
    }
    require(finite, "output is not finite");
    std::printf("{\"label\":\"%s\",\"case\":\"%s\",\"ctx\":%d,\"trace\":%s,\"iters\":%d,\"stock_ms\":%.6f,\"flat_ms\":%.6f,"
                "\"max_abs_diff\":%.3e,\"hash\":\"%016llx\",\"kernels\":{",
                label.c_str(), bc.name, kv_size, trace ? "true" : "false", iters, stock_ms, flat_ms, max_diff,
                (unsigned long long) hash);
#ifdef KERNEL_RECORD
    if (trace) {
        cuptiActivityFlushAll(1);
        std::lock_guard<std::mutex> lock(g_trace_mutex);
        bool first = true;
        for (auto & [name, us] : g_kernel_us) {
            if (name.find("flat_kv") == std::string::npos) continue;
            std::sort(us.begin(), us.end());
            double sum = 0.0;
            for (double u : us) sum += u;
            std::printf("%s\"%s\":{\"calls\":%zu,\"median_us\":%.3f,\"us_per_run\":%.3f}", first ? "" : ",",
                        name.c_str(), us.size(), us[us.size() / 2], sum / iters);
            first = false;
        }
    }
#endif
    std::printf("}}\n");
    std::fflush(stdout);

    ggml_backend_buffer_free(buf_host);
    ggml_free(ctx_host);
    ggml_backend_buffer_free(buf_gpu);
    ggml_free(ctx_gpu);
}

int main(int argc, char ** argv) try {
    require(argc >= 4, "usage: bench-flat-paths <label> <kv_size> <iters> [trace|-] [cap]");
    if (argc > 5) CAP = std::atoi(argv[5]);
    const bool trace = argc > 4 && std::string(argv[4]) == "trace";
#ifdef KERNEL_RECORD
    if (trace) {
        require(cuptiActivityRegisterCallbacks(trace_request, trace_done) == CUPTI_SUCCESS, "CUPTI register failed");
        require(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) == CUPTI_SUCCESS, "CUPTI enable failed");
    }
#else
    require(!trace, "built without CUPTI");
#endif
    ggml_backend_t cuda = ggml_backend_cuda_init(0);
    require(cuda != nullptr, "CUDA init failed");
    static const bench_case cases[] = {
        { "decode-warm",  true,  true,  1, 1 },
        { "decode-cold",  true,  false, 1, 1 },
        { "prefill-near", false, false, 4, 0 },
        { "prefill-cold", false, false, 4, 1 },
    };
    for (const bench_case & bc : cases) {
        run_case(cuda, argv[1], std::atoi(argv[2]), std::max(1, std::atoi(argv[3])), trace, bc);
    }
    ggml_backend_free(cuda);
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr, "BENCH_FAIL: %s\n", e.what());
    return 1;
}
