#include "kv-cache.cuh"
#include "fattn.cuh"
#include "set-rows.cuh"

#include <atomic>
#include <cinttypes>
#include <map>
#include <mutex>
#include <utility>

// The table is set associative: block b can only be in one of the KV_WAYS slots of set b % n_sets.
// A row whose set is full of blocks that this call needs is copied alone to the spill cell of its list position.

#define KV_BLOCK 4        // cells of one slot
#define KV_WAYS  8
#define KV_SPILL 8192     // longest row list

// A captured CUDA graph does not run the host code of a node again, so all state that changes per call is on the device.
typedef unsigned long long kv_entry; // high: call that used the slot last, low: block + 1, 0 if empty

enum { KV_FRESH, KV_CALL, KV_FETCHED, KV_SPILLED, KV_COUNTS };

struct kv_table {
    kv_entry * entry;   // [n_sets*KV_WAYS]
    int32_t  * rows;    // [KV_SPILL] row list in cache cells
    int32_t  * fresh;   // [KV_SPILL] slots to fill
    uint32_t * counts;  // [KV_COUNTS]
    int32_t    n_sets;
    int32_t    n_cells; // cells of the host K/V
};

static constexpr __host__ __device__ kv_entry kv_pack(uint32_t call, uint32_t block) {
    return ((kv_entry) call << 32) | block;
}

static __device__ __forceinline__ int32_t kv_cell(const int32_t * rows, int i, int32_t n_cells) {
    const int32_t cell = rows[i];
    return cell < 0 || cell >= n_cells ? 0 : cell;
}

static __global__ void kv_cache_begin(const kv_table t) {
    t.counts[KV_FRESH] = 0;
    t.counts[KV_CALL]++;
}

static __global__ void kv_cache_reset(kv_entry * entry, int n) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) {
        entry[i] = 0;
    }
}

// marks every cached block of the list, so the claim pass cannot replace one of them
static __global__ void kv_cache_lookup(const kv_table t, const int32_t * rows, int n) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    const int32_t  cell  = kv_cell(rows, i, t.n_cells);
    const uint32_t block = cell / KV_BLOCK;
    const int      first = (block % t.n_sets) * KV_WAYS;

    for (int slot = first; slot < first + KV_WAYS; ++slot) {
        if ((uint32_t) t.entry[slot] == block + 1) {
            atomicExch(&t.entry[slot], kv_pack(t.counts[KV_CALL], block + 1));
            t.rows[i] = slot*KV_BLOCK + cell % KV_BLOCK;
            return;
        }
    }
    t.rows[i] = -1;
}

// Gives each missing block the least recently used slot of its set.
// All threads of one block pick the same slot, so the compare-and-swap lets one of them claim it.
static __global__ void kv_cache_claim(const kv_table t, const int32_t * rows, int n) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n || t.rows[i] >= 0) {
        return;
    }
    const int32_t  cell  = kv_cell(rows, i, t.n_cells);
    const uint32_t block = cell / KV_BLOCK;
    const int      first = (block % t.n_sets) * KV_WAYS;
    const uint32_t call  = t.counts[KV_CALL];

    while (true) {
        int      victim = -1;
        kv_entry old    = 0;
        for (int slot = first; slot < first + KV_WAYS; ++slot) {
            const kv_entry cur = ((volatile kv_entry *) t.entry)[slot];
            if ((uint32_t) cur == block + 1) {
                atomicExch(&t.entry[slot], kv_pack(call, block + 1));
                t.rows[i] = slot*KV_BLOCK + cell % KV_BLOCK;
                return;
            }
            if ((uint32_t) (cur >> 32) != call && (victim < 0 || (cur >> 32) < (old >> 32))) {
                victim = slot;
                old    = cur;
            }
        }
        if (victim < 0) {
            t.rows[i] = t.n_sets*KV_WAYS*KV_BLOCK + i;
            atomicAdd(&t.counts[KV_SPILLED], 1);
            return;
        }
        if (atomicCAS(&t.entry[victim], old, kv_pack(call, block + 1)) == old) {
            t.fresh[atomicAdd(&t.counts[KV_FRESH], 1)] = victim;
            atomicAdd(&t.counts[KV_FETCHED], 1);
            t.rows[i] = victim*KV_BLOCK + cell % KV_BLOCK;
            return;
        }
    }
}

static __global__ void kv_cache_fill(const kv_table t, const uint4 * __restrict__ src, uint4 * __restrict__ dst, int n_words) {
    const int64_t per    = (int64_t) KV_BLOCK*n_words;
    const int64_t total  = (int64_t) t.counts[KV_FRESH]*per;
    const int64_t stride = (int64_t) gridDim.x*blockDim.x;

    for (int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x; i < total; i += stride) {
        const int     slot = t.fresh[i / per];
        const int64_t word = i % per;
        const int64_t cell = (int64_t) ((uint32_t) t.entry[slot] - 1)*KV_BLOCK + word / n_words;
        if (cell < t.n_cells) {
            dst[(int64_t) slot*per + word] = src[cell*n_words + word % n_words];
        }
    }
}

static __global__ void kv_cache_spill(const kv_table t, const int32_t * rows, int n, const uint4 * __restrict__ src, uint4 * __restrict__ dst, int n_words) {
    const int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= (int64_t) n*n_words) {
        return;
    }
    const int row = i / n_words;
    if (t.rows[row] >= t.n_sets*KV_WAYS*KV_BLOCK) {
        dst[(int64_t) t.rows[row]*n_words + i % n_words] = src[(int64_t) kv_cell(rows, row, t.n_cells)*n_words + i % n_words];
    }
}

static __device__ __forceinline__ void kv_cache_drop(const kv_table & t, int64_t block) {
    const int first = (block % t.n_sets) * KV_WAYS;
    for (int slot = first; slot < first + KV_WAYS; ++slot) {
        if ((uint32_t) t.entry[slot] == (uint32_t) block + 1) {
            t.entry[slot] = 0;
        }
    }
}

static __global__ void kv_cache_drop_range(const kv_table t, int64_t first, int64_t last) {
    const int64_t block = first + (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (block <= last) {
        kv_cache_drop(t, block);
    }
}

template <typename T>
static __global__ void kv_cache_drop_ids(const kv_table t, const T * __restrict__ ids, int n, int64_t offset) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n && ids[i] >= 0) {
        kv_cache_drop(t, (offset + ids[i]) / KV_BLOCK);
    }
}

struct kv_layer {
    kv_table   t;
    char     * k;      // cache of K
    char     * v;      // cache of V
    const char * host_k;
    const char * host_v;
    size_t     row_k;
    size_t     row_v;
    int64_t    cells;  // cells of k and v, slots and spill
    uint64_t   generation;
};

static std::atomic<uint64_t> kv_generation{1};
static std::mutex kv_mutex;
static std::map<std::pair<const ggml_backend_cuda_context *, const void *>, kv_layer> kv_layers;
static std::atomic<int> kv_n_layers{0};

static size_t kv_cache_budget() {
    static const size_t budget = [] {
        const char * env = getenv("GGML_CUDA_KV_CACHE_MIB");
        return env ? (size_t) atoll(env) * 1024 * 1024 : 0;
    }();
    return budget;
}

static void kv_cache_clear(ggml_backend_cuda_context & ctx, kv_layer & layer) {
    const int n = layer.t.n_sets*KV_WAYS;
    kv_cache_reset<<<(n + 255)/256, 256, 0, ctx.stream()>>>(layer.t.entry, n);
}

static int64_t kv_cache_host_cells(const ggml_tensor * t) {
    const ggml_tensor * base = t->view_src ? t->view_src : t;
    return ((const char *) base->data + ggml_nbytes(base) - (const char *) t->data) / (int64_t) t->nb[1];
}

// made: set if the call adds a cache
static kv_layer * kv_cache_layer(ggml_backend_cuda_context & ctx, const ggml_tensor * k, const ggml_tensor * v, bool * made) {
    std::lock_guard<std::mutex> lock(kv_mutex);

    const auto key = std::make_pair((const ggml_backend_cuda_context *) &ctx, (const void *) k->data);
    auto it = kv_layers.find(key);
    if (it != kv_layers.end()) {
        kv_layer & layer = it->second;
        if (layer.host_v == v->data && layer.row_k == k->nb[1] && layer.row_v == v->nb[1]) {
            return layer.k ? &layer : nullptr;
        }
        return nullptr;
    }

    kv_layer layer = {};
    layer.host_k = (const char *) k->data;
    layer.host_v = (const char *) v->data;
    layer.row_k  = k->nb[1];
    layer.row_v  = v->nb[1];

    const int64_t fit = (int64_t) (kv_cache_budget() / (layer.row_k + layer.row_v)) - KV_SPILL;
    const int32_t n_sets = fit > 0 ? (int32_t) (fit / (KV_WAYS*KV_BLOCK)) : 0;
    const int64_t n_cells = std::min(kv_cache_host_cells(k), kv_cache_host_cells(v));

    if (n_sets > 0) {
        layer.t.n_sets  = n_sets;
        layer.t.n_cells = (int32_t) std::min<int64_t>(n_cells, INT32_MAX);
        // the attention kernels need a multiple of 256 cells
        layer.cells = GGML_PAD((int64_t) n_sets*KV_WAYS*KV_BLOCK + KV_SPILL, 256);

        ggml_cuda_set_device(ctx.device);
        char * k_dev = nullptr;
        char * v_dev = nullptr;
        char * tables = nullptr;
        const size_t size_entry = (size_t) n_sets*KV_WAYS*sizeof(kv_entry);
        const size_t size_list  = KV_SPILL*sizeof(int32_t);
        if (cudaMalloc((void **) &k_dev, layer.cells*layer.row_k) == cudaSuccess &&
            cudaMalloc((void **) &v_dev, layer.cells*layer.row_v) == cudaSuccess &&
            cudaMalloc((void **) &tables, size_entry + 2*size_list + KV_COUNTS*sizeof(uint32_t)) == cudaSuccess) {
            layer.k        = k_dev;
            layer.v        = v_dev;
            layer.t.entry  = (kv_entry *) tables;
            layer.t.rows   = (int32_t *) (tables + size_entry);
            layer.t.fresh  = (int32_t *) (tables + size_entry + size_list);
            layer.t.counts = (uint32_t *) (tables + size_entry + 2*size_list);
            CUDA_CHECK(cudaMemsetAsync(tables, 0, size_entry + 2*size_list + KV_COUNTS*sizeof(uint32_t), cudaStreamPerThread));
            CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
            layer.generation = kv_generation.load();
        } else {
            cudaGetLastError();
            cudaFree(k_dev);
            cudaFree(v_dev);
            GGML_LOG_WARN("%s: no device memory for a K/V cache\n", __func__);
        }
    }

    // a layer without memory is kept, so the allocation is not tried again
    kv_layer & stored = kv_layers[key] = layer;
    kv_n_layers++;
    if (made && stored.k) {
        *made = true;
    }
    return stored.k ? &stored : nullptr;
}

static bool kv_cache_eligible(const ggml_tensor * t) {
    return ggml_cuda_tensor_is_mapped(t) && t->ne[3] == 1 && t->nb[1] == (size_t) t->ne[2]*t->nb[2] &&
        t->nb[1] % 16 == 0 && (uintptr_t) t->data % 16 == 0;
}

// GGML_CUDA_KV_CACHE_STATS: log the counts of a layer, this waits for the stream
static void kv_cache_log(ggml_backend_cuda_context & ctx, const kv_layer & layer) {
    static const bool enabled = getenv("GGML_CUDA_KV_CACHE_STATS") != nullptr;
    if (!enabled) {
        return;
    }
    uint32_t counts[KV_COUNTS] = {};
    CUDA_CHECK(cudaMemcpyAsync(counts, layer.t.counts, sizeof(counts), cudaMemcpyDefault, ctx.stream()));
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
    GGML_LOG_WARN("%s: %d slots of %d cells, %u calls, %u blocks fetched, %u rows spilled\n",
            __func__, layer.t.n_sets*KV_WAYS, KV_BLOCK, counts[KV_CALL], counts[KV_FETCHED], counts[KV_SPILLED]);
}

// the K, V and row list of an attention that can use the cache
static bool kv_cache_applies(const ggml_tensor * node) {
    if (node->op != GGML_OP_FLASH_ATTN_EXT || ggml_is_empty(node)) {
        return false;
    }
    const ggml_tensor * k = node->src[1];
    const ggml_tensor * v = node->src[2];
    const ggml_tensor * kv_rows = node->src[5];
    return kv_rows != nullptr && k != v && kv_cache_eligible(k) && kv_cache_eligible(v) && ggml_is_contiguous(kv_rows) &&
        ggml_nelements(kv_rows) <= KV_SPILL;
}

bool ggml_cuda_kv_cache_prepare(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph) {
    if (kv_cache_budget() == 0) {
        return false;
    }
    ggml_cuda_set_device(ctx.device);

    bool made = false;
    for (int i = 0; i < cgraph->n_nodes; i++) {
        const ggml_tensor * node = cgraph->nodes[i];
        if (kv_cache_applies(node)) {
            kv_cache_layer(ctx, node->src[1], node->src[2], &made);
        }
    }
    static uint64_t n_graphs = 0;
    const bool log = ++n_graphs % 500 == 0;

    std::lock_guard<std::mutex> lock(kv_mutex);
    const uint64_t generation = kv_generation.load();
    for (auto & [key, layer] : kv_layers) {
        if (key.first != &ctx || layer.k == nullptr) {
            continue;
        }
        if (layer.generation != generation) {
            kv_cache_clear(ctx, layer);
            layer.generation = generation;
        }
        if (log) {
            kv_cache_log(ctx, layer);
        }
    }
    return made;
}

bool ggml_cuda_kv_cache_attend(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (kv_cache_budget() == 0 || !kv_cache_applies(dst)) {
        return false;
    }
    ggml_tensor * k = dst->src[1];
    ggml_tensor * v = dst->src[2];
    ggml_tensor * kv_rows = dst->src[5];
    const int n = (int) ggml_nelements(kv_rows);

    ggml_cuda_set_device(ctx.device);
    kv_layer * layer = kv_cache_layer(ctx, k, v, nullptr);
    if (layer == nullptr) {
        return false;
    }

    cudaStream_t stream = ctx.stream();
    const kv_table t = layer->t;
    const int32_t * rows = (const int32_t *) kv_rows->data;
    const int n_blocks = (n + 255)/256;

    kv_cache_begin <<<1, 1, 0, stream>>>(t);
    kv_cache_lookup<<<n_blocks, 256, 0, stream>>>(t, rows, n);
    kv_cache_claim <<<n_blocks, 256, 0, stream>>>(t, rows, n);

    const char * hosts[2]  = { layer->host_k, layer->host_v };
    char       * caches[2] = { layer->k,      layer->v      };
    const size_t sizes[2]  = { layer->row_k,  layer->row_v  };
    for (int i = 0; i < 2; ++i) {
        const int n_words = (int) (sizes[i] / sizeof(uint4));
        kv_cache_fill <<<256, 256, 0, stream>>>(t, (const uint4 *) hosts[i], (uint4 *) caches[i], n_words);
        const int64_t total = (int64_t) n*n_words;
        kv_cache_spill<<<(total + 255)/256, 256, 0, stream>>>(t, rows, n, (const uint4 *) hosts[i], (uint4 *) caches[i], n_words);
    }

    // the tensors keep their identity, as in the staged path
    void * k_data = k->data;
    void * v_data = v->data;
    void * rows_data = kv_rows->data;
    const int64_t k_ne1 = k->ne[1];
    const int64_t v_ne1 = v->ne[1];

    k->data = layer->k;
    v->data = layer->v;
    k->ne[1] = layer->cells;
    v->ne[1] = layer->cells;
    kv_rows->data = t.rows;

    ggml_cuda_flash_attn_ext(ctx, dst);

    k->data = k_data;
    v->data = v_data;
    k->ne[1] = k_ne1;
    v->ne[1] = v_ne1;
    kv_rows->data = rows_data;

    return true;
}

void ggml_cuda_kv_cache_written(ggml_backend_cuda_context & ctx, const ggml_tensor * node) {
    if (kv_n_layers.load() == 0 || ggml_is_empty(node)) {
        return;
    }
    const char * first = (const char *) node->data;
    const char * end   = first + ggml_nbytes(node);

    std::lock_guard<std::mutex> lock(kv_mutex);
    for (auto & [key, layer] : kv_layers) {
        if (key.first != &ctx || layer.k == nullptr) {
            continue;
        }
        const char * hosts[2] = { layer.host_k, layer.host_v };
        const size_t sizes[2] = { layer.row_k,  layer.row_v  };
        for (int i = 0; i < 2; ++i) {
            const char * host_end = hosts[i] + (size_t) layer.t.n_cells*sizes[i];
            if (end <= hosts[i] || first >= host_end) {
                continue;
            }
            const ggml_tensor * ids = node->op == GGML_OP_SET_ROWS ? node->src[1] : nullptr;
            if (ids && node->nb[1] == sizes[i] && node->ne[2] == 1 && node->ne[3] == 1 && ggml_is_contiguous(ids) &&
                    (first - hosts[i]) % (int64_t) sizes[i] == 0) {
                const int64_t offset = (first - hosts[i]) / (int64_t) sizes[i];
                const int n = (int) ggml_nelements(ids);
                if (ids->type == GGML_TYPE_I64) {
                    kv_cache_drop_ids<int64_t><<<(n + 255)/256, 256, 0, ctx.stream()>>>(layer.t, (const int64_t *) ids->data, n, offset);
                } else {
                    kv_cache_drop_ids<int32_t><<<(n + 255)/256, 256, 0, ctx.stream()>>>(layer.t, (const int32_t *) ids->data, n, offset);
                }
            } else if (node->op != GGML_OP_SET_ROWS && ggml_is_contiguous(node)) {
                const int64_t b0 = std::max<int64_t>(0, (first - hosts[i]) / (int64_t) sizes[i]) / KV_BLOCK;
                const int64_t b1 = std::min<int64_t>(layer.t.n_cells - 1, (end - 1 - hosts[i]) / (int64_t) sizes[i]) / KV_BLOCK;
                kv_cache_drop_range<<<(int) ((b1 - b0)/256 + 1), 256, 0, ctx.stream()>>>(layer.t, b0, b1);
            } else {
                kv_cache_clear(ctx, layer);
            }
        }
    }
}

void ggml_cuda_kv_cache_dirty() {
    kv_generation++;
}

void ggml_cuda_kv_cache_free(ggml_backend_cuda_context & ctx) {
    std::lock_guard<std::mutex> lock(kv_mutex);
    for (auto it = kv_layers.begin(); it != kv_layers.end();) {
        kv_layer & layer = it->second;
        if (it->first.first != &ctx) {
            ++it;
            continue;
        }
        if (layer.k) {
            ggml_cuda_set_device(ctx.device);
            kv_cache_log(ctx, layer);
            CUDA_CHECK(cudaFree(layer.k));
            CUDA_CHECK(cudaFree(layer.v));
            CUDA_CHECK(cudaFree(layer.t.entry));
        }
        it = kv_layers.erase(it);
        kv_n_layers--;
    }
}
