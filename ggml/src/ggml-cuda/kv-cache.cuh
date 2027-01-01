#pragma once

#include "common-context.cuh"

// Device cache of the K/V cells that live in mapped host memory, for attention that reads them through kv_rows.
// Off unless GGML_CUDA_KV_CACHE_MIB gives the size of the cache of one K/V pair.

// call before a graph is evaluated or captured: makes the caches and empties the stale ones
// returns true if it made a cache, then graphs captured earlier do not drop what they write
bool ggml_cuda_kv_cache_prepare(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph);

// runs the attention on cached copies, returns false if the caller must run it
bool ggml_cuda_kv_cache_attend(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// call for every graph node that runs, drops the cells that the node writes
void ggml_cuda_kv_cache_written(ggml_backend_cuda_context & ctx, const ggml_tensor * node);

// call when mapped memory changes outside of a graph
void ggml_cuda_kv_cache_dirty();

void ggml_cuda_kv_cache_free(ggml_backend_cuda_context & ctx);
