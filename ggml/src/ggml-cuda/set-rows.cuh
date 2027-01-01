#pragma once

#include "common-context.cuh"

#define CUDA_SET_ROWS_BLOCK_SIZE 256

void ggml_cuda_op_set_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// the data of the tensor, or of the tensor that it views, is in device-mapped host memory
bool ggml_cuda_tensor_is_mapped(const ggml_tensor * t);
