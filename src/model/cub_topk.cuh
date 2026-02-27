#pragma once
#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include "../utils.cuh"
#include "memory.cuh"

namespace functions {

namespace {

// Helper kernel to initialize index array: [0,1,2,...,dim-1] repeated for each token
__global__ void _init_indices_kernel(int* indices, int dim, int num_tokens) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = dim * num_tokens;
    if (idx < total) {
        indices[idx] = idx % dim;
    }
}

// Helper kernel to build segment offsets
__global__ void _build_segment_offsets_kernel(int* offsets, int dim, int num_segments) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t <= num_segments) {
        offsets[t] = t * dim;
    }
}

// Helper kernel to copy top-k results (strided copy from sorted segment to output)
template<typename T>
__global__ void _copy_topk_results_kernel(
    const T* sorted_values,
    const int* sorted_indices,
    T* out_values,
    int* out_indices,
    int dim, int k, int num_tokens
) {
    int token = blockIdx.x;
    int lane = threadIdx.x;
    
    if (token < num_tokens && lane < k) {
        int src_offset = token * dim + lane;
        int dst_offset = token * k + lane;
        out_values[dst_offset] = sorted_values[src_offset];
        out_indices[dst_offset] = sorted_indices[src_offset];
    }
}

} // anonymous namespace

/**
 * CubTopK: Top-K implementation using CUB's DeviceSegmentedRadixSort
 * 
 * Supports any k value (not limited to 32 like the bitonic implementation).
 * Same API as the original TopK class in topk.cuh.
 * 
 * Note: This uses DeviceSegmentedRadixSort since DeviceSegmentedTopK may not be
 * available in all CUDA versions. For CUDA 12.0+, consider upgrading to 
 * DeviceSegmentedTopK for better performance with large dimensions.
 */
template <typename T>
struct CubTopK {
private:
    // Temporary buffers for CUB operations
    T* d_sorted_values;
    int* d_sorted_indices;
    int* d_input_indices;
    int* d_offsets;
    void* d_temp_storage;
    size_t temp_storage_bytes;

public:
    int dim, top;
    T* topk_val;
    int* topk_pos;

    CubTopK(const int dim, const int top) {
        this->dim = dim;
        this->top = top;
        d_sorted_values = nullptr;
        d_sorted_indices = nullptr;
        d_input_indices = nullptr;
        d_offsets = nullptr;
        d_temp_storage = nullptr;
        temp_storage_bytes = 0;
    }

    int64_t init_output_ptr(Memory* memory, int32_t num_tokens, int64_t offset) {
        int k = this->top;
        if (k > this->dim) k = this->dim;
        
        int64_t total_elements = int64_t(num_tokens) * int64_t(this->dim);
        
        // Allocate output buffers
        offset = memory->allocate((void**)&topk_val, offset, size_t(num_tokens) * size_t(k) * sizeof(T));
        offset = memory->allocate((void**)&topk_pos, offset, size_t(num_tokens) * size_t(k) * sizeof(int));
        
        // Allocate intermediate buffers for sorting
        offset = memory->allocate((void**)&d_sorted_values, offset, size_t(total_elements) * sizeof(T));
        offset = memory->allocate((void**)&d_sorted_indices, offset, size_t(total_elements) * sizeof(int));
        offset = memory->allocate((void**)&d_input_indices, offset, size_t(total_elements) * sizeof(int));
        offset = memory->allocate((void**)&d_offsets, offset, size_t(num_tokens + 1) * sizeof(int));
        
        // Query temp storage size for segmented sort
        size_t temp_bytes = 0;
        cub::DeviceSegmentedRadixSort::SortPairsDescending(
            nullptr, temp_bytes,
            (const T*)nullptr, (T*)nullptr,
            (const int*)nullptr, (int*)nullptr,
            static_cast<int>(total_elements), num_tokens,
            (const int*)nullptr, (const int*)nullptr,
            0, sizeof(T) * 8,
            (cudaStream_t)0
        );
        temp_storage_bytes = temp_bytes;
        
        if (temp_storage_bytes > 0) {
            offset = memory->allocate((void**)&d_temp_storage, offset, temp_storage_bytes);
        }
        
        return offset;
    }

    void prefill(
        const Stream& stream,
        int num_tokens,
        const T* input,
        int dim = -1,
        int top = -1
    ) {
        if (dim == -1) dim = this->dim;
        if (top == -1) top = this->top;

        if (num_tokens <= 0 || dim <= 0) return;
        if (top > dim) top = dim;
        if (top <= 0) return;

        int64_t total_elements = int64_t(num_tokens) * int64_t(dim);
        
        // Initialize input indices [0,1,2,...,dim-1] repeated for each token
        {
            int threads = 256;
            int blocks = CEIL_DIV(total_elements, threads);
            _init_indices_kernel<<<blocks, threads, 0, stream.stream>>>(
                d_input_indices, dim, num_tokens
            );
        }
        
        // Build segment offsets [0, dim, 2*dim, ..., num_tokens*dim]
        {
            int threads = 256;
            int blocks = CEIL_DIV(num_tokens + 1, threads);
            _build_segment_offsets_kernel<<<blocks, threads, 0, stream.stream>>>(
                d_offsets, dim, num_tokens
            );
        }
        
        // Perform segmented radix sort (descending by value)
        size_t temp_bytes = temp_storage_bytes;
        cudaCheck(cub::DeviceSegmentedRadixSort::SortPairsDescending(
            d_temp_storage, temp_bytes,
            input, d_sorted_values,
            d_input_indices, d_sorted_indices,
            static_cast<int>(total_elements), num_tokens,
            d_offsets, d_offsets + 1,
            0, sizeof(T) * 8,
            stream.stream
        ));
        
        // Copy top-k results from sorted segments
        // Each segment is of length 'dim', we need the first 'top' elements
        {
            // Use blocks for tokens, threads for k elements
            int threads_per_block = (top <= 1024) ? CEIL_DIV(top, 32) * 32 : 1024;
            dim3 grid(num_tokens);
            dim3 block(threads_per_block);
            
            if (top <= 1024) {
                _copy_topk_results_kernel<T><<<grid, block, 0, stream.stream>>>(
                    d_sorted_values, d_sorted_indices,
                    topk_val, topk_pos,
                    dim, top, num_tokens
                );
            } else {
                // For very large k, use 2D memcpy
                cudaCheck(cudaMemcpy2DAsync(
                    topk_val, size_t(top) * sizeof(T),
                    d_sorted_values, size_t(dim) * sizeof(T),
                    size_t(top) * sizeof(T), num_tokens,
                    cudaMemcpyDeviceToDevice, stream.stream
                ));
                cudaCheck(cudaMemcpy2DAsync(
                    topk_pos, size_t(top) * sizeof(int),
                    d_sorted_indices, size_t(dim) * sizeof(int),
                    size_t(top) * sizeof(int), num_tokens,
                    cudaMemcpyDeviceToDevice, stream.stream
                ));
            }
        }
        
        cudaCheck(cudaGetLastError());
    }
};

} // namespace functions
