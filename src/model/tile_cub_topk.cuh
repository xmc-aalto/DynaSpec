#pragma once
#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <cub/util_allocator.cuh>  // for CachingDeviceAllocator fallback (pre-11.2)
#include <type_traits>
#include "../utils.cuh"
#include "memory.cuh"

namespace functions {

// ---------- stream-ordered allocator (no cudaFree) ----------
struct StreamOrderedAllocator {
    static cudaError_t Malloc(void** p, size_t bytes, cudaStream_t s) {
#if CUDART_VERSION >= 11020
        // CUDA 11.2+: true stream-ordered async alloc
        return cudaMallocAsync(p, bytes, s);
#else
        // Pre-11.2: use CUB caching allocator (stream-ordered); avoids cudaFree in user code
        static cub::CachingDeviceAllocator& alloc = get_cub_allocator();
        return alloc.DeviceAllocate(p, bytes, s);
#endif
    }
    static cudaError_t Free(void* p, cudaStream_t s) {
        if (!p) return cudaSuccess;
#if CUDART_VERSION >= 11020
        return cudaFreeAsync(p, s);
#else
        static cub::CachingDeviceAllocator& alloc = get_cub_allocator();
        return alloc.DeviceFree(p, s);
#endif
    }
private:
#if CUDART_VERSION < 11020
    static cub::CachingDeviceAllocator& get_cub_allocator() {
        // Configure modest bins; tune if desired.
        // (bin_growth=2, min_bin=3 (~1KB), max_bin=10 (~1MB), staging=0)
        static cub::CachingDeviceAllocator alloc(
            /*bin_growth*/2,
            /*min_bin*/3,
            /*max_bin*/10,
            /*max_cached_bytes*/size_t(-1),
            /*skip_cleanup*/true,
            /*debug*/false
        );
        return alloc;
    }
#endif
};

// ---------- helpers ----------
template<typename T>
__device__ __forceinline__ T neg_inf();
template<> __device__ __forceinline__ float  neg_inf<float>()  { return -INFINITY; }
template<> __device__ __forceinline__ double neg_inf<double>() { return -INFINITY;  }
template<> __device__ __forceinline__ __half neg_inf<__half>() { return __float2half(-INFINITY); }
template<> __device__ __forceinline__ __nv_bfloat16 neg_inf<__nv_bfloat16>() { return __float2bfloat16(-INFINITY); }

template<typename T>
__device__ __forceinline__ T sanitize_value(T v) { return v; }
template<> __device__ __forceinline__ float  sanitize_value<float>(float  v) { return isfinite(v) ? v : -INFINITY; }
template<> __device__ __forceinline__ double sanitize_value<double>(double v) { return isfinite(v) ? v : -INFINITY;  }
template<> __device__ __forceinline__ __half sanitize_value<__half>(__half v) { return isfinite(__half2float(v)) ? v : __float2half(-INFINITY); }
template<> __device__ __forceinline__ __nv_bfloat16 sanitize_value<__nv_bfloat16>(__nv_bfloat16 v) { return isfinite(__bfloat162float(v)) ? v : __float2bfloat16(-INFINITY); }

// helpers for segmented offsets and indices (used by dynamic fallback)
__global__ void _build_offsets_kernel(int* begin, int* end, int dim, int num_segments) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < num_segments) {
        int b = t * dim;
        begin[t] = b;
        end[t]   = b + dim;
    }
}
__global__ void _fill_indices_kernel(int* vals, int dim, int num_segments) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int n = dim * num_segments;
    if (i < n) vals[i] = i % dim;
}

// ---------- tile top-k (K=64/96/128), one block per token ----------
template<typename T, int K, int BLOCK_THREADS=128, int ITEMS_PER_THREAD=8>
__global__ void topk_tile_kernel(const T* __restrict__ input,
                                 int dim, int num_tokens,
                                 T* __restrict__ out_vals,
                                 int* __restrict__ out_idx)
{
    static_assert(K == 64 || K == 96 || K == 128, "K must be 64, 96, or 128");
    constexpr int TILE = BLOCK_THREADS * ITEMS_PER_THREAD;

    const int token = blockIdx.x;
    if (token >= num_tokens) return;

    __shared__ T   run_vals[K];
    __shared__ int run_pos [K];
    __shared__ T   tile_vals[K];
    __shared__ int tile_pos [K];

    if (threadIdx.x < K) {
        run_vals[threadIdx.x] = neg_inf<T>();
        run_pos [threadIdx.x] = -1;
    }
    __syncthreads();

    using BlockSort = cub::BlockRadixSort<T, BLOCK_THREADS, ITEMS_PER_THREAD, int>;
    __shared__ typename BlockSort::TempStorage sort_storage;

    const int row_base = token * dim;

    for (int tile_base = 0; tile_base < dim; tile_base += TILE) {
        const int remaining = dim - tile_base;
        const int count     = remaining > TILE ? TILE : remaining;

        T   keys[ITEMS_PER_THREAD];
        int idxs[ITEMS_PER_THREAD];

        #pragma unroll
        for (int it = 0; it < ITEMS_PER_THREAD; ++it) {
            const int j = tile_base + threadIdx.x + it * BLOCK_THREADS;
            if (j < dim) {
                T v = sanitize_value<T>(input[row_base + j]);
                keys[it] = v;
                idxs[it] = j;
            } else {
                keys[it] = neg_inf<T>();
                idxs[it] = -1;
            }
        }

        BlockSort(sort_storage).SortDescending(keys, idxs);

        const int L = (count < K) ? count : K;

        #pragma unroll
        for (int it = 0; it < ITEMS_PER_THREAD; ++it) {
            const int global_rank = threadIdx.x * ITEMS_PER_THREAD + it; // block-global rank
            if (global_rank < L) {
                tile_vals[global_rank] = keys[it];
                tile_pos [global_rank] = idxs[it];
            }
        }
        __syncthreads();

        // Serial merge
        if (threadIdx.x == 0) {
            T   new_vals[K];
            int new_pos [K];
            int i = 0, j = 0, r = 0;
            while (r < K) {
                const bool take_left = (j >= L) || (i < K && run_vals[i] >= tile_vals[j]);
                if (take_left) {
                    new_vals[r] = run_vals[i];
                    new_pos [r] = run_pos [i];
                    ++i;
                } else {
                    new_vals[r] = tile_vals[j];
                    new_pos [r] = tile_pos [j];
                    ++j;
                }
                ++r;
            }
            #pragma unroll
            for (int t = 0; t < K; ++t) {
                run_vals[t] = new_vals[t];
                run_pos [t] = new_pos [t];
            }
        }
        __syncthreads();
    }

    if (threadIdx.x < K) {
        out_vals[token * K + threadIdx.x] = run_vals[threadIdx.x];
        out_idx [token * K + threadIdx.x] = run_pos [threadIdx.x];
    }
}

// ---------- tile top-k with runtime k (any k >= 1) ----------
template<typename T, int BLOCK_THREADS=128, int ITEMS_PER_THREAD=8>
__global__ void topk_tile_dynamic_kernel(const T* __restrict__ input,
                                         int dim, int num_tokens, int k,
                                         T* __restrict__ out_vals,
                                         int* __restrict__ out_idx)
{
    constexpr int TILE = BLOCK_THREADS * ITEMS_PER_THREAD;

    const int token = blockIdx.x;
    if (token >= num_tokens || k <= 0) return;

    // dynamic shared memory layout:
    // [run_vals k*T] [run_pos k*int] [tile_vals k*T] [tile_pos k*int] [new_vals k*T] [new_pos k*int]
    extern __shared__ unsigned char smem[];
    T*   run_vals  = reinterpret_cast<T*>(smem);
    int* run_pos   = reinterpret_cast<int*>(run_vals + k);
    T*   tile_vals = reinterpret_cast<T*>(run_pos + k);
    int* tile_pos  = reinterpret_cast<int*>(tile_vals + k);
    T*   new_vals  = reinterpret_cast<T*>(tile_pos + k);
    int* new_pos   = reinterpret_cast<int*>(new_vals + k);

    if (threadIdx.x < k) {
        run_vals[threadIdx.x] = neg_inf<T>();
        run_pos [threadIdx.x] = -1;
    }
    __syncthreads();

    using BlockSort = cub::BlockRadixSort<T, BLOCK_THREADS, ITEMS_PER_THREAD, int>;
    __shared__ typename BlockSort::TempStorage sort_storage;

    const int row_base = token * dim;

    for (int tile_base = 0; tile_base < dim; tile_base += TILE) {
        const int remaining = dim - tile_base;
        const int count     = remaining > TILE ? TILE : remaining;

        T   keys[ITEMS_PER_THREAD];
        int idxs[ITEMS_PER_THREAD];

        #pragma unroll
        for (int it = 0; it < ITEMS_PER_THREAD; ++it) {
            const int j = tile_base + threadIdx.x + it * BLOCK_THREADS;
            if (j < dim) {
                T v = sanitize_value<T>(input[row_base + j]);
                keys[it] = v;
                idxs[it] = j;
            } else {
                keys[it] = neg_inf<T>();
                idxs[it] = -1;
            }
        }

        BlockSort(sort_storage).SortDescending(keys, idxs);

        const int L = (count < k) ? count : k;

        #pragma unroll
        for (int it = 0; it < ITEMS_PER_THREAD; ++it) {
            const int out_index = it * BLOCK_THREADS + threadIdx.x;
            if (out_index < L) {
                tile_vals[out_index] = keys[it];
                tile_pos [out_index] = idxs[it];
            }
        }
        __syncthreads();

        // Serial merge with runtime k
        if (threadIdx.x == 0) {
            int i = 0, j = 0, r = 0;
            while (r < k) {
                const bool take_left = (j >= L) || (i < k && run_vals[i] >= tile_vals[j]);
                if (take_left) {
                    new_vals[r] = run_vals[i];
                    new_pos [r] = run_pos [i];
                    ++i;
                } else {
                    new_vals[r] = tile_vals[j];
                    new_pos [r] = tile_pos [j];
                    ++j;
                }
                ++r;
            }
            for (int t = 0; t < k; ++t) {
                run_vals[t] = new_vals[t];
                run_pos [t] = new_pos [t];
            }
        }
        __syncthreads();
    }

    if (threadIdx.x < k) {
        out_vals[token * k + threadIdx.x] = run_vals[threadIdx.x];
        out_idx [token * k + threadIdx.x] = run_pos [threadIdx.x];
    }
}

// ---------- TopK class: optimized for K=64/96/128, with dynamic fallback ----------
template <typename T>
struct TileCubTopK {
public:
    int dim, top;
    T* topk_val;
    int* topk_pos;

    TileCubTopK(const int dim, const int top) {
        this->dim = dim;
        this->top = top;
    }

private:
    static void launch_k64(const T* input, int dim, int num_tokens, T* out_vals, int* out_idx, cudaStream_t s) {
        constexpr int K = 64;
        constexpr int BLOCK_THREADS = 128;
        constexpr int ITEMS_PER_THREAD = 8; // TILE = 1024
        dim3 grid(num_tokens), block(BLOCK_THREADS);
        topk_tile_kernel<T, K, BLOCK_THREADS, ITEMS_PER_THREAD><<<grid, block, 0, s>>>(input, dim, num_tokens, out_vals, out_idx);
    }
    static void launch_k96(const T* input, int dim, int num_tokens, T* out_vals, int* out_idx, cudaStream_t s) {
        constexpr int K = 96;
        constexpr int BLOCK_THREADS = 128;
        constexpr int ITEMS_PER_THREAD = 8; // TILE = 1024
        dim3 grid(num_tokens), block(BLOCK_THREADS);
        topk_tile_kernel<T, K, BLOCK_THREADS, ITEMS_PER_THREAD><<<grid, block, 0, s>>>(input, dim, num_tokens, out_vals, out_idx);
    }
    static void launch_k128(const T* input, int dim, int num_tokens, T* out_vals, int* out_idx, cudaStream_t s) {
        constexpr int K = 128;
        constexpr int BLOCK_THREADS = 128;
        constexpr int ITEMS_PER_THREAD = 8; // TILE = 1024
        dim3 grid(num_tokens), block(BLOCK_THREADS);
        topk_tile_kernel<T, K, BLOCK_THREADS, ITEMS_PER_THREAD><<<grid, block, 0, s>>>(input, dim, num_tokens, out_vals, out_idx);
    }

    // ---------- dynamic launcher for arbitrary k (no cudaFree, no synchronize) ----------
    static void launch_dynamic(const T* input, int dim, int num_tokens, int k,
                               T* out_vals, int* out_idx, cudaStream_t s) {
        // Fallback: segmented radix sort (same as ReferenceCubTopK)
        // Allocate temporaries
        int64_t total = int64_t(num_tokens) * int64_t(dim);
        T* d_sorted_values = nullptr;
        int* d_sorted_indices = nullptr;
        int* d_unsorted_indices = nullptr;
        int* d_begin_offsets = nullptr;
        int* d_end_offsets = nullptr;
        void* d_temp = nullptr;
        size_t temp_bytes = 0;

        cudaCheck(StreamOrderedAllocator::Malloc((void**)&d_sorted_values,  size_t(total) * sizeof(T),   s));
        cudaCheck(StreamOrderedAllocator::Malloc((void**)&d_sorted_indices, size_t(total) * sizeof(int), s));
        cudaCheck(StreamOrderedAllocator::Malloc((void**)&d_unsorted_indices, size_t(total) * sizeof(int), s));
        cudaCheck(StreamOrderedAllocator::Malloc((void**)&d_begin_offsets,  size_t(num_tokens) * sizeof(int), s));
        cudaCheck(StreamOrderedAllocator::Malloc((void**)&d_end_offsets,    size_t(num_tokens) * sizeof(int), s));

        // build offsets and indices
        int threads = 256;
        int blocks_offsets = (num_tokens + threads - 1) / threads;
        _build_offsets_kernel<<<blocks_offsets, threads, 0, s>>>(d_begin_offsets, d_end_offsets, dim, num_tokens);
        int blocks_indices = (int)((total + threads - 1) / threads);
        _fill_indices_kernel<<<blocks_indices, threads, 0, s>>>(d_unsorted_indices, dim, num_tokens);

        // temp storage sizing and sort
        cub::DeviceSegmentedRadixSort::SortPairsDescending(
            nullptr, temp_bytes,
            input, d_sorted_values,
            d_unsorted_indices, d_sorted_indices,
            static_cast<int>(total), num_tokens,
            d_begin_offsets, d_end_offsets,
            0, sizeof(T) * 8,
            s
        );
        if (temp_bytes) {
            cudaCheck(StreamOrderedAllocator::Malloc(&d_temp, temp_bytes, s));
        }
        cub::DeviceSegmentedRadixSort::SortPairsDescending(
            d_temp, temp_bytes,
            input, d_sorted_values,
            d_unsorted_indices, d_sorted_indices,
            static_cast<int>(total), num_tokens,
            d_begin_offsets, d_end_offsets,
            0, sizeof(T) * 8,
            s
        );

        // Copy top-k rows via 2D copies (all on stream s)
        size_t src_pitch_vals = size_t(dim) * sizeof(T);
        size_t dst_pitch_vals = size_t(k)   * sizeof(T);
        size_t width_vals     = dst_pitch_vals;
        size_t height         = size_t(num_tokens);
        cudaCheck(cudaMemcpy2DAsync(out_vals, dst_pitch_vals,
                                    d_sorted_values, src_pitch_vals,
                                    width_vals, height,
                                    cudaMemcpyDeviceToDevice, s));

        size_t src_pitch_idx = size_t(dim) * sizeof(int);
        size_t dst_pitch_idx = size_t(k)   * sizeof(int);
        size_t width_idx     = dst_pitch_idx;
        cudaCheck(cudaMemcpy2DAsync(out_idx, dst_pitch_idx,
                                    d_sorted_indices, src_pitch_idx,
                                    width_idx, height,
                                    cudaMemcpyDeviceToDevice, s));

        // No cudaStreamSynchronize(s): keep it fully async.

        // Enqueue frees on the same stream (or return to cache if CUB path)
        if (d_temp)                 cudaCheck(StreamOrderedAllocator::Free(d_temp, s));
        cudaCheck(StreamOrderedAllocator::Free(d_sorted_values,   s));
        cudaCheck(StreamOrderedAllocator::Free(d_sorted_indices,  s));
        cudaCheck(StreamOrderedAllocator::Free(d_unsorted_indices,s));
        cudaCheck(StreamOrderedAllocator::Free(d_begin_offsets,   s));
        cudaCheck(StreamOrderedAllocator::Free(d_end_offsets,     s));
    }

public:

    int64_t init_output_ptr(Memory* memory, int32_t num_tokens, int64_t offset) {
        // clamp k to dim for allocation; no restriction on specific K
        int k = this->top;
        if (k > this->dim) k = this->dim;
        offset = memory->allocate((void**)&this->topk_val, offset, size_t(num_tokens) * size_t(k) * sizeof(T));
        offset = memory->allocate((void**)&this->topk_pos, offset, size_t(num_tokens) * size_t(k) * sizeof(int));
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

        // Safety: don't ask for more than available.
        if (top > dim) top = dim;
        if (top <= 0)   return;

        // Keep fast specializations; fall back to dynamic for all other k
        if      (top == 64)  launch_k64 (input, dim, num_tokens, this->topk_val, this->topk_pos, stream.stream);
        else if (top == 96)  launch_k96 (input, dim, num_tokens, this->topk_val, this->topk_pos, stream.stream);
        else if (top == 128) launch_k128(input, dim, num_tokens, this->topk_val, this->topk_pos, stream.stream);
        else                 launch_dynamic(input, dim, num_tokens, top, this->topk_val, this->topk_pos, stream.stream);

        cudaCheck(cudaGetLastError());
    }
};

} // namespace functions
