#pragma once
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include "../trait.cuh"
#include "../utils.cuh"
#include "elementwise.cuh"
#include <mma.h>
#include <cstdio>
#include <iostream>
#include "subsampled_matmul.cuh"
// #include "mma_matmul.cuh"
// #include "mma_matmul_simple.cuh"


template <typename T>
__global__ void gather_cols_kernel(
    T* submatrix,
    const T* full_weight,
    const int32_t* shortlist,
    int shortlist_size,
    int32_t dim_in,  //  is the feature dimension, which is the number of rows in the full weight matrix
    int32_t dim_out  // is the number of columns in the full weight matrix, which is the vocabulary size
) {
    // The submatrix is in column-major format, (dim_in, shortlist_size)
    // The full_weight is also in column-major format, (dim_in, dim_out)

    int col_idx = blockIdx.x;
    if (col_idx < shortlist_size) {
        int source_col_idx = shortlist[col_idx];
        for (int row_idx = threadIdx.x; row_idx < dim_in; row_idx += blockDim.x) {
            submatrix[col_idx * dim_in + row_idx] = full_weight[source_col_idx * dim_in + row_idx];
        }
    }
    
}

template <typename T>
__global__ void gather_cols_kernel_on_GPU(
    T* submatrix,
    const T* full_weight,
    const int32_t* shortlist,
    int* shortlist_size,
    int32_t dim_in,  //  is the feature dimension, which is the number of rows in the full weight matrix
    int32_t dim_out  // is the number of columns in the full weight matrix, which is the vocabulary size
) {
    // The submatrix is in column-major format, (dim_in, shortlist_size)
    // The full_weight is also in column-major format, (dim_in, dim_out)

    int col_idx = blockIdx.x; // the column index of the full weight matrix, token id
    if (col_idx < *shortlist_size) {
        int source_col_idx = shortlist[col_idx];
        for (int row_idx = threadIdx.x; row_idx < dim_in; row_idx += blockDim.x) {
            submatrix[col_idx * dim_in + row_idx] = full_weight[source_col_idx * dim_in + row_idx];
        }
    }
}

template <typename T>
__global__ void copy_subbias_kernel(
    T* subbias,
    const T* bias,
    const int32_t* shortlist,
    int shortlist_size
) {
    // This kernel copies the biases for the shortlisted tokens.
    // The bias is in row-major format, and the subbias is also in row-major format.
    // shortlist is a list of token ids that we want to copy the bias for.
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < shortlist_size) {
        int token_id = shortlist[idx];
        subbias[idx] = bias[token_id];
    }
}

template <typename T>
__global__ void copy_subbias_kernel_on_GPU(
    T* subbias,
    const T* bias,
    const int32_t* shortlist,
    int* shortlist_size
) {
    // This kernel copies the biases for the shortlisted tokens.
    // The bias is in row-major format, and the subbias is also in row-major format.
    // shortlist is a list of token ids that we want to copy the bias for.
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < *shortlist_size) {
        int token_id = shortlist[idx];
        subbias[idx] = bias[token_id];
    }
}

template <typename T>
__global__ void subsampled_col_matmul_fast_kernel_with_host_shortlist_size(
    T* __restrict__ A, const T* __restrict__ B, T* __restrict__ C,
    int M, int K, int N,
    int32_t* __restrict__ col_indices,
    int h_shortlist_size
) {
    const int TILE_WIDTH = 32;

    __shared__ T s_A[16][TILE_WIDTH]; // blockDim.y = 16
    __shared__ T s_B[TILE_WIDTH][TILE_WIDTH];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int block_row_start = blockIdx.y * blockDim.y;
    const int block_col_start = blockIdx.x * TILE_WIDTH;

    if (block_col_start >= h_shortlist_size) {
        return;
    }

    const int global_row = block_row_start + ty;
    const int global_col = block_col_start + tx;

    const bool valid = (global_row < M) && (global_col < h_shortlist_size);
    T sum = T(0);

    const int a_row_offset = global_row * K;
    const int c_row_offset = global_row * h_shortlist_size;

    for (int k_base = 0; k_base < K; k_base += TILE_WIDTH) {
        // Load A tile
        const int a_k = k_base + tx;
        if (global_row < M && a_k < K) {
            s_A[ty][tx] = A[a_row_offset + a_k];
        } else {
            s_A[ty][tx] = T(0);
        }

        // Load B tile using column indirection
        const int load_col = block_col_start + tx;
        if (load_col < h_shortlist_size) {
            const int32_t src_col = col_indices[load_col];
            const int b_k_1 = k_base + ty;
            s_B[ty][tx] = (b_k_1 < K) ? B[src_col * K + b_k_1] : T(0);

            const int b_k_2 = k_base + ty + blockDim.y;
            s_B[ty + blockDim.y][tx] = (b_k_2 < K) ? B[src_col * K + b_k_2] : T(0);
        } else {
            s_B[ty][tx] = T(0);
            s_B[ty + blockDim.y][tx] = T(0);
        }

        __syncthreads();

        if (valid) {
            #pragma unroll
            for (int k_tile = 0; k_tile < TILE_WIDTH; ++k_tile) {
                sum += s_A[ty][k_tile] * s_B[k_tile][tx];
            }
        }

        __syncthreads();
    }

    if (valid) {
        C[c_row_offset + global_col] = sum;
    }
}

template<int WARPS_PER_BLOCK = 8>
__global__ void wmma_subsampled_fp16_kernel_optimized(
    const __half* __restrict__ A,         // [M, K], row-major
    const __half* __restrict__ B,         // [N, K], row-major  
    __half* __restrict__ C,               // [M, num_sel], row-major
    int M, int K, int N,
    const int32_t* __restrict__ col_indices, // [num_sel]
    int num_sel)
{
    using namespace nvcuda::wmma;
    constexpr int WM = 16, WN = 16, WK = 16; // WMMA m16n16k16
    
    const int lane = threadIdx.x;             // 0..31
    const int warp = threadIdx.y;             // 0..WARPS_PER_BLOCK-1
    
    const int tile_m = blockIdx.y;
    const int tile_n = blockIdx.x * WARPS_PER_BLOCK + warp;
    
    const int row_base = tile_m * WM;
    const int col_base = tile_n * WN;
    
    if (row_base >= M || col_base >= num_sel) return;
    
    // --- optimized shared memory layout with double buffering ---
    extern __shared__ __align__(16) unsigned char smem_raw[];
    
    // Double buffered A tiles: 2 * WM * WK halves
    __half* sA = reinterpret_cast<__half*>(smem_raw);
    __half* sA_ping = sA;
    __half* sA_pong = sA + WM * WK;
    
    // Double buffered B tiles: 2 * WARPS_PER_BLOCK * WK * WN halves  
    __half* sB = sA + 2 * WM * WK;
    __half* sB_ping = sB;
    __half* sB_pong = sB + WARPS_PER_BLOCK * WK * WN;
    __half* sBwarp_ping = sB_ping + warp * (WK * WN);
    __half* sBwarp_pong = sB_pong + warp * (WK * WN);
    
    // Result storage: WARPS_PER_BLOCK * WM * WN floats
    float* sC = reinterpret_cast<float*>(sB + 2 * WARPS_PER_BLOCK * WK * WN);
    float* sCwarp = sC + warp * (WM * WN);
    
    // accumulator
    fragment<accumulator, WM, WN, WK, float> cFrag;
    fill_fragment(cFrag, 0.0f);
    
    // Precompute alignment and bounds checks
    const bool full_k_tiles = (K % WK) == 0;
    const int k_tiles = (K + WK - 1) / WK;
    
    // Helper macro for vectorized loads (WK must be 16 for this to work)
    #define load_vectorized(dst, src, aligned, count) do { \
        if ((aligned) && (count) == 16) { \
            reinterpret_cast<int4*>(dst)[0] = reinterpret_cast<const int4*>(src)[0]; \
            reinterpret_cast<int4*>(dst)[1] = reinterpret_cast<const int4*>(src)[1]; \
        } else { \
            for (int i = 0; i < (count); ++i) { \
                (dst)[i] = (src)[i]; \
            } \
        } \
    } while(0)
    
    // Preload first A and B tiles into ping buffers
    int buffer_idx = 0; // 0 = ping, 1 = pong
    __half* sA_curr = sA_ping;
    __half* sBwarp_curr = sBwarp_ping;
    
    // Load first A tile (warp 0 only)
    if (warp == 0 && lane < WM) {
        const int g_row = row_base + lane;
        if (g_row < M) {
            const __half* src = A + (size_t)g_row * K;
            __half* dst = sA_curr + lane * WK;
            bool aligned = (((uintptr_t)src % 16) == 0) && (((uintptr_t)dst % 16) == 0);
            if (full_k_tiles && aligned) {
                load_vectorized(dst, src, true, WK);
            } else {
                #pragma unroll
                for (int j = 0; j < WK; ++j) {
                    dst[j] = (j < K) ? src[j] : __float2half(0.f);
                }
            }
        } else {
            // Zero out invalid rows
            __half* dst = sA_curr + lane * WK;
            #pragma unroll 
            for (int j = 0; j < WK; ++j) dst[j] = __float2half(0.f);
        }
    }
    
    // Load first B tile for this warp  
    if (lane < WN) {
        const int out_col = col_base + lane;
        const int32_t b_col = (out_col < num_sel) ? col_indices[out_col] : -1;
        __half* dst_col = sBwarp_curr + lane * WK;
        
        if (b_col >= 0 && b_col < N) {
            const __half* src = B + (size_t)b_col * K;
            bool aligned = (((uintptr_t)src % 16) == 0) && (((uintptr_t)dst_col % 16) == 0);
            if (full_k_tiles && aligned) {
                load_vectorized(dst_col, src, true, WK);
            } else {
                #pragma unroll
                for (int r = 0; r < WK; ++r) {
                    dst_col[r] = (r < K) ? src[r] : __float2half(0.f);
                }
            }
        } else {
            #pragma unroll
            for (int r = 0; r < WK; ++r) dst_col[r] = __float2half(0.f);
        }
    }
    
    __syncthreads(); // Initial load sync
    
    // Main computation loop with double buffering
    for (int k_tile = 0; k_tile < k_tiles; ++k_tile) {
        const int k0 = k_tile * WK;
        const int next_k0 = k0 + WK;
        
        // Use current buffers for computation
        sA_curr = (buffer_idx == 0) ? sA_ping : sA_pong;
        sBwarp_curr = (buffer_idx == 0) ? sBwarp_ping : sBwarp_pong;
        
        // Asynchronously load next tiles into alternate buffer (if not last iteration)
        if (k_tile + 1 < k_tiles) {
            __half* sA_next = (buffer_idx == 0) ? sA_pong : sA_ping;
            __half* sBwarp_next = (buffer_idx == 0) ? sBwarp_pong : sBwarp_ping;
            
            // Load next A tile (warp 0 only)
            if (warp == 0 && lane < WM) {
                const int g_row = row_base + lane;
                if (g_row < M) {
                    const __half* src = A + (size_t)g_row * K + next_k0;
                    __half* dst = sA_next + lane * WK;
                    bool aligned = (((uintptr_t)src % 16) == 0) && (((uintptr_t)dst % 16) == 0);
                    bool valid_tile = (next_k0 + WK <= K);
                    if (valid_tile && aligned) {
                        load_vectorized(dst, src, true, WK);
                    } else {
                        #pragma unroll
                        for (int j = 0; j < WK; ++j) {
                            const int g_k = next_k0 + j;
                            dst[j] = (g_k < K) ? src[j] : __float2half(0.f);
                        }
                    }
                }
            }
            
            // Load next B tile for this warp
            if (lane < WN) {
                const int out_col = col_base + lane;
                const int32_t b_col = (out_col < num_sel) ? col_indices[out_col] : -1;
                __half* dst_col = sBwarp_next + lane * WK;
                
                if (b_col >= 0) {
                    const __half* src = B + (size_t)b_col * K + next_k0;
                    bool aligned = (((uintptr_t)src % 16) == 0) && (((uintptr_t)dst_col % 16) == 0);
                    bool valid_tile = (next_k0 + WK <= K);
                    if (valid_tile && aligned) {
                        load_vectorized(dst_col, src, true, WK);
                    } else {
                        #pragma unroll
                        for (int r = 0; r < WK; ++r) {
                            const int g_k = next_k0 + r;
                            dst_col[r] = (g_k < K) ? src[r] : __float2half(0.f);
                        }
                    }
                } else {
                    #pragma unroll
                    for (int r = 0; r < WK; ++r) dst_col[r] = __float2half(0.f);
                }
            }
        }
        
        // Perform WMMA computation on current tiles
        fragment<matrix_a, WM, WN, WK, __half, row_major> aFrag;
        fragment<matrix_b, WM, WN, WK, __half, col_major> bFrag;
        
        load_matrix_sync(aFrag, sA_curr, WK);
        load_matrix_sync(bFrag, sBwarp_curr, WK);
        mma_sync(cFrag, aFrag, bFrag, cFrag);
        
        // Single sync point - wait for next tiles to be loaded before swapping buffers
        if (k_tile + 1 < k_tiles) {
            __syncthreads();
            buffer_idx ^= 1; // Swap buffers
        }
    }
    
    // Store result with optimized edge handling
    store_matrix_sync(sCwarp, cFrag, WN, mem_row_major);
    
    // Vectorized result store where possible
    if (lane < WN) {
        const int out_col = col_base + lane;
        if (out_col < num_sel) {
            const int remaining_rows = min(WM, M - row_base);
            
            // Try vectorized store for full rows
            if (remaining_rows == WM && ((row_base * num_sel + out_col) % 4 == 0)) {
                // Can potentially use vectorized stores
                #pragma unroll
                for (int i = 0; i < WM; ++i) {
                    const int g_row = row_base + i;
                    const float v = sCwarp[i * WN + lane];
                    C[g_row * num_sel + out_col] = __float2half_rn(v);
                }
            } else {
                // Standard element-wise store with bounds checking
                #pragma unroll
                for (int i = 0; i < WM; ++i) {
                    const int g_row = row_base + i;
                    if (g_row < M) {
                        const float v = sCwarp[i * WN + lane];
                        C[g_row * num_sel + out_col] = __float2half_rn(v);
                    }
                }
            }
        }
    }
}


template <typename T, bool transposed=true>
void linear(const Stream& stream, int num_tokens, int dim_in, int dim_out, const T* input, const T* weight, T* output, bool inplace=false) {
    float alpha = 1.0f;
    float beta = inplace ? 1.0f : 0.0f;
    if constexpr (transposed) {
        cublasCheck(cublasGemmEx(stream.cublas_handle,
            CUBLAS_OP_T, CUBLAS_OP_N,
            dim_out, num_tokens, dim_in,
            &alpha,
            weight, TypeTraits<T>::cublas_type(), dim_in,
            input, TypeTraits<T>::cublas_type(), dim_in,
            &beta,
            output, TypeTraits<T>::cublas_type(), dim_out,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT
        ));
    } else {
        cublasCheck(cublasGemmEx(stream.cublas_handle,
            CUBLAS_OP_N, CUBLAS_OP_N,
            dim_out, num_tokens, dim_in,
            &alpha,
            weight, TypeTraits<T>::cublas_type(), dim_out,
            input, TypeTraits<T>::cublas_type(), dim_in,
            &beta,
            output, TypeTraits<T>::cublas_type(), dim_out,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT
        ));
    }
}

template <typename T, bool transposed=true, bool has_bias=false>
struct Linear {
    int dim_in;
    int dim_out;
    T* output;
    T* weight;
    T* bias;

    Linear(int dim_in, int dim_out) {
        this->dim_in = dim_in;
        this->dim_out = dim_out;
    }

    void init_weight_ptr(Memory* memory) {
        weight = (T*)memory->allocate_for_model(dim_in * dim_out * sizeof(T));
        if constexpr (has_bias) {
            bias = (T*)memory->allocate_for_model(dim_out * sizeof(T));
        }
    }

    int64_t init_output_ptr(Memory* memory, int32_t num_tokens, int64_t offset) {
        return memory->allocate((void**)&this->output, offset, num_tokens * dim_out * sizeof(T));
    }

    void load_to_storage(std::string name, void* ptr) {
        if (name.find("weight") != std::string::npos || name.find("meta_clf") != std::string::npos) {
            cudaMemcpy((void*)weight, ptr, dim_in * dim_out * sizeof(T), cudaMemcpyHostToDevice);
        } else if (name.find("bias") != std::string::npos) {
            cudaMemcpy((void*)bias, ptr, dim_out * sizeof(T), cudaMemcpyHostToDevice);
        } else {
            throw std::invalid_argument("Unsupported name " + name);
        }
    }

    void prefill(const Stream& stream, int32_t num_tokens, T* input, T* tgt=nullptr, bool inplace=false) {
        if (tgt == nullptr) tgt = this->output;
        linear<T, transposed>(stream, num_tokens, dim_in, dim_out, input, weight, tgt, inplace);
        if constexpr (has_bias) {
            batched_add<T>(stream, num_tokens, dim_out, tgt, bias, tgt);
        }
    }
};


template <typename T, bool transposed=true, bool has_bias=false>
struct IndexLinear {
    int dim_in; //k
    int dim_out; // the number of vocabulary size
    T* output;
    T* weight;
    T* bias;
    T* subweight;
    T* subbias;

    IndexLinear(int dim_in, int dim_out) {
        this->dim_in = dim_in;
        this->dim_out = dim_out;
    }

    void init_weight_ptr(Memory* memory) {
        weight = (T*)memory->allocate_for_model(dim_in * dim_out * sizeof(T));
        subweight = (T*)memory->allocate_for_model(dim_in * dim_out * sizeof(T));
        if constexpr (has_bias) {
            bias = (T*)memory->allocate_for_model(dim_out * sizeof(T));
            subbias = (T*)memory->allocate_for_model(dim_out * sizeof(T));
        }
    }

    int64_t init_output_ptr(Memory* memory, int32_t num_tokens, int64_t offset) {
        return memory->allocate((void**)&this->output, offset, num_tokens * dim_out * sizeof(T));
    }

    void load_to_storage(std::string name, void* ptr) {
        if (name.find("weight") != std::string::npos) {
            cudaMemcpy((void*)weight, ptr, dim_in * dim_out * sizeof(T), cudaMemcpyHostToDevice);
        } else if (name.find("bias") != std::string::npos) {
            cudaMemcpy((void*)bias, ptr, dim_out * sizeof(T), cudaMemcpyHostToDevice);
        } else {
            throw std::invalid_argument("Unsupported name " + name);
        }
    }


    void copy_submatrix_on_GPU(const Stream& stream, int32_t* shortlist_GPU, int* shortlist_size_GPU) {
        // This function launches a single kernel to perform weight gathering according to the shortlist.
        // The weight is in column-major format, and the submatrix is also in column-major format.
        // dim_in is the number of rows in the full weight matrix, which is the feature dimension.
        // dim_out is the number of columns of the weight matrix, which is the vocabulary size.
        int threads_per_block = 512;
        int num_blocks = dim_out;
        gather_cols_kernel_on_GPU<T><<<num_blocks, threads_per_block, 0, stream.stream>>>(
            this->subweight,
            this->weight,
            shortlist_GPU,
            shortlist_size_GPU,
            this->dim_in,  // feature dimension, k in matrix A
            this->dim_out // n in matrix A, the number of columns in the full weight matrix
        );
        if constexpr (has_bias) {
            printf("copy subbias on GPU in index_linear.cuh\n");
            this->copy_subbias_on_GPU(stream, shortlist_GPU, shortlist_size_GPU);
        }
    }

    void copy_submatrix(const Stream& stream, int32_t* shortlist, int shortlist_size) {
        // This function launches a single kernel to perform weight gathering according to the shortlist.
        // The weight is in column-major format, and the submatrix is also in column-major format.
        // dim_in is the number of rows in the full weight matrix, which is the feature dimension.
        // dim_out is the number of columns of the weight matrix, which is the vocabulary size.
        int threads_per_block = 512;
        int num_blocks = shortlist_size;
        if (shortlist_size > this->dim_out) {
            throw std::runtime_error("Shortlist size exceeds vocabulary size");
        }
        gather_cols_kernel<T><<<num_blocks, threads_per_block, 0, stream.stream>>>(
            this->subweight,
            this->weight,
            shortlist,
            shortlist_size,
            this->dim_in,  // feature dimension, k in matrix A
            this->dim_out // n in matrix A, the number of columns in the full weight matrix
        );
        if constexpr (has_bias) {
            printf("copy subbias in index_linear.cuh\n");
            this->copy_subbias(stream, shortlist, shortlist_size);
        }
    }

    void copy_subbias_on_GPU(const Stream& stream, int32_t* shortlist_GPU, int* shortlist_size_GPU) {
        // This function copies the biases for the shortlisted tokens.
        // The bias is in row-major format, and the subbias is also in row-major format.
        // shortlist is a list of token ids that we want to copy the bias for.
        int threads_per_block = 512;
        int num_blocks = (dim_out + threads_per_block - 1) / threads_per_block;
        copy_subbias_kernel_on_GPU<T><<<num_blocks, threads_per_block, 0, stream.stream>>>(
            this->subbias,
            this->bias,
            shortlist_GPU,
            shortlist_size_GPU
        );
    }

    void copy_subbias(const Stream& stream, int32_t* shortlist, int shortlist_size) {
        // This function copies the biases for the shortlisted tokens.
        // The bias is in row-major format, and the subbias is also in row-major format.
        // shortlist is a list of token ids that we want to copy the bias for.
        int threads_per_block = 512;
        int num_blocks = (shortlist_size + threads_per_block - 1) / threads_per_block;
        copy_subbias_kernel<T><<<num_blocks, threads_per_block, 0, stream.stream>>>(
            this->subbias,
            this->bias,
            shortlist,
            shortlist_size
        );
    }

    void prefill(const Stream& stream, int32_t num_tokens, T* input, T* tgt=nullptr, bool inplace=false) {
        if (tgt == nullptr) tgt = this->output;
        linear<T, transposed>(stream, num_tokens, dim_in, dim_out, input, weight, tgt, inplace);
        if constexpr (has_bias) {
            printf("batched_add in prefill index_linear.cuh\n");
            batched_add<T>(stream, num_tokens, dim_out, tgt, bias, tgt);
        }
    }
    
    void prefill_with_shortlist_fast_on_GPU_with_host_shortlist_size(const Stream& stream, int32_t num_tokens, T* input, int* shortlist_tokens_id, int h_shortlist_size, T* tgt=nullptr) {
        if (tgt == nullptr) tgt = this->output;
        dim3 blockSize(32, 16);
        dim3 gridSize(
            (h_shortlist_size + blockSize.x - 1) / blockSize.x,
            (num_tokens + blockSize.y - 1) / blockSize.y
        );
        subsampled_col_matmul_fast_kernel_with_host_shortlist_size<T><<<gridSize, blockSize, 0, stream.stream>>>(
            input, this->weight, tgt, num_tokens, this->dim_in, this->dim_out, shortlist_tokens_id, h_shortlist_size
        );
    }

    void prefill_with_shortlist_wmma_on_GPU_with_host_shortlist_size(const Stream& stream, int32_t num_tokens, __half* input, int* shortlist_tokens_id, int h_shortlist_size, __half* tgt=nullptr) {
        if (tgt == nullptr) tgt = reinterpret_cast<__half*>(this->output);
        
        constexpr int WM = 16, WN = 16, WARPS = 8;
        dim3 blockSize(32, WARPS);  // 32 threads per warp, WARPS warps per block
        dim3 gridSize(
            (h_shortlist_size + (WN * WARPS) - 1) / (WN * WARPS),  // Each block handles WARPS*WN columns
            (num_tokens + WM - 1) / WM                              // Each block handles WM rows
        );
        
        // Calculate shared memory requirements for double-buffered WMMA kernel
        size_t smem_bytes = sizeof(__half) * (2 * WM * 16 + 2 * WARPS * (16 * WN)) + sizeof(float) * (WARPS * (WM * WN));
        
        wmma_subsampled_fp16_kernel_optimized<WARPS><<<gridSize, blockSize, smem_bytes, stream.stream>>>(
            input, 
            reinterpret_cast<const __half*>(this->weight), 
            tgt, 
            num_tokens, 
            this->dim_in, 
            this->dim_out, 
            shortlist_tokens_id, 
            h_shortlist_size
        );
    }

    void prefill_with_shortlist_optimal_wmma_on_GPU_with_host_shortlist_size(const Stream& stream, int32_t num_tokens, __half* input, int* shortlist_tokens_id, int h_shortlist_size, __half* tgt=nullptr) {
        if (tgt == nullptr) tgt = reinterpret_cast<__half*>(this->output);


        const int BM = 16;
        const int BN = 16;
        const int BK = 256;
        const int WM = 1;
        const int WN = 1;
    
        dim3 blocks(256, 1, 1);
        dim3 grids(CEIL_DIV(h_shortlist_size, BN), CEIL_DIV(num_tokens, BM));
        static_assert(BN <= 32, "BN must be <= 32 for warp-shuffle index caching");
        size_t smem_bytes = sizeof(__half) * (2*BM*BK + BK*BN*2) + sizeof(float) * (WM*WN* WMMA_M*WMMA_N);
    
        wmma_kernel_v1_tail<BM,BN,BK,WM,WN><<<grids, blocks, smem_bytes, stream.stream>>>(
            input, 
            reinterpret_cast<const __half*>(this->weight), 
            tgt,
            num_tokens,
            this->dim_in,
            this->dim_out, 
            shortlist_tokens_id, 
            h_shortlist_size
        );
    }

    void prefill_with_shortlist_mma_on_GPU_with_host_shortlist_size(const Stream& stream, int32_t num_tokens, __half* input, int* shortlist_tokens_id, int h_shortlist_size, __half* tgt=nullptr) {
        if (tgt == nullptr) tgt = reinterpret_cast<__half*>(this->output);

        // Use V2 swizzled kernel configuration (bank conflict-free shared memory access)
        constexpr int BM = 16;
        constexpr int BN = 16;
        constexpr int BK = 256;

        dim3 blocks(256, 1, 1);  // 256 threads (8 warps)
        dim3 grids(CEIL_DIV(h_shortlist_size, BN), CEIL_DIV(num_tokens, BM));
        
        // Shared memory: 2 * (BM * BK + BK * BN) halves for double-buffered A and B + BN ints for col_cache
        size_t smem_bytes = sizeof(__half) * 2 * (BM * BK + BK * BN) + sizeof(int) * BN;

        mma_kernel_v2_swizzled_optimized<BM, BN, BK>
            <<<grids, blocks, smem_bytes, stream.stream>>>(
                input, 
                reinterpret_cast<const __half*>(this->weight), 
                tgt,
                num_tokens,
                this->dim_in,
                this->dim_out, 
                shortlist_tokens_id, 
                h_shortlist_size
            );
    }

    
    // Optimized entry point: automatically selects best kernel version
    void prefill_with_shortlist_optimized(const Stream& stream, int32_t num_tokens, T* input, int* shortlist_tokens_id, int h_shortlist_size, T* tgt=nullptr) {
        if constexpr (std::is_same_v<T, __half>) {
            prefill_with_shortlist_mma_on_GPU_with_host_shortlist_size(
                stream, num_tokens, 
                reinterpret_cast<__half*>(input), 
                shortlist_tokens_id, h_shortlist_size, 
                reinterpret_cast<__half*>(tgt)
            );
        } else {
            // Use regular kernel for other types
            prefill_with_shortlist_fast_on_GPU_with_host_shortlist_size(
                stream, num_tokens, input, shortlist_tokens_id, h_shortlist_size, tgt
            );
        }
    }
    
    
    void prefill_with_shortlist(const Stream& stream, int32_t num_tokens, T* input, int32_t shortlist_size, T* tgt=nullptr, bool inplace=false) {
        if (tgt == nullptr) tgt = this->output;
        
        // the input and output are in row-major format, but the weight is in column-major format
        linear<T, transposed>(stream, num_tokens, this->dim_in, shortlist_size, input, this->subweight, tgt, inplace);// num_tokens is the number of rows of weight, dim_in is k, dim_out is the number of vocabulary size
        if constexpr (has_bias) {
            printf("batched_add in prefill_with_shortlist index_linear.cuh\n");
            batched_add<T>(stream, num_tokens, shortlist_size, tgt, this->subbias, tgt);
        }
    }
};
