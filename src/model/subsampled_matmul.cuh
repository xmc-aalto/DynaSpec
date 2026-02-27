#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <stdint.h>
#include <cuda_runtime_api.h>

// PyTorch headers - only include when not in standalone mode
#ifndef SUBSAMPLED_MATMUL_STANDALONE
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#endif

using namespace nvcuda;

#define CEIL_DIV(A,B) (((A)+(B)-1)/(B))

#define WMMA_M 16
#define WMMA_N 16
#define WMMA_K 16


// Asynchronous copy helper macro functions
#define CP_ASYNC_CG_16B(dst_smem_ptr,src_gmem_ptr) asm volatile ("cp.async.cg.shared.global [%0], [%1], 16; \n" :: \
"r"(dst_smem_ptr), "l"(src_gmem_ptr))

#define CP_ASYNC_CA_16B(dst_smem_ptr,src_gmem_ptr) asm volatile ("cp.async.ca.shared.global [%0], [%1], 16; \n" :: \
"r"(dst_smem_ptr), "l"(src_gmem_ptr))

#define CP_COMMIT() asm volatile("cp.async.commit_group; \n")
#define CP_WAIT0() asm volatile("cp.async.wait_group 0; \n")

// Wait until <= N groups remain in flight (e.g., CP_WAIT(1))
#define CP_WAIT(N)  asm volatile("cp.async.wait_group " #N ";\n")


// helpers for fp16/fp32
__device__ __forceinline__ float to_float(float x) { return x; }
__device__ __forceinline__ float to_float(__half x) { return __half2float(x); }
template<typename T> __device__ __forceinline__ T from_float(float x) { return static_cast<T>(x); }
template<> __device__ __forceinline__ __half from_float<__half>(float x) { return __float2half_rn(x); }

// PyTorch-specific helpers (only when PyTorch is available)
#ifndef SUBSAMPLED_MATMUL_STANDALONE
__device__ __forceinline__ float to_float(at::Half x) { return __half2float(static_cast<__half>(x)); }
template<> __device__ __forceinline__ at::Half from_float<at::Half>(float x) { return at::Half(__float2half_rn(x)); }
#endif

// ============================================================================
// PTX MMA HELPER FUNCTIONS (declared early for use by all kernels)
// ============================================================================

// PTX MMA instruction wrapper for m16n8k16 (FP16 -> FP32)
__device__ __forceinline__ void mma_m16n8k16_f16_f32(
    uint32_t& d0, uint32_t& d1, uint32_t& d2, uint32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(c0), "r"(c1), "r"(c2), "r"(c3));
}

// Load 128 bits (8 halves) from shared memory into 4 registers
__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
    uint32_t smem_ptr)
{
    asm volatile(
        "ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_ptr));
}

// Load 64 bits (4 halves) from shared memory into 2 registers
__device__ __forceinline__ void ldmatrix_x2(
    uint32_t& r0, uint32_t& r1,
    uint32_t smem_ptr)
{
    asm volatile(
        "ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(smem_ptr));
}

// ============================================================================
// SHARED MEMORY SWIZZLE FUNCTIONS (for bank conflict-free ldmatrix access)
// ============================================================================
// 
// Problem: With large strides (BK=256), adjacent lanes in ldmatrix access the same
// bank because (row * 256 * 2 bytes) / 4 % 32 = 0 for all rows.
//
// Solution: XOR-based swizzling that distributes accesses across banks.
// For 8-element (16-byte, 128-bit) aligned accesses with 32 banks of 4 bytes each,
// we XOR the k-coordinate with bits derived from the row/col index.
//
// Swizzle pattern: swizzled_k = k ^ ((major_idx & 7) << 3)
// This XORs with 0, 8, 16, 24, 32, 40, 48, or 56 based on major index,
// distributing bank accesses while preserving 8-element alignment.
// ============================================================================

// Swizzle for A matrix (row-major: A[row * stride + k])
// major_idx = row, minor_idx = k (the column/K dimension)
template<int STRIDE>
__device__ __forceinline__ int swizzle_A_offset(int row, int k) {
    // XOR k with row-derived pattern for bank distribution
    // The pattern repeats every 8 rows, shifting by 8 elements each time
    return row * STRIDE + (k ^ ((row & 7) << 3));
}

// Swizzle for B matrix (column-major: B[k + col * stride])
// major_idx = col, minor_idx = k (the K dimension)
template<int STRIDE>
__device__ __forceinline__ int swizzle_B_offset(int col, int k) {
    // XOR k with col-derived pattern for bank distribution
    return (k ^ ((col & 7) << 3)) + col * STRIDE;
}

// Inverse swizzle - compute what k value maps to a given swizzled position
// Useful when we need to compute addresses for ldmatrix
template<int STRIDE>
__device__ __forceinline__ int swizzle_A_k_for_ldmatrix(int row, int ks, int lane_k_offset) {
    // ldmatrix wants to access: A[row][ks + lane_k_offset]
    // We stored it at swizzled position, so compute where that element actually is
    int logical_k = ks + lane_k_offset;
    return (logical_k ^ ((row & 7) << 3));
}

template<int STRIDE>
__device__ __forceinline__ int swizzle_B_k_for_ldmatrix(int col, int ks, int lane_k_offset) {
    int logical_k = ks + lane_k_offset;
    return (logical_k ^ ((col & 7) << 3));
}

__device__ __forceinline__
void dump_and_store_tile_columnsafe(
    const nvcuda::wmma::fragment<nvcuda::wmma::accumulator,16,16,16,float>& cf,
    float* smDump, unsigned lane,
    __half* C, int ldc,                 // ldc can be N or num_sel (physical stride)
    int M, int num_sel,                 // full M, effective N'
    int stride_m, int stride_n,
    unsigned out_row_offset, unsigned out_col_offset,
    unsigned warp_m, unsigned warp_n,
    unsigned row_off, unsigned col_off)
{
    // Dump 16x16 FP32 tile to shared (row-major, ld=16)
    nvcuda::wmma::store_matrix_sync(smDump, cf, 16, nvcuda::wmma::mem_row_major);
    __syncwarp();

    const int base_r = int(out_row_offset) + int(warp_m)*(16*stride_m) + int(row_off);
    const int base_c = int(out_col_offset) + int(warp_n)*(16*stride_n) + int(col_off);

    const int valid_rows = max(0, min(16, M       - base_r));
    const int valid_cols = max(0, min(16, num_sel - base_c));
    if (valid_rows <= 0 || valid_cols <= 0) return;

    // Column-parallel write: lane writes column c, scalar/half stores only (no alignment assumptions)
    for (int c = lane; c < valid_cols; c += 32) {
        const int gc = base_c + c;
        // Write each valid row of this column
        #pragma unroll
        for (int r = 0; r < valid_rows; ++r) {
            const int gr = base_r + r;
            const float v = smDump[r * 16 + c];
            C[gr * ldc + gc] = __float2half_rn(v);
        }
    }
}


// ============================================================================
// V2 OPTIMIZED KERNEL - All warps compute, larger tiles, better utilization
// ============================================================================

// Helper: Store a single 16x16 tile with bounds checking
// Uses a small per-warp scratch buffer in shared memory
__device__ __forceinline__
void store_tile_v2(
    const nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float>& frag,
    float* smem_scratch, unsigned lane,
    __half* C, int ldc,
    int M, int num_sel,
    int base_row, int base_col)
{
    // Dump fragment to shared memory (row-major, stride=16)
    nvcuda::wmma::store_matrix_sync(smem_scratch, frag, 16, nvcuda::wmma::mem_row_major);
    __syncwarp();

    const int valid_rows = min(16, max(0, M - base_row));
    const int valid_cols = min(16, max(0, num_sel - base_col));
    
    if (valid_rows <= 0 || valid_cols <= 0) return;

    // Vectorized store when possible: each lane handles 2 columns (half2)
    // This gives better memory bandwidth than scalar stores
    if (valid_cols == 16) {
        // Full tile - use vectorized half2 stores
        for (int c = lane * 2; c < 16; c += 64) {
            if (c + 1 < 16) {
                #pragma unroll
                for (int r = 0; r < valid_rows; ++r) {
                    __half2 val = __halves2half2(
                        __float2half_rn(smem_scratch[r * 16 + c]),
                        __float2half_rn(smem_scratch[r * 16 + c + 1]));
                    *reinterpret_cast<__half2*>(&C[(base_row + r) * ldc + (base_col + c)]) = val;
                }
            }
        }
    } else {
        // Partial tile - scalar stores with bounds checking
        for (int c = lane; c < valid_cols; c += 32) {
            #pragma unroll
            for (int r = 0; r < valid_rows; ++r) {
                C[(base_row + r) * ldc + (base_col + c)] = __float2half_rn(smem_scratch[r * 16 + c]);
            }
        }
    }
}

// V2 Kernel: PTX MMA version for maximum performance
// Key optimizations:
// - Uses ldmatrix + mma.sync PTX instructions (faster than WMMA API)
// - Direct global memory stores (no shared memory staging for output)
// - Same loading pattern as V1 for fair comparison
template<int BM, int BN, int BK, int WARPS_M, int WARPS_N, int TILES_PER_WARP_M, int TILES_PER_WARP_N, int TOTAL_WARPS>
__global__ void wmma_kernel_v2(
    const __half* __restrict__ A,
    const __half* __restrict__ B, 
    __half* __restrict__ C,
    const int M, const int K, const int N,
    const int* __restrict__ col_indices,
    const int num_sel)
{
    // Block position in output
    const int block_row = blockIdx.y * BM;
    const int block_col = blockIdx.x * BN;
    
    // Early exit if completely out of bounds
    if (block_row >= M || block_col >= num_sel) return;

    // Thread/warp identification
    const int tid = threadIdx.x;
    const int warp_id = tid / 32;
    const int lane = tid & 31;
    
    // Use LAST warp for compute (like V1 which uses warp 7)
    constexpr int compute_warps = WARPS_M * WARPS_N;
    const int compute_warp_start = TOTAL_WARPS - compute_warps;
    const bool is_compute_warp = (warp_id >= compute_warp_start);

    // Valid region for this block
    const int valid_rows = min(BM, M - block_row);
    const int valid_cols = min(BN, num_sel - block_col);

    // ================== Shared Memory Layout ==================
    extern __shared__ __align__(16) unsigned char smem[];
    
    __half* As[2];
    As[0] = reinterpret_cast<__half*>(smem);
    As[1] = reinterpret_cast<__half*>(smem + BM * BK * sizeof(__half));
    
    __half* Bs[2];
    Bs[0] = reinterpret_cast<__half*>(smem + 2 * BM * BK * sizeof(__half));
    Bs[1] = reinterpret_cast<__half*>(smem + (2 * BM * BK + BK * BN) * sizeof(__half));
    
    int* col_cache = reinterpret_cast<int*>(smem + 2 * (BM * BK + BK * BN) * sizeof(__half));

    // ================== Cache Column Indices ==================
    for (int i = tid; i < BN && i < valid_cols; i += blockDim.x) {
        col_cache[i] = col_indices[block_col + i];
    }
    __syncthreads();

    // ================== MMA Accumulators (FP32, 2 tiles for 16x16 output) ==================
    // Using m16n8k16 MMA: need 2 MMA ops for 16x16 output (16x8 + 16x8)
    uint32_t acc0[4] = {0, 0, 0, 0};  // First 16x8 subtile
    uint32_t acc1[4] = {0, 0, 0, 0};  // Second 16x8 subtile

    // ================== Load First Tile (k=0) ==================
    const int vec_size_A = (BM * BK) / 8;
    const int vec_size_B = (BK * BN) / 8;
    
    {
        __half* A_dst = As[0];
        __half* B_dst = Bs[0];
        
        for (int vi = tid; vi < vec_size_A; vi += blockDim.x) {
            const int elem_idx = vi * 8;
            const int row = elem_idx / BK;
            const int col = elem_idx % BK;
            
            void* dst = A_dst + row * BK + col;
            uint32_t dst_shared = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
            
            if (row < valid_rows && col < K) {
                const void* src = A + (block_row + row) * K + col;
                CP_ASYNC_CG_16B(dst_shared, src);
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
            }
        }
        
        for (int vi = tid; vi < vec_size_B; vi += blockDim.x) {
            const int k_base = (vi / BN) * 8;
            const int col = vi % BN;
            
            void* dst = B_dst + k_base + col * BK;
            
            if (col < valid_cols && k_base < K) {
                const int b_row = col_cache[col];
                const void* src = B + b_row * K + k_base;
                uint32_t dst_shared = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
                CP_ASYNC_CG_16B(dst_shared, src);
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
            }
        }
        
        CP_COMMIT();
    }

    CP_WAIT0();
    __syncthreads();

    // ================== Main K Loop with Double Buffering ==================
    int stage = 0;
    
    for (int k0 = 0; k0 < K; k0 += BK) {
        __half* A_s = As[stage];
        __half* B_s = Bs[stage];
        
        // Prefetch next tile
        const int k_next = k0 + BK;
        if (k_next < K) {
            __half* A_next = As[1 - stage];
            __half* B_next = Bs[1 - stage];
            
            for (int vi = tid; vi < vec_size_A; vi += blockDim.x) {
                const int elem_idx = vi * 8;
                const int row = elem_idx / BK;
                const int col = elem_idx % BK;
                
                void* dst = A_next + row * BK + col;
                uint32_t dst_shared = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
                
                const int global_k = k_next + col;
                if (row < valid_rows && global_k < K) {
                    const void* src = A + (block_row + row) * K + global_k;
                    CP_ASYNC_CG_16B(dst_shared, src);
                } else {
                    *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
                }
            }
            
            for (int vi = tid; vi < vec_size_B; vi += blockDim.x) {
                const int k_base = (vi / BN) * 8;
                const int col = vi % BN;
                
                void* dst = B_next + k_base + col * BK;
                
                const int global_k = k_next + k_base;
                if (col < valid_cols && global_k < K) {
                    const int b_row = col_cache[col];
                    const void* src = B + b_row * K + global_k;
                    uint32_t dst_shared = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
                    CP_ASYNC_CG_16B(dst_shared, src);
                } else {
                    *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
                }
            }
            
            CP_COMMIT();
        }
        
        // ================== PTX MMA Compute - only compute warp ==================
        if (is_compute_warp) {
            #pragma unroll
            for (int ks = 0; ks < BK; ks += 16) {
                // Load A fragment using ldmatrix (16x16, row-major)
                uint32_t a_frag[4];
                {
                    const uint32_t a_ptr = static_cast<uint32_t>(
                        __cvta_generic_to_shared(A_s + (lane % 16) * BK + ks + (lane / 16) * 8));
                    ldmatrix_x4(a_frag[0], a_frag[1], a_frag[2], a_frag[3], a_ptr);
                }

                // Load B fragments for two 16x8 subtiles using ldmatrix
                uint32_t b_frag0[2], b_frag1[2];
                {
                    // First 16x8 (cols 0-7)
                    const uint32_t b_ptr0 = static_cast<uint32_t>(
                        __cvta_generic_to_shared(B_s + ks + ((lane / 8) % 2) * 8 + (lane % 8) * BK));
                    ldmatrix_x2(b_frag0[0], b_frag0[1], b_ptr0);
                    
                    // Second 16x8 (cols 8-15)
                    const uint32_t b_ptr1 = static_cast<uint32_t>(
                        __cvta_generic_to_shared(B_s + ks + ((lane / 8) % 2) * 8 + ((lane % 8) + 8) * BK));
                    ldmatrix_x2(b_frag1[0], b_frag1[1], b_ptr1);
                }

                // MMA for first 16x8 subtile
                mma_m16n8k16_f16_f32(acc0[0], acc0[1], acc0[2], acc0[3],
                    a_frag[0], a_frag[1], a_frag[2], a_frag[3],
                    b_frag0[0], b_frag0[1],
                    acc0[0], acc0[1], acc0[2], acc0[3]);

                // MMA for second 16x8 subtile
                mma_m16n8k16_f16_f32(acc1[0], acc1[1], acc1[2], acc1[3],
                    a_frag[0], a_frag[1], a_frag[2], a_frag[3],
                    b_frag1[0], b_frag1[1],
                    acc1[0], acc1[1], acc1[2], acc1[3]);
            }
        }
        
        if (k_next < K) {
            CP_WAIT0();
            __syncthreads();
        }
        
        stage = 1 - stage;
    }

    // ================== Direct Store Results ==================
    if (is_compute_warp) {
        // MMA output layout: each thread holds 4 elements in 2x2 pattern
        const int row0 = lane / 4;
        const int row1 = row0 + 8;
        const int col0 = (lane % 4) * 2;
        const int col1 = col0 + 1;
        
        // Convert and store first 16x8 subtile (cols 0-7)
        float f0_0 = __uint_as_float(acc0[0]);
        float f0_1 = __uint_as_float(acc0[1]);
        float f0_2 = __uint_as_float(acc0[2]);
        float f0_3 = __uint_as_float(acc0[3]);
        
        int gr0 = block_row + row0;
        int gr1 = block_row + row1;
        int gc0 = block_col + col0;
        int gc1 = block_col + col1;
        
        if (gr0 < M && gc0 < num_sel) C[gr0 * num_sel + gc0] = __float2half_rn(f0_0);
        if (gr0 < M && gc1 < num_sel) C[gr0 * num_sel + gc1] = __float2half_rn(f0_1);
        if (gr1 < M && gc0 < num_sel) C[gr1 * num_sel + gc0] = __float2half_rn(f0_2);
        if (gr1 < M && gc1 < num_sel) C[gr1 * num_sel + gc1] = __float2half_rn(f0_3);
        
        // Store second 16x8 subtile (cols 8-15)
        float f1_0 = __uint_as_float(acc1[0]);
        float f1_1 = __uint_as_float(acc1[1]);
        float f1_2 = __uint_as_float(acc1[2]);
        float f1_3 = __uint_as_float(acc1[3]);
        
        gc0 = block_col + 8 + col0;
        gc1 = block_col + 8 + col1;
        
        if (gr0 < M && gc0 < num_sel) C[gr0 * num_sel + gc0] = __float2half_rn(f1_0);
        if (gr0 < M && gc1 < num_sel) C[gr0 * num_sel + gc1] = __float2half_rn(f1_1);
        if (gr1 < M && gc0 < num_sel) C[gr1 * num_sel + gc0] = __float2half_rn(f1_2);
        if (gr1 < M && gc1 < num_sel) C[gr1 * num_sel + gc1] = __float2half_rn(f1_3);
    }
}

// ============================================================================
// V2 SWIZZLED KERNEL: Bank conflict-free shared memory access
// ============================================================================
// Key difference from V2: Uses XOR-based swizzling for shared memory layout
// to eliminate bank conflicts during ldmatrix loads.
//
// Swizzle pattern: swizzled_k = k ^ ((major_idx & 7) << 3)
// This distributes adjacent lane accesses across different banks.
// ============================================================================
template<int BM, int BN, int BK, int WARPS_M, int WARPS_N, int TILES_PER_WARP_M, int TILES_PER_WARP_N, int TOTAL_WARPS>
__global__ void mma_kernel_v2_swizzled(
    const __half* __restrict__ A,
    const __half* __restrict__ B, 
    __half* __restrict__ C,
    const int M, const int K, const int N,
    const int* __restrict__ col_indices,
    const int num_sel)
{
    // Block position in output
    const int block_row = blockIdx.y * BM;
    const int block_col = blockIdx.x * BN;
    
    // Early exit if completely out of bounds
    if (block_row >= M || block_col >= num_sel) return;

    // Thread/warp identification
    const int tid = threadIdx.x;
    const int warp_id = tid / 32;
    const int lane = tid & 31;
    
    // Use LAST warp for compute (like V1 which uses warp 7)
    constexpr int compute_warps = WARPS_M * WARPS_N;
    const int compute_warp_start = TOTAL_WARPS - compute_warps;
    const bool is_compute_warp = (warp_id >= compute_warp_start);

    // Valid region for this block
    const int valid_rows = min(BM, M - block_row);
    const int valid_cols = min(BN, num_sel - block_col);

    // ================== Shared Memory Layout (same size, but swizzled) ==================
    extern __shared__ __align__(16) unsigned char smem[];
    
    __half* As[2];
    As[0] = reinterpret_cast<__half*>(smem);
    As[1] = reinterpret_cast<__half*>(smem + BM * BK * sizeof(__half));
    
    __half* Bs[2];
    Bs[0] = reinterpret_cast<__half*>(smem + 2 * BM * BK * sizeof(__half));
    Bs[1] = reinterpret_cast<__half*>(smem + (2 * BM * BK + BK * BN) * sizeof(__half));
    
    int* col_cache = reinterpret_cast<int*>(smem + 2 * (BM * BK + BK * BN) * sizeof(__half));

    // ================== Cache Column Indices ==================
    for (int i = tid; i < BN && i < valid_cols; i += blockDim.x) {
        col_cache[i] = col_indices[block_col + i];
    }
    __syncthreads();

    // ================== MMA Accumulators ==================
    uint32_t acc0[4] = {0, 0, 0, 0};  // First 16x8 subtile
    uint32_t acc1[4] = {0, 0, 0, 0};  // Second 16x8 subtile

    // ================== Load First Tile (k=0) WITH SWIZZLING ==================
    const int vec_size_A = (BM * BK) / 8;
    const int vec_size_B = (BK * BN) / 8;
    
    {
        __half* A_dst = As[0];
        __half* B_dst = Bs[0];
        
        // Load A with swizzled addressing
        for (int vi = tid; vi < vec_size_A; vi += blockDim.x) {
            const int elem_idx = vi * 8;
            const int row = elem_idx / BK;
            const int col = elem_idx % BK;
            
            // SWIZZLED destination: XOR col with row-derived pattern
            const int swizzled_col = col ^ ((row & 7) << 3);
            void* dst = A_dst + row * BK + swizzled_col;
            uint32_t dst_shared = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
            
            if (row < valid_rows && col < K) {
                const void* src = A + (block_row + row) * K + col;
                CP_ASYNC_CG_16B(dst_shared, src);
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
            }
        }
        
        // Load B with swizzled addressing
        for (int vi = tid; vi < vec_size_B; vi += blockDim.x) {
            const int k_base = (vi / BN) * 8;
            const int col = vi % BN;
            
            // SWIZZLED destination: XOR k with col-derived pattern
            const int swizzled_k = k_base ^ ((col & 7) << 3);
            void* dst = B_dst + swizzled_k + col * BK;
            
            if (col < valid_cols && k_base < K) {
                const int b_row = col_cache[col];
                const void* src = B + b_row * K + k_base;
                uint32_t dst_shared = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
                CP_ASYNC_CG_16B(dst_shared, src);
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
            }
        }
        
        CP_COMMIT();
    }

    CP_WAIT0();
    __syncthreads();

    // ================== Main K Loop with Double Buffering ==================
    int stage = 0;
    
    for (int k0 = 0; k0 < K; k0 += BK) {
        __half* A_s = As[stage];
        __half* B_s = Bs[stage];
        
        // Prefetch next tile with swizzled addressing
        const int k_next = k0 + BK;
        if (k_next < K) {
            __half* A_next = As[1 - stage];
            __half* B_next = Bs[1 - stage];
            
            // Load A with swizzling
            for (int vi = tid; vi < vec_size_A; vi += blockDim.x) {
                const int elem_idx = vi * 8;
                const int row = elem_idx / BK;
                const int col = elem_idx % BK;
                
                const int swizzled_col = col ^ ((row & 7) << 3);
                void* dst = A_next + row * BK + swizzled_col;
                uint32_t dst_shared = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
                
                const int global_k = k_next + col;
                if (row < valid_rows && global_k < K) {
                    const void* src = A + (block_row + row) * K + global_k;
                    CP_ASYNC_CG_16B(dst_shared, src);
                } else {
                    *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
                }
            }
            
            // Load B with swizzling
            for (int vi = tid; vi < vec_size_B; vi += blockDim.x) {
                const int k_base = (vi / BN) * 8;
                const int col = vi % BN;
                
                const int swizzled_k = k_base ^ ((col & 7) << 3);
                void* dst = B_next + swizzled_k + col * BK;
                
                const int global_k = k_next + k_base;
                if (col < valid_cols && global_k < K) {
                    const int b_row = col_cache[col];
                    const void* src = B + b_row * K + global_k;
                    uint32_t dst_shared = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
                    CP_ASYNC_CG_16B(dst_shared, src);
                } else {
                    *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
                }
            }
            
            CP_COMMIT();
        }
        
        // ================== PTX MMA Compute with SWIZZLED reads ==================
        if (is_compute_warp) {
            #pragma unroll
            for (int ks = 0; ks < BK; ks += 16) {
                // Load A fragment using ldmatrix with SWIZZLED addressing
                // ldmatrix.x4 loads 16x16 tile: 16 rows, each lane loads 8 consecutive elements
                // Lane layout: lane % 16 = row, lane / 16 selects which 8-element group
                uint32_t a_frag[4];
                {
                    const int row = lane % 16;
                    const int k_offset = (lane / 16) * 8;
                    // Swizzle: XOR k with row-derived pattern
                    const int swizzled_k = (ks + k_offset) ^ ((row & 7) << 3);
                    const uint32_t a_ptr = static_cast<uint32_t>(
                        __cvta_generic_to_shared(A_s + row * BK + swizzled_k));
                    ldmatrix_x4(a_frag[0], a_frag[1], a_frag[2], a_frag[3], a_ptr);
                }

                // Load B fragments for two 16x8 subtiles with SWIZZLED addressing
                uint32_t b_frag0[2], b_frag1[2];
                {
                    // For B (column-major): lanes 0-7 access cols 0-7, lanes 8-15 access cols 0-7 but k+8
                    const int col = lane % 8;
                    const int k_offset = ((lane / 8) % 2) * 8;
                    
                    // First 16x8 subtile (cols 0-7)
                    const int swizzled_k0 = (ks + k_offset) ^ ((col & 7) << 3);
                    const uint32_t b_ptr0 = static_cast<uint32_t>(
                        __cvta_generic_to_shared(B_s + swizzled_k0 + col * BK));
                    ldmatrix_x2(b_frag0[0], b_frag0[1], b_ptr0);
                    
                    // Second 16x8 subtile (cols 8-15)
                    const int col2 = col + 8;
                    const int swizzled_k1 = (ks + k_offset) ^ ((col2 & 7) << 3);
                    const uint32_t b_ptr1 = static_cast<uint32_t>(
                        __cvta_generic_to_shared(B_s + swizzled_k1 + col2 * BK));
                    ldmatrix_x2(b_frag1[0], b_frag1[1], b_ptr1);
                }

                // MMA for first 16x8 subtile
                mma_m16n8k16_f16_f32(acc0[0], acc0[1], acc0[2], acc0[3],
                    a_frag[0], a_frag[1], a_frag[2], a_frag[3],
                    b_frag0[0], b_frag0[1],
                    acc0[0], acc0[1], acc0[2], acc0[3]);

                // MMA for second 16x8 subtile
                mma_m16n8k16_f16_f32(acc1[0], acc1[1], acc1[2], acc1[3],
                    a_frag[0], a_frag[1], a_frag[2], a_frag[3],
                    b_frag1[0], b_frag1[1],
                    acc1[0], acc1[1], acc1[2], acc1[3]);
            }
        }
        
        if (k_next < K) {
            CP_WAIT0();
            __syncthreads();
        }
        
        stage = 1 - stage;
    }

    // ================== Direct Store Results (same as V2) ==================
    if (is_compute_warp) {
        const int row0 = lane / 4;
        const int row1 = row0 + 8;
        const int col0 = (lane % 4) * 2;
        const int col1 = col0 + 1;
        
        // Convert and store first 16x8 subtile (cols 0-7)
        float f0_0 = __uint_as_float(acc0[0]);
        float f0_1 = __uint_as_float(acc0[1]);
        float f0_2 = __uint_as_float(acc0[2]);
        float f0_3 = __uint_as_float(acc0[3]);
        
        int gr0 = block_row + row0;
        int gr1 = block_row + row1;
        int gc0 = block_col + col0;
        int gc1 = block_col + col1;
        
        if (gr0 < M && gc0 < num_sel) C[gr0 * num_sel + gc0] = __float2half_rn(f0_0);
        if (gr0 < M && gc1 < num_sel) C[gr0 * num_sel + gc1] = __float2half_rn(f0_1);
        if (gr1 < M && gc0 < num_sel) C[gr1 * num_sel + gc0] = __float2half_rn(f0_2);
        if (gr1 < M && gc1 < num_sel) C[gr1 * num_sel + gc1] = __float2half_rn(f0_3);
        
        // Store second 16x8 subtile (cols 8-15)
        float f1_0 = __uint_as_float(acc1[0]);
        float f1_1 = __uint_as_float(acc1[1]);
        float f1_2 = __uint_as_float(acc1[2]);
        float f1_3 = __uint_as_float(acc1[3]);
        
        gc0 = block_col + 8 + col0;
        gc1 = block_col + 8 + col1;
        
        if (gr0 < M && gc0 < num_sel) C[gr0 * num_sel + gc0] = __float2half_rn(f1_0);
        if (gr0 < M && gc1 < num_sel) C[gr0 * num_sel + gc1] = __float2half_rn(f1_1);
        if (gr1 < M && gc0 < num_sel) C[gr1 * num_sel + gc0] = __float2half_rn(f1_2);
        if (gr1 < M && gc1 < num_sel) C[gr1 * num_sel + gc1] = __float2half_rn(f1_3);
    }
}

// ============================================================================
// V2 SWIZZLED OPTIMIZED KERNEL: Identical to V1 but using PTX MMA
// ============================================================================
// This kernel is nearly identical to wmma_kernel_v1_tail:
// - Same BM=16, BN=16, BK=256
// - Same 1 compute warp (warp 7) + 7 load warps
// - Same shared memory layout (NO padding)
// - Same double buffering strategy
// - Uses shared memory staging for coalesced output writes
//
// Only difference: Uses PTX ldmatrix + mma.sync instead of WMMA API
// ============================================================================
template<int BM, int BN, int BK>
__global__ void mma_kernel_v2_swizzled_optimized(
    const __half* __restrict__ A,
    const __half* __restrict__ B, 
    __half* __restrict__ C,
    const int M, const int K, const int N,
    const int* __restrict__ col_indices,
    const int num_sel)
{
    unsigned int cRow_offset = blockIdx.y * BM;
    unsigned int cCol_offset = blockIdx.x * BN;
    if (cRow_offset >= (unsigned)M || cCol_offset >= (unsigned)num_sel) return;

    const int valid_cols = max(0, min(BN, num_sel - int(cCol_offset)));
    if (valid_cols <= 0) return;
    const int valid_rows = max(0, min(BM, M - int(cRow_offset)));

    unsigned int tid = threadIdx.x;
    unsigned int warp_idx = tid / 32;
    unsigned int lane = tid & 31;
    bool is_compute = (warp_idx == 7);

    // EXACT same shared memory layout as V1 (no padding)
    extern __shared__ __align__(16) unsigned char smem_raw[];
    __half* As0 = reinterpret_cast<__half*>(smem_raw);
    __half* As1 = reinterpret_cast<__half*>(smem_raw + BM*BK*sizeof(__half));
    __half* Bs0 = reinterpret_cast<__half*>(smem_raw + 2*BM*BK*sizeof(__half));
    __half* Bs1 = reinterpret_cast<__half*>(smem_raw + (2*BM*BK + BK*BN)*sizeof(__half));

    // MMA accumulators
    uint32_t acc0[4] = {0, 0, 0, 0};
    uint32_t acc1[4] = {0, 0, 0, 0};

    const unsigned VecA = (BM*BK) / 8;
    const unsigned VecB = (BK*BN) / 8;

    // ---------------- Warmup (k0 = 0) ----------------
    #pragma unroll
    for (unsigned vi = tid; vi < VecA; vi += blockDim.x) {
        unsigned h = vi * 8;
        unsigned r = h / BK;
        unsigned c = h % BK;
        void* sptr = As0 + r*BK + c;
        uint32_t sptr_shared = static_cast<uint32_t>(__cvta_generic_to_shared(sptr));
        if (r < (unsigned)valid_rows) {
            const void* gptr = A + (cRow_offset + r)*K + c;
            CP_ASYNC_CG_16B(sptr_shared, gptr);
        } else {
            *reinterpret_cast<uint4*>(sptr) = make_uint4(0,0,0,0);
        }
    }

    #pragma unroll
    for (unsigned vi = tid; vi < VecB; vi += blockDim.x) {
        unsigned rs = vi / BN;
        unsigned c  = vi % BN;
        unsigned r  = rs * 8;
        void* sptr = (void*)(Bs0 + r + c*BK);
        if (c < (unsigned)valid_cols) {
            int idx = int(cCol_offset) + int(c);
            unsigned int row = (unsigned int)col_indices[idx];
            const void* gptr = (const void*)(B + row * K + r);
            uint32_t sptr_shared = static_cast<uint32_t>(__cvta_generic_to_shared(sptr));
            CP_ASYNC_CG_16B(sptr_shared, gptr);
        } else {
            *reinterpret_cast<uint4*>(sptr) = make_uint4(0u,0u,0u,0u);
        }
    }

    CP_COMMIT();
    CP_WAIT0();
    __syncthreads();

    int stage = 0;

    // ---------------- Main K loop ----------------
    for (unsigned k0 = 0; k0 < (unsigned)K; k0 += BK) {
        __half* A_s = (stage == 0 ? As0 : As1);
        __half* B_s = (stage == 0 ? Bs0 : Bs1);

        // Prefetch next tile
        if (k0 + BK < (unsigned)K) {
            __half* A_sn = (stage == 0 ? As1 : As0);
            __half* B_sn = (stage == 0 ? Bs1 : Bs0);

            #pragma unroll
            for (unsigned vi = tid; vi < VecA; vi += blockDim.x) {
                unsigned h = vi * 8;
                unsigned r = h / BK;
                unsigned c = h % BK;
                void* sptr = (void*)(A_sn + r*BK + c);
                uint32_t sptr_shared = static_cast<uint32_t>(__cvta_generic_to_shared(sptr));
                unsigned gk = k0 + BK + c;
                if (r < (unsigned)valid_rows && gk < (unsigned)K) {
                    const void* gptr = (const void*)(A + (cRow_offset + r)*K + gk);
                    CP_ASYNC_CG_16B(sptr_shared, gptr);
                } else {
                    *reinterpret_cast<uint4*>(sptr) = make_uint4(0,0,0,0);
                }
            }

            #pragma unroll
            for (unsigned vi = tid; vi < VecB; vi += blockDim.x) {
                unsigned rs = vi / BN;
                unsigned c  = vi % BN;
                unsigned r  = rs * 8;
                void* sptr = (void*)(B_sn + r + c*BK);
                if (c < (unsigned)valid_cols) {
                    int idx = int(cCol_offset) + int(c);
                    unsigned int row = (unsigned int)col_indices[idx];
                    const void* gptr = (const void*)(B + row * K + (r + k0 + BK));
                    uint32_t sptr_shared = static_cast<uint32_t>(__cvta_generic_to_shared(sptr));
                    CP_ASYNC_CG_16B(sptr_shared, gptr);
                } else {
                    *reinterpret_cast<uint4*>(sptr) = make_uint4(0u,0u,0u,0u);
                }
            }

            CP_COMMIT();
        }

        // Compute using PTX MMA (only warp 7)
        if (is_compute) {
            #pragma unroll
            for (unsigned ks = 0; ks < (unsigned)BK; ks += 16) {
                // Load A fragment using ldmatrix
                uint32_t a_frag[4];
                {
                    const uint32_t a_ptr = static_cast<uint32_t>(
                        __cvta_generic_to_shared(A_s + (lane % 16) * BK + ks + (lane / 16) * 8));
                    ldmatrix_x4(a_frag[0], a_frag[1], a_frag[2], a_frag[3], a_ptr);
                }

                // Load B fragments
                uint32_t b_frag0[2], b_frag1[2];
                {
                    const uint32_t b_ptr0 = static_cast<uint32_t>(
                        __cvta_generic_to_shared(B_s + ks + ((lane / 8) % 2) * 8 + (lane % 8) * BK));
                    ldmatrix_x2(b_frag0[0], b_frag0[1], b_ptr0);

                    const uint32_t b_ptr1 = static_cast<uint32_t>(
                        __cvta_generic_to_shared(B_s + ks + ((lane / 8) % 2) * 8 + ((lane % 8) + 8) * BK));
                    ldmatrix_x2(b_frag1[0], b_frag1[1], b_ptr1);
                }

                // MMA operations
                mma_m16n8k16_f16_f32(acc0[0], acc0[1], acc0[2], acc0[3],
                    a_frag[0], a_frag[1], a_frag[2], a_frag[3],
                    b_frag0[0], b_frag0[1],
                    acc0[0], acc0[1], acc0[2], acc0[3]);

                mma_m16n8k16_f16_f32(acc1[0], acc1[1], acc1[2], acc1[3],
                    a_frag[0], a_frag[1], a_frag[2], a_frag[3],
                    b_frag1[0], b_frag1[1],
                    acc1[0], acc1[1], acc1[2], acc1[3]);
            }
        }

        if (k0 + BK < (unsigned)K) {
            CP_WAIT0();
            __syncthreads();
        }

        stage ^= 1;
    }

    // Store results using shared memory staging for coalesced writes
    if (is_compute) {
        float* smDump = reinterpret_cast<float*>(smem_raw);
        
        const int row0 = lane / 4;
        const int row1 = row0 + 8;
        const int col0 = (lane % 4) * 2;
        const int col1 = col0 + 1;

        // Store to shared memory (row-major, stride=16)
        smDump[row0 * 16 + col0] = __uint_as_float(acc0[0]);
        smDump[row0 * 16 + col1] = __uint_as_float(acc0[1]);
        smDump[row1 * 16 + col0] = __uint_as_float(acc0[2]);
        smDump[row1 * 16 + col1] = __uint_as_float(acc0[3]);
        smDump[row0 * 16 + 8 + col0] = __uint_as_float(acc1[0]);
        smDump[row0 * 16 + 8 + col1] = __uint_as_float(acc1[1]);
        smDump[row1 * 16 + 8 + col0] = __uint_as_float(acc1[2]);
        smDump[row1 * 16 + 8 + col1] = __uint_as_float(acc1[3]);
        
        __syncwarp();
        
        // Write to global memory - columns in parallel for coalescing
        const int base_r = int(cRow_offset);
        const int base_c = int(cCol_offset);
        const int valid_out_rows = max(0, min(16, M - base_r));
        const int valid_out_cols = max(0, min(16, num_sel - base_c));
        
        if (valid_out_rows > 0 && valid_out_cols > 0) {
            for (int c = lane; c < valid_out_cols; c += 32) {
                const int gc = base_c + c;
                #pragma unroll
                for (int r = 0; r < valid_out_rows; ++r) {
                    const int gr = base_r + r;
                    C[gr * num_sel + gc] = __float2half_rn(smDump[r * 16 + c]);
                }
            }
        }
    }
}

// ============================================================================
// Launch configuration for mma_kernel_v2_swizzled_optimized
// ============================================================================
constexpr int V2SO_BM = 16;
constexpr int V2SO_BN = 16;
constexpr int V2SO_BK = 256;

inline size_t mma_v2_swizzled_optimized_smem_bytes() {
    // Same as V1: 2*(A double buffer) + 2*(B double buffer)
    return sizeof(__half) * (2*V2SO_BM*V2SO_BK + V2SO_BK*V2SO_BN*2);
}

// Convenience launcher
inline void launch_mma_v2_swizzled_optimized(
    const __half* A, const __half* B, __half* C,
    int M, int K, int N, const int* col_indices, int num_sel,
    cudaStream_t stream = 0)
{
    dim3 grid(CEIL_DIV(num_sel, V2SO_BN), CEIL_DIV(M, V2SO_BM));
    dim3 block(256);
    size_t smem = mma_v2_swizzled_optimized_smem_bytes();
    
    mma_kernel_v2_swizzled_optimized<V2SO_BM, V2SO_BN, V2SO_BK>
        <<<grid, block, smem, stream>>>(A, B, C, M, K, N, col_indices, num_sel);
}

// ============================================================================
// V2 CONSECUTIVE OPTIMIZED KERNEL: Exploits consecutive col_indices
// ============================================================================
// This kernel detects when col_indices for a block are consecutive and uses
// coalesced memory access for B matrix loading in that case.
// 
// Key optimization:
// - When indices are consecutive (e.g., 100,101,102,...,115), B[indices, :]
//   is a contiguous memory region
// - Instead of loading column-by-column (stride K between accesses),
//   we load row-by-row (consecutive addresses = coalesced!)
// - For non-consecutive indices, falls back to original indirect loading
//
// Expected speedup: 2-4x for B loading when indices are consecutive
// ============================================================================
template<int BM, int BN, int BK>
__global__ void mma_kernel_v2_consecutive_optimized(
    const __half* __restrict__ A,
    const __half* __restrict__ B, 
    __half* __restrict__ C,
    const int M, const int K, const int N,
    const int* __restrict__ col_indices,
    const int num_sel)
{
    unsigned int cRow_offset = blockIdx.y * BM;
    unsigned int cCol_offset = blockIdx.x * BN;
    if (cRow_offset >= (unsigned)M || cCol_offset >= (unsigned)num_sel) return;

    const int valid_cols = max(0, min(BN, num_sel - int(cCol_offset)));
    if (valid_cols <= 0) return;
    const int valid_rows = max(0, min(BM, M - int(cRow_offset)));

    unsigned int tid = threadIdx.x;
    unsigned int warp_idx = tid / 32;
    unsigned int lane = tid & 31;
    bool is_compute = (warp_idx == 7);

    // ========== SHARED MEMORY SETUP ==========
    extern __shared__ __align__(16) unsigned char smem_raw[];

    // ========== DETECT CONSECUTIVE INDICES (ultra-fast 2-read check) ==========
    // Only read first and last indices. If (last - first == count - 1), they're consecutive.
    // This works because for integers: consecutive <=> span matches count.
    // Examples: [5,6,7,8] -> 8-5=3, count-1=3 ✓ | [5,7,8,9] -> 9-5=4, count-1=3 ✗
    int base_idx = col_indices[cCol_offset];
    int last_idx = col_indices[cCol_offset + valid_cols - 1];
    bool is_consecutive = (last_idx - base_idx == valid_cols - 1);

    // ========== SHARED MEMORY POINTERS ==========
    __half* As0 = reinterpret_cast<__half*>(smem_raw);
    __half* As1 = reinterpret_cast<__half*>(smem_raw + BM*BK*sizeof(__half));
    __half* Bs0 = reinterpret_cast<__half*>(smem_raw + 2*BM*BK*sizeof(__half));
    __half* Bs1 = reinterpret_cast<__half*>(smem_raw + (2*BM*BK + BK*BN)*sizeof(__half));

    // MMA accumulators
    uint32_t acc0[4] = {0, 0, 0, 0};
    uint32_t acc1[4] = {0, 0, 0, 0};

    const unsigned VecA = (BM*BK) / 8;
    const unsigned VecB = (BK*BN) / 8;

    // ========== WARMUP: Load first tiles ==========
    
    // Load A (same as original - no change needed)
    #pragma unroll
    for (unsigned vi = tid; vi < VecA; vi += blockDim.x) {
        unsigned h = vi * 8;
        unsigned r = h / BK;
        unsigned c = h % BK;
        void* sptr = As0 + r*BK + c;
        uint32_t sptr_shared = static_cast<uint32_t>(__cvta_generic_to_shared(sptr));
        if (r < (unsigned)valid_rows) {
            const void* gptr = A + (cRow_offset + r)*K + c;
            CP_ASYNC_CG_16B(sptr_shared, gptr);
        } else {
            *reinterpret_cast<uint4*>(sptr) = make_uint4(0,0,0,0);
        }
    }

    // Load B - CONSECUTIVE OPTIMIZED vs ORIGINAL
    if (is_consecutive) {
        // COALESCED PATH: Load B as contiguous BN x BK region
        // B[base_idx : base_idx+BN, 0 : BK] is contiguous in row-major B
        // We load row-by-row so threads access consecutive addresses
        #pragma unroll
        for (unsigned vi = tid; vi < VecB; vi += blockDim.x) {
            // Linear index into the BN x BK region (row-major in B)
            unsigned elem = vi * 8;
            unsigned b_row = elem / BK;    // which of the BN rows (0 to BN-1)
            unsigned b_col = elem % BK;    // position within row (0 to BK-1)
            
            // Global address: B is row-major [N, K]
            // Row in B = base_idx + b_row, column = b_col
            const void* gptr = B + (unsigned)(base_idx + b_row) * K + b_col;
            
            // Shared memory: column-major for B [BK, BN]
            // Bs[k, col] at offset k + col * BK
            // Here: k = b_col, col = b_row
            void* sptr = Bs0 + b_col + b_row * BK;
            
            if (b_row < (unsigned)valid_cols) {
                uint32_t sptr_shared = static_cast<uint32_t>(__cvta_generic_to_shared(sptr));
                CP_ASYNC_CG_16B(sptr_shared, gptr);
            } else {
                *reinterpret_cast<uint4*>(sptr) = make_uint4(0u,0u,0u,0u);
            }
        }
    } else {
        // ORIGINAL PATH: Indirect loading via col_indices
        #pragma unroll
        for (unsigned vi = tid; vi < VecB; vi += blockDim.x) {
            unsigned rs = vi / BN;
            unsigned c  = vi % BN;
            unsigned r  = rs * 8;
            void* sptr = (void*)(Bs0 + r + c*BK);
            if (c < (unsigned)valid_cols) {
                int idx = int(cCol_offset) + int(c);
                unsigned int row = (unsigned int)col_indices[idx];
                const void* gptr = (const void*)(B + row * K + r);
                uint32_t sptr_shared = static_cast<uint32_t>(__cvta_generic_to_shared(sptr));
                CP_ASYNC_CG_16B(sptr_shared, gptr);
            } else {
                *reinterpret_cast<uint4*>(sptr) = make_uint4(0u,0u,0u,0u);
            }
        }
    }

    CP_COMMIT();
    CP_WAIT0();
    __syncthreads();

    int stage = 0;

    // ========== MAIN K LOOP ==========
    for (unsigned k0 = 0; k0 < (unsigned)K; k0 += BK) {
        __half* A_s = (stage == 0 ? As0 : As1);
        __half* B_s = (stage == 0 ? Bs0 : Bs1);

        // Prefetch next tile
        if (k0 + BK < (unsigned)K) {
            __half* A_sn = (stage == 0 ? As1 : As0);
            __half* B_sn = (stage == 0 ? Bs1 : Bs0);

            // Prefetch A (same as original)
            #pragma unroll
            for (unsigned vi = tid; vi < VecA; vi += blockDim.x) {
                unsigned h = vi * 8;
                unsigned r = h / BK;
                unsigned c = h % BK;
                void* sptr = (void*)(A_sn + r*BK + c);
                uint32_t sptr_shared = static_cast<uint32_t>(__cvta_generic_to_shared(sptr));
                unsigned gk = k0 + BK + c;
                if (r < (unsigned)valid_rows && gk < (unsigned)K) {
                    const void* gptr = (const void*)(A + (cRow_offset + r)*K + gk);
                    CP_ASYNC_CG_16B(sptr_shared, gptr);
                } else {
                    *reinterpret_cast<uint4*>(sptr) = make_uint4(0,0,0,0);
                }
            }

            // Prefetch B - CONSECUTIVE OPTIMIZED vs ORIGINAL
            if (is_consecutive) {
                // COALESCED PATH for next tile
                #pragma unroll
                for (unsigned vi = tid; vi < VecB; vi += blockDim.x) {
                    unsigned elem = vi * 8;
                    unsigned b_row = elem / BK;
                    unsigned b_col = elem % BK;
                    
                    // Next K tile starts at k0 + BK
                    unsigned gk = k0 + BK + b_col;
                    const void* gptr = B + (unsigned)(base_idx + b_row) * K + gk;
                    
                    void* sptr = B_sn + b_col + b_row * BK;
                    
                    if (b_row < (unsigned)valid_cols && gk < (unsigned)K) {
                        uint32_t sptr_shared = static_cast<uint32_t>(__cvta_generic_to_shared(sptr));
                        CP_ASYNC_CG_16B(sptr_shared, gptr);
                    } else {
                        *reinterpret_cast<uint4*>(sptr) = make_uint4(0u,0u,0u,0u);
                    }
                }
            } else {
                // ORIGINAL PATH for next tile
                #pragma unroll
                for (unsigned vi = tid; vi < VecB; vi += blockDim.x) {
                    unsigned rs = vi / BN;
                    unsigned c  = vi % BN;
                    unsigned r  = rs * 8;
                    void* sptr = (void*)(B_sn + r + c*BK);
                    if (c < (unsigned)valid_cols) {
                        int idx = int(cCol_offset) + int(c);
                        unsigned int row = (unsigned int)col_indices[idx];
                        const void* gptr = (const void*)(B + row * K + (r + k0 + BK));
                        uint32_t sptr_shared = static_cast<uint32_t>(__cvta_generic_to_shared(sptr));
                        CP_ASYNC_CG_16B(sptr_shared, gptr);
                    } else {
                        *reinterpret_cast<uint4*>(sptr) = make_uint4(0u,0u,0u,0u);
                    }
                }
            }

            CP_COMMIT();
        }

        // Compute using PTX MMA (only warp 7) - UNCHANGED
        if (is_compute) {
            #pragma unroll
            for (unsigned ks = 0; ks < (unsigned)BK; ks += 16) {
                // Load A fragment using ldmatrix
                uint32_t a_frag[4];
                {
                    const uint32_t a_ptr = static_cast<uint32_t>(
                        __cvta_generic_to_shared(A_s + (lane % 16) * BK + ks + (lane / 16) * 8));
                    ldmatrix_x4(a_frag[0], a_frag[1], a_frag[2], a_frag[3], a_ptr);
                }

                // Load B fragments
                uint32_t b_frag0[2], b_frag1[2];
                {
                    const uint32_t b_ptr0 = static_cast<uint32_t>(
                        __cvta_generic_to_shared(B_s + ks + ((lane / 8) % 2) * 8 + (lane % 8) * BK));
                    ldmatrix_x2(b_frag0[0], b_frag0[1], b_ptr0);

                    const uint32_t b_ptr1 = static_cast<uint32_t>(
                        __cvta_generic_to_shared(B_s + ks + ((lane / 8) % 2) * 8 + ((lane % 8) + 8) * BK));
                    ldmatrix_x2(b_frag1[0], b_frag1[1], b_ptr1);
                }

                // MMA operations
                mma_m16n8k16_f16_f32(acc0[0], acc0[1], acc0[2], acc0[3],
                    a_frag[0], a_frag[1], a_frag[2], a_frag[3],
                    b_frag0[0], b_frag0[1],
                    acc0[0], acc0[1], acc0[2], acc0[3]);

                mma_m16n8k16_f16_f32(acc1[0], acc1[1], acc1[2], acc1[3],
                    a_frag[0], a_frag[1], a_frag[2], a_frag[3],
                    b_frag1[0], b_frag1[1],
                    acc1[0], acc1[1], acc1[2], acc1[3]);
            }
        }

        if (k0 + BK < (unsigned)K) {
            CP_WAIT0();
            __syncthreads();
        }

        stage ^= 1;
    }

    // Store results using shared memory staging for coalesced writes
    if (is_compute) {
        float* smDump = reinterpret_cast<float*>(smem_raw);
        
        const int row0 = lane / 4;
        const int row1 = row0 + 8;
        const int col0 = (lane % 4) * 2;
        const int col1 = col0 + 1;

        // Store to shared memory (row-major, stride=16)
        smDump[row0 * 16 + col0] = __uint_as_float(acc0[0]);
        smDump[row0 * 16 + col1] = __uint_as_float(acc0[1]);
        smDump[row1 * 16 + col0] = __uint_as_float(acc0[2]);
        smDump[row1 * 16 + col1] = __uint_as_float(acc0[3]);
        smDump[row0 * 16 + 8 + col0] = __uint_as_float(acc1[0]);
        smDump[row0 * 16 + 8 + col1] = __uint_as_float(acc1[1]);
        smDump[row1 * 16 + 8 + col0] = __uint_as_float(acc1[2]);
        smDump[row1 * 16 + 8 + col1] = __uint_as_float(acc1[3]);
        
        __syncwarp();
        
        // Write to global memory - columns in parallel for coalescing
        const int base_r = int(cRow_offset);
        const int base_c = int(cCol_offset);
        const int valid_out_rows = max(0, min(16, M - base_r));
        const int valid_out_cols = max(0, min(16, num_sel - base_c));
        
        if (valid_out_rows > 0 && valid_out_cols > 0) {
            for (int c = lane; c < valid_out_cols; c += 32) {
                const int gc = base_c + c;
                #pragma unroll
                for (int r = 0; r < valid_out_rows; ++r) {
                    const int gr = base_r + r;
                    C[gr * num_sel + gc] = __float2half_rn(smDump[r * 16 + c]);
                }
            }
        }
    }
}

// ============================================================================
// Launch configuration for mma_kernel_v2_consecutive_optimized
// ============================================================================
constexpr int V2CO_BM = 16;
constexpr int V2CO_BN = 16;
constexpr int V2CO_BK = 256;

inline size_t mma_v2_consecutive_optimized_smem_bytes() {
    return sizeof(__half) * (2*V2CO_BM*V2CO_BK + V2CO_BK*V2CO_BN*2);
}

// Convenience launcher
inline void launch_mma_v2_consecutive_optimized(
    const __half* A, const __half* B, __half* C,
    int M, int K, int N, const int* col_indices, int num_sel,
    cudaStream_t stream = 0)
{
    dim3 grid(CEIL_DIV(num_sel, V2CO_BN), CEIL_DIV(M, V2CO_BM));
    dim3 block(256);
    size_t smem = mma_v2_consecutive_optimized_smem_bytes();
    
    mma_kernel_v2_consecutive_optimized<V2CO_BM, V2CO_BN, V2CO_BK>
        <<<grid, block, smem, stream>>>(A, B, C, M, K, N, col_indices, num_sel);
}


// ============================================================================
// V2 SWIZZLED OPTIMIZED KERNEL (BN=8): Half-width tile variant
// ============================================================================
// Same as V2SO but with BN=8 instead of 16:
// - Only one MMA operation per K iteration (produces 16x8 output)
// - Reduced shared memory for B matrix
// - More blocks launched (finer granularity in N dimension)
// ============================================================================
template<int BM, int BN, int BK>
__global__ void mma_kernel_v2_swizzled_optimized_bn8(
    const __half* __restrict__ A,
    const __half* __restrict__ B, 
    __half* __restrict__ C,
    const int M, const int K, const int N,
    const int* __restrict__ col_indices,
    const int num_sel)
{
    static_assert(BN == 8, "This kernel is designed for BN=8");
    
    unsigned int cRow_offset = blockIdx.y * BM;
    unsigned int cCol_offset = blockIdx.x * BN;
    if (cRow_offset >= (unsigned)M || cCol_offset >= (unsigned)num_sel) return;

    const int valid_cols = max(0, min(BN, num_sel - int(cCol_offset)));
    if (valid_cols <= 0) return;
    const int valid_rows = max(0, min(BM, M - int(cRow_offset)));

    unsigned int tid = threadIdx.x;
    unsigned int warp_idx = tid / 32;
    unsigned int lane = tid & 31;
    bool is_compute = (warp_idx == 7);

    // Shared memory layout (same structure, smaller B buffer)
    extern __shared__ __align__(16) unsigned char smem_raw[];
    __half* As0 = reinterpret_cast<__half*>(smem_raw);
    __half* As1 = reinterpret_cast<__half*>(smem_raw + BM*BK*sizeof(__half));
    __half* Bs0 = reinterpret_cast<__half*>(smem_raw + 2*BM*BK*sizeof(__half));
    __half* Bs1 = reinterpret_cast<__half*>(smem_raw + (2*BM*BK + BK*BN)*sizeof(__half));

    // MMA accumulators - only one set for 8 columns
    uint32_t acc0[4] = {0, 0, 0, 0};

    const unsigned VecA = (BM*BK) / 8;
    const unsigned VecB = (BK*BN) / 8;

    // ---------------- Warmup (k0 = 0) ----------------
    #pragma unroll
    for (unsigned vi = tid; vi < VecA; vi += blockDim.x) {
        unsigned h = vi * 8;
        unsigned r = h / BK;
        unsigned c = h % BK;
        void* sptr = As0 + r*BK + c;
        uint32_t sptr_shared = static_cast<uint32_t>(__cvta_generic_to_shared(sptr));
        if (r < (unsigned)valid_rows) {
            const void* gptr = A + (cRow_offset + r)*K + c;
            CP_ASYNC_CG_16B(sptr_shared, gptr);
        } else {
            *reinterpret_cast<uint4*>(sptr) = make_uint4(0,0,0,0);
        }
    }

    #pragma unroll
    for (unsigned vi = tid; vi < VecB; vi += blockDim.x) {
        unsigned rs = vi / BN;
        unsigned c  = vi % BN;
        unsigned r  = rs * 8;
        void* sptr = (void*)(Bs0 + r + c*BK);
        if (c < (unsigned)valid_cols) {
            int idx = int(cCol_offset) + int(c);
            unsigned int row = (unsigned int)col_indices[idx];
            const void* gptr = (const void*)(B + row * K + r);
            uint32_t sptr_shared = static_cast<uint32_t>(__cvta_generic_to_shared(sptr));
            CP_ASYNC_CG_16B(sptr_shared, gptr);
        } else {
            *reinterpret_cast<uint4*>(sptr) = make_uint4(0u,0u,0u,0u);
        }
    }

    CP_COMMIT();
    CP_WAIT0();
    __syncthreads();

    int stage = 0;

    // ---------------- Main K loop ----------------
    for (unsigned k0 = 0; k0 < (unsigned)K; k0 += BK) {
        __half* A_s = (stage == 0 ? As0 : As1);
        __half* B_s = (stage == 0 ? Bs0 : Bs1);

        // Prefetch next tile
        if (k0 + BK < (unsigned)K) {
            __half* A_sn = (stage == 0 ? As1 : As0);
            __half* B_sn = (stage == 0 ? Bs1 : Bs0);

            #pragma unroll
            for (unsigned vi = tid; vi < VecA; vi += blockDim.x) {
                unsigned h = vi * 8;
                unsigned r = h / BK;
                unsigned c = h % BK;
                void* sptr = (void*)(A_sn + r*BK + c);
                uint32_t sptr_shared = static_cast<uint32_t>(__cvta_generic_to_shared(sptr));
                unsigned gk = k0 + BK + c;
                if (r < (unsigned)valid_rows && gk < (unsigned)K) {
                    const void* gptr = (const void*)(A + (cRow_offset + r)*K + gk);
                    CP_ASYNC_CG_16B(sptr_shared, gptr);
                } else {
                    *reinterpret_cast<uint4*>(sptr) = make_uint4(0,0,0,0);
                }
            }

            #pragma unroll
            for (unsigned vi = tid; vi < VecB; vi += blockDim.x) {
                unsigned rs = vi / BN;
                unsigned c  = vi % BN;
                unsigned r  = rs * 8;
                void* sptr = (void*)(B_sn + r + c*BK);
                if (c < (unsigned)valid_cols) {
                    int idx = int(cCol_offset) + int(c);
                    unsigned int row = (unsigned int)col_indices[idx];
                    const void* gptr = (const void*)(B + row * K + (r + k0 + BK));
                    uint32_t sptr_shared = static_cast<uint32_t>(__cvta_generic_to_shared(sptr));
                    CP_ASYNC_CG_16B(sptr_shared, gptr);
                } else {
                    *reinterpret_cast<uint4*>(sptr) = make_uint4(0u,0u,0u,0u);
                }
            }

            CP_COMMIT();
        }

        // Compute using PTX MMA (only warp 7) - single MMA for 8 columns
        if (is_compute) {
            #pragma unroll
            for (unsigned ks = 0; ks < (unsigned)BK; ks += 16) {
                // Load A fragment using ldmatrix
                uint32_t a_frag[4];
                {
                    const uint32_t a_ptr = static_cast<uint32_t>(
                        __cvta_generic_to_shared(A_s + (lane % 16) * BK + ks + (lane / 16) * 8));
                    ldmatrix_x4(a_frag[0], a_frag[1], a_frag[2], a_frag[3], a_ptr);
                }

                // Load B fragment - only one for 8 columns
                uint32_t b_frag0[2];
                {
                    const uint32_t b_ptr0 = static_cast<uint32_t>(
                        __cvta_generic_to_shared(B_s + ks + ((lane / 8) % 2) * 8 + (lane % 8) * BK));
                    ldmatrix_x2(b_frag0[0], b_frag0[1], b_ptr0);
                }

                // Single MMA operation for 16x8 output
                mma_m16n8k16_f16_f32(acc0[0], acc0[1], acc0[2], acc0[3],
                    a_frag[0], a_frag[1], a_frag[2], a_frag[3],
                    b_frag0[0], b_frag0[1],
                    acc0[0], acc0[1], acc0[2], acc0[3]);
            }
        }

        if (k0 + BK < (unsigned)K) {
            CP_WAIT0();
            __syncthreads();
        }

        stage ^= 1;
    }

    // Store results using shared memory staging for coalesced writes
    if (is_compute) {
        float* smDump = reinterpret_cast<float*>(smem_raw);
        
        const int row0 = lane / 4;
        const int row1 = row0 + 8;
        const int col0 = (lane % 4) * 2;
        const int col1 = col0 + 1;

        // Store to shared memory (row-major, stride=8 for BN=8)
        smDump[row0 * 8 + col0] = __uint_as_float(acc0[0]);
        smDump[row0 * 8 + col1] = __uint_as_float(acc0[1]);
        smDump[row1 * 8 + col0] = __uint_as_float(acc0[2]);
        smDump[row1 * 8 + col1] = __uint_as_float(acc0[3]);
        
        __syncwarp();
        
        // Write to global memory - columns in parallel for coalescing
        const int base_r = int(cRow_offset);
        const int base_c = int(cCol_offset);
        const int valid_out_rows = max(0, min(16, M - base_r));
        const int valid_out_cols = max(0, min(8, num_sel - base_c));
        
        if (valid_out_rows > 0 && valid_out_cols > 0) {
            for (int c = lane; c < valid_out_cols; c += 32) {
                const int gc = base_c + c;
                #pragma unroll
                for (int r = 0; r < valid_out_rows; ++r) {
                    const int gr = base_r + r;
                    C[gr * num_sel + gc] = __float2half_rn(smDump[r * 8 + c]);
                }
            }
        }
    }
}

// ============================================================================
// Launch configuration for mma_kernel_v2_swizzled_optimized_bn8
// ============================================================================
constexpr int V2SO8_BM = 16;
constexpr int V2SO8_BN = 8;
constexpr int V2SO8_BK = 128;

inline size_t mma_v2_swizzled_optimized_bn8_smem_bytes() {
    // 2*(A double buffer) + 2*(B double buffer with BN=8)
    return sizeof(__half) * (2*V2SO8_BM*V2SO8_BK + V2SO8_BK*V2SO8_BN*2);
}

// Convenience launcher
inline void launch_mma_v2_swizzled_optimized_bn8(
    const __half* A, const __half* B, __half* C,
    int M, int K, int N, const int* col_indices, int num_sel,
    cudaStream_t stream = 0)
{
    dim3 grid(CEIL_DIV(num_sel, V2SO8_BN), CEIL_DIV(M, V2SO8_BM));
    dim3 block(256);
    size_t smem = mma_v2_swizzled_optimized_bn8_smem_bytes();
    
    mma_kernel_v2_swizzled_optimized_bn8<V2SO8_BM, V2SO8_BN, V2SO8_BK>
        <<<grid, block, smem, stream>>>(A, B, C, M, K, N, col_indices, num_sel);
}

// ============================================================================
// V3 SWIZZLED OPTIMIZED KERNEL: All micro-optimizations applied
// ============================================================================
// Optimizations over V2:
// 1. Cache column indices in shared memory (avoid repeated global loads)
// 2. Use vectorized half2 stores to global memory
// 3. Launch bounds hints for register allocation
// 4. Pre-compute shared memory base addresses
// 5. Explicit bit operations for div/mod by power of 2
// 6. __restrict__ on shared memory pointers
// ============================================================================
template<int BM, int BN, int BK>
__global__ __launch_bounds__(256, 2)
void mma_kernel_v3_swizzled_optimized(
    const __half* __restrict__ A,
    const __half* __restrict__ B, 
    __half* __restrict__ C,
    const int M, const int K, const int N,
    const int* __restrict__ col_indices,
    const int num_sel)
{
    static_assert(BK == 256, "BK must be 256 for bit shift optimization");
    
    unsigned int cRow_offset = blockIdx.y * BM;
    unsigned int cCol_offset = blockIdx.x * BN;
    if (cRow_offset >= (unsigned)M || cCol_offset >= (unsigned)num_sel) return;

    const int valid_cols = min(BN, num_sel - int(cCol_offset));
    if (valid_cols <= 0) return;
    const int valid_rows = min(BM, M - int(cRow_offset));

    unsigned int tid = threadIdx.x;
    unsigned int warp_idx = tid >> 5;  // tid / 32
    unsigned int lane = tid & 31;
    bool is_compute = (warp_idx == 7);

    // Shared memory layout with __restrict__ hints
    extern __shared__ __align__(16) unsigned char smem_raw[];
    __half* __restrict__ As0 = reinterpret_cast<__half*>(smem_raw);
    __half* __restrict__ As1 = reinterpret_cast<__half*>(smem_raw + BM*BK*sizeof(__half));
    __half* __restrict__ Bs0 = reinterpret_cast<__half*>(smem_raw + 2*BM*BK*sizeof(__half));
    __half* __restrict__ Bs1 = reinterpret_cast<__half*>(smem_raw + (2*BM*BK + BK*BN)*sizeof(__half));
    
    // Column index cache - load once, use many times
    int* __restrict__ col_cache = reinterpret_cast<int*>(smem_raw + 2*(BM*BK + BK*BN)*sizeof(__half));
    
    // Cache column indices (only need BN indices)
    if (tid < (unsigned)BN) {
        if (tid < (unsigned)valid_cols) {
            col_cache[tid] = col_indices[cCol_offset + tid];
        } else {
            col_cache[tid] = 0;  // Dummy value for invalid columns
        }
    }
    __syncthreads();

    // Pre-compute shared memory base addresses for faster pointer arithmetic
    const uint32_t As0_smem = static_cast<uint32_t>(__cvta_generic_to_shared(As0));
    const uint32_t As1_smem = static_cast<uint32_t>(__cvta_generic_to_shared(As1));
    const uint32_t Bs0_smem = static_cast<uint32_t>(__cvta_generic_to_shared(Bs0));
    const uint32_t Bs1_smem = static_cast<uint32_t>(__cvta_generic_to_shared(Bs1));

    // MMA accumulators
    uint32_t acc0[4] = {0, 0, 0, 0};
    uint32_t acc1[4] = {0, 0, 0, 0};

    constexpr unsigned VecA = (BM*BK) >> 3;  // / 8
    constexpr unsigned VecB = (BK*BN) >> 3;  // / 8

    // ---------------- Warmup (k0 = 0) ----------------
    #pragma unroll
    for (unsigned vi = tid; vi < VecA; vi += blockDim.x) {
        unsigned h = vi << 3;       // vi * 8
        unsigned r = h >> 8;        // h / BK (BK=256)
        unsigned c = h & 255;       // h % BK
        uint32_t sptr_shared = As0_smem + (r * BK + c) * sizeof(__half);
        if (r < (unsigned)valid_rows) {
            const void* gptr = A + (cRow_offset + r) * K + c;
            CP_ASYNC_CG_16B(sptr_shared, gptr);
        } else {
            *reinterpret_cast<uint4*>(As0 + r*BK + c) = make_uint4(0,0,0,0);
        }
    }

    #pragma unroll
    for (unsigned vi = tid; vi < VecB; vi += blockDim.x) {
        unsigned rs = vi >> 4;      // vi / BN (BN=16)
        unsigned c  = vi & 15;      // vi % BN
        unsigned r  = rs << 3;      // rs * 8
        void* sptr = Bs0 + r + c*BK;
        uint32_t sptr_shared = Bs0_smem + (r + c*BK) * sizeof(__half);
        if (c < (unsigned)valid_cols) {
            unsigned int row = (unsigned int)col_cache[c];
            const void* gptr = B + row * K + r;
            CP_ASYNC_CG_16B(sptr_shared, gptr);
        } else {
            *reinterpret_cast<uint4*>(sptr) = make_uint4(0u,0u,0u,0u);
        }
    }

    CP_COMMIT();
    CP_WAIT0();
    __syncthreads();

    int stage = 0;

    // ---------------- Main K loop ----------------
    for (unsigned k0 = 0; k0 < (unsigned)K; k0 += BK) {
        __half* A_s = (stage == 0 ? As0 : As1);
        __half* B_s = (stage == 0 ? Bs0 : Bs1);
        uint32_t A_smem = (stage == 0 ? As0_smem : As1_smem);
        uint32_t B_smem = (stage == 0 ? Bs0_smem : Bs1_smem);

        // Prefetch next tile
        if (k0 + BK < (unsigned)K) {
            __half* A_sn = (stage == 0 ? As1 : As0);
            __half* B_sn = (stage == 0 ? Bs1 : Bs0);
            uint32_t A_smem_n = (stage == 0 ? As1_smem : As0_smem);
            uint32_t B_smem_n = (stage == 0 ? Bs1_smem : Bs0_smem);

            #pragma unroll
            for (unsigned vi = tid; vi < VecA; vi += blockDim.x) {
                unsigned h = vi << 3;
                unsigned r = h >> 8;
                unsigned c = h & 255;
                uint32_t sptr_shared = A_smem_n + (r * BK + c) * sizeof(__half);
                unsigned gk = k0 + BK + c;
                if (r < (unsigned)valid_rows && gk < (unsigned)K) {
                    const void* gptr = A + (cRow_offset + r) * K + gk;
                    CP_ASYNC_CG_16B(sptr_shared, gptr);
                } else {
                    *reinterpret_cast<uint4*>(A_sn + r*BK + c) = make_uint4(0,0,0,0);
                }
            }

            #pragma unroll
            for (unsigned vi = tid; vi < VecB; vi += blockDim.x) {
                unsigned rs = vi >> 4;
                unsigned c  = vi & 15;
                unsigned r  = rs << 3;
                void* sptr = B_sn + r + c*BK;
                uint32_t sptr_shared = B_smem_n + (r + c*BK) * sizeof(__half);
                if (c < (unsigned)valid_cols) {
                    unsigned int row = (unsigned int)col_cache[c];
                    const void* gptr = B + row * K + (r + k0 + BK);
                    CP_ASYNC_CG_16B(sptr_shared, gptr);
                } else {
                    *reinterpret_cast<uint4*>(sptr) = make_uint4(0u,0u,0u,0u);
                }
            }

            CP_COMMIT();
        }

        // Compute using PTX MMA (only warp 7)
        if (is_compute) {
            #pragma unroll
            for (unsigned ks = 0; ks < (unsigned)BK; ks += 16) {
                // Load A fragment using ldmatrix
                uint32_t a_frag[4];
                {
                    const uint32_t a_ptr = A_smem + ((lane & 15) * BK + ks + (lane >> 4) * 8) * sizeof(__half);
                    ldmatrix_x4(a_frag[0], a_frag[1], a_frag[2], a_frag[3], a_ptr);
                }

                // Load B fragments
                uint32_t b_frag0[2], b_frag1[2];
                {
                    const uint32_t b_ptr0 = B_smem + (ks + ((lane >> 3) & 1) * 8 + (lane & 7) * BK) * sizeof(__half);
                    ldmatrix_x2(b_frag0[0], b_frag0[1], b_ptr0);

                    const uint32_t b_ptr1 = B_smem + (ks + ((lane >> 3) & 1) * 8 + ((lane & 7) + 8) * BK) * sizeof(__half);
                    ldmatrix_x2(b_frag1[0], b_frag1[1], b_ptr1);
                }

                // MMA operations
                mma_m16n8k16_f16_f32(acc0[0], acc0[1], acc0[2], acc0[3],
                    a_frag[0], a_frag[1], a_frag[2], a_frag[3],
                    b_frag0[0], b_frag0[1],
                    acc0[0], acc0[1], acc0[2], acc0[3]);

                mma_m16n8k16_f16_f32(acc1[0], acc1[1], acc1[2], acc1[3],
                    a_frag[0], a_frag[1], a_frag[2], a_frag[3],
                    b_frag1[0], b_frag1[1],
                    acc1[0], acc1[1], acc1[2], acc1[3]);
            }
        }

        if (k0 + BK < (unsigned)K) {
            CP_WAIT0();
            __syncthreads();
        }

        stage ^= 1;
    }

    // Store results using shared memory staging for coalesced writes
    if (is_compute) {
        float* smDump = reinterpret_cast<float*>(smem_raw);
        
        const int row0 = lane >> 2;       // lane / 4
        const int row1 = row0 + 8;
        const int col0 = (lane & 3) << 1; // (lane % 4) * 2
        const int col1 = col0 + 1;

        // Store to shared memory (row-major, stride=16)
        smDump[row0 * 16 + col0] = __uint_as_float(acc0[0]);
        smDump[row0 * 16 + col1] = __uint_as_float(acc0[1]);
        smDump[row1 * 16 + col0] = __uint_as_float(acc0[2]);
        smDump[row1 * 16 + col1] = __uint_as_float(acc0[3]);
        smDump[row0 * 16 + 8 + col0] = __uint_as_float(acc1[0]);
        smDump[row0 * 16 + 8 + col1] = __uint_as_float(acc1[1]);
        smDump[row1 * 16 + 8 + col0] = __uint_as_float(acc1[2]);
        smDump[row1 * 16 + 8 + col1] = __uint_as_float(acc1[3]);
        
        __syncwarp();
        
        // Write to global memory - scalar stores (safe for any num_sel alignment)
        const int base_r = int(cRow_offset);
        const int base_c = int(cCol_offset);
        const int valid_out_rows = min(16, M - base_r);
        const int valid_out_cols = min(16, num_sel - base_c);
        
        if (valid_out_rows > 0 && valid_out_cols > 0) {
            for (int c = lane; c < valid_out_cols; c += 32) {
                const int gc = base_c + c;
                #pragma unroll
                for (int r = 0; r < valid_out_rows; ++r) {
                    const int gr = base_r + r;
                    C[gr * num_sel + gc] = __float2half_rn(smDump[r * 16 + c]);
                }
            }
        }
    }
}

// ============================================================================
// Launch configuration for mma_kernel_v3_swizzled_optimized
// ============================================================================
constexpr int V3SO_BM = 16;
constexpr int V3SO_BN = 16;
constexpr int V3SO_BK = 256;

inline size_t mma_v3_swizzled_optimized_smem_bytes() {
    // A double buffer + B double buffer + col_cache
    return sizeof(__half) * (2*V3SO_BM*V3SO_BK + V3SO_BK*V3SO_BN*2)
         + sizeof(int) * V3SO_BN;
}

// Convenience launcher
inline void launch_mma_v3_swizzled_optimized(
    const __half* A, const __half* B, __half* C,
    int M, int K, int N, const int* col_indices, int num_sel,
    cudaStream_t stream = 0)
{
    dim3 grid(CEIL_DIV(num_sel, V3SO_BN), CEIL_DIV(M, V3SO_BM));
    dim3 block(256);
    size_t smem = mma_v3_swizzled_optimized_smem_bytes();
    
    mma_kernel_v3_swizzled_optimized<V3SO_BM, V3SO_BN, V3SO_BK>
        <<<grid, block, smem, stream>>>(A, B, C, M, K, N, col_indices, num_sel);
}

// ============================================================================
// Convenient launch configurations for wmma_kernel_v2
// ============================================================================

// Config 1: 16x16 output (same as V1!), 8 warps (256 threads), 1 compute warp
// Uses PTX MMA (ldmatrix + mma.sync) for faster fragment loading
// Direct global stores - no shared memory staging for output
constexpr int V2_BM_64 = 16;
constexpr int V2_BN_64 = 16;
constexpr int V2_BK_64 = 256;      // Same as V1!
constexpr int V2_WARPS_M_64 = 1;   // 1x1 compute grid (single tile)
constexpr int V2_WARPS_N_64 = 1;
constexpr int V2_TPW_M_64 = 1;
constexpr int V2_TPW_N_64 = 1;
constexpr int V2_TOTAL_WARPS_64 = 8;  // 8 warps total (256 threads), only 1 computes

inline size_t wmma_v2_smem_bytes_64() {
    return sizeof(__half) * 2 * (V2_BM_64 * V2_BK_64 + V2_BK_64 * V2_BN_64)  // A and B double buffers: 16KB
         + sizeof(int) * V2_BN_64;                                            // col_cache: 64B
    // Total: ~16KB - no warp scratch needed (direct stores)
}

// Config 2: 64x64 output, 8 total warps, 8 compute warps (2x4), each does 2x1 tiles  
// BK=128 for larger output with reasonable shared memory
constexpr int V2_BM_128 = 64;
constexpr int V2_BN_128 = 64;
constexpr int V2_BK_128 = 128;
constexpr int V2_WARPS_M_128 = 2;
constexpr int V2_WARPS_N_128 = 4;
constexpr int V2_TPW_M_128 = 2;
constexpr int V2_TPW_N_128 = 1;
constexpr int V2_TOTAL_WARPS_128 = 8;

inline size_t wmma_v2_smem_bytes_128() {
    return sizeof(__half) * 2 * (V2_BM_128 * V2_BK_128 + V2_BK_128 * V2_BN_128)
         + sizeof(int) * V2_BN_128
         + sizeof(float) * 16 * 16 * V2_TOTAL_WARPS_128;
}

// ============================================================================
// Convenient launch configurations for mma_kernel_v2_swizzled
// ============================================================================
// Same configurations as V2 - the swizzled kernel uses identical shared memory
// sizes, just with a different internal layout for bank conflict-free access.

// Config 1: 16x16 output, 8 warps (256 threads), 1 compute warp - SWIZZLED
constexpr int V2S_BM_64 = 16;
constexpr int V2S_BN_64 = 16;
constexpr int V2S_BK_64 = 256;
constexpr int V2S_WARPS_M_64 = 1;
constexpr int V2S_WARPS_N_64 = 1;
constexpr int V2S_TPW_M_64 = 1;
constexpr int V2S_TPW_N_64 = 1;
constexpr int V2S_TOTAL_WARPS_64 = 8;

inline size_t wmma_v2_swizzled_smem_bytes_64() {
    return sizeof(__half) * 2 * (V2S_BM_64 * V2S_BK_64 + V2S_BK_64 * V2S_BN_64)
         + sizeof(int) * V2S_BN_64;
}

// Convenience launcher for V2 Swizzled (16x16 tile config)
inline void launch_wmma_v2_swizzled_16x16(
    const __half* A, const __half* B, __half* C,
    int M, int K, int N, const int* col_indices, int num_sel,
    cudaStream_t stream = 0)
{
    dim3 grid((num_sel + V2S_BN_64 - 1) / V2S_BN_64, (M + V2S_BM_64 - 1) / V2S_BM_64);
    dim3 block(V2S_TOTAL_WARPS_64 * 32);  // 256 threads
    size_t smem = wmma_v2_swizzled_smem_bytes_64();
    
    mma_kernel_v2_swizzled<V2S_BM_64, V2S_BN_64, V2S_BK_64, 
                           V2S_WARPS_M_64, V2S_WARPS_N_64,
                           V2S_TPW_M_64, V2S_TPW_N_64, V2S_TOTAL_WARPS_64>
        <<<grid, block, smem, stream>>>(A, B, C, M, K, N, col_indices, num_sel);
}

// ============================================================================
// PTX MMA HELPER FUNCTIONS
// ============================================================================

// PTX MMA instruction wrapper for m16n8k16 (FP16 -> FP32)
// Computes D = A * B + C where A is 16x16, B is 16x8, output is 16x8
__device__ __forceinline__ void mma_m16n8k16_f16_f32_v1(
    uint32_t& d0, uint32_t& d1, uint32_t& d2, uint32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(c0), "r"(c1), "r"(c2), "r"(c3));
}

// Load 128 bits (8 halves) from shared memory into 4 registers (for A matrix, 16x16)
__device__ __forceinline__ void ldmatrix_x4_v1(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
    uint32_t smem_ptr)
{
    asm volatile(
        "ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_ptr));
}

// Load 64 bits (4 halves) from shared memory into 2 registers (for B matrix, 16x8)
__device__ __forceinline__ void ldmatrix_x2_v1(
    uint32_t& r0, uint32_t& r1,
    uint32_t smem_ptr)
{
    asm volatile(
        "ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(smem_ptr));
}

// Transposed version for B matrix (col-major)
__device__ __forceinline__ void ldmatrix_x2_trans_v1(
    uint32_t& r0, uint32_t& r1,
    uint32_t smem_ptr)
{
    asm volatile(
        "ldmatrix.sync.aligned.x2.trans.m8n8.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(smem_ptr));
}

// Transposed load of 128 bits (8 halves) from shared memory into 4 registers.
// Useful for row-major A operands when using mma.m16n8k16.row.col.
__device__ __forceinline__ void ldmatrix_x4_trans_v1(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
    uint32_t smem_ptr)
{
    asm volatile(
        "ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_ptr));
}

// ============================================================================
// MMA V1 TAIL OPTIMIZED KERNEL - Direct PTX MMA replacement for wmma_kernel_v1_tail
// ============================================================================
// Same structure as wmma_kernel_v1_tail: BM=16, BN=16, BK=256, 8 warps, warp 7 computes
// Optimizations:
// - Uses ldmatrix for efficient fragment loading  
// - Unrolled inner loop without software pipelining (simpler, less register pressure)
// - Direct global memory stores (no shared memory staging)
template<const int BM, const int BN, const int BK, const int WM, const int WN>
__global__ void mma_kernel_v1_tail_optimized(const __half* A, const __half* B, __half* C,
                                              const int M, const int K, const int N,
                                              const int* __restrict__ col_indices,
                                              int num_sel) {
    unsigned int cRow_offset = blockIdx.y * BM;
    unsigned int cCol_offset = blockIdx.x * BN;
    if (cRow_offset >= (unsigned)M || cCol_offset >= (unsigned)num_sel) return;

    const int valid_cols = max(0, min(BN, num_sel - int(cCol_offset)));
    if (valid_cols <= 0) return;
    const int valid_rows = max(0, min(BM, M - int(cRow_offset)));

    unsigned int tid = threadIdx.x;
    unsigned int warp_idx = tid / 32;
    unsigned int lane = tid & 31;
    bool is_compute = (warp_idx == 7);

    // Same shared memory layout as WMMA kernel
    extern __shared__ __align__(16) unsigned char smem_raw[];
    __half* As0 = reinterpret_cast<__half*>(smem_raw);
    __half* As1 = reinterpret_cast<__half*>(smem_raw + BM*BK*sizeof(__half));
    __half* Bs0 = reinterpret_cast<__half*>(smem_raw + 2*BM*BK*sizeof(__half));
    __half* Bs1 = reinterpret_cast<__half*>(smem_raw + (2*BM*BK + BK*BN)*sizeof(__half));

    // MMA accumulators in registers (8 floats for 16x16 output = 2 x 16x8 tiles)
    uint32_t acc0[4] = {0, 0, 0, 0};  // subtile 0 (cols 0-7)
    uint32_t acc1[4] = {0, 0, 0, 0};  // subtile 1 (cols 8-15)

    const unsigned VecA = (BM*BK) / 8;
    const unsigned VecB = (BK*BN) / 8;

    // ---------------- Warmup (k0 = 0) ----------------
    #pragma unroll
    for (unsigned vi = tid; vi < VecA; vi += blockDim.x) {
        unsigned h = vi * 8;
        unsigned r = h / BK;
        unsigned c = h % BK;
        void* sptr = As0 + r*BK + c;
        uint32_t sptr_shared = static_cast<uint32_t>(__cvta_generic_to_shared(sptr));
        if (r < (unsigned)valid_rows) {
            const void* gptr = A + (cRow_offset + r)*K + c;
            CP_ASYNC_CG_16B(sptr_shared, gptr);
        } else {
            *reinterpret_cast<uint4*>(sptr) = make_uint4(0,0,0,0);
        }
    }

    #pragma unroll
    for (unsigned vi = tid; vi < VecB; vi += blockDim.x) {
        unsigned rs = vi / BN;
        unsigned c  = vi % BN;
        unsigned r  = rs * 8;
        void* sptr = (void*)(Bs0 + r + c*BK);
        if (c < (unsigned)valid_cols) {
            int idx = int(cCol_offset) + int(c);
            unsigned int row = (unsigned int)col_indices[idx];
            const void* gptr = (const void*)(B + row * K + r);
            uint32_t sptr_shared = static_cast<uint32_t>(__cvta_generic_to_shared(sptr));
            CP_ASYNC_CG_16B(sptr_shared, gptr);
        } else {
            *reinterpret_cast<uint4*>(sptr) = make_uint4(0u,0u,0u,0u);
        }
    }

    CP_COMMIT();
    CP_WAIT0();
    __syncthreads();

    int stage = 0;

    // ---------------- Main K loop ----------------
    for (unsigned k0 = 0; k0 < (unsigned)K; k0 += BK) {
        __half* A_s = (stage == 0 ? As0 : As1);
        __half* B_s = (stage == 0 ? Bs0 : Bs1);

        // Prefetch next tile
        if (k0 + BK < (unsigned)K) {
            __half* A_sn = (stage == 0 ? As1 : As0);
            __half* B_sn = (stage == 0 ? Bs1 : Bs0);

            #pragma unroll
            for (unsigned vi = tid; vi < VecA; vi += blockDim.x) {
                unsigned h = vi * 8;
                unsigned r = h / BK;
                unsigned c = h % BK;
                void* sptr = (void*)(A_sn + r*BK + c);
                uint32_t sptr_shared = static_cast<uint32_t>(__cvta_generic_to_shared(sptr));
                unsigned gk = k0 + BK + c;
                if (r < (unsigned)valid_rows && gk < (unsigned)K) {
                    const void* gptr = (const void*)(A + (cRow_offset + r)*K + gk);
                    CP_ASYNC_CG_16B(sptr_shared, gptr);
                } else {
                    *reinterpret_cast<uint4*>(sptr) = make_uint4(0,0,0,0);
                }
            }

            #pragma unroll
            for (unsigned vi = tid; vi < VecB; vi += blockDim.x) {
                unsigned rs = vi / BN;
                unsigned c  = vi % BN;
                unsigned r  = rs * 8;
                void* sptr = (void*)(B_sn + r + c*BK);
                if (c < (unsigned)valid_cols) {
                    int idx = int(cCol_offset) + int(c);
                    unsigned int row = (unsigned int)col_indices[idx];
                    const void* gptr = (const void*)(B + row * K + (r + k0 + BK));
                    uint32_t sptr_shared = static_cast<uint32_t>(__cvta_generic_to_shared(sptr));
                    CP_ASYNC_CG_16B(sptr_shared, gptr);
                } else {
                    *reinterpret_cast<uint4*>(sptr) = make_uint4(0u,0u,0u,0u);
                }
            }

            CP_COMMIT();
        }

        // Compute using PTX MMA
        if (is_compute) {
            #pragma unroll
            for (unsigned ks = 0; ks < (unsigned)BK; ks += 16) {
                // Load A fragment using ldmatrix
                uint32_t a_frag[4];
                {
                    const uint32_t a_ptr = static_cast<uint32_t>(
                        __cvta_generic_to_shared(A_s + (lane % 16) * BK + ks + (lane / 16) * 8));
                    ldmatrix_x4_v1(a_frag[0], a_frag[1], a_frag[2], a_frag[3], a_ptr);
                }

                // Load B fragments using ldmatrix
                uint32_t b_frag0[2], b_frag1[2];
                {
                    const uint32_t b_ptr0 = static_cast<uint32_t>(
                        __cvta_generic_to_shared(B_s + ks + ((lane / 8) % 2) * 8 + (lane % 8) * BK));
                    ldmatrix_x2_v1(b_frag0[0], b_frag0[1], b_ptr0);
                    
                    const uint32_t b_ptr1 = static_cast<uint32_t>(
                        __cvta_generic_to_shared(B_s + ks + ((lane / 8) % 2) * 8 + ((lane % 8) + 8) * BK));
                    ldmatrix_x2_v1(b_frag1[0], b_frag1[1], b_ptr1);
                }

                // MMA for subtile 0 (cols 0-7)
                mma_m16n8k16_f16_f32_v1(acc0[0], acc0[1], acc0[2], acc0[3],
                    a_frag[0], a_frag[1], a_frag[2], a_frag[3],
                    b_frag0[0], b_frag0[1],
                    acc0[0], acc0[1], acc0[2], acc0[3]);

                // MMA for subtile 1 (cols 8-15)
                mma_m16n8k16_f16_f32_v1(acc1[0], acc1[1], acc1[2], acc1[3],
                    a_frag[0], a_frag[1], a_frag[2], a_frag[3],
                    b_frag1[0], b_frag1[1],
                    acc1[0], acc1[1], acc1[2], acc1[3]);
            }
        }

        if (k0 + BK < (unsigned)K) {
            CP_WAIT0();
            __syncthreads();
        }

        stage ^= 1;
    }

    // Store results with bounds checking
    if (is_compute) {
        const int row0 = lane / 4;
        const int row1 = row0 + 8;
        const int col0 = (lane % 4) * 2;
        const int col1 = col0 + 1;
        
        // Convert accumulators back to float for store
        float f0_0 = __uint_as_float(acc0[0]);
        float f0_1 = __uint_as_float(acc0[1]);
        float f0_2 = __uint_as_float(acc0[2]);
        float f0_3 = __uint_as_float(acc0[3]);
        float f1_0 = __uint_as_float(acc1[0]);
        float f1_1 = __uint_as_float(acc1[1]);
        float f1_2 = __uint_as_float(acc1[2]);
        float f1_3 = __uint_as_float(acc1[3]);
        
        // Write subtile 0 (cols 0-7)
        int gr0 = int(cRow_offset) + row0;
        int gr1 = int(cRow_offset) + row1;
        int gc0 = int(cCol_offset) + col0;
        int gc1 = int(cCol_offset) + col1;
        
        if (gr0 < M && gc0 < num_sel) C[gr0 * num_sel + gc0] = __float2half_rn(f0_0);
        if (gr0 < M && gc1 < num_sel) C[gr0 * num_sel + gc1] = __float2half_rn(f0_1);
        if (gr1 < M && gc0 < num_sel) C[gr1 * num_sel + gc0] = __float2half_rn(f0_2);
        if (gr1 < M && gc1 < num_sel) C[gr1 * num_sel + gc1] = __float2half_rn(f0_3);
        
        // Write subtile 1 (cols 8-15)
        gc0 = int(cCol_offset) + 8 + col0;
        gc1 = int(cCol_offset) + 8 + col1;
        
        if (gr0 < M && gc0 < num_sel) C[gr0 * num_sel + gc0] = __float2half_rn(f1_0);
        if (gr0 < M && gc1 < num_sel) C[gr0 * num_sel + gc1] = __float2half_rn(f1_1);
        if (gr1 < M && gc0 < num_sel) C[gr1 * num_sel + gc0] = __float2half_rn(f1_2);
        if (gr1 < M && gc1 < num_sel) C[gr1 * num_sel + gc1] = __float2half_rn(f1_3);
    }
}

// ============================================================================
// MMA V1 TAIL KERNEL - PTX MMA version of wmma_kernel_v1_tail
// ============================================================================
// Uses mma.sync.aligned.m16n8k16 for 16x8 output tiles
// Two MMA ops cover a 16x16 output tile (same as WMMA)
//
// Shared memory layout with padding to avoid bank conflicts:
// - A: row-major [BM][BK + PAD_A] where PAD_A avoids conflicts on ldmatrix
// - B: column-major [BK + PAD_B][BN] where PAD_B avoids conflicts on ldmatrix
template<const int BM, const int BN, const int BK, const int WM, const int WN>
__global__ void mma_kernel_v1_tail(const __half* A, const __half* B, __half* C,
                                   const int M, const int K, const int N,
                                   const int* __restrict__ col_indices,
                                   int num_sel) {
    // Use same shared memory layout as WMMA kernel (no padding)
    // This kernel uses PTX mma.m16n8k16 but with manual register loading
    // to avoid complex ldmatrix thread mapping issues
    
    unsigned int cRow_offset = blockIdx.y * BM;
    unsigned int cCol_offset = blockIdx.x * BN;
    if (cRow_offset >= (unsigned)M || cCol_offset >= (unsigned)num_sel) return;

    const int valid_cols = max(0, min(BN, num_sel - int(cCol_offset)));
    if (valid_cols <= 0) return;
    const int valid_rows = max(0, min(BM, M - int(cRow_offset)));

    unsigned int tid = threadIdx.x;
    unsigned int warp_idx = tid / 32;
    unsigned int lane = tid & 31;
    bool is_compute = (warp_idx == 7);

    // Same shared memory layout as WMMA kernel (no padding)
    extern __shared__ __align__(16) unsigned char smem_raw[];
    __half* As0 = reinterpret_cast<__half*>(smem_raw);
    __half* As1 = reinterpret_cast<__half*>(smem_raw + BM*BK*sizeof(__half));
    __half* Bs0 = reinterpret_cast<__half*>(smem_raw + 2*BM*BK*sizeof(__half));
    __half* Bs1 = reinterpret_cast<__half*>(smem_raw + (2*BM*BK + BK*BN)*sizeof(__half));

    // MMA accumulators: 4 floats per 16x8 tile, need 2 tiles for 16x16 output
    float acc[2][4];
    #pragma unroll
    for (int t = 0; t < 2; ++t) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            acc[t][i] = 0.0f;
        }
    }

    const unsigned VecA = (BM*BK) / 8;
    const unsigned VecB = (BK*BN) / 8;

    // ---------------- Warmup (k0 = 0) ----------------
    // Load A tile (same as WMMA kernel)
    #pragma unroll
    for (unsigned vi = tid; vi < VecA; vi += blockDim.x) {
        unsigned h = vi * 8;
        unsigned r = h / BK;
        unsigned c = h % BK;
        void* sptr = As0 + r*BK + c;
        uint32_t sptr_shared = static_cast<uint32_t>(__cvta_generic_to_shared(sptr));
        if (r < (unsigned)valid_rows) {
            const void* gptr = A + (cRow_offset + r)*K + c;
            CP_ASYNC_CG_16B(sptr_shared, gptr);
        } else {
            *reinterpret_cast<uint4*>(sptr) = make_uint4(0,0,0,0);
        }
    }

    // Load B tile (same as WMMA kernel - column-major in shared memory)
    #pragma unroll
    for (unsigned vi = tid; vi < VecB; vi += blockDim.x) {
        unsigned rs = vi / BN;
        unsigned c  = vi % BN;
        unsigned r  = rs * 8;
        void* sptr = (void*)(Bs0 + r + c*BK);
        if (c < (unsigned)valid_cols) {
            int idx = int(cCol_offset) + int(c);
            unsigned int row = (unsigned int)col_indices[idx];
            const void* gptr = (const void*)(B + row * K + r);
            uint32_t sptr_shared = static_cast<uint32_t>(__cvta_generic_to_shared(sptr));
            CP_ASYNC_CG_16B(sptr_shared, gptr);
        } else {
            *reinterpret_cast<uint4*>(sptr) = make_uint4(0u,0u,0u,0u);
        }
    }

    CP_COMMIT();
    CP_WAIT0();
    __syncthreads();

    int stage = 0;

    // ---------------- Main K loop ----------------
    for (unsigned k0 = 0; k0 < (unsigned)K; k0 += BK) {
        __half* A_s = (stage == 0 ? As0 : As1);
        __half* B_s = (stage == 0 ? Bs0 : Bs1);

        // Prefetch next tile
        if (k0 + BK < (unsigned)K) {
            __half* A_sn = (stage == 0 ? As1 : As0);
            __half* B_sn = (stage == 0 ? Bs1 : Bs0);

            // Load A next
            #pragma unroll
            for (unsigned vi = tid; vi < VecA; vi += blockDim.x) {
                unsigned h = vi * 8;
                unsigned r = h / BK;
                unsigned c = h % BK;
                void* sptr = (void*)(A_sn + r*BK + c);
                uint32_t sptr_shared = static_cast<uint32_t>(__cvta_generic_to_shared(sptr));
                unsigned gk = k0 + BK + c;
                if (r < (unsigned)valid_rows && gk < (unsigned)K) {
                    const void* gptr = (const void*)(A + (cRow_offset + r)*K + gk);
                    CP_ASYNC_CG_16B(sptr_shared, gptr);
                } else {
                    *reinterpret_cast<uint4*>(sptr) = make_uint4(0,0,0,0);
                }
            }

            // Load B next
            #pragma unroll
            for (unsigned vi = tid; vi < VecB; vi += blockDim.x) {
                unsigned rs = vi / BN;
                unsigned c  = vi % BN;
                unsigned r  = rs * 8;
                void* sptr = (void*)(B_sn + r + c*BK);
                if (c < (unsigned)valid_cols) {
                    int idx = int(cCol_offset) + int(c);
                    unsigned int row = (unsigned int)col_indices[idx];
                    const void* gptr = (const void*)(B + row * K + (r + k0 + BK));
                    uint32_t sptr_shared = static_cast<uint32_t>(__cvta_generic_to_shared(sptr));
                    CP_ASYNC_CG_16B(sptr_shared, gptr);
                } else {
                    *reinterpret_cast<uint4*>(sptr) = make_uint4(0u,0u,0u,0u);
                }
            }

            CP_COMMIT();
        }

        // Compute using PTX MMA
        if (is_compute) {
            #pragma unroll
            for (unsigned ks = 0; ks < (unsigned)BK; ks += 16) {
                #if 0  // Old manual fragment packing (kept for reference, was incorrect)
                // ============================================================
                // Manually load A fragment for mma.m16n8k16
                // A is 16x16, row-major in shared memory with stride BK
                // Fragment layout for mma.m16n8k16 matrix A:
                //   Each thread holds 8 half values packed into 4 registers
                //   Thread mapping (for row-major A):
                //     group = lane / 4 (0-7)
                //     subgroup = lane % 4 (0-3)
                //     row_base = (group % 2) * 8
                //     Each thread owns rows: row_base + (group/2)*1 and similar patterns
                // 
                // Simplified approach: load elements based on documented layout
                // For m16n8k16, thread t holds:
                //   A[row0, k0:k0+2], A[row0, k8:k8+2], A[row1, k0:k0+2], A[row1, k8:k8+2]
                //   where row0 = (t % 16), row1 = row0 + 8 (but only 16 rows, so wrap)
                // ============================================================
                
                // Load A fragment using correct mma.m16n8k16 thread mapping
                // Each thread loads from two rows, each with two k-offsets
                uint32_t a_frag[4];
                {
                    int row0 = lane % 8;  // rows 0-7 for group 0, or rows 8-15 for group 1
                    int row_offset = (lane / 16) * 8;  // 0 for lanes 0-15, 8 for lanes 16-31
                    int row = row0 + row_offset;
                    int k_group = (lane / 8) % 2;  // 0 or 1, selects k-offset
                    int k_offset = k_group * 8;
                    
                    // Load 8 consecutive halves (4 registers = 128 bits)
                    // A is row-major: A_s[row * BK + col]
                    // We need elements at: (row, ks+k_offset) to (row, ks+k_offset+7)
                    // But mma fragment needs specific interleaving...
                    
                    // Alternative: use a simpler per-thread mapping that works
                    // For mma.m16n8k16.row.col, A matrix fragment:
                    //   Register a0 contains A[r0,k0] and A[r0,k1] packed as half2
                    //   Register a1 contains A[r1,k0] and A[r1,k1] packed as half2
                    //   etc. for a2, a3
                    // Thread-to-element mapping for A (16x16, row-major):
                    //   t % 4 selects k pair: 0->k0-1, 1->k2-3, 2->k4-5, 3->k6-7
                    //   (t / 4) % 8 selects row in first 8: rows 0-7
                    //   t / 32 not applicable (warp is 32 threads)
                    //   Second 8 rows: add 8 to row
                    //   Second k-group (k8-15): covered by a2,a3
                    
                    int t = lane;
                    int k_pair = t % 4;  // 0,1,2,3 -> k pairs (0-1,2-3,4-5,6-7)
                    int row_in_group = (t / 4) % 8;  // 0-7
                    
                    // First 8 rows, first 8 k columns
                    __half2 a00 = *reinterpret_cast<const __half2*>(A_s + (row_in_group) * BK + ks + k_pair * 2);
                    // Second 8 rows, first 8 k columns
                    __half2 a01 = *reinterpret_cast<const __half2*>(A_s + (row_in_group + 8) * BK + ks + k_pair * 2);
                    // First 8 rows, second 8 k columns
                    __half2 a10 = *reinterpret_cast<const __half2*>(A_s + (row_in_group) * BK + ks + 8 + k_pair * 2);
                    // Second 8 rows, second 8 k columns
                    __half2 a11 = *reinterpret_cast<const __half2*>(A_s + (row_in_group + 8) * BK + ks + 8 + k_pair * 2);
                    
                    a_frag[0] = *reinterpret_cast<uint32_t*>(&a00);
                    a_frag[1] = *reinterpret_cast<uint32_t*>(&a01);
                    a_frag[2] = *reinterpret_cast<uint32_t*>(&a10);
                    a_frag[3] = *reinterpret_cast<uint32_t*>(&a11);
                }

                // ============================================================
                // Load B fragments for two 16x8 tiles
                // B is 16x8 for each mma, stored column-major: B_s[k + col * BK]
                // Fragment layout for mma.m16n8k16 matrix B:
                //   Each thread holds 4 half values packed into 2 registers
                // ============================================================
                uint32_t b_frag0[2]; // First 16x8 (output cols 0-7)
                uint32_t b_frag1[2]; // Second 16x8 (output cols 8-15)
                {
                    // For B (16x8, column-major), thread mapping:
                    //   t % 4 selects column pair: 0->c0-1, 1->c2-3, 2->c4-5, 3->c6-7
                    //   (t / 4) % 8 selects k row in first 8: k0-7
                    //   Second k group (k8-15) covered by b1 register
                    
                    int t = lane;
                    int col_pair = t % 4;  // 0,1,2,3 -> col pairs (0-1,2-3,4-5,6-7)
                    int k_in_group = (t / 4) % 8;  // 0-7
                    
                    // First 16x8 tile (output columns 0-7)
                    // B_s is column-major: B_s[k + col * BK]
                    // Load from column (col_pair*2) and (col_pair*2+1), k rows k_in_group and k_in_group+8
                    int col0 = col_pair * 2;
                    int col1 = col_pair * 2 + 1;
                    
                    // For k_in_group (first 8 k rows): one half from each of 2 columns
                    __half b00_v0 = B_s[(ks + k_in_group) + col0 * BK];
                    __half b00_v1 = B_s[(ks + k_in_group) + col1 * BK];
                    __half2 b00 = __halves2half2(b00_v0, b00_v1);
                    
                    // For k_in_group + 8 (second 8 k rows)
                    __half b01_v0 = B_s[(ks + k_in_group + 8) + col0 * BK];
                    __half b01_v1 = B_s[(ks + k_in_group + 8) + col1 * BK];
                    __half2 b01 = __halves2half2(b01_v0, b01_v1);
                    
                    b_frag0[0] = *reinterpret_cast<uint32_t*>(&b00);
                    b_frag0[1] = *reinterpret_cast<uint32_t*>(&b01);
                    
                    // Second 16x8 tile (output columns 8-15)
                    int col0_2 = 8 + col_pair * 2;
                    int col1_2 = 8 + col_pair * 2 + 1;
                    
                    __half b10_v0 = B_s[(ks + k_in_group) + col0_2 * BK];
                    __half b10_v1 = B_s[(ks + k_in_group) + col1_2 * BK];
                    __half2 b10 = __halves2half2(b10_v0, b10_v1);
                    
                    __half b11_v0 = B_s[(ks + k_in_group + 8) + col0_2 * BK];
                    __half b11_v1 = B_s[(ks + k_in_group + 8) + col1_2 * BK];
                    __half2 b11 = __halves2half2(b11_v0, b11_v1);
                    
                    b_frag1[0] = *reinterpret_cast<uint32_t*>(&b10);
                    b_frag1[1] = *reinterpret_cast<uint32_t*>(&b11);
                }
#endif

                // Load A fragment (row-major) using ldmatrix for correct lane mapping
                uint32_t a_frag[4];
                {
                    const uint32_t a_ptr = static_cast<uint32_t>(
                        __cvta_generic_to_shared(A_s + (lane % 16) * BK + ks + (lane / 16) * 8));
                    ldmatrix_x4_v1(a_frag[0], a_frag[1], a_frag[2], a_frag[3], a_ptr);
                }

                // Load B fragments (column-major) for two 16x8 tiles
                // Using ldmatrix.x2 (no trans) with column mapping for correct alignment
                uint32_t b_frag0[2]; // First 16x8 (output cols 0-7)
                uint32_t b_frag1[2]; // Second 16x8 (output cols 8-15)
                {
                    // T0-7: Cols 0-7 (k=0-7). T8-15: Cols 0-7 (k=8-15).
                    const uint32_t b_ptr0 = static_cast<uint32_t>(
                        __cvta_generic_to_shared(B_s + ks + ((lane / 8) % 2) * 8 + (lane % 8) * BK));
                    ldmatrix_x2_v1(b_frag0[0], b_frag0[1], b_ptr0);

                    // T0-7: Cols 8-15 (k=0-7). T8-15: Cols 8-15 (k=8-15).
                    const uint32_t b_ptr1 = static_cast<uint32_t>(
                        __cvta_generic_to_shared(B_s + ks + ((lane / 8) % 2) * 8 + ((lane % 8) + 8) * BK));
                    ldmatrix_x2_v1(b_frag1[0], b_frag1[1], b_ptr1);
                }

                // MMA for first 16x8 output tile (cols 0-7)
                {
                    uint32_t d[4];
                    d[0] = __float_as_uint(acc[0][0]);
                    d[1] = __float_as_uint(acc[0][1]);
                    d[2] = __float_as_uint(acc[0][2]);
                    d[3] = __float_as_uint(acc[0][3]);
                    
                    mma_m16n8k16_f16_f32_v1(d[0], d[1], d[2], d[3],
                        a_frag[0], a_frag[1], a_frag[2], a_frag[3],
                        b_frag0[0], b_frag0[1],
                        d[0], d[1], d[2], d[3]);
                    
                    acc[0][0] = __uint_as_float(d[0]);
                    acc[0][1] = __uint_as_float(d[1]);
                    acc[0][2] = __uint_as_float(d[2]);
                    acc[0][3] = __uint_as_float(d[3]);
                }

                // MMA for second 16x8 output tile (cols 8-15)
                {
                    uint32_t d[4];
                    d[0] = __float_as_uint(acc[1][0]);
                    d[1] = __float_as_uint(acc[1][1]);
                    d[2] = __float_as_uint(acc[1][2]);
                    d[3] = __float_as_uint(acc[1][3]);
                    
                    mma_m16n8k16_f16_f32_v1(d[0], d[1], d[2], d[3],
                        a_frag[0], a_frag[1], a_frag[2], a_frag[3],
                        b_frag1[0], b_frag1[1],
                        d[0], d[1], d[2], d[3]);
                    
                    acc[1][0] = __uint_as_float(d[0]);
                    acc[1][1] = __uint_as_float(d[1]);
                    acc[1][2] = __uint_as_float(d[2]);
                    acc[1][3] = __uint_as_float(d[3]);
                }
            }
        }

        if (k0 + BK < (unsigned)K) {
            CP_WAIT0();
            __syncthreads();
        }

        stage ^= 1;
    }

    // Store results with bounds checking
    if (is_compute) {
        // MMA output layout for m16n8k16:
        // Each thread holds 2x2 elements distributed across the 16x8 tile
        // Thread (lane) owns elements at:
        //   Row: (lane / 4) and (lane / 4) + 8
        //   Col: (lane % 4) * 2 and (lane % 4) * 2 + 1
        
        const int row0 = lane / 4;
        const int row1 = row0 + 8;
        const int col0 = (lane % 4) * 2;
        const int col1 = col0 + 1;
        
        // Write both 16x8 tiles
        #pragma unroll
        for (int tile = 0; tile < 2; ++tile) {
            int col_base = tile * 8;
            float v0 = acc[tile][0];  // (row0, col0)
            float v1 = acc[tile][1];  // (row0, col1)
            float v2 = acc[tile][2];  // (row1, col0)
            float v3 = acc[tile][3];  // (row1, col1)
            
            // Write with bounds checking
            int gr0 = int(cRow_offset) + row0;
            int gr1 = int(cRow_offset) + row1;
            int gc0 = int(cCol_offset) + col_base + col0;
            int gc1 = int(cCol_offset) + col_base + col1;
            
            if (gr0 < M && gc0 < num_sel) {
                C[gr0 * num_sel + gc0] = __float2half_rn(v0);
            }
            if (gr0 < M && gc1 < num_sel) {
                C[gr0 * num_sel + gc1] = __float2half_rn(v1);
            }
            if (gr1 < M && gc0 < num_sel) {
                C[gr1 * num_sel + gc0] = __float2half_rn(v2);
            }
            if (gr1 < M && gc1 < num_sel) {
                C[gr1 * num_sel + gc1] = __float2half_rn(v3);
            }
        }
    }
}

// Helper to compute shared memory size for mma_kernel_v1_tail
template<int BM, int BN, int BK>
inline size_t mma_v1_smem_bytes() {
    constexpr int PAD_A = 8;
    constexpr int PAD_B = 8;
    constexpr int A_STRIDE = BK + PAD_A;
    constexpr int B_STRIDE = BK + PAD_B;
    return sizeof(__half) * (2 * BM * A_STRIDE + 2 * B_STRIDE * BN);
}


// ============================================================================
// ORIGINAL V1 KERNEL (kept for reference/comparison)
// ============================================================================

// Tail-safe v1 (no truncation or padding)
template<const int BM, const int BN, const int BK, const int WM, const int WN>
__global__ void wmma_kernel_v1_tail(const __half* A, const __half* B, __half* C,
                                    const int M, const int K, const int N,
                                    const int* __restrict__ col_indices,
                                    int num_sel) {
    unsigned int cRow_offset = blockIdx.y * BM;
    unsigned int cCol_offset = blockIdx.x * BN;
    if (cRow_offset >= (unsigned)M || cCol_offset >= (unsigned)num_sel) return;

    // How many columns in this tile are valid?
    const int valid_cols = max(0, min(BN, num_sel - int(cCol_offset)));
    if (valid_cols <= 0) return;
    const int valid_rows = max(0, min(BM, M - int(cRow_offset)));

    unsigned int tid = threadIdx.x;
    unsigned int warp_idx = tid / 32;
    bool is_compute = (warp_idx == 7);     // same as your v1
    unsigned int warp_m = 0, warp_n = 0;   // same as your v1

    const unsigned int STRIDE_M = max(1, BM / (WMMA_M * WM));
    const unsigned int STRIDE_N = max(1, BN / (WMMA_N * WN));

    extern __shared__ __align__(16) unsigned char smem_raw[];
    __half* As0  = reinterpret_cast<__half*>(smem_raw);
    __half* As1  = reinterpret_cast<__half*>(smem_raw + BM*BK*sizeof(__half));
    __half* Bs0  = reinterpret_cast<__half*>(smem_raw + 2*BM*BK*sizeof(__half));
    __half* Bs1  = reinterpret_cast<__half*>(smem_raw + (2*BM*BK + BK*BN)*sizeof(__half));
    float*  smDump = reinterpret_cast<float*>(smem_raw + 2*(BM*BK + BK*BN)*sizeof(__half));

    // Accumulators / fragments
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> c00;
    nvcuda::wmma::fill_fragment(c00, 0.0f);

    nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, __half, nvcuda::wmma::row_major> a0;
    nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, __half, nvcuda::wmma::col_major> b0;

    const unsigned VecA = (BM*BK) / 8;
    const unsigned VecB = (BK*BN) / 8;

    // ---------------- Warmup (k0 = 0) ----------------

    // A: always in-bounds
    #pragma unroll
    for (unsigned vi = tid; vi < VecA; vi += blockDim.x) {
        unsigned h = vi * 8;
        unsigned r = h / BK;         // 0..BM-1 (or beyond)
        unsigned c = h % BK;
        void* sptr = As0 + r*BK + c;
        uint32_t sptr_shared = static_cast<uint32_t>(__cvta_generic_to_shared(sptr));
        if (r < (unsigned)valid_rows) {
          const void* gptr = A + (cRow_offset + r)*K + c;
          CP_ASYNC_CG_16B(sptr_shared, gptr);
        } else {
          *reinterpret_cast<uint4*>(sptr) = make_uint4(0,0,0,0);
        }
      }

    // B: mask tail columns
    #pragma unroll
    for (unsigned vi = tid; vi < VecB; vi += blockDim.x) {
        unsigned rs = vi / BN;
        unsigned c  = vi % BN;
        unsigned r  = rs * 8;

        void* sptr = (void*)(Bs0 + r + c*BK);
        if (c < (unsigned)valid_cols) {
            int idx = int(cCol_offset) + int(c);
            unsigned int row = (unsigned int)col_indices[idx];  // now guaranteed in-range
            const void* gptr = (const void*)(B + row * K + r);
            uint32_t sptr_shared = static_cast<uint32_t>(__cvta_generic_to_shared(sptr));
            CP_ASYNC_CG_16B(sptr_shared, gptr);
        } else {
            // zero-fill the out-of-range column chunk (16B = 8 half)
            *reinterpret_cast<uint4*>(sptr) = make_uint4(0u,0u,0u,0u);
        }
    }

    CP_COMMIT();
    CP_WAIT0();
    __syncthreads();

    int stage = 0;

    // ---------------- Main K loop ----------------
    for (unsigned k0 = 0; k0 < (unsigned)K; k0 += BK) {
        __half* A_s = (stage == 0 ? As0 : As1);
        __half* B_s = (stage == 0 ? Bs0 : Bs1);

        // Prefetch next tile into the other buffers
        if (k0 + BK < (unsigned)K) {
            __half* A_sn = (stage == 0 ? As1 : As0);
            __half* B_sn = (stage == 0 ? Bs1 : Bs0);

            // A next
            #pragma unroll
            for (unsigned vi = tid; vi < VecA; vi += blockDim.x) {
                unsigned h = vi * 8;
                unsigned r = h / BK;          // row in [0..BM)
                unsigned c = h % BK;          // col in [0..BK)
                void* sptr = (void*)(A_sn + r*BK + c);
                uint32_t sptr_shared = static_cast<uint32_t>(__cvta_generic_to_shared(sptr));
                unsigned gk = k0 + BK + c;    // next tile’s K
                if (r < (unsigned)valid_rows && gk < (unsigned)K) {
                    const void* gptr = (const void*)(A + (cRow_offset + r)*K + gk);
                    CP_ASYNC_CG_16B(sptr_shared, gptr);
                } else {
                    *reinterpret_cast<uint4*>(sptr) = make_uint4(0,0,0,0);
                }
            }

            // B next (masked tail)
            #pragma unroll
            for (unsigned vi = tid; vi < VecB; vi += blockDim.x) {
                unsigned rs = vi / BN;
                unsigned c  = vi % BN;
                unsigned r  = rs * 8;

                void* sptr = (void*)(B_sn + r + c*BK);
                if (c < (unsigned)valid_cols) {
                    int idx = int(cCol_offset) + int(c);
                    unsigned int row = (unsigned int)col_indices[idx];
                    const void* gptr = (const void*)(B + row * K + (r + k0 + BK));
                    uint32_t sptr_shared = static_cast<uint32_t>(__cvta_generic_to_shared(sptr));
                    CP_ASYNC_CG_16B(sptr_shared, gptr);
                } else {
                    *reinterpret_cast<uint4*>(sptr) = make_uint4(0u,0u,0u,0u);
                }
            }

            CP_COMMIT();
        }

        // Compute
        if (is_compute) {
            #pragma unroll
            for (unsigned ks = 0; ks < (unsigned)BK; ks += WMMA_K) {
                const __half* As_warp = A_s + warp_m * (WMMA_M * STRIDE_M) * BK + ks;
                const __half* Bs_warp = B_s + warp_n * (WMMA_N * STRIDE_N) * BK + ks;

                nvcuda::wmma::load_matrix_sync(a0, As_warp, BK);
                nvcuda::wmma::load_matrix_sync(b0, Bs_warp, BK);
                nvcuda::wmma::mma_sync(c00, a0, b0, c00);
            }
        }

        if (k0 + BK < (unsigned)K) 
        {
         CP_WAIT0();
        __syncthreads();
        }
        
        stage ^= 1;
    }

    // Tail-safe store: clip to num_sel
    if (is_compute) {
        const unsigned int lane = threadIdx.x & 31;
        // dump_and_store_tile_clipped(
        //     c00, smDump, lane,
        //     C, N,             // ldc = full N
        //     M, num_sel,       // logical width = num_sel
        //     STRIDE_M, STRIDE_N,
        //     cRow_offset, cCol_offset,
        //     warp_m, warp_n,
        //     0, 0);


        dump_and_store_tile_columnsafe(
                c00, smDump, lane,
                C, /* ldc: choose what you want */ num_sel,   // or N if C is [M,N]; both work now
                M, num_sel,
                STRIDE_M, STRIDE_N,
                cRow_offset, cCol_offset,
                warp_m, warp_n,
                0, 0);
    }
}


// // Wrapper  function with switch statement and multi-precision support
// void subsampled_matmul(torch::Tensor A, torch::Tensor B, torch::Tensor C, torch::Tensor Cols, 
//     torch::Tensor num_selected){

//     int M = A.size(0);
//     int K = A.size(1);
//     int N = B.size(1);
//     int num_selected_val = num_selected.item<int>();
//     auto dtype = A.dtype();

//     // Get device pointers for column indices and num_selected
//     auto* col_indices = Cols.data_ptr<int32_t>();
//     auto* d_num_selected = num_selected.data_ptr<int>();

//     if (dtype == torch::kFloat32) {
//         throw std::runtime_error("Not implemented for float32");
//     } 


//     const int BM = 16;
//     const int BN = 16;
//     const int BK = 256;
//     const int WM = 1;
//     const int WN = 1;

//     dim3 blocks(256,1,1);
//     dim3 grids( CEIL_DIV(num_selected_val,BN),CEIL_DIV(M,BM));
//     static_assert(BN <= 32, "BN must be <= 32 for warp-shuffle index caching");

//     size_t smem_bytes = sizeof(__half) * (2*BM*BK + BK*BN*2) + sizeof(float) * (WM*WN* WMMA_M*WMMA_N); 

//     wmma_kernel_v1_tail<BM,BN,BK,WM,WN><<<grids, blocks, smem_bytes>>>(
//             reinterpret_cast<const __half*>(A.data_ptr<at::Half>()), 
//             reinterpret_cast<const __half*>(B.data_ptr<at::Half>()), 
//             reinterpret_cast<__half*>(C.data_ptr<at::Half>()),
//             M, K, N, col_indices, num_selected_val);


// }