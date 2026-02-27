#pragma once
#include "tree_drafter.cuh"
#include <algorithm>
#include "model.cuh"
#include "topk.cuh"
#include "layer.cuh"
#include "kvcache.cuh"
#include "norm.cuh"
#include "elementwise.cuh"
#include "cub_topk.cuh"

namespace {
__global__ void add_kernel(int32_t* ptr, int32_t value) {
    ptr[threadIdx.x] += value;
}

__global__ void repeat_kernel(int32_t dim, int32_t pos, const float4* input, float4* output) {
    int row = blockIdx.x;
    int col = threadIdx.x;
    for (int i = col; i < dim; i += blockDim.x) {
        output[row * dim + i] = input[pos * dim + i];
    }
}

template<typename T>
__global__ void repeat_kernel_2(int32_t pos, const T* input, T* output) {
    int col = threadIdx.x;
    output[col] = input[pos];
}

template<typename T>
__global__ void log_softmax_kernel(int32_t dim, T* input) {
    int base_idx = blockIdx.x * dim;
    int warp_id = threadIdx.x / 32;
    int lane_id = threadIdx.x % 32;

    __shared__ float s_val[32];
    float mx = -TypeTraits<T>::inf();
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        mx = fmaxf(float(input[base_idx + i]), mx);
    }
    mx = fmaxf(__shfl_down_sync(0xffffffff, mx, 16), mx);
    mx = fmaxf(__shfl_down_sync(0xffffffff, mx, 8), mx);
    mx = fmaxf(__shfl_down_sync(0xffffffff, mx, 4), mx);
    mx = fmaxf(__shfl_down_sync(0xffffffff, mx, 2), mx);
    mx = fmaxf(__shfl_down_sync(0xffffffff, mx, 1), mx);
    if (lane_id == 0) s_val[warp_id] = mx;
    __syncthreads();
    if (threadIdx.x < 32) {
        mx = s_val[threadIdx.x];
        mx = fmaxf(__shfl_down_sync(0xffffffff, mx, 16), mx);
        mx = fmaxf(__shfl_down_sync(0xffffffff, mx, 8), mx);
        mx = fmaxf(__shfl_down_sync(0xffffffff, mx, 4), mx);
        mx = fmaxf(__shfl_down_sync(0xffffffff, mx, 2), mx);
        mx = fmaxf(__shfl_down_sync(0xffffffff, mx, 1), mx);
    }
    if (threadIdx.x == 0) {
        s_val[0] = mx;
    }
    __syncthreads();
    mx = s_val[0];

    float sum = 0;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        sum += expf(float(input[base_idx + i]) - mx);
    }
    sum += __shfl_down_sync(0xffffffff, sum, 16);
    sum += __shfl_down_sync(0xffffffff, sum, 8);
    sum += __shfl_down_sync(0xffffffff, sum, 4);
    sum += __shfl_down_sync(0xffffffff, sum, 2);
    sum += __shfl_down_sync(0xffffffff, sum, 1);
    if (lane_id == 0) s_val[warp_id] = sum;
    __syncthreads();
    if (threadIdx.x < 32) {
        sum = s_val[threadIdx.x];
        sum += __shfl_down_sync(0xffffffff, sum, 16);
        sum += __shfl_down_sync(0xffffffff, sum, 8);
        sum += __shfl_down_sync(0xffffffff, sum, 4);
        sum += __shfl_down_sync(0xffffffff, sum, 2);
        sum += __shfl_down_sync(0xffffffff, sum, 1);
    }
    if (threadIdx.x == 0) {
        s_val[0] = sum;
    }
    __syncthreads();
    sum = s_val[0];
    
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        input[base_idx + i] = T( float(input[base_idx + i]) - mx - logf(sum) );
    }
}

__global__ void init_tree_kernel(uint64_t* mask_2d) {
    mask_2d[threadIdx.x] = 1ULL << threadIdx.x;
}

__global__ void set_parent_kernel(int32_t num_tokens, int32_t* parent, const int32_t* pos, int32_t offset) {
    parent[threadIdx.x] = pos[threadIdx.x] + offset;
}

__global__ void update_tree_kernel(int32_t num_tokens, int32_t offset, uint64_t* mask_2d, const uint64_t* tmp_mask_2d, const int32_t* topk_pos) {
    mask_2d[threadIdx.x] = tmp_mask_2d[topk_pos[threadIdx.x] / num_tokens] | (1ULL << (offset + threadIdx.x));
}

template<typename T>
__global__ void cumsum_kernel(int32_t dim, T* input, const T* weight) {
    input[blockIdx.x * dim + threadIdx.x] += weight[blockIdx.x];
}

__global__ void remap_hidden_kernel(int32_t scale, int32_t dim, const int32_t* id_map, const float4* real_hidden, float4* output) {
    int row = blockIdx.x;
    int col = threadIdx.x;
    int real_row = id_map[row] / scale;
    for (int i = col; i < dim; i += blockDim.x) {
        output[row * dim + i] = real_hidden[real_row * dim + i];
    }
}

__global__ void remap_topk_pos_to_real_id_kernel(int32_t num_elements, const int* topk_pos, const int32_t* candidates_id, int32_t* output) {
    int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < num_elements) {
        output[i] = candidates_id[topk_pos[i]];
    }
}

__global__ void remap_meta2token_id_kernel(int* is_topk_meta_pos, const int V, const int32_t* token_id2meta_id, int* is_in_shortlist) {
    int32_t token_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (token_id >= V) { 
        return;
    }
    if (is_topk_meta_pos[token_id2meta_id[token_id]] == 1) { // will this have a read problem as two tokens have the same meta class?
        atomicOr(&is_in_shortlist[token_id], 1);
    }
}

__global__ void remap_meta_pos_kernel(int32_t* topk_meta_pos, int32_t num_topk, int* is_topk_meta_pos) {
    int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < num_topk) {
        atomicOr(&is_topk_meta_pos[topk_meta_pos[i]], 1);
    }
}

__global__ void maptable2list_kernel(const int V, int* is_in_shortlist, int32_t* shortlist_tokens_id, int* shortlist_size) {
    int32_t token_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (token_id >= V) {
        return; // out of range
    }
    if (is_in_shortlist[token_id] == 1) {
        int pos = atomicAdd(shortlist_size, 1);
        shortlist_tokens_id[pos] = token_id;
    }
}

template<typename T>
__global__ void relu_kernel(int32_t size, T* input) {
    int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) {
        // Use T(0) to ensure type compatibility (e.g. for half/float)
        input[i] = input[i] > T(0) ? input[i] : T(0);
    }
}

__global__ void remap_id_kernel(const int32_t* id_map, const int32_t* real_id, const int32_t* token_id_remap, int32_t* output) {
    output[threadIdx.x] = token_id_remap[real_id[id_map[threadIdx.x]]];
}

__global__ void make_arange_kernel(int32_t* offset, int32_t* output) {
    output[threadIdx.x] = threadIdx.x + offset[0];
}
} // namespace

void add(const Stream& stream, int32_t num_tokens, int32_t* ptr, int32_t value) {
    add_kernel<<<1, num_tokens, 0, stream.stream>>>(ptr, value);
}

template<typename T>
void repeat(const Stream& stream, int32_t num_tokens, int32_t dim, int32_t pos, T* input, T* output=nullptr) {
    if (output == nullptr) output = input;
    if (dim > 1) {
        dim = dim / (16 / sizeof(T));
        repeat_kernel<<<num_tokens, 512, 0, stream.stream>>>(dim, pos, (float4*)input, (float4*)output);
    } else {
        repeat_kernel_2<<<1, num_tokens, 0, stream.stream>>>(pos, input, output);
    }
}

void remap_topk_pos_to_real_id(const Stream& stream, int32_t num_tokens, int32_t topk_per_iter, int32_t* topk_pos, int32_t* shortlist_tokens_id, int32_t* output=nullptr) {
    if (output == nullptr) output = topk_pos;
    int num_elements = num_tokens * topk_per_iter;
    if (num_elements <= 1024) {
        remap_topk_pos_to_real_id_kernel<<<1, num_elements, 0, stream.stream>>>(num_elements, topk_pos, shortlist_tokens_id, output);
    } else {
        int threads_per_block = 512;
        int num_blocks = (num_tokens * topk_per_iter + threads_per_block - 1) / threads_per_block;
        remap_topk_pos_to_real_id_kernel<<<num_blocks, threads_per_block, 0, stream.stream>>>(num_tokens * topk_per_iter, topk_pos, shortlist_tokens_id, output);
    }
}

void remap_level_topk_pos_to_real_id(const Stream& stream, int32_t num_elements, int* topk_pos, int32_t* candidates_id, int32_t* output=nullptr) {
    if (output == nullptr) output = topk_pos;
    remap_topk_pos_to_real_id_kernel<<<1, num_elements, 0, stream.stream>>>(num_elements, topk_pos, candidates_id, output);
}

void remap_meta2token_id(const Stream& stream, int* is_topk_meta_pos, const int V, const int32_t* token_id2meta_id, int* is_in_shortlist) {
    int block_size = 256;
    int num_blocks = (V + block_size - 1) / block_size;
    remap_meta2token_id_kernel<<<num_blocks, block_size, 0, stream.stream>>>(is_topk_meta_pos, V, token_id2meta_id, is_in_shortlist);
}

void maptable2list(const Stream& stream, const int V, int* is_in_shortlist, int32_t* shortlist_tokens_id, int* shortlist_size) {
    int block_size = 512;
    int num_blocks = (V + block_size - 1) / block_size;
    maptable2list_kernel<<<num_blocks, block_size, 0, stream.stream>>>(V, is_in_shortlist, shortlist_tokens_id, shortlist_size);
}

void remap_meta_pos(const Stream& stream, int32_t num_tokens, const int topk_meta_classes, int32_t* topk_meta_pos, int* is_topk_meta_pos) {
    int32_t num_topk = topk_meta_classes * num_tokens;
    int block_size = 256;
    int num_blocks = (num_topk + block_size - 1) / block_size;
    remap_meta_pos_kernel<<<num_blocks, block_size, 0, stream.stream>>>(topk_meta_pos, num_topk, is_topk_meta_pos);
}

template<typename T>
void relu(const Stream& stream, int32_t num_tokens, int32_t dim, T* input) {
    int32_t total_elements = num_tokens * dim;
    int32_t num_threads = 512;
    int32_t num_blocks = (total_elements + num_threads - 1) / num_threads;
    relu_kernel<<<num_blocks, num_threads, 0, stream.stream>>>(total_elements, input);
}


template<typename T>
void log_softmax(const Stream& stream, int32_t num_tokens, int32_t dim, T* input) {
    log_softmax_kernel<<<num_tokens, 1024, 0, stream.stream>>>(dim, input);
}

void init_tree(const Stream& stream, int32_t num_tokens, uint64_t* mask_2d) {
    init_tree_kernel<<<1, num_tokens, 0, stream.stream>>>(mask_2d);
}

void set_parent(const Stream& stream, int32_t num_tokens, int32_t* parent, const int32_t* pos, int32_t offset) {
    set_parent_kernel<<<1, num_tokens, 0, stream.stream>>>(num_tokens, parent, pos, offset);
}

void update_tree(const Stream& stream, int32_t num_tokens, int32_t offset, uint64_t* mask_2d, const uint64_t* tmp_mask_2d, const int32_t* topk_pos) {
    update_tree_kernel<<<1, num_tokens, 0, stream.stream>>>(num_tokens, offset, mask_2d, tmp_mask_2d, topk_pos);
}

template<typename T>
void cumsum(const Stream& stream, int32_t num_tokens, int32_t dim, T* input, const T* weight) {
    cumsum_kernel<<<num_tokens, dim, 0, stream.stream>>>(dim, input, weight);
}

template<typename T>
void remap_hidden(const Stream& stream, int32_t num_tokens, int32_t dim, const int32_t* id_map, const T* real_hidden, T* output, int32_t scale=1) {
    dim = dim / (16 / sizeof(T));
    remap_hidden_kernel<<<num_tokens, 512, 0, stream.stream>>>(scale, dim, id_map, (float4*)real_hidden, (float4*)output);
}

void remap_id(const Stream& stream, int32_t num_tokens, int32_t* id_map, const int32_t* real_id, const int32_t* token_id_remap, int32_t* output=nullptr) {
    if (output == nullptr) output = id_map;
    remap_id_kernel<<<1, num_tokens, 0, stream.stream>>>(id_map, real_id, token_id_remap, output);
}

void make_arange(const Stream& stream, int32_t range, int32_t* offset, int32_t* output) {
    make_arange_kernel<<<1, range, 0, stream.stream>>>(offset, output);
}

__global__ void build_dynamic_tree_kernel(int32_t tree_size, int32_t pos_offset, int32_t topk_per_iter, const int32_t* tried_history_parent, const int32_t* topk_pos, int32_t* tree_pos, uint64_t* tree_mask, int32_t* tree_parent) {
    __shared__ int32_t reverse_tree_id[1024];
    int tid = threadIdx.x;
    if (tid != 0) {
        reverse_tree_id[topk_pos[tid-1]] = tid;
    }
    __syncthreads();
    if (tid == 0) {
        tree_mask[0] = 1;
        tree_pos[0] = pos_offset;
        for (int i = 1; i < tree_size; i++) {
            int p = topk_pos[i-1];
            tree_pos[i] = pos_offset + ((p < topk_per_iter) ?  1 : (p - topk_per_iter) / (topk_per_iter * topk_per_iter) + 2);
            tree_mask[i] = 1ULL << reverse_tree_id[p];;

            if (p < topk_per_iter) {
                p = -1;
            } else {
                p = p - topk_per_iter;
                if (p < topk_per_iter * topk_per_iter) {
                    p = p / topk_per_iter;
                } else {
                    p = tried_history_parent[(p - topk_per_iter * topk_per_iter) / topk_per_iter];
                }
            }
            int parent = p == -1 ? 0 : reverse_tree_id[p];
            tree_parent[i] = parent;
            tree_mask[i] |= tree_mask[parent];
        }
    }
}

void build_dynamic_tree(const Stream& stream, int32_t tree_size, int32_t pos_offset, int32_t topk_per_iter, const int32_t* tried_history_parent, const int32_t* topk_pos, int32_t* tree_pos, uint64_t* tree_mask, int32_t* tree_parent) {
    build_dynamic_tree_kernel<<<1, tree_size, 0, stream.stream>>>(tree_size, pos_offset, topk_per_iter, tried_history_parent, topk_pos, tree_pos, tree_mask, tree_parent);
}


template<typename T>
struct Skip : Norm<T> {
    int dim;

    Skip(int dim) {
        this->dim = dim;
    }

    void init_weight_ptr(Memory* memory) {}

    int64_t init_output_ptr(Memory* memory, int32_t num_tokens, int64_t offset) {
        return memory->allocate((void**)&this->output, offset, num_tokens * dim * sizeof(T));
    }

    void load_to_storage(std::string name, void* ptr) {}

    void prefill(const Stream& stream, int32_t num_tokens, T* input, T* prev_output, T* tgt=nullptr) {
        if (tgt == nullptr) tgt = this->output;
        if (prev_output == nullptr) {
            cudaMemcpyAsync(tgt, input, sizeof(T) * this->dim * num_tokens, cudaMemcpyDeviceToDevice, stream.stream);
        } else {
            elementwise_add(stream, num_tokens, this->dim, input, prev_output, tgt);
        }
    }
};

template<typename T, bool has_attention_bias=false>
struct EagleImpl : Model {
    int num_layers;
    int num_iter;
    int topk_per_iter;
    int tree_size;
    int total_tried;

    ModelImpl<T, has_attention_bias>* model; // the target model
    KVCacheManager<T>* kv_caches;
    std::vector<Layer<T, has_attention_bias>*> layers;
    Linear<T, true, true> *fc1;
    Linear<T> *fc2;
    IndexLinear<T>* lm_head;
    Linear<T>* meta_clf1;
    Linear<T>* meta_clf2;
    Linear<T>* meta_clf1_fc1; // project the embedding to low-rank hidden state
    Linear<T>* meta_clf2_fc1; // project the hidden state of last step to low-rank hidden state
    int32_t* token_id_remap;
    functions::TopK<T>* topk_func; // to get the topk tokens of the logits
    functions::TopK<T>* topk_func_2; // to get the topk tokens of the all children nodes of each depth
    functions::CubTopK<T>* topk_meta_func;

    T *prev_hidden_state, *prev_embed;
    int num_prev, num_history_tokens;
    int32_t *eagle_position_ids, *eagle_cache_length;
    int *eagle_original_length, eagle_padded_length;
    uint64_t *eagle_mask_2d, *tmp_mask_2d;
    T* eagle_logits;
    T* meta_logits;
    int32_t* shortlist_tokens_id; // shortlist tokens id
    int32_t* token_id2meta_id;
    int topk_meta_classes; // number of meta classes to shortlist
    int first_token_topk_meta_classes; // number of meta classes to shortlist for the first token

    T* tired_history_val; int32_t* tired_history_pos;
    int32_t* tired_history_parent;
    bool is_first_draft;
    int V;
    int num_meta_classes;
    int* shortlist_size; // number of shortlist tokens
    int* h_shortlist_size; // number of shortlist tokens in host
    int* is_topk_meta_pos; // whether the meta class is in the topk meta classes, the length is num_meta_classes
    int* is_in_shortlist; // whether the token is in the shortlist, the length is V (vocabulary size)
    bool using_meta_clf = false; // whether to use meta classifier
    bool using_ffn_meta_clf = false; // whether to use ffn meta classifier
    int ffn_meta_hidden_size = 1024;



    int32_t *h_best, *d_best;    

    T* tmp_kvcache;

    EagleImpl(
        ModelImpl<T, has_attention_bias>* model,
        int num_layers,
        int intermediate_size,
        int num_attention_heads,
        int num_key_value_heads,
        int head_dim,
        float rms_norm_eps,
        int num_iter,
        int topk_per_iter,
        int tree_size,
        int V,
        int num_meta_classes,
        int topk_meta_classes,
        int first_token_topk_meta_classes,
        bool using_meta_clf,
        bool using_ffn_meta_clf,
        int ffn_meta_hidden_size
    ) {
        this->model = model;
        this->num_layers = num_layers;
        this->num_iter = num_iter;
        this->topk_per_iter = topk_per_iter;
        this->tree_size = tree_size;
        this->total_tried = topk_per_iter * topk_per_iter * (num_iter - 1) + topk_per_iter;
        this->V = V;
        this->num_meta_classes = num_meta_classes;
        this->topk_meta_classes = topk_meta_classes;
        this->first_token_topk_meta_classes = first_token_topk_meta_classes;
        this->using_meta_clf = using_meta_clf;
        this->using_ffn_meta_clf = using_ffn_meta_clf;
        this->ffn_meta_hidden_size = ffn_meta_hidden_size;

        kv_caches = new KVCacheManager<T>(num_layers, num_key_value_heads, head_dim);
        fc1 = new Linear<T, true, true>(this->model->hidden_size, this->model->hidden_size);
        fc2 = new Linear<T>(this->model->hidden_size, this->model->hidden_size);
        for (int i = 0; i < num_layers; i++) {
            layers.push_back(new Layer<T, has_attention_bias>(this->model->hidden_size, intermediate_size, num_attention_heads, num_key_value_heads, head_dim, rms_norm_eps));
        }
        lm_head = new IndexLinear<T>(this->model->hidden_size, V); // weight is (hidden_size, V)
        
        meta_clf1_fc1 = new Linear<T, true, false>(this->model->hidden_size, this->ffn_meta_hidden_size);
        meta_clf2_fc1 = new Linear<T, true, false>(this->model->hidden_size, this->ffn_meta_hidden_size);
        
        if (this->using_ffn_meta_clf) {
            meta_clf1 = new Linear<T, true, false>(this->ffn_meta_hidden_size, num_meta_classes);
            meta_clf2 = new Linear<T, true, false>(this->ffn_meta_hidden_size, num_meta_classes);
        }
        else {
            meta_clf1 = new Linear<T, true, false>(this->model->hidden_size, num_meta_classes);
            meta_clf2 = new Linear<T, true, false>(this->model->hidden_size, num_meta_classes);
        }   

        topk_func = new functions::TopK<T>(V, topk_per_iter);
        topk_func_2 = new functions::TopK<T>(total_tried, this->tree_size-1);
        topk_meta_func = new functions::CubTopK<T>(num_meta_classes, topk_meta_classes);
    }

    void init_weight_ptr(Memory* memory) {
        fc1->init_weight_ptr(memory);
        fc2->init_weight_ptr(memory);
        for (int i = 0; i < num_layers; i++) {
            layers[i]->init_weight_ptr(memory);
        }
        lm_head->init_weight_ptr(memory);
        meta_clf1->init_weight_ptr(memory);
        meta_clf2->init_weight_ptr(memory);
        meta_clf1_fc1->init_weight_ptr(memory);
        meta_clf2_fc1->init_weight_ptr(memory);
        layers[0]->attn->attn_norm = new Skip<T>(this->model->hidden_size);
        kv_caches->rotary_embedding = this->model->kv_caches->rotary_embedding;
        token_id_remap = (int32_t*)memory->allocate_for_model(V * sizeof(int32_t));
        token_id2meta_id = (int32_t*)memory->allocate_for_model(V * sizeof(int32_t));
        shortlist_size = (int*)memory->allocate_for_model(sizeof(int));
    }

    int64_t init_output_ptr(Memory* memory, int32_t num_tokens, int64_t offset) {
        offset = fc1->init_output_ptr(memory, num_tokens, offset);
        offset = fc2->init_output_ptr(memory, num_tokens, offset);
        int64_t layer_end = 0;
        for (int i = 0; i < num_layers; i++) {
            layer_end = layers[i]->init_output_ptr(memory, num_tokens, offset);
        }
        offset = layer_end;
        offset = lm_head->init_output_ptr(memory, 64, offset);
        offset = memory->allocate((void**)&eagle_logits, offset, this->topk_per_iter * V * sizeof(T));
        offset = meta_clf1->init_output_ptr(memory, 64, offset);
        offset = meta_clf2->init_output_ptr(memory, 64, offset);
        offset = meta_clf1_fc1->init_output_ptr(memory, 64, offset);
        offset = meta_clf2_fc1->init_output_ptr(memory, 64, offset);
        offset = memory->allocate((void**)&meta_logits, offset, this->topk_per_iter * this->num_meta_classes * sizeof(T));
        offset = memory->allocate((void**)&is_topk_meta_pos, offset, this->num_meta_classes * sizeof(int));
        offset = memory->allocate((void**)&is_in_shortlist, offset, this->V * sizeof(int));
        offset = memory->allocate((void**)&shortlist_tokens_id, offset, this->V * sizeof(int32_t));

        offset = memory->allocate((void**)&eagle_mask_2d, offset, this->topk_per_iter * sizeof(uint64_t));
        offset = memory->allocate((void**)&tmp_mask_2d, offset, this->topk_per_iter * sizeof(uint64_t));
        offset = memory->allocate((void**)&tired_history_val, offset, this->total_tried * sizeof(T));
        offset = memory->allocate((void**)&tired_history_pos, offset, this->total_tried * sizeof(int32_t));
        offset = memory->allocate((void**)&tired_history_parent, offset, this->topk_per_iter * (this->num_iter - 1) * sizeof(int32_t));
        cudaMallocHost(&eagle_original_length, sizeof(int32_t));
        cudaMallocHost(&h_shortlist_size, sizeof(int));

        offset = topk_func->init_output_ptr(memory, this->topk_per_iter, offset);
        offset = topk_func_2->init_output_ptr(memory, 1, offset);
        offset = topk_meta_func->init_output_ptr(memory, this->num_meta_classes, offset);

        offset = memory->allocate((void**)&prev_hidden_state, offset, num_tokens * this->model->hidden_size * sizeof(T));
        offset = memory->allocate((void**)&prev_embed, offset, num_tokens * this->model->hidden_size * sizeof(T));
        offset = memory->allocate((void**)&eagle_position_ids, offset, num_tokens * sizeof(int32_t));
        offset = memory->allocate((void**)&eagle_cache_length, offset, sizeof(int32_t));

        offset = memory->allocate((void**)&d_best, offset, 2 * sizeof(int32_t));
        cudaMallocHost(&h_best, 2 * sizeof(int32_t));
        offset = memory->allocate((void**)&tmp_kvcache, offset, 64 * this->model->kv_caches->num_hidden_layers * 2 * this->model->kv_caches->dim * sizeof(T));
        return offset;
    }

    int init_storage() {
        this->model->init_weight_ptr(this->model->memory);
        this->init_weight_ptr(this->model->memory);
        int64_t offset = this->model->init_output_ptr(this->model->memory, this->model->chunk_length, this->model->memory->model_offset);
        int64_t kv_cache_offset = this->init_output_ptr(this->model->memory, this->model->chunk_length, offset);
        float ratio = float(this->model->num_hidden_layers) / (this->model->num_hidden_layers + this->num_layers);
        kv_cache_offset = this->model->kv_caches->init_output_ptr(this->model->memory, kv_cache_offset, ratio);
        kv_caches->init_output_ptr(this->model->memory, kv_cache_offset);
        return min(kv_caches->budget + 1, this->model->kv_caches->budget);
    }

    void load_to_storage(std::string name, void* ptr) {
        if (name.substr(0, 5) == "eagle") {
            if (name.substr(0, 9) == "eagle.fc1") {
                fc1->load_to_storage(name, ptr);
            } else if (name.substr(0, 9) == "eagle.fc2") {
                fc2->load_to_storage(name, ptr);
            } else if (name.substr(0, 20) == "eagle.token_id_remap") {
                cudaMemcpy((void*)token_id_remap, ptr, V * sizeof(int32_t), cudaMemcpyHostToDevice);
            } else if (name.substr(0, 22) == "eagle.token_id2meta_id") {
                cudaMemcpy((void*)token_id2meta_id, ptr, V * sizeof(int32_t), cudaMemcpyHostToDevice);
            } else if (name.substr(0, 19) == "eagle.meta_clf1.fc1") {
                meta_clf1_fc1->load_to_storage(name, ptr);
            } else if (name.substr(0, 19) == "eagle.meta_clf2.fc1") {
                meta_clf2_fc1->load_to_storage(name, ptr);
            } else if (name.substr(0, 15) == "eagle.meta_clf1") {
                meta_clf1->load_to_storage(name, ptr);
            } else if (name.substr(0, 15) == "eagle.meta_clf2") {
                meta_clf2->load_to_storage(name, ptr);
            } else {
                std::regex layer_regex("eagle\\.layers\\.(\\d+)\\.(.*)");
                std::smatch matches;
                if (std::regex_search(name, matches, layer_regex)) {
                    int layer_idx = std::stoi(matches[1]);
                    layers[layer_idx]->load_to_storage(matches[2], ptr);
                } else {
                    throw std::invalid_argument("Unsupported name (layer_idx not found): " + name);
                }
            }
        } else {
            this->model->load_to_storage(name, ptr);
            if (name.substr(0, 7) == "lm_head") {
                remap_copy(calc_stream, this->model->lm_head->weight, this->lm_head->weight, this->model->hidden_size, V, this->token_id_remap);
            }
        }
    }

    void eagle_prefill(int num_history_tokens) {
        // copy the first draft token embedding from target model to prev_embed last position
        // this->prev_embed is the embeddings with the shape (num_prev, hidden_size)
        // [0: num_prev - 1] is the embeddings of the input tokens of the target model
        // [num_prev-1] is the embedding of the first draft token from the target model
        // this->model->embedding->output is the embedding of the first draft token from the target model
        cudaMemcpyAsync(this->prev_embed + (num_prev - 1) * this->model->hidden_size, this->model->embedding->output, this->model->hidden_size * sizeof(T), cudaMemcpyDeviceToDevice, calc_stream.stream);
        // the next three lines are equivalent to out = self.fc(torch.cat(prev_embed, prev_hidden_state, dim=-1))
        this->fc1->prefill(calc_stream, num_prev, this->prev_embed);
        // the prev_hidden_state is the all hidden states of the target model
        this->fc2->prefill(calc_stream, num_prev, this->prev_hidden_state);
        // add the feature and the embedding after transforming them with fc1 and fc2
        elementwise_add(calc_stream, num_prev, this->model->hidden_size, this->fc1->output, this->fc2->output, this->fc2->output);
        T* layer_output = nullptr;
        for (int i = 0; i < num_layers; i++) {
            this->layers[i]->prefill(num_prev, num_history_tokens, this->fc2->output, layer_output, this->eagle_position_ids, this->kv_caches->caches[i]);
            layer_output = this->layers[i]->output;
        }
        // add the output (feature) of the last layer to the fc2 output (feature and the hidden state of the target model)
        // this is the residual connection of the draft model
        elementwise_add(calc_stream, num_prev, this->model->hidden_size, this->fc2->output, layer_output, this->fc2->output);
    }

    void eagle_decode(int32_t* cache_length) {
        // these lines are equivalent to out = self.fc(torch.cat(prev_embed, prev_hidden_state, dim=-1))
        this->fc1->prefill(calc_stream, num_prev, this->prev_embed);
        this->fc2->prefill(calc_stream, num_prev, this->prev_hidden_state);
        elementwise_add(calc_stream, num_prev, this->model->hidden_size, this->fc1->output, this->fc2->output, this->fc2->output);
        T* layer_output = nullptr;
        // num_layers is the number of layers of the draft model
        // num_hidden_layers is the number of layers of the target model
        for (int i = 0; i < num_layers; i++) {
            this->layers[i]->decode(num_prev, this->eagle_padded_length, this->fc2->output, layer_output, this->eagle_position_ids, cache_length, Mask(nullptr), this->kv_caches->caches[i]);
            layer_output = this->layers[i]->output;
        }
        // this is the residual connection of the draft model
        elementwise_add(calc_stream, num_prev, this->model->hidden_size, this->fc2->output, layer_output, this->fc2->output);
    }

    void prefill(int32_t num_tokens, int32_t num_history_tokens, int32_t* input, int32_t* position_ids, void* output) {
        // this is the prefill of the target model
        this->model->embedding->prefill(calc_stream, num_tokens, input);
        if (num_history_tokens > 0) {
            this->eagle_prefill(this->num_history_tokens);
        }

        // this->prev_embed is the embeddings of the last (num_tokens - 1) tokens of the target model 
        cudaMemcpy(this->prev_embed, this->model->embedding->output + this->model->hidden_size, (num_tokens - 1) * this->model->hidden_size * sizeof(T), cudaMemcpyDeviceToDevice);
        this->model->prefill_embed(num_tokens, num_history_tokens, this->model->embedding->output, position_ids, output);
        // this->prev_hidden_state is the all hidden states of the target model
        this->prev_hidden_state = this->model->norm->output;
        cudaMemcpy(this->eagle_position_ids, position_ids, num_tokens * sizeof(int32_t), cudaMemcpyDeviceToDevice);
        // this->num_prev is the number of the input tokens of the target model
        this->num_prev = num_tokens;

        this->num_history_tokens = num_history_tokens;
        this->is_first_draft = true;
    }

    void decode(int32_t num_tokens, int32_t padded_length, int32_t* input, int32_t* position_ids, int32_t* cache_length, uint64_t* mask_2d, void* output) {
        this->model->decode(num_tokens, padded_length, input, position_ids, cache_length, mask_2d, output);
    }

    float draft(int32_t* tree_draft_ids, int32_t* tree_position_ids, int32_t* cache_length, uint64_t* tree_attn_mask, int32_t* tree_parent) {
        cudaMemcpy(this->eagle_original_length, cache_length, sizeof(int32_t), cudaMemcpyDeviceToHost);
        this->eagle_padded_length = (this->eagle_original_length[0] + 256 - 1) / 128 * 128;
        float mean_shortlist_size = 0.0;
        int32_t num_use_meta_shortlist = 0;
        if (this->using_meta_clf) {
            // meta stream wait for the calc_stream to complete
            cudaEventRecord(calc_event, calc_stream.stream);
            cudaStreamWaitEvent(meta_stream.stream, calc_event, 0);
            // Use meta_stream for meta classifier operations
            // this->fc2->output + (num_prev - 1) * this->model->hidden_size is the hidden_state[-1, :]
            // 1 means one token, that is the hidden_state[-1, :]
            if (this->is_first_draft) {
                this->model->embedding->prefill(meta_stream, 1, tree_draft_ids);
                if (this->using_ffn_meta_clf) {
                    meta_clf1_fc1->prefill(meta_stream, 1, this->model->embedding->output);
                    meta_clf2_fc1->prefill(meta_stream, 1, this->prev_hidden_state + (num_prev - 1) * this->model->hidden_size);
                    elementwise_add(meta_stream, 1, this->ffn_meta_hidden_size, this->meta_clf1_fc1->output, this->meta_clf2_fc1->output, this->meta_clf1_fc1->output);
                    relu(meta_stream, 1, this->ffn_meta_hidden_size, this->meta_clf1_fc1->output);
                    meta_clf1->prefill(meta_stream, 1, this->meta_clf1_fc1->output, this->meta_logits);
                    //we do not use the meta_clf2
                }
                else {
                    meta_clf1->prefill(meta_stream, 1, this->model->embedding->output);
                    meta_clf2->prefill(meta_stream, 1, this->prev_hidden_state + (num_prev - 1) * this->model->hidden_size);
                    elementwise_add(meta_stream, 1, this->model->hidden_size, this->meta_clf1->output, this->meta_clf2->output, this->meta_logits);
                }
                
            }
            else {
                if (this->using_ffn_meta_clf) {
                    meta_clf1_fc1->prefill(meta_stream, 1, this->prev_embed + (num_prev - 1) * this->model->hidden_size);
                    meta_clf2_fc1->prefill(meta_stream, 1, this->prev_hidden_state + (num_prev - 1) * this->model->hidden_size);
                    elementwise_add(meta_stream, 1, this->ffn_meta_hidden_size, this->meta_clf1_fc1->output, this->meta_clf2_fc1->output, this->meta_clf1_fc1->output);
                    relu(meta_stream, 1, this->ffn_meta_hidden_size, this->meta_clf1_fc1->output);
                    meta_clf1->prefill(meta_stream, 1, this->meta_clf1_fc1->output, this->meta_logits);
                    //we do not use the meta_clf2
                }
                else {
                    meta_clf1->prefill(meta_stream, 1, this->prev_embed + (num_prev - 1) * this->model->hidden_size);
                    meta_clf2->prefill(meta_stream, 1, this->prev_hidden_state + (num_prev - 1) * this->model->hidden_size);
                    elementwise_add(meta_stream, 1, this->model->hidden_size, this->meta_clf1->output, this->meta_clf2->output, this->meta_logits);
                }
            }
            this->topk_meta_func->prefill(meta_stream, 1, this->meta_logits, -1, this->first_token_topk_meta_classes);
            // map the topk meta classes to the meta position lookup table, the shape is (1, num_meta_classes)
            cudaMemsetAsync(this->is_topk_meta_pos, 0, this->num_meta_classes * sizeof(int), meta_stream.stream);
            remap_meta_pos(meta_stream, 1, this->first_token_topk_meta_classes, this->topk_meta_func->topk_pos, this->is_topk_meta_pos);
            // remap the meta position lookup table to the token id lookup table, the shape is (1, V)
            cudaMemsetAsync(this->is_in_shortlist, 0, V * sizeof(int), meta_stream.stream);
            remap_meta2token_id(meta_stream, this->is_topk_meta_pos, V, this->token_id2meta_id, this->is_in_shortlist);
            //map the shortlist id lookup table to the shortlist (array)
            // -1 is a special value, which is 0xffffffff, for each byte, it is 0xff, so we can use cudaMemsetAsync to set the value.
            cudaMemsetAsync(this->shortlist_tokens_id, -1, V * sizeof(int32_t), meta_stream.stream);
            cudaMemsetAsync(this->shortlist_size, 0, sizeof(int), meta_stream.stream);
            maptable2list(meta_stream, V, this->is_in_shortlist, this->shortlist_tokens_id, this->shortlist_size);
            // copy the number of shortlist size to the host
            cudaMemcpyAsync(this->h_shortlist_size, this->shortlist_size, sizeof(int), cudaMemcpyDeviceToHost, meta_stream.stream);  
        }


        if (this->is_first_draft) {
            // first draft token, the first time to use the draft model, 
            // this token is from target model, we need to get its embedding
            // 1 means 1 token
            this->model->embedding->prefill(calc_stream, 1, tree_draft_ids);
            // we need to get the feature (hidden state) of the first token
            this->eagle_prefill(this->num_history_tokens);
        } else {
            // we get the hidden state of the target model when doing the verification, 
            // and use it as the previous hidden state of the draft model
            // cache_length is the position in KV Cache
            this->eagle_decode(cache_length);
        }
        cudaMemcpy(this->eagle_cache_length, cache_length, sizeof(int32_t), cudaMemcpyDeviceToDevice);
        cudaMemcpy(this->eagle_position_ids, cache_length, sizeof(int32_t), cudaMemcpyDeviceToDevice);
        repeat(calc_stream, topk_per_iter, 1, 0, this->eagle_position_ids);

        {   // depth = 0, the first depth
            // we already get the all hidden states of the draft model, the shape is (num_prev, hidden_size)
            // for decoding the next token, we need the hidden_state[-1, :]
            // the number of the tokens for this forward pass is 1 (the last hidden state)
            if (this->using_meta_clf) {
                cudaStreamSynchronize(meta_stream.stream); // we must wait for the meta_stream to complete copying the shortlist_size to the host, 
                lm_head->prefill_with_shortlist_optimized(calc_stream, 1, this->fc2->output + (num_prev - 1) * this->model->hidden_size, this->shortlist_tokens_id, *this->h_shortlist_size, this->eagle_logits);
                log_softmax(calc_stream, 1, *this->h_shortlist_size, this->eagle_logits);
                this->topk_func->prefill(calc_stream, 1, this->eagle_logits, *this->h_shortlist_size);
                // we need to remap the topk_pos to the real id in the vocabulary
                // topk_pos[i] = shortlist_tokens_id[topk_pos[i]]
                remap_topk_pos_to_real_id(calc_stream, 1, topk_per_iter, this->topk_func->topk_pos, this->shortlist_tokens_id);
                mean_shortlist_size += (*this->h_shortlist_size - mean_shortlist_size) / float(num_use_meta_shortlist + 1);
                num_use_meta_shortlist += 1;
            }
            else {
                //the meta results is used for the next step, so we need to use the calc_stream to do the prefill with full vocabulary
                // this->fc2->output + (num_prev - 1) * this->model->hidden_size is the feature of first draft token or the last token of the target model
                lm_head->prefill(calc_stream, 1, this->fc2->output + (num_prev - 1) * this->model->hidden_size, this->eagle_logits);
                // the input of the log_softmax has a shape of [num_tokens, V]
                log_softmax(calc_stream, 1, V, this->eagle_logits);
                // get the topk logits and their positions
                this->topk_func->prefill(calc_stream, 1, this->eagle_logits);
            }
            // record the topk logsoftmaxed logits of all children nodes of depth 0
            cudaMemcpyAsync(this->tired_history_val, this->topk_func->topk_val, topk_per_iter * sizeof(T), cudaMemcpyDeviceToDevice, calc_stream.stream);
            cudaMemcpyAsync(this->tired_history_pos, this->topk_func->topk_pos, topk_per_iter * sizeof(int32_t), cudaMemcpyDeviceToDevice, calc_stream.stream);
            if (this->using_meta_clf) {
                // for the first token, we have already remapped the topk_pos to the real id in the vocabulary, so just copy the topk_pos
                // top_func->topk_pos is the real index in the vocabulary
                cudaMemcpyAsync(this->topk_func_2->topk_pos, this->topk_func->topk_pos, topk_per_iter * sizeof(int), cudaMemcpyDeviceToDevice, calc_stream.stream);
            }
            else {
                // for fr-spec, we use the top frequent subset
                // this line is eaqual to topk_index = self.fr_weight_shortlist[topk_index]
                // we need to remap the topk_index of the top frequent tokens into the real index in vocabulary
                // topk_func_2->topk_pos[i] = token_id_remap[topk_func->topk_pos[i]]
                remap(calc_stream, topk_per_iter, this->topk_func->topk_pos, this->topk_func_2->topk_pos, this->token_id_remap);
            }
            cudaMemcpyAsync(this->topk_func_2->topk_val, this->topk_func->topk_val, topk_per_iter * sizeof(T), cudaMemcpyDeviceToDevice, calc_stream.stream);
            // repeat the hidden_state[-1, :] for topk_per_iter times, 
            // this is the hidden_state input for the next depth
            // each token in the topk_per_iter has the same hidden_state
            repeat(calc_stream, topk_per_iter, this->model->hidden_size, num_prev-1, this->fc2->output, this->fc1->output);
            init_tree(calc_stream, topk_per_iter, this->eagle_mask_2d);
            if (this->using_meta_clf) {
                // Record event when calc_stream finishes its work, 
                // make the fc2->output (hidden state) available for meta classifier
                // Make meta_stream wait for calc_stream to complete
                cudaEventRecord(calc_event, calc_stream.stream);
                cudaStreamWaitEvent(meta_stream.stream, calc_event, 0);
                // Use meta_stream for meta classifier operations
                // this->fc2->output + (num_prev - 1) * this->model->hidden_size is the hidden_state[-1, :]
                // 1 means one token, that is the hidden_state[-1, :]
                this->model->embedding->prefill(meta_stream, topk_per_iter, this->topk_func_2->topk_pos);
                if (this->using_ffn_meta_clf) {
                    meta_clf1_fc1->prefill(meta_stream, topk_per_iter, this->model->embedding->output);
                    meta_clf2_fc1->prefill(meta_stream, topk_per_iter, this->fc1->output);
                    elementwise_add(meta_stream, topk_per_iter, this->ffn_meta_hidden_size, this->meta_clf1_fc1->output, this->meta_clf2_fc1->output, this->meta_clf1_fc1->output);
                    relu(meta_stream, topk_per_iter, this->ffn_meta_hidden_size, this->meta_clf1_fc1->output);
                    meta_clf1->prefill(meta_stream, topk_per_iter, this->meta_clf1_fc1->output, this->meta_logits);
                }
                else {
                    meta_clf1->prefill(meta_stream, topk_per_iter, this->model->embedding->output);
                    meta_clf2->prefill(meta_stream, topk_per_iter, this->fc1->output);
                    elementwise_add(meta_stream, topk_per_iter, this->model->hidden_size, this->meta_clf1->output, this->meta_clf2->output, this->meta_logits);
                }
                this->topk_meta_func->prefill(meta_stream, topk_per_iter, this->meta_logits, -1, this->topk_meta_classes);
                // map the topk meta classes to the meta position lookup table, the shape is (1, num_meta_classes)
                cudaMemsetAsync(this->is_topk_meta_pos, 0, this->num_meta_classes * sizeof(int), meta_stream.stream);
                remap_meta_pos(meta_stream, topk_per_iter, this->topk_meta_classes, this->topk_meta_func->topk_pos, this->is_topk_meta_pos);
                // remap the meta position lookup table to the token id lookup table, the shape is (1, V)
                cudaMemsetAsync(this->is_in_shortlist, 0, V * sizeof(int), meta_stream.stream);
                remap_meta2token_id(meta_stream, this->is_topk_meta_pos, V, this->token_id2meta_id, this->is_in_shortlist);
                //map the shortlist id lookup table to the shortlist (array)
                // -1 is a special value, which is 0xffffffff, for each byte, it is 0xff, so we can use cudaMemsetAsync to set the value.
                cudaMemsetAsync(this->shortlist_tokens_id, -1, V * sizeof(int32_t), meta_stream.stream);
                cudaMemsetAsync(this->shortlist_size, 0, sizeof(int), meta_stream.stream);
                maptable2list(meta_stream, V, this->is_in_shortlist, this->shortlist_tokens_id, this->shortlist_size);
                // copy the number of shortlist size to the host
                cudaMemcpyAsync(this->h_shortlist_size, this->shortlist_size, sizeof(int), cudaMemcpyDeviceToHost, meta_stream.stream);
                //lm_head->copy_submatrix(meta_stream, this->shortlist_tokens_id, *this->h_shortlist_size);
                // lm_head->copy_submatrix_on_GPU(meta_stream, this->shortlist_tokens_id, this->shortlist_size);
            }
        }
        for (int d = 1; d < this->num_iter; ++d) {
            add(calc_stream, 1, this->eagle_cache_length, topk_per_iter);
            // encode the topk children tokens from depth d-1
            this->model->embedding->prefill(calc_stream, topk_per_iter, this->topk_func_2->topk_pos);
            //fc1->output is the hidden states feature of the last token (topk_per_iter candidates from depth d-1)
            // the next three lines are equivalent to encoder_input_hidden_state = self.fc(torch.cat(current_embed, prev_hidden_state, dim=-1))
            this->fc2->prefill(calc_stream, topk_per_iter, this->fc1->output);
            this->fc1->prefill(calc_stream, topk_per_iter, this->model->embedding->output);
            elementwise_add(calc_stream, topk_per_iter, this->model->hidden_size, this->fc1->output, this->fc2->output, this->fc2->output);
            T* layer_output = nullptr;
            for (int i = 0; i < num_layers; i++) {
                this->layers[i]->decode(topk_per_iter, this->eagle_padded_length, this->fc2->output, layer_output, this->eagle_position_ids, this->eagle_cache_length, Mask(eagle_mask_2d, topk_per_iter, topk_per_iter * d), this->kv_caches->caches[i]);
                layer_output = this->layers[i]->output;
            }
            // layer_output is the output feature of the last layer
            // this is the residual connection of the draft encoding
            // the fc2->output is the hidden state of the draft model
            elementwise_add(calc_stream, topk_per_iter, this->model->hidden_size, this->fc2->output, layer_output, this->fc2->output);
            // add 1 to the eagle position ids
            add(calc_stream, topk_per_iter, this->eagle_position_ids, 1);

            if (this->using_meta_clf) {
                // Record event when meta_stream finishes its work
                // we need the shortlist_size and the shortlist_tokens_id to get the topk logits
                
                // Make calc_stream wait for meta_stream to complete
                // cudaEventRecord(meta_event, meta_stream.stream);
                // cudaStreamWaitEvent(calc_stream.stream, meta_event, 0);
                // set_value<T>(calc_stream, V * topk_per_iter, this->eagle_logits, T(-100.0f));// is it necessary to set the value of the logits to -100?
                cudaStreamSynchronize(meta_stream.stream); // we must wait for the meta_stream to complete copying the shortlist_size to the host, 
                lm_head->prefill_with_shortlist_optimized(calc_stream, topk_per_iter, this->fc2->output, this->shortlist_tokens_id, *this->h_shortlist_size, this->eagle_logits);
                log_softmax(calc_stream, topk_per_iter, *this->h_shortlist_size, this->eagle_logits);
                // then we can use the h_shortlist_size to launch the kernel to get the topk logits
                this->topk_func->prefill(calc_stream, topk_per_iter, this->eagle_logits, *this->h_shortlist_size);
                // the shape of the this->eagle_logits is (topk_per_iter, *this->h_shortlist_size)
                // this->topk_func->topk_pos is a array with the shape of (topk_per_iter*topk_per_iter)
                // we need to remap the topk_pos to the real id in the vocabulary
                // since we need to recored the topk_pos in this->tired_history_pos
                // topk_pos[i] = shortlist_tokens_id[topk_pos[i]]
                // the input tokens is topk_per_iter, and each token has topk_per_iter candidates
                remap_topk_pos_to_real_id(calc_stream, topk_per_iter, topk_per_iter, this->topk_func->topk_pos, this->shortlist_tokens_id);
                mean_shortlist_size += (*this->h_shortlist_size - mean_shortlist_size) / float(num_use_meta_shortlist + 1);
                num_use_meta_shortlist += 1;
            }
            else {
                // calculate the logits, the input is hidden_states, the shape is (topk_per_iter, hidden_size)
                // the number of the tokens for this forward pass is topk_per_iter
                lm_head->prefill(calc_stream, topk_per_iter, this->fc2->output, this->eagle_logits);
                log_softmax(calc_stream, topk_per_iter, V, this->eagle_logits);
                this->topk_func->prefill(calc_stream, topk_per_iter, this->eagle_logits);
            }
            // for the topk_per_iter tokens of each position (all candidates here is topk_per_iter*topk_per_iter), 
            // we need to calculate the cumulative sum of the logsoftmaxed logits of each candidate
            // the score of each node of this level is the sum of the score of the parent node and the score of the current node
            cumsum(calc_stream, topk_per_iter, topk_per_iter, this->topk_func->topk_val, this->topk_func_2->topk_val);
            // record the topk_per_iter*topk_per_iter candidates in the tired_history_val and tired_history_pos
            cudaMemcpyAsync(this->tired_history_val + topk_per_iter + (d - 1) * topk_per_iter * topk_per_iter, this->topk_func->topk_val, topk_per_iter * topk_per_iter * sizeof(T), cudaMemcpyDeviceToDevice, calc_stream.stream);
            cudaMemcpyAsync(this->tired_history_pos + topk_per_iter + (d - 1) * topk_per_iter * topk_per_iter, this->topk_func->topk_pos, topk_per_iter * topk_per_iter * sizeof(int32_t), cudaMemcpyDeviceToDevice, calc_stream.stream);
            // we select the topk_per_iter tokens from current level nodes, and
            // the number of the candidates nodes is topk_per_iter * topk_per_iter
            // these selected topk_per_iter tokens are the input of next draft encoding process
            // this->topk_func->topk_val has been updated to the cumulative sum of the logsoftmaxed logits of each candidate
            this->topk_func_2->prefill(calc_stream, 1, this->topk_func->topk_val, topk_per_iter * topk_per_iter, topk_per_iter);

            cudaMemcpyAsync(this->tmp_mask_2d, this->eagle_mask_2d, topk_per_iter * sizeof(uint64_t), cudaMemcpyDeviceToDevice, calc_stream.stream);
            set_parent(calc_stream, topk_per_iter, this->tired_history_parent + (d - 1) * topk_per_iter, this->topk_func_2->topk_pos, topk_per_iter + (d - 1) * topk_per_iter * topk_per_iter);
            update_tree(calc_stream, topk_per_iter, topk_per_iter * d, this->eagle_mask_2d, this->tmp_mask_2d, this->topk_func_2->topk_pos);
            remap_hidden(calc_stream, topk_per_iter, this->model->hidden_size, this->topk_func_2->topk_pos, this->fc2->output, this->fc1->output, topk_per_iter);
            if (this->using_meta_clf) {
                // we have already remapped the topk_func->topk_pos to the real id in the vocabulary
                // we need to remap the topk_pos of the all topk_per_iter*topk_per_iter candidates to the id in vocabulary
                // this->topk_func_2->topk_pos is the input tokens of the next level
                // topk_func_2->topk_pos[i] = topk_func->topk_pos[topk_func_2->topk_pos[i]]
                remap_level_topk_pos_to_real_id(calc_stream, topk_per_iter, this->topk_func_2->topk_pos, this->topk_func->topk_pos);
            }
            else {
                // this line contains two steps:
                // 1. map the topk positions of the all topk_per_iter*topk_per_iter candidates to the id of the topk_per_iter tokens
                // 2. remap the id of the topk_per_iter tokens to the real id in the vocabulary
                // this->topk_func_2->topk_pos is output, it is the input tokens of the next level
                // topk_func_2->topk_pos[i] = token_id_remap[topk_func->topk_pos[topk_func_2->topk_pos[i]]]
                remap_id(calc_stream, topk_per_iter, this->topk_func_2->topk_pos, this->topk_func->topk_pos, this->token_id_remap);
            }

            if (this->using_meta_clf && (d != this->num_iter - 1)) {
                // if the current depth is not the last depth, we need to get the shortlist tokens
                // fc1->output is the hidden states of the selected topk_per_iter tokens of this level
                // it should be the input of the meta classifier
                cudaEventRecord(calc_event, calc_stream.stream);
                cudaStreamWaitEvent(meta_stream.stream, calc_event, 0);
                // use meta classifier to get the shortlist tokens
                this->model->embedding->prefill(meta_stream, topk_per_iter, this->topk_func_2->topk_pos);

                if (this->using_ffn_meta_clf) {
                    meta_clf1_fc1->prefill(meta_stream, topk_per_iter, this->model->embedding->output);
                    meta_clf2_fc1->prefill(meta_stream, topk_per_iter, this->fc1->output);
                    elementwise_add(meta_stream, topk_per_iter, this->ffn_meta_hidden_size, this->meta_clf1_fc1->output, this->meta_clf2_fc1->output, this->meta_clf1_fc1->output);
                    relu(meta_stream, topk_per_iter, this->ffn_meta_hidden_size, this->meta_clf1_fc1->output);
                    meta_clf1->prefill(meta_stream, topk_per_iter, this->meta_clf1_fc1->output, this->meta_logits);
                }
                else {
                    meta_clf1->prefill(meta_stream, topk_per_iter, this->model->embedding->output);
                    meta_clf2->prefill(meta_stream, topk_per_iter, this->fc1->output);
                    elementwise_add(meta_stream, topk_per_iter, this->model->hidden_size, this->meta_clf1->output, this->meta_clf2->output, this->meta_logits);
                }
                // get the topk meta classes and their positions
                int topk_meta_classes_depth_i = std::max((this->topk_meta_classes + d) / (d*2), 30);
                this->topk_meta_func->prefill(meta_stream, topk_per_iter, this->meta_logits, -1, topk_meta_classes_depth_i);
                // remap top k meta classes to the meta position lookup table
                cudaMemsetAsync(this->is_topk_meta_pos, 0, this->num_meta_classes * sizeof(int), meta_stream.stream);
                remap_meta_pos(meta_stream, topk_per_iter, topk_meta_classes_depth_i, this->topk_meta_func->topk_pos, this->is_topk_meta_pos);
                // remap the meta class id to the token id lookup table
                cudaMemsetAsync(this->is_in_shortlist, 0, V * sizeof(int), meta_stream.stream);
                remap_meta2token_id(meta_stream, this->is_topk_meta_pos, V, this->token_id2meta_id, this->is_in_shortlist);
                cudaMemsetAsync(this->shortlist_tokens_id, -1, V * sizeof(int32_t), meta_stream.stream);
                // get the shortlist tokens id from the token id lookup table
                cudaMemsetAsync(this->shortlist_size, 0, sizeof(int), meta_stream.stream);
                maptable2list(meta_stream, V, this->is_in_shortlist, this->shortlist_tokens_id, this->shortlist_size);
                cudaMemcpyAsync(this->h_shortlist_size, this->shortlist_size, sizeof(int), cudaMemcpyDeviceToHost, meta_stream.stream);
                //cudaStreamSynchronize(meta_stream.stream);
                //lm_head->copy_submatrix(meta_stream, this->shortlist_tokens_id, *this->h_shortlist_size);
                //lm_head->copy_submatrix_on_GPU(meta_stream, this->shortlist_tokens_id, this->shortlist_size);
            }
        }
        
        // rerank process in the eagle 2, flatten all the nodes of the tree
        // select the tree_size tokens from all tokens of the tree
        this->topk_func_2->prefill(calc_stream, 1, this->tired_history_val);

        // build tree
        build_dynamic_tree(calc_stream, this->tree_size, this->eagle_original_length[0], this->topk_per_iter, this->tired_history_parent, this->topk_func_2->topk_pos, tree_position_ids, tree_attn_mask, tree_parent);
        if (this->using_meta_clf) { 
            // the first token (tree_draft_ids[0]) is from the target model, so we start from the second token
           // for meta-clf, we have already remapped the topk_pos to the real id in the vocabulary, 
           // so we don't need to remap again, we just remap the topk_pos to the tired_history_pos
           //tree_draft_ids[i] = tired_history_pos[topk_pos[i]]
           remap_topk_pos_to_real_id(calc_stream, 1, this->tree_size-1, this->topk_func_2->topk_pos, this->tired_history_pos, tree_draft_ids + 1);
       }
       else {
           // for fr-spec, we need to remap the topk_pos to the real id in the vocabulary
           // tree_draft_ids[i] = token_id_remap[tired_history_pos[topk_pos[i]]]
            remap_id(calc_stream, this->tree_size-1, this->topk_func_2->topk_pos, this->tired_history_pos, this->token_id_remap, tree_draft_ids + 1);
        }

        this->is_first_draft = false;
        return mean_shortlist_size;
    }

    int verify(int32_t num_tokens, int32_t* pred, int32_t* gt, int32_t* position_ids, int32_t* cache_length, uint64_t* mask_2d, int32_t* tree_parent) {
        verify_draft(calc_stream, num_tokens, pred, gt, position_ids, cache_length, mask_2d, tree_parent, this->d_best);
        cudaMemcpyAsync(this->h_best, this->d_best, 2 * sizeof(int32_t), cudaMemcpyDeviceToHost, calc_stream.stream);
        cudaStreamSynchronize(calc_stream.stream);

        this->num_prev = h_best[0];
        remap_hidden(calc_stream, this->num_prev, this->model->hidden_size, pred, this->model->norm->output, this->prev_hidden_state);

        fix_kv_cache(calc_stream, h_best[0], this->model->kv_caches->num_hidden_layers * 2, this->model->kv_caches->dim, pred, gt, cache_length, this->model->kv_caches->d_flat_caches, this->tmp_kvcache);

        this->model->embedding->prefill(calc_stream, this->num_prev, pred);
        cudaMemcpy(this->prev_embed, this->model->embedding->output, this->num_prev * this->model->hidden_size * sizeof(T), cudaMemcpyDeviceToDevice);

        make_arange(calc_stream, this->num_prev, cache_length, this->eagle_position_ids);

        return h_best[0];
    }
};
