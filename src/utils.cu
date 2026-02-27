#include "utils.cuh"

bool initialized = false;

Stream calc_stream;
Stream meta_stream;

cudaEvent_t calc_event;
cudaEvent_t meta_event;

int graphCreated_padding_length = -1;
int graphCreated_input_length = -1;
cudaGraph_t graph;
cudaGraphExec_t graphExec;

void init_resources(bool use_stream_priorities, int calc_stream_priority, int meta_stream_priority) {
  if (initialized) return;
  printf("init_resources: use_stream_priorities: %d, calc_stream_priority: %d, meta_stream_priority: %d\n", use_stream_priorities, calc_stream_priority, meta_stream_priority);
  if (use_stream_priorities) {
    // Get the range of stream priorities
    int least_priority, greatest_priority;
    cudaCheck(cudaDeviceGetStreamPriorityRange(&least_priority, &greatest_priority));
    printf("least_priority: %d, greatest_priority: %d of the current device\n", least_priority, greatest_priority);

    if (calc_stream_priority < greatest_priority || calc_stream_priority > least_priority) {
      printf("calc_stream_priority %d is out of range, using default value %d\n", calc_stream_priority, 0);
      calc_stream_priority = 0;
    }
    if (meta_stream_priority < greatest_priority || meta_stream_priority > least_priority) {
      printf("meta_stream_priority %d is out of range, using default value %d\n", meta_stream_priority, 0);
      meta_stream_priority = 0;
    }
    printf("Creating calc_stream with priority %d\n", calc_stream_priority);
    cudaCheck(cudaStreamCreateWithPriority(&calc_stream.stream, 0, calc_stream_priority));
    cublasCheck(cublasCreate(&calc_stream.cublas_handle));
    cublasCheck(cublasSetStream(calc_stream.cublas_handle, calc_stream.stream));
    
    printf("Creating meta_stream with priority %d\n", meta_stream_priority);
    cudaCheck(cudaStreamCreateWithPriority(&meta_stream.stream, 0, meta_stream_priority));
    cublasCheck(cublasCreate(&meta_stream.cublas_handle));
    cublasCheck(cublasSetStream(meta_stream.cublas_handle, meta_stream.stream));
  } else {
    printf("Using default stream creation without priorities\n");
    cudaCheck(cudaStreamCreate(&calc_stream.stream));
    cublasCheck(cublasCreate(&calc_stream.cublas_handle));
    cublasCheck(cublasSetStream(calc_stream.cublas_handle, calc_stream.stream));
    
    cudaCheck(cudaStreamCreate(&meta_stream.stream));
    cublasCheck(cublasCreate(&meta_stream.cublas_handle));
    cublasCheck(cublasSetStream(meta_stream.cublas_handle, meta_stream.stream));
  }
  cudaCheck(cudaEventCreate(&calc_event));
  cudaCheck(cudaEventCreate(&meta_event));

  initialized = true;
}
