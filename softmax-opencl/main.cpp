#include <chrono>
#include <cstdlib>
#include <cstdio>
#include <cmath>
#include "ocl_common.h"

#define BLOCK_SIZE 256

// A C model derived from the OpenCL kernel 
void softMax_cpu(const int numSlice, const int sliceSize, const float* src, float* dest) {
  for (int i = 0; i < numSlice; i++) {
    float max_ = src[i * sliceSize];
    for (int j = 0; j < sliceSize; j++) {
      max_ = (max_ < src[i * sliceSize + j]) ? src[i * sliceSize + j] : max_;
    }
    float sum = 0;
    for (int j = 0; j < sliceSize; j++) {
      float e = expf(src[i * sliceSize + j] - max_);
      sum += e;
      dest[i * sliceSize + j] = e;
    }
    for (int j = 0; j < sliceSize; j++) {
      dest[i * sliceSize + j] /= sum;
    }
  }
}

int main(int argc, char* argv[]) {
  ocl_options opt = ocl_parse_args(argc, argv);

  if (argc != 4) {
    printf("Usage: %s [--spirv[=file]] <number of slices> <slice size> <repeat>\n", argv[0]);
    return 1;
  }
   
  int numSlice = atoi(argv[1]);
  int sliceSize = atoi(argv[2]);
  int repeat = atoi(argv[3]);
  int numElem = numSlice * sliceSize;

  float* input = (float*) aligned_alloc(1024, sizeof(float) * numElem);
  float* output_gpu = (float*) aligned_alloc(1024, sizeof(float) * numElem);
  float* output_cpu = (float*) aligned_alloc(1024, sizeof(float) * numElem);

  srand(2);
  for (int i = 0; i < numSlice; i++)
    for (int j = 0; j < sliceSize; j++)
      input[i*sliceSize+j] = rand() % 13; 

  ocl_env env;
  ocl_init(env, opt);
  cl_kernel k_softMax = ocl_kernel(env, "softMax");

  cl_mem d_input = ocl_buffer(env, CL_MEM_READ_WRITE, sizeof(float) * numElem);
  cl_mem d_output = ocl_buffer(env, CL_MEM_READ_WRITE, sizeof(float) * numElem);
  OCL_CHECK(clEnqueueWriteBuffer(env.queue, d_input, CL_TRUE, 0, sizeof(float) * numElem,
                                 input, 0, NULL, NULL));

  // global_work_size is the number of work-groups (CUDA grid dimension) as in the CUDA code
  size_t global_work_size = (numSlice+BLOCK_SIZE-1)/BLOCK_SIZE*BLOCK_SIZE;
  size_t local_work_size = BLOCK_SIZE;

  ocl_set_args(k_softMax, numSlice, sliceSize, d_input, d_output);

  OCL_CHECK(clFinish(env.queue));
  auto start = std::chrono::steady_clock::now();

  for (int n = 0; n < repeat; n++) {
    ocl_launch1(env, k_softMax, global_work_size, local_work_size);
  }

  OCL_CHECK(clFinish(env.queue));
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Average kernel execution time: %f (s)\n", (time * 1e-9f) / repeat);

  OCL_CHECK(clEnqueueReadBuffer(env.queue, d_output, CL_TRUE, 0, sizeof(float) * numElem,
                                output_gpu, 0, NULL, NULL));

  // verification
  bool ok = true;
  softMax_cpu(numSlice, sliceSize, input, output_cpu);
  for (int i = 0; i < numElem; i++) {
    if (fabsf(output_cpu[i] - output_gpu[i]) > 1e-3) {
      printf("@index %d host: %f device: %f\n", i, output_cpu[i], output_gpu[i]);
      ok = false;
      break;
    }
  }
  printf("%s\n", ok ? "PASS" : "FAIL");

  free(input);
  free(output_cpu);
  free(output_gpu);
  clReleaseMemObject(d_input);
  clReleaseMemObject(d_output);
  clReleaseKernel(k_softMax);
  return 0;
}
