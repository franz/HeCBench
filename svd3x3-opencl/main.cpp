#include <iostream>
#include <fstream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <iomanip>
#include <cstdlib>
#include <chrono>
#include "ocl_common.h"

// svd() for the CPU reference (the kernel is only compiled as OpenCL C)
#include "kernels.cl"

void runDevice(ocl_env &env, float* input, float* output, int n, int repeat)
{
  cl_kernel k_svd3_SOA = ocl_kernel(env, "svd3_SOA");

  cl_mem d_answer = ocl_buffer(env, CL_MEM_READ_WRITE, 21 * sizeof(float) * n);

  cl_mem d_input = ocl_buffer(env, CL_MEM_READ_WRITE, 9 * sizeof(float) * n);
  OCL_CHECK(clEnqueueWriteBuffer(env.queue, d_input, CL_TRUE, 0, 9 * sizeof(float) * n,
                                 input, 0, NULL, NULL));

  int threads = 256;
  int pblks = int(n / threads) + 1;

  ocl_set_args(k_svd3_SOA, d_input, d_answer, n);

  OCL_CHECK(clFinish(env.queue));
  auto start = std::chrono::steady_clock::now();

  for (int i = 0; i < repeat; i++) {
    ocl_launch1(env, k_svd3_SOA, pblks, threads);
  }

  OCL_CHECK(clFinish(env.queue));
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Average kernel execution time: %f (us)\n", (time * 1e-3f) / repeat);

  OCL_CHECK(clEnqueueReadBuffer(env.queue, d_answer, CL_TRUE, 0, 21 * sizeof(float) * n,
                                output, 0, NULL, NULL));
  clReleaseMemObject(d_answer);
  clReleaseMemObject(d_input);
  clReleaseKernel(k_svd3_SOA);
}

void svd3x3_ref(float* input, float* output, int testsize)
{
  for (int tid = 0; tid < testsize; tid++) 
    svd(
      input[tid + 0 * testsize], input[tid + 1 * testsize], input[tid + 2 * testsize],
      input[tid + 3 * testsize], input[tid + 4 * testsize], input[tid + 5 * testsize],
      input[tid + 6 * testsize], input[tid + 7 * testsize], input[tid + 8 * testsize],

      &output[tid + 0 * testsize], &output[tid + 1 * testsize], &output[tid + 2 * testsize],
      &output[tid + 3 * testsize], &output[tid + 4 * testsize], &output[tid + 5 * testsize],
      &output[tid + 6 * testsize], &output[tid + 7 * testsize], &output[tid + 8 * testsize],
      &output[tid + 9 * testsize], &output[tid + 10 * testsize], &output[tid + 11 * testsize],
      &output[tid + 12 * testsize], &output[tid + 13 * testsize], &output[tid + 14 * testsize],
      &output[tid + 15 * testsize], &output[tid + 16 * testsize], &output[tid + 17 * testsize],
      &output[tid + 18 * testsize], &output[tid + 19 * testsize], &output[tid + 20 * testsize]
    );
}

int main(int argc, char* argv[])
{
  ocl_options opt = ocl_parse_args(argc, argv);

  if (argc != 3) {
    std::cout << "Usage: " << argv[0] << " [--spirv[=file]] <path to file> <repeat>\n";
    return 1;
  }

  // Load data
  const char* filename = argv[1];
  const int repeat = atoi(argv[2]);

  std::ifstream myfile;
  myfile.open(filename);
  int testsSize;
  myfile >> testsSize;
  std::cout << "dataset size: " << testsSize << std::endl;
  if (testsSize <= 0) {
    std::cout << "ERROR: invalid dataset size\n";
    return -1;
  }

  float* input = (float*)malloc(sizeof(float) * 9 * testsSize);

  // host and device results
  float* result = (float*)malloc(sizeof(float) * 21 * testsSize);
  float* result_h = (float*)malloc(sizeof(float) * 21 * testsSize);

  int count = 0;
  for (int i = 0; i < testsSize; i++)
    for (int j = 0; j < 9; j++) myfile >> input[count++];
  myfile.close();

  ocl_env env;
  ocl_init(env, opt);

  // SVD 3x3 on a GPU 
  runDevice(env, input, result, testsSize, repeat);

  // run CPU 3x3 to verify results
  bool ok = true;
  svd3x3_ref(input, result_h, testsSize);

  for (int i = 0; i < testsSize; i++)
  {
    if (fabsf(result[i] - result_h[i]) > 1e-3) {
      std::cout << result[i] << " " << result_h[i] << std::endl;
      ok = false;
      break;
    }
  }

  if (ok)
    std::cout << "PASS\n";
  else
    std::cout << "FAIL\n";

  free(input);
  free(result);
  free(result_h);
  return 0;
}
