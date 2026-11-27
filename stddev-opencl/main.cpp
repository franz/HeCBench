/*
 * Copyright (c) 2018-2020, NVIDIA CORPORATION.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <chrono>
#include "ocl_common.h"
#include "reference.h"

// Kernels of the (float, int) instantiation (see kernels.cl)
static cl_kernel k_sop, k_sample;

/**
 * @brief Compute stddev of the input matrix
 *
 * Stddev operation is assumed to be performed on a given column.
 *
 * @tparam Type the data type
 * @tparam IdxType Integer type used to for addressing
 * @param std the output stddev vector
 * @param data the input matrix
 * @param D number of columns of data
 * @param N number of rows of data
 * @param sample whether to evaluate sample stddev or not. In other words,
 * whether
 *  to normalize the output using N-1 or N, for true or false, respectively
 */
template <typename Type, typename IdxType = int>
void stddev(ocl_env &env, cl_mem std, cl_mem data, IdxType D, IdxType N, bool sample) {
  static const int TPB = 256;
  static const int RowsPerThread = 4;
  static const int ColsPerBlk = 32;
  static const int RowsPerBlk = (TPB / ColsPerBlk) * RowsPerThread;
  size_t grid[2] = {(size_t)((N + (IdxType)RowsPerBlk - 1) / (IdxType)RowsPerBlk), 
                    (size_t)((D + (IdxType)ColsPerBlk - 1) / (IdxType)ColsPerBlk)};
  size_t block[2] = {TPB, 1};

  const Type zero = Type(0);
  OCL_CHECK(clEnqueueFillBuffer(env.queue, std, &zero, sizeof(Type), 0,
                                sizeof(Type) * D, 0, NULL, NULL)); // required for atomics

  ocl_set_args(k_sop, std, data, D, N);
  ocl_launch(env, k_sop, 2, grid, block);

  IdxType sampleSize = sample ? N-1 : N;
  ocl_set_args(k_sample, std, D, sampleSize);
  ocl_launch1(env, k_sample, (D+TPB-1)/TPB, TPB);
}

int main(int argc, char* argv[]) {
  ocl_options opt = ocl_parse_args(argc, argv);

  if (argc != 4) {
    printf("Usage: %s [--spirv[=file]] <D> <N> <repeat>\n", argv[0]);
    printf("D: number of columns of data (must be a multiple of 32)\n");
    printf("N: number of rows of data (at least one row)\n");
    return 1;
  }
  int D = atoi(argv[1]); // columns must be a multiple of 32
  int N = atoi(argv[2]); // at least one row
  int repeat = atoi(argv[3]);

  bool sample = true;
  long inputSize = D * N;
  long inputSizeByte = inputSize * sizeof(float);
  float *data = (float*) malloc (inputSizeByte);

  // input data 
  srand(123);
  for (int i = 0; i < N; i++)
    for (int j = 0; j < D; j++) 
      data[i*D + j] = rand() / (float)RAND_MAX; 

  ocl_env env;
  ocl_init(env, opt);
  k_sop = ocl_kernel(env, "sopKernel");
  k_sample = ocl_kernel(env, "sampleKernel");

  cl_mem d_data = ocl_buffer(env, CL_MEM_READ_WRITE, inputSizeByte);
  OCL_CHECK(clEnqueueWriteBuffer(env.queue, d_data, CL_TRUE, 0, inputSizeByte, data, 0, NULL, NULL));

  // host and device results
  long outputSize = D;
  long outputSizeByte = outputSize * sizeof(float);
  float *std  = (float*) malloc (outputSizeByte);
  float *std_ref  = (float*) malloc (outputSizeByte);
  cl_mem d_std = ocl_buffer(env, CL_MEM_READ_WRITE, outputSizeByte);

  // warmup
  stddev<float>(env, d_std, d_data, D, N, sample);

  // execute kernels on a device
  OCL_CHECK(clFinish(env.queue));
  auto start = std::chrono::steady_clock::now();

  for (int i = 0; i < repeat; i++)
    stddev<float>(env, d_std, d_data, D, N, sample);

  OCL_CHECK(clFinish(env.queue));
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Average execution time of stddev kernels: %f (s)\n", (time * 1e-9f) / repeat);

  OCL_CHECK(clEnqueueReadBuffer(env.queue, d_std, CL_TRUE, 0, outputSizeByte, std, 0, NULL, NULL));

  // verify
  stddev_ref(std_ref, data, D, N, sample);

  bool ok = true;
  for (int i = 0; i < D; i++) {
    if (fabsf(std_ref[i] - std[i]) > 1e-3) {
      ok = false;
      break;
    }
  }

  printf("%s\n", ok ? "PASS" : "FAIL");
  free(std_ref);
  free(std);
  free(data);
  clReleaseMemObject(d_std);
  clReleaseMemObject(d_data);
  clReleaseKernel(k_sop);
  clReleaseKernel(k_sample);
  return 0;
}
