/*
 * Copyright (c) 2021, NVIDIA CORPORATION.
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
#include <float.h>
#include <chrono>
#include <vector>
#include "ocl_common.h"

#include "reference.cpp"

/****************************************/
void perplexity_search(ocl_env &env,
                       cl_kernel k_sigmas,
                       cl_mem distances,
                       cl_mem P,
                       const float perplexity,
                       const int epochs,
                       const float tol,
                       const int n,
                       const int dim,
                       double &time)
{
  const float desired_entropy = logf(perplexity);
  size_t grid = (n+255)/256;
  size_t block = 256;

  OCL_CHECK(clFinish(env.queue));
  auto start = std::chrono::steady_clock::now();

  ocl_set_args(k_sigmas, distances, P, perplexity, desired_entropy, epochs, tol, n, dim);
  ocl_launch1(env, k_sigmas, grid, block);

  OCL_CHECK(clFinish(env.queue));
  auto end = std::chrono::steady_clock::now();
  time += std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
}

int main(int argc, char* argv[]) {
  ocl_options opt = ocl_parse_args(argc, argv);

  if (argc != 4) {
    printf("Usage: %s [--spirv[=file]] <number of points> <perplexity> <repeat>\n", argv[0]);
    return 1;
  }
  const int n = atoi(argv[1]); // points
  const int p = atoi(argv[2]); // perplexity
  const int repeat = atoi(argv[3]);

  const int n_nbrs = 4 * p;    // neighbors
  const int max_iter = 100;    // maximum number of iterations
  const float tol = 1e-8f;     // tolerance

  srand(123); 
  std::vector<float> data(n * n_nbrs);
  std::vector<float> h_data(n * n_nbrs);
  std::vector<float> distance(n * n_nbrs);
  for (int i = 0; i < n * n_nbrs; i++) {
    distance[i] = rand() / (float)RAND_MAX;
  }

  ocl_env env;
  ocl_init(env, opt);
  cl_kernel k_sigmas = ocl_kernel(env, "sigmas_kernel");

  cl_mem d_data = ocl_buffer(env, CL_MEM_READ_WRITE, sizeof(float)*n*n_nbrs);

  cl_mem d_distance = ocl_buffer(env, CL_MEM_READ_WRITE, sizeof(float)*n*n_nbrs);

  OCL_CHECK(clEnqueueWriteBuffer(env.queue, d_distance, CL_TRUE, 0, sizeof(float)*n*n_nbrs,
                                 distance.data(), 0, NULL, NULL));

  double time = 0.0;

  for (int i = 0; i < repeat; i++)
    perplexity_search(env, k_sigmas, d_distance, d_data, p, max_iter, tol, n, n_nbrs, time);

  printf("Average kernel execution time: %f (s)\n", (time * 1e-9f) / repeat);

  OCL_CHECK(clEnqueueReadBuffer(env.queue, d_data, CL_TRUE, 0, sizeof(float)*n*n_nbrs,
                                data.data(), 0, NULL, NULL));

  // verify
  reference(distance.data(), h_data.data(), p, max_iter, tol, n, n_nbrs);

  bool ok = true;
  for (int i = 0; i < n*n_nbrs; i++) {
    if (fabsf(data[i] - h_data[i]) > 1e-3f) {
      printf("%d %f %f\n", i, data[i], h_data[i]);
      ok = false;
      break;
    }
  }
  printf("%s\n", ok ? "PASS" : "FAIL");
  
  clReleaseMemObject(d_distance);
  clReleaseMemObject(d_data);
  clReleaseKernel(k_sigmas);
  return 0;
}
