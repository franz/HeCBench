#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <chrono>
#include <random>
#include "ocl_common.h"
#include "reference.h"

#define GPU_THREADS 256

// Kernels are instantiated for float in kernels.cl
template<typename T>
void eval_swish (ocl_env &env, const int N, const int repeat) {

  size_t size_bytes = N * sizeof(T); 

  T *h_X  = (T*) malloc (size_bytes);
  T *h_Y  = (T*) malloc (size_bytes);
  T *h_dY = (T*) malloc (size_bytes);
  T *h_dX = (T*) malloc (size_bytes);
  T *r_Y  = (T*) malloc (size_bytes);
  T *r_dX = (T*) malloc (size_bytes);

  std::default_random_engine gen (123);
  std::uniform_real_distribution<float> distr (-2.f, 2.f);
  for (int i = 0; i < N; i++) {
    h_X[i] = distr(gen);
    h_dY[i] = distr(gen);
  }

  cl_kernel k_swish = ocl_kernel(env, "SwishKernel");
  cl_kernel k_swish_grad = ocl_kernel(env, "SwishGradientKernel");

  cl_mem d_X = ocl_buffer(env, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, size_bytes, h_X);

  cl_mem d_Y = ocl_buffer(env, CL_MEM_READ_WRITE, size_bytes);

  cl_mem d_dY = ocl_buffer(env, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, size_bytes, h_dY);

  cl_mem d_dX = ocl_buffer(env, CL_MEM_READ_WRITE, size_bytes);

  size_t grid = (N + GPU_THREADS - 1) / GPU_THREADS;
  size_t block = GPU_THREADS;

  ocl_set_args(k_swish, (cl_int)N, d_X, d_Y);
  ocl_set_args(k_swish_grad, (cl_int)N, d_X, d_Y, d_dY, d_dX);

  OCL_CHECK(clFinish(env.queue));
  auto start = std::chrono::steady_clock::now();

  for (int i = 0; i < repeat; i++) 
    ocl_launch1(env, k_swish, grid, block);

  OCL_CHECK(clFinish(env.queue));
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Average execution time of Swish kernel: %f (us)\n", (time * 1e-3f) / repeat);

  start = std::chrono::steady_clock::now();

  for (int i = 0; i < repeat; i++) 
    ocl_launch1(env, k_swish_grad, grid, block);

  OCL_CHECK(clFinish(env.queue));
  end = std::chrono::steady_clock::now();
  time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Average execution time of SwishGradient kernel: %f (us)\n", (time * 1e-3f) / repeat);

  // verify
  OCL_CHECK(clEnqueueReadBuffer(env.queue, d_dX, CL_TRUE, 0, size_bytes, h_dX, 0, NULL, NULL));
  OCL_CHECK(clEnqueueReadBuffer(env.queue, d_Y, CL_TRUE, 0, size_bytes, h_Y, 0, NULL, NULL));

  reference (N, h_X, r_Y, r_dX, h_dY);

  bool ok = true;
  for (int i = 0; i < N; i++) {
    if (fabs(h_dX[i] - r_dX[i]) > 1e-3 || fabs(h_Y[i] - r_Y[i]) > 1e-3) {
      ok = false;
      break;
    }
  }
  printf("%s\n", ok ? "PASS" : "FAIL");

  clReleaseMemObject(d_X);
  clReleaseMemObject(d_Y);
  clReleaseMemObject(d_dX);
  clReleaseMemObject(d_dY);
  clReleaseKernel(k_swish);
  clReleaseKernel(k_swish_grad);

  free(h_X);
  free(h_Y);
  free(h_dX);
  free(h_dY);
  free(r_dX);
  free(r_Y);
}

int main(int argc, char* argv[])
{
  ocl_options opt = ocl_parse_args(argc, argv);

  if (argc != 3) {
    printf("Usage: %s [--spirv[=file]] <number of elements> <repeat>\n", argv[0]);
    return 1;
  }

  const int N = atoi(argv[1]);
  const int repeat = atoi(argv[2]);

  ocl_env env;
  ocl_init(env, opt);

  eval_swish<float>(env, N, repeat);

  return 0;
}
