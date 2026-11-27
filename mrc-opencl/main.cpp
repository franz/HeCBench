#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <chrono>
#include <random>
#include "ocl_common.h"
#include "reference.h"

int main(int argc, char* argv[])
{
  ocl_options opt = ocl_parse_args(argc, argv);

  if (argc != 3) {
    printf("Usage: %s [--spirv[=file]] <number of elements> <repeat>\n", argv[0]);
    return 1;
  }
  const int length = atoi(argv[1]);
  const int repeat = atoi(argv[2]);

  size_t size_bytes = length * sizeof(float);

  float *h_X1  = (float*) malloc (size_bytes);
  float *h_X2  = (float*) malloc (size_bytes);
  float *h_O   = (float*) malloc (size_bytes);
    int *h_Y   = (  int*) malloc (size_bytes);
  float *h_dX1 = (float*) malloc (size_bytes);
  float *h_dX2 = (float*) malloc (size_bytes);
  float *r_dX1 = (float*) malloc (size_bytes);
  float *r_dX2 = (float*) malloc (size_bytes);

  const float m = 0.01;  // margin

  std::default_random_engine g (123);
  std::uniform_real_distribution<float> distr (-2.f, 2.f);
  for (int i = 0; i < length; i++) {
    h_X1[i] = distr(g);
    h_X2[i] = distr(g);
    h_O[i] = distr(g);
    h_Y[i] = (distr(g) < 0) ? -1 : 1;
  }

  ocl_env env;
  ocl_init(env, opt);
  cl_kernel k_mrc = ocl_kernel(env, "MRCGradient");
  cl_kernel k_mrc2 = ocl_kernel(env, "MRCGradient2");

  cl_mem d_X1 = ocl_buffer(env, CL_MEM_READ_WRITE, size_bytes);
  OCL_CHECK(clEnqueueWriteBuffer(env.queue, d_X1, CL_TRUE, 0, size_bytes, h_X1, 0, NULL, NULL));

  cl_mem d_X2 = ocl_buffer(env, CL_MEM_READ_WRITE, size_bytes);
  OCL_CHECK(clEnqueueWriteBuffer(env.queue, d_X2, CL_TRUE, 0, size_bytes, h_X2, 0, NULL, NULL));

  cl_mem d_O = ocl_buffer(env, CL_MEM_READ_WRITE, size_bytes);
  OCL_CHECK(clEnqueueWriteBuffer(env.queue, d_O, CL_TRUE, 0, size_bytes, h_O, 0, NULL, NULL));

  cl_mem d_Y = ocl_buffer(env, CL_MEM_READ_WRITE, size_bytes);
  OCL_CHECK(clEnqueueWriteBuffer(env.queue, d_Y, CL_TRUE, 0, size_bytes, h_Y, 0, NULL, NULL));

  cl_mem d_dX1 = ocl_buffer(env, CL_MEM_READ_WRITE, size_bytes);
  cl_mem d_dX2 = ocl_buffer(env, CL_MEM_READ_WRITE, size_bytes);

  size_t grid = (length + 255) / 256;
  size_t block = 256;

  ocl_set_args(k_mrc, length, d_Y, d_X1, d_X2, d_O, m, d_dX1, d_dX2);
  ocl_set_args(k_mrc2, length, d_Y, d_X1, d_X2, d_O, m, d_dX1, d_dX2);

  // warmup
  for (int i = 0; i < repeat; i++) {
    ocl_launch1(env, k_mrc, grid, block);
    ocl_launch1(env, k_mrc2, grid, block);
  }

  OCL_CHECK(clFinish(env.queue));
  auto start = std::chrono::steady_clock::now();

  for (int i = 0; i < repeat; i++) 
    ocl_launch1(env, k_mrc, grid, block);

  OCL_CHECK(clFinish(env.queue));
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Average execution time of MRC kernel: %f (us)\n", (time * 1e-3f) / repeat);

  start = std::chrono::steady_clock::now();

  for (int i = 0; i < repeat; i++) 
    ocl_launch1(env, k_mrc2, grid, block);

  OCL_CHECK(clFinish(env.queue));
  end = std::chrono::steady_clock::now();
  time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Average execution time of MRC2 kernel: %f (us)\n", (time * 1e-3f) / repeat);

  // verify
  OCL_CHECK(clEnqueueReadBuffer(env.queue, d_dX1, CL_TRUE, 0, size_bytes, h_dX1, 0, NULL, NULL));
  OCL_CHECK(clEnqueueReadBuffer(env.queue, d_dX2, CL_TRUE, 0, size_bytes, h_dX2, 0, NULL, NULL));

  reference (length, h_Y, h_X1, h_X2, h_O, m, r_dX1, r_dX2);

  bool ok = true;
  for (int i = 0; i < length; i++) {
    if (fabs(h_dX1[i] - r_dX1[i]) > 1e-3 || fabs(h_dX2[i] - r_dX2[i]) > 1e-3) {
      ok = false;
      break;
    }
  }
  printf("%s\n", ok ? "PASS" : "FAIL");

  clReleaseMemObject(d_X1);
  clReleaseMemObject(d_X2);
  clReleaseMemObject(d_O);
  clReleaseMemObject(d_Y);
  clReleaseMemObject(d_dX1);
  clReleaseMemObject(d_dX2);
  clReleaseKernel(k_mrc);
  clReleaseKernel(k_mrc2);

  free(h_X1);
  free(h_X2);
  free(h_O);
  free(h_Y);
  free(h_dX1);
  free(h_dX2);

  return 0;
}
