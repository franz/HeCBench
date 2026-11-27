#include <stdlib.h>
#include <stdio.h>
#include <math.h>
#include <chrono>
#include "ocl_common.h"
#include "reference.h"

int main(int argc, char* argv[]) {
  ocl_options opt = ocl_parse_args(argc, argv);

  if (argc != 4) {
    printf("Usage: ./%s [--spirv[=file]] <query length> <subject length> <repeat>\n", argv[0]);
    return 1;
  }

  const int M = atoi(argv[1]);
  const int N = atoi(argv[2]);
  const int repeat = atoi(argv[3]);

  printf("Query length = %d\n", M);
  printf("Subject length = %d\n", N);

  // host side memory
  float *subject = (float*) malloc (sizeof(float)*N);
  float *lower = (float*) malloc (sizeof(float)*N);
  float *upper = (float*) malloc (sizeof(float)*N);
  float *lb = (float*) malloc (sizeof(float)*(N-M+1));
  float *lb_h = (float*) malloc (sizeof(float)*(N-M+1));
  float *avgs = (float*) malloc (sizeof(float)*(N-M+1));
  float *stds = (float*) malloc (sizeof(float)*(N-M+1));

  srand(123);
  for (int i = 0; i < N; ++i) subject[i] = (float)rand() / (float)RAND_MAX;
  for (int i = 0; i < N-M+1; ++i) avgs[i] = (float)rand() / (float)RAND_MAX;
  for (int i = 0; i < N-M+1; ++i) stds[i] = (float)rand() / (float)RAND_MAX;
  for (int i = 0; i < M; ++i) upper[i] = (float)rand() / (float)RAND_MAX;
  for (int i = 0; i < M; ++i) lower[i] = (float)rand() / (float)RAND_MAX;

  ocl_env env;
  ocl_init(env, opt);
  cl_kernel k_lb = ocl_kernel(env, "lb_keogh");

  cl_mem d_subject = ocl_buffer(env, CL_MEM_READ_WRITE, sizeof(float)*N);
  cl_mem d_avgs = ocl_buffer(env, CL_MEM_READ_WRITE, sizeof(float)*(N-M+1));
  cl_mem d_stds = ocl_buffer(env, CL_MEM_READ_WRITE, sizeof(float)*(N-M+1));
  cl_mem d_lb = ocl_buffer(env, CL_MEM_READ_WRITE, sizeof(float)*(N-M+1));
  cl_mem d_lower = ocl_buffer(env, CL_MEM_READ_WRITE, sizeof(float)*M);
  cl_mem d_upper = ocl_buffer(env, CL_MEM_READ_WRITE, sizeof(float)*M);

  OCL_CHECK(clEnqueueWriteBuffer(env.queue, d_subject, CL_TRUE, 0, sizeof(float)*N, subject, 0, NULL, NULL));
  OCL_CHECK(clEnqueueWriteBuffer(env.queue, d_avgs, CL_TRUE, 0, sizeof(float)*(N-M+1), avgs, 0, NULL, NULL));
  OCL_CHECK(clEnqueueWriteBuffer(env.queue, d_stds, CL_TRUE, 0, sizeof(float)*(N-M+1), stds, 0, NULL, NULL));
  OCL_CHECK(clEnqueueWriteBuffer(env.queue, d_lower, CL_TRUE, 0, sizeof(float)*M, lower, 0, NULL, NULL));
  OCL_CHECK(clEnqueueWriteBuffer(env.queue, d_upper, CL_TRUE, 0, sizeof(float)*M, upper, 0, NULL, NULL));

  const int blocks = 256;
  const int grids = (N-M+1 + blocks - 1) / blocks;
  int smem_size = (M+blocks)*sizeof(float);

  ocl_set_args(k_lb, d_subject, d_avgs, d_stds, d_lb, d_lower, d_upper,
               ocl_local(smem_size), (cl_int)M, (cl_int)N);

  OCL_CHECK(clFinish(env.queue));
  auto start = std::chrono::steady_clock::now();

  for (int i = 0; i < repeat; i++) {
    ocl_launch1(env, k_lb, grids, blocks);
  }

  OCL_CHECK(clFinish(env.queue));
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Average kernel execution time: %f (s)\n", (time * 1e-9f) / repeat);

  OCL_CHECK(clEnqueueReadBuffer(env.queue, d_lb, CL_TRUE, 0, sizeof(float)*(N-M+1), lb, 0, NULL, NULL));

  // verify
  reference(subject, avgs, stds, lb_h, lower, upper, M, N);
  bool ok = true;
  for (int i = 0; i < N-M+1; i++) {
    if (fabsf(lb[i] - lb_h[i]) > 1e-3f) {
      printf("%d %f %f\n", i, lb[i], lb_h[i]);
      ok = false;
      break;
    }
  }
  printf("%s\n", ok ? "PASS" : "FAIL");

  clReleaseMemObject(d_lb);
  clReleaseMemObject(d_avgs);
  clReleaseMemObject(d_stds);
  clReleaseMemObject(d_subject);
  clReleaseMemObject(d_lower);
  clReleaseMemObject(d_upper);
  clReleaseKernel(k_lb);
  free(lb);
  free(lb_h);
  free(avgs);
  free(stds);
  free(subject);
  free(lower);
  free(upper);
  return 0;
}
