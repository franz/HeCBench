#include <stdio.h>
#include <stdlib.h>
#include <chrono>
#include <math.h>
#include "ocl_common.h"
#include "reference.h"

int main(int argc, char* argv[])
{
  ocl_options opt = ocl_parse_args(argc, argv);

  if (argc != 4) {
    printf("Usage: %s [--spirv[=file]] <vector size> <number of time steps> <repeat>\n", argv[0]);
    return 1;
  }

  const int vector_size = atoi(argv[1]);
  const int time_step = atoi(argv[2]);
  const int repeat = atoi(argv[3]);

  size_t size_bytes = vector_size * sizeof(float);

  float *m = (float*) malloc (size_bytes);
  float *v = (float*) malloc (size_bytes);
  float *g = (float*) malloc (size_bytes);
  float *p = (float*) malloc (size_bytes);
  float *r = (float*) malloc (size_bytes);

  srand(123);
  for (int i = 0; i < vector_size; i++) {
    m[i] = rand() / (float)RAND_MAX;
    v[i] = rand() / (float)RAND_MAX;
    g[i] = rand() / (float)RAND_MAX;
    r[i] = p[i] = rand() / (float)RAND_MAX;
  }

  ocl_env env;
  ocl_init(env, opt);
  cl_kernel k_adam = ocl_kernel(env, "adam");

  cl_mem d_m = ocl_buffer(env, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, size_bytes, m);
  cl_mem d_v = ocl_buffer(env, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, size_bytes, v);
  cl_mem d_g = ocl_buffer(env, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, size_bytes, g);
  cl_mem d_p = ocl_buffer(env, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, size_bytes, p);

  // Arbitrary constants
  const float step_size = 1e-3f;
  const float decay = 0.5f;
  const float beta1 = 0.9f;
  const float beta2 = 0.999f;
  const float eps = 1e-8f;
  const float grad_scale = 256.f;

  const int threadsPerBlock = 256;
  const size_t grids = (vector_size+threadsPerBlock-1) / threadsPerBlock;
  const size_t blocks = threadsPerBlock;

  adamMode_t mode = ADAM_MODE_0;

  ocl_set_args(k_adam,
      d_p, d_m, d_v, d_g,
      beta1, beta2,
      eps,
      grad_scale,
      step_size,
      time_step,
      (cl_ulong)vector_size,
      (cl_int)mode,
      decay);

  OCL_CHECK(clFinish(env.queue));
  auto start = std::chrono::steady_clock::now();

  for (int i = 0; i < repeat; i++) {
    ocl_launch1(env, k_adam, grids, blocks);
  }

  OCL_CHECK(clFinish(env.queue));
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Average kernel execution time %f (ms)\n", time * 1e-6f / repeat);

  OCL_CHECK(clEnqueueReadBuffer(env.queue, d_p, CL_TRUE, 0, size_bytes, p, 0, NULL, NULL));

  clReleaseMemObject(d_p);
  clReleaseMemObject(d_m);
  clReleaseMemObject(d_v);
  clReleaseMemObject(d_g);
  clReleaseKernel(k_adam);

  // verify
  reference<float, float>(
    repeat,
    r, m, v, g,
    beta1, beta2,
    eps,
    grad_scale,
    step_size,
    time_step,
    vector_size,
    mode,
    decay);

  bool ok = true;
  for (int i = 0; i < vector_size; i++) {
    if (r[i] - p[i] > 1e-3f) {
      ok = false;
      break;
    }
  }
  printf("%s\n", ok ? "PASS" : "FAIL");

  free(p);
  free(m);
  free(v);
  free(g);
  free(r);
  return 0;
}
