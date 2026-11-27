/*
   Shared memory speeds up performance when we need to access data frequently. 
   Here, the 1D stencil kernel adds all its neighboring data within a radius.

   The C model is added to verify the stencil result on a GPU
 */

#include <stdio.h>
#include <stdlib.h>
#include <chrono>
#include "ocl_common.h"

#define RADIUS 7
#define BLOCK_SIZE 256

int main(int argc, char* argv[]) {
  ocl_options opt = ocl_parse_args(argc, argv);

  if (argc != 3) {
    printf("Usage: %s [--spirv[=file]] <length> <repeat>\n", argv[0]);
    printf("length is a multiple of %d\n", BLOCK_SIZE);
    return 1;
  }
  const int length = atoi(argv[1]);
  const int repeat = atoi(argv[2]);

  int size = length * sizeof(int);
  int pad_size = (length + RADIUS) * sizeof(int);

  int *a, *b;
  // Alloc space for host copies of a, b, c and setup input values
  a = (int *)malloc(pad_size); 
  b = (int *)malloc(size);

  for (int i = 0; i < length+RADIUS; i++) a[i] = i;

  ocl_env env;
  ocl_init(env, opt);
  cl_kernel k_stencil_1d = ocl_kernel(env, "stencil_1d");

  // Alloc space for device copies of a, b, c
  cl_mem d_a = ocl_buffer(env, CL_MEM_READ_WRITE, pad_size);
  cl_mem d_b = ocl_buffer(env, CL_MEM_READ_WRITE, size);

  // Copy inputs to device
  OCL_CHECK(clEnqueueWriteBuffer(env.queue, d_a, CL_TRUE, 0, pad_size, a, 0, NULL, NULL));

  size_t grids = length/BLOCK_SIZE;
  size_t blocks = BLOCK_SIZE;

  ocl_set_args(k_stencil_1d, d_a, d_b);

  OCL_CHECK(clFinish(env.queue));
  auto start = std::chrono::steady_clock::now();

  // Launch kernel on GPU
  for (int i = 0; i < repeat; i++)
    ocl_launch1(env, k_stencil_1d, grids, blocks);

  OCL_CHECK(clFinish(env.queue));
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Average kernel execution time: %f (s)\n", (time * 1e-9f) / repeat);

  // Copy result back to host
  OCL_CHECK(clEnqueueReadBuffer(env.queue, d_b, CL_TRUE, 0, size, b, 0, NULL, NULL));

  // verification
  bool ok = true;
  for (int i = 0; i < 2*RADIUS; i++) {
    int s = 0;
    for (int j = i; j <= i+2*RADIUS; j++)
      s += j < RADIUS ? 0 : (a[j] - RADIUS);
    if (s != b[i]) {
      printf("Error at %d: %d (host) != %d (device)\n", i, s, b[i]);
      ok = false;
      break;
    }
  }

  for (int i = 2*RADIUS; i < length; i++) {
    int s = 0;
    for (int j = i-RADIUS; j <= i+RADIUS; j++)
      s += a[j];
    if (s != b[i]) {
      printf("Error at %d: %d (host) != %d (device)\n", i, s, b[i]);
      ok = false;
      break;
    }
  }
  printf("%s\n", ok ? "PASS" : "FAIL");

  // Cleanup
  free(a);
  free(b); 
  clReleaseMemObject(d_a); 
  clReleaseMemObject(d_b); 
  clReleaseKernel(k_stencil_1d);
  return 0;
}
