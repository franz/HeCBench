/* Reference: https://x.momo86.net/en?p=113 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <chrono>
#include "ocl_common.h"

#define NUM_OF_BLOCKS 1048576
#define NUM_OF_THREADS 256

// host-side half2 (same layout as CUDA's half2 / OpenCL's half2);
// _Float16 conversion from float rounds to nearest even like __float2half_rn
struct half2 {
  _Float16 x;
  _Float16 y;
};

struct float2 {
  float x;
  float y;
};

static inline float2 __half22float2(const half2 h) {
  float2 f;
  f.x = (float)h.x;
  f.y = (float)h.y;
  return f;
}

void generateInput(half2 * a, size_t size)
{
  // integers in [-65504, 65504]: all finite in half precision (65504 is
  // the largest finite half), with both signs
  for (size_t i = 0; i < size; ++i)
  {
    half2 temp;
    temp.x = (_Float16)static_cast<float>(rand() % 131009 - 65504);
    temp.y = (_Float16)static_cast<float>(rand() % 131009 - 65504);
    a[i] = temp;
  }
}

// compute the maximum of two values
int main(int argc, char *argv[])
{
  ocl_options opt = ocl_parse_args(argc, argv);

  if (argc != 2) {
    printf("Usage: %s [--spirv[=file]] <repeat>\n", argv[0]);
    return 1;
  }
  const int repeat = atoi(argv[1]);

  size_t size = (size_t)NUM_OF_BLOCKS * NUM_OF_THREADS;

  const size_t size_bytes = size * sizeof(half2);

  half2 * a, *b, *r;
  cl_mem d_a, d_b, d_r;

  a = (half2*) malloc (size_bytes);
  b = (half2*) malloc (size_bytes);
  r = (half2*) malloc (size_bytes);

  ocl_env env;
  ocl_init(env, opt);
  cl_kernel k_hmax2 = ocl_kernel(env, "hmax_half2");
  cl_kernel k_hmax = ocl_kernel(env, "hmax_half");

  d_a = ocl_buffer(env, CL_MEM_READ_WRITE, size_bytes);
  d_b = ocl_buffer(env, CL_MEM_READ_WRITE, size_bytes);
  d_r = ocl_buffer(env, CL_MEM_READ_WRITE, size_bytes);

  // initialize input values
  srand(123); 
  generateInput(a, size);
  OCL_CHECK(clEnqueueWriteBuffer(env.queue, d_a, CL_TRUE, 0, size_bytes, a, 0, NULL, NULL));

  generateInput(b, size);
  OCL_CHECK(clEnqueueWriteBuffer(env.queue, d_b, CL_TRUE, 0, size_bytes, b, 0, NULL, NULL));

  ocl_set_args(k_hmax2, d_a, d_b, d_r, (cl_ulong)size);

  for (int i = 0; i < repeat; i++)
    ocl_launch1(env, k_hmax2, NUM_OF_BLOCKS, NUM_OF_THREADS);
  OCL_CHECK(clFinish(env.queue));

  auto start = std::chrono::steady_clock::now();
  
  // run hmax2
  for (int i = 0; i < repeat; i++)
    ocl_launch1(env, k_hmax2, NUM_OF_BLOCKS, NUM_OF_THREADS);

  OCL_CHECK(clFinish(env.queue));
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Average kernel execution time %f (us)\n", (time * 1e-3f) / repeat);

  // verify
  OCL_CHECK(clEnqueueReadBuffer(env.queue, d_r, CL_TRUE, 0, size_bytes, r, 0, NULL, NULL));

  bool ok = true;
  for (size_t i = 0; i < size; ++i)
  {
    float2 fa = __half22float2(a[i]);
    float2 fb = __half22float2(b[i]);
    float2 fr = __half22float2(r[i]);
    float x = fmaxf(fa.x, fb.x);
    float y = fmaxf(fa.y, fb.y);
    if (fr.x != x || fr.y != y) {
      ok = false;
      break;
    }
  }
  printf("fp16_hmax2 %s\n", ok ?  "PASS" : "FAIL");

  ocl_set_args(k_hmax, d_a, d_b, d_r, (cl_ulong)(size*2));

  for (int i = 0; i < repeat; i++)
    ocl_launch1(env, k_hmax, NUM_OF_BLOCKS, NUM_OF_THREADS);
  OCL_CHECK(clFinish(env.queue));

  start = std::chrono::steady_clock::now();
  
  // run hmax (the size is doubled)
  for (int i = 0; i < repeat; i++)
    ocl_launch1(env, k_hmax, NUM_OF_BLOCKS, NUM_OF_THREADS);

  OCL_CHECK(clFinish(env.queue));
  end = std::chrono::steady_clock::now();
  time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Average kernel execution time %f (us)\n", (time * 1e-3f) / repeat);

  OCL_CHECK(clEnqueueReadBuffer(env.queue, d_r, CL_TRUE, 0, size_bytes, r, 0, NULL, NULL));

  // verify
  ok = true;
  for (size_t i = 0; i < size; ++i)
  {
    float2 fa = __half22float2(a[i]);
    float2 fb = __half22float2(b[i]);
    float2 fr = __half22float2(r[i]);
    float x = fmaxf(fa.x, fb.x);
    float y = fmaxf(fa.y, fb.y);
    if (fr.x != x || fr.y != y) {
      ok = false;
      break;
    }
  }

  printf("fp16_hmax %s\n", ok ?  "PASS" : "FAIL");

  clReleaseMemObject(d_a);
  clReleaseMemObject(d_b);
  clReleaseMemObject(d_r);
  clReleaseKernel(k_hmax2);
  clReleaseKernel(k_hmax);
  free(a);
  free(b);
  free(r);

  return EXIT_SUCCESS;
}
