#include <iostream>
#include <new>
#include <cmath>
#include <chrono>
#include "ocl_common.h"

#define BLOCK_SIZE 16

#ifdef DOUBLE_PRECISION
  #define SQRT sqrt
  #define FABS fabs
  #define FP double
  // OpenCL C build options / SPIR-V variant matching this precision
  #define KERNEL_BUILD_OPTIONS OCL_BUILD_OPTIONS " -DDOUBLE_PRECISION"
  #define KERNEL_SPIRV_NAME "kernels_f64"
#else
  #define SQRT sqrtf
  #define FABS fabsf
  #define FP float
  #define KERNEL_BUILD_OPTIONS OCL_BUILD_OPTIONS
  #define KERNEL_SPIRV_NAME "kernels_f32"
#endif


/**
 * Each element of the product matrix c[i][j] is computed from a unique row and
 * column of the factor matrices, a[i][k] and b[k][j]
 */

// Matrix size constants.
constexpr int m_size = 768 * 8;  // Must be a multiple of 8.
constexpr int M = m_size / 8;
constexpr int N = m_size / 4;
constexpr int P = m_size / 2;

#ifdef VERIFY
#include "verify.h"
#endif

// OpenCL kernel (kernels.cl): hellinger

int main(int argc, char** argv)
{
  ocl_options opt = ocl_parse_args(argc, argv);

  if (argc != 2) {
    printf("Usage: %s [--spirv[=file]] <repeat>\n", argv[0]);
    return 1;
  }
  const int repeat = atoi(argv[1]);

  int i, j;

  // 2D arrays on host side.
  FP(*a_host)[N] = new FP[M][N];
  FP(*b_host)[P] = new FP[N][P];
  // host-side cpu result
  FP(*c_host)[P] = new FP[M][P];
  // host-side gpu result
  FP(*c_back)[P] = new FP[M][P];

  for (i = 0; i < M; i++)
    for (j = 0; j < N; j++)
      a_host[i][j] = (FP)1.0 / N;

  srand(123);
  for (i = 0; i < N; i++)
    for (j = 0; j < P; j++)
      b_host[i][j] = rand() % 256;

  for (j = 0; j < P; j++) { 
    FP sum = 0;
    for (i = 0; i < N; i++)
      sum += b_host[i][j];
    for (i = 0; i < N; i++)
      b_host[i][j] /= sum;
  }

  ocl_env env;
  ocl_init(env, opt, "kernels", KERNEL_BUILD_OPTIONS, false, KERNEL_SPIRV_NAME);
  cl_kernel k_hellinger = ocl_kernel(env, "hellinger");

  cl_mem a_device = ocl_buffer(env, CL_MEM_READ_WRITE, sizeof(FP)*M*N);
  cl_mem b_device = ocl_buffer(env, CL_MEM_READ_WRITE, sizeof(FP)*N*P);
  cl_mem c_device = ocl_buffer(env, CL_MEM_READ_WRITE, sizeof(FP)*M*P);

  OCL_CHECK(clEnqueueWriteBuffer(env.queue, a_device, CL_TRUE, 0, sizeof(FP)*M*N, a_host, 0, NULL, NULL));
  OCL_CHECK(clEnqueueWriteBuffer(env.queue, b_device, CL_TRUE, 0, sizeof(FP)*N*P, b_host, 0, NULL, NULL));

  unsigned int grid_cols = (P + BLOCK_SIZE - 1) / BLOCK_SIZE;
  unsigned int grid_rows = (M + BLOCK_SIZE - 1) / BLOCK_SIZE;
  size_t dimGrid[2] = {grid_cols, grid_rows};
  size_t dimBlock[2] = {BLOCK_SIZE, BLOCK_SIZE};

  ocl_set_args(k_hellinger, a_device, b_device, c_device, (cl_int)M, (cl_int)N, (cl_int)P);

  OCL_CHECK(clFinish(env.queue));
  auto start = std::chrono::steady_clock::now();

  for (int i = 0; i < repeat; i++)
    ocl_launch(env, k_hellinger, 2, dimGrid, dimBlock);

  OCL_CHECK(clFinish(env.queue));
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::cout << "Average kernel execution time " << (time * 1e-9f) / repeat << " (s)\n";

  // the CUDA version copies sizeof(int)*M*P bytes (kept as is)
  OCL_CHECK(clEnqueueReadBuffer(env.queue, c_device, CL_TRUE, 0, sizeof(int)*M*P, c_back, 0, NULL, NULL));

  std::cout << "Problem size: c(" << M << "," << P << ") = a(" << M << "," << N
            << ") * b(" << N << "," << P << ")\n";

#ifdef VERIFY
  VerifyResult(a_host, b_host, c_host, c_back);
#endif

  delete[] a_host;
  delete[] b_host;
  delete[] c_host;
  delete[] c_back;
  clReleaseMemObject(a_device);
  clReleaseMemObject(b_device);
  clReleaseMemObject(c_device);
  clReleaseKernel(k_hellinger);
  return 0;
}
