/*
 * Copyright 2014      ARM Ltd.
 *
 * Use of this software is governed by the MIT license
 *
 * Compared to the original C example, the cpu and gpu results 
 * are compared for verification. -Zheming Jin
 *   
 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <chrono>
#include "ocl_common.h"

#define REPEAT 1000
#define N 370
#define LDAT N
#define INCX 1
#define INCY 1
#define AT_SIZE (N * LDAT)
#define X_SIZE (N * INCX)
#define Y_SIZE (N * INCY)

struct ComplexFloat {
    float Re;
    float Im;
};


void chemv_cpu(float alpha_re, float alpha_im, float beta_re, float beta_im,
               struct ComplexFloat AT[AT_SIZE], struct ComplexFloat X[X_SIZE],
               struct ComplexFloat Y[Y_SIZE])
{
  for (int i0 = 0; i0 <= (N - 1); i0 += 1) {
    float var5_Re;
    float var5_Im;
    var5_Re =
      ((Y[i0 * INCY + 0].Re * beta_re) - (Y[i0 * INCY + 0].Im * beta_im));
    var5_Im =
      ((Y[i0 * INCY + 0].Im * beta_re) + (Y[i0 * INCY + 0].Re * beta_im));
    Y[i0 * INCY + 0].Re = var5_Re;
    Y[i0 * INCY + 0].Im = var5_Im;
  }

  for (int i1 = 0; i1 <= ((N - 1) + 1) - 1; i1 += 1) {
    float var2_Re;
    float var3_Im;
    float var2_Im;
    float var4_Im;
    float var4_Re;
    float var3_Re;
    var2_Re = (alpha_re * AT[i1 * LDAT + i1].Re);
    var2_Im = (alpha_im * AT[i1 * LDAT + i1].Re);
    var3_Re = ((var2_Re * X[i1 * INCX + 0].Re) - (var2_Im * X[i1 * INCX + 0].Im));
    var3_Im = ((var2_Im * X[i1 * INCX + 0].Re) + (var2_Re * X[i1 * INCX + 0].Im));
    var4_Re = (Y[i1 * INCY + 0].Re + var3_Re);
    var4_Im = (Y[i1 * INCY + 0].Im + var3_Im);
    Y[i1 * INCY + 0].Re = var4_Re;
    Y[i1 * INCY + 0].Im = var4_Im;
  }

  for (int i2 = 0; i2 <= ((N - 1) - 1); i2 += 1) {
    for (int i3 = 0; i3 <= (N - 1) - (1 + i2); i3 += 1) {
      float var99_Re;
      float var96_Re;
      float var98_Im;
      float var96_Im;
      float var94_Im;
      float var95_Im;
      float var94_Re;
      float var95_Re;
      float var97_Im;
      float var99_Im;
      float var97_Re;
      float var98_Re;
      var94_Re = ((alpha_re * AT[i2 * LDAT + ((1 + i2) + i3)].Re) -
          (alpha_im * (-AT[i2 * LDAT + ((1 + i2) + i3)].Im)));
      var94_Im = ((alpha_im * AT[i2 * LDAT + ((1 + i2) + i3)].Re) +
          (alpha_re * (-AT[i2 * LDAT + ((1 + i2) + i3)].Im)));
      var95_Re = ((var94_Re * X[((i3 + i2) + 1) * INCX + 0].Re) -
          (var94_Im * X[((i3 + i2) + 1) * INCX + 0].Im));
      var95_Im = ((var94_Im * X[((i3 + i2) + 1) * INCX + 0].Re) +
          (var94_Re * X[((i3 + i2) + 1) * INCX + 0].Im));
      var96_Re = (Y[i2 * INCY + 0].Re + var95_Re);
      var96_Im = (Y[i2 * INCY + 0].Im + var95_Im);
      Y[i2 * INCY + 0].Re = var96_Re;
      Y[i2 * INCY + 0].Im = var96_Im;
      var97_Re = ((alpha_re * AT[i2 * LDAT + ((1 + i2) + i3)].Re) -
          (alpha_im * AT[i2 * LDAT + ((1 + i2) + i3)].Im));
      var97_Im = ((alpha_im * AT[i2 * LDAT + ((1 + i2) + i3)].Re) +
          (alpha_re * AT[i2 * LDAT + ((1 + i2) + i3)].Im));
      var98_Re = ((var97_Re * X[i2 * INCX + 0].Re) -
          (var97_Im * X[i2 * INCX + 0].Im));
      var98_Im = ((var97_Im * X[i2 * INCX + 0].Re) +
          (var97_Re * X[i2 * INCX + 0].Im));
      var99_Re = (Y[((i3 + i2) + 1) * INCY + 0].Re + var98_Re);
      var99_Im = (Y[((i3 + i2) + 1) * INCY + 0].Im + var98_Im);
      Y[((i3 + i2) + 1) * INCY + 0].Re = var99_Re;
      Y[((i3 + i2) + 1) * INCY + 0].Im = var99_Im;
    }
  }
}

/* chemv - complex hermitian matrix-vector multiplication
 * The function body was taken from a VOBLA-generated BLAS library.
 */
void chemv_gpu(const ocl_options &opt, float alpha_re, float alpha_im, float beta_re, float beta_im,
               struct ComplexFloat AT[AT_SIZE], struct ComplexFloat X[X_SIZE],
               struct ComplexFloat Y[Y_SIZE])
{
  ocl_env env;
  ocl_init(env, opt);
  cl_kernel k_kernel0 = ocl_kernel(env, "kernel0");
  cl_kernel k_kernel1 = ocl_kernel(env, "kernel1");

  cl_mem dev_AT = ocl_buffer(env, CL_MEM_READ_WRITE, AT_SIZE * sizeof(struct ComplexFloat));
  cl_mem dev_X = ocl_buffer(env, CL_MEM_READ_WRITE, X_SIZE * sizeof(struct ComplexFloat));
  cl_mem dev_Y = ocl_buffer(env, CL_MEM_READ_WRITE, Y_SIZE * sizeof(struct ComplexFloat));

  OCL_CHECK(clEnqueueWriteBuffer(env.queue, dev_AT, CL_TRUE, 0, AT_SIZE * sizeof(struct ComplexFloat), AT, 0, NULL, NULL));
  OCL_CHECK(clEnqueueWriteBuffer(env.queue, dev_X, CL_TRUE, 0, X_SIZE * sizeof(struct ComplexFloat), X, 0, NULL, NULL));
  OCL_CHECK(clEnqueueWriteBuffer(env.queue, dev_Y, CL_TRUE, 0, Y_SIZE * sizeof(struct ComplexFloat), Y, 0, NULL, NULL));

  size_t k0_dimBlock = 32;
  size_t k0_dimGrid = 12;

  size_t k1_dimBlock = 32;
  size_t k1_dimGrid = 12;

  ocl_set_args(k_kernel0, dev_AT, dev_X, dev_Y, alpha_im, alpha_re, beta_im, beta_re);
  ocl_set_args(k_kernel1, dev_AT, dev_X, dev_Y, alpha_im, alpha_re);

  OCL_CHECK(clFinish(env.queue));
  auto start = std::chrono::steady_clock::now();

  for (int n = 0; n < REPEAT; n++)
    ocl_launch1(env, k_kernel0, k0_dimGrid, k0_dimBlock);

  for (int n = 0; n < REPEAT; n++)
    ocl_launch1(env, k_kernel1, k1_dimGrid, k1_dimBlock);

  OCL_CHECK(clFinish(env.queue));
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Average execution time of chemv kernels: %f (us)\n", (time * 1e-3f) / REPEAT);

  // Verification: the timed loops apply kernel0/kernel1 REPEAT times, which
  // makes Y overflow; recompute one chemv (one launch of each kernel) from the
  // original Y, matching the CPU reference.
  OCL_CHECK(clEnqueueWriteBuffer(env.queue, dev_Y, CL_TRUE, 0, Y_SIZE * sizeof(struct ComplexFloat), Y, 0, NULL, NULL));
  ocl_launch1(env, k_kernel0, k0_dimGrid, k0_dimBlock);
  ocl_launch1(env, k_kernel1, k1_dimGrid, k1_dimBlock);

  OCL_CHECK(clEnqueueReadBuffer(env.queue, dev_Y, CL_TRUE, 0, Y_SIZE * sizeof(struct ComplexFloat), Y, 0, NULL, NULL));
  clReleaseMemObject(dev_AT);
  clReleaseMemObject(dev_X);
  clReleaseMemObject(dev_Y);
  clReleaseKernel(k_kernel0);
  clReleaseKernel(k_kernel1);
}

int main(int argc, char* argv[]) {
  ocl_options opt = ocl_parse_args(argc, argv);
  if (argc != 1) {
    printf("Usage: %s [--spirv[=file]]\n", argv[0]);
    return 1;
  }

  struct ComplexFloat AT[AT_SIZE];
  struct ComplexFloat X[X_SIZE];
  struct ComplexFloat Y_cpu[Y_SIZE];
  struct ComplexFloat Y_gpu[Y_SIZE];

  for (int i = 0; i < N; i++) {
    X[i * INCX + 0] = (struct ComplexFloat){static_cast<float>(i + 5), static_cast<float>(i * 2)};
    Y_cpu[i * INCY + 0] = (struct ComplexFloat){static_cast<float>(i * 3), static_cast<float>(i + 7)};
    Y_gpu[i * INCY + 0] = (struct ComplexFloat){static_cast<float>(i * 3), static_cast<float>(i + 7)};
    for (int j = 0; j < LDAT; j++) {
      AT[i * LDAT + j] = (struct ComplexFloat){static_cast<float>(i + j), static_cast<float>(i + 3)};
    }
  }

  const float alpha_re = 3.14f;
  const float alpha_im = 1.59f;
  const float beta_re = 2.71f;
  const float beta_im = 8.28f;

  chemv_cpu(alpha_re, alpha_im, beta_re, beta_im, AT, X, Y_cpu);
  chemv_gpu(opt, alpha_re, alpha_im, beta_re, beta_im, AT, X, Y_gpu);

  // normwise tolerance: the results are up to ~3e8 and some elements come
  // from cancellation of such large terms, so float rounding differences
  // exceed an absolute 1e-3; compare against the largest result magnitude
  float y_max = 0;
  for (int i = 0; i < N; i++)
    y_max = fmaxf(y_max, fmaxf(fabsf(Y_cpu[i * INCY + 0].Re),
                               fabsf(Y_cpu[i * INCY + 0].Im)));
  const float tol = 1e-5f * y_max + 1e-3f;

  for (int i = 0; i < N; i++)
    if ((fabs(Y_cpu[i * INCY + 0].Re - Y_gpu[i * INCY + 0].Re) > tol) ||
        (fabs(Y_cpu[i * INCY + 0].Im - Y_gpu[i * INCY + 0].Im) > tol))
    {
      printf("%d %f %f\n", i, Y_cpu[i * INCY + 0].Re,Y_gpu[i * INCY + 0].Re);
      printf("FAILED\n");
      return EXIT_FAILURE;
    }
  printf("PASSED\n");
  return EXIT_SUCCESS;
}

