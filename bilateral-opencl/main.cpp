#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "ocl_common.h"
#include <chrono>
#include "reference.h"

// bilateralFilter<R> kernels: see kernels.cl (bilateralFilter_3/_6/_9)

//
// reference https://en.wikipedia.org/wiki/Bilateral_filter
//
int main(int argc, char *argv[]) {

  ocl_options opt = ocl_parse_args(argc, argv);

  if (argc != 6) {
    printf("Usage: %s [--spirv[=file]] <image width> <image height> <intensity> <spatial> <repeat>\n",
            argv[0]);
    return 1;
  }

  // image dimensions
  int w = atoi(argv[1]);
  int h = atoi(argv[2]);
  const int img_size = w*h;

   // As the range parameter increases, the bilateral filter gradually 
   // approaches Gaussian convolution more closely because the range 
   // Gaussian widens and flattens, which means that it becomes nearly
   // constant over the intensity interval of the image.
  float variance_I = atof(argv[3]);

   // As the spatial parameter increases, the larger features get smoothened.
  float variance_spatial = atof(argv[4]);

  // square of the height of the curve peak
  float a_square = 0.5f / (variance_I * (float)M_PI);

  int repeat = atoi(argv[5]);

  ocl_env env;
  ocl_init(env, opt);
  cl_kernel k_bf3 = ocl_kernel(env, "bilateralFilter_3");
  cl_kernel k_bf6 = ocl_kernel(env, "bilateralFilter_6");
  cl_kernel k_bf9 = ocl_kernel(env, "bilateralFilter_9");

  cl_mem d_dst = ocl_buffer(env, CL_MEM_READ_WRITE, img_size * sizeof(float));
  cl_mem d_src = ocl_buffer(env, CL_MEM_READ_WRITE, img_size * sizeof(float));

  float *h_src = (float*) malloc (img_size * sizeof(float));
  // host and device results
  float *h_dst = (float*) malloc (img_size * sizeof(float));
  float *r_dst = (float*) malloc (img_size * sizeof(float));

  srand(123);
  for (int i = 0; i < img_size; i++)
    h_src[i] = rand() % 256;

  OCL_CHECK(clEnqueueWriteBuffer(env.queue, d_src, CL_TRUE, 0, img_size * sizeof(float), h_src, 0, NULL, NULL)); 

  size_t threads[2] = {16, 16};
  size_t blocks[2] = {(size_t)(w+15)/16, (size_t)(h+15)/16};

  ocl_set_args(k_bf3, d_src, d_dst, w, h, a_square, variance_I, variance_spatial);
  ocl_set_args(k_bf6, d_src, d_dst, w, h, a_square, variance_I, variance_spatial);
  ocl_set_args(k_bf9, d_src, d_dst, w, h, a_square, variance_I, variance_spatial);

  OCL_CHECK(clFinish(env.queue));
  auto start = std::chrono::steady_clock::now();

  for (int i = 0; i < repeat; i++)
    ocl_launch(env, k_bf3, 2, blocks, threads);

  OCL_CHECK(clFinish(env.queue));
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Average kernel execution time (3x3) %f (ms)\n", (time * 1e-6f) / repeat);

  OCL_CHECK(clEnqueueReadBuffer(env.queue, d_dst, CL_TRUE, 0, img_size * sizeof(float), h_dst, 0, NULL, NULL)); 

  // verify
  bool ok = true;
  reference<3>(h_src, r_dst, w, h, a_square, variance_I, variance_spatial);
  for (int i = 0; i < w*h; i++) {
    if (fabsf(r_dst[i] - h_dst[i]) > 1e-3) {
      ok = false;
      break;
    }
  }

  OCL_CHECK(clFinish(env.queue));
  start = std::chrono::steady_clock::now();

  for (int i = 0; i < repeat; i++)
    ocl_launch(env, k_bf6, 2, blocks, threads);

  OCL_CHECK(clFinish(env.queue));
  end = std::chrono::steady_clock::now();
  time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Average kernel execution time (6x6) %f (ms)\n", (time * 1e-6f) / repeat);

  OCL_CHECK(clEnqueueReadBuffer(env.queue, d_dst, CL_TRUE, 0, img_size * sizeof(float), h_dst, 0, NULL, NULL)); 

  reference<6>(h_src, r_dst, w, h, a_square, variance_I, variance_spatial);
  for (int i = 0; i < w*h; i++) {
    if (fabsf(r_dst[i] - h_dst[i]) > 1e-3) {
      ok = false;
      break;
    }
  }

  OCL_CHECK(clFinish(env.queue));
  start = std::chrono::steady_clock::now();

  for (int i = 0; i < repeat; i++)
    ocl_launch(env, k_bf9, 2, blocks, threads);

  OCL_CHECK(clFinish(env.queue));
  end = std::chrono::steady_clock::now();
  time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Average kernel execution time (9x9) %f (ms)\n", (time * 1e-6f) / repeat);

  OCL_CHECK(clEnqueueReadBuffer(env.queue, d_dst, CL_TRUE, 0, img_size * sizeof(float), h_dst, 0, NULL, NULL)); 

  reference<9>(h_src, r_dst, w, h, a_square, variance_I, variance_spatial);
  for (int i = 0; i < w*h; i++) {
    if (fabsf(r_dst[i] - h_dst[i]) > 1e-3) {
      ok = false;
      break;
    }
  }
  printf("%s\n", ok ? "PASS" : "FAIL");

  free(h_dst);
  free(r_dst);
  free(h_src);
  clReleaseMemObject(d_dst);
  clReleaseMemObject(d_src);
  clReleaseKernel(k_bf3);
  clReleaseKernel(k_bf6);
  clReleaseKernel(k_bf9);
  return 0;
}
