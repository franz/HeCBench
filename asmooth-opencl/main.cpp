#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <chrono>
#include "ocl_common.h"

#include "reference.cpp"

int main(int argc, char* argv[]) {
  ocl_options opt = ocl_parse_args(argc, argv);

  if (argc != 5) {
     printf("./%s [--spirv[=file]] <image dimension> <threshold> <max box size> <iterations>\n", argv[0]);
     exit(1);
  }

  // only a square image is supported
  const int Lx = atoi(argv[1]);
  const int Ly = Lx;
  const int size = Lx * Ly;

  const int Threshold = atoi(argv[2]);
  const int MaxRad = atoi(argv[3]);
  const int repeat = atoi(argv[4]);
 
  const size_t size_bytes = size * sizeof(float);
  const size_t box_bytes = size * sizeof(int);

  // input image
  float *img = (float*) malloc (size_bytes);

  // host and device results
  float *norm = (float*) malloc (size_bytes);
  float *h_norm = (float*) malloc (size_bytes);

  int *box = (int*) malloc (box_bytes);
  int *h_box = (int*) malloc (box_bytes);

  float *out = (float*) malloc (size_bytes);
  float *h_out = (float*) malloc (size_bytes);

  srand(123);
  for (int i = 0; i < size; i++) {
    img[i] = rand() % 256;
    norm[i] = box[i] = out[i] = 0;
  }

  ocl_env env;
  ocl_init(env, opt);
  cl_kernel k_smoothing = ocl_kernel(env, "smoothingFilter");
  cl_kernel k_normalize = ocl_kernel(env, "normalizeFilter");
  cl_kernel k_out = ocl_kernel(env, "outFilter");

  cl_mem d_img = ocl_buffer(env, CL_MEM_READ_WRITE, size_bytes);

  cl_mem d_norm = ocl_buffer(env, CL_MEM_READ_WRITE, size_bytes);

  cl_mem d_box = ocl_buffer(env, CL_MEM_READ_WRITE, box_bytes);

  cl_mem d_out = ocl_buffer(env, CL_MEM_READ_WRITE, size_bytes);

  size_t grids[2] = {(size_t)(Lx+15)/16, (size_t)(Ly+15)/16};
  size_t blocks[2] = {16, 16};

  ocl_set_args(k_smoothing, Lx, Ly, Threshold, MaxRad, d_img, d_box, d_norm);
  ocl_set_args(k_normalize, Lx, Ly, d_img, d_norm);
  ocl_set_args(k_out, Lx, Ly, d_img, d_box, d_out);

  // reset output
  OCL_CHECK(clEnqueueWriteBuffer(env.queue, d_out, CL_TRUE, 0, size_bytes, out, 0, NULL, NULL));

  double time = 0;

  for (int i = 0; i < repeat; i++) {
    // restore input image
    OCL_CHECK(clEnqueueWriteBuffer(env.queue, d_img, CL_TRUE, 0, size_bytes, img, 0, NULL, NULL));
    // reset norm
    OCL_CHECK(clEnqueueWriteBuffer(env.queue, d_norm, CL_TRUE, 0, size_bytes, norm, 0, NULL, NULL));

    OCL_CHECK(clFinish(env.queue));
    auto start = std::chrono::steady_clock::now();

    // launch three kernels
    ocl_launch(env, k_smoothing, 2, grids, blocks);
    ocl_launch(env, k_normalize, 2, grids, blocks);
    ocl_launch(env, k_out, 2, grids, blocks);

    OCL_CHECK(clFinish(env.queue));
    auto end = std::chrono::steady_clock::now();
    time += std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  }

  printf("Average filtering time %lf (s)\n", (time * 1e-9) / repeat);

  OCL_CHECK(clEnqueueReadBuffer(env.queue, d_out, CL_TRUE, 0, size_bytes, out, 0, NULL, NULL));
  OCL_CHECK(clEnqueueReadBuffer(env.queue, d_box, CL_TRUE, 0, box_bytes, box, 0, NULL, NULL));
  OCL_CHECK(clEnqueueReadBuffer(env.queue, d_norm, CL_TRUE, 0, size_bytes, norm, 0, NULL, NULL));

  // verify
  reference (Lx, Ly, Threshold, MaxRad, img, h_box, h_norm, h_out);
  verify(size, MaxRad, norm, h_norm, out, h_out, box, h_box);

  clReleaseMemObject(d_img);
  clReleaseMemObject(d_norm);
  clReleaseMemObject(d_box);
  clReleaseMemObject(d_out);
  clReleaseKernel(k_smoothing);
  clReleaseKernel(k_normalize);
  clReleaseKernel(k_out);
  free(img);
  free(norm);
  free(h_norm);
  free(box);
  free(h_box);
  free(out);
  free(h_out);
  return 0;
}
