#include <cstdio>
#include <cstdlib>
#include <chrono>
#include "ocl_common.h"

#define TILE_SIZE 5900
#define NTHREADS 256

// 1,2,3,4,5,6 -> 2,3,4,6,1,5
static const int d1 = 41, d2 = 13, d3 = 11, d4 = 9, d5 = 76, d6 = 50;
static const int data_size = d1 * d2 * d3 * d4 * d5 * d6;
static int repeat = 1;

static const int shape_output[] = {d2, d3, d1};
static const int shape_input[] = {d4, d5, d6};
static const float shape_output_r[] = {1.f / d2, 1.f / d3, 1.f / d1};
static const float shape_input_r[] = {1.f / d4, 1.f / d5, 1.f / d6};
static const int stride_output_local[] = {d1, d1 * d2, 1};
static const int stride_output_global[] = {1, d2, d2 * d3 * d4 * d6};
static const int stride_input[] = {d2 * d3, d2 * d3 * d4 * d6 * d1, d2 * d3 * d4};

void verify(double *input, double *output) {
  int input_offset  = 2 + d1 * (2 + d2 * (2 + d3 * (2 + d4 * (0 + 2 * d5))));
  int output_offset = 2 + d2 * (2 + d3 * (2 + d4 * (2 + d6 * (2 + 0 * d1))));
  bool error = false;
  for (size_t i = 0; i < d5; i++) {
    if (input[input_offset + i * d1 * d2 * d3 * d4] != 
        output[output_offset + i * d2 * d3 * d4 * d6 * d1]) {
      printf("FAIL\n");
      error = true;
      break;
    }
  }
  if (!error) printf("PASS\n");
}

int main(int argc, char **argv) {
  ocl_options opt = ocl_parse_args(argc, argv);

  if (argc > 1) {
    repeat = atoi(argv[1]);
  }

  double *input = new double[data_size]();
  double *output = new double[data_size]();

  for (size_t i = 0; i < data_size; i++) {
    input[i] = i;
  }

  const int nblocks = d4 * d5 * d6;
  const int tile_size = d1 * d2 * d3;
  const int dim_output = 3;
  const int dim_input = 3;

  ocl_env env;
  ocl_init(env, opt);
  cl_kernel k_transpose = ocl_kernel(env, "tensor_transpose");

  cl_mem d_output = ocl_buffer(env, CL_MEM_READ_WRITE, data_size * sizeof(double));
  cl_mem d_input = ocl_buffer(env, CL_MEM_READ_WRITE, data_size * sizeof(double));
  cl_mem d_shape_input = ocl_buffer(env, CL_MEM_READ_WRITE, dim_input * sizeof(int));
  cl_mem d_shape_input_r = ocl_buffer(env, CL_MEM_READ_WRITE, dim_input * sizeof(float));
  cl_mem d_shape_output = ocl_buffer(env, CL_MEM_READ_WRITE, dim_output * sizeof(int));
  cl_mem d_shape_output_r = ocl_buffer(env, CL_MEM_READ_WRITE, dim_output * sizeof(float));
  cl_mem d_stride_input = ocl_buffer(env, CL_MEM_READ_WRITE, dim_input * sizeof(int));
  cl_mem d_stride_output_local = ocl_buffer(env, CL_MEM_READ_WRITE, dim_output * sizeof(int));
  cl_mem d_stride_output_global = ocl_buffer(env, CL_MEM_READ_WRITE, dim_output * sizeof(int));

  OCL_CHECK(clEnqueueWriteBuffer(env.queue, d_input, CL_TRUE, 0,
      data_size * sizeof(double), input, 0, NULL, NULL));
  OCL_CHECK(clEnqueueWriteBuffer(env.queue, d_shape_input, CL_TRUE, 0,
      dim_input * sizeof(int), shape_input, 0, NULL, NULL));
  OCL_CHECK(clEnqueueWriteBuffer(env.queue, d_shape_input_r, CL_TRUE, 0,
      dim_input * sizeof(float), shape_input_r, 0, NULL, NULL));
  OCL_CHECK(clEnqueueWriteBuffer(env.queue, d_shape_output, CL_TRUE, 0,
      dim_output * sizeof(int), shape_output, 0, NULL, NULL));
  OCL_CHECK(clEnqueueWriteBuffer(env.queue, d_shape_output_r, CL_TRUE, 0,
      dim_output * sizeof(float), shape_output_r, 0, NULL, NULL));
  OCL_CHECK(clEnqueueWriteBuffer(env.queue, d_stride_input, CL_TRUE, 0,
      dim_input * sizeof(int), stride_input, 0, NULL, NULL));
  OCL_CHECK(clEnqueueWriteBuffer(env.queue, d_stride_output_local, CL_TRUE, 0,
      dim_output * sizeof(int), stride_output_local, 0, NULL, NULL));
  OCL_CHECK(clEnqueueWriteBuffer(env.queue, d_stride_output_global, CL_TRUE, 0,
      dim_output * sizeof(int), stride_output_global, 0, NULL, NULL));

  ocl_set_args(k_transpose,
      (cl_int)dim_input, 
      (cl_int)dim_output, 
      (cl_int)nblocks, 
      (cl_int)tile_size,
      d_shape_input, 
      d_shape_output,
      d_shape_input_r,
      d_shape_output_r,
      d_stride_input,
      d_stride_output_local,
      d_stride_output_global,
      d_input, d_output);

  OCL_CHECK(clFinish(env.queue));
  auto start = std::chrono::steady_clock::now();

  for (int i = 0; i < repeat; ++i) {
    ocl_launch1(env, k_transpose, nblocks, NTHREADS);
  }

  OCL_CHECK(clFinish(env.queue));
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Average kernel execution time: %f (ms)\n", (time * 1e-6f) / repeat);

  OCL_CHECK(clEnqueueReadBuffer(env.queue, d_output, CL_TRUE, 0,
      data_size * sizeof(double), output, 0, NULL, NULL));
  clReleaseMemObject(d_output);
  clReleaseMemObject(d_input);
  clReleaseMemObject(d_shape_input);
  clReleaseMemObject(d_shape_input_r);
  clReleaseMemObject(d_shape_output);
  clReleaseMemObject(d_shape_output_r);
  clReleaseMemObject(d_stride_input);
  clReleaseMemObject(d_stride_output_local);
  clReleaseMemObject(d_stride_output_global);
  clReleaseKernel(k_transpose);

  verify(input, output);

  delete [] input;
  delete [] output;
  return 0;
}
