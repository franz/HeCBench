#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <chrono>
#include "ocl_common.h"
#include "reference.h"

int main(int argc, char* argv[]) {
  ocl_options opt = ocl_parse_args(argc, argv);

  if (argc != 4) {
    printf("Usage: %s [--spirv[=file]] <width> <height> <repeat>\n", argv[0]);
    return 1;
  }
  const int width = atoi(argv[1]); 
  const int height = atoi(argv[2]); 
  const int repeat = atoi(argv[3]); 

  const int input_bytes = width * height * sizeof(char);
  const int output_bytes = width * height * sizeof(float);
  char* input = (char*) malloc (input_bytes);
  float* output = (float*) malloc (output_bytes);
  float* output_ref = (float*) malloc (output_bytes);
  float* output_base = (float*) malloc (output_bytes); // baseline kernel output

  srand(123);
  for (int i = 0; i < height; i++)
    for (int j = 0; j < width; j++)
      input[i * width + j] = rand() % 16;

  ocl_env env;
  ocl_init(env, opt);
  cl_kernel k_entropy = ocl_kernel(env, "entropy");
  cl_kernel k_entropy_opt = ocl_kernel(env, "entropy_opt");

  cl_mem d_input = ocl_buffer(env, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, input_bytes, input);

  cl_mem d_output = ocl_buffer(env, CL_MEM_READ_WRITE, output_bytes);

  size_t grids[2] = {(size_t)(width+15)/16, (size_t)(height+15)/16};
  size_t blocks[2] = {16, 16};

  ocl_set_args(k_entropy, d_output, d_input, height, width);

  // baseline kernel
  OCL_CHECK(clFinish(env.queue));
  auto start = std::chrono::steady_clock::now();
  
  for (int i = 0; i < repeat; i++)
    ocl_launch(env, k_entropy, 2, grids, blocks);

  OCL_CHECK(clFinish(env.queue));
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Average kernel (baseline) execution time %f (s)\n", (time * 1e-9f) / repeat);

  // save the baseline kernel output for verification
  OCL_CHECK(clEnqueueReadBuffer(env.queue, d_output, CL_TRUE, 0, output_bytes, output_base, 0, NULL, NULL));

  // optimized kernel

  float logTable[26];
  for (int i = 0; i <= 25; i++) logTable[i] = i <= 1 ? 0 : i*log2f(i);
  cl_mem d_logTable = ocl_buffer(env, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, sizeof(logTable), logTable);

  ocl_set_args(k_entropy_opt, d_output, d_input, d_logTable, height, width);
 
  OCL_CHECK(clFinish(env.queue));
  start = std::chrono::steady_clock::now();

  for (int i = 0; i < repeat; i++)
    ocl_launch(env, k_entropy_opt, 2, grids, blocks);

  OCL_CHECK(clFinish(env.queue));
  end = std::chrono::steady_clock::now();
  time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Average kernel (optimized) execution time %f (s)\n", (time * 1e-9f) / repeat);

  OCL_CHECK(clEnqueueReadBuffer(env.queue, d_output, CL_TRUE, 0, output_bytes, output, 0, NULL, NULL));

  clReleaseMemObject(d_input);
  clReleaseMemObject(d_output);
  clReleaseMemObject(d_logTable);
  clReleaseKernel(k_entropy);
  clReleaseKernel(k_entropy_opt);

  // verify
  reference(output_ref, input, height, width);

  // verify the outputs of both kernels
  bool ok = true;
  const char *failed = "";
  for (int v = 0; v < 2 && ok; v++) {
    const float *out = (v == 0) ? output_base : output;
    for (int i = 0; i < height; i++) {
      for (int j = 0; j < width; j++) {
        if (fabsf(out[i * width + j] - output_ref[i * width + j]) > 1e-3f) {
          ok = false;
          failed = (v == 0) ? "baseline" : "optimized";
          break;
        }
      }
      if (!ok) break;
    }
  }
  if (!ok) printf("Mismatch in the output of the %s kernel\n", failed);
  printf("%s\n", ok ? "PASS" : "FAIL");
 
  free(input);
  free(output);
  free(output_base);
  free(output_ref);
  return 0;
}
