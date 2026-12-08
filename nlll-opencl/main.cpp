#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <chrono>
#include <random>
#include "ocl_common.h"
#include "reference.h"

template <typename scalar_t, typename index_t, int GPU_THREADS>
void eval(ocl_env &env,
          const int64_t nframe,
          const int64_t kdim,
          const int64_t n_classes,
          const bool size_average,
          const int64_t ignore_index,
          const scalar_t r_output,
          const scalar_t r_total_weight,
          scalar_t *h_input,
          scalar_t *h_weights,
           index_t *h_target,
          const int repeat)
{
  int64_t input_size = nframe * kdim * n_classes;
  int64_t input_size_bytes = input_size * sizeof(scalar_t);

  // one weight per class (weights are indexed by the target class)
  int64_t weights_size = n_classes;
  int64_t weights_size_bytes = weights_size * sizeof(scalar_t);

  int64_t target_size = nframe;
  int64_t target_size_bytes = target_size * sizeof(index_t);

  int output_size_bytes = sizeof(scalar_t);

  scalar_t h_output;
  scalar_t h_total_weight;

  cl_mem d_input = ocl_buffer(env, CL_MEM_READ_WRITE, input_size_bytes); 
  OCL_CHECK(clEnqueueWriteBuffer(env.queue, d_input, CL_TRUE, 0, input_size_bytes, h_input, 0, NULL, NULL));

  cl_mem d_weights = ocl_buffer(env, CL_MEM_READ_WRITE, weights_size_bytes); 
  OCL_CHECK(clEnqueueWriteBuffer(env.queue, d_weights, CL_TRUE, 0, weights_size_bytes, h_weights, 0, NULL, NULL));

  cl_mem d_target = ocl_buffer(env, CL_MEM_READ_WRITE, target_size_bytes); 
  OCL_CHECK(clEnqueueWriteBuffer(env.queue, d_target, CL_TRUE, 0, target_size_bytes, h_target, 0, NULL, NULL));

  cl_mem d_total_weight = ocl_buffer(env, CL_MEM_READ_WRITE, output_size_bytes); 
  cl_mem d_output = ocl_buffer(env, CL_MEM_READ_WRITE, output_size_bytes); 

  size_t grid = 1;
  size_t block = GPU_THREADS;

  // nll_loss_forward_reduce2d_kernel<scalar_t, scalar_t, index_t, GPU_THREADS>
  // (only <float, float, int, *> is instantiated in kernels.cl)
  char kname[64];
  snprintf(kname, sizeof(kname), "nll_loss_forward_reduce2d_kernel_%d", GPU_THREADS);
  cl_kernel kernel = ocl_kernel(env, kname);
  ocl_set_args(kernel,
               d_output,
               d_total_weight,
               d_input,
               d_target,
               d_weights,
               (cl_int)size_average,
               (cl_long)nframe,
               (cl_long)kdim,
               (cl_long)ignore_index);

  OCL_CHECK(clFinish(env.queue));
  auto start = std::chrono::steady_clock::now();

  for (int i = 0; i < repeat; i++) {
    ocl_launch1(env, kernel, grid, block);
  }
  OCL_CHECK(clFinish(env.queue));

  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("\nThread block size: %d\n", GPU_THREADS);
  printf("Average execution time of nll loss forward reduce 2D kernel: %f (us)\n",
         (time * 1e-3f) / repeat);

  OCL_CHECK(clEnqueueReadBuffer(env.queue, d_output, CL_TRUE, 0, output_size_bytes, &h_output, 0, NULL, NULL));
  OCL_CHECK(clEnqueueReadBuffer(env.queue, d_total_weight, CL_TRUE, 0, output_size_bytes, &h_total_weight, 0, NULL, NULL));

  bool ok = true;
  // the results agree with the reference to ~1e-6 (relative); an absolute
  // tolerance of 1e-1 accepted visibly wrong losses (the output is ~0.2)
  if (fabs(h_output - r_output) > 1e-4 * fabs(r_output) + 1e-5 ||
      fabs(h_total_weight - r_total_weight) > 1e-4 * fabs(r_total_weight) + 1e-5) {
    printf("%f %f %f %f\n", (float)h_output, (float)r_output, 
                            (float)h_total_weight, (float)r_total_weight);
    ok = false;
  }
  printf("%s\n", ok ? "PASS" : "FAIL");

  clReleaseMemObject(d_output);
  clReleaseMemObject(d_total_weight);
  clReleaseMemObject(d_input);
  clReleaseMemObject(d_target);
  clReleaseMemObject(d_weights);
  clReleaseKernel(kernel);
}

template <typename scalar_t, typename index_t>
void driver(ocl_env &env, char** argv) {
  const int64_t nframe = atol(argv[1]);
  const int64_t kdim = atol(argv[2]);
  const int64_t n_classes = atol(argv[3]);
  const int repeat = atoi(argv[4]);

  const int64_t input_size = nframe * kdim * n_classes;
  const int64_t input_size_bytes = input_size * sizeof(scalar_t);

  // one weight per class (weights are indexed by the target class)
  const int64_t weights_size = n_classes;
  const int64_t weights_size_bytes = weights_size * sizeof(scalar_t);

  const int64_t target_size = nframe;
  const int64_t target_size_bytes = target_size * sizeof(index_t);

  scalar_t *h_input = (scalar_t*) malloc (input_size_bytes);
  scalar_t *h_weights = (scalar_t*) malloc (weights_size_bytes);
  index_t *h_target = (index_t*) malloc (target_size_bytes);

  std::default_random_engine g (123);
  std::uniform_real_distribution<scalar_t> d1 (-1.f, 1.f);
  std::uniform_int_distribution<index_t> d2 (0, n_classes-1);

  printf("Initialization of input data may take a while..\n");
  for (int64_t i = 0; i < input_size; i++)
    h_input[i] = d1(g);

  for (int64_t i = 0; i < weights_size; i++)
    h_weights[i] = d1(g);

  for (int64_t i = 0; i < target_size; i++)
    h_target[i] = d2(g);

  const bool size_average = true;

  // the index may not necessarily be in the class range
  const int64_t ignore_index = n_classes / 2;
  
  // verify the loss function
  scalar_t r_output;
  scalar_t r_total_weight;

  reference<scalar_t, scalar_t, index_t>(
    &r_output, &r_total_weight,
    h_input, h_target, h_weights,
    size_average, nframe, kdim, ignore_index);

  #define EVAL(nThreads) \
  eval<scalar_t, index_t, nThreads>(env, nframe, kdim, n_classes, \
                                    size_average, ignore_index, \
                                    r_output, r_total_weight, \
                                    h_input, h_weights, h_target, repeat)
  EVAL(64);
  EVAL(128);
  EVAL(256);
  EVAL(512);
  EVAL(1024);

  free(h_input);
  free(h_target);
  free(h_weights);
}

int main(int argc, char* argv[])
{
  ocl_options opt = ocl_parse_args(argc, argv);

  if (argc != 5) {
    printf("Usage: %s [--spirv[=file]] <minibatch> <kdim> <classes> <repeat>\n", argv[0]);
    return 1;
  }

  printf("=========== Data type is FP32 ==========\n");
  ocl_env env;
  ocl_init(env, opt);
  driver<float, int>(env, argv);

  return 0;
}
