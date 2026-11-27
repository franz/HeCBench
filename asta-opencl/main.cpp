/*
 * Copyright (c) 2016 University of Cordoba and University of Illinois
 * All rights reserved.
 *
 * Developed by:    IMPACT Research Group
 *                  University of Cordoba and University of Illinois
 *                  http://impact.crhc.illinois.edu/
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * with the Software without restriction, including without limitation the 
 * rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
 * sell copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 *      > Redistributions of source code must retain the above copyright notice,
 *        this list of conditions and the following disclaimers.
 *      > Redistributions in binary form must reproduce the above copyright
 *        notice, this list of conditions and the following disclaimers in the
 *        documentation and/or other materials provided with the distribution.
 *      > Neither the names of IMPACT Research Group, University of Cordoba, 
 *        University of Illinois nor the names of its contributors may be used 
 *        to endorse or promote products derived from this Software without 
 *        specific prior written permission.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE 
 * CONTRIBUTORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS WITH
 * THE SOFTWARE.
 *
 */

#include <unistd.h>
#include <string.h>
#include <assert.h>
#include <vector>
#include <algorithm>  // for_each
#include <chrono>
#include "ocl_common.h"

#include "support/common.h"
#include "support/verify.h"

// Params ---------------------------------------------------------------------
struct Params {

  int device;
  int n_gpu_threads;
  int n_gpu_blocks;
  int n_warmup;
  int n_reps;
  int m;
  int n;
  int s;

  Params(int argc, char **argv) {
    device        = 0;
    n_gpu_threads = 64;
    n_gpu_blocks  = 16;
    n_warmup      = 10;
    n_reps        = 100;
    m             = 197;
    n             = 35588;
    s             = 32;
    int opt;
    while((opt = getopt(argc, argv, "hd:i:g:w:r:m:n:s:")) >= 0) {
      switch(opt) {
        case 'h':
          usage();
          exit(0);
          break;
        case 'i': n_gpu_threads = atoi(optarg); break;
        case 'g': n_gpu_blocks  = atoi(optarg); break;
        case 'w': n_warmup      = atoi(optarg); break;
        case 'r': n_reps        = atoi(optarg); break;
        case 'm': m             = atoi(optarg); break;
        case 'n': n             = atoi(optarg); break;
        case 's': s             = atoi(optarg); break;
        default:
            fprintf(stderr, "\nUnrecognized option!\n");
            usage();
            exit(0);
      }
    }
  }

  void usage() {
    fprintf(stderr,
        "\nUsage:  ./trns [--spirv[=file]] [options]"
        "\n"
        "\nGeneral options:"
        "\n    -h        help"
        "\n    -i <I>    # of device threads per block (default=64)"
        "\n    -g <G>    # of device blocks (default=16)"
        "\n    -w <W>    # of untimed warmup iterations (default=10)"
        "\n    -r <R>    # of timed repetition iterations (default=100)"
        "\n"
        "\nBenchmark-specific options:"
        "\n    -m <M>    matrix height (default=197)"
        "\n    -n <N>    matrix width (default=35588)"
        "\n    -s <M>    super-element size (default=32)"
        "\n");
  }
};

// Input Data -----------------------------------------------------------------
void read_input(T *x_vector, const Params &p) {
  int tiled_n = divceil(p.n, p.s);
  int in_size = p.m * tiled_n * p.s;
  srand(5432);
  for(int i = 0; i < in_size; i++) {
    x_vector[i] = ((T)(rand() % 100) / 100);
  }
}

// Main ------------------------------------------------------------------------------------------
int main(int argc, char **argv) {

  ocl_options opt = ocl_parse_args(argc, argv);

  const Params p(argc, argv);
  int blocks = p.n_gpu_blocks;
  int threads = p.n_gpu_threads;
  const int max_gpu_threads = 256;
  assert(threads <= max_gpu_threads && 
         "The thread block size is at most 256");

  // Allocate
  int tiled_n       = divceil(p.n, p.s);
  int in_size       = p.m * tiled_n * p.s;
  int finished_size = p.m * tiled_n;

  size_t in_size_bytes = in_size * sizeof(T);
  size_t finished_size_bytes = finished_size * sizeof(int);

  T *h_in_out = (T *)malloc(in_size_bytes);
  int *h_finished = (int *)malloc(finished_size_bytes);
  int *h_head = (int *)malloc(sizeof(int));


  size_t dimGrid = blocks;
  size_t dimBlock = threads;

  ocl_env env;
  ocl_init(env, opt);
  cl_kernel k_asta = ocl_kernel(env, "PTTWAC_soa_asta");

  cl_mem d_in_out = ocl_buffer(env, CL_MEM_READ_WRITE, in_size_bytes);
  cl_mem d_finished = ocl_buffer(env, CL_MEM_READ_WRITE, finished_size_bytes);
  cl_mem d_head = ocl_buffer(env, CL_MEM_READ_WRITE, sizeof(int));
  T *h_in_backup = (T *)malloc(in_size_bytes);

  // Initialize
  read_input(h_in_out, p);
  memset((void *)h_finished, 0, finished_size_bytes);
  h_head[0] = 0;
  memcpy(h_in_backup, h_in_out, in_size_bytes); // Backup for reuse across iterations

  double time = 0;

  // Loop over the kernel on a device
  for(int rep = 0; rep < p.n_warmup + p.n_reps; rep++) {

    OCL_CHECK(clEnqueueWriteBuffer(env.queue, d_in_out, CL_FALSE, 0, in_size_bytes, h_in_backup, 0, NULL, NULL));
    OCL_CHECK(clEnqueueWriteBuffer(env.queue, d_finished, CL_FALSE, 0, finished_size_bytes, h_finished, 0, NULL, NULL));
    OCL_CHECK(clEnqueueWriteBuffer(env.queue, d_head, CL_FALSE, 0, sizeof(int), h_head, 0, NULL, NULL));

    OCL_CHECK(clFinish(env.queue));
    auto start = std::chrono::steady_clock::now();

    ocl_set_args(k_asta, p.m, tiled_n, p.s, d_in_out, d_finished, d_head);
    ocl_launch1(env, k_asta, dimGrid, dimBlock);

    OCL_CHECK(clFinish(env.queue));
    auto end = std::chrono::steady_clock::now();
    if (rep >= p.n_warmup) 
      time += std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();

    OCL_CHECK(clEnqueueReadBuffer(env.queue, d_in_out, CL_TRUE, 0, in_size_bytes, h_in_out, 0, NULL, NULL));
  }

  printf("Average kernel execution time %lf (s)\n", (time * 1e-9) / p.n_reps);

  // Verify
  int status = verify(h_in_out, h_in_backup, tiled_n * p.s, p.m, p.s);
  printf("%s\n", (status == 0) ? "PASS" : "FAIL");

  // Free memory
  free(h_in_out);
  free(h_finished);
  free(h_head);
  free(h_in_backup);

  clReleaseMemObject(d_in_out);
  clReleaseMemObject(d_finished);
  clReleaseMemObject(d_head);
  clReleaseKernel(k_asta);

  return 0;
}
