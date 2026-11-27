/* Copyright (c) 2022, NVIDIA CORPORATION. All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions
 * are met:
 *  * Redistributions of source code must retain the above copyright
 *    notice, this list of conditions and the following disclaimer.
 *  * Redistributions in binary form must reproduce the above copyright
 *    notice, this list of conditions and the following disclaimer in the
 *    documentation and/or other materials provided with the distribution.
 *  * Neither the name of NVIDIA CORPORATION nor the names of its
 *    contributors may be used to endorse or promote products derived
 *    from this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ``AS IS'' AND ANY
 * EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
 * PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
 * CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
 * EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
 * PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
 * PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
 * OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 * (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

#include <stdio.h>
#include <stdlib.h>
#include <chrono>
#include <string.h>
#include "ocl_common.h"

#define STREAM_COUNT 4

// Pinned host memory (cudaHostAlloc) -> CL_MEM_ALLOC_HOST_PTR buffers,
// mapped for the lifetime of the host pointers
cl_mem h_buf_in[STREAM_COUNT];
int *h_data_in[STREAM_COUNT];
cl_mem d_data_in[STREAM_COUNT];

cl_mem h_buf_out[STREAM_COUNT];
int *h_data_out[STREAM_COUNT];
cl_mem d_data_out[STREAM_COUNT];

// CUDA streams -> additional in-order command queues
cl_command_queue stream[STREAM_COUNT];

ocl_env env;
cl_kernel k_incKernel;

int N = 1 << 22;
int nreps = 10;  // number of times each experiment is repeated
int inner_reps = 5;  // loop iterations in the GPU kernel

int memsize;

size_t block = 256;
size_t grid = N/256;

float processWithStreams(int streams_used);
bool check();


int main(int argc, char *argv[]) {

  ocl_options opt = ocl_parse_args(argc, argv);

  printf("Length of the array = %d\n", N);

  memsize = N * sizeof(int);

  ocl_init(env, opt);
  k_incKernel = ocl_kernel(env, "incKernel");

  // Allocate resources
  for (int i = 0; i < STREAM_COUNT; ++i) {
    cl_int err;
    h_buf_in[i] = ocl_buffer(env, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, memsize);
    h_data_in[i] = (int*) clEnqueueMapBuffer(env.queue, h_buf_in[i], CL_TRUE,
        CL_MAP_READ | CL_MAP_WRITE, 0, memsize, 0, NULL, NULL, &err);
    OCL_CHECK_ERR(err);
    h_buf_out[i] = ocl_buffer(env, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, memsize);
    h_data_out[i] = (int*) clEnqueueMapBuffer(env.queue, h_buf_out[i], CL_TRUE,
        CL_MAP_READ | CL_MAP_WRITE, 0, memsize, 0, NULL, NULL, &err);
    OCL_CHECK_ERR(err);

    d_data_in[i] = ocl_buffer(env, CL_MEM_READ_WRITE, memsize);
    const int zero = 0;
    OCL_CHECK(clEnqueueFillBuffer(env.queue, d_data_in[i], &zero, sizeof(int), 0,
                                  memsize, 0, NULL, NULL));

    d_data_out[i] = ocl_buffer(env, CL_MEM_READ_WRITE, memsize);

    stream[i] = clCreateCommandQueue(env.context, env.device, 0, &err);
    OCL_CHECK_ERR(err);
  }
  // cudaMemset is synchronous w.r.t. the (blocking) streams used below
  OCL_CHECK(clFinish(env.queue));

  // initialize host memory
  for (int i = 0; i < STREAM_COUNT; ++i) {
    memset(h_data_in[i], 0, memsize);
  }

  // Process pipelined work
  float serial_time = processWithStreams(1);
  float overlap_time = processWithStreams(STREAM_COUNT);

  printf("\nAverage measured timings over %d repetitions:\n", nreps);
  printf(" Avg. time when execution fully serialized\t: %f ms\n",
         serial_time / nreps);
  printf(" Avg. time when overlapped using %d streams\t: %f ms\n", STREAM_COUNT,
         overlap_time / nreps);
  printf(" Avg. speedup gained (serialized - overlapped)\t: %f\n",
         (serial_time - overlap_time) / nreps);

  printf("\nMeasured throughput:\n");
  printf(" Fully serialized execution\t\t: %f GB/s\n",
         (nreps * (memsize * 2e-6)) / serial_time);
  printf(" Overlapped using %d streams\t\t: %f GB/s\n", STREAM_COUNT,
         (nreps * (memsize * 2e-6)) / overlap_time);

  // Verify the results, we will use the results for final output
  bool bResults = check();
  printf("\n%s\n", bResults ? "PASS" : "FAIL");

  // Free resources
  for (int i = 0; i < STREAM_COUNT; ++i) {
    OCL_CHECK(clEnqueueUnmapMemObject(env.queue, h_buf_in[i], h_data_in[i], 0, NULL, NULL));
    OCL_CHECK(clEnqueueUnmapMemObject(env.queue, h_buf_out[i], h_data_out[i], 0, NULL, NULL));
    OCL_CHECK(clFinish(env.queue));
    clReleaseMemObject(h_buf_in[i]);
    clReleaseMemObject(d_data_in[i]);

    clReleaseMemObject(h_buf_out[i]);
    clReleaseMemObject(d_data_out[i]);

    clReleaseCommandQueue(stream[i]);
  }
  clReleaseKernel(k_incKernel);

  // Test result
  exit(bResults ? EXIT_SUCCESS : EXIT_FAILURE);
}

float processWithStreams(int streams_used) {
  int current_stream = 0;

  auto start = std::chrono::steady_clock::now();

  // Do processing in a loop
  //
  // Note: All memory commands are processed in the order they are issued,
  // independent of the stream they are enqueued in. Hence the pattern by
  // which the copy and kernel commands are enqueued in the stream
  // has an influence on the achieved overlap.

  for (int i = 0; i < nreps; ++i) {
    int next_stream = (current_stream + 1) % streams_used;

    // Process current frame
    ocl_set_args(k_incKernel,
        d_data_out[current_stream], d_data_in[current_stream], N, inner_reps);
    size_t gws = grid * block;
    OCL_CHECK(clEnqueueNDRangeKernel(stream[current_stream], k_incKernel, 1, NULL,
                                     &gws, &block, 0, NULL, NULL));

    // Upload next frame
    OCL_CHECK(clEnqueueWriteBuffer(stream[next_stream], d_data_in[next_stream], CL_FALSE,
                                   0, memsize, h_data_in[next_stream], 0, NULL, NULL));

    // Download current frame
    OCL_CHECK(clEnqueueReadBuffer(stream[current_stream], d_data_out[current_stream], CL_FALSE,
                                  0, memsize, h_data_out[current_stream], 0, NULL, NULL));

    current_stream = next_stream;
  }

  // cudaDeviceSynchronize
  for (int i = 0; i < STREAM_COUNT; ++i)
    OCL_CHECK(clFinish(stream[i]));
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();

  return (time * 1e-6f); // milliseconds
}

bool check() {
  bool passed = true;

  for (int j = 0; j < STREAM_COUNT; ++j) {
    for (int i = 0; i < N; ++i) {
      passed &= (h_data_out[j][i] == inner_reps);
    }
  }
  return passed;
}
