#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <limits>
#include "ocl_common.h"

// host-side float2 (layout matches OpenCL C float2)
typedef struct __attribute__((__aligned__(8)))
{
  float x,y;
}
float2;

inline float hd (const float2 ap, const float2 bp)
{
  return (ap.x - bp.x) * (ap.x - bp.x)
       + (ap.y - bp.y) * (ap.y - bp.y);
}

#include "reference.h"

int main(int argc, char* argv[]) {
  ocl_options opt = ocl_parse_args(argc, argv);

  if (argc != 4) {
    printf("Usage: %s [--spirv[=file]] <number of points in space A>", argv[0]);
    printf(" <number of points in space B> <repeat>\n");
    return 1;
  }
  const int num_Apoints = atoi(argv[1]);
  const int num_Bpoints = atoi(argv[2]);
  const int repeat = atoi(argv[3]);

  const size_t num_Apoints_bytes = sizeof(float2) * num_Apoints;
  const size_t num_Bpoints_bytes = sizeof(float2) * num_Bpoints;

  float2 *h_Apoints = (float2*) malloc (num_Apoints_bytes);
  float2 *h_Bpoints = (float2*) malloc (num_Bpoints_bytes);
  
  srand(123);
  for (int i = 0; i < num_Apoints; i++) {
    h_Apoints[i].x = (float)rand() / (float)RAND_MAX;
    h_Apoints[i].y = (float)rand() / (float)RAND_MAX;
  }
  
  for (int i = 0; i < num_Bpoints; i++) {
    h_Bpoints[i].x = (float)rand() / (float)RAND_MAX;
    h_Bpoints[i].y = (float)rand() / (float)RAND_MAX;
  }

  ocl_env env;
  ocl_init(env, opt);
  cl_kernel k_dist = ocl_kernel(env, "computeDistance");

  cl_mem d_Apoints = ocl_buffer(env, CL_MEM_READ_WRITE, num_Apoints_bytes);
  cl_mem d_Bpoints = ocl_buffer(env, CL_MEM_READ_WRITE, num_Bpoints_bytes);
  cl_mem d_distance = ocl_buffer(env, CL_MEM_READ_WRITE, 2 * sizeof(float));

  OCL_CHECK(clEnqueueWriteBuffer(env.queue, d_Apoints, CL_TRUE, 0, num_Apoints_bytes, h_Apoints, 0, NULL, NULL));
  OCL_CHECK(clEnqueueWriteBuffer(env.queue, d_Bpoints, CL_TRUE, 0, num_Bpoints_bytes, h_Bpoints, 0, NULL, NULL));

  size_t gridsA = (num_Apoints + 255) / 256;
  size_t gridsB = (num_Bpoints + 255) / 256;
  size_t blocks = 256;

  float h_distance[2] = {-1.f, -1.f}; 

  double time = 0.0;

  for (int i = 0; i < repeat; i++) {
    OCL_CHECK(clEnqueueWriteBuffer(env.queue, d_distance, CL_TRUE, 0, 2 * sizeof(float), h_distance, 0, NULL, NULL));

    OCL_CHECK(clFinish(env.queue));
    auto start = std::chrono::steady_clock::now();

    ocl_set_args(k_dist,
      d_Apoints, d_Bpoints, d_distance, num_Apoints, num_Bpoints, 0);
    ocl_launch1(env, k_dist, gridsA, blocks);

    ocl_set_args(k_dist,
      d_Bpoints, d_Apoints, d_distance, num_Bpoints, num_Apoints, 1 /* d_distance+1 */);
    ocl_launch1(env, k_dist, gridsB, blocks);

    OCL_CHECK(clFinish(env.queue));
    auto end = std::chrono::steady_clock::now();
    time += std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  }
  printf("Average execution time of kernels: %f (ms)\n", (time * 1e-6f) / repeat);

  OCL_CHECK(clEnqueueReadBuffer(env.queue, d_distance, CL_TRUE, 0, 2 * sizeof(float), h_distance, 0, NULL, NULL));

  printf("Verifying the result may take a while..\n");
  float r_distance = hausdorff_distance(h_Apoints, h_Bpoints, num_Apoints, num_Bpoints);
  float t_distance = std::max(h_distance[0], h_distance[1]);

  // the results are squared distances (~5e-5 at the default size), so
  // an absolute tolerance would accept almost anything; use a relative one
  bool error = fabsf(t_distance - r_distance) > 1e-5f * r_distance;
  printf("%s\n", error ? "FAIL" : "PASS");

  free(h_Apoints);
  free(h_Bpoints);
  clReleaseMemObject(d_distance);
  clReleaseMemObject(d_Apoints);
  clReleaseMemObject(d_Bpoints);
  clReleaseKernel(k_dist);
  return 0;
}
