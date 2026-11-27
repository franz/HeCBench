#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <time.h>
#include <chrono>
#include "ocl_common.h"
#include "benchmark.h"

static ocl_env env;
static cl_kernel k_mr32_sf, k_mr32_eff;

void run_benchmark()
{
  int i, j, cnt, val_ref, val_eff;
  uint64_t time_vals[SIZES_CNT_MAX][BASES_CNT_MAX][2];

  uint32_t bases32_size = sizeof(bases32);
  cl_mem d_bases32 = ocl_buffer(env, CL_MEM_READ_WRITE, bases32_size);
  OCL_CHECK(clEnqueueWriteBuffer(env.queue, d_bases32, CL_TRUE, 0, bases32_size, bases32, 0, NULL, NULL));

  uint32_t n32_size = BENCHMARK_ITERATIONS * sizeof(uint32_t);
  cl_mem d_n32 = ocl_buffer(env, CL_MEM_READ_WRITE, n32_size);

  int val_dev;
  cl_mem d_val = ocl_buffer(env, CL_MEM_READ_WRITE, sizeof(int));
  size_t grids = (BENCHMARK_ITERATIONS + 255) / 256;
  size_t blocks = 256;

  const int zero = 0;
  const int iter = BENCHMARK_ITERATIONS;
  ocl_set_args(k_mr32_sf, d_bases32, d_n32, d_val, iter);
  ocl_set_args(k_mr32_eff, d_bases32, d_n32, d_val, iter);

  printf("Starting benchmark...\n");

  bool ok = true;
  double mr32_sf_time = 0.0, mr32_eff_time = 0.0;

  for (i = 0; i < SIZES_CNT32; i++) {
    val_ref = val_eff = 0;
    OCL_CHECK(clEnqueueWriteBuffer(env.queue, d_n32, CL_TRUE, 0, n32_size, n32[i], 0, NULL, NULL));
    OCL_CHECK(clEnqueueFillBuffer(env.queue, d_val, &zero, sizeof(int), 0, sizeof(int), 0, NULL, NULL));

    for (cnt = 1; cnt <= BASES_CNT32; cnt++) {
      time_point start = get_time();
      for (j = 0; j < BENCHMARK_ITERATIONS; j++)
        val_eff += efficient_mr32(bases32, cnt, n32[i][j]);
      time_vals[i][cnt - 1][0] = elapsed_time(start);
    }

    for (cnt = 1; cnt <= BASES_CNT32; cnt++) {
      time_point start = get_time();
      for (j = 0; j < BENCHMARK_ITERATIONS; j++)
        val_ref += straightforward_mr32(bases32, cnt, n32[i][j]);
      time_vals[i][cnt - 1][1] = elapsed_time(start);
    }

    // verify the results of simple and efficient versions on a host
    if (val_ref != val_eff) {
      ok = false;
      fprintf(stderr, "Results mismatch: val_ref = %d, val_eff = %d\n", val_ref, val_eff);
      break;
    }

    OCL_CHECK(clFinish(env.queue));
    auto start = std::chrono::steady_clock::now();

    // the efficient version is faster than the simple version on a device
    ocl_launch1(env, k_mr32_sf, grids, blocks);

    OCL_CHECK(clFinish(env.queue));
    auto end = std::chrono::steady_clock::now();
    auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    mr32_sf_time += time;

    OCL_CHECK(clEnqueueReadBuffer(env.queue, d_val, CL_TRUE, 0, sizeof(int), &val_dev, 0, NULL, NULL));
    if (val_ref != val_dev) {
      ok = false;
      fprintf(stderr, "Results mismatch: val_dev = %d, val_ref = %d\n", val_dev, val_ref);
      break;
    }

    OCL_CHECK(clEnqueueFillBuffer(env.queue, d_val, &zero, sizeof(int), 0, sizeof(int), 0, NULL, NULL));

    OCL_CHECK(clFinish(env.queue));
    start = std::chrono::steady_clock::now();

    ocl_launch1(env, k_mr32_eff, grids, blocks);

    OCL_CHECK(clFinish(env.queue));
    end = std::chrono::steady_clock::now();
    time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    mr32_eff_time += time;

    OCL_CHECK(clEnqueueReadBuffer(env.queue, d_val, CL_TRUE, 0, sizeof(int), &val_dev, 0, NULL, NULL));
    if (val_ref != val_dev) {
      ok = false;
      fprintf(stderr, "Results mismatch: val_dev = %d, val_ref = %d\n", val_dev, val_ref);
      break;
    }
  }

  printf("Total kernel execution time (mr32_simple  ): %f (ms)\n", mr32_sf_time * 1e-6);
  printf("Total kernel execution time (mr32_efficent): %f (ms)\n", mr32_eff_time * 1e-6);
  printf("%s\n", ok ? "PASS" : "FAIL");

  // device results are not included
  print_results(bits32, SIZES_CNT32, BASES_CNT32, time_vals);

  clReleaseMemObject(d_bases32);
  clReleaseMemObject(d_n32);
  clReleaseMemObject(d_val);
}

int main(int argc, char* argv[])
{
  ocl_options opt = ocl_parse_args(argc, argv);

#ifdef _WIN32
  system("mode CON: COLS=98");
#endif

  ocl_init(env, opt);
  k_mr32_sf = ocl_kernel(env, "mr32_sf");
  k_mr32_eff = ocl_kernel(env, "mr32_eff");

  printf("Setting random primes...\n");
  set_nprimes();
  run_benchmark();

  printf("Setting random odd integers...\n");
  set_nintegers();
  run_benchmark();

  clReleaseKernel(k_mr32_sf);
  clReleaseKernel(k_mr32_eff);
  return 0;
}
