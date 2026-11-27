#include <cfloat>
#include <iostream>
#include <sstream>
#include <chrono>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <time.h>
#include "ocl_common.h"

using namespace std;

// host-side vector types (same layout as OpenCL float2/double2)
struct float2 { float x, y; };
struct double2 { double x, y; };

#ifdef SINGLE_PRECISION
#define T float 
#define T2 float2
#define EPISON 1e-4
// OpenCL C build options / SPIR-V variant matching this precision
#define KERNEL_BUILD_OPTIONS OCL_BUILD_OPTIONS " -DSINGLE_PRECISION"
#define KERNEL_SPIRV_NAME "kernels_f32"
#else
#define T double
#define T2 double2
#define EPISON 1e-6
#define KERNEL_BUILD_OPTIONS OCL_BUILD_OPTIONS
#define KERNEL_SPIRV_NAME "kernels_f64"
#endif

// OpenCL kernels (kernels.cl): fft1D_512_{f64,f32}, ifft1D_512_{f64,f32}

int main(int argc, char** argv)
{
  ocl_options opt = ocl_parse_args(argc, argv);

  if (argc != 3) {
    printf("Usage: %s [--spirv[=file]] <problem size> <number of passes>\n", argv[0]);
    printf("Problem size [0-3]: 0=1M, 1=8M, 2=96M, 3=256M\n");
    return 1;
  }

  srand(2);
  int i;
  int select = atoi(argv[1]);
  int passes = atoi(argv[2]);

  // Convert to MB
  int probSizes[4] = { 1, 8, 96, 256 };
  unsigned long bytes = probSizes[select];
  bytes *= 1024 * 1024;

  // now determine how much available memory will be used
  const int half_n_ffts = bytes / (512*sizeof(T2)*2);
  const int n_ffts = half_n_ffts * 2;
  const int half_n_cmplx = half_n_ffts * 512;
  const unsigned long used_bytes = half_n_cmplx * 2 * sizeof(T2);
  const double N = (double)half_n_cmplx*2.0;

  fprintf(stdout, "used_bytes=%lu, N=%g\n", used_bytes, N);

  // allocate host memory, in-place FFT/iFFT operations
  T2 *source = (T2*) malloc (used_bytes);

  T2 *reference = (T2*) malloc (used_bytes);

  // init host memory...
  for (i = 0; i < half_n_cmplx; i++) {
    source[i].x = (rand()/(float)RAND_MAX)*2-1;
    source[i].y = (rand()/(float)RAND_MAX)*2-1;
    source[i+half_n_cmplx].x = source[i].x;
    source[i+half_n_cmplx].y= source[i].y;
  }

  memcpy(reference, source, used_bytes);

  ocl_env env;
  ocl_init(env, opt, "kernels", KERNEL_BUILD_OPTIONS, false, KERNEL_SPIRV_NAME);
  cl_kernel k_fft = ocl_kernel(env, "fft1D_512");
  cl_kernel k_ifft = ocl_kernel(env, "ifft1D_512");

  cl_mem d_source = ocl_buffer(env, CL_MEM_READ_WRITE, (long)N * sizeof(T2));
  OCL_CHECK(clEnqueueWriteBuffer(env.queue, d_source, CL_TRUE, 0, (long)N * sizeof(T2),
                                 source, 0, NULL, NULL));

  ocl_set_args(k_fft, d_source);
  ocl_set_args(k_ifft, d_source);
 
  OCL_CHECK(clFinish(env.queue));
  auto start = std::chrono::steady_clock::now();

  for (int k=0; k<passes; k++) {
    ocl_launch1(env, k_fft, n_ffts, 64);
    ocl_launch1(env, k_ifft, n_ffts, 64);
  }

  OCL_CHECK(clFinish(env.queue));
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::cout << "Average kernel execution time " << (time * 1e-9f) / passes << " (s)\n";

  OCL_CHECK(clEnqueueReadBuffer(env.queue, d_source, CL_TRUE, 0, (long)N * sizeof(T2),
                                source, 0, NULL, NULL));
  clReleaseMemObject(d_source);
  clReleaseKernel(k_fft);
  clReleaseKernel(k_ifft);

  // Verification
  bool error = false;
  for (int i = 0; i < N; i++) {
    if ( fabs((T)source[i].x - (T)reference[i].x) > EPISON) {
      //std::cout << i << " " << (T)source[i].x << " " << (T)reference[i].x << std::endl;
      error = true;
      break;
    }
    if ( fabs((T)source[i].y - (T)reference[i].y) > EPISON) {
      //std::cout << i << " " << (T)source[i].y << " " << (T)reference[i].y << std::endl;
      error = true;
      break;
    }
  }
  std::cout << (error ? "FAIL" : "PASS")  << std::endl;
  free(reference);
  free(source);
}
