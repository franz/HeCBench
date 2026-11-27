#include <complex>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <chrono>
#include "ocl_common.h"
#include "reference.h"

template <typename T>
void init_p(T *p_real, T *p_imag, int width, int height) {
  double s = 64.0;
  for (int j = 1; j <= height; j++) {
    for (int i = 1; i <= width; i++) {
      // p(i,j)=exp(-((i-180.)**2+(j-300.)**2)/(2*s**2))*exp(im*0.4*(i+j-480.))
      std::complex<T> tmp = std::complex<T>(
        exp(-(pow(i - 180.0, 2.0) + pow(j - 300.0, 2.0)) / (2.0 * pow(s, 2.0))), 0.0) *
        exp(std::complex<T>(0.0, 0.4 * (i + j - 480.0)));

      p_real[(j-1) * width + i-1] = real(tmp);
      p_imag[(j-1) * width + i-1] = imag(tmp);
    }
  }
}

// OpenCL kernel name of the instantiation for type T (see kernels.cl)
template <typename T> const char *kernel_name();
template <> const char *kernel_name<float>() { return "tsa_kernel_float"; }
template <> const char *kernel_name<double>() { return "tsa_kernel_double"; }

template <typename T>
void tsa(ocl_env &env, int width, int height, int repeat) {

  T * p_real = new T[width * height];
  T * p_imag = new T[width * height];
  T * h_real = new T[width * height];
  T * h_imag = new T[width * height];

  // initialize p_real and p_imag matrices
  init_p(p_real, p_imag, width, height);

  // precomputed values
  T a = cos(0.02);
  T b = sin(0.02);

  // compute reference results
  memcpy(h_imag, p_imag, sizeof(T)*width*height);
  memcpy(h_real, p_real, sizeof(T)*width*height);
  reference(h_real, h_imag, a, b, width, height, repeat);

  // thread block / shared memory block width
  const int BLOCK_X = 16;
  // shared memory block height
  const int BLOCK_Y = sizeof(T) == 8 ? 32 : 96;
  // thread block height
  const int STRIDE_Y = 16;

  // halo sizes on each side
  const int MARGIN_X = 3;
  const int MARGIN_Y = 4;

  // time step
  const int STEPS = 1;

  size_t grids[2] = {(size_t)(width + (BLOCK_X - 2 * STEPS * MARGIN_X) - 1) / (BLOCK_X - 2 * STEPS * MARGIN_X),
                     (size_t)(height + (BLOCK_Y - 2 * STEPS * MARGIN_Y) - 1) / (BLOCK_Y - 2 * STEPS * MARGIN_Y)};
  size_t blocks[2] = {BLOCK_X, STRIDE_Y};
  int sense = 0;

  cl_kernel k = ocl_kernel(env, kernel_name<T>());

  // pointers to ping-pong arrays
  cl_mem d_real[2];
  cl_mem d_imag[2];

  d_real[0] = ocl_buffer(env, CL_MEM_READ_WRITE, width * height * sizeof(T));
  d_real[1] = ocl_buffer(env, CL_MEM_READ_WRITE, width * height * sizeof(T));
  d_imag[0] = ocl_buffer(env, CL_MEM_READ_WRITE, width * height * sizeof(T));
  d_imag[1] = ocl_buffer(env, CL_MEM_READ_WRITE, width * height * sizeof(T));
  OCL_CHECK(clEnqueueWriteBuffer(env.queue, d_real[0], CL_TRUE, 0, width * height * sizeof(T), p_real, 0, NULL, NULL));
  OCL_CHECK(clEnqueueWriteBuffer(env.queue, d_imag[0], CL_TRUE, 0, width * height * sizeof(T), p_imag, 0, NULL, NULL));

  OCL_CHECK(clFinish(env.queue));
  auto start = std::chrono::steady_clock::now();

  for (int i = 0; i < repeat; i++) {
    ocl_set_args(k, a, b, (cl_int)width, (cl_int)height,
           d_real[sense], d_imag[sense], d_real[1-sense], d_imag[1-sense]);
    ocl_launch(env, k, 2, grids, blocks);
    sense = 1 - sense; // swap
  }

  OCL_CHECK(clFinish(env.queue));
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Average kernel execution time: %f (us)\n", (time * 1e-3f) / repeat);

  OCL_CHECK(clEnqueueReadBuffer(env.queue, d_real[sense], CL_TRUE, 0, width * height * sizeof(T), p_real, 0, NULL, NULL));
  OCL_CHECK(clEnqueueReadBuffer(env.queue, d_imag[sense], CL_TRUE, 0, width * height * sizeof(T), p_imag, 0, NULL, NULL));

  // verify
  bool ok = true;
  for (int i = 0; i < width * height; i++) {
    if (fabs(p_real[i] - h_real[i]) > 1e-3) {
      ok = false;
      break;
    }
    if (fabs(p_imag[i] - h_imag[i]) > 1e-3) {
      ok = false;
      break;
    }
  }
  printf("%s\n", ok ? "PASS" : "FAIL");

  delete[] p_real;
  delete[] p_imag;
  delete[] h_real;
  delete[] h_imag;
  clReleaseMemObject(d_real[0]);
  clReleaseMemObject(d_real[1]);
  clReleaseMemObject(d_imag[0]);
  clReleaseMemObject(d_imag[1]);
  clReleaseKernel(k);
}

int main(int argc, char** argv) {
  ocl_options opt = ocl_parse_args(argc, argv);

  if (argc != 4) {
    printf("Usage: %s [--spirv[=file]] <matrix width> <matrix height> <repeat>\n", argv[0]);
    return 1;
  }
  int width = atoi(argv[1]);   // matrix width
  int height = atoi(argv[2]);  // matrix height
  int repeat = atoi(argv[3]);  // repeat kernel execution

  ocl_env env;
  ocl_init(env, opt);

  printf("TSA in float32\n");
  tsa<float>(env, width, height, repeat);

  printf("\n");

  printf("TSA in float64\n");
  tsa<double>(env, width, height, repeat);
  return 0;
}
