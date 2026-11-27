#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <chrono>
#include "ocl_common.h"
#include "reference.h"

int main(int argc, char* argv[])
{
  ocl_options opt = ocl_parse_args(argc, argv);

  if (argc != 5) {
    printf("Usage: ./%s [--spirv[=file]] <dimX> <dimY> <dimZ> <repeat>\n", argv[0]);
    return 1;
  }

  const int dimX = atoi(argv[1]);
  const int dimY = atoi(argv[2]);
  const int dimZ = atoi(argv[3]);
  const int repeat = atoi(argv[4]);

  const int size = dimX * dimY * dimZ;
  const int size_byte = size * sizeof(double);

  double *Ksat, *psi, *C, *theta, *K;
  double *C_ref, *theta_ref, *K_ref;
  
  Ksat = new double[size];
  psi = new double[size];
  C = new double[size];
  theta = new double[size];
  K = new double[size];

  C_ref = new double[size];
  theta_ref = new double[size];
  K_ref = new double[size];

  // arbitrary numbers
  for (int i = 0; i < size; i++) {
    Ksat[i] = 1e-6 +  (1.0 - 1e-6) * i / size; 
    psi[i] = -100.0 + 101.0 * i / size;
  }

  // for verification
  reference(Ksat, psi, C_ref, theta_ref, K_ref, size);

  ocl_env env;
  ocl_init(env, opt);
  cl_kernel k_vg = ocl_kernel(env, "vanGenuchten");

  cl_mem d_Ksat = ocl_buffer(env, CL_MEM_READ_WRITE, size_byte); 
  cl_mem d_psi = ocl_buffer(env, CL_MEM_READ_WRITE, size_byte); 
  cl_mem d_C = ocl_buffer(env, CL_MEM_READ_WRITE, size_byte); 
  cl_mem d_theta = ocl_buffer(env, CL_MEM_READ_WRITE, size_byte); 
  cl_mem d_K = ocl_buffer(env, CL_MEM_READ_WRITE, size_byte); 

  OCL_CHECK(clEnqueueWriteBuffer(env.queue, d_Ksat, CL_TRUE, 0, size_byte, Ksat, 0, NULL, NULL));
  OCL_CHECK(clEnqueueWriteBuffer(env.queue, d_psi, CL_TRUE, 0, size_byte, psi, 0, NULL, NULL));

  size_t grids = (size+255)/256;
  size_t blocks = 256;

  ocl_set_args(k_vg, d_Ksat, d_psi, d_C, d_theta, d_K, (cl_int)size);

  OCL_CHECK(clFinish(env.queue));
  auto start = std::chrono::steady_clock::now();

  for (int i = 0; i < repeat; i++)
    ocl_launch1(env, k_vg, grids, blocks);

  OCL_CHECK(clFinish(env.queue));

  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Average kernel execution time: %f (s)\n", (time * 1e-9f) / repeat);

  OCL_CHECK(clEnqueueReadBuffer(env.queue, d_C, CL_TRUE, 0, size_byte, C, 0, NULL, NULL));
  OCL_CHECK(clEnqueueReadBuffer(env.queue, d_theta, CL_TRUE, 0, size_byte, theta, 0, NULL, NULL));
  OCL_CHECK(clEnqueueReadBuffer(env.queue, d_K, CL_TRUE, 0, size_byte, K, 0, NULL, NULL));

  bool ok = true;
  for (int i = 0; i < size; i++) {
    if (fabs(C[i] - C_ref[i]) > 1e-3 || 
        fabs(theta[i] - theta_ref[i]) > 1e-3 ||
        fabs(K[i] - K_ref[i]) > 1e-3) {
      ok = false;
      break;
    }
  }
  printf("%s\n", ok ? "PASS" : "FAIL");

  clReleaseMemObject(d_Ksat);
  clReleaseMemObject(d_psi);
  clReleaseMemObject(d_C);
  clReleaseMemObject(d_theta);
  clReleaseMemObject(d_K);
  clReleaseKernel(k_vg);

  delete[] Ksat;
  delete[] psi;
  delete[] C;
  delete[] theta;
  delete[] K;
  delete[] C_ref;
  delete[] theta_ref;
  delete[] K_ref;

  return 0;
}
