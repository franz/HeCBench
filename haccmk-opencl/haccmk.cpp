#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <chrono>
#include "ocl_common.h"

void haccmk (
    ocl_env &env,
    const int repeat,
    const int n1,
    const int n2,
    const float* xx, 
    const float* yy,
    const float* zz,
    const float* mass,
    float* vx2,
    float* vy2,
    float* vz2,
    const float fsrmax,
    const float mp_rsm,
    const float fcoeff ) 
{
  const int block_size = 256;

  cl_kernel k_haccmk = ocl_kernel(env, "haccmk_kernel");

  cl_mem d_xx = ocl_buffer(env, CL_MEM_READ_WRITE, sizeof(float) * n2);
  cl_mem d_yy = ocl_buffer(env, CL_MEM_READ_WRITE, sizeof(float) * n2);
  cl_mem d_zz = ocl_buffer(env, CL_MEM_READ_WRITE, sizeof(float) * n2);
  cl_mem d_mass = ocl_buffer(env, CL_MEM_READ_WRITE, sizeof(float) * n2);
  cl_mem d_vx2 = ocl_buffer(env, CL_MEM_READ_WRITE, sizeof(float) * n1);
  cl_mem d_vy2 = ocl_buffer(env, CL_MEM_READ_WRITE, sizeof(float) * n1);
  cl_mem d_vz2 = ocl_buffer(env, CL_MEM_READ_WRITE, sizeof(float) * n1);

  OCL_CHECK(clEnqueueWriteBuffer(env.queue, d_xx, CL_TRUE, 0, sizeof(float) * n2, xx, 0, NULL, NULL));
  OCL_CHECK(clEnqueueWriteBuffer(env.queue, d_yy, CL_TRUE, 0, sizeof(float) * n2, yy, 0, NULL, NULL));
  OCL_CHECK(clEnqueueWriteBuffer(env.queue, d_zz, CL_TRUE, 0, sizeof(float) * n2, zz, 0, NULL, NULL));
  OCL_CHECK(clEnqueueWriteBuffer(env.queue, d_mass, CL_TRUE, 0, sizeof(float) * n2, mass, 0, NULL, NULL));

  size_t grids = (n1+block_size-1)/block_size;
  size_t blocks = block_size;

  ocl_set_args(k_haccmk,
    n1, n2, d_xx, d_yy, d_zz, d_mass,
    d_vx2, d_vy2, d_vz2, fsrmax, mp_rsm, fcoeff);

  float total_time = 0.f;

  for (int i = 0; i < repeat; i++) {
    // reset output
    OCL_CHECK(clEnqueueWriteBuffer(env.queue, d_vx2, CL_TRUE, 0, sizeof(float) * n1, vx2, 0, NULL, NULL));
    OCL_CHECK(clEnqueueWriteBuffer(env.queue, d_vy2, CL_TRUE, 0, sizeof(float) * n1, vy2, 0, NULL, NULL));
    OCL_CHECK(clEnqueueWriteBuffer(env.queue, d_vz2, CL_TRUE, 0, sizeof(float) * n1, vz2, 0, NULL, NULL));

    OCL_CHECK(clFinish(env.queue));
    auto start = std::chrono::steady_clock::now();

    ocl_launch1(env, k_haccmk, grids, blocks);

    OCL_CHECK(clFinish(env.queue));
    auto end = std::chrono::steady_clock::now();
    auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    total_time += time;
  }

  printf("Average kernel execution time %f (s)\n", (total_time * 1e-9f) / repeat);

  OCL_CHECK(clEnqueueReadBuffer(env.queue, d_vx2, CL_TRUE, 0, sizeof(float) * n1, vx2, 0, NULL, NULL));
  OCL_CHECK(clEnqueueReadBuffer(env.queue, d_vy2, CL_TRUE, 0, sizeof(float) * n1, vy2, 0, NULL, NULL));
  OCL_CHECK(clEnqueueReadBuffer(env.queue, d_vz2, CL_TRUE, 0, sizeof(float) * n1, vz2, 0, NULL, NULL));
  clReleaseMemObject(d_xx);
  clReleaseMemObject(d_yy);
  clReleaseMemObject(d_zz);
  clReleaseMemObject(d_mass);
  clReleaseMemObject(d_vx2);
  clReleaseMemObject(d_vy2);
  clReleaseMemObject(d_vz2);
  clReleaseKernel(k_haccmk);
}

void haccmk_gold(
    int count1,
    float xxi,
    float yyi,
    float zzi,
    float fsrrmax2,
    float mp_rsm2, 
    float *__restrict__ xx1, 
    float *__restrict__ yy1, 
    float *__restrict__ zz1, 
    float *__restrict__ mass1, 
    float *__restrict__ dxi,
    float *__restrict__ dyi,
    float *__restrict__ dzi )
{
  int j;
  const float ma0 = 0.269327, ma1 = -0.0750978, ma2 = 0.0114808, 
        ma3 = -0.00109313, ma4 = 0.0000605491, ma5 = -0.00000147177;
  float dxc, dyc, dzc, m, r2, f, xi, yi, zi;

  xi = 0.f; 
  yi = 0.f;
  zi = 0.f;

  for ( j = 0; j < count1; j++ ) {
    dxc = xx1[j] - xxi;
    dyc = yy1[j] - yyi;
    dzc = zz1[j] - zzi;

    r2 = dxc * dxc + dyc * dyc + dzc * dzc;

    if ( r2 < fsrrmax2 ) m = mass1[j]; else m = 0.f;

    f = r2 + mp_rsm2;
    f =  m * ( 1.f / ( f * sqrtf( f ) ) - ( ma0 + r2*(ma1 + r2*(ma2 + r2*(ma3 + r2*(ma4 + r2*ma5))))));

    xi = xi + f * dxc;
    yi = yi + f * dyc;
    zi = zi + f * dzc;
  }

  *dxi = xi;
  *dyi = yi;
  *dzi = zi;
}

int main( int argc, char *argv[] )
{
  ocl_options opt = ocl_parse_args(argc, argv);

  if (argc != 2) {
    printf("Usage: %s [--spirv[=file]] <repeat>\n", argv[0]);
    return 1;
  }
  const int repeat = atoi(argv[1]);

  float fsrrmax2, mp_rsm2, fcoeff, dx1, dy1, dz1, dx2, dy2, dz2;
  int n1, n2, i;
  n1 = 784;
  n2 = 15000;
  printf( "Outer loop count is set %d\n", n1 );
  printf( "Inner loop count is set %d\n", n2 );

  float* xx = (float*) malloc (sizeof(float) * n2);
  float* yy = (float*) malloc (sizeof(float) * n2);
  float* zz = (float*) malloc (sizeof(float) * n2);
  float* mass = (float*) malloc (sizeof(float) * n2);
  float* vx2 = (float*) malloc (sizeof(float) * n2);
  float* vy2 = (float*) malloc (sizeof(float) * n2);
  float* vz2 = (float*) malloc (sizeof(float) * n2);
  float* vx2_hw = (float*) malloc (sizeof(float) * n2);
  float* vy2_hw = (float*) malloc (sizeof(float) * n2);
  float* vz2_hw = (float*) malloc (sizeof(float) * n2);

  /* Initial data preparation */
  fcoeff = 0.23f;  
  fsrrmax2 = 0.5f; 
  mp_rsm2 = 0.03f;
  dx1 = 1.0f/(float)n2;
  dy1 = 2.0f/(float)n2;
  dz1 = 3.0f/(float)n2;
  xx[0] = 0.f;
  yy[0] = 0.f;
  zz[0] = 0.f;
  mass[0] = 2.f;

  for ( i = 1; i < n2; i++ ) {
    xx[i] = xx[i-1] + dx1;
    yy[i] = yy[i-1] + dy1;
    zz[i] = zz[i-1] + dz1;
    mass[i] = (float)i * 0.01f + xx[i];
  }

  for ( i = 0; i < n2; i++ ) {
    vx2[i] = 0.f;
    vy2[i] = 0.f;
    vz2[i] = 0.f;
    vx2_hw[i] = 0.f;
    vy2_hw[i] = 0.f;
    vz2_hw[i] = 0.f;
  }

  for ( i = 0; i < n1; ++i) {
    haccmk_gold( n2, xx[i], yy[i], zz[i], fsrrmax2, mp_rsm2, xx, yy, zz, mass, &dx2, &dy2, &dz2 );    
    vx2[i] = vx2[i] + dx2 * fcoeff;
    vy2[i] = vy2[i] + dy2 * fcoeff;
    vz2[i] = vz2[i] + dz2 * fcoeff;
  }

  ocl_env env;
  ocl_init(env, opt);

  haccmk(env, repeat, n1, n2, xx, yy, zz, mass,
         vx2_hw, vy2_hw, vz2_hw, fsrrmax2, mp_rsm2, fcoeff);

  // verify
  int error = 0;
  const float eps = 1e-1f;
  for (i = 0; i < n2; i++) {
    if (fabsf(vx2[i] - vx2_hw[i]) > eps) {
      printf("error at vx2[%d] %f %f\n", i, vx2[i], vx2_hw[i]);
      error = 1;
      break;
    }
    if (fabsf(vy2[i] - vy2_hw[i]) > eps) {
      printf("error at vy2[%d]: %f %f\n", i, vy2[i], vy2_hw[i]);
      error = 1;
      break;
    }
    if (fabsf(vz2[i] - vz2_hw[i]) > eps) {
      printf("error at vz2[%d]: %f %f\n", i, vz2[i], vz2_hw[i]);
      error = 1;
      break;
    }
  }

  free(xx);
  free(yy);
  free(zz);
  free(mass);
  free(vx2);
  free(vy2);
  free(vz2);
  free(vx2_hw);
  free(vy2_hw);
  free(vz2_hw);

  printf("%s\n", error ? "FAIL" : "PASS");

  return 0;
}
