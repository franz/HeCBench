/*
 * Copyright 1993-2010 NVIDIA Corporation.  All rights reserved.
 *
 * Please refer to the NVIDIA end user license agreement (EULA) associated
 * with this source code for terms and conditions that govern your use of
 * this software. Any use, reproduction, disclosure, or distribution of
 * this software and related documentation outside the terms of the EULA
 * is strictly prohibited.
 *
 */

#include <chrono>
#include <memory>
#include <iostream>
#include "ocl_common.h"
#include "shrUtils.h"

extern void BoxFilterHost(unsigned int* uiInputImage, unsigned int* uiTempImage, unsigned int* uiOutputImage, 
                          unsigned int uiWidth, unsigned int uiHeight, int iRadius, float fScale );


const unsigned int RADIUS = 10;                   // initial radius of 2D box filter mask
const float SCALE = 1.0f/(2.0f * RADIUS + 1.0f);  // precalculated GV rescaling value

inline uint DivUp(const uint a, const uint b){
  return (a % b != 0) ? (a / b + 1) : (a / b);
}

// rgbaUintToFloat4, rgbaFloat4ToUint, row_kernel and col_kernel: see kernels.cl

void BoxFilterGPU (ocl_env &env,
    cl_kernel k_row,
    cl_kernel k_col,
    cl_mem cmBufIn,
    cl_mem cmBufTmp,
    cl_mem cmBufOut,
    const unsigned int uiWidth, 
    const unsigned int uiHeight, 
    const int iRadius, 
    const float fScale,
    const int iCycles )
{
  const int szMaxWorkgroupSize = 256;
  const int iRadiusAligned = ((iRadius + 15)/16) * 16;  // 16
  unsigned int uiNumOutputPix = 64;  // Default output pix per workgroup
  if (szMaxWorkgroupSize < (iRadiusAligned + uiNumOutputPix + iRadius))
    uiNumOutputPix = szMaxWorkgroupSize - iRadiusAligned - iRadius;

  // Set global and local work sizes for row kernel // Workgroup padded left and right
  size_t row_grid[2] = {DivUp((size_t)uiWidth, (size_t)uiNumOutputPix), uiHeight}; 
  size_t row_block[2] = {(size_t)(iRadiusAligned + uiNumOutputPix + iRadius), 1};

  // Set global and local work sizes for column kernel
  size_t col_grid = DivUp((size_t)uiWidth, 64);
  size_t col_block = 64;

  ocl_set_args(k_row, cmBufIn, cmBufTmp, uiWidth, uiHeight, iRadius, iRadiusAligned, fScale, uiNumOutputPix,
               ocl_local(sizeof(cl_uchar4)*(iRadiusAligned+uiNumOutputPix+iRadius)));
  ocl_set_args(k_col, cmBufTmp, cmBufOut, uiWidth, uiHeight, iRadius, fScale);

  OCL_CHECK(clFinish(env.queue));
  auto start = std::chrono::steady_clock::now();

  for (int i = 0; i < iCycles; i++) {
    // Launch row kernel
    ocl_launch(env, k_row, 2, row_grid, row_block);


    // Launch column kernel
    ocl_launch1(env, k_col, col_grid, col_block);
  }

  OCL_CHECK(clFinish(env.queue));
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Average device execution time %f (us)\n", (time * 1e-3f) / iCycles);
}

int main(int argc, char** argv)
{
  ocl_options opt = ocl_parse_args(argc, argv);

  if (argc != 3) {
    printf("Usage %s [--spirv[=file]] <PPM image> <repeat>\n", argv[0]);
    return 1;
  }
  unsigned int uiImageWidth = 0;     // Image width
  unsigned int uiImageHeight = 0;    // Image height
  unsigned int* uiInput = NULL;      // Host buffer to hold input image data
  unsigned int* uiTmp = NULL;        // Host buffer to hold intermediate image data
  unsigned int* uiDevOutput = NULL;      
  unsigned int* uiHostOutput = NULL;      

  shrLoadPPM4ub(argv[1], (unsigned char**)&uiInput, &uiImageWidth, &uiImageHeight);
  printf("Image Width = %u, Height = %u, bpp = %u, Mask Radius = %u\n", 
      uiImageWidth, uiImageHeight, unsigned(sizeof(unsigned int) * 8), RADIUS);
  printf("Using Local Memory for Row Processing\n\n");

  size_t szBuff= uiImageWidth * uiImageHeight;
  size_t szBuffBytes = szBuff * sizeof (unsigned int);

  // Allocate intermediate and output host image buffers
  uiTmp = (unsigned int*)malloc(szBuffBytes);
  uiDevOutput = (unsigned int*)malloc(szBuffBytes);
  uiHostOutput = (unsigned int*)malloc(szBuffBytes);

  ocl_env env;
  ocl_init(env, opt);
  cl_kernel k_row = ocl_kernel(env, "row_kernel");
  cl_kernel k_col = ocl_kernel(env, "col_kernel");

  cl_mem cmDevBufIn = ocl_buffer(env, CL_MEM_READ_WRITE, szBuffBytes);
  cl_mem cmDevBufTmp = ocl_buffer(env, CL_MEM_READ_WRITE, szBuffBytes);
  cl_mem cmDevBufOut = ocl_buffer(env, CL_MEM_READ_WRITE, szBuffBytes);

  // Copy input data from host to device 
  OCL_CHECK(clEnqueueWriteBuffer(env.queue, cmDevBufIn, CL_TRUE, 0, szBuffBytes, uiInput, 0, NULL, NULL));

  const int iCycles = atoi(argv[2]);

  printf("Warmup..\n");
  BoxFilterGPU (env, k_row, k_col, cmDevBufIn, cmDevBufTmp, cmDevBufOut, 
                uiImageWidth, uiImageHeight, RADIUS, SCALE, iCycles);

  printf("\nRunning BoxFilterGPU for %d cycles...\n\n", iCycles);
  BoxFilterGPU (env, k_row, k_col, cmDevBufIn, cmDevBufTmp, cmDevBufOut, 
                uiImageWidth, uiImageHeight, RADIUS, SCALE, iCycles);

  // Copy output from device to host
  OCL_CHECK(clEnqueueReadBuffer(env.queue, cmDevBufOut, CL_TRUE, 0, szBuffBytes, uiDevOutput, 0, NULL, NULL));

  clReleaseMemObject(cmDevBufIn);
  clReleaseMemObject(cmDevBufTmp);
  clReleaseMemObject(cmDevBufOut);
  clReleaseKernel(k_row);
  clReleaseKernel(k_col);

  // Do filtering on the host
  BoxFilterHost(uiInput, uiTmp, uiHostOutput, uiImageWidth, uiImageHeight, RADIUS, SCALE);

  // Verification 
  // The entire images do not match due to the difference between BoxFilterHostY and the column kernel )
  int error = 0;
  for (unsigned i = RADIUS * uiImageWidth; i < (uiImageHeight-RADIUS)*uiImageWidth; i++)
  {
    if (uiDevOutput[i] != uiHostOutput[i]) {
      printf("%d %08x %08x\n", i, uiDevOutput[i], uiHostOutput[i]);
      error = 1;
      break;
    }
  }
  printf("%s\n", error ? "FAIL" : "PASS");

  free(uiInput);
  free(uiTmp);
  free(uiDevOutput);
  free(uiHostOutput);
  return 0;
}
