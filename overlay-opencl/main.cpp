/*
 Copyright (c) 2019, NVIDIA CORPORATION. All rights reserved.
 
 Permission is hereby granted, free of charge, to any person obtaining a
 copy of this software and associated documentation files (the "Software"),
 to deal in the Software without restriction, including without limitation
 the rights to use, copy, modify, merge, publish, distribute, sublicense,
 and/or sell copies of the Software, and to permit persons to whom the
 Software is furnished to do so, subject to the following conditions:
 
 The above copyright notice and this permission notice shall be included in
 all copies or substantial portions of the Software.
 
 THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
 THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
 DEALINGS IN THE SOFTWARE.
*/

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <chrono>
#include <stdint.h>
#include "ocl_common.h"

// host-side equivalents of the CUDA vector types used by reference.h
// (float3 is 12 bytes as in CUDA; it matches float3_t in kernels.cl)
struct float3 { float x, y, z; };
struct float4 { float x, y, z, w; };
static inline float4 make_float4(float x, float y, float z, float w) {
  float4 v = {x, y, z, w};
  return v;
}

#include "reference.h"

template<typename T>
int DetectionOverlay(
  ocl_env &env, cl_kernel kernel,
  cl_mem input, cl_mem output, uint32_t width, uint32_t height, 
  Box *detections, int numDetections, float4 colors )
{
  if( !input || !output || width == 0 || height == 0 || !detections || numDetections == 0)
    return 1;

  cl_float4 color = {{colors.x, colors.y, colors.z, colors.w}};
  		
  OCL_CHECK(clFinish(env.queue));
  auto start = std::chrono::steady_clock::now();
  
  for( int n=0; n < numDetections; n++ )
  {
    const int boxWidth = detections[n].width;
    const int boxHeight = detections[n].height;
    const int boxLeft = detections[n].left;
    const int boxTop = detections[n].top;
    
    // launch kernel
    const size_t blockDim[2] = {8, 8};
    const size_t gridDim[2] = {(size_t)(boxWidth+7)/8, (size_t)(boxHeight+7)/8};
    ocl_set_args(kernel,
      input, output, (cl_int)width, (cl_int)height, boxLeft, boxTop, boxWidth, boxHeight, color);
    ocl_launch(env, kernel, 2, gridDim, blockDim);
  }

  OCL_CHECK(clFinish(env.queue));
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Total kernel execution time: %f (s)\n", time * 1e-9f);

  return 0;
}

int main(int argc, char* argv[]) {
  ocl_options opt = ocl_parse_args(argc, argv);

  if (argc != 3) {
    printf("Usage: %s [--spirv[=file]] <width> <height>\n", argv[0]);
    return 1;
  }

  const int width = atoi(argv[1]);
  const int height = atoi(argv[2]);
  // the detections are placed with rand() % (width - 64) and
  // rand() % (height - 64)
  if (width <= 64 || height <= 64) {
    printf("width and height must be greater than 64\n");
    return 1;
  }
  const int img_size = width * height;
  const int img_size_byte = sizeof(float3) * width * height;

  srand(123);
  float3 *input = (float3*) malloc (img_size_byte);
  float3 *output = (float3*) malloc (img_size_byte);
  float3 *ref_output = (float3*) malloc (img_size_byte);

  for (int i = 0; i < img_size; i++) {
    ref_output[i].x = input[i].x = rand() % 256; 
    ref_output[i].y = input[i].y = rand() % 256; 
    ref_output[i].z = input[i].z = rand() % 256; 
  }
   
  ocl_env env;
  ocl_init(env, opt);
  // DetectionOverlayBox<float3>
  cl_kernel k_overlay = ocl_kernel(env, "DetectionOverlayBox");

  cl_mem d_input = ocl_buffer(env, CL_MEM_READ_ONLY, img_size_byte);
  cl_mem d_output = ocl_buffer(env, CL_MEM_READ_WRITE, img_size_byte);
  OCL_CHECK(clEnqueueWriteBuffer(env.queue, d_input, CL_TRUE, 0, img_size_byte, input, 0, NULL, NULL));
  OCL_CHECK(clEnqueueCopyBuffer(env.queue, d_input, d_output, 0, 0, img_size_byte, 0, NULL, NULL));

  const int numDetections = img_size * 0.8f;
  Box* detections = (Box*) malloc (numDetections * sizeof(Box));
  for (int i = 0; i < numDetections; i++) {
    detections[i].width = 64 + rand() % 128;
    detections[i].height = 64 + rand() % 128;
    detections[i].left = rand() % (width - 64);
    detections[i].top = rand() % (height - 64);
  }
   
  float4 colors = make_float4(255, 204, 203, 1); 

  DetectionOverlay<float3>(env, k_overlay, d_input, d_output, width, height, detections, numDetections, colors);  

  reference<float3>(input, ref_output, width, height, detections, numDetections, colors);  

  OCL_CHECK(clEnqueueReadBuffer(env.queue, d_output, CL_TRUE, 0, img_size_byte, output, 0, NULL, NULL));

  bool ok = true;
  for (int i = 0; i < img_size; i++) 
    if ((fabsf(ref_output[i].x - output[i].x) > 1e-3f) ||
        (fabsf(ref_output[i].y - output[i].y) > 1e-3f) ||
        (fabsf(ref_output[i].z - output[i].z) > 1e-3f)) {
      printf("Error at index %d\n", i);
      ok = false;
      break;
    }

  printf("%s\n", ok ? "PASS" : "FAIL");

  clReleaseMemObject(d_input);
  clReleaseMemObject(d_output);
  clReleaseKernel(k_overlay);
  free(input);
  free(output);
  free(ref_output);
  free(detections);
  return 0;
}
