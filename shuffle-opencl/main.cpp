/*
Copyright (c) 2015-2016 Advanced Micro Devices, Inc. All rights reserved.
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:
The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.
THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
*/

#include <chrono>
#include <cstdlib>
#include <iostream>
#include <cmath>
#include <string>
#include "ocl_common.h"

#define BUF_SIZE 256
#define PATTERN 0xDEADBEEF


// CPU implementation of matrix transpose
void matrixTransposeCPUReference(float* output, float* input, 
    unsigned int numGroups, unsigned int subGroupSize) {
  for (unsigned i = 0; i < numGroups; ++i) {
    for (unsigned j = 0; j < subGroupSize; j++) {
      output[i * subGroupSize + j] = input[i * subGroupSize + subGroupSize - j - 1];
    }
  }
}

void verifyBroadcast(const int *out, const int subGroupSize, int pattern = 0)
{
  int expected = pattern;
  if (pattern == 0) {
    for (int i = 0; i < subGroupSize; i++) 
      expected += i;
  }
  int errors = 0;
  for (int i = 0; i < BUF_SIZE; i++) {
    if (out[i] != expected) {
      std::cout << "(sg" << subGroupSize << ") ";
      std::cout << "ERROR @ " << i << ":  " << out[i] << "\n";
      ++errors;
      break;
    }
  }
  if (errors == 0)
    std::cout << "PASS\n";
  else
    std::cout << "FAIL\n";
}

void verifyTransposeMatrix(const float *TransposeMatrix,
                           const float* cpuTransposeMatrix, 
                           const int total, const int subGroupSize)
{
  int errors = 0;
  float eps = 1.0E-6;
  for (int i = 0; i < total; i++) {
    if (std::fabs(TransposeMatrix[i] - cpuTransposeMatrix[i]) > eps) {
      std::cout << "(sg" << subGroupSize << ") ";
      std::cout << "ITEM: " << i <<
        " cpu: " << cpuTransposeMatrix[i] <<
        " gpu: " << TransposeMatrix[i] << "\n";
      errors++;
      break;
    }
  }
  if (errors == 0)
    std::cout << "PASS\n";
  else
    std::cout << "FAIL\n";
}


// The kernels need sub-group shuffles with sub-group sizes forced to 8, 16
// and 32 (see kernels.cl). Check the device extensions before building.
static void check_device_support()
{
  ocl_env tmp;
  ocl_select_device(tmp);
  size_t len = 0;
  OCL_CHECK(clGetDeviceInfo(tmp.device, CL_DEVICE_EXTENSIONS, 0, NULL, &len));
  std::string ext(len, '\0');
  OCL_CHECK(clGetDeviceInfo(tmp.device, CL_DEVICE_EXTENSIONS, len, &ext[0], NULL));
  ext = " " + std::string(ext.c_str()) + " ";
  const char *required[] = { "cl_khr_subgroups", "cl_khr_subgroup_shuffle",
                             "cl_intel_required_subgroup_size" };
  bool ok = true;
  for (const char *r : required) {
    if (ext.find(std::string(" ") + r + " ") == std::string::npos) {
      std::cerr << "Error: the OpenCL device does not support " << r << "\n";
      ok = false;
    }
  }
  if (!ok) {
    std::cerr << "This test requires cl_khr_subgroups, cl_khr_subgroup_shuffle"
                 " and cl_intel_required_subgroup_size\n";
    exit(1);
  }

  // sub-group sizes 8, 16 and 32 must be available
  size_t nbytes = 0;
  OCL_CHECK(clGetDeviceInfo(tmp.device, CL_DEVICE_SUB_GROUP_SIZES_INTEL, 0, NULL, &nbytes));
  std::vector<size_t> sizes(nbytes / sizeof(size_t));
  OCL_CHECK(clGetDeviceInfo(tmp.device, CL_DEVICE_SUB_GROUP_SIZES_INTEL, nbytes, sizes.data(), NULL));
  for (size_t want : {8, 16, 32}) {
    bool found = false;
    for (size_t s : sizes) if (s == want) found = true;
    if (!found) {
      std::cerr << "Error: the OpenCL device does not support sub-group size "
                << want << "\n";
      exit(1);
    }
  }
}

int main(int argc, char* argv[]) {
  ocl_options opt = ocl_parse_args(argc, argv);

  if (argc != 3) {
    std::cerr << "Usage: " << argv[0] << " [--spirv[=file]] <repeat> <repeat for matrix transpose>\n";
    return 1;
  }
  const int repeat = atoi(argv[1]);
  const int repeat2 = atoi(argv[2]);

  check_device_support();

  ocl_env env;
  ocl_init(env, opt);
  cl_kernel k_bcast_shfl_sg8 = ocl_kernel(env, "bcast_shfl_sg8");
  cl_kernel k_bcast_shfl_xor_sg8 = ocl_kernel(env, "bcast_shfl_xor_sg8");
  cl_kernel k_bcast_shfl_sg16 = ocl_kernel(env, "bcast_shfl_sg16");
  cl_kernel k_bcast_shfl_xor_sg16 = ocl_kernel(env, "bcast_shfl_xor_sg16");
  cl_kernel k_bcast_shfl_sg32 = ocl_kernel(env, "bcast_shfl_sg32");
  cl_kernel k_bcast_shfl_xor_sg32 = ocl_kernel(env, "bcast_shfl_xor_sg32");
  cl_kernel k_transpose_shfl_sg8 = ocl_kernel(env, "transpose_shfl_sg8");
  cl_kernel k_transpose_shfl_sg16 = ocl_kernel(env, "transpose_shfl_sg16");
  cl_kernel k_transpose_shfl_sg32 = ocl_kernel(env, "transpose_shfl_sg32");

  std::cout << "Broadcast using shuffle functions\n";

  int *out = (int *)malloc(sizeof(int) * BUF_SIZE);
  cl_mem d_out = ocl_buffer(env, CL_MEM_READ_WRITE, sizeof(int) * BUF_SIZE);

  ocl_set_args(k_bcast_shfl_xor_sg8, d_out);
  ocl_set_args(k_bcast_shfl_xor_sg16, d_out);
  ocl_set_args(k_bcast_shfl_xor_sg32, d_out);
  ocl_set_args(k_bcast_shfl_sg8, (cl_int)PATTERN, d_out);
  ocl_set_args(k_bcast_shfl_sg16, (cl_int)PATTERN, d_out);
  ocl_set_args(k_bcast_shfl_sg32, (cl_int)PATTERN, d_out);

  // warmup
  for (int n = 0; n < repeat; n++)
    ocl_launch1(env, k_bcast_shfl_xor_sg8, 1, BUF_SIZE);
  OCL_CHECK(clFinish(env.queue));

  std::cout << "Broadcast using the shuffle xor function (subgroup sizes 8, 16, and 32) \n";
  auto begin = std::chrono::steady_clock::now();

  for (int n = 0; n < repeat; n++)
    ocl_launch1(env, k_bcast_shfl_xor_sg8, 1, BUF_SIZE);

  OCL_CHECK(clFinish(env.queue));
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - begin).count();
  std::cout << "Average kernel time (subgroup size = 8): "
            << time * 1e-3f / repeat << " (us)\n";

  OCL_CHECK(clEnqueueReadBuffer(env.queue, d_out, CL_TRUE, 0, sizeof(int) * BUF_SIZE, out, 0, NULL, NULL));
  verifyBroadcast(out, 8);

  begin = std::chrono::steady_clock::now();

  for (int n = 0; n < repeat; n++)
    ocl_launch1(env, k_bcast_shfl_xor_sg16, 1, BUF_SIZE);

  OCL_CHECK(clFinish(env.queue));
  end = std::chrono::steady_clock::now();
  time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - begin).count();
  std::cout << "Average kernel time (subgroup size = 16): "
            << time * 1e-3f / repeat << " (us)\n";

  OCL_CHECK(clEnqueueReadBuffer(env.queue, d_out, CL_TRUE, 0, sizeof(int) * BUF_SIZE, out, 0, NULL, NULL));
  verifyBroadcast(out, 16);

  begin = std::chrono::steady_clock::now();

  for (int n = 0; n < repeat; n++)
    ocl_launch1(env, k_bcast_shfl_xor_sg32, 1, BUF_SIZE);

  OCL_CHECK(clFinish(env.queue));
  end = std::chrono::steady_clock::now();
  time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - begin).count();
  std::cout << "Average kernel time (subgroup size = 32): "
            << time * 1e-3f / repeat << " (us)\n";

  OCL_CHECK(clEnqueueReadBuffer(env.queue, d_out, CL_TRUE, 0, sizeof(int) * BUF_SIZE, out, 0, NULL, NULL));
  verifyBroadcast(out, 32);

  std::cout << "Broadcast using the shuffle function (subgroup sizes 8, 16, and 32) \n";
  begin = std::chrono::steady_clock::now();

  for (int n = 0; n < repeat; n++)
    ocl_launch1(env, k_bcast_shfl_sg8, 1, BUF_SIZE);

  OCL_CHECK(clFinish(env.queue));
  end = std::chrono::steady_clock::now();
  time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - begin).count();
  std::cout << "Average kernel time (subgroup size = 8): "
            << time * 1e-3f / repeat << " (us)\n";

  OCL_CHECK(clEnqueueReadBuffer(env.queue, d_out, CL_TRUE, 0, sizeof(int) * BUF_SIZE, out, 0, NULL, NULL));
  verifyBroadcast(out, 8, PATTERN);

  begin = std::chrono::steady_clock::now();

  for (int n = 0; n < repeat; n++)
    ocl_launch1(env, k_bcast_shfl_sg16, 1, BUF_SIZE);

  OCL_CHECK(clFinish(env.queue));
  end = std::chrono::steady_clock::now();
  time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - begin).count();
  std::cout << "Average kernel time (subgroup size = 16): "
            << time * 1e-3f / repeat << " (us)\n";

  OCL_CHECK(clEnqueueReadBuffer(env.queue, d_out, CL_TRUE, 0, sizeof(int) * BUF_SIZE, out, 0, NULL, NULL));

  verifyBroadcast(out, 16, PATTERN);

  begin = std::chrono::steady_clock::now();

  for (int n = 0; n < repeat; n++)
    ocl_launch1(env, k_bcast_shfl_sg32, 1, BUF_SIZE);

  OCL_CHECK(clFinish(env.queue));
  end = std::chrono::steady_clock::now();
  time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - begin).count();
  std::cout << "Average kernel time (subgroup size = 32): "
            << time * 1e-3f / repeat << " (us)\n";

  OCL_CHECK(clEnqueueReadBuffer(env.queue, d_out, CL_TRUE, 0, sizeof(int) * BUF_SIZE, out, 0, NULL, NULL));
  verifyBroadcast(out, 32, PATTERN);

  free(out);
  OCL_CHECK(clReleaseMemObject(d_out));

  std::cout << "matrix transpose using the shuffle function (subgroup sizes are 8, 16, and 32)\n";

  const int total = 1 << 27;  // total number of elements in a matrix

  float* Matrix = (float*)malloc(total * sizeof(float));
  float* TransposeMatrix = (float*)malloc(total * sizeof(float));
  float* cpuTransposeMatrix = (float*)malloc(total * sizeof(float));

  // initialize the input data
  for (int i = 0; i < total; i++) {
    Matrix[i] = (float)i * 10.0f;
  }

  // allocate the memory on the device side
  cl_mem gpuMatrix = ocl_buffer(env, CL_MEM_READ_WRITE, total * sizeof(float));
  cl_mem gpuTransposeMatrix = ocl_buffer(env, CL_MEM_READ_WRITE, total * sizeof(float));

  OCL_CHECK(clEnqueueWriteBuffer(env.queue, gpuMatrix, CL_TRUE, 0, total * sizeof(float), Matrix, 0, NULL, NULL));

  ocl_set_args(k_transpose_shfl_sg8, gpuTransposeMatrix, gpuMatrix);
  ocl_set_args(k_transpose_shfl_sg16, gpuTransposeMatrix, gpuMatrix);
  ocl_set_args(k_transpose_shfl_sg32, gpuTransposeMatrix, gpuMatrix);

  begin = std::chrono::steady_clock::now();

  for (int n = 0; n < repeat2; n++)
    ocl_launch1(env, k_transpose_shfl_sg8, total/8, 8);

  OCL_CHECK(clFinish(env.queue));
  end = std::chrono::steady_clock::now();
  time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - begin).count();
  std::cout << "Average kernel time (subgroup size = 8): "
            << time * 1e-3f / repeat2 << " (us)\n";

  // Memory transfer from device to host
  OCL_CHECK(clEnqueueReadBuffer(env.queue, gpuTransposeMatrix, CL_TRUE, 0, total * sizeof(float), TransposeMatrix, 0, NULL, NULL));
  matrixTransposeCPUReference(cpuTransposeMatrix, Matrix, total/8, 8);
  verifyTransposeMatrix(TransposeMatrix, cpuTransposeMatrix, total, 8);

  begin = std::chrono::steady_clock::now();

  for (int n = 0; n < repeat2; n++)
    ocl_launch1(env, k_transpose_shfl_sg16, total/16, 16);

  OCL_CHECK(clFinish(env.queue));
  end = std::chrono::steady_clock::now();
  time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - begin).count();
  std::cout << "Average kernel time (subgroup size = 16): "
            << time * 1e-3f / repeat2 << " (us)\n";

  // Memory transfer from device to host
  OCL_CHECK(clEnqueueReadBuffer(env.queue, gpuTransposeMatrix, CL_TRUE, 0, total * sizeof(float), TransposeMatrix, 0, NULL, NULL));
  matrixTransposeCPUReference(cpuTransposeMatrix, Matrix, total/16, 16);
  verifyTransposeMatrix(TransposeMatrix, cpuTransposeMatrix, total, 16);

  begin = std::chrono::steady_clock::now();

  for (int n = 0; n < repeat2; n++)
    ocl_launch1(env, k_transpose_shfl_sg32, total/32, 32);

  OCL_CHECK(clFinish(env.queue));
  end = std::chrono::steady_clock::now();
  time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - begin).count();
  std::cout << "Average kernel time (subgroup size = 32): "
            << time * 1e-3f / repeat2 << " (us)\n";

  // Memory transfer from device to host
  OCL_CHECK(clEnqueueReadBuffer(env.queue, gpuTransposeMatrix, CL_TRUE, 0, total * sizeof(float), TransposeMatrix, 0, NULL, NULL));
  matrixTransposeCPUReference(cpuTransposeMatrix, Matrix, total/32, 32);
  verifyTransposeMatrix(TransposeMatrix, cpuTransposeMatrix, total, 32);

  // free the resources
  OCL_CHECK(clReleaseMemObject(gpuMatrix));
  OCL_CHECK(clReleaseMemObject(gpuTransposeMatrix));
  clReleaseKernel(k_bcast_shfl_sg8);
  clReleaseKernel(k_bcast_shfl_xor_sg8);
  clReleaseKernel(k_bcast_shfl_sg16);
  clReleaseKernel(k_bcast_shfl_xor_sg16);
  clReleaseKernel(k_bcast_shfl_sg32);
  clReleaseKernel(k_bcast_shfl_xor_sg32);
  clReleaseKernel(k_transpose_shfl_sg8);
  clReleaseKernel(k_transpose_shfl_sg16);
  clReleaseKernel(k_transpose_shfl_sg32);

  free(Matrix);
  free(TransposeMatrix);
  free(cpuTransposeMatrix);

  return 0;
}
