/**********************************************************************
* Copyright ©2013 Advanced Micro Devices, Inc. All rights reserved.
*
* Redistribution and use in source and binary forms, with or without modification, are permitted provided that the following conditions are met:
*
* Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimer.
* Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following disclaimer in the documentation and/or
*  other materials provided with the distribution.
*
* THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
* WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY
* DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS
* OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
* NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
* ********************************************************************/


#include <iostream>
#include <stdlib.h>
#include <string.h>
#include <chrono>
#include "ocl_common.h"

#define TREE_NUM 4096
#define TREE_SIZE 4096
#define GROUP_SIZE 256

int main(int argc, char * argv[])
{
  ocl_options opt = ocl_parse_args(argc, argv);

  if (argc != 2) {
    printf("Usage: %s [--spirv[=file]] <repeat>\n", argv[0]);
    return 1;
  }
  
  const int iterations = atoi(argv[1]); // Number of iterations for kernel execution
  const int treeSize = TREE_SIZE;
  const int treeNumber = TREE_NUM;
  bool fail = false;

  if(iterations < 1)
  {
    std::cout<<"Iterations cannot be 0 or negative. Exiting..\n";
    return -1;
  }

  if(treeNumber < GROUP_SIZE)
  {
    std::cout<<"treeNumber should be larger than the work group size"<<std::endl;
    return -1;
  }
  if(treeNumber % 256 !=0)
  {
    std::cout<<"treeNumber should be a multiple of 256"<<std::endl;
    return -1;
  }

  const int elements = treeSize * treeNumber;
  size_t inputSize = elements * sizeof(int);
  size_t outputSize = treeNumber * sizeof(int);

  // input data
  int* data = (int*) malloc (inputSize);

  // device result
  int *deviceResult = (int *)malloc(outputSize);

  // compute reference for verification
  int *reference = (int *)malloc(outputSize);
  memset(reference,0,outputSize);
  for(int i = 0; i < treeNumber; i++)
    for(int j = 0; j < treeSize; j++)
      reference[i] += i * treeSize + j;

  size_t grid = treeNumber/GROUP_SIZE;
  size_t block = GROUP_SIZE;

  ocl_env env;
  ocl_init(env, opt);
  cl_kernel k_aos = ocl_kernel(env, "AoSKernel");
  cl_kernel k_soa = ocl_kernel(env, "SoAKernel");

  cl_mem inputBuffer = ocl_buffer(env, CL_MEM_READ_WRITE, inputSize);

  cl_mem outputBuffer = ocl_buffer(env, CL_MEM_READ_WRITE, outputSize);

  ocl_set_args(k_aos, inputBuffer, outputBuffer, (cl_int)treeSize);
  ocl_set_args(k_soa, inputBuffer, outputBuffer, (cl_int)treeSize);

  //initialize aos data
  for (int i = 0; i < treeNumber; i++)
    for(int j = 0; j < treeSize; j++)
      data[j + i* treeSize] = j + i* treeSize;

  OCL_CHECK(clEnqueueWriteBuffer(env.queue, inputBuffer, CL_TRUE, 0, inputSize, data, 0, NULL, NULL));

  OCL_CHECK(clFinish(env.queue));
  auto start = std::chrono::steady_clock::now();

  for (int i = 0; i < iterations; i++)
    ocl_launch1(env, k_aos, grid, block);

  OCL_CHECK(clFinish(env.queue));
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::cout << "Average kernel execution time (AoS): "
            << (time * 1e-3f) / iterations << " (us)\n";

  OCL_CHECK(clEnqueueReadBuffer(env.queue, outputBuffer, CL_TRUE, 0, outputSize, deviceResult, 0, NULL, NULL));

  for(int i = 0; i < treeNumber; i++)
  {
    if(deviceResult[i] != reference[i])
    {
      fail = true;
      break;
    }
  }

  if (fail)
    std::cout << "FAIL\n";
  else
    std::cout << "PASS\n";

  //initialize soa data
  for (int i = 0; i < treeNumber; i++)
    for(int j = 0; j < treeSize; j++)
      data[i + j* treeNumber] = j + i* treeSize;

  OCL_CHECK(clEnqueueWriteBuffer(env.queue, inputBuffer, CL_TRUE, 0, inputSize, data, 0, NULL, NULL));

  // clear the AoS results so that they cannot pass the SoA check
  {
    cl_int zero = 0;
    OCL_CHECK(clEnqueueFillBuffer(env.queue, outputBuffer, &zero, sizeof(zero), 0, outputSize, 0, NULL, NULL));
  }

  OCL_CHECK(clFinish(env.queue));
  start = std::chrono::steady_clock::now();

  for (int i = 0; i < iterations; i++)
    ocl_launch1(env, k_soa, grid, block);

  OCL_CHECK(clFinish(env.queue));
  end = std::chrono::steady_clock::now();
  time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::cout << "Average kernel execution time (SoA): "
            << (time * 1e-3f) / iterations << " (us)\n";

  OCL_CHECK(clEnqueueReadBuffer(env.queue, outputBuffer, CL_TRUE, 0, outputSize, deviceResult, 0, NULL, NULL));

  fail = false;
  for(int i = 0; i < treeNumber; i++)
  {
    if(deviceResult[i] != reference[i])
    {
      fail = true;
      break;
    }
  }

  if (fail)
    std::cout << "FAIL\n";
  else
    std::cout << "PASS\n";
  
  clReleaseMemObject(inputBuffer);
  clReleaseMemObject(outputBuffer);
  clReleaseKernel(k_aos);
  clReleaseKernel(k_soa);
  free(deviceResult);
  free(reference);
  free(data);
  return 0;
}
