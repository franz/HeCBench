/**********************************************************************
  Copyright ©2013 Advanced Micro Devices, Inc. All rights reserved.

  Redistribution and use in source and binary forms, with or without modification, are permitted provided that the following conditions are met:

  •   Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimer.
  •   Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following disclaimer in the documentation and/or
  other materials provided with the distribution.

  THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
  WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY
  DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS
  OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
  NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 ********************************************************************/

#include <chrono>
#include "ocl_common.h"
#include "scan.h"

// OpenCL state shared by the host functions below
static ocl_env env;
static cl_kernel k_blockAddition, k_ScanLargeArrays, k_prefixSum;

void bScan(const unsigned int blockSize,
           const unsigned int len,
           cl_mem inputBuffer,
           cl_mem outputBuffer,
           cl_mem blockSumBuffer)
{
  // set the block size
  size_t grid = len / blockSize;
  size_t block = blockSize / 2;

  ocl_set_args(k_ScanLargeArrays,
      outputBuffer, inputBuffer, ocl_local(sizeof(float)*blockSize), blockSize, blockSumBuffer);
  ocl_launch1(env, k_ScanLargeArrays, grid, block);
}

void pScan(const unsigned int blockSize,
           const unsigned int len,
           cl_mem inputBuffer,
           cl_mem outputBuffer)
{
  size_t grid = 1;
  size_t block = len / 2;
  ocl_set_args(k_prefixSum, outputBuffer, inputBuffer, ocl_local((len+1)*sizeof(float)), blockSize);
  ocl_launch1(env, k_prefixSum, grid, block);
}

void bAddition(const unsigned int blockSize,
    const unsigned int len,
    cl_mem inputBuffer,
    cl_mem outputBuffer)
{
  // set the block size
  size_t grid = len / blockSize;
  size_t block = blockSize;
  ocl_set_args(k_blockAddition, inputBuffer, outputBuffer);
  ocl_launch1(env, k_blockAddition, grid, block);
}


/*
 * Scan for verification
 */
void scanLargeArraysCPUReference(
    float * output,
    float * input,
    const unsigned int length)
{
  output[0] = 0;

  for(unsigned int i = 1; i < length; ++i)
  {
    output[i] = input[i-1] + output[i-1];
  }
}


int main(int argc, char * argv[])
{
  ocl_options opt = ocl_parse_args(argc, argv);

  if (argc != 4) {
    std::cout << "Usage: " << argv[0] << " [--spirv[=file]] <repeat> <input length> <block size>\n";
    return 1;
  }
  int iterations = atoi(argv[1]);
  int length = atoi(argv[2]);
  int blockSize = atoi(argv[3]);

  if(iterations < 1)
  {
    std::cout << "Error, iterations cannot be 0 or negative. Exiting..\n";
    return -1;
  }
  if(!isPowerOf2(length))
  {
    length = roundToPowerOf2(length);
  }

  if((length/blockSize>GROUP_SIZE)&&(((length)&(length-1))!=0))
  {
    std::cout << "Invalid length: " << length << std::endl;
    return -1;
  }

  // input buffer size
  unsigned int sizeBytes = length * sizeof(float);

  float* input = (float*) malloc (sizeBytes);

  // store device results for verification
  float* output = (float*) malloc (sizeBytes);

  // random initialisation of input
  fillRandom<float>(input, length, 1, 0, 255);

  blockSize = (blockSize < length/2) ? blockSize : length/2;

  // Calculate number of passes required
  float t = std::log((float)length) / std::log((float)blockSize);
  unsigned int pass = (unsigned int)t;

  // If t is equal to pass
  if(std::fabs(t - (float)pass) < 1e-7)
  {
    pass--;
  }

  ocl_init(env, opt);
  k_blockAddition = ocl_kernel(env, "blockAddition");
  k_ScanLargeArrays = ocl_kernel(env, "ScanLargeArrays");
  k_prefixSum = ocl_kernel(env, "prefixSum");

  // Create input buffer on device
  cl_mem inputBuffer = ocl_buffer(env, CL_MEM_READ_WRITE, sizeBytes);
  OCL_CHECK(clEnqueueWriteBuffer(env.queue, inputBuffer, CL_TRUE, 0, sizeBytes, input, 0, NULL, NULL));

  // Allocate output buffers
  std::vector<cl_mem> outputBuffers(pass);

  for(unsigned int i = 0; i < pass; i++)
  {
    int size = (int)(length / std::pow((float)blockSize,(float)i));
    cl_mem outputBuffer = ocl_buffer(env, CL_MEM_READ_WRITE, size * sizeof(float));
    outputBuffers[i] = outputBuffer;
  }

  // Allocate blockSumBuffers
  std::vector<cl_mem> blockSumBuffers(pass);

  for(unsigned int i = 0; i < pass; i++)
  {
    int size = (int)(length / std::pow((float)blockSize,(float)(i + 1)));
    cl_mem sum = ocl_buffer(env, CL_MEM_READ_WRITE, size * sizeof(float));
    blockSumBuffers[i] = sum;
  }

  // Create a tempBuffer on device
  int tempLength = (int)(length / std::pow((float)blockSize, (float)pass));

  cl_mem tempBuffer = ocl_buffer(env, CL_MEM_READ_WRITE, tempLength * sizeof(float));

  std::cout << "Executing kernel for " << iterations << " iterations\n";
  std::cout << "-------------------------------------------\n";

  OCL_CHECK(clFinish(env.queue));
  auto start = std::chrono::steady_clock::now();

  for(int n = 0; n < iterations; n++)
  {
    // Do block-wise sum
    bScan(blockSize, length, inputBuffer, outputBuffers[0], blockSumBuffers[0]);

    for(int i = 1; i < (int)pass; i++)
    {
      int size = (int)(length / std::pow((float)blockSize,(float)i));
      bScan(blockSize, size, blockSumBuffers[i - 1], outputBuffers[i], blockSumBuffers[i]);
    }

    // Do scan to tempBuffer
    pScan(blockSize, tempLength, blockSumBuffers[pass - 1], tempBuffer);

    // Do block-addition on outputBufferss
    bAddition(blockSize, (unsigned int)(length / std::pow((float)blockSize, (float)(pass - 1))),
        tempBuffer, outputBuffers[pass - 1]);

    for(int i = pass - 1; i > 0; i--)
    {
      bAddition(blockSize, (unsigned int)(length / std::pow((float)blockSize, (float)(i - 1))),
          outputBuffers[i], outputBuffers[i - 1]);
    }
  }

  OCL_CHECK(clFinish(env.queue));
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::cout << "Average execution time of scan kernels: " << time * 1e-3f / iterations
            << " (us)\n";

  OCL_CHECK(clEnqueueReadBuffer(env.queue, outputBuffers[0], CL_TRUE, 0, sizeBytes, output, 0, NULL, NULL));

  clReleaseMemObject(inputBuffer); 

  for(unsigned int i = 0; i < pass; i++)
  {
    clReleaseMemObject(outputBuffers[i]);
    clReleaseMemObject(blockSumBuffers[i]);
  }

  clReleaseMemObject(tempBuffer);
  clReleaseKernel(k_blockAddition);
  clReleaseKernel(k_ScanLargeArrays);
  clReleaseKernel(k_prefixSum);

  // verification
  float* verificationOutput = (float*)malloc(sizeBytes);
  memset(verificationOutput, 0, sizeBytes);

  // reference implementation
  scanLargeArraysCPUReference(verificationOutput, input, length);

  // compare the results and see if they match
  if (compare<float>(output, verificationOutput, length, (float)0.001))
    std::cout << "PASS" << std::endl;
  else
    std::cout << "FAIL" << std::endl;

  free(input);
  free(output);
  free(verificationOutput);
  return 0;
}
