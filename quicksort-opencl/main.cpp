/*
   Copyright (c) 2014-2019, Intel Corporation
   Redistribution and use in source and binary forms, with or without
   modification, are permitted provided that the following conditions
   are met:
 * Redistributions of source code must retain the above copyright
 notice, this list of conditions and the following disclaimer.
 * Redistributions in binary form must reproduce the above
 copyright notice, this list of conditions and the following
 disclaimer in the documentation and/or other materials provided
 with the distribution.
 * Neither the name of Intel Corporation nor the names of its
 contributors may be used to endorse or promote products
 derived from this software without specific prior written
 permission.
 THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
 "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
 LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS
 FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE
 COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,
 INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING,
 BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
 LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
 LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN
 ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 POSSIBILITY OF SUCH DAMAGE.
 */

// QuicksortMain.cpp : Defines the entry point for the console application.
//

#include <stdio.h>
#include <assert.h>
#include <string.h>
#include <limits.h>
#include <math.h>
#include <iostream>
#include <algorithm>
#include <iterator>
#include <random>
#include <vector>
#include <map>
#include "ocl_common.h"

#define RUN_CPU_SORTS
//#define GET_DETAILED_PERFORMANCE

#define gpucheck(ans) OCL_CHECK(ans)

// Types:
typedef unsigned int uint;
#ifdef min
#undef min
#endif
#ifdef max
#undef max
#endif

/// return a timestamp with sub-second precision
/** QueryPerformanceCounter and clock_gettime have an undefined starting point (null/zero)
 *  and can wrap around, i.e. be nulled again. **/
double seconds() {
  struct timespec now;
  clock_gettime(CLOCK_MONOTONIC, &now);
  return now.tv_sec + now.tv_nsec / 1000000000.0;
}


bool parseArgs(int argc, char** argv, unsigned int* test_iterations, unsigned int* widthReSz, unsigned int* heightReSz)
{
  const char sUsageString[512] = "Usage: Quicksort [--spirv[=file]] [num test iterations] [SurfWidth(^2 only)] [SurfHeight(^2 only)]";

  if (argc != 4)
  {
    printf(sUsageString);
    return false;
  }
  else
  {
    *test_iterations  = atoi (argv[1]);
    *widthReSz  = atoi (argv[2]);
    *heightReSz  = atoi (argv[3]);
    return true;
  }
}


#include "Quicksort.h"

// OpenCL state shared by the host functions below
static ocl_env env;
static cl_kernel gqsort_kernel_uint, gqsort_kernel_float, gqsort_kernel_double;
static cl_kernel lqsort_kernel_uint, lqsort_kernel_float, lqsort_kernel_double;

// select the kernel instantiation (see kernels.cl) for a data type
template <class T> cl_kernel gqsort_kernel();
template <> cl_kernel gqsort_kernel<uint>() { return gqsort_kernel_uint; }
template <> cl_kernel gqsort_kernel<float>() { return gqsort_kernel_float; }
template <> cl_kernel gqsort_kernel<double>() { return gqsort_kernel_double; }
template <class T> cl_kernel lqsort_kernel();
template <> cl_kernel lqsort_kernel<uint>() { return lqsort_kernel_uint; }
template <> cl_kernel lqsort_kernel<float>() { return lqsort_kernel_float; }
template <> cl_kernel lqsort_kernel<double>() { return lqsort_kernel_double; }


template <class T>
T* partition(T* left, T* right, T pivot) {
  // move pivot to the end
  T temp = *right;
  *right = pivot;
  *left = temp;

  T* store = left;

  for(T* p = left; p != right; p++) {
    if (*p < pivot) {
      temp = *store;
      *store = *p;
      *p = temp;
      store++;
    }
  }

  temp = *store;
  *store = pivot;
  *right = temp;

  return store;
}

  template <class T>
void quicksort(T* data, int left, int right)
{
  T* store = partition(data + left, data + right, data[left]);
  int nright = store-data;
  int nleft = nright+1;

  if (left < nright) {
    if (nright - left > 32) {
      quicksort(data, left, nright);
    } else
      std::sort(data + left, data + nright + 1);
  }

  if (nleft < right) {
    if (right - nleft > 32)  {
      quicksort(data, nleft, right);
    } else {
      std::sort(data + nleft, data + right + 1);
    }
  }
}

template <class T>
void gqsort(cl_mem db,
    cl_mem dnb,
    std::vector<block_record<T>>& blocks,
    std::vector<parent_record>& parents,
    std::vector<work_record<T>>& news,
    bool reset) {

  news.resize(blocks.size()*2);

#ifdef GET_DETAILED_PERFORMANCE
  static double absoluteTotal = 0.0;
  static uint count = 0;

  if (reset) {
    absoluteTotal = 0.0;
    count = 0;
  }

  double beginClock, endClock;
  beginClock = seconds();
#endif

  cl_mem blocksb = ocl_buffer(env, CL_MEM_READ_WRITE, sizeof(block_record<T>)*blocks.size());
  cl_mem parentsb = ocl_buffer(env, CL_MEM_READ_WRITE, sizeof(parent_record)*parents.size());
  cl_mem newsb = ocl_buffer(env, CL_MEM_READ_WRITE, sizeof(work_record<T>)*news.size());
  gpucheck(clEnqueueWriteBuffer(env.queue, blocksb, CL_TRUE, 0, sizeof(block_record<T>)*blocks.size(), blocks.data(), 0, NULL, NULL));
  gpucheck(clEnqueueWriteBuffer(env.queue, parentsb, CL_TRUE, 0, sizeof(parent_record)*parents.size(), parents.data(), 0, NULL, NULL));
  gpucheck(clEnqueueWriteBuffer(env.queue, newsb, CL_TRUE, 0, sizeof(work_record<T>)*news.size(), news.data(), 0, NULL, NULL));

  cl_kernel k = gqsort_kernel<T>();
  ocl_set_args(k, db, dnb, blocksb, parentsb, newsb);
  ocl_launch1(env, k, blocks.size(), GQSORT_LOCAL_WORKGROUP_SIZE);

  gpucheck( clFinish(env.queue) );
  gpucheck(clEnqueueReadBuffer(env.queue, newsb, CL_TRUE, 0, sizeof(work_record<T>)*news.size(), news.data(), 0, NULL, NULL));

  gpucheck(clReleaseMemObject(blocksb));
  gpucheck(clReleaseMemObject(parentsb));
  gpucheck(clReleaseMemObject(newsb));

#ifdef GET_DETAILED_PERFORMANCE
  endClock = seconds();
  double totalTime = endClock - beginClock;
  absoluteTotal += totalTime;
  std::cout << ++count << ": gqsort time " << absoluteTotal * 1000 << " ms" << std::endl;
#endif

#ifdef DEBUG
  printf("\noutput news\n");
  for (int i = 0; i < news.size(); i++) {
    printf("%u %u %u %u\n", news[i].start, news[i].end, news[i].pivot, news[i].direction);
  }
#endif
}

template <class T>
void lqsort(cl_mem db, cl_mem dnb, std::vector<work_record<T>>& done) {

#ifdef GET_DETAILED_PERFORMANCE
  double beginClock, endClock;
  beginClock = seconds();
#endif
  //std::cout << "done size is " << done.size() << std::endl;

  cl_mem doneb = ocl_buffer(env, CL_MEM_READ_WRITE, sizeof(work_record<T>)*done.size());
  gpucheck(clEnqueueWriteBuffer(env.queue, doneb, CL_TRUE, 0, sizeof(work_record<T>)*done.size(), done.data(), 0, NULL, NULL));

  cl_kernel k = lqsort_kernel<T>();
  ocl_set_args(k, db, dnb, doneb);
  ocl_launch1(env, k, done.size(), LQSORT_LOCAL_WORKGROUP_SIZE);
  gpucheck( clFinish(env.queue) );

  // Lets do phase 2 pass
  gpucheck(clReleaseMemObject(doneb));
#ifdef GET_DETAILED_PERFORMANCE
  endClock = seconds();
  double totalTime = endClock - beginClock;
  std::cout << "lqsort time " << totalTime * 1000 << " ms" << std::endl;
#endif
}

size_t optp(size_t s, double k, size_t m) {
  return (size_t)pow(2, floor(log(s*k + m)/log(2.0) + 0.5));
}

template <class T>
void GPUQSort(size_t size, T* d, T* dn)  {

  // allocate buffers
  cl_mem db = ocl_buffer(env, CL_MEM_READ_WRITE, ((sizeof(T)*size)/64 + 1)*64);
  gpucheck(clEnqueueWriteBuffer(env.queue, db, CL_TRUE, 0, ((sizeof(T)*size)/64 + 1)*64, d, 0, NULL, NULL));
  cl_mem dnb = ocl_buffer(env, CL_MEM_READ_WRITE, ((sizeof(T)*size)/64 + 1)*64);
  gpucheck(clEnqueueWriteBuffer(env.queue, dnb, CL_TRUE, 0, ((sizeof(T)*size)/64 + 1)*64, dn, 0, NULL, NULL));

  const size_t MAXSEQ = optp(size, 0.00009516, 203);
  const size_t MAX_SIZE = 12*std::max(MAXSEQ, (size_t)QUICKSORT_BLOCK_SIZE);
  //std::cout << "MAXSEQ = " << MAXSEQ << std::endl;
  uint startpivot = median_host(d[0], d[size/2], d[size-1]);
  std::vector<work_record<T>> work, done, news;
  work.reserve(MAX_SIZE);
  done.reserve(MAX_SIZE);
  news.reserve(MAX_SIZE);
  std::vector<parent_record> parent_records;
  parent_records.reserve(MAX_SIZE);
  std::vector<block_record<T>> blocks;
  blocks.reserve(MAX_SIZE);

  work.push_back(work_record<T>(0, size, startpivot, 1));

  bool reset = true;

  while(!work.empty() /*&& work.size() + done.size() < MAXSEQ*/) {
    size_t blocksize = 0;

    for(auto it = work.begin(); it != work.end(); ++it) {
      blocksize += std::max((it->end - it->start)/MAXSEQ, (size_t)1);
    }
    for(auto it = work.begin(); it != work.end(); ++it) {
      uint start = it->start;
      uint end   = it->end;
      uint pivot = it->pivot;
      uint direction = it->direction;
      uint blockcount = (end - start + blocksize - 1)/blocksize;
      parent_record prnt(start, end, start, end, blockcount-1);
      parent_records.push_back(prnt);

      for(uint i = 0; i < blockcount - 1; i++) {
        uint bstart = start + blocksize*i;
        block_record<T> br(bstart, bstart+blocksize, pivot, direction, parent_records.size()-1);
        blocks.push_back(br);
      }
      block_record<T> br(start + blocksize*(blockcount - 1), end, pivot, direction, parent_records.size()-1);
      blocks.push_back(br);
    }
    //std::cout << " blocks = " << blocks.size() << " parent records = " << parent_records.size() << " news = " << news.size() << std::endl;

    gqsort<T>(db, dnb, blocks, parent_records, news, reset);

    reset = false;
    work.clear();
    parent_records.clear();
    blocks.clear();
    for(auto it = news.begin(); it != news.end(); ++it) {
      if (it->direction != EMPTY_RECORD) {
        if (it->end - it->start <= QUICKSORT_BLOCK_SIZE /*size/MAXSEQ*/) {
          if (it->end - it->start > 0)
            done.push_back(*it);
        } else {
          work.push_back(*it);
        }
      }
    }
    news.clear();
  }
  for(auto it = work.begin(); it != work.end(); ++it) {
    if (it->end - it->start > 0)
      done.push_back(*it);
  }

  if (done.size() > 0)
    lqsort<T>(db, dnb, done);

  gpucheck(clEnqueueReadBuffer(env.queue, db, CL_TRUE, 0, ((sizeof(T)*size)/64 + 1)*64, d, 0, NULL, NULL));
  gpucheck(clReleaseMemObject(db));
  gpucheck(clReleaseMemObject(dnb));
}

template <class T>
int test(uint arraySize, unsigned int  NUM_ITERATIONS,
         const std::string& type_name)
{
  double totalTime, quickSortTime, stdSortTime;
  double beginClock, endClock;

  printf("\n\n\n--------------------------------------------------------------------\n");
  printf("Allocating array size of %d (data type: %s)\n", arraySize, type_name.c_str());
  T* pArray = (T*)aligned_alloc (4096, ((arraySize*sizeof(T))/64 + 1)*64);
  T* pArrayCopy = (T*)aligned_alloc (4096, ((arraySize*sizeof(T))/64 + 1)*64);
  std::generate(pArray, pArray + arraySize, [](){static T i = 0; return ++i; });
  std::shuffle(pArray, pArray + arraySize, std::mt19937(19937));

#ifdef RUN_CPU_SORTS
  std::cout << "Sorting the regular way..." << std::endl;
  std::copy(pArray, pArray + arraySize, pArrayCopy);

  beginClock = seconds();
  std::sort(pArrayCopy, pArrayCopy + arraySize);
  endClock = seconds();
  totalTime = endClock - beginClock;
  std::cout << "Time to sort: " << totalTime * 1000 << " ms" << std::endl;
  stdSortTime = totalTime;

  std::cout << "quicksort on the cpu: " << std::endl;
  std::copy(pArray, pArray + arraySize, pArrayCopy);

  beginClock = seconds();
  quicksort(pArrayCopy, 0, arraySize-1);
  endClock = seconds();
  totalTime = endClock - beginClock;
  std::cout << "Time to sort: " << totalTime * 1000 << " ms" << std::endl;
  quickSortTime = totalTime;
#ifdef TRUST_BUT_VERIFY
  {
    std::vector<uint> verify(arraySize);
    std::copy(pArray, pArray + arraySize, verify.begin());

    std::cout << "verifying: ";
    std::sort(verify.begin(), verify.end());
    bool correct = std::equal(verify.begin(), verify.end(), pArrayCopy);
    unsigned int num_discrepancies = 0;
    if (!correct) {
      for(size_t i = 0; i < arraySize; i++) {
        if (verify[i] != pArrayCopy[i]) {
          //std:: cout << "discrepancy at " << i << " " << pArrayCopy[i] << " expected " << verify[i] << std::endl;
          num_discrepancies++;
        }
      }
    }
    std::cout << std::boolalpha << correct << std::endl;
    if (!correct) {
      char y;
      std::cout << "num_discrepancies: " << num_discrepancies << std::endl;
      std::cin >> y;
    }
  }
#endif
#endif // RUN_CPU_SORTS

  std::cout << "Sorting with GPU quicksort: " << std::endl;
  std::vector<uint> original(arraySize);
  std::copy(pArray, pArray + arraySize, original.begin());

  std::vector<double> times;
  times.resize(NUM_ITERATIONS);
  double AverageTime = 0.0;
  uint num_failures = 0;
  for(uint k = 0; k < NUM_ITERATIONS; k++) {
    std::copy(original.begin(), original.end(), pArray);
    std::vector<uint> seqs;
    std::vector<uint> verify(arraySize);
    std::copy(pArray, pArray + arraySize, verify.begin());

    beginClock = seconds();
    GPUQSort(arraySize, pArray, pArrayCopy);
    endClock = seconds();
    totalTime = endClock - beginClock;
    std::cout << "Time to sort: " << totalTime * 1000 << " ms" << std::endl;
    times[k] = totalTime;
    AverageTime += totalTime;
#ifdef TRUST_BUT_VERIFY
    std::cout << "verifying: ";
    std::sort(verify.begin(), verify.end());
    bool correct = std::equal(verify.begin(), verify.end(), pArray);
    unsigned int num_discrepancies = 0;
    if (!correct) {
      for(size_t i = 0; i < arraySize; i++) {
        if (verify[i] != pArray[i]) {
          std:: cout << "discrepancy at " << i << " " << pArray[i] << " expected " << verify[i] << std::endl;
          num_discrepancies++;
        }
      }
    }
    std::cout << std::boolalpha << correct << std::endl;
    if (!correct) {
      std::cout << "num_discrepancies: " << num_discrepancies << std::endl;
      num_failures ++;
    }
#endif
  }
  std::cout << " Number of failures: " << num_failures << " out of " << NUM_ITERATIONS << std::endl;
  AverageTime = AverageTime/NUM_ITERATIONS;
  std::cout << "Average Time: " << AverageTime * 1000 << " ms" << std::endl;
  double stdDev = 0.0, minTime = 1000000.0, maxTime = 0.0;
  for(uint k = 0; k < NUM_ITERATIONS; k++)
  {
    stdDev += (AverageTime - times[k])*(AverageTime - times[k]);
    minTime = std::min(minTime, times[k]);
    maxTime = std::max(maxTime, times[k]);
  }

  if (NUM_ITERATIONS > 1) {
    stdDev = sqrt(stdDev/(NUM_ITERATIONS - 1));
    std::cout << "Standard Deviation: " << stdDev * 1000 << std::endl;
    std::cout << "%error (3*stdDev)/Average: " << 3*stdDev / AverageTime * 100 << "%" << std::endl;
    std::cout << "min time: " << minTime * 1000 << " ms" << std::endl;
    std::cout << "max time: " << maxTime * 1000 << " ms" << std::endl;
  }

#ifdef RUN_CPU_SORTS
  std::cout << "Average speedup over CPU quicksort: " << quickSortTime/AverageTime << std::endl;
  std::cout << "Average speedup over CPU std::sort: " << stdSortTime/AverageTime << std::endl;
#endif // RUN_CPU_SORTS

  printf("-------done--------------------------------------------------------\n");
  free(pArray);
  free(pArrayCopy);

  return 0;
}


int main(int argc, char** argv)
{
  ocl_options opt = ocl_parse_args(argc, argv);

  unsigned int  NUM_ITERATIONS;
  uint      heightReSz, widthReSz;


  bool success = parseArgs (argc, argv, &NUM_ITERATIONS, &widthReSz, &heightReSz);
  if (!success) return -1;

  ocl_init(env, opt);
  gqsort_kernel_uint = ocl_kernel(env, "gqsort_kernel_uint");
  gqsort_kernel_float = ocl_kernel(env, "gqsort_kernel_float");
  gqsort_kernel_double = ocl_kernel(env, "gqsort_kernel_double");
  lqsort_kernel_uint = ocl_kernel(env, "lqsort_kernel_uint");
  lqsort_kernel_float = ocl_kernel(env, "lqsort_kernel_float");
  lqsort_kernel_double = ocl_kernel(env, "lqsort_kernel_double");

  uint arraySize = widthReSz*heightReSz;
  test<uint>(arraySize, NUM_ITERATIONS, "uint");
  test<float>(arraySize, NUM_ITERATIONS, "float");
  test<double>(arraySize, NUM_ITERATIONS, "double");

  clReleaseKernel(gqsort_kernel_uint);
  clReleaseKernel(gqsort_kernel_float);
  clReleaseKernel(gqsort_kernel_double);
  clReleaseKernel(lqsort_kernel_uint);
  clReleaseKernel(lqsort_kernel_float);
  clReleaseKernel(lqsort_kernel_double);
  return 0;
}



