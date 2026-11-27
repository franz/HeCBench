#include <fcntl.h>
#include <float.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <unistd.h>
#include <sys/types.h>
#include <sys/stat.h>
#include <time.h>
#include "mergesort.h"

////////////////////////////////////////////////////////////////////////////////
// Defines
////////////////////////////////////////////////////////////////////////////////
#define BLOCKSIZE  256
#define ROW_LENGTH  BLOCKSIZE * 4
#define ROWS    4096

////////////////////////////////////////////////////////////////////////////////
// The mergesort algorithm
////////////////////////////////////////////////////////////////////////////////

// OpenCL kernels (sortElement, mergeSortPass, mergepack) are in kernels.cl

float4* runMergeSort(int listsize, int divisions,
    float4 *d_origList, float4 *d_resultList,
    int *sizes, int *nullElements,
    unsigned int *origOffsets){

  int *startaddr = (int *)malloc((divisions + 1)*sizeof(int));
  int largestSize = -1;
  startaddr[0] = 0;
  for(int i=1; i<=divisions; i++)
  {
    startaddr[i] = startaddr[i-1] + sizes[i-1];
    if(sizes[i-1] > largestSize) largestSize = sizes[i-1];
  }
  largestSize *= 4;

#ifdef MERGE_WG_SIZE_0
  const int THREADS = MERGE_WG_SIZE_0;
#else
  const int THREADS = 256;
#endif
  size_t local[] = {THREADS,1,1};
  size_t blocks = ((listsize/4)%THREADS == 0) ? (listsize/4)/THREADS : (listsize/4)/THREADS + 1;
  size_t grid[3];

  cl_kernel k_sortElement = ocl_kernel(env, "sortElement");
  cl_kernel k_mergeSortPass = ocl_kernel(env, "mergeSortPass");
  cl_kernel k_mergepack = ocl_kernel(env, "mergepack");

  // divided by four 
  cl_mem d_resultList_buff;
  d_resultList_buff = ocl_buffer(env, CL_MEM_READ_WRITE, sizeof(float4)*listsize/4);

  cl_mem d_origList_buff;
  d_origList_buff = ocl_buffer(env, CL_MEM_READ_WRITE, sizeof(float4)*listsize/4);
  OCL_CHECK(clEnqueueWriteBuffer(env.queue, d_origList_buff, CL_FALSE, 0, sizeof(float4)*listsize/4, d_origList, 0, NULL, NULL));

  cl_mem d_constStartAddr;
  d_constStartAddr = ocl_buffer(env, CL_MEM_READ_WRITE, sizeof(int)*(divisions+1));
  OCL_CHECK(clEnqueueWriteBuffer(env.queue, d_constStartAddr, CL_FALSE, 0, sizeof(int)*(divisions+1), startaddr, 0, NULL, NULL));

  ocl_set_args(k_sortElement, d_resultList_buff, d_origList_buff, listsize/4);
  ocl_launch1(env, k_sortElement, blocks, THREADS);

  int nrElems = 2;

  while(true){
    int floatsperthread = (nrElems*4);
    int threadsPerDiv = (int)ceil(largestSize/(float)floatsperthread);
    int threadsNeeded = threadsPerDiv * divisions;

#ifdef MERGE_WG_SIZE_1
    local[0] = MERGE_WG_SIZE_1;
#else
    local[0] = 208;
#endif

    grid[0] = ((threadsNeeded%local[0]) == 0) ?
      threadsNeeded/local[0] :
      (threadsNeeded/local[0]) + 1;
    if(grid[0] < 8){
      grid[0] = 8;
      local[0] = ((threadsNeeded%grid[0]) == 0) ?
        threadsNeeded / grid[0] :
        (threadsNeeded / grid[0]) + 1;
    }
    // Swap orig/result list
    cl_mem tempList = d_origList_buff;
    d_origList_buff = d_resultList_buff;
    d_resultList_buff = tempList;

    ocl_set_args(k_mergeSortPass, d_origList_buff, d_resultList_buff, 
        d_constStartAddr, threadsPerDiv, nrElems, listsize/4);
    ocl_launch1(env, k_mergeSortPass, grid[0], local[0]);

    nrElems *= 2;
    floatsperthread = (nrElems*4);

    if(threadsPerDiv == 1) break;
  }


#ifdef MERGE_WG_SIZE_0
  local[0] = MERGE_WG_SIZE_0;
#else
  local[0] = 256;
#endif
  grid[0] = ((largestSize%local[0]) == 0) ?  largestSize/local[0] : (largestSize/local[0]) + 1;
  grid[1] = divisions;

  cl_mem d_finalStartAddr;
  d_finalStartAddr = ocl_buffer(env, CL_MEM_READ_WRITE, sizeof(unsigned int)*(divisions+1));
  OCL_CHECK(clEnqueueWriteBuffer(env.queue, d_finalStartAddr, CL_FALSE, 0, sizeof(unsigned int)*(divisions+1), origOffsets, 0, NULL, NULL));

  cl_mem d_nullElements;
  d_nullElements = ocl_buffer(env, CL_MEM_READ_WRITE, sizeof(unsigned int)*divisions);
  OCL_CHECK(clEnqueueWriteBuffer(env.queue, d_nullElements, CL_FALSE, 0, sizeof(unsigned int)*divisions, nullElements, 0, NULL, NULL));

  size_t grids[2] = {grid[0], grid[1]}; 
  size_t threads[2] = {local[0], local[1]}; 

  ocl_set_args(k_mergepack,
      d_origList_buff, 
      d_resultList_buff, 
      d_constStartAddr,
      d_finalStartAddr, 
      d_nullElements);
  ocl_launch(env, k_mergepack, 2, grids, threads);

  OCL_CHECK(clEnqueueReadBuffer(env.queue, d_origList_buff, CL_TRUE, 0, sizeof(float4)*listsize/4, d_origList, 0, NULL, NULL));

  clReleaseMemObject(d_resultList_buff);
  clReleaseMemObject(d_origList_buff);
  clReleaseMemObject(d_finalStartAddr);
  clReleaseMemObject(d_constStartAddr);
  clReleaseMemObject(d_nullElements);
  clReleaseKernel(k_sortElement);
  clReleaseKernel(k_mergeSortPass);
  clReleaseKernel(k_mergepack);
  free(startaddr);
  return d_origList;
}
