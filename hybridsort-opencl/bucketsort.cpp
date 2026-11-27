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
#include "bucketsort.h"

// OpenCL kernels (histogram1024, bucketcount, bucketprefix, bucketsort)
// are in kernels.cl

////////////////////////////////////////////////////////////////////////////////
// Forward declarations
////////////////////////////////////////////////////////////////////////////////
void calcPivotPoints(float *histogram, int histosize, int listsize,
    int divisions, float min, float max, float *pivotPoints,
    float histo_width);

////////////////////////////////////////////////////////////////////////////////
// Given the input array of floats and the min and max of the distribution,
// sort the elements into float4 aligned buckets of roughly equal size
////////////////////////////////////////////////////////////////////////////////
void bucketSort(float *d_input, float *d_output, int listsize,
    int *sizes, int *nullElements, float minimum, float maximum,
    unsigned int *origOffsets)
{

  const int histosize = 1024;
  //  ////////////////////////////////////////////////////////////////////////////
  //  // First pass - Create 1024 bin histogram
  //  ////////////////////////////////////////////////////////////////////////////
  unsigned int* h_offsets = (unsigned int *) malloc(DIVISIONS * sizeof(unsigned int));
  for(int i = 0; i < DIVISIONS; i++){
    h_offsets[i] = 0;
  }
  float* pivotPoints = (float *)malloc(DIVISIONS * sizeof(float));
  float* historesult = (float *)malloc(histosize * sizeof(float));

  int blocks = ((listsize - 1) / (BUCKET_THREAD_N * BUCKET_BAND)) + 1;

  cl_kernel k_histogram1024 = ocl_kernel(env, "histogram1024");
  cl_kernel k_bucketcount = ocl_kernel(env, "bucketcount");
  cl_kernel k_bucketprefix = ocl_kernel(env, "bucketprefix");
  cl_kernel k_bucketsort = ocl_kernel(env, "bucketsort");

  cl_mem d_input_buff;
  cl_mem d_offsets_buff;
  d_input_buff = ocl_buffer(env, CL_MEM_READ_WRITE, sizeof(float)*(listsize + DIVISIONS*4));
  OCL_CHECK(clEnqueueWriteBuffer(env.queue, d_input_buff, CL_FALSE, 0, sizeof(float)*(listsize + DIVISIONS*4), d_input, 0, NULL, NULL));
  d_offsets_buff = ocl_buffer(env, CL_MEM_READ_WRITE, sizeof(unsigned int)*DIVISIONS);

  size_t global_histogram = 6144;

#ifdef HISTO_WG_SIZE_0
  size_t local_histogram = HISTO_WG_SIZE_0;
#else
  size_t local_histogram = 96;
#endif

  OCL_CHECK(clEnqueueWriteBuffer(env.queue, d_offsets_buff, CL_FALSE, 0, sizeof(unsigned int)*DIVISIONS, h_offsets, 0, NULL, NULL));
  ocl_set_args(k_histogram1024,
      d_offsets_buff, d_input_buff, listsize, minimum, maximum);
  ocl_launch1(env, k_histogram1024, global_histogram/local_histogram, local_histogram);
  OCL_CHECK(clEnqueueReadBuffer(env.queue, d_offsets_buff, CL_TRUE, 0, sizeof(unsigned int)*histosize, h_offsets, 0, NULL, NULL));

  for(int i=0; i<histosize; i++) {
    historesult[i] = (float)h_offsets[i];
  }


  //  ///////////////////////////////////////////////////////////////////////////
  //  // Calculate pivot points (CPU algorithm)
  //  ///////////////////////////////////////////////////////////////////////////
  calcPivotPoints(historesult, histosize, listsize, DIVISIONS,
      minimum, maximum, pivotPoints,
      (maximum - minimum)/(float)histosize);
  //
  //  ///////////////////////////////////////////////////////////////////////////
  //  // Count the bucket sizes in new divisions
  //  ///////////////////////////////////////////////////////////////////////////


  cl_mem d_pivotPoints_buff;
  cl_mem d_indice_buff;
  cl_mem d_prefixoffsets_buff;

  d_pivotPoints_buff = ocl_buffer(env, CL_MEM_READ_WRITE, sizeof(float)*DIVISIONS);
  OCL_CHECK(clEnqueueWriteBuffer(env.queue, d_pivotPoints_buff, CL_FALSE, 0, sizeof(float)*DIVISIONS, pivotPoints, 0, NULL, NULL));

  d_indice_buff = ocl_buffer(env, CL_MEM_READ_WRITE, sizeof(int)*listsize);
  d_prefixoffsets_buff = ocl_buffer(env, CL_MEM_READ_WRITE, sizeof(unsigned int)* blocks * BUCKET_BLOCK_MEMORY);

  ocl_set_args(k_bucketcount, d_input_buff, d_indice_buff, d_prefixoffsets_buff,
      d_pivotPoints_buff, listsize); 
  ocl_launch1(env, k_bucketcount, blocks, BUCKET_THREAD_N);

  //
  //  ///////////////////////////////////////////////////////////////////////////
  //  // Prefix scan offsets and align each division to float4 (required by
  //  // mergesort)
  //  ///////////////////////////////////////////////////////////////////////////
#ifdef BUCKET_WG_SIZE_0
  size_t localpre = BUCKET_WG_SIZE_0;
#else
  size_t localpre = 128;
#endif
  size_t globalpre = DIVISIONS;

  ocl_set_args(k_bucketprefix, d_prefixoffsets_buff, d_offsets_buff, blocks);
  ocl_launch1(env, k_bucketprefix, globalpre/localpre, localpre);

  // copy the sizes from device to host
  OCL_CHECK(clEnqueueReadBuffer(env.queue, d_offsets_buff, CL_TRUE, 0, sizeof(unsigned int)*DIVISIONS, h_offsets, 0, NULL, NULL));

  origOffsets[0] = 0;
  for(int i=0; i<DIVISIONS; i++){
    origOffsets[i+1] = h_offsets[i] + origOffsets[i];
    if((h_offsets[i] % 4) != 0){
      nullElements[i] = (h_offsets[i] & ~3) + 4 - h_offsets[i];
    }
    else nullElements[i] = 0;
  }
  for(int i=0; i<DIVISIONS; i++) sizes[i] = (h_offsets[i] + nullElements[i])/4;
  for(int i=0; i<DIVISIONS; i++) {
    if((h_offsets[i] % 4) != 0)  h_offsets[i] = (h_offsets[i] & ~3) + 4;
  }
  for(int i=1; i<DIVISIONS; i++) h_offsets[i] = h_offsets[i-1] + h_offsets[i];
  for(int i=DIVISIONS - 1; i>0; i--) h_offsets[i] = h_offsets[i-1];
  h_offsets[0] = 0;

  //  ///////////////////////////////////////////////////////////////////////////
  //  // Finally, sort the lot
  //  ///////////////////////////////////////////////////////////////////////////

  // update the h_offsets on the device
  OCL_CHECK(clEnqueueWriteBuffer(env.queue, d_offsets_buff, CL_FALSE, 0, sizeof(unsigned int)*DIVISIONS, h_offsets, 0, NULL, NULL));

  cl_mem d_bucketOutput;
  d_bucketOutput = ocl_buffer(env, CL_MEM_READ_WRITE, sizeof(float)*(listsize + DIVISIONS*4)); 
  OCL_CHECK(clEnqueueWriteBuffer(env.queue, d_bucketOutput, CL_FALSE, 0, sizeof(float)*(listsize + DIVISIONS*4), d_output, 0, NULL, NULL)); 

  ocl_set_args(k_bucketsort, d_input_buff, d_indice_buff, d_bucketOutput,
      d_prefixoffsets_buff, d_offsets_buff, listsize);
  ocl_launch1(env, k_bucketsort, blocks, BUCKET_THREAD_N);

  OCL_CHECK(clEnqueueReadBuffer(env.queue, d_bucketOutput, CL_TRUE, 0, sizeof(float)*(listsize + DIVISIONS*4), d_output, 0, NULL, NULL));

  clReleaseMemObject(d_bucketOutput);
  clReleaseMemObject(d_input_buff);
  clReleaseMemObject(d_offsets_buff);
  clReleaseMemObject(d_pivotPoints_buff);
  clReleaseMemObject(d_indice_buff);
  clReleaseMemObject(d_prefixoffsets_buff);
  clReleaseKernel(k_histogram1024);
  clReleaseKernel(k_bucketcount);
  clReleaseKernel(k_bucketprefix);
  clReleaseKernel(k_bucketsort);
  free(pivotPoints);
  free(historesult);
}
////////////////////////////////////////////////////////////////////////////////
// Given a histogram of the list, figure out suitable pivotpoints that divide
// the list into approximately listsize/divisions elements each
////////////////////////////////////////////////////////////////////////////////
void calcPivotPoints(float *histogram, int histosize, int listsize,
    int divisions, float min, float max, float *pivotPoints, float histo_width)
{
  float elemsPerSlice = listsize/(float)divisions;
  float startsAt = min;
  float endsAt = min + histo_width;
  float we_need = elemsPerSlice;
  int p_idx = 0;
  for(int i=0; i<histosize; i++)
  {
    if(i == histosize - 1){
      if(!(p_idx < divisions)){
        pivotPoints[p_idx++] = startsAt + (we_need/histogram[i]) * histo_width;
      }
      break;
    }
    while(histogram[i] > we_need){
      if(!(p_idx < divisions)){
        printf("i=%d, p_idx = %d, divisions = %d\n", i, p_idx, divisions);
        exit(0);
      }
      pivotPoints[p_idx++] = startsAt + (we_need/histogram[i]) * histo_width;
      startsAt += (we_need/histogram[i]) * histo_width;
      histogram[i] -= we_need;
      we_need = elemsPerSlice;
    }
    // grab what we can from what remains of it
    we_need -= histogram[i];

    startsAt = endsAt;
    endsAt += histo_width;
  }
  while(p_idx < divisions){
    pivotPoints[p_idx] = pivotPoints[p_idx-1];
    p_idx++;
  }
}
