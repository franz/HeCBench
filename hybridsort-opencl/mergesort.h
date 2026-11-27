#ifndef __MERGESORT
#define __MERGESORT

#include "bucketsort.h"

// host-side float4 (only used for pointer casts and sizeof)
typedef cl_float4 float4;

float4* runMergeSort(int listsize, int divisions,
					 float4 *d_origList, float4 *d_resultList,
					 int *sizes, int *nullElements,
					 unsigned int *origOffsets);
#endif
