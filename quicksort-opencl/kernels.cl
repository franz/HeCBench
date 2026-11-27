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

// OpenCL C port of quicksort-cuda/QuicksortKernels.cuh and the device part of
// quicksort-cuda/Quicksort.h. The CUDA templates are instantiated by hand for
// the types used by the host (uint, float, double); the kernel names carry a
// _uint / _float / _double suffix.

#pragma OPENCL EXTENSION cl_khr_fp64 : enable

// Default configuration of Quicksort.h (neither CPU_DEVICE nor NVIDIA_GPU is
// defined by the Makefile); must match Quicksort.h of the host code.
// Note that SORT_THRESHOLD should always be 2X LQSORT_LOCAL_WORKGROUP_SIZE due to the use of bitonic sort
// Always try LQSORT_LOCAL_WORKGROUP_SIZE to be 8X smaller than QUICKSORT_BLOCK_SIZE - then try everything else :)
#define QUICKSORT_BLOCK_SIZE         1728 
#define GQSORT_LOCAL_WORKGROUP_SIZE   128 
#define LQSORT_LOCAL_WORKGROUP_SIZE   128 
#define SORT_THRESHOLD                256 

#define EMPTY_RECORD             42

// select<uint, bool> / select<uint, uint> of Quicksort.h (c ? b : a)
uint select_u (uint a, uint b, uint c) {
  return c ? b : a;
}

uint median(uint x1, uint x2, uint x3) {
	if (x1 < x2) {
		if (x2 < x3) {
			return x2;
		} else {
      return select_u(x1, x3, x1 < x3);
		}
	} else { // x1 >= x2
		if (x1 < x3) {
			return x1;
		} else { // x1 >= x3
      return select_u(x2, x3, x2 < x3);
		}
	}
}

// parent record contains everything kernels need to know about the parent of a set of blocks:
// initially, the first two fields equal to the third and fourth fields respectively
// blockcount contains the total number of blocks associated with the parent.
// During processing, sstart and send get incremented. At the end of gqsort_kernel, all the 
// parent record fields are used to calculate new pivots and new work records.
typedef struct parent_record {
	uint sstart, send, oldstart, oldend, blockcount; 
} parent_record;

// plus_prescan<uint> (only used on the __local uint lt/gt arrays)
void plus_prescan( __local uint *a,  __local uint *b) {
  uint av = *a;
  uint bv = *b;
  *a = bv;
  *b = bv + av;
}

  // record to push start of the sequence, end of the sequence and direction of sorting on internal stack
  typedef struct workstack_record {
    uint start;
    uint end;
    uint direction;
  } workstack_record;

#define PUSH(START, END)       if (localid == 0) { \
  ++workstack_pointer; \
  workstack_record wr = { (START), (END), direction ^ 1 }; \
  workstack[workstack_pointer] = wr; \
} \
barrier(CLK_LOCAL_MEM_FENCE);

//============================================================================
// Instantiation for T = uint
//============================================================================

// work record contains info about the part of array that is still longer than QUICKSORT_BLOCK_SIZE and 
// therefore cannot be processed by lqsort_kernel yet. It contins the start and the end indexes into 
// an array to be sorted, associated pivot and direction of the sort. 
typedef struct work_record_uint {
	uint start;
	uint end;
	uint pivot;
	uint direction;
} work_record_uint;

// block record contains everything kernels needs to know about the block:
// start and end indexes into input array, pivot, direction of sorting and the parent record index
typedef struct block_record_uint {
	uint start;
	uint end;
	uint pivot;
	uint direction;
	uint parent;
} block_record_uint;

/// bitonic_sort: sort 2*LOCAL_THREADCOUNT elements
void bitonic_sort_uint( __local uint* sh_data, const uint localid)
{
  for (uint ulevel = 1; ulevel < LQSORT_LOCAL_WORKGROUP_SIZE; ulevel <<= 1) {
    for (uint j = ulevel; j > 0; j >>= 1) {
      uint pos = 2*localid - (localid & (j - 1));

      uint direction = localid & ulevel;
      uint av = sh_data[pos], bv = sh_data[pos + j];
      const bool sortThem = av > bv;
      const uint greater = select_u(bv, av, sortThem);
      const uint lesser  = select_u(av, bv, sortThem);

      sh_data[pos]     = select_u(lesser, greater, direction);
      sh_data[pos + j] = select_u(greater, lesser, direction);
      barrier(CLK_LOCAL_MEM_FENCE);
    }
  }

  for (uint j = LQSORT_LOCAL_WORKGROUP_SIZE; j > 0; j >>= 1) {
    uint pos = 2*localid - (localid & (j - 1));

    uint av = sh_data[pos], bv = sh_data[pos + j];
    const bool sortThem = av > bv;
    sh_data[pos]      = select_u(av, bv, sortThem);
    sh_data[pos + j]  = select_u(bv, av, sortThem);

    barrier(CLK_LOCAL_MEM_FENCE);
  }
}

void sort_threshold_uint( __local uint* data_in, 
    __global uint* data_out,
    uint start, 
    uint end,  
    __local uint* temp, 
    uint localid) 
{
  uint tsum = end - start;
  if (tsum == SORT_THRESHOLD) {
    bitonic_sort_uint(data_in+start, localid);
    for (uint i = localid; i < SORT_THRESHOLD; i += LQSORT_LOCAL_WORKGROUP_SIZE) {
      data_out[start + i] = data_in[start + i];
    }
  } else if (tsum > 1) {
    for (uint i = localid; i < SORT_THRESHOLD; i += LQSORT_LOCAL_WORKGROUP_SIZE) {
      if (i < tsum) {
        temp[i] = data_in[start + i];
      } else {
        temp[i] = (uint)UINT_MAX;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    bitonic_sort_uint(temp, localid);

    for (uint i = localid; i < tsum; i += LQSORT_LOCAL_WORKGROUP_SIZE) {
      data_out[start + i] = temp[i];
    }
  } else if (tsum == 1 && localid == 0) {
    data_out[start] = data_in[start];
  } 
}

//----------------------------------------------------------------------------
// Kernel implements gqsort_kernel
//----------------------------------------------------------------------------

__kernel void
gqsort_kernel_uint( __global uint* d,  __global uint* dn,  __global block_record_uint* blocks,  __global parent_record* parents,  __global work_record_uint* result) 
{
  const uint blockid    = get_group_id(0);
  const uint localid    = get_local_id(0);
  __local uint lt[GQSORT_LOCAL_WORKGROUP_SIZE+1], gt[GQSORT_LOCAL_WORKGROUP_SIZE+1], ltsum, gtsum, lbeg, gbeg;
  uint i, lfrom, gfrom, lpivot, gpivot, tmp, ltp = 0, gtp = 0;

  // Get the sequence block assigned to this work group
  block_record_uint block = blocks[blockid];
  uint start = block.start, end = block.end, direction = block.direction;
  uint pivot = block.pivot; 

  __global parent_record* pparent = parents + block.parent; 
  __global uint* psstart, *psend, *poldstart, *poldend, *pblockcount;
  __global uint *s, *sn;

  // GPU-Quicksort cannot sort in place, as the regular quicksort algorithm can.
  // It therefore needs two arrays to sort things out. We start sorting in the 
  // direction of d -> dn and then change direction after each run of gqsort_kernel.
  // Which direction we are sorting: d -> dn or dn -> d?
  if (direction == 1) {
    s = d;
    sn = dn;
  } else {
    s = dn;
    sn = d;
  }

  // Set thread __local counters to zero
  lt[localid] = gt[localid] = 0;
  barrier(CLK_LOCAL_MEM_FENCE);

  // Align thread accesses for coalesced reads.
  // Go through data...
  for(i = start + localid; i < end; i += GQSORT_LOCAL_WORKGROUP_SIZE) {
    tmp = s[i];
    // counting elements that are smaller ...
    if (tmp < pivot)
      ltp++;
    // or larger compared to the pivot.
    if (tmp > pivot) 
      gtp++;
  }
  lt[localid] = ltp;
  gt[localid] = gtp;
  barrier(CLK_LOCAL_MEM_FENCE);

  // calculate cumulative sums
  uint n;
  for(i = 1; i < GQSORT_LOCAL_WORKGROUP_SIZE; i <<= 1) {
    n = 2*i - 1;
    if ((localid & n) == n) {
      lt[localid] += lt[localid-i];
      gt[localid] += gt[localid-i];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  if ((localid & n) == n) {
    lt[GQSORT_LOCAL_WORKGROUP_SIZE] = ltsum = lt[localid];
    gt[GQSORT_LOCAL_WORKGROUP_SIZE] = gtsum = gt[localid];
    lt[localid] = 0;
    gt[localid] = 0;
  }

  for(i = GQSORT_LOCAL_WORKGROUP_SIZE/2; i >= 1; i >>= 1) {
    n = 2*i - 1;
    if ((localid & n) == n) {
      plus_prescan(&lt[localid - i], &lt[localid]);
      plus_prescan(&gt[localid - i], &gt[localid]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  // Allocate memory in the sequence this block is a part of
  if (localid == 0) {
    // get shared variables
    psstart = &pparent->sstart;
    psend = &pparent->send;
    poldstart = &pparent->oldstart;
    poldend = &pparent->oldend;
    pblockcount = &pparent->blockcount;
    // Atomic increment allocates memory to write to.
    lbeg = atomic_add(psstart, ltsum);
    // Atomic is necessary since multiple blocks access this
    gbeg = atomic_sub(psend, gtsum) - gtsum;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  // Allocate locations for work items
  lfrom = lbeg + lt[localid];
  gfrom = gbeg + gt[localid];

  // go thru data again writing elements to their correct position
  for(i = start + localid; i < end; i += GQSORT_LOCAL_WORKGROUP_SIZE) {
    tmp = s[i];
    // increment counts
    if (tmp < pivot) 
      sn[lfrom++] = tmp;

    if (tmp > pivot) 
      sn[gfrom++] = tmp;
  }
  barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);

  if (localid == 0) {
    //if (atomic_dec(pblockcount) == 0) {
    if (atomic_sub(pblockcount, 1) == 0) {
      uint sstart = *psstart;
      uint send = *psend;
      uint oldstart = *poldstart;
      uint oldend = *poldend;

      // Store the pivot value between the new sequences
      for(i = sstart; i < send; i ++) {
        d[i] = pivot;
      }

      lpivot = sn[oldstart];
      gpivot = sn[oldend-1];
      if (oldstart < sstart) {
        lpivot = median(lpivot,sn[(oldstart+sstart) >> 1], sn[sstart-1]);
      } 
      if (send < oldend) {
        gpivot = median(sn[send],sn[(oldend+send) >> 1], gpivot);
      }

      __global work_record_uint* result1 = result + 2*blockid;
      __global work_record_uint* result2 = result1 + 1;

      // change the direction of the sort.
      direction ^= 1;

      work_record_uint r1 = {oldstart, sstart, lpivot, direction};
      *result1 = r1;

      work_record_uint r2 = {send, oldend, gpivot, direction};
      *result2 = r2;
    }
  }
  }

//---------------------------------------------------------------------------------------
// Kernel implements the last stage of GPU-Quicksort, when all the subsequences are small
// enough to be processed in __local memory. It uses similar algorithm to gqsort_kernel to 
// move items around the pivot and then switches to bitonic sort for sequences in
// the range [1, SORT_THRESHOLD] 
//
// d - input array
// dn - scratch array of the same size as the input array
// seqs - array of records to be sorted in a __local memory, one sequence per work group.
//---------------------------------------------------------------------------------------

__kernel void 
lqsort_kernel_uint(__global uint* d, __global uint* dn, __global work_record_uint* seqs) 
{
  const uint blockid    = get_group_id(0);
  const uint localid    = get_local_id(0);

  // workstack: stores the start and end of the sequences, direction of sort
  // If the sequence is less that SORT_THRESHOLD, it gets sorted. 
  // It will only be pushed on the stack if it greater than the SORT_THRESHOLD. 
  // Note, that the sum of ltsum + gtsum is less than QUICKSORT_BLOCK_SIZE. 
  // The total sum of the length of records on the stack cannot exceed QUICKSORT_BLOCK_SIZE, 
  // but each individual record should be greater than SORT_THRESHOLD, so the maximum length 
  // of the stack is QUICKSORT_BLOCK_SIZE/SORT_THRESHOLD - in the case of BDW GT2 the length 
  // of the stack is 2 :)
  __local workstack_record workstack[QUICKSORT_BLOCK_SIZE/SORT_THRESHOLD]; 
  __local int workstack_pointer;

  __local uint mys[QUICKSORT_BLOCK_SIZE], mysn[QUICKSORT_BLOCK_SIZE], temp[SORT_THRESHOLD];
  __local uint *__local s, *__local sn;
  __local uint ltsum, gtsum;
  __local uint lt[LQSORT_LOCAL_WORKGROUP_SIZE+1], gt[LQSORT_LOCAL_WORKGROUP_SIZE+1];
  uint i, tmp, ltp, gtp;

  work_record_uint block = seqs[blockid];
  const uint d_offset = block.start;
  uint start = 0; 
  uint end   = block.end - d_offset;

  uint direction = 1; // which direction to sort
  // initialize workstack and workstack_pointer: push the initial sequence on the stack
  if (localid == 0) {
    workstack_pointer = 0; // beginning of the stack
    workstack_record wr = { start, end, direction };
    workstack[0] = wr;
  }
  // copy block of data to be sorted by one workgroup into __local memory
  // note that indeces of __local data go from 0 to end-start-1
  if (block.direction == 1) {
    for (i = localid; i < end; i += LQSORT_LOCAL_WORKGROUP_SIZE) {
      mys[i] = d[i+d_offset];
    }
  } else {
    for (i = localid; i < end; i += LQSORT_LOCAL_WORKGROUP_SIZE) {
      mys[i] = dn[i+d_offset];
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  while (workstack_pointer >= 0) { 
    // pop up the stack
    workstack_record wr = workstack[workstack_pointer];
    start = wr.start;
    end = wr.end;
    direction = wr.direction;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (localid == 0) {
      --workstack_pointer;

      ltsum = gtsum = 0;  
    }
    if (direction == 1) {
      s = mys;
      sn = mysn;
    } else {
      s = mysn;
      sn = mys;
    }
    // Set thread __local counters to zero
    lt[localid] = gt[localid] = 0;
    ltp = gtp = 0;
    barrier(CLK_LOCAL_MEM_FENCE);

    // Pick a pivot
    uint pivot = s[start];
    if (start < end) {
      pivot = median(pivot, s[(start+end) >> 1], s[end-1]);
    }
    // Align work item accesses for coalesced reads.
    // Go through data...
    for(i = start + localid; i < end; i += LQSORT_LOCAL_WORKGROUP_SIZE) {
      tmp = s[i];
      // counting elements that are smaller ...
      if (tmp < pivot)
        ltp++;
      // or larger compared to the pivot.
      if (tmp > pivot) 
        gtp++;
    }
    lt[localid] = ltp;
    gt[localid] = gtp;
    barrier(CLK_LOCAL_MEM_FENCE);

    // calculate cumulative sums
    uint n;
    for(i = 1; i < LQSORT_LOCAL_WORKGROUP_SIZE; i <<= 1) {
      n = 2*i - 1;
      if ((localid & n) == n) {
        lt[localid] += lt[localid-i];
        gt[localid] += gt[localid-i];
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }

    if ((localid & n) == n) {
      lt[LQSORT_LOCAL_WORKGROUP_SIZE] = ltsum = lt[localid];
      gt[LQSORT_LOCAL_WORKGROUP_SIZE] = gtsum = gt[localid];
      lt[localid] = 0;
      gt[localid] = 0;
    }

    for(i = LQSORT_LOCAL_WORKGROUP_SIZE/2; i >= 1; i >>= 1) {
      n = 2*i - 1;
      if ((localid & n) == n) {
        plus_prescan(&lt[localid - i], &lt[localid]);
        plus_prescan(&gt[localid - i], &gt[localid]);
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }

    // Allocate locations for work items
    uint lfrom = start + lt[localid];
    uint gfrom = end - gt[localid+1];

    // go thru data again writing elements to their correct position
    for (i = start + localid; i < end; i += LQSORT_LOCAL_WORKGROUP_SIZE) {
      tmp = s[i];
      // increment counts
      if (tmp < pivot) 
        sn[lfrom++] = tmp;

      if (tmp > pivot) 
        sn[gfrom++] = tmp;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Store the pivot value between the new sequences
    for (i = start + ltsum + localid;i < end - gtsum; i += LQSORT_LOCAL_WORKGROUP_SIZE) {
      d[i+d_offset] = pivot;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // if the sequence is shorter than SORT_THRESHOLD
    // sort it using an alternative sort and place result in d
    if (ltsum <= SORT_THRESHOLD) {
      sort_threshold_uint(sn, d+d_offset, start, start + ltsum, temp, localid);
    } else {
      PUSH(start, start + ltsum);
    }

    if (gtsum <= SORT_THRESHOLD) {
      sort_threshold_uint(sn, d+d_offset, end - gtsum, end, temp, localid);
    } else {
      PUSH(end - gtsum, end);
    }
  }
}

//============================================================================
// Instantiation for T = float
//============================================================================

// work record contains info about the part of array that is still longer than QUICKSORT_BLOCK_SIZE and 
// therefore cannot be processed by lqsort_kernel yet. It contins the start and the end indexes into 
// an array to be sorted, associated pivot and direction of the sort. 
typedef struct work_record_float {
	uint start;
	uint end;
	float pivot;
	uint direction;
} work_record_float;

// block record contains everything kernels needs to know about the block:
// start and end indexes into input array, pivot, direction of sorting and the parent record index
typedef struct block_record_float {
	uint start;
	uint end;
	float pivot;
	uint direction;
	uint parent;
} block_record_float;

/// bitonic_sort: sort 2*LOCAL_THREADCOUNT elements
void bitonic_sort_float( __local float* sh_data, const uint localid)
{
  for (uint ulevel = 1; ulevel < LQSORT_LOCAL_WORKGROUP_SIZE; ulevel <<= 1) {
    for (uint j = ulevel; j > 0; j >>= 1) {
      uint pos = 2*localid - (localid & (j - 1));

      uint direction = localid & ulevel;
      uint av = sh_data[pos], bv = sh_data[pos + j];
      const bool sortThem = av > bv;
      const uint greater = select_u(bv, av, sortThem);
      const uint lesser  = select_u(av, bv, sortThem);

      sh_data[pos]     = select_u(lesser, greater, direction);
      sh_data[pos + j] = select_u(greater, lesser, direction);
      barrier(CLK_LOCAL_MEM_FENCE);
    }
  }

  for (uint j = LQSORT_LOCAL_WORKGROUP_SIZE; j > 0; j >>= 1) {
    uint pos = 2*localid - (localid & (j - 1));

    uint av = sh_data[pos], bv = sh_data[pos + j];
    const bool sortThem = av > bv;
    sh_data[pos]      = select_u(av, bv, sortThem);
    sh_data[pos + j]  = select_u(bv, av, sortThem);

    barrier(CLK_LOCAL_MEM_FENCE);
  }
}

void sort_threshold_float( __local float* data_in, 
    __global float* data_out,
    uint start, 
    uint end,  
    __local float* temp, 
    uint localid) 
{
  uint tsum = end - start;
  if (tsum == SORT_THRESHOLD) {
    bitonic_sort_float(data_in+start, localid);
    for (uint i = localid; i < SORT_THRESHOLD; i += LQSORT_LOCAL_WORKGROUP_SIZE) {
      data_out[start + i] = data_in[start + i];
    }
  } else if (tsum > 1) {
    for (uint i = localid; i < SORT_THRESHOLD; i += LQSORT_LOCAL_WORKGROUP_SIZE) {
      if (i < tsum) {
        temp[i] = data_in[start + i];
      } else {
        temp[i] = (float)UINT_MAX;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    bitonic_sort_float(temp, localid);

    for (uint i = localid; i < tsum; i += LQSORT_LOCAL_WORKGROUP_SIZE) {
      data_out[start + i] = temp[i];
    }
  } else if (tsum == 1 && localid == 0) {
    data_out[start] = data_in[start];
  } 
}

//----------------------------------------------------------------------------
// Kernel implements gqsort_kernel
//----------------------------------------------------------------------------

__kernel void
gqsort_kernel_float( __global float* d,  __global float* dn,  __global block_record_float* blocks,  __global parent_record* parents,  __global work_record_float* result) 
{
  const uint blockid    = get_group_id(0);
  const uint localid    = get_local_id(0);
  __local uint lt[GQSORT_LOCAL_WORKGROUP_SIZE+1], gt[GQSORT_LOCAL_WORKGROUP_SIZE+1], ltsum, gtsum, lbeg, gbeg;
  uint i, lfrom, gfrom, lpivot, gpivot, tmp, ltp = 0, gtp = 0;

  // Get the sequence block assigned to this work group
  block_record_float block = blocks[blockid];
  uint start = block.start, end = block.end, direction = block.direction;
  float pivot = block.pivot; 

  __global parent_record* pparent = parents + block.parent; 
  __global uint* psstart, *psend, *poldstart, *poldend, *pblockcount;
  __global float *s, *sn;

  // GPU-Quicksort cannot sort in place, as the regular quicksort algorithm can.
  // It therefore needs two arrays to sort things out. We start sorting in the 
  // direction of d -> dn and then change direction after each run of gqsort_kernel.
  // Which direction we are sorting: d -> dn or dn -> d?
  if (direction == 1) {
    s = d;
    sn = dn;
  } else {
    s = dn;
    sn = d;
  }

  // Set thread __local counters to zero
  lt[localid] = gt[localid] = 0;
  barrier(CLK_LOCAL_MEM_FENCE);

  // Align thread accesses for coalesced reads.
  // Go through data...
  for(i = start + localid; i < end; i += GQSORT_LOCAL_WORKGROUP_SIZE) {
    tmp = s[i];
    // counting elements that are smaller ...
    if (tmp < pivot)
      ltp++;
    // or larger compared to the pivot.
    if (tmp > pivot) 
      gtp++;
  }
  lt[localid] = ltp;
  gt[localid] = gtp;
  barrier(CLK_LOCAL_MEM_FENCE);

  // calculate cumulative sums
  uint n;
  for(i = 1; i < GQSORT_LOCAL_WORKGROUP_SIZE; i <<= 1) {
    n = 2*i - 1;
    if ((localid & n) == n) {
      lt[localid] += lt[localid-i];
      gt[localid] += gt[localid-i];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  if ((localid & n) == n) {
    lt[GQSORT_LOCAL_WORKGROUP_SIZE] = ltsum = lt[localid];
    gt[GQSORT_LOCAL_WORKGROUP_SIZE] = gtsum = gt[localid];
    lt[localid] = 0;
    gt[localid] = 0;
  }

  for(i = GQSORT_LOCAL_WORKGROUP_SIZE/2; i >= 1; i >>= 1) {
    n = 2*i - 1;
    if ((localid & n) == n) {
      plus_prescan(&lt[localid - i], &lt[localid]);
      plus_prescan(&gt[localid - i], &gt[localid]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  // Allocate memory in the sequence this block is a part of
  if (localid == 0) {
    // get shared variables
    psstart = &pparent->sstart;
    psend = &pparent->send;
    poldstart = &pparent->oldstart;
    poldend = &pparent->oldend;
    pblockcount = &pparent->blockcount;
    // Atomic increment allocates memory to write to.
    lbeg = atomic_add(psstart, ltsum);
    // Atomic is necessary since multiple blocks access this
    gbeg = atomic_sub(psend, gtsum) - gtsum;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  // Allocate locations for work items
  lfrom = lbeg + lt[localid];
  gfrom = gbeg + gt[localid];

  // go thru data again writing elements to their correct position
  for(i = start + localid; i < end; i += GQSORT_LOCAL_WORKGROUP_SIZE) {
    tmp = s[i];
    // increment counts
    if (tmp < pivot) 
      sn[lfrom++] = tmp;

    if (tmp > pivot) 
      sn[gfrom++] = tmp;
  }
  barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);

  if (localid == 0) {
    //if (atomic_dec(pblockcount) == 0) {
    if (atomic_sub(pblockcount, 1) == 0) {
      uint sstart = *psstart;
      uint send = *psend;
      uint oldstart = *poldstart;
      uint oldend = *poldend;

      // Store the pivot value between the new sequences
      for(i = sstart; i < send; i ++) {
        d[i] = pivot;
      }

      lpivot = sn[oldstart];
      gpivot = sn[oldend-1];
      if (oldstart < sstart) {
        lpivot = median(lpivot,sn[(oldstart+sstart) >> 1], sn[sstart-1]);
      } 
      if (send < oldend) {
        gpivot = median(sn[send],sn[(oldend+send) >> 1], gpivot);
      }

      __global work_record_float* result1 = result + 2*blockid;
      __global work_record_float* result2 = result1 + 1;

      // change the direction of the sort.
      direction ^= 1;

      work_record_float r1 = {oldstart, sstart, lpivot, direction};
      *result1 = r1;

      work_record_float r2 = {send, oldend, gpivot, direction};
      *result2 = r2;
    }
  }
  }

//---------------------------------------------------------------------------------------
// Kernel implements the last stage of GPU-Quicksort, when all the subsequences are small
// enough to be processed in __local memory. It uses similar algorithm to gqsort_kernel to 
// move items around the pivot and then switches to bitonic sort for sequences in
// the range [1, SORT_THRESHOLD] 
//
// d - input array
// dn - scratch array of the same size as the input array
// seqs - array of records to be sorted in a __local memory, one sequence per work group.
//---------------------------------------------------------------------------------------

__kernel void 
lqsort_kernel_float(__global float* d, __global float* dn, __global work_record_float* seqs) 
{
  const uint blockid    = get_group_id(0);
  const uint localid    = get_local_id(0);

  // workstack: stores the start and end of the sequences, direction of sort
  // If the sequence is less that SORT_THRESHOLD, it gets sorted. 
  // It will only be pushed on the stack if it greater than the SORT_THRESHOLD. 
  // Note, that the sum of ltsum + gtsum is less than QUICKSORT_BLOCK_SIZE. 
  // The total sum of the length of records on the stack cannot exceed QUICKSORT_BLOCK_SIZE, 
  // but each individual record should be greater than SORT_THRESHOLD, so the maximum length 
  // of the stack is QUICKSORT_BLOCK_SIZE/SORT_THRESHOLD - in the case of BDW GT2 the length 
  // of the stack is 2 :)
  __local workstack_record workstack[QUICKSORT_BLOCK_SIZE/SORT_THRESHOLD]; 
  __local int workstack_pointer;

  __local float mys[QUICKSORT_BLOCK_SIZE], mysn[QUICKSORT_BLOCK_SIZE], temp[SORT_THRESHOLD];
  __local float *__local s, *__local sn;
  __local uint ltsum, gtsum;
  __local uint lt[LQSORT_LOCAL_WORKGROUP_SIZE+1], gt[LQSORT_LOCAL_WORKGROUP_SIZE+1];
  uint i, tmp, ltp, gtp;

  work_record_float block = seqs[blockid];
  const uint d_offset = block.start;
  uint start = 0; 
  uint end   = block.end - d_offset;

  uint direction = 1; // which direction to sort
  // initialize workstack and workstack_pointer: push the initial sequence on the stack
  if (localid == 0) {
    workstack_pointer = 0; // beginning of the stack
    workstack_record wr = { start, end, direction };
    workstack[0] = wr;
  }
  // copy block of data to be sorted by one workgroup into __local memory
  // note that indeces of __local data go from 0 to end-start-1
  if (block.direction == 1) {
    for (i = localid; i < end; i += LQSORT_LOCAL_WORKGROUP_SIZE) {
      mys[i] = d[i+d_offset];
    }
  } else {
    for (i = localid; i < end; i += LQSORT_LOCAL_WORKGROUP_SIZE) {
      mys[i] = dn[i+d_offset];
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  while (workstack_pointer >= 0) { 
    // pop up the stack
    workstack_record wr = workstack[workstack_pointer];
    start = wr.start;
    end = wr.end;
    direction = wr.direction;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (localid == 0) {
      --workstack_pointer;

      ltsum = gtsum = 0;  
    }
    if (direction == 1) {
      s = mys;
      sn = mysn;
    } else {
      s = mysn;
      sn = mys;
    }
    // Set thread __local counters to zero
    lt[localid] = gt[localid] = 0;
    ltp = gtp = 0;
    barrier(CLK_LOCAL_MEM_FENCE);

    // Pick a pivot
    uint pivot = s[start];
    if (start < end) {
      pivot = median(pivot, s[(start+end) >> 1], s[end-1]);
    }
    // Align work item accesses for coalesced reads.
    // Go through data...
    for(i = start + localid; i < end; i += LQSORT_LOCAL_WORKGROUP_SIZE) {
      tmp = s[i];
      // counting elements that are smaller ...
      if (tmp < pivot)
        ltp++;
      // or larger compared to the pivot.
      if (tmp > pivot) 
        gtp++;
    }
    lt[localid] = ltp;
    gt[localid] = gtp;
    barrier(CLK_LOCAL_MEM_FENCE);

    // calculate cumulative sums
    uint n;
    for(i = 1; i < LQSORT_LOCAL_WORKGROUP_SIZE; i <<= 1) {
      n = 2*i - 1;
      if ((localid & n) == n) {
        lt[localid] += lt[localid-i];
        gt[localid] += gt[localid-i];
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }

    if ((localid & n) == n) {
      lt[LQSORT_LOCAL_WORKGROUP_SIZE] = ltsum = lt[localid];
      gt[LQSORT_LOCAL_WORKGROUP_SIZE] = gtsum = gt[localid];
      lt[localid] = 0;
      gt[localid] = 0;
    }

    for(i = LQSORT_LOCAL_WORKGROUP_SIZE/2; i >= 1; i >>= 1) {
      n = 2*i - 1;
      if ((localid & n) == n) {
        plus_prescan(&lt[localid - i], &lt[localid]);
        plus_prescan(&gt[localid - i], &gt[localid]);
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }

    // Allocate locations for work items
    uint lfrom = start + lt[localid];
    uint gfrom = end - gt[localid+1];

    // go thru data again writing elements to their correct position
    for (i = start + localid; i < end; i += LQSORT_LOCAL_WORKGROUP_SIZE) {
      tmp = s[i];
      // increment counts
      if (tmp < pivot) 
        sn[lfrom++] = tmp;

      if (tmp > pivot) 
        sn[gfrom++] = tmp;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Store the pivot value between the new sequences
    for (i = start + ltsum + localid;i < end - gtsum; i += LQSORT_LOCAL_WORKGROUP_SIZE) {
      d[i+d_offset] = pivot;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // if the sequence is shorter than SORT_THRESHOLD
    // sort it using an alternative sort and place result in d
    if (ltsum <= SORT_THRESHOLD) {
      sort_threshold_float(sn, d+d_offset, start, start + ltsum, temp, localid);
    } else {
      PUSH(start, start + ltsum);
    }

    if (gtsum <= SORT_THRESHOLD) {
      sort_threshold_float(sn, d+d_offset, end - gtsum, end, temp, localid);
    } else {
      PUSH(end - gtsum, end);
    }
  }
}

//============================================================================
// Instantiation for T = double
//============================================================================

// work record contains info about the part of array that is still longer than QUICKSORT_BLOCK_SIZE and 
// therefore cannot be processed by lqsort_kernel yet. It contins the start and the end indexes into 
// an array to be sorted, associated pivot and direction of the sort. 
typedef struct work_record_double {
	uint start;
	uint end;
	double pivot;
	uint direction;
} work_record_double;

// block record contains everything kernels needs to know about the block:
// start and end indexes into input array, pivot, direction of sorting and the parent record index
typedef struct block_record_double {
	uint start;
	uint end;
	double pivot;
	uint direction;
	uint parent;
} block_record_double;

/// bitonic_sort: sort 2*LOCAL_THREADCOUNT elements
void bitonic_sort_double( __local double* sh_data, const uint localid)
{
  for (uint ulevel = 1; ulevel < LQSORT_LOCAL_WORKGROUP_SIZE; ulevel <<= 1) {
    for (uint j = ulevel; j > 0; j >>= 1) {
      uint pos = 2*localid - (localid & (j - 1));

      uint direction = localid & ulevel;
      uint av = sh_data[pos], bv = sh_data[pos + j];
      const bool sortThem = av > bv;
      const uint greater = select_u(bv, av, sortThem);
      const uint lesser  = select_u(av, bv, sortThem);

      sh_data[pos]     = select_u(lesser, greater, direction);
      sh_data[pos + j] = select_u(greater, lesser, direction);
      barrier(CLK_LOCAL_MEM_FENCE);
    }
  }

  for (uint j = LQSORT_LOCAL_WORKGROUP_SIZE; j > 0; j >>= 1) {
    uint pos = 2*localid - (localid & (j - 1));

    uint av = sh_data[pos], bv = sh_data[pos + j];
    const bool sortThem = av > bv;
    sh_data[pos]      = select_u(av, bv, sortThem);
    sh_data[pos + j]  = select_u(bv, av, sortThem);

    barrier(CLK_LOCAL_MEM_FENCE);
  }
}

void sort_threshold_double( __local double* data_in, 
    __global double* data_out,
    uint start, 
    uint end,  
    __local double* temp, 
    uint localid) 
{
  uint tsum = end - start;
  if (tsum == SORT_THRESHOLD) {
    bitonic_sort_double(data_in+start, localid);
    for (uint i = localid; i < SORT_THRESHOLD; i += LQSORT_LOCAL_WORKGROUP_SIZE) {
      data_out[start + i] = data_in[start + i];
    }
  } else if (tsum > 1) {
    for (uint i = localid; i < SORT_THRESHOLD; i += LQSORT_LOCAL_WORKGROUP_SIZE) {
      if (i < tsum) {
        temp[i] = data_in[start + i];
      } else {
        temp[i] = (double)UINT_MAX;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    bitonic_sort_double(temp, localid);

    for (uint i = localid; i < tsum; i += LQSORT_LOCAL_WORKGROUP_SIZE) {
      data_out[start + i] = temp[i];
    }
  } else if (tsum == 1 && localid == 0) {
    data_out[start] = data_in[start];
  } 
}

//----------------------------------------------------------------------------
// Kernel implements gqsort_kernel
//----------------------------------------------------------------------------

__kernel void
gqsort_kernel_double( __global double* d,  __global double* dn,  __global block_record_double* blocks,  __global parent_record* parents,  __global work_record_double* result) 
{
  const uint blockid    = get_group_id(0);
  const uint localid    = get_local_id(0);
  __local uint lt[GQSORT_LOCAL_WORKGROUP_SIZE+1], gt[GQSORT_LOCAL_WORKGROUP_SIZE+1], ltsum, gtsum, lbeg, gbeg;
  uint i, lfrom, gfrom, lpivot, gpivot, tmp, ltp = 0, gtp = 0;

  // Get the sequence block assigned to this work group
  block_record_double block = blocks[blockid];
  uint start = block.start, end = block.end, direction = block.direction;
  double pivot = block.pivot; 

  __global parent_record* pparent = parents + block.parent; 
  __global uint* psstart, *psend, *poldstart, *poldend, *pblockcount;
  __global double *s, *sn;

  // GPU-Quicksort cannot sort in place, as the regular quicksort algorithm can.
  // It therefore needs two arrays to sort things out. We start sorting in the 
  // direction of d -> dn and then change direction after each run of gqsort_kernel.
  // Which direction we are sorting: d -> dn or dn -> d?
  if (direction == 1) {
    s = d;
    sn = dn;
  } else {
    s = dn;
    sn = d;
  }

  // Set thread __local counters to zero
  lt[localid] = gt[localid] = 0;
  barrier(CLK_LOCAL_MEM_FENCE);

  // Align thread accesses for coalesced reads.
  // Go through data...
  for(i = start + localid; i < end; i += GQSORT_LOCAL_WORKGROUP_SIZE) {
    tmp = s[i];
    // counting elements that are smaller ...
    if (tmp < pivot)
      ltp++;
    // or larger compared to the pivot.
    if (tmp > pivot) 
      gtp++;
  }
  lt[localid] = ltp;
  gt[localid] = gtp;
  barrier(CLK_LOCAL_MEM_FENCE);

  // calculate cumulative sums
  uint n;
  for(i = 1; i < GQSORT_LOCAL_WORKGROUP_SIZE; i <<= 1) {
    n = 2*i - 1;
    if ((localid & n) == n) {
      lt[localid] += lt[localid-i];
      gt[localid] += gt[localid-i];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  if ((localid & n) == n) {
    lt[GQSORT_LOCAL_WORKGROUP_SIZE] = ltsum = lt[localid];
    gt[GQSORT_LOCAL_WORKGROUP_SIZE] = gtsum = gt[localid];
    lt[localid] = 0;
    gt[localid] = 0;
  }

  for(i = GQSORT_LOCAL_WORKGROUP_SIZE/2; i >= 1; i >>= 1) {
    n = 2*i - 1;
    if ((localid & n) == n) {
      plus_prescan(&lt[localid - i], &lt[localid]);
      plus_prescan(&gt[localid - i], &gt[localid]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  // Allocate memory in the sequence this block is a part of
  if (localid == 0) {
    // get shared variables
    psstart = &pparent->sstart;
    psend = &pparent->send;
    poldstart = &pparent->oldstart;
    poldend = &pparent->oldend;
    pblockcount = &pparent->blockcount;
    // Atomic increment allocates memory to write to.
    lbeg = atomic_add(psstart, ltsum);
    // Atomic is necessary since multiple blocks access this
    gbeg = atomic_sub(psend, gtsum) - gtsum;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  // Allocate locations for work items
  lfrom = lbeg + lt[localid];
  gfrom = gbeg + gt[localid];

  // go thru data again writing elements to their correct position
  for(i = start + localid; i < end; i += GQSORT_LOCAL_WORKGROUP_SIZE) {
    tmp = s[i];
    // increment counts
    if (tmp < pivot) 
      sn[lfrom++] = tmp;

    if (tmp > pivot) 
      sn[gfrom++] = tmp;
  }
  barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);

  if (localid == 0) {
    //if (atomic_dec(pblockcount) == 0) {
    if (atomic_sub(pblockcount, 1) == 0) {
      uint sstart = *psstart;
      uint send = *psend;
      uint oldstart = *poldstart;
      uint oldend = *poldend;

      // Store the pivot value between the new sequences
      for(i = sstart; i < send; i ++) {
        d[i] = pivot;
      }

      lpivot = sn[oldstart];
      gpivot = sn[oldend-1];
      if (oldstart < sstart) {
        lpivot = median(lpivot,sn[(oldstart+sstart) >> 1], sn[sstart-1]);
      } 
      if (send < oldend) {
        gpivot = median(sn[send],sn[(oldend+send) >> 1], gpivot);
      }

      __global work_record_double* result1 = result + 2*blockid;
      __global work_record_double* result2 = result1 + 1;

      // change the direction of the sort.
      direction ^= 1;

      work_record_double r1 = {oldstart, sstart, lpivot, direction};
      *result1 = r1;

      work_record_double r2 = {send, oldend, gpivot, direction};
      *result2 = r2;
    }
  }
  }

//---------------------------------------------------------------------------------------
// Kernel implements the last stage of GPU-Quicksort, when all the subsequences are small
// enough to be processed in __local memory. It uses similar algorithm to gqsort_kernel to 
// move items around the pivot and then switches to bitonic sort for sequences in
// the range [1, SORT_THRESHOLD] 
//
// d - input array
// dn - scratch array of the same size as the input array
// seqs - array of records to be sorted in a __local memory, one sequence per work group.
//---------------------------------------------------------------------------------------

__kernel void 
lqsort_kernel_double(__global double* d, __global double* dn, __global work_record_double* seqs) 
{
  const uint blockid    = get_group_id(0);
  const uint localid    = get_local_id(0);

  // workstack: stores the start and end of the sequences, direction of sort
  // If the sequence is less that SORT_THRESHOLD, it gets sorted. 
  // It will only be pushed on the stack if it greater than the SORT_THRESHOLD. 
  // Note, that the sum of ltsum + gtsum is less than QUICKSORT_BLOCK_SIZE. 
  // The total sum of the length of records on the stack cannot exceed QUICKSORT_BLOCK_SIZE, 
  // but each individual record should be greater than SORT_THRESHOLD, so the maximum length 
  // of the stack is QUICKSORT_BLOCK_SIZE/SORT_THRESHOLD - in the case of BDW GT2 the length 
  // of the stack is 2 :)
  __local workstack_record workstack[QUICKSORT_BLOCK_SIZE/SORT_THRESHOLD]; 
  __local int workstack_pointer;

  __local double mys[QUICKSORT_BLOCK_SIZE], mysn[QUICKSORT_BLOCK_SIZE], temp[SORT_THRESHOLD];
  __local double *__local s, *__local sn;
  __local uint ltsum, gtsum;
  __local uint lt[LQSORT_LOCAL_WORKGROUP_SIZE+1], gt[LQSORT_LOCAL_WORKGROUP_SIZE+1];
  uint i, tmp, ltp, gtp;

  work_record_double block = seqs[blockid];
  const uint d_offset = block.start;
  uint start = 0; 
  uint end   = block.end - d_offset;

  uint direction = 1; // which direction to sort
  // initialize workstack and workstack_pointer: push the initial sequence on the stack
  if (localid == 0) {
    workstack_pointer = 0; // beginning of the stack
    workstack_record wr = { start, end, direction };
    workstack[0] = wr;
  }
  // copy block of data to be sorted by one workgroup into __local memory
  // note that indeces of __local data go from 0 to end-start-1
  if (block.direction == 1) {
    for (i = localid; i < end; i += LQSORT_LOCAL_WORKGROUP_SIZE) {
      mys[i] = d[i+d_offset];
    }
  } else {
    for (i = localid; i < end; i += LQSORT_LOCAL_WORKGROUP_SIZE) {
      mys[i] = dn[i+d_offset];
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  while (workstack_pointer >= 0) { 
    // pop up the stack
    workstack_record wr = workstack[workstack_pointer];
    start = wr.start;
    end = wr.end;
    direction = wr.direction;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (localid == 0) {
      --workstack_pointer;

      ltsum = gtsum = 0;  
    }
    if (direction == 1) {
      s = mys;
      sn = mysn;
    } else {
      s = mysn;
      sn = mys;
    }
    // Set thread __local counters to zero
    lt[localid] = gt[localid] = 0;
    ltp = gtp = 0;
    barrier(CLK_LOCAL_MEM_FENCE);

    // Pick a pivot
    uint pivot = s[start];
    if (start < end) {
      pivot = median(pivot, s[(start+end) >> 1], s[end-1]);
    }
    // Align work item accesses for coalesced reads.
    // Go through data...
    for(i = start + localid; i < end; i += LQSORT_LOCAL_WORKGROUP_SIZE) {
      tmp = s[i];
      // counting elements that are smaller ...
      if (tmp < pivot)
        ltp++;
      // or larger compared to the pivot.
      if (tmp > pivot) 
        gtp++;
    }
    lt[localid] = ltp;
    gt[localid] = gtp;
    barrier(CLK_LOCAL_MEM_FENCE);

    // calculate cumulative sums
    uint n;
    for(i = 1; i < LQSORT_LOCAL_WORKGROUP_SIZE; i <<= 1) {
      n = 2*i - 1;
      if ((localid & n) == n) {
        lt[localid] += lt[localid-i];
        gt[localid] += gt[localid-i];
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }

    if ((localid & n) == n) {
      lt[LQSORT_LOCAL_WORKGROUP_SIZE] = ltsum = lt[localid];
      gt[LQSORT_LOCAL_WORKGROUP_SIZE] = gtsum = gt[localid];
      lt[localid] = 0;
      gt[localid] = 0;
    }

    for(i = LQSORT_LOCAL_WORKGROUP_SIZE/2; i >= 1; i >>= 1) {
      n = 2*i - 1;
      if ((localid & n) == n) {
        plus_prescan(&lt[localid - i], &lt[localid]);
        plus_prescan(&gt[localid - i], &gt[localid]);
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }

    // Allocate locations for work items
    uint lfrom = start + lt[localid];
    uint gfrom = end - gt[localid+1];

    // go thru data again writing elements to their correct position
    for (i = start + localid; i < end; i += LQSORT_LOCAL_WORKGROUP_SIZE) {
      tmp = s[i];
      // increment counts
      if (tmp < pivot) 
        sn[lfrom++] = tmp;

      if (tmp > pivot) 
        sn[gfrom++] = tmp;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Store the pivot value between the new sequences
    for (i = start + ltsum + localid;i < end - gtsum; i += LQSORT_LOCAL_WORKGROUP_SIZE) {
      d[i+d_offset] = pivot;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // if the sequence is shorter than SORT_THRESHOLD
    // sort it using an alternative sort and place result in d
    if (ltsum <= SORT_THRESHOLD) {
      sort_threshold_double(sn, d+d_offset, start, start + ltsum, temp, localid);
    } else {
      PUSH(start, start + ltsum);
    }

    if (gtsum <= SORT_THRESHOLD) {
      sort_threshold_double(sn, d+d_offset, end - gtsum, end, temp, localid);
    } else {
      PUSH(end - gtsum, end);
    }
  }
}
