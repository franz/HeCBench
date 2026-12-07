/*
 * Copyright (c) 2016 University of Cordoba and University of Illinois
 * All rights reserved.
 *
 * Developed by:    IMPACT Research Group
 *                  University of Cordoba and University of Illinois
 *                  http://impact.crhc.illinois.edu/
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * with the Software without restriction, including without limitation the
 * rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
 * sell copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 *      > Redistributions of source code must retain the above copyright notice,
 *        this list of conditions and the following disclaimers.
 *      > Redistributions in binary form must reproduce the above copyright
 *        notice, this list of conditions and the following disclaimers in the
 *        documentation and/or other materials provided with the distribution.
 *      > Neither the names of IMPACT Research Group, University of Cordoba,
 *        University of Illinois nor the names of its contributors may be used
 *        to endorse or promote products derived from this Software without
 *        specific prior written permission.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * CONTRIBUTORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS WITH
 * THE SOFTWARE.
 *
 */

// OpenCL C port of asta-cuda/main.cu
// T is float (see support/common.h; DOUBLE_PRECISION is not defined)
#define T float

// GPU kernel
__kernel void PTTWAC_soa_asta(const int A,
                              const int B,
                              const int b,
                              __global T *restrict input,
                              __global int *restrict finished,
                              __global int *restrict head)
{
  __local int lmem[2];

  const int tid = get_local_id(0);
  const int bdim = get_local_size(0);
  int       m   = A * B - 1;

  if(tid == 0) // Dynamic fetch
    lmem[1] = atomic_add(&head[0], 1);
  barrier(CLK_LOCAL_MEM_FENCE);
  // Each thread works on private copies of the shared values; thread 0
  // only overwrites lmem[] after a barrier guarantees that all threads have
  // read the previous value (otherwise threads could take different paths
  // around the barriers).
  int row = lmem[1];

  while(row < m) {
    int next_in_cycle = (row * A) - m * (row / B);
    if(next_in_cycle == row) {
      barrier(CLK_LOCAL_MEM_FENCE);
      if(tid == 0) // Dynamic fetch
        lmem[1] = atomic_add(&head[0], 1);
      barrier(CLK_LOCAL_MEM_FENCE);
      row = lmem[1];
      continue;
    }
    T   data1, data2, data3, data4;
    int i = tid;
    if(i < b)
      data1 = input[row * b + i];
    i += bdim;
    if(i < b)
      data2 = input[row * b + i];
    i += bdim;
    if(i < b)
      data3 = input[row * b + i];
    i += bdim;
    if(i < b)
      data4 = input[row * b + i];

    if(tid == 0) {
      //make sure the read is not cached
      lmem[0] = atomic_add(&finished[row], 0);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    int done = lmem[0];

    for(; done == 0; next_in_cycle = (next_in_cycle * A) - m * (next_in_cycle / B)) {
      T backup1, backup2, backup3, backup4;
      i = tid;
      if(i < b)
        backup1 = input[next_in_cycle * b + i];
      i += bdim;
      if(i < b)
        backup2 = input[next_in_cycle * b + i];
      i += bdim;
      if(i < b)
        backup3 = input[next_in_cycle * b + i];
      i += bdim;
      if(i < b)
        backup4 = input[next_in_cycle * b + i];

      barrier(CLK_LOCAL_MEM_FENCE);
      if(tid == 0) {
        lmem[0] = atomic_xchg(&finished[next_in_cycle], (int)1);
      }
      barrier(CLK_LOCAL_MEM_FENCE);
      done = lmem[0];

      if(!done) {
        i = tid;
        if(i < b)
          input[next_in_cycle * b + i] = data1;
        i += bdim;
        if(i < b)
          input[next_in_cycle * b + i] = data2;
        i += bdim;
        if(i < b)
          input[next_in_cycle * b + i] = data3;
        i += bdim;
        if(i < b)
          input[next_in_cycle * b + i] = data4;
      }
      i = tid;
      if(i < b)
        data1 = backup1;
      i += bdim;
      if(i < b)
        data2 = backup2;
      i += bdim;
      if(i < b)
        data3 = backup3;
      i += bdim;
      if(i < b)
        data4 = backup4;
    }

    barrier(CLK_LOCAL_MEM_FENCE);
    if(tid == 0) // Dynamic fetch
      lmem[1] = atomic_add(&head[0], 1);
    barrier(CLK_LOCAL_MEM_FENCE);
    row = lmem[1];
  }
}
