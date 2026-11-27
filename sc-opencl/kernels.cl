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

// OpenCL C port of sc-cuda/device_sc.cu (default build, i.e. static
// partitioning without DYNAMIC_PARTITION: the device works on its own copy
// of the data and flags and synchronizes only with other work-groups).

// support/common.h
#define T int
#define REGS 32

// support/partitioner.h (device part, static partitioning)
typedef struct Partitioner {
    int n_tasks;
    int cut;
    int current;
} Partitioner;

static Partitioner partitioner_create(int n_tasks, float alpha) {
    Partitioner p;
    p.n_tasks = n_tasks;
    if(alpha >= 0.0f && alpha <= 1.0f) {
        p.cut = p.n_tasks * alpha;
    }
    return p;
}

static int gpu_first(Partitioner *p) {
    p->current = p->cut + get_group_id(0);
    return p->current;
}

static bool gpu_more(const Partitioner *p) {
    return (p->current < p->n_tasks);
}

static int gpu_next(Partitioner *p) {
    p->current = p->current + get_num_groups(0);
    return p->current;
}

// Device auxiliary functions
static void reduce(__local int *l_count, int local_cnt, __local int *l_data) {
  const int tid       = get_local_id(0);
  const int localSize = get_local_size(0);
  // load shared mem
  l_data[tid] = local_cnt;
  barrier(CLK_LOCAL_MEM_FENCE);
  // do reduction in shared mem
  for(int s = localSize >> 1; s > 0; s >>= 1) {
    if(tid < s) {
      l_data[tid] += l_data[tid + s];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  // write result for this block to global mem
  if(tid == 0)
    *l_count = l_data[0];
}

static int block_binary_prefix_sums(__local int *l_count, int x, __local int *l_data) {
  const int lid = get_local_id(0);
  l_data[lid] = x;
  const int length     = get_local_size(0);
  // Build up tree
  int offset = 1;
  for(int l = length >> 1; l > 0; l >>= 1) {
    barrier(CLK_LOCAL_MEM_FENCE);
    if(lid < l) {
      int ai = offset * (2 * lid + 1) - 1;
      int bi = offset * (2 * lid + 2) - 1;
      l_data[bi] += l_data[ai];
    }
    offset <<= 1;
  }
  if(offset < length) {
    offset <<= 1;
  }
  // Build down tree
  int maxThread = offset >> 1;
  for(int d = 0; d < maxThread; d <<= 1) {
    d += 1;
    offset >>= 1;
    barrier(CLK_LOCAL_MEM_FENCE);
    if(lid < d) {
      int ai = offset * (lid + 1) - 1;
      int bi = ai + (offset >> 1);
      l_data[bi] += l_data[ai];
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  int output = l_data[lid] + *l_count - x;
  barrier(CLK_LOCAL_MEM_FENCE);
  if(lid == get_local_size(0) - 1)
    *l_count += l_data[lid];

  return output;
}

// output and input alias (in-place compaction), so no restrict qualifiers
__kernel
void StreamCompaction (int size, T value, int n_tasks, float alpha,
                       __global T *output,
                       __global const T *input,
                       __global int *flags,
                       __local int *l_mem) {

  __local int* l_data = l_mem;
  __local int* l_count = &l_data[get_local_size(0)];

  Partitioner p = partitioner_create(n_tasks, alpha);

  for(int my_s = gpu_first(&p); gpu_more(&p); my_s = gpu_next(&p)) {

    if(get_local_id(0) == 0) {
      l_count[0] = 0;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    int local_cnt = 0;
    // Declare on-chip memory
    T reg[REGS];
    int pos = (my_s - p.cut) * REGS * get_local_size(0) + get_local_id(0);
    // Load in on-chip memory
#pragma unroll
    for(int j = 0; j < REGS; j++) {
      if(pos < size) {
        reg[j] = input[pos];
        if(reg[j] != value)
          local_cnt++;
      } else
        reg[j] = value;
      pos += get_local_size(0);
    }
    reduce(&l_count[0], local_cnt, &l_data[0]);

    // Set global synch
    if(get_local_id(0) == 0) {
      int p_count;
      while((p_count = atomic_add(&flags[my_s], 0)) == 0) {
      }
      atomic_add(&flags[my_s + 1], p_count + l_count[0]);
      l_count[0] = p_count - 1;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Store to global memory
#pragma unroll
    for(int j = 0; j < REGS; j++) {
      pos = block_binary_prefix_sums(&l_count[0], (int)((reg[j] != value) ? 1 : 0), &l_data[0]);
      if(reg[j] != value) {
        output[pos] = reg[j];
      }
    }
  }
}
