/*
 * Copyright (c) 2018-2020, NVIDIA CORPORATION.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// OpenCL C port of stddev-cuda/main.cu. The CUDA templates are instantiated
// only as sampleKernel<float, int> and sopKernel<float, int, 256, 32>.

#define TPB 256
#define ColsPerBlk 32

// float atomicAdd emulated with a compare-and-swap loop (OpenCL 1.2 has no
// float atomics)
static void atomicAdd_local(volatile __local float *addr, float val)
{
  union { unsigned int u; float f; } old_v, new_v;
  unsigned int prev;
  old_v.f = *addr;
  do {
    new_v.f = old_v.f + val;
    prev = atomic_cmpxchg((volatile __local unsigned int *)addr,
                          old_v.u, new_v.u);
    if (prev == old_v.u) break;
    old_v.u = prev;
  } while (1);
}

static void atomicAdd_global(volatile __global float *addr, float val)
{
  union { unsigned int u; float f; } old_v, new_v;
  unsigned int prev;
  old_v.f = *addr;
  do {
    new_v.f = old_v.f + val;
    prev = atomic_cmpxchg((volatile __global unsigned int *)addr,
                          old_v.u, new_v.u);
    if (prev == old_v.u) break;
    old_v.u = prev;
  } while (1);
}

// final step for the deviation of a sample
__kernel void sampleKernel (__global float *std, int D, int N) {
  int i = get_local_size(0) * get_group_id(0) + get_local_id(0);
  if (i < D) std[i] = sqrt(std[i] / N);
}

// sum of products using atomics
__kernel void sopKernel(
        __global float *restrict std, 
  __global const float *restrict data, 
  int D, 
  int N) 
{
  const int RowsPerBlkPerIter = TPB / ColsPerBlk;
  int thisColId = get_local_id(0) % ColsPerBlk;
  int thisRowId = get_local_id(0) / ColsPerBlk;
  int colId = thisColId + ((int)get_group_id(1) * ColsPerBlk);
  int rowId = thisRowId + ((int)get_group_id(0) * RowsPerBlkPerIter);
  float thread_data = 0.f;
  const int stride = RowsPerBlkPerIter * get_num_groups(0);
  for (int i = rowId; i < N; i += stride) {
    float val = (colId < D) ? data[i * D + colId] : 0.f;
    thread_data += val * val;
  }
  __local float sstd[ColsPerBlk];
  if (get_local_id(0) < ColsPerBlk) sstd[get_local_id(0)] = 0.f;
  barrier(CLK_LOCAL_MEM_FENCE);

  atomicAdd_local(sstd + thisColId, thread_data);
  barrier(CLK_LOCAL_MEM_FENCE);

  if (get_local_id(0) < ColsPerBlk) atomicAdd_global(std + colId, sstd[thisColId]);
}
