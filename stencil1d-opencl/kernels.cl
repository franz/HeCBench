// OpenCL C port of stencil1d-cuda/stencil_1d.cu (stencil_1d kernel)

#define RADIUS 7
#define BLOCK_SIZE 256

__kernel
void stencil_1d(__global const int *restrict in, __global int *restrict out)
{
  __local int temp[BLOCK_SIZE + 2 * RADIUS];
  int gindex = get_local_id(0) + get_group_id(0) * get_local_size(0);
  int lindex = get_local_id(0) + RADIUS;

  // Read input elements into shared memory
  temp[lindex] = in[gindex];

  // At both end of a block, the sliding window moves beyond the block boundary.
  if (get_local_id(0) < RADIUS) {
    temp[lindex - RADIUS] = (gindex < RADIUS) ? 0 : in[gindex - RADIUS];
    temp[lindex + BLOCK_SIZE] = in[gindex + BLOCK_SIZE];
  }

  // Synchronize (ensure all the threads will be completed before continue)
  barrier(CLK_LOCAL_MEM_FENCE);

  // Apply the 1D stencil
  int result = 0;
  for (int offset = -RADIUS ; offset <= RADIUS ; offset++)
    result += temp[lindex + offset];

  // Store the result
  out[gindex] = result; 
}
