// OpenCL C port of tensorT-cuda/main.cu (tensor_transpose)

#pragma OPENCL EXTENSION cl_khr_fp64 : enable

#define TILE_SIZE 5900

__kernel void tensor_transpose(
    const int dim_input, 
    const int dim_output, 
    const int nblocks, 
    const int tile_size,
    __global const int *shape_input, 
    __global const int *shape_output, 
    __global const float *shape_input_r, 
    __global const float *shape_output_r, 
    __global const int *stride_input,
    __global const int *stride_output_local, 
    __global const int *stride_output_global,
    __global const double *input, 
    __global double *output) 
{
  __local double tile[TILE_SIZE];

  for (int block_idx = get_group_id(0); block_idx < nblocks; block_idx += get_num_groups(0)) {
    int it = block_idx, im = 0, offset1 = 0;
    for (int i = 0; i < dim_input; i++) {
      im = it * shape_input_r[i];  // replace division with multiplication
      offset1 += stride_input[i] * (it - im * shape_input[i]);
      it = im;
    }

    for (int i = get_local_id(0); i < tile_size; i += get_local_size(0)) {
      tile[i] = input[i + block_idx * tile_size];
    }

    barrier(CLK_LOCAL_MEM_FENCE);

    for (int i = get_local_id(0); i < tile_size; i += get_local_size(0)) {
      it = i;
      int offset2 = 0, local_offset = 0;
      for (int j = 0; j < dim_output; j++) {
        im = it * shape_output_r[j];  // replace division with multiplication
        int tmp = it - im * shape_output[j];
        offset2 += stride_output_global[j] * tmp;
        local_offset += stride_output_local[j] * tmp;
        it = im;
      }
      output[offset1 + offset2] = tile[local_offset];
    }

    barrier(CLK_LOCAL_MEM_FENCE);
  }
}
