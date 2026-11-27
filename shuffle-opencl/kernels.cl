// OpenCL C port of the shuffle-cuda kernels.
//
// This test needs features beyond the OpenCL C 1.2 baseline:
//   cl_khr_subgroups                 sub-groups
//   cl_khr_subgroup_shuffle          sub_group_shuffle / sub_group_shuffle_xor
//   cl_intel_required_subgroup_size  intel_reqd_sub_group_size(N), used to
//                                    force sub-group sizes 8, 16 and 32
//
// CUDA semantics: the CUDA kernels call __shfl_sync / __shfl_xor_sync on the
// full warp (mask 0xffffffff, default width 32).
// - bcast_shfl_sgN: lane 0 of the warp broadcasts "arg"; every lane that is a
//   multiple of N also holds "arg", so broadcasting lane 0 of a sub-group of
//   size N gives the same result.
// - bcast_shfl_xor_sgN: the xor masks are < N, so data never crosses an
//   N-aligned segment of the warp; a sub-group of size N computes the same.
// - transpose_shfl: launched with block sizes 8, 16 and 32, so the (partial)
//   warp is exactly the block, and the source lane blockDim.x - tid - 1 is a
//   sub-group local id when the sub-group size equals the block size. OpenCL
//   needs the sub-group size fixed per kernel, so there is one kernel per
//   block size sharing a helper body.

#pragma OPENCL EXTENSION cl_khr_subgroups : enable

//==================================================================================
// Broadcast
//==================================================================================
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void bcast_shfl_sg8(const int arg, __global int *out) {
  int value = ((get_local_id(0) & 0x7) == 0) ? arg : 0;
  // Synchronize all threads in sub-group, and get "value" from lane 0
  int out_v = sub_group_shuffle( value, 0);
  size_t oi = get_local_size(0) * get_group_id(0) + get_local_id(0);
  out[oi] = out_v;
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void bcast_shfl_xor_sg8(__global int *out) {
  int value = (get_local_id(0) & 0x7);
  for (int mask = 1; mask < 0x7; mask *= 2)
    value += sub_group_shuffle_xor(value, mask);
  size_t oi = get_local_size(0) * get_group_id(0) + get_local_id(0);
  out[oi] = value;
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void bcast_shfl_sg16(const int arg, __global int *out) {
  int value = ((get_local_id(0) & 0xf) == 0) ? arg : 0;
  // Synchronize all threads in sub-group, and get "value" from lane 0
  int out_v = sub_group_shuffle( value, 0);
  size_t oi = get_local_size(0) * get_group_id(0) + get_local_id(0);
  out[oi] = out_v;
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void bcast_shfl_xor_sg16(__global int *out) {
  int value = (get_local_id(0) & 0xf);
  for (int mask = 1; mask < 0xf; mask *= 2)
    value += sub_group_shuffle_xor(value, mask);
  size_t oi = get_local_size(0) * get_group_id(0) + get_local_id(0);
  out[oi] = value;
}

__attribute__((intel_reqd_sub_group_size(32)))
__kernel void bcast_shfl_sg32(const int arg, __global int *out) {
  int value = ((get_local_id(0) & 0x1f) == 0) ? arg : 0;
  // Synchronize all threads in sub-group, and get "value" from lane 0
  int out_v = sub_group_shuffle( value, 0);
  size_t oi = get_local_size(0) * get_group_id(0) + get_local_id(0);
  out[oi] = out_v;
}

__attribute__((intel_reqd_sub_group_size(32)))
__kernel void bcast_shfl_xor_sg32(__global int *out) {
  int value = (get_local_id(0) & 0x1f);
  for (int mask = 1; mask < 0x1f; mask *= 2)
    value += sub_group_shuffle_xor(value, mask);
  size_t oi = get_local_size(0) * get_group_id(0) + get_local_id(0);
  out[oi] = value;
}

//==================================================================================
// Matrix transpose
//==================================================================================
static void transpose_shfl(__global float* out, __global const float* in) {
  unsigned b_start = get_local_size(0) * get_group_id(0);
  unsigned b_offs = b_start + get_local_id(0);
  unsigned s_offs = get_local_size(0) - get_local_id(0) - 1;
  float val = in[b_offs];
  out[b_offs] = sub_group_shuffle(val, s_offs);
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void transpose_shfl_sg8(__global float* out, __global const float* in) {
  transpose_shfl(out, in);
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void transpose_shfl_sg16(__global float* out, __global const float* in) {
  transpose_shfl(out, in);
}

__attribute__((intel_reqd_sub_group_size(32)))
__kernel void transpose_shfl_sg32(__global float* out, __global const float* in) {
  transpose_shfl(out, in);
}
