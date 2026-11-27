// OpenCL C port of f16max-cuda/main.cu
/* Reference: https://x.momo86.net/en?p=113 */

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

// emulation of CUDA's __byte_perm(x, y, s) (default mode)
uint byte_perm(uint x, uint y, uint s)
{
  uint res = 0;
  for (int i = 0; i < 4; i++) {
    uint sel = (s >> (4 * i)) & 7u;
    uint b = (sel < 4) ? (x >> (8 * sel)) : (y >> (8 * (sel - 4)));
    res |= (b & 0xFFu) << (8 * i);
  }
  return res;
}

half2 half_max2(const half2 a, const half2 b) {
  const half2 sub = a - b; // __hsub2
  const uint sign = as_uint(sub) & 0x80008000u;
  const uint sw = 0x00003210 | (((sign >> 21) | (sign >> 13)) * 0x11);
  const uint res = byte_perm(as_uint(a), as_uint(b), sw);
  return as_half2(res);
}

half half_max(const half a, const half b) {
  const half sub = a - b; // __hsub
  const uint sign = (uint)(int)as_short(sub) & 0x8000u;
  const uint sw = 0x00000010 | ((sign >> 13) * 0x11);
  const ushort res = (ushort)byte_perm((uint)(int)as_short(a),
                                       (uint)(int)as_short(b), sw);
  return as_half(res);
}

// hmax<half2>
__kernel
void hmax_half2(__global const half2 *restrict const a,
                __global const half2 *restrict const b,
                __global half2 *restrict const r,
                const ulong size)
{
  for (size_t i = get_local_id(0) + get_local_size(0) * get_group_id(0);
              i < size; i += get_local_size(0) * get_num_groups(0))
    r[i] = half_max2(a[i], b[i]);
}

// hmax<half>
__kernel
void hmax_half(__global const half *restrict const a,
               __global const half *restrict const b,
               __global half *restrict const r,
               const ulong size)
{
  for (size_t i = get_local_id(0) + get_local_size(0) * get_group_id(0);
              i < size; i += get_local_size(0) * get_num_groups(0))
    r[i] = half_max(a[i], b[i]);
}
