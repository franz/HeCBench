// OpenCL C port of asmooth-cuda/main.cu

// float atomicAdd emulated with a compare-and-swap loop on the int bits
// (OpenCL 1.2 has no float atomics)
void atomicAdd_f(volatile __global float *addr, float val)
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

__kernel void smoothingFilter(
    int Lx, int Ly,
    int Threshold, int MaxRad,
    __global const float*restrict Img,
    __global       int*restrict Box,
    __global     float*restrict Norm)
{
  int tid = get_local_id(0);
  int tjd = get_local_id(1);
  int i = get_group_id(0) * get_local_size(0) + tid;
  int j = get_group_id(1) * get_local_size(1) + tjd;
  int stid = tjd * get_local_size(0) + tid;
  int gtid = j * Lx + i;

  // part of shared memory may be unused
  __local float s_Img[1024];

  if ( i < Lx && j < Ly )
    s_Img[stid] = Img[gtid];

  barrier(CLK_LOCAL_MEM_FENCE);

  if ( i < Lx && j < Ly )
  {
    // Smoothing parameters
    float sum = 0.f;
    int q = 1;
    int s = q;
    int ksum = 0;

    // Continue until parameters are met
    while (sum < Threshold && q < MaxRad)
    {
      s = q;
      sum = 0.f;
      ksum = 0;

      // Normal adaptive smoothing
      for (int ii = -s; ii < s+1; ii++)
        for (int jj = -s; jj < s+1; jj++)
          if ( (i-s >= 0) && (i+s < Ly) && (j-s >= 0) && (j+s < Lx) )
          {
            ksum++;
            // Compute within bounds of block dimensions
            if( tid-s >= 0 && tid+s < (int)get_local_size(0) && tjd-s >= 0 && tjd+s < (int)get_local_size(1) )
              sum += s_Img[stid + ii*(int)get_local_size(0) + jj];
            // Compute block borders with global memory
            else
              sum += Img[gtid + ii*Lx + jj];
          }
      q++;
    }
    Box[gtid] = s;

    // Normalization for each box
    for (int ii = -s; ii < s+1; ii++)
      for (int jj = -s; jj < s+1; jj++)
        if (ksum != 0)
          atomicAdd_f(&Norm[gtid + ii*Lx + jj], native_divide(1.f, (float)ksum));
  }
}

__kernel void normalizeFilter(
    int Lx, int Ly,
    __global       float*restrict Img,
    __global const float*restrict Norm)
{
  int i = get_global_id(0);
  int j = get_global_id(1);
  if ( i < Lx && j < Ly ) {
    int gtid = j * Lx + i;
    const float norm = Norm[gtid];
    if (norm != 0) Img[gtid] = native_divide(Img[gtid], norm);
  }
}

__kernel void outFilter(
    int Lx, int Ly,
    __global const float*restrict Img,
    __global const   int*restrict Box,
    __global       float*restrict Out )
{
  int tid = get_local_id(0);
  int tjd = get_local_id(1);
  int i = get_group_id(0) * get_local_size(0) + tid;
  int j = get_group_id(1) * get_local_size(1) + tjd;
  int stid = tjd * get_local_size(0) + tid;
  int gtid = j * Lx + i;

  // part of shared memory may be unused
  __local float s_Img[1024];

  if ( i < Lx && j < Ly )
    s_Img[stid] = Img[gtid];

  barrier(CLK_LOCAL_MEM_FENCE);

  if ( i < Lx && j < Ly )
  {
    const int s = Box[gtid];
    float sum = 0.f;
    int ksum  = 0;

    for (int ii = -s; ii < s+1; ii++)
      for (int jj = -s; jj < s+1; jj++)
        if ( (i-s >= 0) && (i+s < Lx) && (j-s >= 0) && (j+s < Ly) )
        {
          ksum++;
          if( tid-s >= 0 && tid+s < (int)get_local_size(0) && tjd-s >= 0 && tjd+s < (int)get_local_size(1) )
            sum += s_Img[stid + ii*(int)get_local_size(1) + jj];
          else
            sum += Img[gtid + ii*Ly + jj];
        }
    if ( ksum != 0 ) Out[gtid] = native_divide(sum , (float)ksum);
  }
}
