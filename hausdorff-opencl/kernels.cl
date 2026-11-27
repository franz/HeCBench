// OpenCL C port of hausdorff-cuda/main.cu

static inline float hd (const float2 ap, const float2 bp)
{
  return (ap.x - bp.x) * (ap.x - bp.x)
       + (ap.y - bp.y) * (ap.y - bp.y);
}

// float atomic max emulated with a compare-and-swap loop on the int bits
// (OpenCL 1.2 has no float atomics)
static inline
void atomic_max_f(volatile __global float *address, float val)
{
  unsigned int ret = as_uint(*address);
  while(val > as_float(ret))
  {
    unsigned int old = ret;
    if((ret = atomic_cmpxchg((volatile __global unsigned int *)address, old, as_uint(val))) == old)
      break;
  }
}

__kernel
void computeDistance(__global const float2* restrict Apoints,
                     __global const float2* restrict Bpoints,
                     __global       float*  restrict distance,
                     const int numA, const int numB,
                     const int distance_offset) // replaces CUDA's pointer arithmetic (distance+1)
{
  int i = get_global_id(0);
  if (i >= numA) return;

  float d = FLT_MAX;
  float2 p = Apoints[i];
  for (int j = 0; j < numB; j++)
  {
    float t = hd(p, Bpoints[j]);
    d = min(t, d);
  }
  
  atomic_max_f(distance + distance_offset, d);
}
