// OpenCL C port of gaussian-cuda/gaussianElim.cu

__kernel void
fan1 (__global const float*restrict a,
      __global       float*restrict m,
      const int size, const int t)
{
  int globalId = get_global_id(0);
  if (globalId < size-1-t) {
    m[size * (globalId + t + 1)+t] = 
      a[size * (globalId + t + 1) + t] / a[size * t + t];
  }
}

__kernel void
fan2 (__global       float*restrict a,
      __global       float*restrict b,
      __global const float*restrict m,
      const int size, const int t)
{
  int globalIdy = get_global_id(0);
  int globalIdx = get_global_id(1);
  if (globalIdx < size-1-t && globalIdy < size-t) {
    a[size*(globalIdx+1+t)+(globalIdy+t)] -= 
      m[size*(globalIdx+1+t)+t] * a[size*t+(globalIdy+t)];

    if(globalIdy == 0){
      b[globalIdx+1+t] -= 
        m[size*(globalIdx+1+t)+(globalIdy+t)] * b[t];
    }
  }
}
