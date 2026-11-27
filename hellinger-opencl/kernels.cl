// OpenCL C port of hellinger-cuda/main.cu
//
// As in the CUDA version, the precision is selected at compile time:
// FP is float by default, double with -DDOUBLE_PRECISION.
// The host adds -DDOUBLE_PRECISION to the clBuildProgram options for OpenCL C
// when it is itself built with it; the Makefile builds kernels_f32.spv and
// kernels_f64.spv for SPIR-V and the host loads the matching one.

#ifdef DOUBLE_PRECISION
  #pragma OPENCL EXTENSION cl_khr_fp64 : enable
  #define FP double
#else
  #define FP float
#endif

#define SQRT sqrt

__kernel
void hellinger(
  __global const FP *restrict a,
  __global const FP *restrict b,
  __global       FP *restrict c,
  const int m, const int n, const int k)
{
    int col = get_global_id(0);
    int row = get_global_id(1);
    if( col < k && row < m)
    {
        FP sum = 0;
        for(int i = 0; i < n; i++)
        {
            sum += SQRT(a[row * n + i] * b[i * k + col]);
        }
        const FP value = (FP)1.0 - sum;
        const FP gate = (!signbit(value));
        c[row * k + col] = SQRT(gate * value);
    }
}
