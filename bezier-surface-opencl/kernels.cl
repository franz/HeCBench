// OpenCL C port of bezier-surface-cuda/main.cu (BezierGPU)
//
// Precision is selected with -DDOUBLE_PRECISION=1, as in the CUDA version.
// The host adds it to the clBuildProgram options for OpenCL C; the Makefile
// builds kernels_f32.spv / kernels_f64.spv for SPIR-V.

#if DOUBLE_PRECISION
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#define FLOAT double
#else
#define FLOAT float
#endif

typedef struct {
  FLOAT x;
  FLOAT y;
  FLOAT z;
} XYZ;

// BezierBlend (http://paulbourke.net/geometry/bezier/)
FLOAT BezierBlend(int k, FLOAT mu, int n) {
  int nn, kn, nkn;
  FLOAT   blend = 1;
  nn        = n;
  kn        = k;
  nkn       = n - k;
  while(nn >= 1) {
    blend *= nn;
    nn--;
    if(kn > 1) {
      blend /= (FLOAT)kn;
      kn--;
    }
    if(nkn > 1) {
      blend /= (FLOAT)nkn;
      nkn--;
    }
  }
  if(k > 0)
    blend *= pow(mu, (FLOAT)k);
  if(n - k > 0)
    blend *= pow(1 - mu, (FLOAT)(n - k));
  return (blend);
}

__kernel
void BezierGPU(__global const XYZ *inp, __global XYZ *outp, const int NI, const int NJ, const int RESOLUTIONI, const int RESOLUTIONJ) {
  int i, j, ki, kj;
  FLOAT   mui, muj, bi, bj;

  i = get_local_size(0) * get_group_id(0) + get_local_id(0);
  if (i >= RESOLUTIONI) return;

  mui = i / (FLOAT)(RESOLUTIONI - 1);
  for(j = 0; j < RESOLUTIONJ; j++) {
    muj     = j / (FLOAT)(RESOLUTIONJ - 1);
    XYZ out = {0, 0, 0};
    //#pragma unroll
    for(ki = 0; ki <= NI; ki++) {
      bi = BezierBlend(ki, mui, NI);
      //#pragma unroll
      for(kj = 0; kj <= NJ; kj++) {
        bj = BezierBlend(kj, muj, NJ);
        out.x += (inp[ki * (NJ + 1) + kj].x * bi * bj);
        out.y += (inp[ki * (NJ + 1) + kj].y * bi * bj);
        out.z += (inp[ki * (NJ + 1) + kj].z * bi * bj);
      }
    }
    outp[i * RESOLUTIONJ + j] = out;
  }

}
