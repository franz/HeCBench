// OpenCL C port of the kernels in mrc-cuda/main.cu

__kernel
void MRCGradient (
    const int N, __global const int* Y, __global const float* X1,
    __global const float* X2, __global const float* dOutput,
    const float margin, __global float* restrict dX1, __global float* restrict dX2)
{
  int i = get_global_id(0);
  if (i < N) {
    float dist = -Y[i] * (X1[i] - X2[i]) + margin;
    if (dist < 0.f) {
      dX1[i] = dX2[i] = 0.f;
    } else {
      dX1[i] = -Y[i] * dOutput[i];
      dX2[i] = Y[i] * dOutput[i];
    }
  }
}

__kernel
void MRCGradient2(
    const int N, __global const int* Y, __global const float* X1,
    __global const float* X2, __global const float* dOutput,
    const float margin, __global float* restrict dX1, __global float* restrict dX2)
{
  int i = get_global_id(0);
  if (i < N) {
    float y = Y[i];
    float o = dOutput[i];
    float dist = -y * (X1[i] - X2[i]) + margin;
    dX1[i] = dist < 0.f ? 0.f : -y * o;
    dX2[i] = dist < 0.f ? 0.f : y * o;
  }
}
