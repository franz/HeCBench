// OpenCL C port of swish-cuda/main.cu (SwishKernel<float>, SwishGradientKernel<float>)
// __ldg (read-only cached load) -> plain global load

#define KERNEL_LOOP(index, range) \
   for (int index = get_global_id(0);  \
            index < (range); index += get_global_size(0))

__kernel
void SwishKernel(const int N, __global const float* X, __global float* Y)
{
  KERNEL_LOOP(i, N) {
    Y[i] = X[i] / (1.f + exp(-X[i]));
  }
}

__kernel
void SwishGradientKernel(
    const int N,
    __global const float* X,
    __global const float* Y,
    __global const float* dY,
    __global       float* dX)
{
  KERNEL_LOOP(i, N) {
    dX[i] = dY[i] *
            (Y[i] + (1.f - Y[i]) / (1.f + exp(-X[i])));
  }
}
