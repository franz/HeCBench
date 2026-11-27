// OpenCL C port of softmax-cuda/main.cu (softMax kernel)

__kernel
void softMax (const int numSlice, const int sliceSize,
              __global const float* src, __global float* dest)
{
  unsigned i = get_global_id(0);
  if (i >= numSlice) return;
  float max_ = src[i * sliceSize];
  for (int j = 0; j < sliceSize; j++) {
    max_ = fmax(max_, src[i * sliceSize + j]);
  }
  float sum = 0;
  for (int j = 0; j < sliceSize; j++) {
    sum += exp(src[i * sliceSize + j] - max_);
  }
  for (int j = 0; j < sliceSize; j++) {
    dest[i * sliceSize + j] = exp(src[i * sliceSize + j] - max_) / sum;
  }
}
