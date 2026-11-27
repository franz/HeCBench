// OpenCL C port of bilateral-cuda/main.cu
// The template bilateralFilter<R> is instantiated by hand for R = 3, 6, 9
// (kernels bilateralFilter_3, bilateralFilter_6, bilateralFilter_9).

void bilateralFilter(
    __global const float *restrict in,
    __global float *restrict out,
    int w, 
    int h, 
    float a_square,
    float variance_I,
    float variance_spatial,
    const int R)
{
  const int idx = get_group_id(0)*get_local_size(0) + get_local_id(0);
  const int idy = get_group_id(1)*get_local_size(1) + get_local_id(1);

  if(idx >= w || idy >= h) return;

  int id = idy*w + idx;
  float I = in[id];
  float res = 0;
  float normalization = 0;

  // window centered at the coordinate (idx, idy)
  for(int i = -R; i <= R; i++) {
    for(int j = -R; j <= R; j++) {

      int idk = idx+i;
      int idl = idy+j;

      // mirror edges
      if( idk < 0) idk = -idk;
      if( idl < 0) idl = -idl;
      if( idk > w - 1) idk = w - 1 - i;
      if( idl > h - 1) idl = h - 1 - j;

      int id_w = idl*w + idk;
      float I_w = in[id_w];

      // range kernel for smoothing differences in intensities
      float range = -(I-I_w) * (I-I_w) / (2.f * variance_I);

      // spatial (or domain) kernel for smoothing differences in coordinates
      float spatial = -((idk-idx)*(idk-idx) + (idl-idy)*(idl-idy)) /
                      (2.f * variance_spatial);

      // the weight is assigned using the spatial closeness (using the spatial kernel) 
      // and the intensity difference (using the range kernel)
      float weight = a_square * exp(spatial + range);

      normalization += weight;
      res += (I_w * weight);
    }
  }
  out[id] = res/normalization;
}

#define BILATERAL_FILTER(R)                                         \
__kernel void bilateralFilter_##R(                                  \
    __global const float *restrict in,                              \
    __global float *restrict out,                                   \
    int w,                                                          \
    int h,                                                          \
    float a_square,                                                 \
    float variance_I,                                               \
    float variance_spatial)                                         \
{                                                                   \
  bilateralFilter(in, out, w, h, a_square, variance_I,              \
                  variance_spatial, R);                             \
}

BILATERAL_FILTER(3)
BILATERAL_FILTER(6)
BILATERAL_FILTER(9)
