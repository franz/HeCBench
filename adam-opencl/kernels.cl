// OpenCL C port of adam-cuda/main.cu (adam<float, float>)

// adamMode_t (see ../adam-cuda/reference.h)
#define ADAM_MODE_0 0 // eps under square root
#define ADAM_MODE_1 1 // eps outside square root

__kernel
void adam (
        __global float* restrict p,
        __global float* restrict m,
        __global float* restrict v,
  __global const float* restrict g,
  const float b1,
  const float b2,
  const float eps,
  const float grad_scale,
  const float step_size,
  const int time_step,
  const ulong vector_size,
  const int mode,
  const float decay)
{
  const size_t i = get_global_id(0);
  const size_t totThreads = get_global_size(0);

  for (size_t j = i; j < vector_size; j += totThreads) {
    for (int t = 0; t < time_step; t++) {
      float scaled_grad = g[j]/grad_scale;
      m[j] = b1*m[j] + (1.f-b1)*scaled_grad;
      v[j] = b2*v[j] + (1.f-b2)*scaled_grad*scaled_grad;
      float m_corrected = m[j] / (1.f-pow(b1, (float)t));
      float v_corrected = v[j] / (1.f-pow(b2, (float)t));
      float denom;
      if (mode == ADAM_MODE_0)
        denom = sqrt(v_corrected + eps);
      else // Mode 1
        denom = sqrt(v_corrected) + eps;
      float update = (m_corrected/denom) + (decay*p[j]);
      p[j] -= (step_size*update);
    }
  }
}
