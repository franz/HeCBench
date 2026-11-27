// OpenCL C port of the kernel in overlap-cuda/main.cu

__kernel
void incKernel(__global int *g_out, __global const int *g_in, int N, int inner_reps) {
  int idx = get_group_id(0) * get_local_size(0) + get_local_id(0);

  if (idx < N) {
    for (int i = 0; i < inner_reps; ++i) {
      g_out[idx] = (i == 0 ? g_in[idx] : g_out[idx]) + 1;
    }
  }
}
