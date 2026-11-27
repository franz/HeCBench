// OpenCL C port of keogh-cuda/main.cu

// calculate LB_Keogh
__kernel
void lb_keogh(__global const float *restrict subject,
              __global const float *restrict avgs,
              __global const float *restrict stds, 
              __global       float *restrict lb_keogh,
              __global const float *restrict lower_bound,
              __global const float *restrict upper_bound,
              __local float *restrict cache, // shared memory
              const int M,
              const int N) 
{
  int lid = get_local_id(0);
  int blockSize = get_local_size(0) * get_group_id(0);
  int idx = blockSize + lid;

  for (int k = lid; k < (int)get_local_size(0) + M; k += get_local_size(0))
    if (blockSize + k < N) cache[k] = subject[blockSize + k];

  barrier(CLK_LOCAL_MEM_FENCE);

  if (idx < N-M+1) {

    // obtain statistics
    float residues = 0;
    float avg = avgs[idx];
    float std = stds[idx];

    for (int i = 0; i < M; ++i) {
      // differences to envelopes
      float value = (cache[lid+i] - avg) / std;
      float lower = value - lower_bound[i];
      float upper = value - upper_bound[i];

      // Euclidean or Manhattan distance?
      residues += upper*upper*(upper > 0) + lower*lower*(lower < 0);
    }

    lb_keogh[idx] = residues;
  }
}
