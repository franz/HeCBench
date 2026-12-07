// OpenCL C port of entropy-cuda/main.cu

__kernel
void entropy(
        __global float *restrict d_entropy,
  __global const char *restrict d_val,
    int height, int width)
{
  const int x = get_local_id(0) + get_group_id(0) * get_local_size(0);
  const int y = get_local_id(1) + get_group_id(1) * get_local_size(1);

  // value of matrix element ranges from 0 inclusive to 16 exclusive
  char count[16];
  for (int i = 0; i < 16; i++) count[i] = 0;

  // total number of valid elements
  char total = 0;

  // 5x5 window
  for(int dy = -2; dy <= 2; dy++) {
    for(int dx = -2; dx <= 2; dx++) {
      int xx = x + dx;
      int yy = y + dy;
      if(xx >= 0 && yy >= 0 && yy < height && xx < width) {
        count[d_val[yy * width + xx]]++;
        total++;
      }
    }
  }

  float entropy = 0;
  if (total < 1) {
    total = 1;
  } else {
    for(int k = 0; k < 16; k++) {
      // empty bins contribute 0 (0 * log2(0) would be NaN)
      if (count[k] > 0) {
        float p = native_divide((float)count[k], (float)total);
        entropy -= p * log2(p);
      }
    }
  }

  if(y < height && x < width) d_entropy[y * width + x] = entropy;
}

// entropy_opt<16, 16>
#define bsize_x 16
#define bsize_y 16

__kernel void entropy_opt(
         __global float *restrict d_entropy,
   __global const char *restrict d_val,
  __global const float *restrict d_logTable,
  int m, int n)
{
  __local int sd_count[16][bsize_y*bsize_x];

  const int x = get_local_id(0) + get_group_id(0) * get_local_size(0);
  const int y = get_local_id(1) + get_group_id(1) * get_local_size(1);
  const int idx = get_local_id(1)*bsize_x + get_local_id(0);

  for(int i = 0; i < 16;i++) sd_count[i][idx] = 0;

  char total = 0;
  for(int dy = -2; dy <= 2; dy++) {
    for(int dx = -2; dx <= 2; dx++) {
      int xx = x + dx,
          yy = y + dy;

      if(xx >= 0 && yy >= 0 && yy < m && xx < n) {
        sd_count[d_val[yy*n+xx]][idx]++;
        total++;
      }
    }
  }

  float entropy = 0;
  for(int k = 0; k < 16; k++)
    entropy -= d_logTable[sd_count[k][idx]];

  entropy = entropy / total + log2((float)total);
  if(y < m && x < n) d_entropy[y*n+x] = entropy;
}
