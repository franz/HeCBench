// OpenCL C port of tsa-cuda/kernels.h
//
// The CUDA template
//   kernel<T, STEPS, BLOCK_X, BLOCK_Y, MARGIN_X, MARGIN_Y, STRIDE_Y>
// is instantiated in main.cu with STEPS = 1, BLOCK_X = 16, MARGIN_X = 3,
// MARGIN_Y = 4, STRIDE_Y = 16 and
//   T = float,  BLOCK_Y = 96  -> tsa_kernel_float
//   T = double, BLOCK_Y = 32  -> tsa_kernel_double
// The instantiations are generated below by the DEFINE_TSA macro.
// ("kernel" is a reserved word in OpenCL C, hence the different names.)

#pragma OPENCL EXTENSION cl_khr_fp64 : enable

#define STEPS    1
#define BLOCK_X  16
#define MARGIN_X 3
#define MARGIN_Y 4
#define STRIDE_Y 16

// trotter_vert_pair / trotter_horz_pair template parameters:
//   BLOCK_WIDTH = BLOCK_X, BLOCK_HEIGHT = BLOCK_Y (macro argument),
//   MARGIN_X/MARGIN_Y (unused), BACKWARDS (passed as a compile-time constant
//   argument; the helpers are inlined).
#define DEFINE_TSA(T, SFX, BLOCK_Y)                                            \
                                                                               \
static void trotter_vert_pair_##SFX(                                           \
    T a, T b,                                                                  \
    int width, int height,                                                     \
    T *cell_r, T *cell_i,                                                      \
    int kx, int ky, int py,                                                    \
    __local T rl[BLOCK_Y][BLOCK_X],                                            \
    __local T im[BLOCK_Y][BLOCK_X],                                            \
    const int BACKWARDS)                                                       \
{                                                                              \
  T peer_r;                                                                    \
  T peer_i;                                                                    \
                                                                               \
  const int ky_peer = ky + 1 - 2 * BACKWARDS;                                  \
  if (py >= BACKWARDS && py < height - 1 + BACKWARDS && ky >= BACKWARDS && ky < BLOCK_Y - 1 + BACKWARDS) { \
    peer_r = rl[ky_peer][kx];                                                  \
    peer_i = im[ky_peer][kx];                                                  \
    rl[ky_peer][kx] = a * peer_r - b * *cell_i;                                \
    im[ky_peer][kx] = a * peer_i + b * *cell_r;                                \
    *cell_r = a * *cell_r - b * peer_i;                                        \
    *cell_i = a * *cell_i + b * peer_r;                                        \
  }                                                                            \
}                                                                              \
                                                                               \
static void trotter_horz_pair_##SFX(                                           \
    T a, T b,                                                                  \
    int width, int height,                                                     \
    T *cell_r, T *cell_i,                                                      \
    int kx, int ky, int px,                                                    \
    __local T rl[BLOCK_Y][BLOCK_X],                                            \
    __local T im[BLOCK_Y][BLOCK_X],                                            \
    const int BACKWARDS)                                                       \
{                                                                              \
  T peer_r;                                                                    \
  T peer_i;                                                                    \
                                                                               \
  const int kx_peer = kx + 1 - 2 * BACKWARDS;                                  \
  if (px >= BACKWARDS && px < width - 1 + BACKWARDS && kx >= BACKWARDS && kx < BLOCK_X - 1 + BACKWARDS) { \
    peer_r = rl[ky][kx_peer];                                                  \
    peer_i = im[ky][kx_peer];                                                  \
    rl[ky][kx_peer] = a * peer_r - b * *cell_i;                                \
    im[ky][kx_peer] = a * peer_i + b * *cell_r;                                \
    *cell_r = a * *cell_r - b * peer_i;                                        \
    *cell_i = a * *cell_i + b * peer_r;                                        \
  }                                                                            \
}                                                                              \
                                                                               \
__kernel void tsa_kernel_##SFX(                                                \
    T a, T b, int width, int height,                                           \
    __global const T * restrict p_real,                                        \
    __global const T * restrict p_imag,                                        \
    __global       T * restrict p2_real,                                       \
    __global       T * restrict p2_imag)                                       \
{                                                                              \
  __local T rl[BLOCK_Y][BLOCK_X];                                              \
  __local T im[BLOCK_Y][BLOCK_X];                                              \
                                                                               \
  const int tx = get_local_id(0);                                              \
  const int ty = get_local_id(1);                                              \
                                                                               \
  int px = get_group_id(0) * (BLOCK_X - 2 * STEPS * MARGIN_X) + tx - STEPS * MARGIN_X; \
  int py = get_group_id(1) * (BLOCK_Y - 2 * STEPS * MARGIN_Y) + ty - STEPS * MARGIN_Y; \
                                                                               \
  /* Read block from global into shared memory */                              \
  if (px >= 0 && px < width) {                                                 \
    _Pragma("unroll")                                                          \
    for (int i = 0, pidx = py * width + px; i < BLOCK_Y / STRIDE_Y; ++i, pidx += STRIDE_Y * width) { \
      if (py + i * STRIDE_Y >= 0 && py + i * STRIDE_Y < height) {              \
        rl[ty + i * STRIDE_Y][tx] = p_real[pidx];                              \
        im[ty + i * STRIDE_Y][tx] = p_imag[pidx];                              \
      }                                                                        \
    }                                                                          \
  }                                                                            \
                                                                               \
  barrier(CLK_LOCAL_MEM_FENCE);                                                \
                                                                               \
  /* Place threads along the black cells of a checkerboard pattern */          \
  int sx = tx;                                                                 \
  int sy;                                                                      \
  if ((STEPS * MARGIN_X) % 2 == (STEPS * MARGIN_Y) % 2) {                      \
    sy = 2 * ty + tx % 2;                                                      \
  } else {                                                                     \
    sy = 2 * ty + 1 - tx % 2;                                                  \
  }                                                                            \
                                                                               \
  /* global y coordinate of the thread on the checkerboard (px remains the same) \
     used for range checks */                                                  \
  int checkerboard_py = get_group_id(1) * (BLOCK_Y - 2 * STEPS * MARGIN_Y) + sy - STEPS * MARGIN_Y; \
                                                                               \
  /* keep the fixed black cells on registers, reds are updated in shared memory */ \
  T cell_r[BLOCK_Y / (STRIDE_Y * 2)];                                          \
  T cell_i[BLOCK_Y / (STRIDE_Y * 2)];                                          \
                                                                               \
  /* read black cells to registers */                                          \
  _Pragma("unroll")                                                            \
  for (int part = 0; part < BLOCK_Y / (STRIDE_Y * 2); ++part) {                \
    cell_r[part] = rl[sy + part * 2 * STRIDE_Y][sx];                           \
    cell_i[part] = im[sy + part * 2 * STRIDE_Y][sx];                           \
  }                                                                            \
                                                                               \
  /* update cells STEPS full steps */                                          \
  _Pragma("unroll")                                                            \
  for (int i = 0; i < STEPS; i++) {                                            \
    /* 12344321 */                                                             \
    _Pragma("unroll")                                                          \
    for (int part = 0; part < BLOCK_Y / (STRIDE_Y * 2); ++part) {              \
      trotter_vert_pair_##SFX(                                                 \
          a, b, width, height, &cell_r[part], &cell_i[part],                   \
          sx, sy + part * 2 * STRIDE_Y, checkerboard_py + part * 2 * STRIDE_Y, rl, im, 0); \
    }                                                                          \
    barrier(CLK_LOCAL_MEM_FENCE);                                              \
    _Pragma("unroll")                                                          \
    for (int part = 0; part < BLOCK_Y / (STRIDE_Y * 2); ++part) {              \
      trotter_horz_pair_##SFX(                                                 \
          a, b, width, height, &cell_r[part], &cell_i[part],                   \
          sx, sy + part * 2 * STRIDE_Y, px, rl, im, 0);                        \
    }                                                                          \
    barrier(CLK_LOCAL_MEM_FENCE);                                              \
    _Pragma("unroll")                                                          \
    for (int part = 0; part < BLOCK_Y / (STRIDE_Y * 2); ++part) {              \
      trotter_vert_pair_##SFX(                                                 \
          a, b, width, height, &cell_r[part], &cell_i[part],                   \
          sx, sy + part * 2 * STRIDE_Y, checkerboard_py + part * 2 * STRIDE_Y, rl, im, 1); \
    }                                                                          \
    barrier(CLK_LOCAL_MEM_FENCE);                                              \
    _Pragma("unroll")                                                          \
    for (int part = 0; part < BLOCK_Y / (STRIDE_Y * 2); ++part) {              \
      trotter_horz_pair_##SFX(                                                 \
          a, b, width, height, &cell_r[part], &cell_i[part],                   \
          sx, sy + part * 2 * STRIDE_Y, px, rl, im, 1);                        \
    }                                                                          \
    barrier(CLK_LOCAL_MEM_FENCE);                                              \
                                                                               \
    _Pragma("unroll")                                                          \
    for (int part = 0; part < BLOCK_Y / (STRIDE_Y * 2); ++part) {              \
      trotter_horz_pair_##SFX(                                                 \
          a, b, width, height, &cell_r[part], &cell_i[part],                   \
          sx, sy + part * 2 * STRIDE_Y, px, rl, im, 1);                        \
    }                                                                          \
    barrier(CLK_LOCAL_MEM_FENCE);                                              \
    _Pragma("unroll")                                                          \
    for (int part = 0; part < BLOCK_Y / (STRIDE_Y * 2); ++part) {              \
      trotter_vert_pair_##SFX(                                                 \
          a, b, width, height, &cell_r[part], &cell_i[part],                   \
          sx, sy + part * 2 * STRIDE_Y, checkerboard_py + part * 2 * STRIDE_Y, rl, im, 1); \
    }                                                                          \
    barrier(CLK_LOCAL_MEM_FENCE);                                              \
    _Pragma("unroll")                                                          \
    for (int part = 0; part < BLOCK_Y / (STRIDE_Y * 2); ++part) {              \
      trotter_horz_pair_##SFX(                                                 \
          a, b, width, height, &cell_r[part], &cell_i[part],                   \
          sx, sy + part * 2 * STRIDE_Y, px, rl, im, 0);                        \
    }                                                                          \
    barrier(CLK_LOCAL_MEM_FENCE);                                              \
    _Pragma("unroll")                                                          \
    for (int part = 0; part < BLOCK_Y / (STRIDE_Y * 2); ++part) {              \
      trotter_vert_pair_##SFX(                                                 \
          a, b, width, height, &cell_r[part], &cell_i[part],                   \
          sx, sy + part * 2 * STRIDE_Y, checkerboard_py + part * 2 * STRIDE_Y, rl, im, 0); \
    }                                                                          \
    barrier(CLK_LOCAL_MEM_FENCE);                                              \
  }                                                                            \
                                                                               \
  /* write black cells in registers to shared memory */                        \
  _Pragma("unroll")                                                            \
  for (int part = 0; part < BLOCK_Y / (STRIDE_Y * 2); ++part) {                \
    rl[sy + part * 2 * STRIDE_Y][sx] = cell_r[part];                           \
    im[sy + part * 2 * STRIDE_Y][sx] = cell_i[part];                           \
  }                                                                            \
  barrier(CLK_LOCAL_MEM_FENCE);                                                \
                                                                               \
  /* discard the halo and copy results from shared to global memory */         \
  sx = tx + STEPS * MARGIN_X;                                                  \
  sy = ty + STEPS * MARGIN_Y;                                                  \
  px += STEPS * MARGIN_X;                                                      \
  py += STEPS * MARGIN_Y;                                                      \
  if (sx < BLOCK_X - STEPS * MARGIN_X && px < width) {                         \
    _Pragma("unroll")                                                          \
    for (int i = 0, pidx = py * width + px; i < BLOCK_Y / STRIDE_Y; ++i, pidx += STRIDE_Y * width) { \
      if (sy + i * STRIDE_Y < BLOCK_Y - STEPS * MARGIN_Y && py + i * STRIDE_Y < height) { \
        p2_real[pidx] = rl[sy + i * STRIDE_Y][sx];                             \
        p2_imag[pidx] = im[sy + i * STRIDE_Y][sx];                             \
      }                                                                        \
    }                                                                          \
  }                                                                            \
}

// BLOCK_Y = sizeof(T) == 8 ? 32 : 96 (see main.cu)
DEFINE_TSA(float, float, 96)
DEFINE_TSA(double, double, 32)
