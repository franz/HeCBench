// OpenCL C port of the histogram-cuda kernels (histogram_compare.cu,
// histogram_gmem_atomics.h, histogram_smem_atomics.h).
//
// The CUDA templates are instantiated by hand for the combinations used by
// the host (NUM_PARTS = 1024, NUM_BINS = 256):
//   ACTIVE_CHANNELS = 1, PixelType = uchar1   (suffix _uchar1)
//   ACTIVE_CHANNELS = 3, PixelType = uchar4   (suffix _uchar4)
//   ACTIVE_CHANNELS = 3, PixelType = float4   (suffix _float4)
// and the accumulation kernels for ACTIVE_CHANNELS = 1 / 3 (suffix _1 / _3).
// uchar1 (no OpenCL C equivalent) is represented by uchar.

#define NUM_PARTS 1024
#define NUM_BINS  256

// uchar1 pixels are represented by uchar
typedef uchar uchar1;

// Decode float4 pixel into bins
static void DecodePixel_float4(float4 pixel, unsigned int *bins, const int ACTIVE_CHANNELS)
{
    float samples[4];
    samples[0] = pixel.x;
    samples[1] = pixel.y;
    samples[2] = pixel.z;
    samples[3] = pixel.w;

    #pragma unroll
    for (int CHANNEL = 0; CHANNEL < ACTIVE_CHANNELS; ++CHANNEL)
        bins[CHANNEL] = (unsigned int) (samples[CHANNEL] * (float)NUM_BINS);
}

// Decode uchar4 pixel into bins
static void DecodePixel_uchar4(uchar4 pixel, unsigned int *bins, const int ACTIVE_CHANNELS)
{
    unsigned char samples[4];
    samples[0] = pixel.x;
    samples[1] = pixel.y;
    samples[2] = pixel.z;
    samples[3] = pixel.w;

    #pragma unroll
    for (int CHANNEL = 0; CHANNEL < ACTIVE_CHANNELS; ++CHANNEL)
        bins[CHANNEL] = (unsigned int) (samples[CHANNEL]);
}

// Decode uchar1 pixel into bins
static void DecodePixel_uchar1(uchar1 pixel, unsigned int *bins, const int ACTIVE_CHANNELS)
{
    bins[0] = (unsigned int) pixel; /* pixel.x */
}

//---------------------------------------------------------------------
// Global memory atomics (histogram_gmem_atomics.h)
//---------------------------------------------------------------------

// First-pass histogram kernel (binning into privatized counters)
#define HISTOGRAM_GMEM_ATOMICS(PixelType, ACTIVE_CHANNELS)                        \
__kernel void histogram_gmem_atomics_##PixelType(                                 \
    __global const PixelType *in,                                                 \
    int width,                                                                    \
    int height,                                                                   \
    __global unsigned int *out)                                                   \
{                                                                                 \
    /* global position and size */                                                \
    int x = get_global_id(0);                                                     \
    int y = get_global_id(1);                                                     \
    int nx = get_global_size(0);                                                  \
    int ny = get_global_size(1);                                                  \
                                                                                  \
    /* threads in workgroup */                                                    \
    int t = get_local_id(0) + get_local_id(1) * get_local_size(0);                \
    int nt = get_local_size(0) * get_local_size(1);                               \
                                                                                  \
    /* group index in 0..ngroups-1 */                                             \
    int g = get_group_id(0) + get_group_id(1) * get_num_groups(0);                \
                                                                                  \
    /* initialize global memory */                                                \
    __global unsigned int *gmem = out + g * NUM_PARTS;                            \
    for (int i = t; i < ACTIVE_CHANNELS * NUM_BINS; i += nt)                      \
        gmem[i] = 0;                                                              \
    barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);                          \
                                                                                  \
    /* process pixels (updates our group's partial histogram in gmem) */          \
    for (int col = x; col < width; col += nx)                                     \
    {                                                                             \
        for (int row = y; row < height; row += ny)                                \
        {                                                                         \
            PixelType pixel = in[row * width + col];                              \
                                                                                  \
            unsigned int bins[ACTIVE_CHANNELS];                                   \
            DecodePixel_##PixelType(pixel, bins, ACTIVE_CHANNELS);                \
                                                                                  \
            _Pragma("unroll")                                                     \
            for (int CHANNEL = 0; CHANNEL < ACTIVE_CHANNELS; ++CHANNEL)           \
                atomic_add(&gmem[(NUM_BINS * CHANNEL) + bins[CHANNEL]], 1u);      \
        }                                                                         \
    }                                                                             \
}

// Second pass histogram kernel (accumulation)
#define HISTOGRAM_GMEM_ACCUM(ACTIVE_CHANNELS)                                     \
__kernel void histogram_gmem_accum_##ACTIVE_CHANNELS(                             \
    __global const unsigned int *in,                                              \
    int n,                                                                        \
    __global unsigned int *out)                                                   \
{                                                                                 \
    int i = get_global_id(0);                                                     \
    if (i >= ACTIVE_CHANNELS * NUM_BINS)                                          \
        return; /* out of range */                                                \
                                                                                  \
    unsigned int total = 0;                                                       \
    for (int j = 0; j < n; j++)                                                   \
        total += in[i + NUM_PARTS * j];                                           \
                                                                                  \
    out[i] = total;                                                               \
}

//---------------------------------------------------------------------
// Shared memory atomics (histogram_smem_atomics.h)
//---------------------------------------------------------------------

// First-pass histogram kernel (binning into privatized counters)
#define HISTOGRAM_SMEM_ATOMICS(PixelType, ACTIVE_CHANNELS)                        \
__kernel void histogram_smem_atomics_##PixelType(                                 \
    __global const PixelType *in,                                                 \
    int width,                                                                    \
    int height,                                                                   \
    __global unsigned int *out)                                                   \
{                                                                                 \
    /* global position and size */                                                \
    int x = get_global_id(0);                                                     \
    int y = get_global_id(1);                                                     \
    int nx = get_global_size(0);                                                  \
    int ny = get_global_size(1);                                                  \
                                                                                  \
    /* threads in workgroup */                                                    \
    int t = get_local_id(0) + get_local_id(1) * get_local_size(0);                \
    int nt = get_local_size(0) * get_local_size(1);                               \
                                                                                  \
    /* group index in 0..ngroups-1 */                                             \
    int g = get_group_id(0) + get_group_id(1) * get_num_groups(0);                \
                                                                                  \
    /* initialize smem */                                                         \
    __local unsigned int smem[ACTIVE_CHANNELS * NUM_BINS + 3];                    \
    for (int i = t; i < ACTIVE_CHANNELS * NUM_BINS + 3; i += nt)                  \
        smem[i] = 0;                                                              \
    barrier(CLK_LOCAL_MEM_FENCE);                                                 \
                                                                                  \
    /* process pixels */                                                          \
    /* updates our group's partial histogram in smem */                           \
    for (int col = x; col < width; col += nx)                                     \
    {                                                                             \
        for (int row = y; row < height; row += ny)                                \
        {                                                                         \
            PixelType pixel = in[row * width + col];                              \
                                                                                  \
            unsigned int bins[ACTIVE_CHANNELS];                                   \
            DecodePixel_##PixelType(pixel, bins, ACTIVE_CHANNELS);                \
                                                                                  \
            _Pragma("unroll")                                                     \
            for (int CHANNEL = 0; CHANNEL < ACTIVE_CHANNELS; ++CHANNEL)           \
                atomic_add(&smem[(NUM_BINS * CHANNEL) + bins[CHANNEL] + CHANNEL], 1u); \
        }                                                                         \
    }                                                                             \
                                                                                  \
    barrier(CLK_LOCAL_MEM_FENCE);                                                 \
                                                                                  \
    /* move to our workgroup's slice of output */                                 \
    out += g * NUM_PARTS;                                                         \
                                                                                  \
    /* store local output to global */                                            \
    for (int i = t; i < NUM_BINS; i += nt)                                        \
    {                                                                             \
        _Pragma("unroll")                                                         \
        for (int CHANNEL = 0; CHANNEL < ACTIVE_CHANNELS; ++CHANNEL)               \
            out[i + NUM_BINS * CHANNEL] = smem[i + NUM_BINS * CHANNEL + CHANNEL]; \
    }                                                                             \
}

// Second pass histogram kernel (accumulation)
#define HISTOGRAM_SMEM_ACCUM(ACTIVE_CHANNELS)                                     \
__kernel void histogram_smem_accum_##ACTIVE_CHANNELS(                             \
    __global const unsigned int *in,                                              \
    int n,                                                                        \
    __global unsigned int *out)                                                   \
{                                                                                 \
    int i = get_global_id(0);                                                     \
    if (i >= ACTIVE_CHANNELS * NUM_BINS) return; /* out of range */               \
    unsigned int total = 0;                                                       \
    for (int j = 0; j < n; j++)                                                   \
        total += in[i + NUM_PARTS * j];                                           \
    out[i] = total;                                                               \
}

HISTOGRAM_SMEM_ATOMICS(uchar1, 1)
HISTOGRAM_SMEM_ATOMICS(uchar4, 3)
HISTOGRAM_SMEM_ATOMICS(float4, 3)
HISTOGRAM_SMEM_ACCUM(1)
HISTOGRAM_SMEM_ACCUM(3)

HISTOGRAM_GMEM_ATOMICS(uchar1, 1)
HISTOGRAM_GMEM_ATOMICS(uchar4, 3)
HISTOGRAM_GMEM_ATOMICS(float4, 3)
HISTOGRAM_GMEM_ACCUM(1)
HISTOGRAM_GMEM_ACCUM(3)
