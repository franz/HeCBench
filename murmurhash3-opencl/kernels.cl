//-------------------------------------------------------------------------
// MurmurHash3 was written by Austin Appleby, and is placed in the public
// domain. The author hereby disclaims copyright to this source code.
//-------------------------------------------------------------------------

// OpenCL C port of the device code in murmurhash3-cuda/murmurhash3.cu

static inline ulong rotl64 ( ulong x, char r )
{
  return (x << r) | (x >> (64 - r));
}

#define BIG_CONSTANT(x) (x##LU)

// Block read - if your platform needs to do endian-swapping or can only
// handle aligned reads, do the conversion here
static inline ulong getblock64 ( __global const uchar * p, uint i )
{
  ulong s = 0;
  for (uint n = 0; n < 8; n++) {
    s |= ((ulong)p[8*i+n] << (n*8));
  }
  return s;
}

// Finalization mix - force all bits of a hash block to avalanche
static inline ulong fmix64 ( ulong k )
{
  k ^= k >> 33;
  k *= BIG_CONSTANT(0xff51afd7ed558ccd);
  k ^= k >> 33;
  k *= BIG_CONSTANT(0xc4ceb9fe1a85ec53);
  k ^= k >> 33;
  return k;
}

static void MurmurHash3_x64_128 (__global const uchar * key, const uint len,
                                 const uint seed, __global ulong * out)
{
  __global const uchar * data = key;
  const uint nblocks = len / 16;

  ulong h1 = seed;
  ulong h2 = seed;

  const ulong c1 = BIG_CONSTANT(0x87c37b91114253d5);
  const ulong c2 = BIG_CONSTANT(0x4cf5ad432745937f);

  for(uint i = 0; i < nblocks; i++)
  {
    ulong k1 = getblock64(data,i*2+0);
    ulong k2 = getblock64(data,i*2+1);

    k1 *= c1; k1  = rotl64(k1,31); k1 *= c2; h1 ^= k1;

    h1 = rotl64(h1,27); h1 += h2; h1 = h1*5+0x52dce729;

    k2 *= c2; k2  = rotl64(k2,33); k2 *= c1; h2 ^= k2;

    h2 = rotl64(h2,31); h2 += h1; h2 = h2*5+0x38495ab5;
  }

  __global const uchar * tail = (data + nblocks*16);

  ulong k1 = 0;
  ulong k2 = 0;

  switch(len & 15)
  {
    case 15: k2 ^= ((ulong)tail[14]) << 48;
    case 14: k2 ^= ((ulong)tail[13]) << 40;
    case 13: k2 ^= ((ulong)tail[12]) << 32;
    case 12: k2 ^= ((ulong)tail[11]) << 24;
    case 11: k2 ^= ((ulong)tail[10]) << 16;
    case 10: k2 ^= ((ulong)tail[ 9]) << 8;
    case  9: k2 ^= ((ulong)tail[ 8]) << 0;
       k2 *= c2; k2  = rotl64(k2,33); k2 *= c1; h2 ^= k2;

    case  8: k1 ^= ((ulong)tail[ 7]) << 56;
    case  7: k1 ^= ((ulong)tail[ 6]) << 48;
    case  6: k1 ^= ((ulong)tail[ 5]) << 40;
    case  5: k1 ^= ((ulong)tail[ 4]) << 32;
    case  4: k1 ^= ((ulong)tail[ 3]) << 24;
    case  3: k1 ^= ((ulong)tail[ 2]) << 16;
    case  2: k1 ^= ((ulong)tail[ 1]) << 8;
    case  1: k1 ^= ((ulong)tail[ 0]) << 0;
       k1 *= c1; k1  = rotl64(k1,31); k1 *= c2; h1 ^= k1;
  };

  h1 ^= len; h2 ^= len;

  h1 += h2;
  h2 += h1;

  h1 = fmix64(h1);
  h2 = fmix64(h2);

  h1 += h2;
  h2 += h1;

  out[0] = h1;
  out[1] = h2;
}

__kernel
void MurmurHash3_x64_128_kernel (
   __global const uchar *restrict d_keys,
   __global const uint *restrict d_length,
   __global const uint *restrict length,
   __global       ulong *restrict d_out,
   const uint numKeys )
{
  uint i = get_global_id(0);
  if (i < numKeys) 
    MurmurHash3_x64_128 (d_keys+d_length[i], length[i], i, d_out+i*2);
}
