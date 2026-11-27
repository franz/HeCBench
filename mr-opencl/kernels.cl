// OpenCL C port of the device code of mr-cuda
// (kernels.h, sprp32.h and sprp32_sf.h)

#define BASES_CNT32 3

// ---------------------------------------------------------------------------
// sprp32.h
// ---------------------------------------------------------------------------

static inline uint mont_prod32(const uint a, const uint b, const uint n, const uint npi)
{
  const ulong t = (ulong)a*b;
  const uint m = (uint)((uint)t*npi);
  const uint u = (t + (ulong)m*n) >> 32; // (t + m*n may overflow)

#ifndef SPRP32_ONE_FREE_BIT
  // overflow fix
  if (u < (t >> 32))
    return (uint)(u-n);
#endif

  return u >= n ? (uint)(u-n) : u;
}

static inline uint mont_square32(const uint a, const uint n, const uint npi)
{
  return mont_prod32(a, a, n, npi);
}

// function-scope static array of modular_inverse32() in sprp32.h
__constant uchar modular_inverse32_mask[128] = {255,85,51,73,199,93,59,17,15,229,195,89,215,237,203,33,31,117,83,105,231,125,91,49,47,5,227,121,247,13,235,65,63,149,115,137,7,157,123,81,79,37,3,153,23,45,11,97,95,181,147,169,39,189,155,113,111,69,35,185,55,77,43,129,127,213,179,201,71,221,187,145,143,101,67,217,87,109,75,161,159,245,211,233,103,253,219,177,175,133,99,249,119,141,107,193,191,21,243,9,135,29,251,209,207,165,131,25,151,173,139,225,223,53,19,41,167,61,27,241,239,197,163,57,183,205,171,1};

// WARNING: a must be odd
// returns -a^-1 mod 2^32
static inline uint modular_inverse32(const uint a)
{
  // use Hensel lifting, suggested by Robert Gerbicz
  uint ret = modular_inverse32_mask[(a >> 1) & 127];
  ret *= 2 + a * ret;
  ret *= 2 + a * ret;
  return ret;
}

// returns 2^32 mod n
static inline uint compute_modn32(const uint n)
{
  if (n <= (1U << 31)) {
    uint res = ((1U << 31) % n) << 1;
    return res < n ? res : res-n;
  } else
    return -n;
}

#define PRIME 1
#define COMPOSITE 0

static inline int efficient_mr32(__global const uint *bases, const int cnt, const uint n)
{
  const uint npi = modular_inverse32(n);
  const uint r = compute_modn32(n);
  uint u=n-1;
  const uint nr = n-r;

  int t=0, j;

  while (!(u&1)) { // while even
    t++;
    u >>= 1;
  }

  for (j=0; j<cnt; j++) {
    const uint a = bases[j];
    uint d=r, u_copy = u;

    uint A=((ulong)a<<32) % n;
    int i;

    if (!A) continue; // PRIME in subtest

    // compute a^u mod n

    do {
      if (u_copy & 1) d=mont_prod32(d, A, n, npi);
      A=mont_square32(A, n, npi);
    } while (u_copy>>=1);

    if (d == r || d == nr) continue; // PRIME in subtest

    for (i=1; i<t; i++) {
      d=mont_square32(d, n, npi);
      if (d == r) return COMPOSITE;
      if (d == nr) break; // PRIME in subtest
    }

    if (i == t)
      return COMPOSITE;
  }

  return PRIME;
}
#undef PRIME
#undef COMPOSITE

// ---------------------------------------------------------------------------
// sprp32_sf.h
// ---------------------------------------------------------------------------

// we could use uint32_t d and A, but this is faster (at least on x86-64)
static inline uint modular_exponentiation32(uint a, uint b, uint n)
{
  ulong d=1, A=a;
  do {
    if (b&1)
      d=(d*A)%n;
    A=(A*A)%n;
  } while (b>>=1);

  return (uint)d;
}

static inline uint square_modulo32(uint a, uint n)
{
  return (uint)(((ulong)a*a) % n);
}

static inline int straightforward_mr32(__global const uint *bases, int bases_cnt, uint n)
{
  uint u=n-1;
  int t=0, j;

  while (u % 2 == 0) { // while even
    t++;
    u >>= 1;
  }

  for (j=0; j<bases_cnt; j++) {
    uint a = bases[j], x;
    int i;

    if (a >= n) a %= n;

    if (a == 0) continue;

    x = modular_exponentiation32(a, u, n);

    if (x == 1 || x == n-1) continue;

    for (i=1; i<t; i++) {
      x=square_modulo32(x, n);
      if (x == 1)   return 0;
      if (x == n-1) break;
    }

    // if we didn't break, the number is composite
    if (i == t) return 0;
  }

  return 1;
}

// ---------------------------------------------------------------------------
// kernels.h
// ---------------------------------------------------------------------------

__kernel void mr32_sf(
  __global const uint *restrict bases,
  __global const uint *restrict n32,
  __global int *restrict val,
  int iter)
{
  int j = get_global_id(0);
  if (j < iter) {
    int n = n32[j];
    for (int cnt = 1; cnt <= BASES_CNT32; cnt++) {
      atomic_add(val, straightforward_mr32(bases, cnt, n));
    }
  }
}

__kernel void mr32_eff(
  __global const uint *restrict bases,
  __global const uint *restrict n32,
  __global int *restrict val,
  int iter)
{
  int j = get_global_id(0);
  if (j < iter) {
    int n = n32[j];
    for (int cnt = 1; cnt <= BASES_CNT32; cnt++) {
      atomic_add(val, efficient_mr32(bases, cnt, n));
    }
  }
}
