// OpenCL C port of fft-cuda (main.cu, fft1D_512.h, ifft1D_512.h)
//
// As in the CUDA version, the precision is selected at compile time:
// T/T2 are double/double2 by default, float/float2 with -DSINGLE_PRECISION.
// The host adds -DSINGLE_PRECISION to the clBuildProgram options for OpenCL C
// when it is itself built with it; the Makefile builds kernels_f64.spv and
// kernels_f32.spv for SPIR-V and the host loads the matching one.

#ifdef SINGLE_PRECISION
#define T float
#define T2 float2
// M_PI / M_SQRT1_2 are always converted to T before use, so float literals
// give the same values as the CUDA version (and need no fp64 support)
#define PI 3.14159265358979323846f
#undef M_SQRT1_2
#define M_SQRT1_2 0.70710678118654752440f
#else
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#define T double
#define T2 double2
// M_PI and M_SQRT1_2 as (double) constants, as in the host math.h used by CUDA
#define PI 3.14159265358979323846
#undef M_SQRT1_2
#define M_SQRT1_2 0.70710678118654752440
#endif

#define exp_1_8   (T2)(  1, -1 )//requires post-multiply by 1/sqrt(2)
#define exp_1_4   (T2)(  0, -1 )
#define exp_3_8   (T2)( -1, -1 )//requires post-multiply by 1/sqrt(2)

#define iexp_1_8   (T2)(  1, 1 )//requires post-multiply by 1/sqrt(2)
#define iexp_1_4   (T2)(  0, 1 )
#define iexp_3_8   (T2)( -1, 1 )//requires post-multiply by 1/sqrt(2)

T2 exp_i( T phi ) {
  return (T2)( cos(phi), sin(phi) );
}

T2 cmplx_mul( T2 a, T2 b ) { return (T2)( a.x*b.x-a.y*b.y, a.x*b.y+a.y*b.x ); }
T2 cm_fl_mul( T2 a, T  b ) { return (T2)( b*a.x, b*a.y ); }
T2 cmplx_add( T2 a, T2 b ) { return (T2)( a.x + b.x, a.y + b.y ); }
T2 cmplx_sub( T2 a, T2 b ) { return (T2)( a.x - b.x, a.y - b.y ); }


#define FFT2(a0, a1)                     \
{                                        \
  T2 c0 = *a0;                           \
  *a0 = cmplx_add(c0,*a1);               \
  *a1 = cmplx_sub(c0,*a1);               \
}

#define FFT4(a0, a1, a2, a3)             \
{                                        \
  FFT2( a0, a2 );                        \
  FFT2( a1, a3 );                        \
  *a3 = cmplx_mul(*a3,exp_1_4);          \
  FFT2( a0, a1 );                        \
  FFT2( a2, a3 );                        \
}

#define FFT8(a)                                               \
{                                                             \
  FFT2( &a[0], &a[4] );                                       \
  FFT2( &a[1], &a[5] );                                       \
  FFT2( &a[2], &a[6] );                                       \
  FFT2( &a[3], &a[7] );                                       \
  \
  a[5] = cm_fl_mul( cmplx_mul(a[5],exp_1_8) , M_SQRT1_2 );    \
  a[6] =  cmplx_mul( a[6] , exp_1_4);                         \
  a[7] = cm_fl_mul( cmplx_mul(a[7],exp_3_8) , M_SQRT1_2 );    \
  \
  FFT4( &a[0], &a[1], &a[2], &a[3] );                         \
  FFT4( &a[4], &a[5], &a[6], &a[7] );                         \
}

#define IFFT2 FFT2

#define IFFT4( a0, a1, a2, a3 )               \
{                                             \
  IFFT2( a0, a2 );                            \
  IFFT2( a1, a3 );                            \
  *a3 = cmplx_mul(*a3 , iexp_1_4);            \
  IFFT2( a0, a1 );                            \
  IFFT2( a2, a3);                             \
}

#define IFFT8( a )                                            \
{                                                             \
  IFFT2( &a[0], &a[4] );                                      \
  IFFT2( &a[1], &a[5] );                                      \
  IFFT2( &a[2], &a[6] );                                      \
  IFFT2( &a[3], &a[7] );                                      \
  \
  a[5] = cm_fl_mul( cmplx_mul(a[5],iexp_1_8) , M_SQRT1_2 );   \
  a[6] = cmplx_mul( a[6] , iexp_1_4);                         \
  a[7] = cm_fl_mul( cmplx_mul(a[7],iexp_3_8) , M_SQRT1_2 );   \
  \
  IFFT4( &a[0], &a[1], &a[2], &a[3] );                        \
  IFFT4( &a[4], &a[5], &a[6], &a[7] );                        \
}

__kernel void fft1D_512 (__global T2* work) 
{
  __local  T smem[8*8*9];

  int tid = get_local_id(0);
  int gid = get_group_id(0) * 512 + tid;
  int hi = tid>>3;
  int lo = tid&7;
  T2 data[8];
  //__local T smem[8*8*9];
  const int reversed[] = {0,4,2,6,1,5,3,7};

  // starting index of data to/from global memory
  // globalLoads8(data, work, 64)
  for( int i = 0; i < 8; i++ ) data[i] = work[gid+i*64];

  FFT8( data );

  //twiddle8( data, tid, 512 );
  for( int j = 1; j < 8; j++ ){                                       
      data[j] = cmplx_mul( data[j],exp_i(((T)-2*(T)PI*reversed[j]/(T)512)*tid) ); 
  }                                                                   

  //transpose(data, &smem[hi*8+lo], 66, &smem[lo*66+hi], 8, 0xf);
  for( int i = 0; i < 8; i++ ) smem[hi*8+lo+i*66] = data[reversed[i]].x;
  barrier(CLK_LOCAL_MEM_FENCE); 
  for( int i = 0; i < 8; i++ ) data[i].x = smem[lo*66+hi+i*8]; 
  barrier(CLK_LOCAL_MEM_FENCE); 
  for( int i = 0; i < 8; i++ ) smem[hi*8+lo+i*66] = data[reversed[i]].y;
  barrier(CLK_LOCAL_MEM_FENCE); 
  for( int i = 0; i < 8; i++ ) data[i].y= smem[lo*66+hi+i*8]; 
  barrier(CLK_LOCAL_MEM_FENCE); 

  FFT8( data );

  //twiddle8( data, hi, 64 );
  for( int j = 1; j < 8; j++ ){                                       
      data[j] = cmplx_mul( data[j],exp_i(((T)-2*(T)PI*reversed[j]/(T)64)*hi) ); 
  }                                                                   

  //transpose(data, &smem[hi*8+lo], 8*9, &smem[hi*8*9+lo], 8, 0xE);
  for( int i = 0; i < 8; i++ ) smem[hi*8+lo+i*72] = data[reversed[i]].x;
  barrier(CLK_LOCAL_MEM_FENCE); 
  for( int i = 0; i < 8; i++ ) data[i].x = smem[hi*72+lo+i*8]; 
  barrier(CLK_LOCAL_MEM_FENCE); 
  for( int i = 0; i < 8; i++ ) smem[hi*8+lo+i*72] = data[reversed[i]].y;
  barrier(CLK_LOCAL_MEM_FENCE); 
  for( int i = 0; i < 8; i++ ) data[i].y= smem[hi*72+lo+i*8]; 

  FFT8( data );

  //globalStores8(data, work, 64);
  for( int i = 0; i < 8; i++ )
    work[gid+i*64] = data[reversed[i]];
}

__kernel void ifft1D_512 (__global T2* work) 
{
  __local  T smem[8*8*9];

  int tid = get_local_id(0);
  int gid = get_group_id(0) * 512 + tid;
  int hi = tid>>3;
  int lo = tid&7;
  T2 data[8];
  //__local T smem[8*8*9];
  const int reversed[] = {0,4,2,6,1,5,3,7};

  // starting index of data to/from global memory
  for( int i = 0; i < 8; i++ ) data[i] = work[gid+i*64];

  IFFT8( data );

  //itwiddle8( data, tid, 512 );
  for( int j = 1; j < 8; j++ )
      data[j] = cmplx_mul(data[j] , exp_i(((T)2*(T)PI*reversed[j]/(T)512)*(tid)) );

  //transpose(data, &smem[hi*8+lo], 66, &smem[lo*66+hi], 8, 0xf);
  for( int i = 0; i < 8; i++ ) smem[hi*8+lo+i*66] = data[reversed[i]].x;
  barrier(CLK_LOCAL_MEM_FENCE); 
  for( int i = 0; i < 8; i++ ) data[i].x = smem[lo*66+hi+i*8]; 
  barrier(CLK_LOCAL_MEM_FENCE); 
  for( int i = 0; i < 8; i++ ) smem[hi*8+lo+i*66] = data[reversed[i]].y;
  barrier(CLK_LOCAL_MEM_FENCE); 
  for( int i = 0; i < 8; i++ ) data[i].y= smem[lo*66+hi+i*8]; 
  barrier(CLK_LOCAL_MEM_FENCE); 

  IFFT8( data );

  //itwiddle8( data, hi, 64 );
  for( int j = 1; j < 8; j++ )
      data[j] = cmplx_mul(data[j] , exp_i(((T)2*(T)PI*reversed[j]/(T)64)*hi) );


  //transpose(data, &smem[hi*8+lo], 8*9, &smem[hi*8*9+lo], 8, 0xE);
  for( int i = 0; i < 8; i++ ) smem[hi*8+lo+i*72] = data[reversed[i]].x;
  barrier(CLK_LOCAL_MEM_FENCE); 
  for( int i = 0; i < 8; i++ ) data[i].x = smem[hi*72+lo+i*8]; 
  barrier(CLK_LOCAL_MEM_FENCE); 
  for( int i = 0; i < 8; i++ ) smem[hi*8+lo+i*72] = data[reversed[i]].y;
  barrier(CLK_LOCAL_MEM_FENCE); 
  for( int i = 0; i < 8; i++ ) data[i].y= smem[hi*72+lo+i*8]; 

  IFFT8( data );

  for( int i = 0; i < 8; i++ ) {
      data[i].x = data[i].x/(T)512;
      data[i].y = data[i].y/(T)512;
  }

  //globalStores8(data, work, 64);
  for( int i = 0; i < 8; i++ )
    work[gid+i*64] = data[reversed[i]];
}

