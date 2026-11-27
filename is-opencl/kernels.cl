// OpenCL C port of is-cuda/kernels.h
//
// As in the CUDA version, the problem class is selected at compile time with
// -DCLASS='S'|'W'|'A'|'B'|'C' (default 'C'). The host adds the matching
// -DCLASS to the clBuildProgram options for OpenCL C; the Makefile builds
// kernels_<class>.spv for SPIR-V and the host loads the matching one.
//
// The random number generator uses double precision (cl_khr_fp64).

#pragma OPENCL EXTENSION cl_khr_fp64 : enable

/* problem class parameters (see ../is-cuda/is.h) */
#ifndef CLASS
#define CLASS 'C'
#endif

#if CLASS == 'S'
#define TOTAL_KEYS_LOG_2 (16)
#define MAX_KEY_LOG_2 (11)
#define NUM_BUCKETS_LOG_2 (9)
#endif

#if CLASS == 'W'
#define TOTAL_KEYS_LOG_2 (20)
#define MAX_KEY_LOG_2 (16)
#define NUM_BUCKETS_LOG_2 (10)
#endif

#if CLASS == 'A'
#define TOTAL_KEYS_LOG_2 (23)
#define MAX_KEY_LOG_2 (19)
#define NUM_BUCKETS_LOG_2 (10)
#endif

#if CLASS == 'B'
#define TOTAL_KEYS_LOG_2 (25)
#define MAX_KEY_LOG_2 (21)
#define NUM_BUCKETS_LOG_2 (10)
#endif

#if CLASS == 'C'
#define TOTAL_KEYS_LOG_2 (27)
#define MAX_KEY_LOG_2 (23)
#define NUM_BUCKETS_LOG_2 (10)
#endif

#define TOTAL_KEYS (1 << TOTAL_KEYS_LOG_2)
#define MAX_KEY (1 << MAX_KEY_LOG_2)

#define NUM_BUCKETS (1 << NUM_BUCKETS_LOG_2)
#define NUM_KEYS (TOTAL_KEYS)
#define SIZE_OF_BUFFERS (NUM_KEYS)

#define MAX_ITERATIONS (24)
#define TEST_ARRAY_SIZE (5)

#define R23 pow(0.5, 23.0)
#define R46 (R23*R23)
#define T23 pow(2.0, 23.0)
#define T46 (T23*T23)

double randlc_device(double* X, const double* A)
{
  double T1, T2, T3, T4;
  double A1;
  double A2;
  double X1;
  double X2;
  double Z;
  int j;

  /*
   * --------------------------------------------------------------------
   * break A into two parts such that A = 2^23 * A1 + A2 and set X = N.
   * --------------------------------------------------------------------
   */
  T1 = R23 * *A;
  j  = T1;
  A1 = j;
  A2 = *A - T23 * A1;

  /*
   * --------------------------------------------------------------------
   * break X into two parts such that X = 2^23 * X1 + X2, compute
   * Z = A1 * X2 + A2 * X1  (mod 2^23), and then
   * X = 2^23 * Z + A2 * X2  (mod 2^46). 
   * --------------------------------------------------------------------
   */
  T1 = R23 * *X;
  j  = T1;
  X1 = j;
  X2 = *X - T23 * X1;
  T1 = A1 * X2 + A2 * X1;

  j  = R23 * T1;
  T2 = j;
  Z = T1 - T23 * T2;
  T3 = T23 * Z + A2 * X2;
  j  = R46 * T3;
  T4 = j;
  *X = T3 - T46 * T4;

  return(R46 * *X);
}

double find_my_seed_device(
    int kn,
    int np,
    long nn,
    double s,
    double a)
{
  double t1,t2;
  long mq,nq,kk,ik;

  if(kn==0) return s;

  mq = (nn/4 + np - 1) / np;
  nq = mq * 4 * kn;

  t1 = s;
  t2 = a;
  kk = nq;
  while(kk > 1){
    ik = kk / 2;
    if(2*ik==kk){
      (void)randlc_device(&t2, &t2);
      kk = ik;
    }else{
      (void)randlc_device(&t1, &t2);
      kk = kk - 1;
    }
  }
  (void)randlc_device(&t1, &t2);

  return(t1);
}

__kernel void create_seq_gpu_kernel(
    __global int* key_array,
    double seed,
    double a,
    int number_of_blocks,
    int amount_of_work)
{
  double x, s;
  double an = a;
  int i, k;
  int k1, k2;
  int myid, num_procs;
  int mq;

  myid = get_global_id(0);
  num_procs = amount_of_work;

  mq = (NUM_KEYS + num_procs - 1) / num_procs;
  k1 = mq * myid;
  k2 = k1 + mq;
  if(k2 > NUM_KEYS) k2 = NUM_KEYS;

  s = find_my_seed_device(myid, num_procs, (long)4*NUM_KEYS, seed, an);

  k = MAX_KEY/4;

  for(i=k1; i<k2; i++){
    x = randlc_device(&s, &an);
    x += randlc_device(&s, &an);
    x += randlc_device(&s, &an);
    x += randlc_device(&s, &an);  
    key_array[i] = k*x;
  }
}

__kernel void full_verify_gpu_kernel_1(
    __global const int* restrict key_array,
    __global int* restrict key_buff2,
    int number_of_blocks,
    int amount_of_work)
{
  int i = get_global_id(0);
  key_buff2[i] = key_array[i];
}

__kernel void full_verify_gpu_kernel_2(
    __global const int* restrict key_buff2,
    __global int* restrict key_buff_ptr_global,
    __global int* restrict key_array,
    int number_of_blocks,
    int amount_of_work)
{    
  int value = key_buff2[get_global_id(0)];
  int index = atomic_add(&key_buff_ptr_global[value], -1) - 1;
  key_array[index] = value;
}

__kernel void full_verify_gpu_kernel_3(
    __global const int* restrict key_array,
    __global int* restrict global_aux,
    int number_of_blocks,
    int amount_of_work,
    __local int* shared_data)
{
  const int lid = get_local_id(0);
  const int lsize = get_local_size(0);

  int i = get_global_id(0) + 1;

  if(i < NUM_KEYS){
    if(key_array[i-1] > key_array[i]) 
      shared_data[lid]=1;
    else
      shared_data[lid]=0;
  }else
    shared_data[lid]=0;

  barrier(CLK_LOCAL_MEM_FENCE);

  for(i=lsize/2; i>0; i>>=1) {
    if(lid<i)
      shared_data[lid] += shared_data[lid+i];
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  if(lid==0) global_aux[get_group_id(0)]=shared_data[0];
}


__kernel void rank_gpu_kernel_1(
    __global int* restrict key_array,
    __global int* restrict partial_verify_vals,
    __global const int* restrict test_index_array,
    int iteration,
    int number_of_blocks,
    int amount_of_work)
{
  key_array[iteration] = iteration;
  key_array[iteration+MAX_ITERATIONS] = MAX_KEY - iteration;
  /*
   * --------------------------------------------------------------------
   * determine where the partial verify test keys are, 
   * --------------------------------------------------------------------
   * load into top of array bucket_size  
   * --------------------------------------------------------------------
   */
#pragma unroll
  for(int i=0; i<TEST_ARRAY_SIZE; i++){
    partial_verify_vals[i] = key_array[test_index_array[i]];
  }
}

__kernel void rank_gpu_kernel_2(
    __global int* key_buff1,
    int number_of_blocks,
    int amount_of_work)
{
  key_buff1[get_global_id(0)] = 0;
}

__kernel void rank_gpu_kernel_3(
    __global int* restrict key_buff_ptr,
    __global const int* restrict key_buff_ptr2,
    int number_of_blocks,
    int amount_of_work)
{
  /*
   * --------------------------------------------------------------------
   * in this section, the keys themselves are used as their 
   * own indexes to determine how many of each there are: their
   * individual population  
   * --------------------------------------------------------------------
   */
  atomic_add(&key_buff_ptr[key_buff_ptr2[get_global_id(0)]], 1);
}

// Note: as in the CUDA version, source and destiny are the same buffer
// (despite the restrict qualifiers); destiny[i - 1] written by another
// work-item is read after a barrier, so the barriers also fence global memory.
__kernel void rank_gpu_kernel_4(
    __global const int* restrict source,
    __global int* restrict destiny,
    __global int* restrict sum,
    int number_of_blocks,
    int amount_of_work,
    __local int* shared_data)
{
  const int lid = get_local_id(0);
  const int lsize = get_local_size(0);

  shared_data[lid] = 0;
  int position = lsize + lid;

  int factor = MAX_KEY / number_of_blocks;
  int start = factor * get_group_id(0);
  int end = start + factor;

  for(int i=start; i<end; i+=lsize){
    shared_data[position] = source[i + lid];

    for(uint offset=1; offset<lsize; offset<<=1){
      barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
      int t = shared_data[position] + shared_data[position - offset];
      barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
      shared_data[position] = t;
    }

    int prv_val = (i == start) ? 0 : destiny[i - 1];
    destiny[i + lid] = shared_data[position] + prv_val;
  }

  barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
  if(lid==0) sum[get_group_id(0)] = destiny[end-1];
}

__kernel void rank_gpu_kernel_5(
    __global const int* restrict source,
    __global int* restrict destiny,
    int number_of_blocks,
    int amount_of_work,
    __local int* shared_data)
{
  const int lid = get_local_id(0);
  const int lsize = get_local_size(0);

  shared_data[lid] = 0;
  int position = lsize + lid;
  shared_data[position] = source[lid];

  for(uint offset=1; offset<lsize; offset<<=1) {
    barrier(CLK_LOCAL_MEM_FENCE);
    int t = shared_data[position] + shared_data[position - offset];
    barrier(CLK_LOCAL_MEM_FENCE);
    shared_data[position] = t;
  }

  barrier(CLK_LOCAL_MEM_FENCE);

  destiny[lid] = shared_data[position - 1];
}

__kernel void rank_gpu_kernel_6(
    __global const int* restrict source,
    __global int* restrict destiny,
    __global const int* restrict offset,
    int number_of_blocks,
    int amount_of_work)
{
  const int lid = get_local_id(0);
  const int lsize = get_local_size(0);

  int factor = MAX_KEY / number_of_blocks;
  int start = factor * get_group_id(0);
  int end = start + factor;
  int sum = offset[get_group_id(0)];
  for(int i=start; i<end; i+=lsize)
    destiny[i + lid] = source[i + lid] + sum;
}

__kernel void rank_gpu_kernel_7(
    __global const int* restrict partial_verify_vals,
    __global const int* restrict key_buff_ptr,
    __global const int* restrict test_rank_array,
    __global int* restrict passed_verification_device,
    int iteration,
    int number_of_blocks,
    int amount_of_work)
{
  /*
   * --------------------------------------------------------------------
   * this is the partial verify test section 
   * observe that test_rank_array vals are
   * shifted differently for different cases
   * --------------------------------------------------------------------
   */
  int i, k;
  int passed_verification = 0;
  for(i=0; i<TEST_ARRAY_SIZE; i++){  
    /* test vals were put here on partial_verify_vals */                                           
    k = partial_verify_vals[i];          
    if(0<k && k<=NUM_KEYS-1){
      int key_rank = key_buff_ptr[k-1];
      int failed = 0;
      switch(CLASS){
        case 'S':
          if(i<=2){
            if(key_rank != test_rank_array[i]+iteration)
              failed = 1;
            else
              passed_verification++;
          }else{
            if(key_rank != test_rank_array[i]-iteration)
              failed = 1;
            else
              passed_verification++;
          }
          break;
        case 'W':
          if(i<2){
            if(key_rank != test_rank_array[i]+(iteration-2))
              failed = 1;
            else
              passed_verification++;
          }else{
            if(key_rank != test_rank_array[i]-iteration)
              failed = 1;
            else
              passed_verification++;
          }
          break;
        case 'A':
          if(i<=2){
            if(key_rank != test_rank_array[i]+(iteration-1))
              failed = 1;
            else
              passed_verification++;
          }else{
            if(key_rank != test_rank_array[i]-(iteration-1))
              failed = 1;
            else
              passed_verification++;
          }
          break;
        case 'B':
          if(i==1 || i==2 || i==4){
            if(key_rank != test_rank_array[i]+iteration)
              failed = 1;
            else
              passed_verification++;
          }
          else{
            if(key_rank != test_rank_array[i]-iteration)
              failed = 1;
            else
              passed_verification++;
          }
          break;
        case 'C':
          if(i<=2){
            if(key_rank != test_rank_array[i]+iteration)
              failed = 1;
            else
              passed_verification++;
          }else{
            if(key_rank != test_rank_array[i]-iteration)
              failed = 1;
            else
              passed_verification++;
          }
          break;
        case 'D':
          if(i<2){
            if(key_rank != test_rank_array[i]+iteration)
              failed = 1;
            else
              passed_verification++;
          }else{
            if(key_rank != test_rank_array[i]-iteration)
              failed = 1;
            else
              passed_verification++;
          }
          break;
      }
    }
  }
  *passed_verification_device += passed_verification;
}
