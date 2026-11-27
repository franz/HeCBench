#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <chrono>
#include "ocl_common.h"
#include "is.h"

/* the kernels are compiled for the same problem class as the host */
#if CLASS == 'S'
#define KERNEL_BUILD_OPTIONS OCL_BUILD_OPTIONS " -DCLASS='S'"
#define KERNEL_SPIRV_NAME "kernels_S"
#elif CLASS == 'W'
#define KERNEL_BUILD_OPTIONS OCL_BUILD_OPTIONS " -DCLASS='W'"
#define KERNEL_SPIRV_NAME "kernels_W"
#elif CLASS == 'A'
#define KERNEL_BUILD_OPTIONS OCL_BUILD_OPTIONS " -DCLASS='A'"
#define KERNEL_SPIRV_NAME "kernels_A"
#elif CLASS == 'B'
#define KERNEL_BUILD_OPTIONS OCL_BUILD_OPTIONS " -DCLASS='B'"
#define KERNEL_SPIRV_NAME "kernels_B"
#elif CLASS == 'C'
#define KERNEL_BUILD_OPTIONS OCL_BUILD_OPTIONS " -DCLASS='C'"
#define KERNEL_SPIRV_NAME "kernels_C"
#endif

/**********************/
/* partial verif info */
/**********************/
int test_index_array[TEST_ARRAY_SIZE],
    test_rank_array[TEST_ARRAY_SIZE],

    S_test_index_array[TEST_ARRAY_SIZE] = {48427,17148,23627,62548,4431},
    S_test_rank_array[TEST_ARRAY_SIZE] = {0,18,346,64917,65463},

    W_test_index_array[TEST_ARRAY_SIZE] = {357773,934767,875723,898999,404505},
    W_test_rank_array[TEST_ARRAY_SIZE] = {1249,11698,1039987,1043896,1048018},

    A_test_index_array[TEST_ARRAY_SIZE] = {2112377,662041,5336171,3642833,4250760},
    A_test_rank_array[TEST_ARRAY_SIZE] = {104,17523,123928,8288932,8388264},

    B_test_index_array[TEST_ARRAY_SIZE] = {41869,812306,5102857,18232239,26860214},
    B_test_rank_array[TEST_ARRAY_SIZE] = {33422937,10244,59149,33135281,99}, 

    C_test_index_array[TEST_ARRAY_SIZE] = {44172927,72999161,74326391,129606274,21736814},
    C_test_rank_array[TEST_ARRAY_SIZE] = {61147,882988,266290,133997595,133525895},

    D_test_index_array[TEST_ARRAY_SIZE] = {1317351170,995930646,1157283250,1503301535,1453734525},
    D_test_rank_array[TEST_ARRAY_SIZE] = {1,36538729,1978098519,2145192618,2147425337};

/* is */
int main(int argc, char** argv){
  ocl_options opt = ocl_parse_args(argc, argv);

  /* printout initial NPB info */
  printf("\n\n NAS Parallel Benchmarks 4.1 IS Benchmark\n\n");
  printf(" Size:  %ld  (class %c)\n", (long)TOTAL_KEYS, CLASS);
  printf(" Iterations:   %d\n", MAX_ITERATIONS);

  if (argc != 4) {
    printf("Usage: %s [--spirv[=file]] <threads per block for the create_seq kernel>\n", argv[0]);
    printf("           <threads per block for the rank kernel>\n");
    printf("           <threads per block for the verify kernel>\n");
    return 1;
  }

  int i, iteration;
  int passed_verification;
  cl_mem key_array_device; 
  cl_mem key_buff1_device; 
  cl_mem key_buff2_device;
  cl_mem index_array_device; 
  cl_mem rank_array_device;
  cl_mem partial_verify_vals_device;
  cl_mem passed_verification_device;
  cl_mem sum_device;
  size_t size_key_array_device; 
  size_t size_key_buff1_device; 
  size_t size_key_buff2_device;
  size_t size_index_array_device; 
  size_t size_rank_array_device;
  size_t size_partial_verify_vals_device;
  size_t size_passed_verification_device;
  size_t size_sum_device;
  int size_shared_data_on_rank_4;
  int size_shared_data_on_rank_5;
  int size_shared_data_on_full_verify_3;
  int threads_per_block_on_create_seq;
  int threads_per_block_on_rank;
  int threads_per_block_on_rank_1;
  int threads_per_block_on_rank_2;
  int threads_per_block_on_rank_3;
  int threads_per_block_on_rank_4;
  int threads_per_block_on_rank_5;
  int threads_per_block_on_rank_6;
  int threads_per_block_on_rank_7;
  int threads_per_block_on_full_verify;
  int threads_per_block_on_full_verify_1;
  int threads_per_block_on_full_verify_2;
  int threads_per_block_on_full_verify_3;
  int blocks_per_grid_on_create_seq;
  int blocks_per_grid_on_rank_1;
  int blocks_per_grid_on_rank_2;
  int blocks_per_grid_on_rank_3;
  int blocks_per_grid_on_rank_4;
  int blocks_per_grid_on_rank_5;
  int blocks_per_grid_on_rank_6;
  int blocks_per_grid_on_rank_7;
  int blocks_per_grid_on_full_verify_1;
  int blocks_per_grid_on_full_verify_2;
  int blocks_per_grid_on_full_verify_3;
  int amount_of_work_on_create_seq;
  int amount_of_work_on_rank_1;
  int amount_of_work_on_rank_2;
  int amount_of_work_on_rank_3;
  int amount_of_work_on_rank_4;
  int amount_of_work_on_rank_5;
  int amount_of_work_on_rank_6;
  int amount_of_work_on_rank_7;
  int amount_of_work_on_full_verify_1;
  int amount_of_work_on_full_verify_2;
  int amount_of_work_on_full_verify_3;

  /* define threads_per_block */
  threads_per_block_on_create_seq = atoi(argv[1]);
  threads_per_block_on_rank = atoi(argv[2]);
  threads_per_block_on_full_verify = atoi(argv[3]);

  /* initialize the verification arrays for a valid class */
  for(i=0; i<TEST_ARRAY_SIZE; i++){
    switch(CLASS){
      case 'S':
        test_index_array[i] = S_test_index_array[i];
        test_rank_array[i]  = S_test_rank_array[i];
        break;
      case 'A':
        test_index_array[i] = A_test_index_array[i];
        test_rank_array[i]  = A_test_rank_array[i];
        break;
      case 'W':
        test_index_array[i] = W_test_index_array[i];
        test_rank_array[i]  = W_test_rank_array[i];
        break;
      case 'B':
        test_index_array[i] = B_test_index_array[i];
        test_rank_array[i]  = B_test_rank_array[i];
        break;
      case 'C':
        test_index_array[i] = C_test_index_array[i];
        test_rank_array[i]  = C_test_rank_array[i];
        break;
      case 'D':
        test_index_array[i] = D_test_index_array[i];
        test_rank_array[i]  = D_test_rank_array[i];
        break;
    };
  }

  threads_per_block_on_rank_1=1;
  threads_per_block_on_rank_2=threads_per_block_on_rank;
  threads_per_block_on_rank_3=threads_per_block_on_rank;
  threads_per_block_on_rank_4=threads_per_block_on_rank;
  threads_per_block_on_rank_5=threads_per_block_on_rank;
  threads_per_block_on_rank_6=threads_per_block_on_rank;
  threads_per_block_on_rank_7=1;
  threads_per_block_on_full_verify_1=threads_per_block_on_full_verify;
  threads_per_block_on_full_verify_2=threads_per_block_on_full_verify;
  threads_per_block_on_full_verify_3=threads_per_block_on_full_verify;

  amount_of_work_on_create_seq=threads_per_block_on_create_seq*threads_per_block_on_create_seq;
  amount_of_work_on_rank_1=1;
  amount_of_work_on_rank_2=MAX_KEY;
  amount_of_work_on_rank_3=NUM_KEYS;
  amount_of_work_on_rank_4=threads_per_block_on_rank_4*threads_per_block_on_rank_4;
  amount_of_work_on_rank_5=threads_per_block_on_rank_5;
  amount_of_work_on_rank_6=threads_per_block_on_rank_6*threads_per_block_on_rank_6;
  amount_of_work_on_rank_7=1;
  amount_of_work_on_full_verify_1=NUM_KEYS;
  amount_of_work_on_full_verify_2=NUM_KEYS;
  amount_of_work_on_full_verify_3=NUM_KEYS;

  blocks_per_grid_on_create_seq=(ceil((double)(amount_of_work_on_create_seq)/(double)(threads_per_block_on_create_seq)));

  blocks_per_grid_on_rank_1=1;

  blocks_per_grid_on_rank_2=(ceil((double)(amount_of_work_on_rank_2)/(double)(threads_per_block_on_rank_2)));

  blocks_per_grid_on_rank_3=(ceil((double)(amount_of_work_on_rank_3)/(double)(threads_per_block_on_rank_3)));

  if(amount_of_work_on_rank_4 > MAX_KEY){amount_of_work_on_rank_4=MAX_KEY;}
  blocks_per_grid_on_rank_4=(ceil((double)(amount_of_work_on_rank_4)/(double)(threads_per_block_on_rank_4)));

  blocks_per_grid_on_rank_5=1;

  if(amount_of_work_on_rank_6 > MAX_KEY){amount_of_work_on_rank_6=MAX_KEY;}
  blocks_per_grid_on_rank_6=(ceil((double)(amount_of_work_on_rank_6)/(double)(threads_per_block_on_rank_6)));

  blocks_per_grid_on_rank_7=1;

  blocks_per_grid_on_full_verify_1=(ceil((double)(amount_of_work_on_full_verify_1)/(double)(threads_per_block_on_full_verify_1)));
  blocks_per_grid_on_full_verify_2=(ceil((double)(amount_of_work_on_full_verify_2)/(double)(threads_per_block_on_full_verify_2)));
  blocks_per_grid_on_full_verify_3=(ceil((double)(amount_of_work_on_full_verify_3)/(double)(threads_per_block_on_full_verify_3)));

  size_key_array_device=SIZE_OF_BUFFERS*sizeof(int); 
  size_key_buff1_device=MAX_KEY*sizeof(int); 
  size_key_buff2_device=SIZE_OF_BUFFERS*sizeof(int);
  size_index_array_device=TEST_ARRAY_SIZE*sizeof(int); 
  size_rank_array_device=TEST_ARRAY_SIZE*sizeof(int);
  size_partial_verify_vals_device=TEST_ARRAY_SIZE*sizeof(int);
  size_passed_verification_device=1*sizeof(int);
  size_sum_device=threads_per_block_on_rank*sizeof(int);
  size_shared_data_on_rank_4=2*threads_per_block_on_rank_4*sizeof(int);
  size_shared_data_on_rank_5=2*threads_per_block_on_rank_5*sizeof(int);
  size_shared_data_on_full_verify_3=threads_per_block_on_full_verify_3*sizeof(int);

  ocl_env env;
  ocl_init(env, opt, "kernels", KERNEL_BUILD_OPTIONS, false, KERNEL_SPIRV_NAME);
  cl_kernel k_create_seq = ocl_kernel(env, "create_seq_gpu_kernel");
  cl_kernel k_rank_1 = ocl_kernel(env, "rank_gpu_kernel_1");
  cl_kernel k_rank_2 = ocl_kernel(env, "rank_gpu_kernel_2");
  cl_kernel k_rank_3 = ocl_kernel(env, "rank_gpu_kernel_3");
  cl_kernel k_rank_4 = ocl_kernel(env, "rank_gpu_kernel_4");
  cl_kernel k_rank_5 = ocl_kernel(env, "rank_gpu_kernel_5");
  cl_kernel k_rank_6 = ocl_kernel(env, "rank_gpu_kernel_6");
  cl_kernel k_rank_7 = ocl_kernel(env, "rank_gpu_kernel_7");
  cl_kernel k_full_verify_1 = ocl_kernel(env, "full_verify_gpu_kernel_1");
  cl_kernel k_full_verify_2 = ocl_kernel(env, "full_verify_gpu_kernel_2");
  cl_kernel k_full_verify_3 = ocl_kernel(env, "full_verify_gpu_kernel_3");

  key_array_device = ocl_buffer(env, CL_MEM_READ_WRITE, size_key_array_device);
  key_buff1_device = ocl_buffer(env, CL_MEM_READ_WRITE, size_key_buff1_device);
  key_buff2_device = ocl_buffer(env, CL_MEM_READ_WRITE, size_key_buff2_device);
  index_array_device = ocl_buffer(env, CL_MEM_READ_WRITE, size_index_array_device);
  rank_array_device = ocl_buffer(env, CL_MEM_READ_WRITE, size_rank_array_device);
  partial_verify_vals_device = ocl_buffer(env, CL_MEM_READ_WRITE, size_partial_verify_vals_device);
  passed_verification_device = ocl_buffer(env, CL_MEM_READ_WRITE, size_passed_verification_device);
  sum_device = ocl_buffer(env, CL_MEM_READ_WRITE, size_sum_device);

  OCL_CHECK(clEnqueueWriteBuffer(env.queue, index_array_device, CL_TRUE, 0, size_index_array_device, test_index_array, 0, NULL, NULL));
  OCL_CHECK(clEnqueueWriteBuffer(env.queue, rank_array_device, CL_TRUE, 0, size_rank_array_device, test_rank_array, 0, NULL, NULL));

  /* generate random number sequence and subsequent keys on all procs */
  ocl_set_args(k_create_seq, key_array_device,
        314159265.00, /* random number gen seed */
        1220703125.00, /* random number gen mult */
        blocks_per_grid_on_create_seq,
        amount_of_work_on_create_seq);
  ocl_launch1(env, k_create_seq, blocks_per_grid_on_create_seq,
    threads_per_block_on_create_seq);

  /* reset verification counter */
  passed_verification = 0;

  OCL_CHECK(clEnqueueWriteBuffer(env.queue, passed_verification_device, CL_TRUE, 0,
             size_passed_verification_device, &passed_verification, 0, NULL, NULL));

  OCL_CHECK(clFinish(env.queue));
  auto start = std::chrono::steady_clock::now();

  for(iteration=1; iteration<=MAX_ITERATIONS; iteration++){
    ocl_set_args(k_rank_1, key_array_device,
          partial_verify_vals_device,
          index_array_device,
          iteration,
          blocks_per_grid_on_rank_1,
          amount_of_work_on_rank_1);
    ocl_launch1(env, k_rank_1, blocks_per_grid_on_rank_1, threads_per_block_on_rank_1);

    ocl_set_args(k_rank_2, key_buff1_device,
          blocks_per_grid_on_rank_2,
          amount_of_work_on_rank_2);
    ocl_launch1(env, k_rank_2, blocks_per_grid_on_rank_2, threads_per_block_on_rank_2);

    ocl_set_args(k_rank_3, key_buff1_device,
          key_array_device,
          blocks_per_grid_on_rank_3,
          amount_of_work_on_rank_3);
    ocl_launch1(env, k_rank_3, blocks_per_grid_on_rank_3, threads_per_block_on_rank_3);

    ocl_set_args(k_rank_4, key_buff1_device,
          key_buff1_device,
          sum_device,
          blocks_per_grid_on_rank_4,
          amount_of_work_on_rank_4,
          ocl_local(size_shared_data_on_rank_4));
    ocl_launch1(env, k_rank_4, blocks_per_grid_on_rank_4, threads_per_block_on_rank_4);

    ocl_set_args(k_rank_5, sum_device,
          sum_device,
          blocks_per_grid_on_rank_5,
          amount_of_work_on_rank_5,
          ocl_local(size_shared_data_on_rank_5));
    ocl_launch1(env, k_rank_5, blocks_per_grid_on_rank_5, threads_per_block_on_rank_5);

    ocl_set_args(k_rank_6, key_buff1_device,
          key_buff1_device,
          sum_device,
          blocks_per_grid_on_rank_6,
          amount_of_work_on_rank_6);
    ocl_launch1(env, k_rank_6, blocks_per_grid_on_rank_6, threads_per_block_on_rank_6);

    ocl_set_args(k_rank_7, partial_verify_vals_device,
          key_buff1_device,
          rank_array_device,
          passed_verification_device,
          iteration,
          blocks_per_grid_on_rank_7,
          amount_of_work_on_rank_7);
    ocl_launch1(env, k_rank_7, blocks_per_grid_on_rank_7, threads_per_block_on_rank_7);
  }

  OCL_CHECK(clFinish(env.queue));
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Average execution time of the rank kernels %f (s)\n",
         (time * 1e-9f) / MAX_ITERATIONS);

  OCL_CHECK(clEnqueueReadBuffer(env.queue, passed_verification_device, CL_TRUE, 0,
             size_passed_verification_device, &passed_verification, 0, NULL, NULL));  

  /* 
   * this tests that keys are in sequence: sorting of last ranked key seq
   * occurs here, but is an untimed operation                             
   */
  cl_mem memory_aux_device;
  int size_aux = amount_of_work_on_full_verify_3/threads_per_block_on_full_verify_3;
  int size_memory_aux=sizeof(int)*size_aux;
  memory_aux_device = ocl_buffer(env, CL_MEM_READ_WRITE, size_memory_aux);  

  /* full_verify_gpu_kernel_1 */
  ocl_set_args(k_full_verify_1, key_array_device,
        key_buff2_device,
        blocks_per_grid_on_full_verify_1,
        amount_of_work_on_full_verify_1);
  ocl_launch1(env, k_full_verify_1, blocks_per_grid_on_full_verify_1, threads_per_block_on_full_verify_1);

  /* full_verify_gpu_kernel_2 */
  ocl_set_args(k_full_verify_2, key_buff2_device,
        key_buff1_device,
        key_array_device,
        blocks_per_grid_on_full_verify_2,
        amount_of_work_on_full_verify_2);
  ocl_launch1(env, k_full_verify_2, blocks_per_grid_on_full_verify_2, threads_per_block_on_full_verify_2);

  /* full_verify_gpu_kernel_3 */
  ocl_set_args(k_full_verify_3, key_array_device,
        memory_aux_device,
        blocks_per_grid_on_full_verify_3,
        amount_of_work_on_full_verify_3,
        ocl_local(size_shared_data_on_full_verify_3));
  ocl_launch1(env, k_full_verify_3, blocks_per_grid_on_full_verify_3, threads_per_block_on_full_verify_3);

  /* reduce on cpu */
  int j = 0;
  int* memory_aux_host=(int*)malloc(size_memory_aux);
  OCL_CHECK(clEnqueueReadBuffer(env.queue, memory_aux_device, CL_TRUE, 0, size_memory_aux, memory_aux_host, 0, NULL, NULL));
  for(i=0; i<size_aux; i++){
    j += memory_aux_host[i];
  }  

  if(j!=0){
    printf( "Full_verify: number of keys out of sort: %ld\n", (long)j );
  }else{
    passed_verification++;
  }

  clReleaseMemObject(memory_aux_device);
  free(memory_aux_host);


  char gpu_config[256];
  char gpu_config_string[2048];
  sprintf(gpu_config, "%5s\t%25s\n", "GPU Kernel", "Threads Per Block");
  strcpy(gpu_config_string, gpu_config);
  sprintf(gpu_config, "%29s\t%25d\n", " create", threads_per_block_on_create_seq);
  strcat(gpu_config_string, gpu_config);
  sprintf(gpu_config, "%29s\t%25d\n", " rank", threads_per_block_on_rank);
  strcat(gpu_config_string, gpu_config);
  sprintf(gpu_config, "%29s\t%25d\n", " verify", threads_per_block_on_full_verify);
  strcat(gpu_config_string, gpu_config);

  /* the final printout  */
  if(passed_verification != 5*MAX_ITERATIONS+1) {passed_verification = 0;}
  printf("%s\n", passed_verification ? "PASS" : "FAIL");

  clReleaseMemObject(key_array_device);
  clReleaseMemObject(key_buff1_device);
  clReleaseMemObject(key_buff2_device);
  clReleaseMemObject(index_array_device);
  clReleaseMemObject(rank_array_device);
  clReleaseMemObject(partial_verify_vals_device);
  clReleaseMemObject(passed_verification_device);
  clReleaseMemObject(sum_device);
  clReleaseKernel(k_create_seq);
  clReleaseKernel(k_rank_1);
  clReleaseKernel(k_rank_2);
  clReleaseKernel(k_rank_3);
  clReleaseKernel(k_rank_4);
  clReleaseKernel(k_rank_5);
  clReleaseKernel(k_rank_6);
  clReleaseKernel(k_rank_7);
  clReleaseKernel(k_full_verify_1);
  clReleaseKernel(k_full_verify_2);
  clReleaseKernel(k_full_verify_3);

  return 0;  
}
