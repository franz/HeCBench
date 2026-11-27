/* This code is provided as supplementary material for the book
   chapter "Exploiting graphics processing units for computational
   biology and bioinformatics," by Payne, Sinnott-Armstrong, and
   Moore, to appear in "The Handbook of Research on Computational and
   Systems Biology: Interdisciplinary applications," by IGI Global.
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/time.h>
#include "ocl_common.h"

#define INSTANCES 224   /* # of instances */
#define ATTRIBUTES 4096 /* # of attributes */
#define THREADS 128    /* # of threads per block */

/* CPU implementation */
void CPU(int * data, int * distance) {
  /* compare all pairs of instances, accessing the attributes in
     row-major order */
#pragma omp parallel for collapse(2)
  for (int i = 0; i < INSTANCES; i++) {
    for (int j = 0; j < INSTANCES; j++) {
      for (int k = 0; k < ATTRIBUTES; k++) {
        distance[i + INSTANCES * j] += 
          (data[i * ATTRIBUTES + k] != data[j * ATTRIBUTES + k]);
      }
    }
  }
}


int main(int argc, char **argv) {

  ocl_options opt = ocl_parse_args(argc, argv);

  if (argc != 2) {
    printf("Usage: %s [--spirv[=file]] <iterations>\n", argv[0]);
    return 1;
  }
  
  const int iterations = atoi(argv[1]);

  /* host data */
  int *data; 
  char *data_char;
  int *cpu_distance; 
  int *gpu_distance; 

  /* device data */
  cl_mem data_char_device;
  cl_mem distance_device; 

  /* block and grid dimensions */
  size_t dimBlock[2]; 
  size_t dimGrid[2]; 

  /* used to time CPU and GPU implementations */
  double start_cpu, stop_cpu;
  double start_gpu, stop_gpu;
  float elapsedTime; 
  struct timeval tp;
  struct timezone tzp;
  /* verification result */ 
  int status;

  /* seed RNG */
  srand(2);

  /* allocate host memory */
  data = (int *)malloc(INSTANCES * ATTRIBUTES * sizeof(int));
  data_char = (char *)malloc(INSTANCES * ATTRIBUTES * sizeof(char));
  cpu_distance = (int *)malloc(INSTANCES * INSTANCES * sizeof(int));
  gpu_distance = (int *)malloc(INSTANCES * INSTANCES * sizeof(int));

  /* randomly initialize host data */
#pragma omp parallel for collapse(2)
  for (int i = 0; i < ATTRIBUTES; i++) {
    for (int j = 0; j < INSTANCES; j++) {
      data[i + ATTRIBUTES * j] = data_char[i + ATTRIBUTES * j] = random() % 3;
    }
  }

  ocl_env env;
  ocl_init(env, opt);
  cl_kernel k_register = ocl_kernel(env, "GPUregister");
  cl_kernel k_shared = ocl_kernel(env, "GPUshared");

  /* allocate GPU memory */
  data_char_device = ocl_buffer(env, CL_MEM_READ_WRITE,
      INSTANCES * ATTRIBUTES * sizeof(char));

  distance_device = ocl_buffer(env, CL_MEM_READ_WRITE,
      INSTANCES * INSTANCES * sizeof(int));

  OCL_CHECK(clEnqueueWriteBuffer(env.queue, data_char_device, CL_TRUE, 0,
      INSTANCES * ATTRIBUTES * sizeof(char), data_char, 0, NULL, NULL));

  /* specify grid and block dimensions */
  dimBlock[0] = THREADS; 
  dimBlock[1] = 1; 
  dimGrid[0] = INSTANCES;
  dimGrid[1] = INSTANCES;

  ocl_set_args(k_register, data_char_device, distance_device);
  ocl_set_args(k_shared, data_char_device, distance_device);


  /* CPU */
  bzero(cpu_distance,INSTANCES*INSTANCES*sizeof(int));
  gettimeofday(&tp, &tzp);
  start_cpu = tp.tv_sec*1000000+tp.tv_usec;
  CPU(data, cpu_distance);
  gettimeofday(&tp, &tzp);
  stop_cpu = tp.tv_sec*1000000+tp.tv_usec;
  elapsedTime = stop_cpu - start_cpu;
  printf("CPU time: %f (us)\n",elapsedTime);

  elapsedTime = 0; 
  for (int n = 0; n < iterations; n++) {
    /* register GPU kernel */
    bzero(gpu_distance,INSTANCES*INSTANCES*sizeof(int));
    OCL_CHECK(clEnqueueWriteBuffer(env.queue, distance_device, CL_TRUE, 0,
               INSTANCES * INSTANCES * sizeof(int), gpu_distance, 0, NULL, NULL));

    gettimeofday(&tp, &tzp);
    start_gpu = tp.tv_sec*1000000+tp.tv_usec;

    ocl_launch(env, k_register, 2, dimGrid, dimBlock);
    OCL_CHECK(clFinish(env.queue));

    gettimeofday(&tp, &tzp);
    stop_gpu = tp.tv_sec*1000000+tp.tv_usec;
    elapsedTime += stop_gpu - start_gpu;

    OCL_CHECK(clEnqueueReadBuffer(env.queue, distance_device, CL_TRUE, 0,
               INSTANCES * INSTANCES * sizeof(int), gpu_distance, 0, NULL, NULL));
  }

  printf("Average kernel execution time (w/o shared memory): %f (us)\n", elapsedTime / iterations);
  status = memcmp(cpu_distance, gpu_distance, INSTANCES * INSTANCES * sizeof(int));
  if (status != 0) printf("FAIL\n");
  else printf("PASS\n");

  elapsedTime = 0; 
  for (int n = 0; n < iterations; n++) {
    /* shared memory GPU kernel */
    bzero(gpu_distance,INSTANCES*INSTANCES*sizeof(int));
    OCL_CHECK(clEnqueueWriteBuffer(env.queue, distance_device, CL_TRUE, 0,
               INSTANCES * INSTANCES * sizeof(int), gpu_distance, 0, NULL, NULL));

    gettimeofday(&tp, &tzp);
    start_gpu = tp.tv_sec*1000000+tp.tv_usec;

    ocl_launch(env, k_shared, 2, dimGrid, dimBlock);
    OCL_CHECK(clFinish(env.queue));

    gettimeofday(&tp, &tzp);
    stop_gpu = tp.tv_sec*1000000+tp.tv_usec;
    elapsedTime += stop_gpu - start_gpu;

    OCL_CHECK(clEnqueueReadBuffer(env.queue, distance_device, CL_TRUE, 0,
               INSTANCES * INSTANCES * sizeof(int), gpu_distance, 0, NULL, NULL));
  }

  printf("Average kernel execution time (w/ shared memory): %f (us)\n", elapsedTime / iterations);
  status = memcmp(cpu_distance, gpu_distance, INSTANCES * INSTANCES * sizeof(int));
  if (status != 0) printf("FAIL\n");
  else printf("PASS\n");

  free(cpu_distance);
  free(gpu_distance);
  free(data);
  free(data_char);
  clReleaseMemObject(data_char_device);
  clReleaseMemObject(distance_device);
  clReleaseKernel(k_register);
  clReleaseKernel(k_shared);

  return status;
}
