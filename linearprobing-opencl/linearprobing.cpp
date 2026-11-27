#include <stdio.h>
#include <stdint.h>
#include <vector>
#include <chrono>
#include "linearprobing.h"

// The device code (hash, k_hashtable_insert, k_hashtable_delete,
// k_iterate_hashtable) is in kernels.cl

double insert_hashtable(ocl_env &env, cl_mem pHashTable, cl_mem kvs, uint32_t num_kvs)
{
  cl_kernel k_insert = ocl_kernel(env, "k_hashtable_insert");
  ocl_set_args(k_insert, pHashTable, kvs, (cl_uint)num_kvs);

  // Insert all the keys into the hash table
  const int threadblocksize = 256;
  int gridsize = ((uint32_t)num_kvs + threadblocksize - 1) / threadblocksize;

  OCL_CHECK(clFinish(env.queue));
  auto start = std::chrono::steady_clock::now();

  ocl_launch1(env, k_insert, gridsize, threadblocksize);

  OCL_CHECK(clFinish(env.queue));
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();

  clReleaseKernel(k_insert);
  return time;
}

double delete_hashtable(ocl_env &env, cl_mem pHashTable, cl_mem kvs, uint32_t num_kvs)
{
  cl_kernel k_delete = ocl_kernel(env, "k_hashtable_delete");
  ocl_set_args(k_delete, pHashTable, kvs, (cl_uint)num_kvs);

  // Insert all the keys into the hash table
  const int threadblocksize = 256;
  int gridsize = ((uint32_t)num_kvs + threadblocksize - 1) / threadblocksize;

  OCL_CHECK(clFinish(env.queue));
  auto start = std::chrono::steady_clock::now();

  ocl_launch1(env, k_delete, gridsize, threadblocksize);

  OCL_CHECK(clFinish(env.queue));
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();

  clReleaseKernel(k_delete);
  return time;
}

std::vector<KeyValue> iterate_hashtable(ocl_env &env, cl_mem pHashTable)
{
  cl_mem device_num_kvs = ocl_buffer(env, CL_MEM_READ_WRITE, sizeof(uint32_t));
  const cl_uint zero = 0;
  OCL_CHECK(clEnqueueFillBuffer(env.queue, device_num_kvs, &zero, sizeof(zero), 0,
                                sizeof(uint32_t), 0, NULL, NULL));

  cl_mem device_kvs = ocl_buffer(env, CL_MEM_READ_WRITE, sizeof(KeyValue) * kNumKeyValues);

  cl_kernel k_iterate = ocl_kernel(env, "k_iterate_hashtable");
  ocl_set_args(k_iterate, pHashTable, device_kvs, device_num_kvs);

  const int threadblocksize = 256;
  int gridsize = (kHashTableCapacity + threadblocksize - 1) / threadblocksize;

  OCL_CHECK(clFinish(env.queue));
  auto start = std::chrono::steady_clock::now();

  ocl_launch1(env, k_iterate, gridsize, threadblocksize);

  OCL_CHECK(clFinish(env.queue));
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Kernel execution time (iterate): %f (s)\n", time * 1e-9f);

  uint32_t num_kvs;
  OCL_CHECK(clEnqueueReadBuffer(env.queue, device_num_kvs, CL_TRUE, 0, sizeof(uint32_t),
                                &num_kvs, 0, NULL, NULL));

  std::vector<KeyValue> kvs;
  kvs.resize(num_kvs);

  if (num_kvs > 0)
    OCL_CHECK(clEnqueueReadBuffer(env.queue, device_kvs, CL_TRUE, 0, sizeof(KeyValue) * num_kvs,
                                  kvs.data(), 0, NULL, NULL));

  clReleaseKernel(k_iterate);
  clReleaseMemObject(device_kvs);
  clReleaseMemObject(device_num_kvs);

  return kvs;
}
