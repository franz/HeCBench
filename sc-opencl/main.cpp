/*
 * Copyright (c) 2016 University of Cordoba and University of Illinois
 * All rights reserved.
 *
 * Developed by:    IMPACT Research Group
 *                  University of Cordoba and University of Illinois
 *                  http://impact.crhc.illinois.edu/
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * with the Software without restriction, including without limitation the 
 * rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
 * sell copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 *      > Redistributions of source code must retain the above copyright notice,
 *        this list of conditions and the following disclaimers.
 *      > Redistributions in binary form must reproduce the above copyright
 *        notice, this list of conditions and the following disclaimers in the
 *        documentation and/or other materials provided with the distribution.
 *      > Neither the names of IMPACT Research Group, University of Cordoba, 
 *        University of Illinois nor the names of its contributors may be used 
 *        to endorse or promote products derived from this Software without 
 *        specific prior written permission.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE 
 * CONTRIBUTORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS WITH
 * THE SOFTWARE.
 *
 */

#include <string.h>
#include <unistd.h>
#include <thread>
#include <assert.h>
#include <chrono>
#include <algorithm>
#include "ocl_common.h"

#include "kernel.h"
#include "support/setup.h"
#include "support/common.h"
#include "support/verify.h"

// Only the default build (static partitioning) is ported: with
// DYNAMIC_PARTITION the CUDA version shares managed memory between host
// threads and the device (cudaMallocManaged + atomicAdd_system), which
// would need fine-grained SVM with atomics in OpenCL.
#ifdef DYNAMIC_PARTITION
#error "DYNAMIC_PARTITION is not supported by the OpenCL version"
#endif

// Params ---------------------------------------------------------------------
struct Params {

    int   device;
    int   n_gpu_threads;
    int   n_gpu_blocks;
    int   n_threads;
    int   n_warmup;
    int   n_reps;
    float alpha;
    int   in_size;
    int   compaction_factor;
    int   remove_value;

    Params(int argc, char **argv) {
        n_gpu_threads     = 256;
        n_gpu_blocks      = 1024;
        n_threads         = 4;
        n_warmup          = 5;
        n_reps            = 100;
        alpha             = 0.1;
        in_size           = 8388608;
        compaction_factor = 50;
        remove_value      = 0;
        int opt;
        while((opt = getopt(argc, argv, "hi:g:t:w:r:a:n:c:")) >= 0) {
            switch(opt) {
            case 'h':
                usage();
                exit(0);
                break;
            case 'i': n_gpu_threads     = atoi(optarg); break;
            case 'g': n_gpu_blocks      = atoi(optarg); break;
            case 't': n_threads         = atoi(optarg); break;
            case 'w': n_warmup          = atoi(optarg); break;
            case 'r': n_reps            = atoi(optarg); break;
            case 'a': alpha             = atof(optarg); break;
            case 'n': in_size           = atoi(optarg); break;
            case 'c': compaction_factor = atoi(optarg); break;
            default:
                fprintf(stderr, "\nUnrecognized option!\n");
                usage();
                exit(0);
            }
        }
        if(alpha == 0.0) {
            assert(n_gpu_threads > 0 && "Invalid # of device threads!");
            assert(n_gpu_blocks > 0 && "Invalid # of device blocks!");
        } else if(alpha == 1.0) {
            assert(n_threads > 0 && "Invalid # of host threads!");
        } else if(alpha > 0.0 && alpha < 1.0) {
            assert(n_gpu_threads > 0 && "Invalid # of device threads!");
            assert(n_gpu_blocks > 0 && "Invalid # of device blocks!");
            assert(n_threads > 0 && "Invalid # of host threads!");
        } else {
#ifdef DYNAMIC_PARTITION
            assert((n_gpu_threads > 0 && n_gpu_blocks > 0 || n_threads > 0) && "Invalid # of host + device workers!");
#else
            assert(0 && "Illegal value for -a");
#endif
        }
    }

    void usage() {
        fprintf(stderr,
                "\nUsage:  ./sc [--spirv[=file]] [options]"
                "\n"
                "\nGeneral options:"
                "\n    -h        help"
                "\n    -i <I>    # of device threads per block (default=256)"
                "\n    -g <G>    # of device blocks (default=1024)"
                "\n    -t <T>    # of host threads (default=4)"
                "\n    -w <W>    # of untimed warmup iterations (default=5)"
                "\n    -r <R>    # of timed repetition iterations (default=100)"
                "\n"
                "\nData-partitioning-specific options:"
                "\n    -a <A>    fraction of input elements to process on host (default=0.1)"
#ifdef DYNAMIC_PARTITION
                "\n              NOTE: Dynamic partitioning used when <A> is not between 0.0 and 1.0"
#else
                "\n              NOTE: <A> must be between 0.0 and 1.0"
#endif
                "\n"
                "\nBenchmark-specific options:"
                "\n    -n <N>    input size (default=8388608)"
                "\n    -c <C>    compaction factor (default=50)"
                "\n");
    }
};

// Input Data -----------------------------------------------------------------
void read_input(T *input, const Params &p) {

    // Initialize the host input vectors
    srand(123);
    for(int i = 0; i < p.in_size; i++) {
        input[i] = (T)p.remove_value;
    }
    int M = (p.in_size * p.compaction_factor) / 100;
    int m = M;
    while(m > 0) {
        int x = (int)(p.in_size * (((float)rand() / (float)RAND_MAX)));
        if(x < p.in_size)
            if(input[x] == p.remove_value) {
                input[x] = (T)(x + 2);
                m--;
            }
    }
}

int main(int argc, char **argv) {

    ocl_options opt = ocl_parse_args(argc, argv);

    const Params p(argc, argv);

    ocl_env env;
    ocl_init(env, opt);
    cl_kernel k_sc = ocl_kernel(env, "StreamCompaction");

    // Allocate buffers
    const int n_tasks     = divceil(p.in_size, p.n_gpu_threads * REGS);
    const int n_tasks_cpu = n_tasks * p.alpha;
    const int n_tasks_gpu = n_tasks - n_tasks_cpu;
    const int n_flags     = n_tasks + 1;
    T *    h_in_out = (T *)malloc(n_tasks * p.n_gpu_threads * REGS * sizeof(T));
    // (with -a 1.0 the CUDA version allocates 0 bytes, which OpenCL does
    // not allow, so at least one element is allocated)
    cl_mem d_in_out = ocl_buffer(env, CL_MEM_READ_WRITE, std::max(n_tasks_gpu * p.n_gpu_threads * REGS, 1) * sizeof(T));
    std::atomic_int *h_flags = (std::atomic_int *)malloc(n_flags * sizeof(std::atomic_int));
    cl_mem d_flags = ocl_buffer(env, CL_MEM_READ_WRITE, n_flags * sizeof(int));
    ALLOC_ERR(h_in_out, h_flags);

    T *h_in_backup = (T *)malloc(p.in_size * sizeof(T));
    ALLOC_ERR(h_in_backup);

    // Initialize
    const int max_gpu_threads = 256;
    read_input(h_in_out, p);
    h_flags[0]           = 1;
    h_flags[n_tasks_cpu] = 1;
    memcpy(h_in_backup, h_in_out, p.in_size * sizeof(T)); // Backup for reuse across iterations

    // Copy to device (zero-size copies are not allowed in OpenCL)
    if(n_tasks_gpu > 0)
        OCL_CHECK(clEnqueueWriteBuffer(env.queue, d_in_out, CL_TRUE, 0, n_tasks_gpu * p.n_gpu_threads * REGS * sizeof(T), h_in_out + n_tasks_cpu * p.n_gpu_threads * REGS, 0, NULL, NULL));
    OCL_CHECK(clEnqueueWriteBuffer(env.queue, d_flags, CL_TRUE, 0, n_flags * sizeof(int), h_flags, 0, NULL, NULL));

    auto start = std::chrono::steady_clock::now();

    // Loop over main kernel
    for(int rep = 0; rep < p.n_warmup + p.n_reps; rep++) {

        // Reset
        memcpy(h_in_out, h_in_backup, p.in_size * sizeof(T));
        memset((void *)h_flags, 0, n_flags * sizeof(std::atomic_int)); // (void *): silences -Wclass-memaccess
        h_flags[0]           = 1;
        h_flags[n_tasks_cpu] = 1;
        if(n_tasks_gpu > 0)
            OCL_CHECK(clEnqueueWriteBuffer(env.queue, d_in_out, CL_TRUE, 0, n_tasks_gpu * p.n_gpu_threads * REGS * sizeof(T), h_in_out + n_tasks_cpu * p.n_gpu_threads * REGS, 0, NULL, NULL));
        OCL_CHECK(clEnqueueWriteBuffer(env.queue, d_flags, CL_TRUE, 0, n_flags * sizeof(int), h_flags, 0, NULL, NULL));

        // Kernel launch
        if(p.n_gpu_blocks > 0) {
            assert(p.n_gpu_threads <= max_gpu_threads && 
                "The thread block size is greater than the maximum thread block size that can be used on this device");
            ocl_set_args(k_sc, p.in_size, (cl_int)p.remove_value, n_tasks, p.alpha,
                d_in_out, d_in_out, d_flags,
                ocl_local(p.n_gpu_threads * sizeof(int) + sizeof(int)));
            ocl_launch1(env, k_sc, p.n_gpu_blocks, p.n_gpu_threads);
            // submit now, so that the device runs concurrently with the CPU threads
            OCL_CHECK(clFlush(env.queue));
        }

        // Launch CPU threads
        std::thread main_thread(run_cpu_threads, h_in_out, h_in_out, h_flags, p.in_size, p.remove_value, p.n_threads,
            p.n_gpu_threads, n_tasks, p.alpha
            );

        OCL_CHECK(clFinish(env.queue));
        main_thread.join();
    }

    auto end = std::chrono::steady_clock::now();
    auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    printf("Total stream compaction time for %d iterations: %f (ms)\n", p.n_reps + p.n_warmup, time * 1e-6f);

    // Copy back
    if(p.alpha < 1.0) {
        int offset = n_tasks_cpu == 0 ? 1 : 2;
        OCL_CHECK(clEnqueueReadBuffer(env.queue, d_in_out, CL_TRUE, 0, n_tasks_gpu * p.n_gpu_threads * REGS * sizeof(T), h_in_out + h_flags[n_tasks_cpu] - offset, 0, NULL, NULL));
    }

    // Verify answer
    verify(h_in_out, h_in_backup, p.in_size, p.remove_value,
           (p.in_size * p.compaction_factor) / 100);

    // Free memory
    free(h_in_out);
    free(h_flags);
    clReleaseMemObject(d_in_out);
    clReleaseMemObject(d_flags);
    clReleaseKernel(k_sc);

    free(h_in_backup);

    return 0;
}
