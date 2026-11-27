/******************************************************************************
 * Copyright (c) 2011-2018, NVIDIA CORPORATION.  All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *     * Redistributions of source code must retain the above copyright
 *       notice, this list of conditions and the following disclaimer.
 *     * Redistributions in binary form must reproduce the above copyright
 *       notice, this list of conditions and the following disclaimer in the
 *       documentation and/or other materials provided with the distribution.
 *     * Neither the name of the NVIDIA CORPORATION nor the
 *       names of its contributors may be used to endorse or promote products
 *       derived from this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
 * ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
 * WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL NVIDIA CORPORATION BE LIABLE FOR ANY
 * DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
 * (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
 * LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
 * ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 * (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
 * SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 ******************************************************************************/


// The gmem kernels (histogram_gmem_atomics, histogram_gmem_accum)
// are in kernels.cl, instantiated for each PixelType / ACTIVE_CHANNELS.

template <
    int         ACTIVE_CHANNELS,
    int         NUM_BINS,
    typename    PixelType>
double run_gmem_atomics(
    cl_mem d_image,
    int width,
    int height,
    cl_mem d_hist,
    bool warmup)
{
    enum
    {
        NUM_PARTS = 1024
    };

    //cudaDeviceProp props;
    //cudaGetDeviceProperties(&props, 0);

    size_t block[2] = {32, 4};
    size_t grid[2] = {16, 16};
    int total_blocks = grid[0] * grid[1];

    // allocate partial histogram
    cl_mem d_part_hist = ocl_buffer(g_ocl, CL_MEM_READ_WRITE, total_blocks * NUM_PARTS * sizeof(unsigned int));

    size_t block2 = 128;
    // as in the CUDA version, grid2 is computed from block.x (32), not block2
    size_t grid2 = (3 * NUM_BINS + block[0] - 1) / block[0];

    cl_kernel k_atomics = GetKernel(std::string("histogram_gmem_atomics_") + PixelTypeName<PixelType>::name);
    cl_kernel k_accum = GetKernel("histogram_gmem_accum_" + std::to_string(ACTIVE_CHANNELS));
    ocl_set_args(k_atomics, d_image, (cl_int)width, (cl_int)height, d_part_hist);
    ocl_set_args(k_accum, d_part_hist, (cl_int)total_blocks, d_hist);

    GpuTimer gpu_timer;
    gpu_timer.Start();

    ocl_launch(g_ocl, k_atomics, 2, grid, block);

    ocl_launch1(g_ocl, k_accum, grid2, block2);

    gpu_timer.Stop();
    float elapsed_millis = gpu_timer.ElapsedMillis();

    clReleaseMemObject(d_part_hist);

    return elapsed_millis;
}
