#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <chrono>
#include "ocl_common.h"

typedef float DTYPE;

int main(int argc, char** argv)
{
  ocl_options opt = ocl_parse_args(argc, argv);

  if (argc != 5) {
    printf("Usage: %s [--spirv[=file]] <image width> <image height> <image count> <repeat>\n", argv[0]);
    return 1;
  }
  int i_img_width  = atoi(argv[1]);  
  int i_img_height = atoi(argv[2]);

  if (i_img_width % 16 != 0 || i_img_height % 16 != 0) {
    printf("image dimension is a multiple of 16\n");
    return 1;
  }

  int i_img_count = atoi(argv[3]);
  int repeat = atoi(argv[4]);

  int Hstride=2, Vstride=2;
  int o_img_width  = i_img_width/Hstride;
  int o_img_height = i_img_height/Vstride;

  printf("input image width %d Hstride %d\n", i_img_width, Hstride);
  printf("input image height %d Vstride %d\n", i_img_height, Vstride);
  printf("output image width %d\n", o_img_width);
  printf("output image height %d\n", o_img_height);

  // Generate random values for each image
  int size_image = i_img_width*i_img_height;
  size_t mem_size_image = sizeof(DTYPE) * size_image;
  DTYPE *h_image  = (DTYPE*)malloc(mem_size_image * i_img_count);

  srand(2);

  for(int j=0;j<i_img_count;j++) {
    for(int i=0;i<size_image;i++) {
      h_image[(j*size_image)+i] = rand()%256 / (DTYPE)255;
    }
  }

  // host and device results
  int size_output = o_img_width * o_img_height;
  size_t mem_size_output = sizeof(DTYPE) * size_output;
  DTYPE* h_output = (DTYPE*) malloc(mem_size_output*i_img_count);
  DTYPE* d_output = (DTYPE*) malloc(mem_size_output*i_img_count);

  ocl_env env;
  ocl_init(env, opt);
  cl_kernel k_maxpool3d = ocl_kernel(env, "maxpool3d");

  // Create the input and output arrays in device memory 
  cl_mem d_image = ocl_buffer(env, CL_MEM_READ_WRITE, mem_size_image*i_img_count);
  OCL_CHECK(clEnqueueWriteBuffer(env.queue, d_image, CL_TRUE, 0, mem_size_image*i_img_count,
                                 h_image, 0, NULL, NULL));

  cl_mem d_result = ocl_buffer(env, CL_MEM_READ_WRITE, mem_size_output*i_img_count);

  // assume output image dimensions are multiple of 16
  size_t block_dim[3] = {16, 16, 1};
  size_t grid_dim[3] = {(size_t)o_img_width/16, (size_t)o_img_height/16, (size_t)i_img_count};

  // filter size same as stride size
  const int pool_width  = Hstride;
  const int pool_height = Vstride;

  ocl_set_args(k_maxpool3d, d_image, d_result, Hstride, Vstride,
    pool_width, pool_height, i_img_width, i_img_height, o_img_width, o_img_height);

  OCL_CHECK(clFinish(env.queue));
  auto start = std::chrono::steady_clock::now();

  for (int n = 0; n < repeat; n++) {
    ocl_launch(env, k_maxpool3d, 3, grid_dim, block_dim);
  }

  OCL_CHECK(clFinish(env.queue));
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Average kernel execution time: %f (s)\n", (time * 1e-9f) / repeat);

  // verification using the CPU results
  OCL_CHECK(clEnqueueReadBuffer(env.queue, d_result, CL_TRUE, 0, mem_size_output*i_img_count,
                                d_output, 0, NULL, NULL));

  for (int z = 0; z < i_img_count; z++) {
    for (int y = 0; y < o_img_height; y++) {
      for (int x = 0; x < o_img_width; x++) {
        const int xidx = Hstride*x;
        const int yidx = Vstride*y;
        DTYPE maxval = (DTYPE)0;
        for (int r = 0; r < pool_height; r++) 
        { 
          const int idxIntmp = ((z*i_img_height + yidx + r) * i_img_width) + xidx;
          for(int c = 0; c < pool_width; c++)
          {
            const int idxIn = idxIntmp + c;
            maxval = fmaxf(maxval,h_image[idxIn]);
          }
        }
        h_output[(((z*o_img_height)+y)*o_img_width)+x] = maxval;
      }
    }
  }

  int status = memcmp(h_output, d_output, sizeof(DTYPE)*i_img_count*o_img_width*o_img_height);
  printf("%s\n", (status == 0) ? "PASS" : "FAIL");

  free(h_image);
  free(h_output);
  free(d_output);
  clReleaseMemObject(d_image);
  clReleaseMemObject(d_result);
  clReleaseKernel(k_maxpool3d);
  return status;
}
