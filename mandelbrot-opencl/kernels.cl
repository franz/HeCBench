// OpenCL C port of the mandel kernel in mandelbrot-cuda/mandel.hpp
//==============================================================
// Copyright © 2019 Intel Corporation
//
// SPDX-License-Identifier: MIT
// =============================================================

// define a type of floating-point complex number
typedef struct {
  float real;
  float imag;
} ComplexF;

// same layout as struct MandelParameters in mandel.hpp
typedef struct {
  int row_count_;
  int col_count_;
  int max_iterations_;
} MandelParameters;

// scale from 0..row_count to -1.5..0.5
float ScaleRow(__global const MandelParameters* p, int i) {
  return -1.5f + (i * (2.0f / p->row_count_));
}

// scale from 0..col_count to -1..1
float ScaleCol(__global const MandelParameters* p, int i) {
  return -1.0f + (i * (2.0f / p->col_count_));
}

// mandelbrot set are points that do not diverge within max_iterations
int Point(__global const MandelParameters* p, const ComplexF c) {
  int count = 0;
  ComplexF z = {0, 0};
  for (int i = 0; i < p->max_iterations_; ++i) {
    float r = z.real;
    float im = z.imag;
    // leave loop if diverging
    if (((r * r) + (im * im)) >= 4.0f) {
      break;
    }
    //z = z * z + c;
    z.real = r*r-im*im + c.real;
    z.imag = 2*r*im + c.imag;

    count++;
  }
  return count;
}

__kernel
void mandel(__global int* b, __global const MandelParameters* p, const int rows, const int cols) {
  int i = get_global_id(0);
  int j = get_global_id(1);
  if (i < rows && j < cols) {
    ComplexF c = {ScaleRow(p, i), ScaleCol(p, j)};
    b[i * cols + j] = Point(p, c);
  }
}
