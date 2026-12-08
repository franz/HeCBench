//==============================================================
// Copyright © 2019 Intel Corporation
//
// SPDX-License-Identifier: MIT
// =============================================================

#pragma once

#include <exception>
#include <iomanip>
#include <iostream>
#include "ocl_common.h"

constexpr int row_size = 1080;
constexpr int col_size = 1920;
constexpr int max_iterations = 100;
int repetitions;

#define THREADS_PER_BLOCK_X 16
#define THREADS_PER_BLOCK_Y 16

// define a type of floating-point complex number
typedef struct {
	float real;
	float imag;
} ComplexF;

struct MandelParameters {
  int row_count_;
  int col_count_;
  int max_iterations_;

  MandelParameters(int row_count, int col_count, int max_iterations)
      : row_count_(row_count),
        col_count_(col_count),
        max_iterations_(max_iterations) { }

  int row_count() const { return row_count_; }
  int col_count() const { return col_count_; }
  int max_iterations() const { return max_iterations_; } 

  // scale from 0..row_count to -1.5..0.5
  float ScaleRow(int i) const { return -1.5f + (i * (2.0f / row_count_)); }

  // scale from 0..col_count to -1..1
  float ScaleCol(int i) const { return -1.0f + (i * (2.0f / col_count_)); }

  // mandelbrot set are points that do not diverge within max_iterations
  int Point(const ComplexF& c) const {
    int count = 0;
    ComplexF z = {0, 0};
    for (int i = 0; i < max_iterations_; ++i) {
      auto r = z.real;
      auto im = z.imag;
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
};

class Mandel {
 private:
  MandelParameters p_;
  int *data_;  // [p_.row_count_][p_.col_count_];

 public:

  Mandel(int row_count, int col_count, int max_iterations)
      : p_(row_count, col_count, max_iterations) {
    data_ = new int[ p_.row_count() * p_.col_count() ];
    // -1 marks pixels that have not been computed (checked in Verify)
    for (int i = 0; i < p_.row_count() * p_.col_count(); i++) data_[i] = -1;
  }

  ~Mandel() { delete[] data_; }

  MandelParameters GetParameters() const { return p_; }

  // use only for debugging with small dimensions
  void Print() {
    if (p_.row_count() > 128 || p_.col_count() > 128) {
      std::cout << "No Print() output due to size too large" << std::endl;
      return;
    }
    for (int i = 0; i < p_.row_count(); ++i) {
      for (int j = 0; j < p_.col_count_; ++j) {
        std::cout << std::setw(1) << ((GetValue(i,j) >= p_.max_iterations()) ? "x" : " ");
      }
      std::cout << std::endl;
    }
  }

  // accessors for data and count values
  int *data() const { return data_; }

  // accessors to read a value into the mandelbrot data matrix
  void SetValue(int i, int j, float v) { data_[i * p_.col_count_ + j] = v; }

  // accessors to store a value into the mandelbrot data matrix
  int GetValue(int i, int j) const { return data_[i * p_.col_count_ + j]; }

  // validate the results match
  void Verify(Mandel &m) {
    if ((m.p_.row_count() != p_.row_count_) || (m.p_.col_count() != p_.col_count_)) {
      std::cout << "Fail verification - matrix size is different" << std::endl;
      throw std::runtime_error("Verification failure");
    }

    int diff = 0;
    for (int i = 0; i < p_.row_count(); ++i) {
      for (int j = 0; j < p_.col_count(); ++j) {
        if (GetValue(i,j) < 0) {
          std::cout << "Fail verification - pixel (" << i << ", " << j << ") was not computed" << std::endl;
          throw std::runtime_error("Verification failure");
        }
        if (m.GetValue(i,j) != GetValue(i,j)) 
          diff++;
      }
    }

    // iteration counts near the set boundary are chaotic, so a few pixels
    // may differ (e.g. with FMA contraction); allow at most 1%
    double tolerance = 0.01;
    double ratio = (double)diff / (double)(p_.row_count() * p_.col_count());

#if _DEBUG
    std::cout << "diff: " << diff << std::endl;
    std::cout << "total count: " << p_.row_count() * p_.col_count() << std::endl;
#endif

    if (ratio > tolerance) {
      std::cout << "Fail verification - diff larger than tolerance"<< std::endl;
      throw std::runtime_error("Verification failure");
    }
#if _DEBUG
    std::cout << "Pass verification" << std::endl;
#endif
  }
};

class MandelSerial : public Mandel {
public:
  MandelSerial(int row_count, int col_count, int max_iterations)
    : Mandel(row_count, col_count, max_iterations) { }

  void Evaluate() {
    // iterate over image and compute mandel for each point
    MandelParameters p = GetParameters();

    for (int i = 0; i < p.row_count(); ++i) {
      for (int j = 0; j < p.col_count(); ++j) {
        //auto c = MandelParameters::ComplexF(p.ScaleRow(i), p.ScaleCol(j));
	ComplexF c= {p.ScaleRow(i), p.ScaleCol(j)};
        SetValue(i, j, p.Point(c));
      }
    }
  }
};

// The device code (mandel) is in kernels.cl


class MandelParallel : public Mandel {
private:
  ocl_env &env_;
  cl_kernel k_mandel_;

public:
  MandelParallel(ocl_env &env, int row_count, int col_count, int max_iterations)
    : Mandel(row_count, col_count, max_iterations), env_(env) {
    k_mandel_ = ocl_kernel(env_, "mandel");
  }

  ~MandelParallel() { clReleaseKernel(k_mandel_); }

  double Evaluate() {
    // iterate over image and check if each point is in mandelbrot set
    MandelParameters p = GetParameters();

    const int rows = p.row_count();
    const int cols = p.col_count();

    //buffer<int, 2> data_buf(data(), range<2>(rows, cols));
    cl_mem data_buf = ocl_buffer(env_, CL_MEM_READ_WRITE, rows * cols * sizeof(int));
    OCL_CHECK(clEnqueueWriteBuffer(env_.queue, data_buf, CL_TRUE, 0, rows * cols * sizeof(int),
                                   data(), 0, NULL, NULL));

    cl_mem p_buf = ocl_buffer(env_, CL_MEM_READ_ONLY, sizeof(MandelParameters));
    OCL_CHECK(clEnqueueWriteBuffer(env_.queue, p_buf, CL_TRUE, 0, sizeof(MandelParameters),
                                   &p, 0, NULL, NULL));

    int block_x = (rows + THREADS_PER_BLOCK_X - 1)/THREADS_PER_BLOCK_X;
    int block_y = (cols + THREADS_PER_BLOCK_Y - 1)/THREADS_PER_BLOCK_Y;

    ocl_set_args(k_mandel_, data_buf, p_buf, rows, cols);
    const size_t grid[2] = {(size_t)block_x, (size_t)block_y};
    const size_t block[2] = {THREADS_PER_BLOCK_X, THREADS_PER_BLOCK_Y};

    OCL_CHECK(clFinish(env_.queue));
    common::MyTimer t_ker;

    ocl_launch(env_, k_mandel_, 2, grid, block);

    OCL_CHECK(clFinish(env_.queue));
    common::Duration kernel_time = t_ker.elapsed();

    OCL_CHECK(clEnqueueReadBuffer(env_.queue, data_buf, CL_TRUE, 0, rows * cols * sizeof(int),
                                  data(), 0, NULL, NULL));

    clReleaseMemObject(data_buf);
    clReleaseMemObject(p_buf);
    
    return kernel_time.count();
  }
};
