/*
 * Copyright (c) 2021, NVIDIA CORPORATION.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// OpenCL C port of perplexity-cuda/main.cu
// (sigmas_kernel<value_idx = int, value_t = float>)

// Find the best Gaussian bandwidth for each row in the dataset 
__kernel
void sigmas_kernel(__global const float* restrict distances,
                   __global       float* restrict P,
                   const float perplexity,
                   const float desired_entropy,
                   const int epochs,
                   const float tol,
                   const int n,
                   const int k)
{
  // For every item in row
  const int i = get_global_id(0);
  if (i >= n) return;

  float beta_min = -INFINITY, beta_max = INFINITY;
  float beta = 1;
  const int ik = i * k;
  int step;

  for (step = 0; step < epochs; step++) {
    float sum_Pi = FLT_EPSILON;

    // Exponentiate to get Gaussian
    for (int j = 0; j < k; j++) {
      P[ik + j] = native_exp(-distances[ik + j] * beta);
      sum_Pi += P[ik + j];
    }

    // Normalize
    float sum_disti_Pi = 0;
    const float div    = native_divide(1.0f, sum_Pi);
    for (int j = 0; j < k; j++) {
      P[ik + j] *= div;
      sum_disti_Pi += distances[ik + j] * P[ik + j];
    }

    const float entropy      = native_log(sum_Pi) + beta * sum_disti_Pi;
    const float entropy_diff = entropy - desired_entropy;
    if (fabs(entropy_diff) <= tol) {
      break;
    }

    // Bisection search
    if (entropy_diff > 0) {
      beta_min = beta;
      if (isinf(beta_max))
        beta *= 2.0f;
      else
        beta = (beta + beta_max) * 0.5f;
    } else {
      beta_max = beta;
      if (isinf(beta_min))
        beta *= 0.5f;
      else
        beta = (beta + beta_min) * 0.5f;
    }
  }
}
