// OpenCL C port of nll_loss_forward_reduce2d_kernel in nlll-cuda/main.cu
//
// The CUDA template is instantiated as
//   <scalar_t = float, accscalar_t = float, index_t = int, NLL_LOSS_THREADS>
// with NLL_LOSS_THREADS = 64, 128, 256, 512, 1024; each instantiation is a
// separate kernel nll_loss_forward_reduce2d_kernel_<NLL_LOSS_THREADS>.

typedef float scalar_t;
typedef float accscalar_t;
typedef int index_t;

static void nll_loss_forward_reduce2d(
    __local accscalar_t* sm_inputs,
    __local accscalar_t* acc_weight,
    const int NLL_LOSS_THREADS,
    __global scalar_t* restrict output,
    __global scalar_t* restrict total_weight,
    __global const scalar_t* restrict input,
    __global const index_t*  restrict target,
    __global const scalar_t* restrict weights,
    int size_average,
    long nframe,
    long kdim,
    long ignore_index)
{
  int tid = get_local_id(0);
  sm_inputs[tid] = (accscalar_t)0;
  acc_weight[tid] = (accscalar_t)0;

  for (int i = tid; i < nframe; i += NLL_LOSS_THREADS) {
    index_t t = target[i];
    if (t != ignore_index) {
      scalar_t cur_weight =
          weights != 0 ? weights[t] : (scalar_t)1;
      sm_inputs[tid] -= input[i * kdim + t] * cur_weight;
      acc_weight[tid] += cur_weight;
    }
  }

  barrier(CLK_LOCAL_MEM_FENCE);

  if (tid == 0) {
    accscalar_t output_acc = 0;
    accscalar_t total_weight_acc = 0;
    for (int i = 0; i < NLL_LOSS_THREADS; ++i) {
      output_acc += sm_inputs[i];
      total_weight_acc += acc_weight[i];
    }
    *total_weight = (scalar_t)total_weight_acc;
    if (size_average) {
      *output = (scalar_t)(output_acc / total_weight_acc);
    } else {
      *output = (scalar_t)output_acc;
    }
  }
}

#define NLL_LOSS_KERNEL(N)                                                 \
__kernel                                                                   \
void nll_loss_forward_reduce2d_kernel_##N(                                 \
    __global scalar_t* restrict output,                                    \
    __global scalar_t* restrict total_weight,                              \
    __global const scalar_t* restrict input,                               \
    __global const index_t*  restrict target,                              \
    __global const scalar_t* restrict weights,                             \
    int size_average,                                                      \
    long nframe,                                                           \
    long kdim,                                                             \
    long ignore_index)                                                     \
{                                                                          \
  __local accscalar_t sm_inputs[N], acc_weight[N];                         \
  nll_loss_forward_reduce2d(sm_inputs, acc_weight, N, output,              \
                            total_weight, input, target, weights,          \
                            size_average, nframe, kdim, ignore_index);     \
}

NLL_LOSS_KERNEL(64)
NLL_LOSS_KERNEL(128)
NLL_LOSS_KERNEL(256)
NLL_LOSS_KERNEL(512)
NLL_LOSS_KERNEL(1024)
