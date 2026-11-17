#!/bin/bash

HIP=0
SYCL=1

LEVEL0=0
OPENCL=1

REPEATS=4

export CHIP_L0_COLLECT_EVENTS_TIMEOUT=5
export CHIP_L0_IMM_CMD_LISTS=1
# export CHIP_DUMP_SPIRV=1
# export SYCL_DUMP_IMAGES=1

for D in $(echo *-hip *-sycl); do
  mkdir -p $D/l0_cache
done

export CHIP_LAZY_JIT=0
export CHIP_DEVICE_TYPE=gpu
export CHIP_LOGLEVEL=crit

# -------------------

if [ $OPENCL -ne 0 ]; then

  unset CHIP_PLATFORM
  export CHIP_BE=opencl

  ./scripts/autohecbench.py --warmup true --repeat ${REPEATS}  --extra-compile-flags="-ffp-model=precise" -o test_FULL_${REPEATS}_x_hip_strict_oclBE.csv hip
fi

# -------------------

if [ $LEVEL0 -ne 0 ]; then

  unset CHIP_PLATFORM
  export CHIP_BE=level0

  ./scripts/autohecbench.py --warmup true --repeat ${REPEATS}  --extra-compile-flags="-ffp-model=precise" -o test_FULL_${REPEATS}_x_hip_strict_l0BE.csv hip
fi

#############################################

source /opt/intel/oneapi/setvars.sh
export SYCL_CACHE_PERSISTENT=1
export SYCL_CACHE_DIR=/tmp/SYCL_CACHE
export SYCL_EAGER_INIT=1


if [ $OPENCL -ne 0 ]; then
  # export SYCL_DEVICE_FILTER=opencl:gpu
  export ONEAPI_DEVICE_SELECTOR=opencl:gpu
  sycl-ls
  sleep 5
  ./scripts/autohecbench.py --warmup true --repeat ${REPEATS} --extra-compile-flags="-fp-model=precise -fno-sycl-instrument-device-code" -o test_FULL_${REPEATS}_x_sycl_strict_oclBE.csv --sycl-type opencl sycl
fi


if [ $LEVEL0 -ne 0 ]; then
  # export SYCL_DEVICE_FILTER=ext_oneapi_level_zero:gpu
  export ONEAPI_DEVICE_SELECTOR=level_zero:gpu
  sycl-ls
  sleep 5
  ./scripts/autohecbench.py --warmup true --repeat ${REPEATS} --extra-compile-flags="-fp-model=precise -fno-sycl-instrument-device-code" -o test_FULL_${REPEATS}_x_sycl_strict_l0BE.csv --sycl-type opencl sycl
fi
