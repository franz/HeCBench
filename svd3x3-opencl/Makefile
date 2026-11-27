#===============================================================================
# User Options
#===============================================================================

# Compiler can be set below, or via environment variable
CXX       = g++
OPTIMIZE  = yes
DEBUG     = no

# OpenCL headers / library
OPENCL_INC = /usr/include
OPENCL_LIB = 

# Toolchain for compiling the OpenCL C kernels to SPIR-V
LLVM_VERSION = 21
CLANG        = clang-$(LLVM_VERSION)
LLVM_SPIRV   = llvm-spirv-$(LLVM_VERSION)
SPIRV_FLAGS  = 

#===============================================================================
# Program name & source code list
#===============================================================================

program = main

source = main.cpp

kernels = kernels.cl

spirv = $(kernels:.cl=.spv)

obj = $(source:.cpp=.o)

#===============================================================================
# Sets Flags
#===============================================================================

# OpenCL C build options (used by clBuildProgram and for SPIR-V generation)
CL_OPTS = 

# Standard Flags
CFLAGS := $(EXTRA_CFLAGS) -std=c++14 -Wall -I../include -I$(OPENCL_INC)

# Linker Flags
LDFLAGS = $(if $(OPENCL_LIB),-L$(OPENCL_LIB)) -lOpenCL

# Debug Flags
ifeq ($(DEBUG),yes)
  CFLAGS += -g -DDEBUG
  LDFLAGS  += -g
endif

# Optimization Flags
ifeq ($(OPTIMIZE),yes)
  CFLAGS += -O3
  # nvcc --use_fast_math: fast div/sqrt/transcendentals, FMA contraction;
  # unlike -cl-fast-relaxed-math this does not assume finite math
  CL_OPTS += -cl-unsafe-math-optimizations -cl-mad-enable
endif

CFLAGS += -DOCL_BUILD_OPTIONS='"$(strip $(CL_OPTS))"'

#===============================================================================
# Targets to Build
#===============================================================================

all: $(program) $(spirv)

$(program): $(obj) Makefile
	$(CXX) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)

%.o: %.cpp ../include/ocl_common.h kernels.cl Makefile
	$(CXX) $(CFLAGS) -c $< -o $@

%.spv: %.cl Makefile
	$(CLANG) -cl-std=CL1.2 -target spir64-unknown-unknown -O2 \
	  -Xclang -finclude-default-header $(CL_OPTS) -c -emit-llvm $< -o $*.bc
	$(LLVM_SPIRV) $(SPIRV_FLAGS) $*.bc -o $@
	rm -f $*.bc

clean:
	rm -rf $(program) $(obj) $(spirv)

# dataset is available at https://github.com/kuiwuchn/3x3_SVD_CUDA/blob/master/svd3x3/svd3x3/Dataset_1M.txt
run: $(program) $(spirv)
	./$(program) ../svd3x3-cuda/Dataset_1M.txt 100
	./$(program) ../svd3x3-cuda/Dataset_1M.txt 300
	./$(program) ../svd3x3-cuda/Dataset_1M.txt 600
	./$(program) ../svd3x3-cuda/Dataset_1M.txt 900

run-spirv: $(program) $(spirv)
	./$(program) --spirv ../svd3x3-cuda/Dataset_1M.txt 100
	./$(program) --spirv ../svd3x3-cuda/Dataset_1M.txt 300
	./$(program) --spirv ../svd3x3-cuda/Dataset_1M.txt 600
	./$(program) --spirv ../svd3x3-cuda/Dataset_1M.txt 900

.PHONY: all clean run run-spirv
