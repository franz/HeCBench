#===============================================================================
# User Options
#===============================================================================

# Compiler can be set below, or via environment variable
CXX       = g++
OPTIMIZE  = yes
DEBUG     = no
VERIFY    = yes
FP64      = no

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

spirv = kernels_f32.spv kernels_f64.spv

obj = $(source:.cpp=.o)

#===============================================================================
# Sets Flags
#===============================================================================

# OpenCL C build options (used by clBuildProgram and for SPIR-V generation)
CL_OPTS = 

# Standard Flags
CFLAGS := $(EXTRA_CFLAGS) -std=c++14 -Wall -I../include -I../hellinger-cuda \
          -I$(OPENCL_INC)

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
endif

ifeq ($(FP64),yes)
  CFLAGS += -DDOUBLE_PRECISION
endif

ifeq ($(VERIFY),yes)
  CFLAGS += -DVERIFY
endif

CFLAGS += -DOCL_BUILD_OPTIONS='"$(strip $(CL_OPTS))"'

#===============================================================================
# Targets to Build
#===============================================================================

all: $(program) $(spirv)

$(program): $(obj) Makefile
	$(CXX) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)

%.o: %.cpp ../include/ocl_common.h ../hellinger-cuda/verify.h Makefile
	$(CXX) $(CFLAGS) -c $< -o $@

# One SPIR-V binary per precision; the host picks the one matching its own
# DOUBLE_PRECISION setting (-D options don't affect a compiled SPIR-V binary).
kernels_f32.spv: SPV_DEFS =
kernels_f64.spv: SPV_DEFS = -DDOUBLE_PRECISION

kernels_f32.spv kernels_f64.spv: kernels.cl Makefile
	$(CLANG) -cl-std=CL1.2 -target spir64-unknown-unknown -O2 \
	  -Xclang -finclude-default-header $(CL_OPTS) $(SPV_DEFS) -c -emit-llvm $< -o $(@:.spv=.bc)
	$(LLVM_SPIRV) $(SPIRV_FLAGS) $(@:.spv=.bc) -o $@
	rm -f $(@:.spv=.bc)

clean:
	rm -rf $(program) $(obj) $(spirv)

run: $(program) $(spirv)
	./$(program) 100

run-spirv: $(program) $(spirv)
	./$(program) --spirv 100

.PHONY: all clean run run-spirv
