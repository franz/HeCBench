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
#
# This test uses sub-group shuffles with a required sub-group size
# (cl_khr_subgroups, cl_khr_subgroup_shuffle, cl_intel_required_subgroup_size),
# so it is compiled as OpenCL C 3.0 instead of the usual OpenCL C 1.2:
# - clang only declares the sub-group builtins (sub_group_shuffle,
#   sub_group_shuffle_xor, ...) for OpenCL C 2.0+; with -cl-std=CL1.2 they
#   are undeclared. For the spir64 target clang enables all these extensions
#   and the __opencl_c_subgroups feature by default, so no -cl-ext flags are
#   needed.
# - PoCL builds OpenCL C source as OpenCL C 1.2 by default (its
#   CL_DEVICE_OPENCL_C_VERSION); it lists OpenCL C 3.0 in
#   CL_DEVICE_OPENCL_C_ALL_VERSIONS with __opencl_c_subgroups, so
#   -cl-std=CL3.0 is also passed to clBuildProgram.
# In the SPIR-V produced by llvm-spirv (no extra flags), sub_group_shuffle /
# sub_group_shuffle_xor become OpGroupNonUniformShuffle(Xor) (capability
# GroupNonUniformShuffle, SPIR-V 1.3) and intel_reqd_sub_group_size(N)
# becomes "OpExecutionMode SubgroupSize N" (capability SubgroupDispatch);
# no SPIR-V extension (e.g. SPV_INTEL_subgroups) is required.
CL_OPTS = -cl-std=CL3.0

# Standard Flags
CFLAGS := $(EXTRA_CFLAGS) -std=c++14 -Wall -I../include \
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

CFLAGS += -DOCL_BUILD_OPTIONS='"$(strip $(CL_OPTS))"'

#===============================================================================
# Targets to Build
#===============================================================================

all: $(program) $(spirv)

$(program): $(obj) Makefile
	$(CXX) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)

%.o: %.cpp ../include/ocl_common.h Makefile
	$(CXX) $(CFLAGS) -c $< -o $@

# -cl-std comes from CL_OPTS (OpenCL C 3.0, see above)
%.spv: %.cl Makefile
	$(CLANG) -target spir64-unknown-unknown -O2 \
	  -Xclang -finclude-default-header $(CL_OPTS) -c -emit-llvm $< -o $*.bc
	$(LLVM_SPIRV) $(SPIRV_FLAGS) $*.bc -o $@
	rm -f $*.bc

clean:
	rm -rf $(program) $(obj) $(spirv)

run: $(program) $(spirv)
	./$(program) 200000 100

run-spirv: $(program) $(spirv)
	./$(program) --spirv 200000 100

.PHONY: all clean run run-spirv
