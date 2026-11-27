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

spirv = kernels_S.spv kernels_W.spv kernels_A.spv kernels_B.spv kernels_C.spv

obj = $(source:.cpp=.o)

#===============================================================================
# Sets Flags
#===============================================================================

# OpenCL C build options (used by clBuildProgram and for SPIR-V generation)
CL_OPTS = 

# Standard Flags
CFLAGS := $(EXTRA_CFLAGS) -std=c++14 -Wall -I../include -I../is-cuda \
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

%.o: %.cpp ../include/ocl_common.h ../is-cuda/is.h Makefile
	$(CXX) $(CFLAGS) -c $< -o $@

# One SPIR-V binary per problem class; the host picks the one matching its
# own CLASS setting (-D options don't affect a compiled SPIR-V binary).
kernels_S.spv: SPV_DEFS = -DCLASS="'S'"
kernels_W.spv: SPV_DEFS = -DCLASS="'W'"
kernels_A.spv: SPV_DEFS = -DCLASS="'A'"
kernels_B.spv: SPV_DEFS = -DCLASS="'B'"
kernels_C.spv: SPV_DEFS = -DCLASS="'C'"

$(spirv): kernels.cl Makefile
	$(CLANG) -cl-std=CL1.2 -target spir64-unknown-unknown -O2 \
	  -Xclang -finclude-default-header $(CL_OPTS) $(SPV_DEFS) -c -emit-llvm $< -o $(@:.spv=.bc)
	$(LLVM_SPIRV) $(SPIRV_FLAGS) $(@:.spv=.bc) -o $@
	rm -f $(@:.spv=.bc)

clean:
	rm -rf $(program) $(obj) $(spirv)

run: $(program) $(spirv)
	./$(program) 256 256 256

run-spirv: $(program) $(spirv)
	./$(program) --spirv 256 256 256

.PHONY: all clean run run-spirv
