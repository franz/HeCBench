#===============================================================================
# User Options
#===============================================================================

# Compiler can be set below, or via environment variable
CXX       = g++
OPTIMIZE  = yes
DEBUG     = no
DUMP      = no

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

source = nw.cpp

kernels = kernels.cl

# One SPIR-V binary per work-group size (BLOCK_SIZE, set with the RD_WG_SIZE*
# macros in EXTRA_CFLAGS as in the CUDA version, default 16); the host loads
# kernels_bs<BLOCK_SIZE>.spv. Add other sizes here if needed, e.g.
#   make EXTRA_CFLAGS=-DRD_WG_SIZE=32 SPV_BLOCK_SIZES=32
SPV_BLOCK_SIZES = 16

spirv = $(foreach bs,$(SPV_BLOCK_SIZES),kernels_bs$(bs).spv)

obj = $(source:.cpp=.o)

#===============================================================================
# Sets Flags
#===============================================================================

# OpenCL C build options (used by clBuildProgram and for SPIR-V generation)
CL_OPTS = 

# Standard Flags
CFLAGS := $(EXTRA_CFLAGS) -std=c++14 -Wall -I../include -I../nw-cuda \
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

ifeq ($(DUMP),yes)
  CFLAGS += -DTRACEBACK
endif

CFLAGS += -DOCL_BUILD_OPTIONS='"$(strip $(CL_OPTS))"'

#===============================================================================
# Targets to Build
#===============================================================================

all: $(program) $(spirv)

$(program): $(obj) Makefile
	$(CXX) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)

%.o: %.cpp ../include/ocl_common.h ../nw-cuda/reference.cpp Makefile
	$(CXX) $(CFLAGS) -c $< -o $@

kernels_bs%.spv: kernels.cl Makefile
	$(CLANG) -cl-std=CL1.2 -target spir64-unknown-unknown -O2 \
	  -Xclang -finclude-default-header $(CL_OPTS) -DBLOCK_SIZE=$* -c -emit-llvm $< -o $(@:.spv=.bc)
	$(LLVM_SPIRV) $(SPIRV_FLAGS) $(@:.spv=.bc) -o $@
	rm -f $(@:.spv=.bc)

clean:
	rm -rf $(program) $(obj) kernels_bs*.spv result.txt

run: $(program) $(spirv)
	./$(program) 16384 10

run-spirv: $(program) $(spirv)
	./$(program) --spirv 16384 10

.PHONY: all clean run run-spirv
