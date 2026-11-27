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

# Note: the CUDA version's DP=yes option (DYNAMIC_PARTITION, host threads
# and device sharing managed memory) is not supported by this port.

#===============================================================================
# Program name & source code list
#===============================================================================

program = main

source = main.cpp ../sc-cuda/host_sc.cpp

kernels = kernels.cl

spirv = $(kernels:.cl=.spv)

obj = main.o host_sc.o

#===============================================================================
# Sets Flags
#===============================================================================

# OpenCL C build options (used by clBuildProgram and for SPIR-V generation)
CL_OPTS = 

# Standard Flags
CFLAGS := $(EXTRA_CFLAGS) -std=c++14 -Wall -I../include -I../sc-cuda \
          -I$(OPENCL_INC)

# Linker Flags
LDFLAGS = $(if $(OPENCL_LIB),-L$(OPENCL_LIB)) -lOpenCL -lpthread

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

main.o: main.cpp ../include/ocl_common.h \
        ../sc-cuda/kernel.h \
        ../sc-cuda/support/common.h \
        ../sc-cuda/support/partitioner.h \
        ../sc-cuda/support/setup.h \
        ../sc-cuda/support/verify.h \
        Makefile
	$(CXX) $(CFLAGS) -c $< -o $@

# host_sc.cpp is shared with sc-cuda; it uses "#pragma unroll" in host code
host_sc.o: ../sc-cuda/host_sc.cpp \
           ../sc-cuda/kernel.h \
           ../sc-cuda/support/common.h \
           ../sc-cuda/support/partitioner.h \
           Makefile
	$(CXX) $(CFLAGS) -Wno-unknown-pragmas -c $< -o $@

%.spv: %.cl Makefile
	$(CLANG) -cl-std=CL1.2 -target spir64-unknown-unknown -O2 \
	  -Xclang -finclude-default-header $(CL_OPTS) -c -emit-llvm $< -o $*.bc
	$(LLVM_SPIRV) $(SPIRV_FLAGS) $*.bc -o $@
	rm -f $*.bc

clean:
	rm -rf $(program) $(obj) $(spirv)

run: $(program) $(spirv)
	./$(program) -a 0.1

run-spirv: $(program) $(spirv)
	./$(program) --spirv -a 0.1

.PHONY: all clean run run-spirv
