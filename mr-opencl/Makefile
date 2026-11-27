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
CFLAGS := $(EXTRA_CFLAGS) -std=c++14 -Wno-narrowing -Wall -I../include -I../mr-cuda \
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

%.o: %.cpp ../include/ocl_common.h ../mr-cuda/benchmark.h ../mr-cuda/myrand.h \
          ../mr-cuda/mytime.h ../mr-cuda/sprp32.h ../mr-cuda/sprp32_sf.h Makefile
	$(CXX) $(CFLAGS) -c $< -o $@

%.spv: %.cl Makefile
	$(CLANG) -cl-std=CL1.2 -target spir64-unknown-unknown -O2 \
	  -Xclang -finclude-default-header $(CL_OPTS) -c -emit-llvm $< -o $*.bc
	$(LLVM_SPIRV) $(SPIRV_FLAGS) $*.bc -o $@
	rm -f $*.bc

clean:
	rm -rf $(program) $(obj) $(spirv)

run: $(program) $(spirv)
	./$(program)

run-spirv: $(program) $(spirv)
	./$(program) --spirv

.PHONY: all clean run run-spirv
