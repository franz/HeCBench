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

kernels = kernels.cl

spirv = $(kernels:.cl=.spv)

#===============================================================================
# Sets Flags
#===============================================================================

# OpenCL C build options (used by clBuildProgram and for SPIR-V generation)
CL_OPTS = 

# Standard flags
CFLAGS := $(EXTRA_CFLAGS) -std=c++14 -Wall -I../include -I$(OPENCL_INC)

# Linker flags
LDFLAGS = $(if $(OPENCL_LIB),-L$(OPENCL_LIB)) -lOpenCL -lm

# Debug Flags
ifeq ($(DEBUG),yes)
  CFLAGS += -g #-DDEBUG
endif

# Optimization Flags
ifeq ($(OPTIMIZE),yes)
  CFLAGS += -O3
endif

CFLAGS += -DOCL_BUILD_OPTIONS='"$(strip $(CL_OPTS))"'


ifdef OUTPUT
override OUTPUT = -DOUTPUT
endif

ifdef TIMER
override TIMER = -DTIMER
endif

#===============================================================================
# Targets to Build
#===============================================================================

all: $(program) $(spirv)

$(program): hybridsort.o bucketsort.o mergesort.o Makefile
	$(CXX) $(CFLAGS) -o $(program) $(VERIFY) $(OUTPUT) $(TIMER) \
		hybridsort.o bucketsort.o mergesort.o $(LDFLAGS)

hybridsort.o: hybridsort.cpp bucketsort.h mergesort.h ../include/ocl_common.h Makefile
	$(CXX) $(CFLAGS) -o hybridsort.o -c hybridsort.cpp

bucketsort.o: bucketsort.cpp bucketsort.h ../include/ocl_common.h Makefile
	$(CXX) $(CFLAGS) -o bucketsort.o -c bucketsort.cpp

mergesort.o: mergesort.cpp mergesort.h bucketsort.h ../include/ocl_common.h Makefile
	$(CXX) $(CFLAGS) -o mergesort.o -c mergesort.cpp

%.spv: %.cl Makefile
	$(CLANG) -cl-std=CL1.2 -target spir64-unknown-unknown -O2 \
	  -Xclang -finclude-default-header $(CL_OPTS) -c -emit-llvm $< -o $*.bc
	$(LLVM_SPIRV) $(SPIRV_FLAGS) $*.bc -o $@
	rm -f $*.bc

clean:
	rm -f *.o $(program) $(spirv)

run: $(program) $(spirv)
	./$(program) r

run-spirv: $(program) $(spirv)
	./$(program) --spirv r

.PHONY: all clean run run-spirv
