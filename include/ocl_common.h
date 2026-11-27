// Shared host-side helpers for the OpenCL (*-opencl) implementations.
//
// Device code is loaded at runtime either as OpenCL C source (default) or
// as a SPIR-V binary. The choice is made with a command-line option that is
// stripped from argv before the benchmark parses its own arguments:
//
//   ./main [benchmark args...]                 OpenCL C, <exe dir>/<name>.cl
//   ./main --spirv [benchmark args...]         SPIR-V,   <exe dir>/<name>.spv
//   ./main --spirv=FILE [benchmark args...]    SPIR-V from FILE
//   ./main --clc=FILE [benchmark args...]      OpenCL C from FILE
//
// Device selection (optional environment variables):
//   OCL_PLATFORM=<index>   platform index (default 0)
//   OCL_DEVICE=<index>     device index within the platform (default 0)
//   OCL_DEVICE_TYPE=gpu|cpu|accelerator|all   (default: all)
//
// Build options are passed to clBuildProgram in both modes. The Makefile
// compiles the SPIR-V binary with the same options so both paths are
// equivalent.

#ifndef OCL_COMMON_H
#define OCL_COMMON_H

#ifndef CL_TARGET_OPENCL_VERSION
#define CL_TARGET_OPENCL_VERSION 300
#endif
// clCreateCommandQueue is used so the code also runs on OpenCL 1.2 platforms
#ifndef CL_USE_DEPRECATED_OPENCL_1_2_APIS
#define CL_USE_DEPRECATED_OPENCL_1_2_APIS
#endif
#include <CL/cl.h>
#include <CL/cl_ext.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <limits.h>
#include <string>
#include <vector>

#ifndef OCL_BUILD_OPTIONS
#define OCL_BUILD_OPTIONS ""
#endif

static inline const char *ocl_error_string(cl_int err)
{
  switch (err) {
#define OCL_ERR_CASE(e) case e: return #e;
    OCL_ERR_CASE(CL_SUCCESS)
    OCL_ERR_CASE(CL_DEVICE_NOT_FOUND)
    OCL_ERR_CASE(CL_DEVICE_NOT_AVAILABLE)
    OCL_ERR_CASE(CL_COMPILER_NOT_AVAILABLE)
    OCL_ERR_CASE(CL_MEM_OBJECT_ALLOCATION_FAILURE)
    OCL_ERR_CASE(CL_OUT_OF_RESOURCES)
    OCL_ERR_CASE(CL_OUT_OF_HOST_MEMORY)
    OCL_ERR_CASE(CL_BUILD_PROGRAM_FAILURE)
    OCL_ERR_CASE(CL_MAP_FAILURE)
    OCL_ERR_CASE(CL_INVALID_VALUE)
    OCL_ERR_CASE(CL_INVALID_DEVICE_TYPE)
    OCL_ERR_CASE(CL_INVALID_PLATFORM)
    OCL_ERR_CASE(CL_INVALID_DEVICE)
    OCL_ERR_CASE(CL_INVALID_CONTEXT)
    OCL_ERR_CASE(CL_INVALID_QUEUE_PROPERTIES)
    OCL_ERR_CASE(CL_INVALID_COMMAND_QUEUE)
    OCL_ERR_CASE(CL_INVALID_HOST_PTR)
    OCL_ERR_CASE(CL_INVALID_MEM_OBJECT)
    OCL_ERR_CASE(CL_INVALID_IMAGE_FORMAT_DESCRIPTOR)
    OCL_ERR_CASE(CL_INVALID_IMAGE_SIZE)
    OCL_ERR_CASE(CL_INVALID_SAMPLER)
    OCL_ERR_CASE(CL_INVALID_BINARY)
    OCL_ERR_CASE(CL_INVALID_BUILD_OPTIONS)
    OCL_ERR_CASE(CL_INVALID_PROGRAM)
    OCL_ERR_CASE(CL_INVALID_PROGRAM_EXECUTABLE)
    OCL_ERR_CASE(CL_INVALID_KERNEL_NAME)
    OCL_ERR_CASE(CL_INVALID_KERNEL_DEFINITION)
    OCL_ERR_CASE(CL_INVALID_KERNEL)
    OCL_ERR_CASE(CL_INVALID_ARG_INDEX)
    OCL_ERR_CASE(CL_INVALID_ARG_VALUE)
    OCL_ERR_CASE(CL_INVALID_ARG_SIZE)
    OCL_ERR_CASE(CL_INVALID_KERNEL_ARGS)
    OCL_ERR_CASE(CL_INVALID_WORK_DIMENSION)
    OCL_ERR_CASE(CL_INVALID_WORK_GROUP_SIZE)
    OCL_ERR_CASE(CL_INVALID_WORK_ITEM_SIZE)
    OCL_ERR_CASE(CL_INVALID_GLOBAL_OFFSET)
    OCL_ERR_CASE(CL_INVALID_EVENT_WAIT_LIST)
    OCL_ERR_CASE(CL_INVALID_EVENT)
    OCL_ERR_CASE(CL_INVALID_OPERATION)
    OCL_ERR_CASE(CL_INVALID_BUFFER_SIZE)
    OCL_ERR_CASE(CL_INVALID_GLOBAL_WORK_SIZE)
#undef OCL_ERR_CASE
    default: return "unknown OpenCL error";
  }
}

#define OCL_CHECK(call)                                                      \
  do {                                                                       \
    cl_int ocl_check_err_ = (call);                                          \
    if (ocl_check_err_ != CL_SUCCESS) {                                      \
      fprintf(stderr, "OpenCL error %d (%s) at %s:%d: %s\n", ocl_check_err_, \
              ocl_error_string(ocl_check_err_), __FILE__, __LINE__, #call);  \
      exit(1);                                                               \
    }                                                                        \
  } while (0)

// Variant for calls returning an object and reporting errors via out-param.
#define OCL_CHECK_ERR(err)                                                   \
  do {                                                                       \
    if ((err) != CL_SUCCESS) {                                               \
      fprintf(stderr, "OpenCL error %d (%s) at %s:%d\n", (int)(err),         \
              ocl_error_string(err), __FILE__, __LINE__);                    \
      exit(1);                                                               \
    }                                                                        \
  } while (0)

struct ocl_options {
  bool use_spirv = false;
  std::string path;  // explicit kernel file, empty = default
};

// Removes the OpenCL-specific options from argv (and adjusts argc), so the
// benchmark can parse its own arguments unchanged.
static inline ocl_options ocl_parse_args(int &argc, char **argv)
{
  ocl_options o;
  int out = 1;
  for (int i = 1; i < argc; i++) {
    const char *a = argv[i];
    if (strcmp(a, "--spirv") == 0) {
      o.use_spirv = true;
    } else if (strncmp(a, "--spirv=", 8) == 0) {
      o.use_spirv = true;
      o.path = a + 8;
    } else if (strncmp(a, "--clc=", 6) == 0) {
      o.use_spirv = false;
      o.path = a + 6;
    } else {
      argv[out++] = argv[i];
    }
  }
  argv[out] = NULL;
  argc = out;
  return o;
}

static inline std::string ocl_exe_dir()
{
  char buf[PATH_MAX];
  ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
  if (n <= 0) return ".";
  buf[n] = 0;
  char *slash = strrchr(buf, '/');
  if (!slash) return ".";
  *slash = 0;
  return std::string(buf);
}

static inline std::vector<char> ocl_read_file(const std::string &path)
{
  FILE *f = fopen(path.c_str(), "rb");
  if (!f) {
    fprintf(stderr, "Error: cannot open kernel file %s\n", path.c_str());
    exit(1);
  }
  fseek(f, 0, SEEK_END);
  long size = ftell(f);
  fseek(f, 0, SEEK_SET);
  std::vector<char> data(size + 1);
  if (size > 0 && fread(data.data(), 1, size, f) != (size_t)size) {
    fprintf(stderr, "Error: cannot read kernel file %s\n", path.c_str());
    exit(1);
  }
  fclose(f);
  data[size] = 0;
  data.resize(size + 1);
  return data;
}

struct ocl_env {
  cl_platform_id platform = NULL;
  cl_device_id device = NULL;
  cl_context context = NULL;
  cl_command_queue queue = NULL;
  cl_program program = NULL;

  ~ocl_env() {
    if (program) clReleaseProgram(program);
    if (queue) clReleaseCommandQueue(queue);
    if (context) clReleaseContext(context);
  }
};

static inline int ocl_env_int(const char *name, int def)
{
  const char *s = getenv(name);
  return (s && *s) ? atoi(s) : def;
}

static inline void ocl_select_device(ocl_env &env)
{
  cl_uint nplat = 0;
  OCL_CHECK(clGetPlatformIDs(0, NULL, &nplat));
  if (nplat == 0) {
    fprintf(stderr, "Error: no OpenCL platforms found\n");
    exit(1);
  }
  std::vector<cl_platform_id> plats(nplat);
  OCL_CHECK(clGetPlatformIDs(nplat, plats.data(), NULL));
  int pi = ocl_env_int("OCL_PLATFORM", 0);
  if (pi < 0 || pi >= (int)nplat) {
    fprintf(stderr, "Error: OCL_PLATFORM=%d out of range (%u platforms)\n", pi, nplat);
    exit(1);
  }
  env.platform = plats[pi];

  cl_device_type type = CL_DEVICE_TYPE_ALL;
  const char *t = getenv("OCL_DEVICE_TYPE");
  if (t && *t) {
    if (!strcmp(t, "gpu")) type = CL_DEVICE_TYPE_GPU;
    else if (!strcmp(t, "cpu")) type = CL_DEVICE_TYPE_CPU;
    else if (!strcmp(t, "accelerator")) type = CL_DEVICE_TYPE_ACCELERATOR;
  }
  cl_uint ndev = 0;
  OCL_CHECK(clGetDeviceIDs(env.platform, type, 0, NULL, &ndev));
  std::vector<cl_device_id> devs(ndev);
  OCL_CHECK(clGetDeviceIDs(env.platform, type, ndev, devs.data(), NULL));
  int di = ocl_env_int("OCL_DEVICE", 0);
  if (di < 0 || di >= (int)ndev) {
    fprintf(stderr, "Error: OCL_DEVICE=%d out of range (%u devices)\n", di, ndev);
    exit(1);
  }
  env.device = devs[di];
}

static inline void ocl_print_build_log(cl_program prog, cl_device_id dev)
{
  size_t len = 0;
  clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, 0, NULL, &len);
  if (len > 1) {
    std::vector<char> log(len + 1);
    clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, len, log.data(), NULL);
    log[len] = 0;
    fprintf(stderr, "Build log:\n%s\n", log.data());
  }
}

typedef cl_program (CL_API_CALL *ocl_create_il_khr_fn)(cl_context, const void *,
                                                       size_t, cl_int *);

static inline cl_program ocl_create_program_il(ocl_env &env, const void *il,
                                               size_t len, cl_int *err)
{
  // Prefer the core 2.1+ entry point; fall back to cl_khr_il_program.
  char ver[256] = {0};
  clGetDeviceInfo(env.device, CL_DEVICE_VERSION, sizeof(ver) - 1, ver, NULL);
  int major = 0, minor = 0;
  sscanf(ver, "OpenCL %d.%d", &major, &minor);
  if (major > 2 || (major == 2 && minor >= 1))
    return clCreateProgramWithIL(env.context, il, len, err);

  ocl_create_il_khr_fn fn = (ocl_create_il_khr_fn)
      clGetExtensionFunctionAddressForPlatform(env.platform,
                                               "clCreateProgramWithILKHR");
  if (!fn) {
    fprintf(stderr, "Error: device does not support SPIR-V input "
                    "(needs OpenCL 2.1+ or cl_khr_il_program)\n");
    exit(1);
  }
  return fn(env.context, il, len, err);
}

// Creates context + in-order queue on the selected device and builds the
// program named `name` (kernel file <name>.cl or <spirv_name>.spv next to
// the executable, unless overridden on the command line). spirv_name defaults
// to `name`; it differs when one OpenCL C source is compiled offline into
// several SPIR-V variants (e.g. with different -D options, which have no
// effect on an already compiled SPIR-V binary).
static inline void ocl_init(ocl_env &env, const ocl_options &opt,
                            const char *name = "kernels",
                            const char *build_options = OCL_BUILD_OPTIONS,
                            bool profiling = false,
                            const char *spirv_name = NULL)
{
  cl_int err;
  ocl_select_device(env);

  char devname[256] = {0};
  clGetDeviceInfo(env.device, CL_DEVICE_NAME, sizeof(devname) - 1, devname, NULL);

  env.context = clCreateContext(NULL, 1, &env.device, NULL, NULL, &err);
  OCL_CHECK_ERR(err);

  cl_command_queue_properties props = profiling ? CL_QUEUE_PROFILING_ENABLE : 0;
  env.queue = clCreateCommandQueue(env.context, env.device, props, &err);
  OCL_CHECK_ERR(err);

  std::string path = opt.path;
  if (path.empty())
    path = ocl_exe_dir() + "/" +
           (opt.use_spirv ? std::string(spirv_name ? spirv_name : name) + ".spv"
                          : std::string(name) + ".cl");

  std::vector<char> data = ocl_read_file(path);
  if (opt.use_spirv) {
    env.program = ocl_create_program_il(env, data.data(), data.size() - 1, &err);
  } else {
    const char *src = data.data();
    size_t len = data.size() - 1;
    env.program = clCreateProgramWithSource(env.context, 1, &src, &len, &err);
  }
  OCL_CHECK_ERR(err);

  if (getenv("OCL_VERBOSE"))
    fprintf(stderr, "OpenCL device: %s, kernels: %s (%s), options: '%s'\n",
            devname, path.c_str(), opt.use_spirv ? "SPIR-V" : "OpenCL C",
            build_options);

  err = clBuildProgram(env.program, 1, &env.device, build_options, NULL, NULL);
  if (err != CL_SUCCESS) {
    fprintf(stderr, "Error: failed to build program %s (%s)\n", path.c_str(),
            ocl_error_string(err));
    ocl_print_build_log(env.program, env.device);
    exit(1);
  }
}

static inline cl_kernel ocl_kernel(ocl_env &env, const char *kname)
{
  cl_int err;
  cl_kernel k = clCreateKernel(env.program, kname, &err);
  if (err != CL_SUCCESS) {
    fprintf(stderr, "Error: cannot create kernel %s (%s)\n", kname,
            ocl_error_string(err));
    exit(1);
  }
  return k;
}

static inline cl_mem ocl_buffer(ocl_env &env, cl_mem_flags flags, size_t size,
                                void *host = NULL)
{
  cl_int err;
  cl_mem m = clCreateBuffer(env.context, flags, size, host, &err);
  OCL_CHECK_ERR(err);
  return m;
}

// Variadic kernel argument setter: ocl_set_args(k, a0, a1, ...).
// Pass cl_mem objects and scalar values (with exact device-side types);
// use ocl_local(bytes) for __local pointer arguments.
struct ocl_local_t { size_t bytes; };
static inline ocl_local_t ocl_local(size_t bytes) { return ocl_local_t{bytes}; }

static inline void ocl_set_arg_impl(cl_kernel k, cl_uint idx, const ocl_local_t &l)
{
  OCL_CHECK(clSetKernelArg(k, idx, l.bytes, NULL));
}
template <typename T>
static inline void ocl_set_arg_impl(cl_kernel k, cl_uint idx, const T &v)
{
  OCL_CHECK(clSetKernelArg(k, idx, sizeof(T), &v));
}
static inline void ocl_set_args_n(cl_kernel, cl_uint) {}
template <typename T, typename... Rest>
static inline void ocl_set_args_n(cl_kernel k, cl_uint idx, const T &v,
                                  const Rest &...rest)
{
  ocl_set_arg_impl(k, idx, v);
  ocl_set_args_n(k, idx + 1, rest...);
}
template <typename... Args>
static inline void ocl_set_args(cl_kernel k, const Args &...args)
{
  ocl_set_args_n(k, 0, args...);
}

// Launch helper mirroring CUDA's <<<grid, block>>>: global size is
// grid*block in each dimension.
static inline void ocl_launch(ocl_env &env, cl_kernel k, cl_uint dims,
                              const size_t *grid, const size_t *block)
{
  size_t gws[3];
  for (cl_uint i = 0; i < dims; i++) gws[i] = grid[i] * block[i];
  OCL_CHECK(clEnqueueNDRangeKernel(env.queue, k, dims, NULL, gws, block, 0,
                                   NULL, NULL));
}

static inline void ocl_launch1(ocl_env &env, cl_kernel k, size_t grid, size_t block)
{
  ocl_launch(env, k, 1, &grid, &block);
}

#endif // OCL_COMMON_H
