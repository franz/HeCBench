#include <math.h>
#include <sys/time.h>
#include "ocl_common.h"
#include "gaussianElim.h"

#define BLOCK_SIZE_0 256
#define BLOCK_SIZE_1_X 16
#define BLOCK_SIZE_1_Y 16

// OpenCL options (--spirv etc.), set in main() and used by ForwardSub()
static ocl_options ocl_opt;
static ocl_env env;

long long get_time() {
  struct timeval tv;
  gettimeofday(&tv, NULL);
  return (tv.tv_sec * 1000000) +tv.tv_usec;
}

// create both matrix and right hand side, Ke Wang 2013/08/12 11:51:06
void create_matrix(float *m, int size){
  int i,j;
  float lamda = -0.01;
  float coe[2*size-1];
  float coe_i =0.0;

  for (i=0; i < size; i++)
  {
    coe_i = 10*exp(lamda*i); 
    j=size-1+i;     
    coe[j]=coe_i;
    j=size-1-i;     
    coe[j]=coe_i;
  }

  for (i=0; i < size; i++) {
    for (j=0; j < size; j++) {
      m[i*size+j]=coe[size-1-i+j];
    }
  }
}

// reference implementation for verification
void gaussian_reference(float *a, float *b, float *m, float* finalVec, int size) {
  for (int t=0; t<(size-1); t++) {
    for (int i = 0; i < size-1-t; i++) {
      m[size * (i + t + 1)+t] = 
        a[size * (i + t + 1) + t] / a[size * t + t];
    }
    for (int x = 0; x < size-1-t; x++) {
      for (int y = 0; y < size-t; y++) {
        a[size * (x + t + 1)+y+t] -= 
          m[size * (x + t + 1) + t] * a[size * t + y + t];
        if (y == 0)
          b[x+1+t] -= m[size*(x+1+t)+(y+t)] * b[t];
      }
    }
  }

  BackSub(a,b,finalVec,size);
}

int main(int argc, char *argv[]) {
  ocl_opt = ocl_parse_args(argc, argv);

  printf("WG size of kernel 1 = %d, WG size of kernel 2= %d X %d\n", BLOCK_SIZE_0, BLOCK_SIZE_1_X, BLOCK_SIZE_1_Y);
  float *a=NULL, *b=NULL, *finalVec=NULL;
  float *m=NULL;
  int size = -1;

  FILE *fp;

  // args
  char filename[200];
  int quiet=0,timing=0;

  // parse command line
  if (parseCommandline(argc, argv, filename,
        &quiet, &timing, &size)) {
    printUsage();
    return 0;
  }

  if(size < 1)
  {
    fp = fopen(filename, "r");
    if (fp == NULL) {
      printf("Error opening file: %s\n", filename);
      return 1;
    }
    if (fscanf(fp, "%d", &size) != 1 || size < 1) {
      printf("Error reading the matrix size from %s\n", filename);
      return 1;
    }

    a = (float *) malloc(size * size * sizeof(float));
    InitMat(fp,size, a, size, size);

    b = (float *) malloc(size * sizeof(float));
    InitAry(fp, b, size);

    fclose(fp);
  }
  else
  {
    a = (float *) malloc(size * size * sizeof(float));
    create_matrix(a, size);

    b = (float *) malloc(size * sizeof(float));
    for (int i =0; i< size; i++)
      b[i]=1.0;

  }

  if (!quiet) {    
    printf("The input matrix a is:\n");
    PrintMat(a, size, size, size);

    printf("The input array b is:\n");
    PrintAry(b, size);
  }

  // create the solution matrix
  m = (float *) malloc(size * size * sizeof(float));
  InitPerRun(size,m);

  // create a new vector to hold the final answer
  finalVec = (float *) malloc(size * sizeof(float));

  // verification
  float* a_host = (float *) malloc(size * size * sizeof(float));
  memcpy(a_host, a, size * size * sizeof(float));
  float* b_host = (float *) malloc(size * sizeof(float));
  memcpy(b_host, b, size*sizeof(float));
  float* m_host = (float *) malloc(size * size * sizeof(float));
  memcpy(m_host, m, size*size*sizeof(float));
  float* finalVec_host = (float *) malloc(size * sizeof(float));

  // Compute the reference on a host
  gaussian_reference(a_host, b_host, m_host, finalVec_host, size);

  // Create the OpenCL context and build the program outside of the timed
  // region (program compilation is not part of the device offloading time)
  ocl_init(env, ocl_opt);

  // Compute the forward phase on a device
  long long offload_start = get_time();
  ForwardSub(a,b,m,size,timing);
  long long offload_end = get_time();

  if (timing) {
    printf("Device offloading time %lld (us)\n\n",
           offload_end - offload_start);
  }

  // Compute the backward phase on a host
  BackSub(a,b,finalVec,size);

  if (!quiet) {
    printf("The result of array a is after forwardsub: \n");
    PrintMat(a, size, size, size);
    printf("The result of array b is after forwardsub: \n");
    PrintAry(b, size);
    printf("The result of matrix m is after forwardsub: \n");
    PrintMat(m, size, size, size);
    printf("The final solution is: \n");
    PrintAry(finalVec,size);
  }

  // verification
  printf("Checking the results..\n");
  bool ok = true;
  for (int i = 0; i < size; i++) {
    if (fabsf(finalVec[i] - finalVec_host[i]) > 1e-3) {
      ok = false; 
      printf("Result mismatch at index %d: %f(device)  %f(host)\n", 
          i, finalVec[i], finalVec_host[i]);
    }
  }
  printf("%s\n", ok ? "PASS" : "FAIL");

  free(m);
  free(a);
  free(b);
  free(finalVec);

  // verification
  free(a_host);
  free(m_host);
  free(b_host);
  free(finalVec_host);
  return 0;
}

/*------------------------------------------------------
 ** ForwardSub() -- Forward substitution of Gaussian
 ** elimination.
 **------------------------------------------------------
 */
void ForwardSub(float *a, float *b, float *m, int size, int timing) {

  size_t blockDim_fan1 = BLOCK_SIZE_0;
  size_t gridDim_fan1 = (size + BLOCK_SIZE_0 - 1) / BLOCK_SIZE_0;

  size_t blockDim_fan2[2] = {BLOCK_SIZE_1_Y, BLOCK_SIZE_1_X};
  size_t gridDim_fan2[2] = {(size_t)(size + BLOCK_SIZE_1_Y - 1) / BLOCK_SIZE_1_Y, 
                            (size_t)(size + BLOCK_SIZE_1_X - 1) / BLOCK_SIZE_1_X};

  cl_kernel k_fan1 = ocl_kernel(env, "fan1");
  cl_kernel k_fan2 = ocl_kernel(env, "fan2");

  cl_mem d_a = ocl_buffer(env, CL_MEM_READ_WRITE, size*size*sizeof(float));
  cl_mem d_b = ocl_buffer(env, CL_MEM_READ_WRITE, size*sizeof(float));
  cl_mem d_m = ocl_buffer(env, CL_MEM_READ_WRITE, size*size*sizeof(float));

  OCL_CHECK(clEnqueueWriteBuffer(env.queue, d_a, CL_TRUE, 0, size*size*sizeof(float), a, 0, NULL, NULL));
  OCL_CHECK(clEnqueueWriteBuffer(env.queue, d_b, CL_TRUE, 0, size*sizeof(float), b, 0, NULL, NULL));
  OCL_CHECK(clEnqueueWriteBuffer(env.queue, d_m, CL_TRUE, 0, size*size*sizeof(float), m, 0, NULL, NULL));

  ocl_set_args(k_fan1, d_a, d_m, size, 0);
  ocl_set_args(k_fan2, d_a, d_b, d_m, size, 0);

  OCL_CHECK(clFinish(env.queue));
  auto start = get_time();

  for (int t=0; t<(size-1); t++) {
    OCL_CHECK(clSetKernelArg(k_fan1, 3, sizeof(int), &t));
    ocl_launch1(env, k_fan1, gridDim_fan1, blockDim_fan1);
    OCL_CHECK(clSetKernelArg(k_fan2, 4, sizeof(int), &t));
    ocl_launch(env, k_fan2, 2, gridDim_fan2, blockDim_fan2);
  } 

  OCL_CHECK(clFinish(env.queue));
  auto end = get_time();
  if (timing)
    printf("Total kernel execution time %lld (us)\n", (end - start));

  OCL_CHECK(clEnqueueReadBuffer(env.queue, d_a, CL_TRUE, 0, size*size*sizeof(float), a, 0, NULL, NULL));
  OCL_CHECK(clEnqueueReadBuffer(env.queue, d_b, CL_TRUE, 0, size*sizeof(float), b, 0, NULL, NULL));
  OCL_CHECK(clEnqueueReadBuffer(env.queue, d_m, CL_TRUE, 0, size*size*sizeof(float), m, 0, NULL, NULL));

  clReleaseMemObject(d_a);
  clReleaseMemObject(d_b);
  clReleaseMemObject(d_m);
  clReleaseKernel(k_fan1);
  clReleaseKernel(k_fan2);
}

// Ke Wang add a function to generate input internally
int parseCommandline(int argc, char *argv[], char* filename,
    int *q, int *t, int *size){
  int i;
  if (argc < 2) return 1; // error
  filename[0] = '\0';
  // strncpy(filename,argv[1],100);
  char flag;

  for(i=1;i<argc;i++) {
    if (argv[i][0]=='-') {// flag
      flag = argv[i][1];
      switch (flag) {
        case 's': // matrix size
          if (++i >= argc) return 1; // missing value
          *size = atoi(argv[i]);
          printf("Create matrix internally, size = %d \n", *size);
          break;
        case 'f': // file name
          if (++i >= argc) return 1; // missing value
          strncpy(filename,argv[i],199);
          filename[199] = '\0';
          printf("Read file from %s \n", filename);
          break;
        case 'h': // help
          return 1;
        case 'q': // quiet
          *q = 1;
          break;
        case 't': // timing
          *t = 1;
          break;
      }
    }
  }
  if (*size < 1 && filename[0] == '\0') return 1; // neither -s nor -f given
  return 0;
}

void printUsage(){
  printf("Gaussian Elimination Usage\n");
  printf("\n");
  printf("gaussianElimination [--spirv[=file]] -f [filename] [-hqt]\n");
  printf("\n");
  printf("example:\n");
  printf("$ ./gaussianElimination matrix4.txt\n");
  printf("\n");
  printf("filename     the filename that holds the matrix data\n");
  printf("\n");
  printf("-h           Display the help file\n");
  printf("-q           Quiet mode. Suppress all text output.\n");
  printf("-t           Print timing information.\n");
  printf("-s           Specifiy the matrix size when the path to a matrix data file is not set.\n");
  printf("\n");
  printf("\n");
  printf("Notes: 1. The filename is required as the first parameter.\n");
  printf("       2. If you declare either the device or the platform,\n");
  printf("          you must declare both.\n\n");
}

/*------------------------------------------------------
 ** InitPerRun() -- Initialize the contents of the
 ** multipier matrix **m
 **------------------------------------------------------
 */
void InitPerRun(int size,float *m) 
{
  int i;
  for (i=0; i<size*size; i++)
    *(m+i) = 0.0;
}
void BackSub(float *a, float *b, float *finalVec, int size)
{
  // solve "bottom up"
  int i,j;
  for(i=0;i<size;i++){
    finalVec[size-i-1]=b[size-i-1];
    for(j=0;j<i;j++)
    {
      finalVec[size-i-1]-=*(a+size*(size-i-1)+(size-j-1)) * finalVec[size-j-1];
    }
    finalVec[size-i-1]=finalVec[size-i-1]/ *(a+size*(size-i-1)+(size-i-1));
  }
}
void InitMat(FILE *fp, int size, float *ary, int nrow, int ncol)
{
  int i, j;

  for (i=0; i<nrow; i++) {
    for (j=0; j<ncol; j++) {
      if (fscanf(fp, "%f",  ary+size*i+j) != 1) {
        printf("Error reading the matrix from the input file\n");
        exit(1);
      }
    }
  }  
}
/*------------------------------------------------------
 ** InitAry() -- Initialize the array (vector) by reading
 ** data from the data file
 **------------------------------------------------------
 */
void InitAry(FILE *fp, float *ary, int ary_size)
{
  int i;

  for (i=0; i<ary_size; i++) {
    if (fscanf(fp, "%f",  &ary[i]) != 1) {
      printf("Error reading the vector from the input file\n");
      exit(1);
    }
  }
}  
/*------------------------------------------------------
 ** PrintMat() -- Print the contents of the matrix
 **------------------------------------------------------
 */
void PrintMat(float *ary, int size, int nrow, int ncol)
{
  int i, j;

  for (i=0; i<nrow; i++) {
    for (j=0; j<ncol; j++) {
      printf("%8.2e ", *(ary+size*i+j));
    }
    printf("\n");
  }
  printf("\n");
}

/*------------------------------------------------------
 ** PrintAry() -- Print the contents of the array (vector)
 **------------------------------------------------------
 */
void PrintAry(float *ary, int ary_size)
{
  int i;
  for (i=0; i<ary_size; i++) {
    printf("%.2e ", ary[i]);
  }
  printf("\n\n");
}

