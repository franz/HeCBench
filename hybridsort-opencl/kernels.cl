// OpenCL C port of the hybridsort-cuda kernels
// (mergesort.cu, kernel_mergeSortPass.h, kernel_bucketcount.h,
//  kernel_bucketprefix.h, kernel_bucketsort.h, kernel_histogram.h)

// see ../hybridsort-cuda/bucketsort.h
#define LOG_DIVISIONS	10
#define DIVISIONS		(1 << LOG_DIVISIONS)

#define BUCKET_WARP_LOG_SIZE	5
#define BUCKET_WARP_N			1

#define BUCKET_BLOCK_MEMORY		(DIVISIONS * BUCKET_WARP_N)

#define HISTOGRAM_BIN_COUNT  1024
#define HISTOGRAM_BLOCK_MEMORY  (3 * HISTOGRAM_BIN_COUNT)
#define IMUL(a, b) mul24(a, b)

////////////////////////////////////////////////////////////////////////////////
// The mergesort algorithm
////////////////////////////////////////////////////////////////////////////////

float4 sortElem(float4 r) {
  float4 nr;

  float xt = r.x;
  float yt = r.y;
  float zt = r.z;
  float wt = r.w;

  float nr_xt = xt > yt ? yt : xt;
  float nr_yt = yt > xt ? yt : xt;
  float nr_zt = zt > wt ? wt : zt;
  float nr_wt = wt > zt ? wt : zt;

  xt = nr_xt > nr_zt ? nr_zt : nr_xt;
  yt = nr_yt > nr_wt ? nr_wt : nr_yt;
  zt = nr_zt > nr_xt ? nr_zt : nr_xt;
  wt = nr_wt > nr_yt ? nr_wt : nr_yt;

  nr.x = xt;
  nr.y = yt > zt ? zt : yt;
  nr.z = zt > yt ? zt : yt;
  nr.w = wt;
  return nr;
}

__kernel void
sortElement(__global float4* result, __global float4* input, const int size) 
{
  int gid = get_global_id(0);
  if (gid < size) result[gid] = sortElem(input[gid]);
}

float4 getLowest(float4 a, float4 b)
{
  float ax = a.x;
  float ay = a.y;
  float az = a.z;
  float aw = a.w;
  float bx = b.x;
  float by = b.y;
  float bz = b.z;
  float bw = b.w;
  a.x = ax < bw ? ax : bw;
  a.y = ay < bz ? ay : bz;
  a.z = az < by ? az : by;
  a.w = aw < bx ? aw : bx;
  return a;
}

float4 getHighest(float4 a, float4 b)
{
  float ax = a.x;
  float ay = a.y;
  float az = a.z;
  float aw = a.w;
  float bx = b.x;
  float by = b.y;
  float bz = b.z;
  float bw = b.w;
  b.x = aw >= bx ? aw : bx;
  b.y = az >= by ? az : by;
  b.z = ay >= bz ? ay : bz;
  b.w = ax >= bw ? ax : bw;
  return b;
}

__kernel void
mergeSortPass (__global const float4* input, 
    __global float4* result,
    __global const int* constStartAddr,
    const int threadsPerDiv,
    const int nrElems,
    const int size)
{

  const int gid = get_global_id(0);
  // The division to work on
  int division = gid / threadsPerDiv;
  if(division >= DIVISIONS) return;
  // The block within the division
  int int_gid = gid - division * threadsPerDiv;
  int Astart = constStartAddr[division] + int_gid * nrElems;

  int Bstart = Astart + nrElems/2;
  __global float4* resStart= &(result[Astart]);

  if(Astart >= constStartAddr[division + 1])
    return;
  if(Bstart >= constStartAddr[division + 1]){
    for(int i=0; i<(constStartAddr[division + 1] - Astart); i++)
    {
      resStart[i] = input[Astart + i];
    }
    return;
  }

  int aidx = 0;
  int bidx = 0;
  int outidx = 0;
  float4 a, b;
  a = input[Astart + aidx];
  b = input[Bstart + bidx];

  while(true)
  {
    /**
     * For some reason, it's faster to do the texture fetches here than
     * after the merge
     */ 
    float4 nextA = input[Astart + aidx + 1];
    float4 nextB = (Bstart + bidx + 1 >= size) ? 
                   (float4)(0.f, 0.f, 0.f, 0.f) : input[Bstart + bidx + 1];

    float4 na = getLowest(a,b);
    float4 nb = getHighest(a,b);
    a = sortElem(na);
    b = sortElem(nb);
    // Now, a contains the lowest four elements, sorted
    resStart[outidx++] = a;

    bool elemsLeftInA;
    bool elemsLeftInB;

    elemsLeftInA = (aidx + 1 < nrElems/2); // Astart + aidx + 1 is allways less than division border
    elemsLeftInB = (bidx + 1 < nrElems/2) && (Bstart + bidx + 1 < constStartAddr[division + 1]);

    if(elemsLeftInA){
      if(elemsLeftInB){
        float nextA_t = nextA.x;
        float nextB_t = nextB.x;
        if(nextA_t < nextB_t) { aidx += 1; a = nextA; }
        else { bidx += 1;  a = nextB; }
      }
      else {
        aidx += 1; a = nextA;
      }
    }
    else {
      if(elemsLeftInB){
        bidx += 1;  a = nextB;
      }
      else {
        break;
      }
    }

  }
  resStart[outidx++] = b;
}

__kernel void
mergepack ( __global float* result , 
    __global const float* orig , 
    __global const int *constStartAddr,
    __global const unsigned int *finalStartAddr,
    __global const unsigned int *nullElems )
{

  const int gid = get_global_id(0);
  int division = get_group_id(1);
  if((finalStartAddr[division] + gid) < finalStartAddr[division + 1])
    result[finalStartAddr[division] + gid] = 
      orig[constStartAddr[division]*4 + nullElems[division] + gid];
}

////////////////////////////////////////////////////////////////////////////////
// Bucketsort
////////////////////////////////////////////////////////////////////////////////

__kernel void
bucketcount (__global const float* input , 
    __global int* indice,
    __global unsigned int* prefixoffsets,
    __global const float* pivotpoints,
    const int listsize)
{
  __local unsigned int s_offset[BUCKET_BLOCK_MEMORY]; 

  const int gid = get_global_id(0);
  const int lid = get_local_id(0);
  const int gsize = get_global_size(0);
  const int lsize = get_local_size(0);
  const int warpBase = (lid >> BUCKET_WARP_LOG_SIZE) * DIVISIONS;
  const int numThreads = gsize;

  for (int i = lid; i < BUCKET_BLOCK_MEMORY; i += lsize)
    s_offset[i] = 0;

  barrier(CLK_LOCAL_MEM_FENCE);

  for (int tid = gid; tid < listsize; tid += numThreads) {
    float elem = input[tid];

    int idx  = DIVISIONS/2 - 1;
    int jump = DIVISIONS/4;
    float piv = pivotpoints[idx]; //s_pivotpoints[idx];

    while(jump >= 1){
      idx = (elem < piv) ? (idx - jump) : (idx + jump);
      piv = pivotpoints[idx]; //s_pivotpoints[idx];
      jump /= 2;
    }
    idx = (elem < piv) ? idx : (idx + 1);

    indice[tid] = 
      (atomic_add(&s_offset[warpBase+idx], 1U) << LOG_DIVISIONS)  + idx;
  }

  barrier(CLK_LOCAL_MEM_FENCE);

  int prefixBase = get_group_id(0) * BUCKET_BLOCK_MEMORY;

  for (int i = lid; i < BUCKET_BLOCK_MEMORY; i += lsize)
    prefixoffsets[prefixBase + i] = s_offset[i] & 0x07FFFFFFU;

}

__kernel void
bucketprefix (
    __global unsigned int* prefixoffsets,
    __global unsigned int* offsets,
    int blocks )
{

  const int tid = get_global_id(0);
  const int size = blocks * BUCKET_BLOCK_MEMORY;
  int sum = 0;

  for (int i = tid; i < size; i += DIVISIONS) {
    int x = prefixoffsets[i];
    prefixoffsets[i] = sum;
    sum += x;
  }
  offsets[tid] = sum;
}

__kernel void
bucketsort (__global const float* input , 
    __global const int* indice,
    __global float* output,
    __global const unsigned int* prefixoffsets,
    __global const unsigned int* offsets,
    const int listsize)
{
  const int grp_id = get_group_id(0);
  const int gid = get_global_id(0);
  const int lid = get_local_id(0);
  const int gsize = get_global_size(0);
  const int lsize = get_local_size(0);

  __local unsigned int s_offset[BUCKET_BLOCK_MEMORY]; 

  int prefixBase = grp_id * BUCKET_BLOCK_MEMORY;
  const int warpBase = (lid >> BUCKET_WARP_LOG_SIZE) * DIVISIONS;
  const int numThreads = gsize;

  for (int i = lid; i < BUCKET_BLOCK_MEMORY; i += lsize){
    s_offset[i] = offsets[i & (DIVISIONS - 1)] + prefixoffsets[prefixBase + i];
  }

  barrier(CLK_LOCAL_MEM_FENCE);

  for (int tid = gid; tid < listsize; tid += numThreads){
    float elem = input[tid];
    int id = indice[tid];
    output[s_offset[warpBase + (id & (DIVISIONS - 1))] + (id >>  LOG_DIVISIONS)] = elem;
  }
}

////////////////////////////////////////////////////////////////////////////////
// Main computation pass: compute per-workgroup partial histograms
////////////////////////////////////////////////////////////////////////////////
__kernel void
histogram1024 ( __global unsigned int* histoOutput, 
    __global const float* histoInput,
    const int listsize,
    const float minimum,
    const float maximum)
{
  __local unsigned int s_Hist[HISTOGRAM_BLOCK_MEMORY]; 

  const int gid = get_global_id(0);
  const int lid = get_local_id(0);
  const int gsize = get_global_size(0);
  const int lsize = get_local_size(0);

  //Per-warp substorage storage
  int mulBase = (lid >> BUCKET_WARP_LOG_SIZE);
  const int warpBase = IMUL(mulBase, HISTOGRAM_BIN_COUNT);

  //Clear shared memory storage for current threadblock before processing
  for(uint i = lid; i < HISTOGRAM_BLOCK_MEMORY; i+=lsize) {
    s_Hist[i] = 0;
  }


  //Read through the entire input buffer, build per-warp histograms
  barrier(CLK_LOCAL_MEM_FENCE);
  for(int pos = gid; pos < listsize; pos += gsize) {
    uint data4 = ((histoInput[pos] - minimum)/(maximum - minimum)) * HISTOGRAM_BIN_COUNT;

    atomic_add(&s_Hist[warpBase+(data4 & 0x3FFU)], 1U);
  }

  //Per-block histogram reduction
  barrier(CLK_LOCAL_MEM_FENCE);

  for(int pos = lid; pos < HISTOGRAM_BIN_COUNT; pos += lsize){
    uint sum = 0;
    for(int i = 0; i < HISTOGRAM_BLOCK_MEMORY; i+= HISTOGRAM_BIN_COUNT){ 
      sum += s_Hist[pos + i] & 0x07FFFFFFU;
    }
    atomic_add(&histoOutput[pos], sum);
  }
}
