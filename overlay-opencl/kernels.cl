// OpenCL C port of the kernel in overlay-cuda/main.cu
// (template DetectionOverlayBox<T> instantiated for T = float3, the only
// type used by the host)

// CUDA's float3 is 12 bytes (OpenCL's float3 is 16 bytes), so the
// pixels are a packed struct of three floats
typedef struct { float x, y, z; } float3_t;

__kernel void DetectionOverlayBox(
  __global const float3_t*restrict input,
        __global float3_t*restrict  output,
  int imgWidth, int imgHeight,
  int x0, int y0, int boxWidth, int boxHeight,
  const float4 color) 
{
  const int box_x = get_group_id(0) * get_local_size(0) + get_local_id(0);
  const int box_y = get_group_id(1) * get_local_size(1) + get_local_id(1);
  
  if( box_x >= boxWidth || box_y >= boxHeight ) return;
  
  const int x = box_x + x0;
  const int y = box_y + y0;
  
  if( x >= imgWidth || y >= imgHeight ) return;
  
  float3_t px = input[ y * imgWidth + x ];
  
  const float alpha = color.w / 255.0f;
  const float ialph = 1.0f - alpha;
  
  px.x = alpha * color.x + ialph * px.x;
  px.y = alpha * color.y + ialph * px.y;
  px.z = alpha * color.z + ialph * px.z;
  
  output[y * imgWidth + x] = px;
}
