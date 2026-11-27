// OpenCL C port of bfs-cuda/bfs.cu

//Structure to hold a node information
typedef struct
{
  int starting;
  int no_of_edges;
} Node;

__kernel void
Kernel(__global const Node* restrict d_graph_nodes, 
       __global const int* restrict d_graph_edges,
       __global char* restrict d_graph_mask,
       __global char* restrict d_updatind_graph_mask,
       __global const char *restrict d_graph_visited,
       __global int* restrict d_cost,
       const int no_of_nodes) 
{
  int tid = get_group_id(0) * get_local_size(0) + get_local_id(0);
  if( tid<no_of_nodes && d_graph_mask[tid])
  {
    d_graph_mask[tid]=0;
    const int num_edges = d_graph_nodes[tid].no_of_edges;
    const int starting = d_graph_nodes[tid].starting;

    for(int i=starting; i<(num_edges + starting); i++)
    {
      int id = d_graph_edges[i];
      if(!d_graph_visited[id])
      {
        d_cost[id]=d_cost[tid]+1;
        d_updatind_graph_mask[id]=1;
      }
    }
  }
}

__kernel void
Kernel2(__global char* restrict d_graph_mask,
        __global char* restrict d_updatind_graph_mask,
        __global char* restrict d_graph_visited,
        __global char* restrict d_over,
        const int no_of_nodes)
{
  int tid = get_group_id(0) * get_local_size(0) + get_local_id(0);
  if( tid<no_of_nodes && d_updatind_graph_mask[tid])
  {
    d_graph_mask[tid]=1;
    d_graph_visited[tid]=1;
    *d_over=1;
    d_updatind_graph_mask[tid]=0;
  }
}
