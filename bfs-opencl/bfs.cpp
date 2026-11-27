#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <chrono>
#include "ocl_common.h"

#define MAX_THREADS_PER_BLOCK 256

#include "util.h"

//Structure to hold a node information
struct Node
{
  int starting;
  int no_of_edges;
};

// Kernel and Kernel2: see kernels.cl

void run_bfs_cpu(int no_of_nodes, Node *h_graph_nodes, int edge_list_size,
    int *h_graph_edges, char *h_graph_mask, char *h_updating_graph_mask,
    char *h_graph_visited, int *h_cost_ref)
{
  char stop;
  do{
    //if no thread changes this value then the loop stops
    stop=0;
    for(int tid = 0; tid < no_of_nodes; tid++ )
    {
      if (h_graph_mask[tid] == 1){ 
        h_graph_mask[tid]=0;
        for(int i=h_graph_nodes[tid].starting; 
            i<(h_graph_nodes[tid].no_of_edges + h_graph_nodes[tid].starting); i++){
          int id = h_graph_edges[i];  // node id is connected with node tid
          if(!h_graph_visited[id]){   // if node id has not been visited, enter the body below
            h_cost_ref[id]=h_cost_ref[tid]+1;
            h_updating_graph_mask[id]=1;
          }
        }
      }    
    }

    for(int tid=0; tid< no_of_nodes ; tid++ )
    {
      if (h_updating_graph_mask[tid] == 1){
        h_graph_mask[tid]=1;
        h_graph_visited[tid]=1;
        stop=1;
        h_updating_graph_mask[tid]=0;
      }
    }
  }
  while(stop);
}

void Usage(int argc, char**argv){
  fprintf(stderr,"Usage: %s [--spirv[=file]] <input_file>\n", argv[0]);
}

//Apply BFS on a Graph
void run_bfs_gpu(int no_of_nodes, Node *h_graph_nodes, int edge_list_size,
    int *h_graph_edges, char *h_graph_mask, char *h_updating_graph_mask,
    char *h_graph_visited, int *h_cost, ocl_env &env)
{
  cl_kernel k_kernel = ocl_kernel(env, "Kernel");
  cl_kernel k_kernel2 = ocl_kernel(env, "Kernel2");

  cl_mem d_graph_nodes = ocl_buffer(env, CL_MEM_READ_WRITE, sizeof(Node)*no_of_nodes);
  OCL_CHECK(clEnqueueWriteBuffer(env.queue, d_graph_nodes, CL_TRUE, 0, sizeof(Node)*no_of_nodes, h_graph_nodes, 0, NULL, NULL));

  cl_mem d_graph_edges = ocl_buffer(env, CL_MEM_READ_WRITE, sizeof(int)*edge_list_size);
  OCL_CHECK(clEnqueueWriteBuffer(env.queue, d_graph_edges, CL_TRUE, 0, sizeof(int)*edge_list_size, h_graph_edges, 0, NULL, NULL));

  cl_mem d_graph_mask = ocl_buffer(env, CL_MEM_READ_WRITE, sizeof(char)*no_of_nodes);
  OCL_CHECK(clEnqueueWriteBuffer(env.queue, d_graph_mask, CL_TRUE, 0, sizeof(char)*no_of_nodes, h_graph_mask, 0, NULL, NULL));

  cl_mem d_updating_graph_mask = ocl_buffer(env, CL_MEM_READ_WRITE, sizeof(char)*no_of_nodes);
  OCL_CHECK(clEnqueueWriteBuffer(env.queue, d_updating_graph_mask, CL_TRUE, 0, sizeof(char)*no_of_nodes, h_updating_graph_mask, 0, NULL, NULL));

  cl_mem d_graph_visited = ocl_buffer(env, CL_MEM_READ_WRITE, sizeof(char)*no_of_nodes);
  OCL_CHECK(clEnqueueWriteBuffer(env.queue, d_graph_visited, CL_TRUE, 0, sizeof(char)*no_of_nodes, h_graph_visited, 0, NULL, NULL));

  cl_mem d_cost = ocl_buffer(env, CL_MEM_READ_WRITE, sizeof(int)*no_of_nodes);
  OCL_CHECK(clEnqueueWriteBuffer(env.queue, d_cost, CL_TRUE, 0, sizeof(int)*no_of_nodes, h_cost, 0, NULL, NULL));

  char h_over;
  cl_mem d_over = ocl_buffer(env, CL_MEM_READ_WRITE, sizeof(char));

  // setup execution parameters
  size_t grid = (no_of_nodes + MAX_THREADS_PER_BLOCK - 1) / MAX_THREADS_PER_BLOCK;
  size_t threads = MAX_THREADS_PER_BLOCK;

  ocl_set_args(k_kernel, d_graph_nodes, d_graph_edges, d_graph_mask, d_updating_graph_mask,
               d_graph_visited, d_cost, no_of_nodes);
  ocl_set_args(k_kernel2, d_graph_mask, d_updating_graph_mask, d_graph_visited, d_over, no_of_nodes);

  long time = 0;
  do {
    h_over = 0;
    OCL_CHECK(clEnqueueWriteBuffer(env.queue, d_over, CL_TRUE, 0, sizeof(char), &h_over, 0, NULL, NULL));

    OCL_CHECK(clFinish(env.queue));
    auto start = std::chrono::steady_clock::now();

    ocl_launch1(env, k_kernel, grid, threads);
    ocl_launch1(env, k_kernel2, grid, threads);

    OCL_CHECK(clFinish(env.queue));
    auto end = std::chrono::steady_clock::now();
    time += std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();

    OCL_CHECK(clEnqueueReadBuffer(env.queue, d_over, CL_TRUE, 0, sizeof(char), &h_over, 0, NULL, NULL));
  } while(h_over);

  printf("Total kernel execution time : %f (us)\n", time * 1e-3f);

  // copy result from device to host
  OCL_CHECK(clEnqueueReadBuffer(env.queue, d_cost, CL_TRUE, 0, sizeof(int)*no_of_nodes, h_cost, 0, NULL, NULL));

  clReleaseMemObject(d_graph_nodes);
  clReleaseMemObject(d_graph_edges);
  clReleaseMemObject(d_graph_mask);
  clReleaseMemObject(d_updating_graph_mask);
  clReleaseMemObject(d_graph_visited);
  clReleaseMemObject(d_cost);
  clReleaseMemObject(d_over);
  clReleaseKernel(k_kernel);
  clReleaseKernel(k_kernel2);
}

//----------------------------------------------------------
//--cambine:  main function
//--author:    created by Jianbin Fang
//--date:    25/01/2011
//----------------------------------------------------------
int main(int argc, char * argv[])
{
  int no_of_nodes;
  int edge_list_size;
  FILE *fp;
  Node* h_graph_nodes;
  char *h_graph_mask, *h_updating_graph_mask, *h_graph_visited;
  char *input_f;
  ocl_options opt = ocl_parse_args(argc, argv);
  if(argc!=2){
    Usage(argc, argv);
    exit(0);
  }

  input_f = argv[1];
  printf("Reading File\n");
  //Read in Graph from a file
  fp = fopen(input_f,"r");
  if(!fp){
    printf("Error Reading graph file %s\n", input_f);
    return 1;
  }

  int source = 0;

  fscanf(fp,"%d",&no_of_nodes);

  // allocate host memory
  h_graph_nodes = (Node*) malloc(sizeof(Node)*no_of_nodes);
  h_graph_mask = (char*) malloc(sizeof(char)*no_of_nodes);
  h_updating_graph_mask = (char*) malloc(sizeof(char)*no_of_nodes);
  h_graph_visited = (char*) malloc(sizeof(char)*no_of_nodes);

  int start, edgeno;   
  // initalize the memory
  for(int i = 0; i < no_of_nodes; i++){
    fscanf(fp,"%d %d",&start,&edgeno);
    h_graph_nodes[i].starting = start;
    h_graph_nodes[i].no_of_edges = edgeno;
    h_graph_mask[i]=0;
    h_updating_graph_mask[i]=0;
    h_graph_visited[i]=0;
  }
  //read the source node from the file
  fscanf(fp,"%d",&source);
  source=0;
  //set the source node as 1 in the mask
  h_graph_mask[source]=1;
  h_graph_visited[source]=1;
  fscanf(fp,"%d",&edge_list_size);
  int id,cost;
  int* h_graph_edges = (int*) malloc(sizeof(int)*edge_list_size);
  for(int i=0; i < edge_list_size ; i++){
    fscanf(fp,"%d",&id);
    fscanf(fp,"%d",&cost);
    h_graph_edges[i] = id;
  }

  if(fp) fclose(fp);    
  // allocate mem for the result on host side
  int *h_cost = (int*) malloc(sizeof(int)*no_of_nodes);
  int *h_cost_ref = (int*)malloc(sizeof(int)*no_of_nodes);
  for(int i=0;i<no_of_nodes;i++){
    h_cost[i]=-1;
    h_cost_ref[i] = -1;
  }
  h_cost[source]=0;
  h_cost_ref[source]=0;    

  ocl_env env;
  ocl_init(env, opt);

  printf("run bfs (#nodes = %d) on device\n", no_of_nodes);
  run_bfs_gpu(no_of_nodes,h_graph_nodes,edge_list_size,h_graph_edges, 
      h_graph_mask, h_updating_graph_mask, h_graph_visited, h_cost, env);  

  printf("run bfs (#nodes = %d) on host (cpu) \n", no_of_nodes);
  // initalize the memory again
  for(int i = 0; i < no_of_nodes; i++){
    h_graph_mask[i]=0;
    h_updating_graph_mask[i]=0;
    h_graph_visited[i]=0;
  }
  //set the source node as 1 in the mask
  source=0;
  h_graph_mask[source]=1;
  h_graph_visited[source]=1;
  run_bfs_cpu(no_of_nodes,h_graph_nodes,edge_list_size,h_graph_edges, 
      h_graph_mask, h_updating_graph_mask, h_graph_visited, h_cost_ref);

  // verify
  compare_results<int>(h_cost_ref, h_cost, no_of_nodes);

  free(h_graph_nodes);
  free(h_graph_mask);
  free(h_updating_graph_mask);
  free(h_graph_visited);
  free(h_cost);
  free(h_cost_ref);

  return 0;
}
