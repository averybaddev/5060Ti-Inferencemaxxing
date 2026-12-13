#include <cstdio>
template<int U> __global__ void rd(const int4* __restrict__ a, size_t n, int* out){
 int4 v[U]; size_t stride=(size_t)gridDim.x*blockDim.x; int s=0;
 for(size_t i=blockIdx.x*blockDim.x+threadIdx.x;i+(U-1)*stride<n;i+=U*stride){
  #pragma unroll
  for(int u=0;u<U;u++) v[u]=__ldcs(a+i+u*stride);
  #pragma unroll
  for(int u=0;u<U;u++) s^=v[u].x^v[u].y^v[u].z^v[u].w; }
 if(s==0x12345) *out=1; }
template<int U> float t(int4* a,size_t n,int* o,int blocks,int th){ cudaEvent_t e0,e1; cudaEventCreate(&e0); cudaEventCreate(&e1); float best=0;
 for(int r=0;r<5;r++){ cudaEventRecord(e0); rd<U><<<blocks,th>>>(a,n,o); cudaEventRecord(e1); cudaEventSynchronize(e1); float ms; cudaEventElapsedTime(&ms,e0,e1); float g=n*16.0/ms/1e6; if(g>best)best=g;} return best;}
int main(){ size_t bytes=2ull<<30, n=bytes/16; int4* a; int* o; cudaMalloc(&a,bytes); cudaMalloc(&o,4); cudaMemset(a,1,bytes);
 for(int b: {36*4,36*8,36*16,36*32}) printf("blocks %4d  U1 %.0f  U4 %.0f  U8 %.0f GB/s\n", b, t<1>(a,n,o,b,256), t<4>(a,n,o,b,256), t<8>(a,n,o,b,256)); }
