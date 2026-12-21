// CPU FP32 contiguous tensors. One forward scan and one reverse scan per row.
#include <algorithm>
extern "C" void scan(int B,int T,const float* h,const float* s,const float* local,float* out){
 for(int b=0;b<B;b++){
  float a[32]={},c[32]={};
  for(int t=0;t<T;t++){
   const int i=(b*T+t)*32;
   const float f=1.f/std::min(8,t+1),g=1.f/std::min(32,t+1);
   for(int k=0;k<32;k++){
    a[k]+=h[i+k]-(t>=8?h[i-256+k]:0.f);
    c[k]+=h[i+k]-(t>=32?h[i-1024+k]:0.f);
    out[i+k]=local[i+k]+a[k]*f*s[k]+c[k]*g*s[k+32];
   }
  }
 }
}
extern "C" void back(int B,int T,const float* h,const float* s,const float* grad,float* dh,float* ds){
 for(int b=0;b<B;b++){
  float a[32]={},c[32]={};
  for(int t=T-1;t>=0;t--){
   const int i=(b*T+t)*32;
   const float f=1.f/std::min(8,t+1),g=1.f/std::min(32,t+1);
   for(int k=0;k<32;k++){
    a[k]+=grad[i+k]*f-(t+8<T?grad[i+256+k]/8.f:0.f);
    c[k]+=grad[i+k]*g-(t+32<T?grad[i+1024+k]/32.f:0.f);
    dh[i+k]=a[k]*s[k]+c[k]*s[k+32];
    ds[k]+=h[i+k]*a[k];
    ds[k+32]+=h[i+k]*c[k];
   }
  }
 }
}
