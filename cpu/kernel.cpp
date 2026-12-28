// Batch size one, single thread. Parameters are pre-packed into row-major buffers.
#include <algorithm>
#include <cmath>
#include <cassert>
using F=float;
template<int D, int R>
__attribute__((noinline)) void forward(const F* __restrict__ x,F* __restrict__ out,int n,
       const F* __restrict__ A,const F* __restrict__ B,const F* __restrict__ b,
       const F* __restrict__ Q,const F* __restrict__ V,const F* __restrict__ d) {
    alignas(64) F z[128],tmp[24]={};
    const F *src=x,*W=A;
    if constexpr(R!=0){
        for(int j=0;j<64;++j){
            #pragma omp simd
            for(int k=0;k<R;++k) tmp[k]+=x[j]*A[R*j+k];
        }
        src=tmp;W=B;
    }
    std::copy(b,b+n,z);
    for (int i=0;i<(R==0?64:R);++i) {
        const F*row=W+n*i;
        #pragma omp simd
        for(int j=0;j<n;++j) z[j]+=src[i]*row[j];
    }
    #pragma omp simd
    for(int j=0;j<n;++j) {
        F t=z[j],g=1+t*t,p=Q[(2*D-1)*n+j];
        for(int k=2*D-2;k>=0;--k)p=p*t+Q[k*n+j];
        F g2=g*g;
        z[j]=p/(D==4?g2*g2:g2*g);
    }
    for(int j=0;j<10;++j){
        F acc=0;
        #pragma omp simd reduction(+:acc)
        for(int k=0;k<n;++k)acc+=z[k]*V[n*j+k];
        out[j]=d[j]+acc;
    }
}
extern "C" void run(int D,int R,int n,int rows,int reps,const F *x,F*out,const F*A,const F*B,const F*b,const F*Q,const F*V,const F*d) {
   assert(n<=128 && n%16==0 && (D==3 || D==4) && (R==0||R==8||R==16||R==24));
   auto call=forward<4,0>;
   if(R==8)call=D==4?forward<4,8>:forward<3,8>;
   if(R==16)call=D==4?forward<4,16>:forward<3,16>;
   if(R==24)call=D==4?forward<4,24>:forward<3,24>;
   for(int i=0;i<reps;++i)for(int k=0;k<rows;++k)call(x+64*k,out+10*k,n,A,B,b,Q,V,d);
}
