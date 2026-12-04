#include <cooperative_groups.h>
namespace cg = cooperative_groups;
constexpr int B = 256;

__device__ __forceinline__ double stencil(const double *w,const double*x,int i,int N,int nx,int ny) {
    const int xy=nx*ny;
    if(i<xy || i>=N-xy || i%nx==0 || i%nx==nx-1 || (i/nx)%ny==0 || (i/nx)%ny==ny-1) return 0.;
    return w[i]*x[i] - w[N+i]*x[i+1] - w[N+i-1]*x[i-1]
         - w[2*N+i]*x[i+nx] - w[2*N+i-nx]*x[i-nx]
         - w[3*N+i]*x[i+xy] - w[3*N+i-xy]*x[i-xy];
}
extern "C" __global__ void apply(const double*w,const double*x,double*y,int N,int nx,int ny) {
    for (int i=blockDim.x*blockIdx.x+threadIdx.x; i<N; i+=gridDim.x*blockDim.x)
        y[i]=stencil(w,x,i,N,nx,ny);
}
// Sum up to three scalars per thread across a cooperatively launched grid.
// Each block owns one result in scratch. All blocks read a common final sum.
template<int K> __device__ void reduce(double (&v)[K], double* tmp, cg::grid_group grid) {
    __shared__ double buf[K][B/32];
    int lane=threadIdx.x%32, warp=threadIdx.x/32;
    #pragma unroll
    for (int j=0;j<K;j++) {
        for(int d=16;d>0;d/=2) v[j]+=__shfl_down_sync(0xffffffff,v[j],d);
        if (!lane) buf[j][warp]=v[j];
    }
    __syncthreads();
    if (!warp) {
        #pragma unroll
        for(int j=0;j<K;j++) {
            double s=(lane<B/32)?buf[j][lane]:0.;
            for(int d=16;d>0;d/=2) s+=__shfl_down_sync(0xffffffff,s,d);
            if(!lane) tmp[j*gridDim.x+blockIdx.x]=s;
        }
    }
    grid.sync();
    // Each block computes the global result locally, eliminating a second grid barrier.
    __shared__ double result[K];
    #pragma unroll
    for(int j=0;j<K;j++) {
        double s=0.;
        for(int k=threadIdx.x;k<gridDim.x;k+=B) s+=tmp[j*gridDim.x+k];
        for(int d=16;d>0;d/=2) s+=__shfl_down_sync(0xffffffff,s,d);
        if(!lane) buf[j][warp]=s;
    }
    __syncthreads();
    if (!warp) {
        #pragma unroll
        for(int j=0;j<K;j++) {
            double s=(lane<B/32)?buf[j][lane]:0.;
            for(int d=16;d>0;d/=2) s+=__shfl_down_sync(0xffffffff,s,d);
            if(!lane) result[j]=s;
        }
    }
    __syncthreads();
    #pragma unroll
    for(int j=0;j<K;j++) v[j]=result[j];
}
extern "C" __global__ void pcg(const double*w,const double*b,double*x,double*work,double*tmp,
                                int*count,int N,int nx,int ny,double rtol) {
    cg::grid_group grid = cg::this_grid();
    int first=blockDim.x*blockIdx.x+threadIdx.x, stride=gridDim.x*blockDim.x;
    double *r=work,*p=work+N,*v=work+2*N;
    double init[3]={0.,0.,0.};
    for(int i=first;i<N;i+=stride){
        double res=b[i]-stencil(w,x,i,N,nx,ny), z=res/w[i];
        r[i]=res; p[i]=z;
        init[0]+=res*z; init[1]+=res*res; init[2]+=b[i]*b[i];
    }
    reduce(init,tmp,grid);
    double rho=init[0], cap=init[2]*rtol*rtol;
    if(init[1]<=cap){if(!first) *count=1;return;}
    for(int step=1;step<=500;step++){
        double pap[1]={0.};
        for(int i=first;i<N;i+=stride){v[i]=stencil(w,p,i,N,nx,ny);pap[0]+=p[i]*v[i];}
        // Ensure all blocks have finished reading the previous reduction scratch.
        grid.sync();
        reduce(pap,tmp,grid);
        double alpha=rho/pap[0], rz[2]={0.,0.};
        for(int i=first;i<N;i+=stride){
            x[i]+=alpha*p[i]; r[i]-=alpha*v[i]; v[i]=r[i]/w[i];
            rz[0]+=r[i]*v[i];rz[1]+=r[i]*r[i];
        }
        grid.sync();
        reduce(rz,tmp,grid);
        if(rz[1]<=cap){if(!first)*count=step+1;return;}
        double beta=rz[0]/rho;
        for(int i=first;i<N;i+=stride)p[i]=v[i]+beta*p[i];
        grid.sync();
        rho=rz[0];
    }
    if(!first)*count=-1;
}
