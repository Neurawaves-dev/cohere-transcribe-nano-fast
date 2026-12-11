#include <cstdio>
#include <chrono>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>
#include <cublasLt.h>
int main(){
    cublasLtHandle_t lt; cublasLtCreate(&lt);
    auto med=[&](std::vector<double> v){ std::sort(v.begin(),v.end()); return v[v.size()/2]; };
    // per-call pattern from lt_gemm cache-hit path: desc create + setattr TRANSA
    // + 3 layout creates + 3 layout destroys + desc destroy (no matmul)
    std::vector<double> t1;
    for(int r=0;r<15;r++){
        auto t0=std::chrono::steady_clock::now();
        const int REPS=200;
        for(int i=0;i<REPS;i++){
            cublasLtMatmulDesc_t op;
            cublasLtMatmulDescCreate(&op,CUBLAS_COMPUTE_32F,CUDA_R_32F);
            cublasOperation_t ta=CUBLAS_OP_N;
            cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_TRANSA,&ta,sizeof(ta));
            cublasLtMatrixLayout_t Ad,Bd,Cd;
            cublasLtMatrixLayoutCreate(&Ad,CUDA_R_32F,768,313,768);
            cublasLtMatrixLayoutCreate(&Bd,CUDA_R_32F,768,313,768);
            cublasLtMatrixLayoutCreate(&Cd,CUDA_R_32F,313,313,313);
            cublasLtMatrixLayoutDestroy(Ad);
            cublasLtMatrixLayoutDestroy(Bd);
            cublasLtMatrixLayoutDestroy(Cd);
            cublasLtMatmulDescDestroy(op);
        }
        double us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-t0).count()/REPS;
        t1.push_back(us);
    }
    printf("desc+layouts create/destroy per lt_gemm call: median %.2f us (min %.2f, max %.2f)\n",
           med(t1), *std::min_element(t1.begin(),t1.end()), *std::max_element(t1.begin(),t1.end()));
    cublasLtDestroy(lt);
    return 0;
}
