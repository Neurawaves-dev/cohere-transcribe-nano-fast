// Experimental, unqualified T4 INT8 Tensor Core comparator. No default path
// calls this kernel. cuda_q8.cuh provides Q8Rows, Q8View and Q8Projection;
// the including translation unit must include <mma.h> at global scope.
//
// One warp owns a 16x16 output tile. The existing column-tiled source Q8
// layout groups four adjacent K codes per output column. Stage it and the
// already-quantized activation rows into the WMMA layout (A row-major, B
// column-major), zero-padding only invalid tail entries. Two signed K16
// MMAs calculate each original 32-code dot exactly in int32. Store the
// integer fragment to shared memory before applying the group's scales in
// scalar FP32, in exactly the same order as q8_tile. Never accumulate
// integers across independent GGUF scale groups.
template<Q8Op Op>
__global__ void q8_tensor_tile(Q8Rows a, int rows, Q8Projection p0,
                               Q8Projection p1, Q8Projection p2,
                               float residual_scale) {
    static_assert(Op == Q8Op::Linear || Op == Q8Op::Residual || Op == Q8Op::QKV);
    using namespace nvcuda::wmma;
    constexpr int tile = 16;
    __shared__ __align__(32) signed char as[2][tile*tile];
    __shared__ __align__(32) signed char bs[2][tile*tile];
    __shared__ __align__(32) int dot[tile*tile];

    const int lane = threadIdx.x;
    const int m = blockIdx.y*tile, n0 = blockIdx.x*tile;
    Q8Projection p = p0;
    if constexpr (Op == Q8Op::QKV)
        p = blockIdx.z == 0 ? p0 : (blockIdx.z == 1 ? p1 : p2);
    const int n = p.w.n;
    const auto* x = reinterpret_cast<const signed char*>(a.q);
    float acc[8] = {};
    for (int g = 0; g < a.k/32; ++g) {
        for (int i = lane; i < 2*tile*tile; i += 32) {
            const int s = i/(tile*tile), ij = i%(tile*tile);
            const int r = m + ij/tile, col = n0 + ij/tile;
            const int k = s*tile + ij%tile;
            as[s][ij] = r < rows ? x[size_t(r)*a.k + g*32 + k] : 0;
            bs[s][ij] = col < n ?
                p.w.q[((size_t(g)*8 + k/4)*n + col)*4 + k%4] : 0;
        }
        __syncwarp();
        fragment<accumulator,tile,tile,tile,int> d;
        fill_fragment(d, 0);
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            fragment<matrix_a,tile,tile,tile,signed char,row_major> xfrag;
            fragment<matrix_b,tile,tile,tile,signed char,col_major> wfrag;
            load_matrix_sync(xfrag, as[s], tile);
            load_matrix_sync(wfrag, bs[s], tile);
            mma_sync(d, xfrag, wfrag, d, false);
        }
        store_matrix_sync(dot, d, tile, mem_row_major);
        __syncwarp();
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int i = lane+j*32;
            const int r = m + i/tile, col = n0 + i%tile;
            if (r < rows && col < n) {
                const float dx = a.d[g*a.pitch + r];
                const float dw = __half2float(p.w.d[g*n + col]);
                acc[j] = fmaf(float(dot[i]), dx*dw, acc[j]);
            }
        }
        // All lanes finish consuming dot[] before the next store.
        __syncwarp();
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int i = lane+j*32;
        const int r = m + i/tile, col = n0 + i%tile;
        if (r >= rows || col >= n) continue;
        const float val = acc[j] + (p.bias ? p.bias[col] : 0.f);
        float* dst = p.y + size_t(r)*n + col;
        if constexpr (Op == Q8Op::Residual) *dst = fmaf(residual_scale, val, *dst);
        else *dst = val;
    }
}
