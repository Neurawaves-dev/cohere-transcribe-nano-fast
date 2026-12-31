// Included in cuda_q8.cuh only for the opt-in SM75 encoder experiment.
// This is an activation layout. The model pack and the weight views are unchanged.
// One int4 holds four adjacent frames of one packed four-channel word.
struct Q8Rows4 {
    int4* q;      // [ceil(M/4), K/4], each vector is [frame0, ..., frame3]
    float* d;     // [K/32, padded M], as in Q8Rows
    int k, pitch;
    Q8Rows4() = default;
    explicit Q8Rows4(Q8Rows a) : q(reinterpret_cast<int4*>(a.q)), d(a.d), k(a.k), pitch(a.pitch) {}
};

// Eight adjacent lanes still share one scale. The caller stores two or
// four packed results together so the consumer can use a single int4 load.
__device__ __forceinline__ int q8_r4_word(Q8Rows4 out, int row, int word, float4 v) {
    float mx = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    const unsigned mask = 0xffu << (threadIdx.x & 24);
    #pragma unroll
    for (int i = 4; i; i /= 2) mx = fmaxf(mx, __shfl_xor_sync(mask, mx, i, 8));
    const float inv = mx > 1.e-30f ? 127.f / mx : 0.f;
    if (!(word & 7)) out.d[(word / 8) * out.pitch + row] = mx * (1.f / 127.f);
    const char4 bytes = make_char4(q8_round(v.x,inv), q8_round(v.y,inv),
                                   q8_round(v.z,inv), q8_round(v.w,inv));
    int packed;
    memcpy(&packed, &bytes, sizeof(packed));
    return packed;
}

// Six warps per block as in q8_rms768. Reduce four independent rows with
// the identical FP32 sum tree. The last group may write into scratch padding.
template<bool Normalize>
__global__ void q8_r4_pack768(const float4* x, const float4* gain, Q8Rows4 out, int rows) {
    __shared__ float partial[4][6];
    const int t = threadIdx.x, base = blockIdx.x * 4;
    float4 v[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] = base+i < rows ? x[(base+i)*192+t] : make_float4(0,0,0,0);
        if constexpr (Normalize) {
            const float4 u = v[i];
            float ss = (u.x*u.x + u.y*u.y) + (u.z*u.z + u.w*u.w);
            #pragma unroll
            for (int j = 16; j; j /= 2) ss += __shfl_down_sync(0xffffffffu,ss,j);
            if (!(t & 31)) partial[i][t/32] = ss;
        }
    }
    if constexpr (Normalize) __syncthreads();
    int words[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float4 u = v[i];
        if constexpr (Normalize) {
            const float* s = partial[i];
            const float sum = (s[0]+s[1]) + (s[2]+s[3]) + (s[4]+s[5]);
            const float inv = rsqrtf(sum / 768.f + 2.44140625e-10f);
            const float4 w = gain[t];
            u = make_float4(u.x*inv*w.x,u.y*inv*w.y,u.z*inv*w.z,u.w*inv*w.w);
        }
        words[i] = q8_r4_word(out,base+i,t,u);
    }
    out.q[blockIdx.x*192+t] = make_int4(words[0],words[1],words[2],words[3]);
}

// A 32x64 or 64x64 tile, four frames x four columns per thread. Launch grid.x in
// groups of four column tiles. Each group traverses all frames before
// moving to the next panel, reusing the same weights across nearby CTAs.
template<Q8Op Op, int Height = 64>
__global__ __launch_bounds__(Height*4, (Height == 32 ? 5 : 3))
void q8_r4_tile(Q8Rows4 a, int rows, Q8Projection p0, Q8Projection p1,
                Q8Projection p2, Q8Rows4 next, float residual_scale, int first_row = 0) {
    constexpr bool pair = Op == Q8Op::SwiGLU || Op == Q8Op::GLU;
    static_assert(pair || Op == Q8Op::QKV || Op == Q8Op::Residual);
    static_assert(Height == 32 || Height == 64);
    constexpr int pitch = 68, apitch = Height+4;
    __shared__ __align__(16) int tile[2][8*(pitch+apitch)];
    const int t = threadIdx.x, tx = t & 15, ty = t / 16;
    const int m = (Height == 32 ? first_row : 0) + (blockIdx.x/4)*Height;
    const int row = m + ty*4;
    const int panel = blockIdx.y*4 + (blockIdx.x & 3);
    Q8Projection p = p0;
    if constexpr (Op == Q8Op::QKV) p = blockIdx.z == 0 ? p0 : (blockIdx.z == 1 ? p1 : p2);
    if constexpr (Op == Q8Op::SwiGLU) if (tx >= 8) p = p1;
    const int n = p.w.n;
    const int col = pair ? panel*32 + (tx & 7)*4 : panel*64 + tx*4;
    int wcol = col;
    if constexpr (Op == Q8Op::GLU) if (tx >= 8) wcol += n/2;

    // Four warps load weights. In the short tile the first two warps
    // also load activations. The full tile has four dedicated loaders.
    // Clamp only unused quads. Their results never reach a live output.
    // Padding by four words separates the eight transposed int4 stores.
    const int local = t & (2*Height-1);
    const int quad = min(m/4 + local/8, (rows-1)/4);
    const int* bq = reinterpret_cast<const int*>(p.w.q) + (ty&7)*n + wcol;
    const int4* aq = a.q + quad*(a.k/4) + (local&7);
    const int4* src = t < 128 ? reinterpret_cast<const int4*>(bq) : aq;
    const int step = t < 128 ? n*2 : 8;
    const int aslot = 8*pitch + (local&7)*apitch + (local/8)*4;
    const int slot = t < 128 ? ty*pitch + tx*4 : aslot;
    const float* dx0 = a.d + min(row, (rows-1)&~3);
    const uint2* dw0 = reinterpret_cast<const uint2*>(p.w.d + wcol);
    const int groups = a.k/32;
    int4 codes = __ldg(src), extra;
    if constexpr (Height == 32) if (t < 64) extra = __ldg(aq);
    float acc[4][4] = {};
    #pragma unroll 2
    for (int g = 0; g < groups; ++g) {
        int* bank = tile[g&1];
        const float4 d = __ldg(reinterpret_cast<const float4*>(dx0 + g*a.pitch));
        const uint2 s = __ldg(dw0 + g*(n/4));
        *reinterpret_cast<int4*>(bank + slot) = codes;
        if constexpr (Height == 32) {
            if (t < 64) *reinterpret_cast<int4*>(bank + aslot) = extra;
        }
        if (g+1 < groups) {
            codes = __ldg(src + (g+1)*step);
            if constexpr (Height == 32) if (t < 64) extra = __ldg(aq + (g+1)*8);
        }
        // This also retires all readers of the previous bank before reuse.
        __syncthreads();
        int dot[4][4] = {};
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int4 av = *reinterpret_cast<const int4*>(bank + 8*pitch + k*apitch + ty*4);
            const int4 bv = *reinterpret_cast<const int4*>(bank + k*pitch + tx*4);
            const int x[] = {av.x,av.y,av.z,av.w}, w[] = {bv.x,bv.y,bv.z,bv.w};
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j) dot[i][j] = __dp4a(x[i],w[j],dot[i][j]);
        }
        const float2 lo = __half22float2(__half2(__ushort_as_half(s.x),__ushort_as_half(s.x>>16)));
        const float2 hi = __half22float2(__half2(__ushort_as_half(s.y),__ushort_as_half(s.y>>16)));
        const float dx[] = {d.x,d.y,d.z,d.w}, dw[] = {lo.x,lo.y,hi.x,hi.y};
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            #pragma unroll
            for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(float(dot[i][j]),dx[i]*dw[j],acc[i][j]);
    }

    float4 bias = make_float4(0,0,0,0);
    if (p.bias) bias = *reinterpret_cast<const float4*>(p.bias + wcol);
    const float b[] = {bias.x,bias.y,bias.z,bias.w};
    if constexpr (pair) {
        // The gate lanes produce rows 0/1 and their partners produce 2/3.
        // Exchange half the dot results. Each activation is evaluated once.
        const bool upper = tx >= 8;
        const int first = row + (upper ? 2 : 0);
        int words[2];
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            float out[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float low = acc[i][j]+b[j], high = acc[i+2][j]+b[j];
                const float other = __shfl_xor_sync(0xffffffffu,upper ? low : high,8);
                const float gate = upper ? other : low, up = upper ? high : other;
                if constexpr (Op == Q8Op::SwiGLU) out[j] = (gate / (1.f+expf(-gate))) * up;
                else out[j] = gate / (1.f+expf(-up));
            }
            const float4 result = make_float4(out[0],out[1],out[2],out[3]);
            if constexpr (Op == Q8Op::SwiGLU) {
                if (row < rows) words[i] = q8_r4_word(next, first+i, col/4, result);
            } else if (first+i < rows) {
                *reinterpret_cast<float4*>(p.y + (first+i)*(n/2) + col) = result;
            }
        }
        if constexpr (Op == Q8Op::SwiGLU) {
            if (row < rows) {
                int4* dst = next.q + (row/4)*(n/4) + col/4;
                reinterpret_cast<int2*>(dst)[upper] = make_int2(words[0],words[1]);
            }
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (row+i >= rows) break;
            float4* dst = reinterpret_cast<float4*>(p.y + (row+i)*n + col);
            float4 result = make_float4(acc[i][0]+b[0],acc[i][1]+b[1],acc[i][2]+b[2],acc[i][3]+b[3]);
            if constexpr (Op == Q8Op::Residual) {
                const float4 old = *dst;
                result = make_float4(fmaf(residual_scale,result.x,old.x), fmaf(residual_scale,result.y,old.y),
                                     fmaf(residual_scale,result.z,old.z), fmaf(residual_scale,result.w,old.w));
            }
            *dst = result;
        }
    }
}

template<Q8Op Op>
inline void launch_q8_r4(Q8Rows4 a, int rows, Q8Projection p, Q8Projection b = {}, Q8Projection c = {},
                         Q8Rows4 next = {}, float scale = 1.f) {
    const int panels = Op == Q8Op::SwiGLU ? p.w.n/32 : p.w.n/64;
    const int depth = Op == Q8Op::QKV ? 3 : 1;
    const int tail = rows%64;
    if (tail && tail <= 32) {
        // A separate tail launch pays for itself only after four full
        // tiles. For shorter inputs issue a single grid of 32-row CTAs.
        const int bulk = rows < 257 ? 0 : rows-tail;
        if (bulk)
            q8_r4_tile<Op><<<dim3(4*(bulk/64),panels/4,depth),256>>>(a,rows,p,b,c,next,scale);
        const dim3 grid(4*((rows-bulk+31)/32),panels/4,depth);
        q8_r4_tile<Op,32><<<grid,128>>>(a,rows,p,b,c,next,scale,bulk);
    } else {
        const dim3 grid(4*((rows+63)/64),panels/4,depth);
        q8_r4_tile<Op><<<grid,256>>>(a,rows,p,b,c,next,scale);
    }
}
