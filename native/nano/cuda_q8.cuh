// Included by cuda.cu inside nano's private namespace. Packed Q8 CUDA-core path; SM75-derived kernels are capability gated.
// Two physical views of GGUF Q8_0, chosen once by pack_cuda_q8.py.
struct Q8View {
    const int8_t* q;
    const __half* d;
    int n, k;
};

struct Q8Rows {
    int* q;       // [M, K/4], four signed bytes per word
    float* d;     // [K/32, padded M]
    int k, pitch;
};

__device__ __forceinline__ int q8_round(float x, float inv) {
    return max(-127, min(127, __float2int_rn(x * inv)));
}

// Eight lanes own one 32-element scale group. The same primitive is used
// directly on the results of gate/up, without writing the hidden FP32 matrix.
__device__ __forceinline__ void q8_store4(Q8Rows out, int row, int word, float4 v) {
    float mx = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    const unsigned mask = 0xffu << (threadIdx.x & 24);
    #pragma unroll
    for (int i = 4; i; i /= 2) mx = fmaxf(mx, __shfl_xor_sync(mask, mx, i, 8));
    const float inv = mx > 1.e-30f ? 127.f / mx : 0.f;
    const char4 packed = make_char4(q8_round(v.x,inv), q8_round(v.y,inv),
                                    q8_round(v.z,inv), q8_round(v.w,inv));
    reinterpret_cast<char4*>(out.q)[row * (out.k / 4) + word] = packed;
    if (!(word & 7)) out.d[(word / 8) * out.pitch + row] = mx * (1.f / 127.f);
}

__global__ void q8_quantize(const float* x, int stride, Q8Rows out, int rows) {
    const int word = blockIdx.x * blockDim.x + threadIdx.x;
    if (word >= rows * (out.k / 4)) return;
    const int row = word / (out.k / 4), c = word % (out.k / 4);
    q8_store4(out, row, c, reinterpret_cast<const float4*>(x + row * stride)[c]);
}

// Nano encoder width = 768. Six warps read one row once, keeping the values
// live through RMS reduction and group quantization.
__global__ void q8_rms768(const float4* x, const float4* gain, Q8Rows out) {
    __shared__ float partial[6];
    const int t = threadIdx.x, r = blockIdx.x;
    float4 v = x[r * 192 + t];
    float ss = (v.x*v.x + v.y*v.y) + (v.z*v.z + v.w*v.w);
    #pragma unroll
    for (int i = 16; i; i /= 2) ss += __shfl_down_sync(0xffffffff, ss, i);
    if (!(t & 31)) partial[t / 32] = ss;
    __syncthreads();
    const float sum = (partial[0]+partial[1]) + (partial[2]+partial[3]) + (partial[4]+partial[5]);
    const float inv = rsqrtf(sum / 768.f + 2.44140625e-10f);
    const float4 w = gain[t];
    q8_store4(out, r, t, make_float4(v.x*inv*w.x, v.y*inv*w.y, v.z*inv*w.z, v.w*inv*w.w));
}

// One warp per 96-channel head. The three 32-element bands give the
// same 64,32,16,... sum tree as the 128-thread reference. RoPE partners
// are 48 channels apart: swap the two 16-lane halves and select a band.
__global__ void q8_qk96(float* q, float* k, const float* qw, const float* kw,
                        const float* cosines, const float* sines) {
    const int lane = threadIdx.x & 31;
    const int head = blockIdx.x*4 + threadIdx.x/32;
    float* x = (blockIdx.y ? k : q) + head*96;
    const float* w = blockIdx.y ? kw : qw;
    float a = x[lane], b = x[lane+32], c = x[lane+64];
    float ss = (__fmul_rn(a,a) + __fmul_rn(c,c)) + __fmul_rn(b,b);
    #pragma unroll
    for (int i = 16; i; i /= 2) ss += __shfl_xor_sync(0xffffffffu,ss,i);
    const float d = rsqrtf(ss / 96.f + 2.44140625e-10f);
    a *= d*w[lane]; b *= d*w[lane+32]; c *= d*w[lane+64];
    const float u = __shfl_xor_sync(0xffffffffu,a,16);
    const float v = __shfl_xor_sync(0xffffffffu,b,16);
    const float z = __shfl_xor_sync(0xffffffffu,c,16);
    const int offset = (head/8)*48;
    const float* co = cosines + offset;
    const float* sn = sines + offset;
    const int mid = lane < 16 ? lane+32 : lane-16;
    x[lane] = a*co[lane] - (lane < 16 ? v : z)*sn[lane];
    x[lane+32] = lane < 16 ? b*co[mid] - z*sn[mid] : b*co[mid] + u*sn[mid];
    x[lane+64] = c*co[lane+16] + (lane < 16 ? u : v)*sn[lane+16];
}

// Each lane owns one channel and four consecutive frames. Slide a
// four-sample register window over nine taps: 12 reads instead of 36.
// Each warp writes a complete Q8 group for the next pointwise projection.
__global__ void q8_depthwise9(const float* x, Q8Rows out, const float* w, const float* bias,
                              const float* mean, const float* var, const float* gain,
                              const float* shift, int rows) {
    const int ch = blockIdx.x*128 + threadIdx.x;
    const int first = blockIdx.y*4;
    const float* filter = w + ch*9;
    float a = first >= 4 ? x[(first-4)*768+ch] : 0.f;
    float b = first >= 3 ? x[(first-3)*768+ch] : 0.f;
    float c = first >= 2 ? x[(first-2)*768+ch] : 0.f;
    float sum[4] = {};
    #pragma unroll
    for (int tap = 0; tap < 9; ++tap) {
        const int r = first+tap-1;
        const float d = unsigned(r) < unsigned(rows) ? x[r*768+ch] : 0.f;
        const float h = filter[tap];
        sum[0] = fmaf(a,h,sum[0]); sum[1] = fmaf(b,h,sum[1]);
        sum[2] = fmaf(c,h,sum[2]); sum[3] = fmaf(d,h,sum[3]);
        a = b; b = c; c = d;
    }
    const float scale = gain[ch] * rsqrtf(var[ch] + 1.e-5f);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (first+i >= rows) return;
        const float v = (sum[i]+bias[ch]-mean[ch])*scale + shift[ch];
        const float y = v / (1.f + expf(-v));
        float mx = fabsf(y);
        #pragma unroll
        for (int j = 16; j; j /= 2) mx = fmaxf(mx,__shfl_xor_sync(0xffffffffu,mx,j));
        reinterpret_cast<int8_t*>(out.q)[(first+i)*768+ch] = q8_round(y,mx > 1.e-30f ? 127.f/mx : 0.f);
        if (!(ch & 31)) out.d[(ch/32)*out.pitch+first+i] = mx*(1.f/127.f);
    }
}

// A block computes 4x4 output positions for a band of 32 channels.
// The first 3x3 stride-two convolution feeds a second stride-two depthwise
// filter. Keep the intervening 9x9 feature tile in shared memory, including
// the halo, instead of writing the 64-bin, 256-channel activation to DRAM.
__global__ void q8_frontend_pair(const float* mel, const float* filter, const float* bias,
                                 const float* dw, const float* dw_bias, float* out, int frames) {
    __shared__ float patch[19][19];
    __shared__ float tile[9][9][32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    const int ch = blockIdx.z * 32 + lane;
    const int tb = blockIdx.y * 4, fb = blockIdx.x * 4;
    const int first_time = (frames+1)/2, out_time = (frames+3)/4;
    for (int i = threadIdx.x; i < 19*19; i += 256) {
        const int t = tb*4-3+i/19, f = fb*4-3+i%19;
        patch[i/19][i%19] = unsigned(t) < unsigned(frames) && unsigned(f) < 128
            ? mel[t*128+f] : 0.f;
    }
    float coeff[9];
    #pragma unroll
    for (int i = 0; i < 9; ++i) coeff[i] = filter[ch*9+i];
    __syncthreads();
    #pragma unroll 1
    for (int i = warp; i < 81; i += 8) {
        const int t = i/9, f = i%9;
        float value = 0.f;
        if (unsigned(tb*2-1+t) < unsigned(first_time) && unsigned(fb*2-1+f) < 64) {
            #pragma unroll
            for (int j = 0; j < 9; ++j)
                value = fmaf(patch[2*t+j/3][2*f+j%3],coeff[j],value);
            value += bias[ch];
            value /= 1.f + expf(-value);
        }
        tile[t][f][lane] = value;
    }
    __syncthreads();
    #pragma unroll
    for (int i = warp; i < 16; i += 8) {
        const int t = i/4, f = i%4;
        if (tb+t >= out_time) break;
        float sum = 0.f;
        #pragma unroll
        for (int j = 0; j < 9; ++j)
            sum = fmaf(tile[2*t+j/3][2*f+j%3][lane],dw[ch*9+j],sum);
        out[((tb+t)*32+fb+f)*256+ch] = sum + dw_bias[ch];
    }
}

__global__ void q8_bias_silu256(float* x, const float* bias) {
    const int i = blockIdx.x*256+threadIdx.x;
    const float v = x[i]+bias[threadIdx.x];
    x[i] = v/(1.f+expf(-v));
}

// The final frontend projection contracts channel-major patches. Read
// frequency-major projection output once, apply its bias/SiLU, then pack
// the transposed columns straight into the projection's Q8 input. The
// two padding columns keep four adjacent frequencies in separate banks.
__global__ void q8_frontend_pack(const float* x, const float* bias, Q8Rows out) {
    __shared__ float tile[16][66];
    const int t = threadIdx.x, row = blockIdx.y, band = blockIdx.x;
    const int channel = band*64 + t%64;
    const float b = bias[channel];
    #pragma unroll
    for (int j=0; j<4; ++j) {
        const int f = t/64 + 4*j;
        const float v = x[(row*16+f)*256+channel]+b;
        tile[f][t%64] = v/(1.f+expf(-v));
    }
    __syncthreads();
    const int f = (t%4)*4, c = t/4;
    q8_store4(out,row,band*256+t,make_float4(tile[f][c],tile[f+1][c],tile[f+2][c],tile[f+3][c]));
}

enum class Q8Op { Linear, Residual, SwiGLU, GLU, QKV, KV };
struct Q8Projection {
    Q8View w;
    const float* bias;
    float* y;
};

// 64x64 output tile. One warp holds two sets of 4x64 values, each lane
// computes a 4x4 microtile. Ping-pong the two shared banks to need only
// one barrier/group. Every DP4A accumulator resets at the GGUF scale boundary.
template<Q8Op Op>
__global__ __launch_bounds__(256, 4)
void q8_tile(Q8Rows a, int rows, Q8Projection p0, Q8Projection p1, Q8Projection p2,
             Q8Rows next, float residual_scale) {
    constexpr bool pair = Op == Q8Op::SwiGLU || Op == Q8Op::GLU;
    __shared__ __align__(16) int sa[2][8][68];
    __shared__ __align__(16) int sb[2][8][68];
    const int t = threadIdx.x, tx = t & 15, ty = t >> 4;
    const int m = blockIdx.y * 64, row = m + ty*4;
    // Whole warps retire before the first barrier for a short final tile.
    // The remaining four warps then stage both operands.
    const bool half_tile = m+32 >= rows;
    if (half_tile && t >= 128) return;
    Q8Projection p = p0;
    if constexpr (Op == Q8Op::QKV || Op == Q8Op::KV) p = blockIdx.z == 0 ? p0 : (blockIdx.z == 1 ? p1 : p2);
    if constexpr (Op == Q8Op::SwiGLU) if (tx >= 8) p = p1;
    const int n = p.w.n;
    int col = pair ? blockIdx.x * 32 + (tx & 7)*4 : blockIdx.x * 64 + tx*4;
    if constexpr (Op == Q8Op::GLU) if (tx >= 8) col += n/2;
    float acc[4][4] = {};
    for (int g = 0; g < a.k/32; ++g) {
        const int bank = g & 1;
        if (t < 128) {
            const int4 b = *reinterpret_cast<const int4*>(p.w.q + ((g*8 + ty)*n + col)*4);
            *reinterpret_cast<int4*>(&sb[bank][ty][tx*4]) = b;
        }
        if (t >= 128 || half_tile) {
            const int local = (t & 127) >> 1, r = m + local, j = (t & 1)*4;
            const int4 v = r < rows
                ? *reinterpret_cast<const int4*>(a.q + r*(a.k/4) + g*8 + j) : make_int4(0,0,0,0);
            sa[bank][j  ][local] = v.x; sa[bank][j+1][local] = v.y;
            sa[bank][j+2][local] = v.z; sa[bank][j+3][local] = v.w;
        }
        const float4 d = *reinterpret_cast<const float4*>(a.d + g*a.pitch + row);
        const __half2* scale = reinterpret_cast<const __half2*>(p.w.d + g*n + col);
        const float2 lo = __half22float2(scale[0]), hi = __half22float2(scale[1]);
        __syncthreads();
        int dot[4][4] = {};
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int4 av = *reinterpret_cast<const int4*>(&sa[bank][k][ty*4]);
            const int4 bv = *reinterpret_cast<const int4*>(&sb[bank][k][tx*4]);
            const int x[] = {av.x,av.y,av.z,av.w}, w[] = {bv.x,bv.y,bv.z,bv.w};
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j) dot[i][j] = __dp4a(x[i], w[j], dot[i][j]);
        }
        const float dx[] = {d.x,d.y,d.z,d.w}, dw[] = {lo.x,lo.y,hi.x,hi.y};
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            #pragma unroll
            for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(float(dot[i][j]), dx[i]*dw[j], acc[i][j]);
    }
    float4 bias = make_float4(0,0,0,0);
    if (p.bias) bias = *reinterpret_cast<const float4*>(p.bias + col);
    const float v[] = {bias.x,bias.y,bias.z,bias.w};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float out[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float val = acc[i][j] + v[j];
            if constexpr (pair) {
                // Both sides participate in the shuffle, including tail rows.
                const float other = __shfl_xor_sync(0xffffffffu, val, 8);
                if constexpr (Op == Q8Op::SwiGLU) out[j] = (val / (1.f + expf(-val))) * other;
                else out[j] = val / (1.f + expf(-other));
            } else out[j] = val;
        }
        if (row+i >= rows || (pair && tx >= 8)) continue;
        float4 result = make_float4(out[0],out[1],out[2],out[3]);
        if constexpr (Op == Q8Op::SwiGLU) {
            q8_store4(next, row+i, col/4, result);
        } else {
            const int stride = Op == Q8Op::GLU ? n/2 : n;
            float4* dst = reinterpret_cast<float4*>(p.y + (row+i)*stride + col);
            if constexpr (Op == Q8Op::Residual) {
                const float4 old = *dst;
                result = make_float4(fmaf(residual_scale,result.x,old.x), fmaf(residual_scale,result.y,old.y),
                                     fmaf(residual_scale,result.z,old.z), fmaf(residual_scale,result.w,old.w));
            }
            *dst = result;
        }
    }
}

// The token loop keeps its activations in FP32. Each warp streams one
// weight row. Eight bytes per lane never straddle a 32-code scale group.
enum class Q8MV { Linear, Residual, QKV, SwiGLU };

template<Q8MV Op, int K, bool Swizzled = false>
__global__ void q8_matvec(Q8View a, Q8View b, Q8View c, const float* x, float* y) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int idx = blockIdx.x * 4 + warp;
    int r = idx;
    Q8View w = a;
    if constexpr (Op == Q8MV::QKV) {
        if (r >= a.n) { r -= a.n; w = b; if (r >= b.n) { r -= b.n; w = c; } }
    }
    if constexpr (Op == Q8MV::SwiGLU) {
        r /= 2;
        if (warp & 1) w = b;
    }
    const uint2* weights = reinterpret_cast<const uint2*>(w.q + r*K);
    const __half* scales = w.d + r*(K/32);
    const float4* in = reinterpret_cast<const float4*>(x + blockIdx.y*K);
    float dot = 0.f;
    #pragma unroll 4
    for (unsigned v = lane; v < K/8; v += 32) {
        const uint2 packed = __ldcs(weights + v);
        const unsigned base = Swizzled ? 2*(v & ~31u) + lane : 2*v;
        const float4 lo = in[base], hi = in[base + (Swizzled ? 32 : 1)];
        const float l[] = {lo.x,lo.y,lo.z,lo.w}, h[] = {hi.x,hi.y,hi.z,hi.w};
        float p[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float u = float(int(packed.x << (24-8*j)) >> 24);
            const float v2 = float(int(packed.y << (24-8*j)) >> 24);
            p[j] = fmaf(h[j], v2, l[j]*u);
        }
        dot = fmaf((p[0]+p[1]) + (p[2]+p[3]), __half2float(scales[v/4]), dot);
    }
    #pragma unroll
    for (int i = 16; i; i /= 2) dot += __shfl_down_sync(0xffffffffu, dot, i);
    if constexpr (Op == Q8MV::SwiGLU) {
        __shared__ float up[2];
        if (!lane && (warp & 1)) up[warp/2] = dot;
        __syncthreads();
        if (!lane && !(warp & 1)) y[r] = (dot / (1.f + expf(-dot))) * up[warp/2];
    } else if (!lane) {
        if constexpr (Op == Q8MV::Residual) y[idx] += dot;
        else y[blockIdx.y*a.n + idx] = dot;
    }
}

__global__ void q8_embedding_row(Q8View emb, int id, float* x, const int* sequence = nullptr) {
    if (sequence) id = sequence[1 + sequence[0]];
    const int i = threadIdx.x;
    const int offset = id * 1024 + 4*i;
    const char4 v = *reinterpret_cast<const char4*>(emb.q + offset);
    const float d = __half2float(emb.d[offset/32]);
    reinterpret_cast<float4*>(x)[i] = make_float4(d*v.x,d*v.y,d*v.z,d*v.w);
}

#ifdef NANO_CUDA_SM75_EXPERIMENT
#include "cuda_q8_r4.cuh"
#include "cuda_sm75_softmax.cuh"
#include "cuda_sm75_norm.cuh"
#include "cuda_sm75_gelu.cuh"
#include "cuda_sm75_prompt.cuh"
#endif

#ifdef NANO_CUDA_Q8_TENSOR_EXPERIMENT
#include "cuda_q8_tensor.cuh"
#endif

#ifndef NANO_Q8_KERNELS_ONLY
class Q8Engine {
    DeviceBuffer weights;
    DeviceBuffer scratch[3];
    size_t uploaded = 0, matrices = 0, tiles = 0, vectors = 0;
#ifdef NANO_CUDA_Q8_TENSOR_EXPERIMENT
    bool tensor = false;
    size_t tensor_submissions = 0, tensor_stock_submissions = 0;
#endif

    Q8Rows workspace(int slot, int m, int k) {
        const int pitch = (m+31) & ~31;
        const size_t codes = size_t(pitch)*k;
        const size_t size = codes + codes/32*sizeof(float);
        auto& buf = scratch[slot];
        if (buf.size() < size) {
            buf.reserve(size);
            // The final tile can load a vector that includes unused scale lanes.
            check(cudaMemsetAsync(buf.data<void>(), 0, size), "initialize Q8 activation padding");
        }
        return {buf.data<int>(), reinterpret_cast<float*>(buf.data<int8_t>() + codes), k, pitch};
    }

#ifdef NANO_CUDA_SM75_EXPERIMENT
    // Backend chooses this once from the actual device, before model upload
    // or graph capture. A resident process never changes its kernel policy.
    using Mode = cuda_policy::Mode;
    Mode mode = Mode::Stock;
    size_t warp_calls = 0, warp_long = 0, warp_disabled = 0, warp_no_lt = 0;
    size_t norm_submissions = 0, self_submissions = 0, gelu_calls = 0;
    size_t prompt_groups = 0, proj_submissions = 0;
    DeviceBuffer erf_table;
    size_t r4_calls[513] = {}, r4_fallbacks = 0, r4_short_tails = 0;

    bool use_r4(int m) {
        if (mode != Mode::All && mode != Mode::R4) return false;
        if (m < 1 || m > 512) { ++r4_fallbacks; return false; }
        if (m%64 && m%64 <= 32) ++r4_short_tails;
        ++r4_calls[m];
        return true;
    }

    template<bool Normalize>
    Q8Rows4 pack_r4(const float* x, const float* gain, int m) {
        Q8Rows4 out(workspace(0,m,768));
        q8_r4_pack768<Normalize><<<(m+3)/4,192>>>(reinterpret_cast<const float4*>(x),
                                                   reinterpret_cast<const float4*>(gain),out,m);
        check(cudaGetLastError(), "pack four-row CUDA Q8 input");
        return out;
    }
#endif

public:
#ifdef NANO_CUDA_Q8_TENSOR_EXPERIMENT
    void configure_tensor(bool enabled) {
        if (matrices) throw std::logic_error("CUDA tensor mode must be chosen before weight upload");
        tensor = enabled;
    }
#endif
    ~Q8Engine() {
#ifdef NANO_CUDA_Q8_TENSOR_EXPERIMENT
        if (tensor) std::fprintf(stderr, "CUDA Q8 tensor selected=experimental-t4-int8-wmma "
            "tensor_projection_submissions=%zu stock_projection_submissions=%zu\n",
            tensor_submissions, tensor_stock_submissions);
#endif
#ifdef NANO_CUDA_SM75_EXPERIMENT
        if (matrices && mode != Mode::Stock) {
            const char* requested = cuda_policy::mode_name(mode);
            std::fprintf(stderr,"CUDA SM75 requested=%s warp_calls=%zu warp_long=%zu warp_disabled=%zu "
                                "warp_no_lt=%zu norm_submissions=%zu self_submissions=%zu gelu_calls=%zu "
                                "prompt_groups=%zu proj_submissions=%zu r4_outside_1_512=%zu "
                                "r4_short_tails=%zu r4_calls_by_frames=",
                         requested,warp_calls,warp_long,warp_disabled,warp_no_lt,norm_submissions,self_submissions,gelu_calls,
                         prompt_groups,proj_submissions,r4_fallbacks,r4_short_tails);
            for (int m=1; m<=512; ++m) if (r4_calls[m]) std::fprintf(stderr,"%d:%zu,",m,r4_calls[m]);
            std::fputc('\n',stderr);
        }
#endif
        if (matrices) std::fprintf(stderr,
            "CUDA Q8_0 matrices=%zu weight_bytes=%zu tile_launches=%zu gemv_submissions=%zu\n",
            matrices, weights.size(), tiles, vectors);
    }

#ifdef NANO_CUDA_SM75_EXPERIMENT
    void configure_mode(Mode selected) {
        if (matrices) throw std::logic_error("CUDA Q8 mode must be chosen before weight upload");
        mode = selected;
    }

    bool warp_requested() const { return mode == Mode::All || mode == Mode::Warp; }

    void record_softmax(bool used, int rows, bool online) {
        if (used) ++warp_calls;
        else if (!online) ++warp_disabled;
        else if (rows > 384) ++warp_long;
        else ++warp_no_lt;
    }

    bool fast_prompt(int plen) {
        if (plen != 6 || (mode != Mode::All && mode != Mode::Prompt)) return false;
        ++prompt_groups;
        return true;
    }

    bool fast_self() {
        if (mode != Mode::All && mode != Mode::Self) return false;
        ++self_submissions;
        return true;
    }

    bool fast_gelu(float* values, const float* bias, int* invalid, int frames) {
        if (mode != Mode::All && mode != Mode::Gelu) return false;
        if (!erf_table.size()) {
            Sm75ErfRow table[129];
            sm75_make_erf_table(table);
            erf_table.reserve(sizeof(table));
            check(cudaMemcpy(erf_table.data<void>(),table,sizeof(table),cudaMemcpyHostToDevice),
                  "upload SM75 erf coefficients");
        }
        sm75_boundary_gelu<<<frames,256>>>(values,bias,invalid,erf_table.data<Sm75ErfRow>());
        check(cudaGetLastError(), "launch SM75 checked boundary GELU");
        ++gelu_calls;
        return true;
    }

    bool fast_norm(const float* x, float* y, const float* gain, cudaStream_t stream) {
        if (mode != Mode::All && mode != Mode::Norm) return false;
        q8_sm75_norm<<<1,128,0,stream>>>(x,y,gain);
        check(cudaGetLastError(), "launch SM75 decoder norm");
        ++norm_submissions;
        return true;
    }
#endif

    void upload(const int8_t* src, size_t size, size_t offset, size_t total, size_t count) {
        if (matrices) throw std::runtime_error("A CUDA Q8 model is already resident");
        // A failed load may restart at offset zero. No view is accessible
        // until the loader validates the complete file and commits count.
        if (!offset) uploaded = 0;
        if (!src || !size || offset != uploaded || offset > total || size > total-offset ||
            (count != 0) != (size == total-offset) || (offset && weights.size() != total))
            throw std::runtime_error("Invalid CUDA Q8 upload range");
        if (!offset) weights.reserve(total);
        check(cudaMemcpy(weights.data<int8_t>()+offset,src,size,cudaMemcpyHostToDevice),
              "upload CUDA Q8 weights");
        uploaded += size;
        matrices = count;
    }

    Q8View view(const Tensor& w, bool columns) const {
        if (!w.packed() || w.column_tiles != columns || !matrices)
            throw std::runtime_error("Wrong CUDA Q8 weight layout");
        const int8_t* ptr = weights.data<int8_t>() + w.q8_offset;
        return {ptr, reinterpret_cast<const __half*>(ptr + w.q8_elements), w.shape[0], w.shape[1]};
    }

    Q8Rows quantize(const float* x, int m, int k, int stride) {
        Q8Rows a = workspace(0, m, k);
        q8_quantize<<<(m*(k/4)+255)/256,256>>>(x, stride, a, m);
        check(cudaGetLastError(), "quantize CUDA Q8 rows");
        return a;
    }

    Q8Rows normalized(const float* x, const float* gain, int m, int slot = 0) {
        Q8Rows a = workspace(slot, m, 768);
        q8_rms768<<<m,192>>>(reinterpret_cast<const float4*>(x), reinterpret_cast<const float4*>(gain), a);
        check(cudaGetLastError(), "normalize CUDA Q8 rows");
        return a;
    }

    Q8Rows depthwise(const float* x, int m, const float* w, const float* bias, const float* mean,
                     const float* var, const float* gain, const float* shift) {
        Q8Rows a = workspace(0, m, 768);
        q8_depthwise9<<<dim3(6,(m+3)/4),128>>>(x,a,w,bias,mean,var,gain,shift,m);
        check(cudaGetLastError(), "launch CUDA Q8 depthwise convolution");
        return a;
    }

    template<Q8Op Op>
    void project(Q8Rows a, int m, Q8Projection p, Q8Projection b = {}, Q8Projection c = {},
                 Q8Rows next = {}, float scale = 1.f) {
#ifdef NANO_CUDA_Q8_TENSOR_EXPERIMENT
        if (tensor) {
            if constexpr (Op == Q8Op::Linear || Op == Q8Op::Residual || Op == Q8Op::QKV) {
                const auto valid = [&](Q8Projection v) {
                    return v.w.q && v.w.d && v.y && v.w.k == a.k && v.w.n == p.w.n;
                };
                if (m > 0 && a.k > 0 && a.k%32 == 0 && p.w.n > 0 && valid(p) &&
                    (Op != Q8Op::QKV || (valid(b) && valid(c)))) {
                    const dim3 grid((p.w.n+15)/16, (m+15)/16, Op == Q8Op::QKV ? 3 : 1);
                    q8_tensor_tile<Op><<<grid,32>>>(a,m,p,b,c,scale);
                    check(cudaGetLastError(), "launch T4 INT8 Tensor Core Q8 projection");
                    ++tensor_submissions;
                    ++tiles;
                    return;
                }
            }
            ++tensor_stock_submissions;
        }
#endif
        const int groups = Op == Q8Op::SwiGLU ? p.w.n/32 : p.w.n/64;
        const dim3 grid(groups, (m+63)/64, Op == Q8Op::QKV ? 3 : (Op == Q8Op::KV ? 2 : 1));
        q8_tile<Op><<<grid,256>>>(a, m, p, b, c, next, scale);
        check(cudaGetLastError(), "launch CUDA Q8 projection");
        ++tiles;
    }

    void frontend(const float* x, const float* bias, int m, const Tensor& w, const float* b, float* y) {
        const Q8Rows a = workspace(0,m,4096);
        q8_frontend_pack<<<dim3(4,m),256>>>(x,bias,a);
        check(cudaGetLastError(), "pack CUDA Q8 frontend");
        project<Q8Op::Linear>(a,m,{view(w,true),b,y});
    }

    template<Q8Op Op>
    void encoder_projection(const float* x, const float* gain, int m, Q8Projection p,
                            Q8Projection b = {}, Q8Projection c = {}) {
        static_assert(Op == Q8Op::QKV || Op == Q8Op::GLU || Op == Q8Op::Residual);
#ifdef NANO_CUDA_SM75_EXPERIMENT
        if (p.w.k == 768 && p.w.n % 256 == 0 && use_r4(m)) {
            const auto a = pack_r4<Op != Q8Op::Residual>(x,gain,m);
            launch_q8_r4<Op>(a,m,p,b,c);
            check(cudaGetLastError(), "launch four-row CUDA Q8 encoder projection");
            tiles += (m >= 257 && m%64 && m%64 <= 32) ? 2 : 1;
            return;
        }
#endif
        const auto a = gain ? normalized(x,gain,m) : quantize(x,m,p.w.k,p.w.k);
        project<Op>(a,m,p,b,c);
    }

    void ffn(float* x, int m, const float* norm, const Tensor& gate, const Tensor& up,
             const float* gb, const float* ub, const Tensor& down, const float* db, float scale) {
#ifdef NANO_CUDA_SM75_EXPERIMENT
        if (use_r4(m)) {
            const auto a = pack_r4<true>(x,norm,m);
            Q8Rows4 hidden(workspace(1,m,2304));
            launch_q8_r4<Q8Op::SwiGLU>(a,m,{view(gate,true),gb,nullptr},{view(up,true),ub,nullptr},{},hidden);
            check(cudaGetLastError(), "launch four-row CUDA Q8 gate/up");
            launch_q8_r4<Q8Op::Residual>(hidden,m,{view(down,true),db,x},{},{},{},scale);
            check(cudaGetLastError(), "launch four-row CUDA Q8 down projection");
            tiles += (m >= 257 && m%64 && m%64 <= 32) ? 4 : 2;
            return;
        }
#endif
        const auto a = normalized(x, norm, m);
        const auto hidden = workspace(1, m, 2304);
        project<Q8Op::SwiGLU>(a, m, {view(gate,true),gb,nullptr}, {view(up,true),ub,nullptr}, {}, hidden);
        project<Q8Op::Residual>(hidden, m, {view(down,true),db,x}, {}, {}, {}, scale);
    }

    template<Q8MV Op, bool Swizzled = false>
    void mv(Q8View a, const float* x, float* y, Q8View b = {}, Q8View c = {}, int rows = 1, cudaStream_t stream = nullptr) {
        const dim3 grid((a.n+b.n+c.n)/4, rows);
#ifdef NANO_CUDA_SM75_EXPERIMENT
        if constexpr (Swizzled && Op != Q8MV::Residual) {
            if ((mode == Mode::All || mode == Mode::Proj) && rows == 1 && a.k == 1024 && a.n < 16384) {
                q8_sm75_proj<Op,1024,true,1><<<grid,128,0,stream>>>(a,b,c,x,y);
                check(cudaGetLastError(), "launch SM75 decoder projection");
                ++proj_submissions;
                ++vectors;
                return;
            }
        }
#endif
        if (a.k == 1024) q8_matvec<Op,1024,Swizzled><<<grid,128,0,stream>>>(a,b,c,x,y);
        else if (!Swizzled && a.k == 3072) q8_matvec<Op,3072><<<grid,128,0,stream>>>(a,b,c,x,y);
        else throw std::runtime_error("Unsupported CUDA Q8 decoder width");
        check(cudaGetLastError(), "launch CUDA Q8 decoder projection");
        ++vectors;
    }

    void linear(const Tensor& w, const float* x, int m, int stride, float* y) {
        if (w.column_tiles) {
            const auto weight = view(w,true);
            project<Q8Op::Linear>(quantize(x,m,weight.k,stride), m, {weight,nullptr,y});
        } else {
            mv<Q8MV::Linear>(view(w,false), x, y, {}, {}, m);
        }
    }
};
#endif  // NANO_Q8_KERNELS_ONLY
