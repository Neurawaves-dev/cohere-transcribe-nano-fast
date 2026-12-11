p = 'native/nano/cuda.cu'
t = open(p).read()

def rep(old, new):
    global t
    assert old in t, 'missing: ' + old[:90]
    t = t.replace(old, new, 1)

# 1) ctor env
rep("""        use_attn_fused = !(af_env && af_env[0] == '0' && af_env[1] == '\\0');""",
"""        use_attn_fused = !(af_env && af_env[0] == '0' && af_env[1] == '\\0');
        const char* ak_env = std::getenv("NANO_DECODER_ATTN_FP16KV");
        use_attn_fp16kv = !(ak_env && ak_env[0] == '0' && ak_env[1] == '\\0');""")

# 2) member
rep("    bool use_attn_fused = true;",
"""    bool use_attn_fused = true;
    bool use_attn_fp16kv = true;""")

# 3) kernels before attn_fused2_reduce
rep("__global__ void attn_fused2_reduce",
r"""__global__ void convert_f32_f16_kernel(const float* in, __half* out, std::size_t n) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2half(in[i]);
}

// Fused split-key attention with FP16 cross KV (chunk=128): same structure as
// attn_fused2_kernel but K/V loads are FP16 (halved KV traffic from DRAM).
__global__ void attn_fused2_fp16_kernel(const float* q, const __half* K, const __half* V,
                                   float* out_partial, float* chunk_max, float* chunk_sum,
                                   int heads, int kv_heads, int dim, int key_width,
                                   int length, float scale, int nchunks) {
    __shared__ float scores[128];
    __shared__ float partials[8][128];
    __shared__ float red[8];
    const int chunk = blockIdx.x % nchunks;
    const int head = blockIdx.x / nchunks;
    const int tid = threadIdx.x;
    const int lane = tid % 32;
    const int warp = tid / 32;
    const int group = heads / kv_heads;
    const int koff = (head / group) * dim;
    const float* qq = q + head * dim;
    const int k0 = chunk * 128;
    const int k1 = min(k0 + 128, length);
    const int nloc = k1 - k0;
    for (int t = warp; t < nloc; t += 8) {
        const __half* kk = K + std::size_t(k0 + t) * key_width + koff;
        float s = 0.f;
        for (int d = lane; d < dim; d += 32) s = fmaf(qq[d], __half2float(kk[d]), s);
        for (int delta = 16; delta > 0; delta /= 2) s += __shfl_down_sync(0xffffffffu, s, delta);
        if (lane == 0) scores[t] = s * scale;
    }
    __syncthreads();
    float mx = -1e30f;
    for (int i = tid; i < nloc; i += 256) mx = fmaxf(mx, scores[i]);
    mx = block_reduce_max_8(mx, red);
    float sum = 0.f;
    for (int i = tid; i < nloc; i += 256) {
        const float e = nano_exp_scalar(scores[i] - mx);
        scores[i] = e;
        sum += e;
    }
    sum = block_reduce_sum_8(sum, red);
    __syncthreads();
    float acc4[4] = {0.f, 0.f, 0.f, 0.f};
    const __half* vbase = V + koff;
    for (int t = warp; t < nloc; t += 8) {
        const float pp = scores[t];
        const __half* vv = vbase + std::size_t(k0 + t) * key_width;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int d = lane + 32 * j;
            if (d < dim) acc4[j] = fmaf(pp, __half2float(vv[d]), acc4[j]);
        }
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int d = lane + 32 * j;
        if (d < dim) partials[warp][d] = acc4[j];
    }
    __syncthreads();
    if (tid < dim) {
        float acc = 0.f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) acc += partials[w][tid];
        out_partial[(std::size_t(blockIdx.x) * 128) + tid] = acc;
    }
    if (tid == 0) {
        chunk_max[blockIdx.x] = mx;
        chunk_sum[blockIdx.x] = sum;
    }
}

__global__ void attn_fused2_reduce""")

# 4) session FP16 cross buffers + conversion after FP32 upload
rep("""        std::vector<DeviceBuffer> selfK(layers), selfV(layers), crossK(layers), crossV(layers);""",
"""        std::vector<DeviceBuffer> selfK(layers), selfV(layers), crossK(layers), crossV(layers);
        std::vector<DeviceBuffer> crossK16(layers), crossV16(layers);""")

rep("""            check(cudaMemcpy(crossV[layer].data<float>(), cross_kv[layer].v->data.data(),
                             static_cast<std::size_t>(te) * cross_width * sizeof(float),
                             cudaMemcpyHostToDevice),
                  "upload cross V");
        }""",
"""            check(cudaMemcpy(crossV[layer].data<float>(), cross_kv[layer].v->data.data(),
                             static_cast<std::size_t>(te) * cross_width * sizeof(float),
                             cudaMemcpyDeviceToDevice),
                  "upload cross V");
            if (use_attn_fp16kv) {
                crossK16[layer].reserve(static_cast<std::size_t>(te) * cross_width * sizeof(__half));
                crossV16[layer].reserve(static_cast<std::size_t>(te) * cross_width * sizeof(__half));
                const std::size_t total_cv = static_cast<std::size_t>(te) * cross_width;
                const unsigned int cv_blocks = static_cast<unsigned int>((total_cv + 255) / 256);
                convert_f32_f16_kernel<<<cv_blocks, 256>>>(crossK[layer].data<float>(),
                                                           crossK16[layer].data<__half>(), total_cv);
                convert_f32_f16_kernel<<<cv_blocks, 256>>>(crossV[layer].data<float>(),
                                                           crossV16[layer].data<__half>(), total_cv);
                check(cudaGetLastError(), "convert cross KV to FP16");
            }
        }""")

# 5) attention16 lambda after attention lambda (before generated_out.clear())
rep("""        generated_out.clear();""",
"""        auto attention16 = [&](const float* qq, const __half* K16, const __half* V16, float* out,
                             int kvh, int kw, int length) {
            SessScope _sp(sess_prof.get(), SP_ATTN);
            const float scale = 1.0f / sqrtf(static_cast<float>(dim));
            const int nchunks = (length + 127) / 128;
            attn_fused2_fp16_kernel<<<heads * nchunks, 256>>>(qq, K16, V16, dpart.data<float>(),
                dcmx.data<float>(), dcsum.data<float>(), heads, kvh, dim, kw, length, scale, nchunks);
            check(cudaGetLastError(), "launch decoder fused FP16 attention chunks");
            attn_fused2_reduce<<<heads, 128>>>(dpart.data<float>(), dcmx.data<float>(),
                dcsum.data<float>(), out, heads, dim, nchunks);
            check(cudaGetLastError(), "launch decoder fused FP16 attention reduce");
        };
        generated_out.clear();""")

# 6) cross call site dispatch
rep("""                attention(q, crossK[layer].data<float>(), crossV[layer].data<float>(), attn_out,
                          heads, cross_width, -1, cross_kv[layer].k->rows);""",
"""                if (use_attn_fp16kv && dim <= 128 &&
                    (cross_kv[layer].k->rows + 127) / 128 <= 16) {
                    attention16(q, crossK16[layer].data<__half>(), crossV16[layer].data<__half>(), attn_out,
                                heads, cross_width, cross_kv[layer].k->rows);
                } else {
                    attention(q, crossK[layer].data<float>(), crossV[layer].data<float>(), attn_out,
                              heads, cross_width, -1, cross_kv[layer].k->rows);
                }""")

open(p, 'w').write(t)
print('fp16 cross-KV attention integrated')
