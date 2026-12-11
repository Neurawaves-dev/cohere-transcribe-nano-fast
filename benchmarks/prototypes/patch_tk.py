p = 'native/nano/cuda.cu'
t = open(p).read()

def rep(old, new):
    global t
    assert old in t, 'missing: ' + old[:90]
    t = t.replace(old, new, 1)

# 1. templated plain kernel after matrix_vector_i8g64 definition
anchor = """    if (lane == 0) y[row] = sum;
}
"""
assert t.count(anchor) >= 1
tk_kernel = anchor + """
// Template-K variant: constant trip count enables full unroll/scheduling
// (bench: down K=3072 x0.979-0.984 consistent; lm_head K=1024 neutral).
template <int K>
__global__ void matrix_vector_i8g64_tk(const int8_t* W, const float* scales, const float* x, float* y,
                                       int rows) {
    const int row = (blockIdx.x * (blockDim.x / 32)) + threadIdx.x / 32;
    if (row >= rows) return;
    const int lane = threadIdx.x % 32;
    const uint2* wrow = reinterpret_cast<const uint2*>(W + std::size_t(row) * K);
    const float* srow = scales + std::size_t(row) * (K / 64);
    float acc = 0.f;
    #pragma unroll
    for (int v = lane; v < K / 8; v += 32) {
        uint2 raw = __ldcs(wrow + v);
        const uint32_t words[2] = {raw.x, raw.y};
        const float4* x4 = reinterpret_cast<const float4*>(x + v * 8);
        float4 xa = x4[0], xb = x4[1];
        const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
        float p[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float w = (float)(((int32_t)(words[i >> 2] << (24 - ((i & 3) * 8)))) >> 24);
            p[i & 3] = fmaf(w, xs[i], p[i & 3]);
        }
        float part = (p[0] + p[1]) + (p[2] + p[3]);
        acc = fmaf(part, srow[v >> 3], acc);
    }
    float sum = acc;
    for (int delta = 16; delta > 0; delta /= 2) sum += __shfl_down_sync(0xffffffffu, sum, delta);
    if (lane == 0) y[row] = sum;
}
"""
t = t.replace(anchor, tk_kernel, 1)

# 2. ctor env
rep("""        const char* fe_env = std::getenv("NANO_ENCODER_FUSED_ELEM");""",
"""        const char* tk_env = std::getenv("NANO_CUDA_I8_TK");
        use_i8tk = !(tk_env && tk_env[0] == '0' && tk_env[1] == '\\0');
        const char* fe_env = std::getenv("NANO_ENCODER_FUSED_ELEM");""")

# 3. member
rep("    bool use_fused_elem = true;",
"""    bool use_fused_elem = true;
    bool use_i8tk = true;""")

# 4. dispatch in gemv lambda (K==3072 only)
rep("""                if (const I8Weight* iw = cached_i8_weights(w)) {
                    matrix_vector_i8g64<<<(w.shape[0] + 3) / 4, 128>>>(iw->w.data<int8_t>(), iw->scales.data<float>(), in, out,
                                                             w.shape[1], w.shape[0]);""",
"""                if (const I8Weight* iw = cached_i8_weights(w)) {
                    if (use_i8tk && w.shape[1] == 3072) {
                        matrix_vector_i8g64_tk<3072><<<(w.shape[0] + 3) / 4, 128>>>(
                            iw->w.data<int8_t>(), iw->scales.data<float>(), in, out, w.shape[0]);
                    } else {
                        matrix_vector_i8g64<<<(w.shape[0] + 3) / 4, 128>>>(iw->w.data<int8_t>(), iw->scales.data<float>(), in, out,
                                                             w.shape[1], w.shape[0]);
                    }""")

open(p, 'w').write(t)
print('tk integrated (K=3072 plain only)')
