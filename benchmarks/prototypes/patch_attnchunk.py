p = 'native/nano/cuda.cu'
t = open(p).read()

def rep(old, new):
    global t
    assert old in t, 'missing: ' + old[:90]
    t = t.replace(old, new, 1)

# ctor env
rep("""        use_attn_fused = !(af_env && af_env[0] == '0' && af_env[1] == '\\0');""",
"""        use_attn_fused = !(af_env && af_env[0] == '0' && af_env[1] == '\\0');
        const char* ac_env = std::getenv("NANO_DECODER_ATTN_CHUNK64");
        use_attn_chunk64 = !(ac_env && ac_env[0] == '0' && ac_env[1] == '\\0');""")

# template the fused2 kernel on chunk size
rep("""__global__ void attn_fused2_kernel(const float* q, const float* K, const float* V,""",
"""template<int CHUNK>
__global__ void attn_fused2_kernel(const float* q, const float* K, const float* V,""")
rep("""    __shared__ float scores[128];""",
"""    __shared__ float scores[CHUNK];""")
rep("""    const int k0 = chunk * 128;
    const int k1 = min(k0 + 128, length);""",
"""    const int k0 = chunk * CHUNK;
    const int k1 = min(k0 + CHUNK, length);""")

# member
rep("    bool use_attn_fused = true;",
"""    bool use_attn_fused = true;
    bool use_attn_chunk64 = true;""")

# dispatch: adaptive chunk size by length
rep("""            if (use_attn_fused && dim <= 128) {
                const int nchunks = (length + 127) / 128;
                if (nchunks <= 16) {
                    attn_fused2_kernel<<<heads * nchunks, 256>>>(qq, K, V, dpart.data<float>(),
                        dcmx.data<float>(), dcsum.data<float>(), heads, kvh, dim, kw, length, scale, nchunks);
                    check(cudaGetLastError(), "launch decoder fused attention chunks");
                    attn_fused2_reduce<<<heads, 128>>>(dpart.data<float>(), dcmx.data<float>(),
                        dcsum.data<float>(), out, heads, dim, nchunks);
                    check(cudaGetLastError(), "launch decoder fused attention reduce");
                    return;
                }
            }""",
"""            if (use_attn_fused && dim <= 128) {
                const int chunk = (use_attn_chunk64 && length <= 256) ? 64 : 128;
                const int nchunks = (length + chunk - 1) / chunk;
                if (nchunks <= 16) {
                    if (chunk == 64) {
                        attn_fused2_kernel<64><<<heads * nchunks, 256>>>(qq, K, V, dpart.data<float>(),
                            dcmx.data<float>(), dcsum.data<float>(), heads, kvh, dim, kw, length, scale, nchunks);
                    } else {
                        attn_fused2_kernel<128><<<heads * nchunks, 256>>>(qq, K, V, dpart.data<float>(),
                            dcmx.data<float>(), dcsum.data<float>(), heads, kvh, dim, kw, length, scale, nchunks);
                    }
                    check(cudaGetLastError(), "launch decoder fused attention chunks");
                    attn_fused2_reduce<<<heads, 128>>>(dpart.data<float>(), dcmx.data<float>(),
                        dcsum.data<float>(), out, heads, dim, nchunks);
                    check(cudaGetLastError(), "launch decoder fused attention reduce");
                    return;
                }
            }""")

open(p, 'w').write(t)
print('adaptive chunk integrated')
