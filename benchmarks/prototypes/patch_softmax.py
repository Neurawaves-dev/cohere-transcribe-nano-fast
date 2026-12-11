p = 'native/nano/cuda.cu'
t = open(p).read()

def rep(old, new, cnt=1):
    global t
    assert old in t, 'missing: ' + old[:90]
    t = t.replace(old, new, cnt)

# ctor env + member
rep("""        use_qfuse = !(qf_env && qf_env[0] == '0' && qf_env[1] == '\\0');""",
"""        use_qfuse = !(qf_env && qf_env[0] == '0' && qf_env[1] == '\\0');
        const char* so_env = std::getenv("NANO_ENCODER_SOFTMAX_ONLINE");
        use_softmax_online = !(so_env && so_env[0] == '0' && so_env[1] == '\\0');""")
rep("    bool use_qfuse = true;",
"""    bool use_qfuse = true;
    bool use_softmax_online = true;""")

# rename current batched softmax to _passes and add online kernel after it
rep("__global__ void softmax_rows_batched(float* x, int rows) {",
"""__global__ void softmax_rows_batched_passes(float* x, int rows) {""")

# insert online kernel before the passes kernel definition
rep("""__global__ void softmax_rows_batched_passes(float* x, int rows) {""",
r"""// Single-pass online softmax: elements held in registers, (max,sum) merged
// across threads in shared memory, one read + one write pass over the row.
__global__ void softmax_rows_batched_online(float* x, int rows) {
    __shared__ float sm[128];
    __shared__ float ss[128];
    const int head = blockIdx.x / rows;
    const int q = blockIdx.x % rows;
    float* row = x + std::size_t(head) * rows * rows + std::size_t(q) * rows;
    float v[8];
    float m = -1e30f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int i = threadIdx.x + 128 * k;
        v[k] = (i < rows) ? row[i] : -1e30f;
        m = fmaxf(m, v[k]);
    }
    float s = 0.f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int i = threadIdx.x + 128 * k;
        if (i < rows) s += expf(v[k] - m);
    }
    sm[threadIdx.x] = m;
    ss[threadIdx.x] = s;
    __syncthreads();
    for (int stride = 64; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            const float nm = fmaxf(sm[threadIdx.x], sm[threadIdx.x + stride]);
            ss[threadIdx.x] = ss[threadIdx.x] * expf(sm[threadIdx.x] - nm) +
                              ss[threadIdx.x + stride] * expf(sm[threadIdx.x + stride] - nm);
            sm[threadIdx.x] = nm;
        }
        __syncthreads();
    }
    const float inv = 1.0f / ss[0];
    const float gm = sm[0];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int i = threadIdx.x + 128 * k;
        if (i < rows) row[i] = expf(v[k] - gm) * inv;
    }
}

__global__ void softmax_rows_batched_passes(float* x, int rows) {""")

# call sites (both attention() and enc_attention() batched branches): conditional launch
old_call = """                softmax_rows_batched<<<heads * rows, 128>>>(sb, rows);"""
new_call = """                if (use_softmax_online && rows <= 1024) {
                    softmax_rows_batched_online<<<heads * rows, 128>>>(sb, rows);
                } else {
                    softmax_rows_batched_passes<<<heads * rows, 128>>>(sb, rows);
                }"""
n = t.count(old_call)
assert n == 2, f"expected 2 call sites, found {n}"
t = t.replace(old_call, new_call)

open(p, 'w').write(t)
print('online softmax integrated')
