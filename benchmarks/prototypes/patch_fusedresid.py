p = 'native/nano/cuda.cu'
t = open(p).read()

def rep(old, new):
    global t
    assert old in t, 'missing: ' + old[:90]
    t = t.replace(old, new, 1)

# 1) ctor env
rep("""        use_fused_elem = !(fe_env && fe_env[0] == '0' && fe_env[1] == '\\0');""",
"""        use_fused_elem = !(fe_env && fe_env[0] == '0' && fe_env[1] == '\\0');
        const char* fr_env = std::getenv("NANO_ENCODER_FUSED_RESID");
        use_fused_resid = !(fr_env && fr_env[0] == '0' && fr_env[1] == '\\0');""")

# 2) kernel before argmax_kernel
rep("__global__ void argmax_kernel",
r"""__global__ void axpy_bias_kernel(float* x, const float* y, const float* b, float scale,
                                   std::size_t n, int cols) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) x[i] = __fadd_rn(x[i], __fmul_rn(scale, __fadd_rn(y[i], b[i % cols])));
}

__global__ void argmax_kernel""")

# 3) member
rep("    bool use_fused_elem = true;",
"""    bool use_fused_elem = true;
    bool use_fused_resid = true;""")

# 4) enc_ff down bias+residual fusion
rep("""            bias_add_rows<<<blocks, 256>>>(device_output, down_b_dev, total, width);
            check(cudaGetLastError(), "launch CUDA down bias");
            if (residual_scale == 1.0f) {
                axpy_kernel<<<blocks, 256>>>(enc_x.data<float>(), device_output, total);
            } else {
                axpy_scaled_kernel<<<blocks, 256>>>(enc_x.data<float>(), device_output, residual_scale, total);
            }
            check(cudaGetLastError(), "launch CUDA resident residual");""",
"""            if (use_fused_resid) {
                axpy_bias_kernel<<<blocks, 256>>>(enc_x.data<float>(), device_output, down_b_dev,
                                                  residual_scale, total, width);
                check(cudaGetLastError(), "launch CUDA fused down bias/residual");
            } else {
                bias_add_rows<<<blocks, 256>>>(device_output, down_b_dev, total, width);
                check(cudaGetLastError(), "launch CUDA down bias");
                if (residual_scale == 1.0f) {
                    axpy_kernel<<<blocks, 256>>>(enc_x.data<float>(), device_output, total);
                } else {
                    axpy_scaled_kernel<<<blocks, 256>>>(enc_x.data<float>(), device_output, residual_scale, total);
                }
                check(cudaGetLastError(), "launch CUDA resident residual");
            }""")

# 5) enc_attn out bias+residual fusion
rep("""            bias_add_rows<<<blocks, 256>>>(final_out, out_b_dev, total, width);
            check(cudaGetLastError(), "launch CUDA attention out bias");
            axpy_kernel<<<blocks, 256>>>(enc_x.data<float>(), final_out, total);
            check(cudaGetLastError(), "launch CUDA resident attention residual");""",
"""            if (use_fused_resid) {
                axpy_bias_kernel<<<blocks, 256>>>(enc_x.data<float>(), final_out, out_b_dev,
                                                  1.0f, total, width);
                check(cudaGetLastError(), "launch CUDA fused attention bias/residual");
            } else {
                bias_add_rows<<<blocks, 256>>>(final_out, out_b_dev, total, width);
                check(cudaGetLastError(), "launch CUDA attention out bias");
                axpy_kernel<<<blocks, 256>>>(enc_x.data<float>(), final_out, total);
                check(cudaGetLastError(), "launch CUDA resident attention residual");
            }""")

# 6) enc_conv pw2 bias+residual fusion
rep("""            bias_add_rows<<<blocks, 256>>>(device_final, pw2_bias, total, width);
            check(cudaGetLastError(), "launch CUDA pointwise2 bias");
            axpy_kernel<<<blocks, 256>>>(enc_x.data<float>(), device_final, total);
            check(cudaGetLastError(), "launch CUDA resident convolution residual");""",
"""            if (use_fused_resid) {
                axpy_bias_kernel<<<blocks, 256>>>(enc_x.data<float>(), device_final, pw2_bias,
                                                  1.0f, total, width);
                check(cudaGetLastError(), "launch CUDA fused pointwise2 bias/residual");
            } else {
                bias_add_rows<<<blocks, 256>>>(device_final, pw2_bias, total, width);
                check(cudaGetLastError(), "launch CUDA pointwise2 bias");
                axpy_kernel<<<blocks, 256>>>(enc_x.data<float>(), device_final, total);
                check(cudaGetLastError(), "launch CUDA resident convolution residual");
            }""")

open(p, 'w').write(t)
print('fused resid integrated')
