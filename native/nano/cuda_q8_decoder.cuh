// Fixed-shape Cohere Nano decoder. A stream owns one request at a time under
// the backend mutex. Graphs retain only pointers into stable weight/arena buffers.
// The cross cache is write-once, read once per token. A lane consumes
// channels l,l+32,l+64,l+96. Co-locate all four keys in a single uint2
// and each pair of values in a half2. No change in the FP32 dot order.
__global__ void q8_pack_cross(const float* k, const float* v, const float* gain,
                              __half* keys, __half* values) {
    __shared__ float scratch[4];
    const int t = threadIdx.x, base = blockIdx.x * 128;
    const float x = k[base+t];
    const float ss = block_reduce_sum_par(x*x, scratch);
    const float scale = 1.f / sqrtf(ss / 128.f + 2.44140625e-10f);
    keys[base + (t%32)*4 + t/32] = __float2half_rn((x*scale)*gain[t]);
    values[base + (t/64)*64 + (t%32)*2 + (t/32)%2] = __float2half_rn(v[base+t]);
}

// Sixteen warps score eight keys each. For AV, two warps cover disjoint
// channel halves of each original eight-way stripe, retaining its FMA order.
template<int Chunks>
__global__ void q8_cross128(const float* query, const __half* keys, const __half* values,
                            const float* gain, const int* frames, float* out,
                            float* maxima, float* totals) {
    const int thread = threadIdx.x, lane = thread%32, warp = thread/32;
    const int start = (blockIdx.x % Chunks) * 128, head = blockIdx.x / Chunks;
    const int n = min(128,*frames-start);
    const int base = start*1024 + head*128;
    __shared__ float prob[128], peak[4], denom[4], partial[8][128];
    float q[4], ss = 0.f;
    #pragma unroll
    for (int j=0; j<4; ++j) {
        q[j] = query[head*128+lane+32*j];
        ss = __fadd_rn(ss,__fmul_rn(q[j],q[j]));
    }
    #pragma unroll
    for (int d=16; d; d/=2) ss += __shfl_down_sync(0xffffffffu,ss,d);
    ss = __shfl_sync(0xffffffffu,ss,0);
    const float norm = __fdiv_rn(1.f,sqrtf(__fadd_rn(ss/128.f,2.44140625e-10f)));
    #pragma unroll
    for (int j=0; j<4; ++j) q[j] = __fmul_rn(__fmul_rn(q[j],norm),gain[lane+32*j]);
    #pragma unroll 4
    for (int t=warp; t<n; t+=16) {
        const uint2 raw = reinterpret_cast<const uint2*>(keys+base+t*1024)[lane];
        const float2 a = __half22float2(__half2(__ushort_as_half(raw.x),__ushort_as_half(raw.x>>16)));
        const float2 b = __half22float2(__half2(__ushort_as_half(raw.y),__ushort_as_half(raw.y>>16)));
        float z = fmaf(q[0],a.x,0.f);
        z = fmaf(q[1],a.y,z);
        z = fmaf(q[2],b.x,z);
        z = fmaf(q[3],b.y,z);
        #pragma unroll
        for (int d=16; d; d/=2) z += __shfl_down_sync(0xffffffffu,z,d);
        if (!lane) prob[t] = z * 0.08838834764831844f;
    }
    __syncthreads();
    float mx = thread < n ? prob[thread] : -1.e30f;
    if (thread < 128) {
        #pragma unroll
        for (int d=16; d; d/=2) mx = fmaxf(mx,__shfl_down_sync(0xffffffffu,mx,d));
        if (!lane) peak[warp] = mx;
    }
    __syncthreads();
    if (thread < 128) {
        mx = fmaxf(fmaxf(peak[0],peak[1]),fmaxf(peak[2],peak[3]));
        float e = 0.f;
        if (thread < n) {
            e = nano_exp_scalar(prob[thread]-mx);
            prob[thread] = e;
        }
        #pragma unroll
        for (int d=16; d; d/=2) e += __shfl_down_sync(0xffffffffu,e,d);
        if (!lane) denom[warp] = e;
    }
    __syncthreads();
    const int stripe = warp%8, col = (warp/8)*64 + lane;
    float x=0.f, y=0.f;
    #pragma unroll 4
    for (int t=stripe; t<n; t+=8) {
        const float2 v = __half22float2(reinterpret_cast<const __half2*>(values+base+t*1024)[thread/256*32+lane]);
        const float p = prob[t];
        x = fmaf(p,v.x,x);
        y = fmaf(p,v.y,y);
    }
    partial[stripe][col] = x;
    partial[stripe][col+32] = y;
    __syncthreads();
    if (thread < 128) {
        float acc=0.f;
        #pragma unroll
        for (int w=0; w<8; ++w) acc += partial[w][thread];
        const float sum = ((denom[0]+denom[1])+denom[2])+denom[3];
        out[blockIdx.x*128+thread] = Chunks == 1 ? acc/sum : acc;
        if (!thread && Chunks > 1) {
            maxima[blockIdx.x] = mx;
            totals[blockIdx.x] = sum;
        }
    }
}

__global__ void q8_prompt_advance(int* cursor) { ++*cursor; }

// Each warp consumes 256 activations in two float4 loads per lane. Put
// the low four channels of every octet next to each other, then the high
// four. Reorder once per RMSNorm instead of reading strided sectors for
// every output row. Keep the original 128-thread FP32 reduction order.
__global__ void q8_decoder_norm(const float* x, float* y, const float* gain) {
    __shared__ float sums[4];
    const int t = threadIdx.x;
    float ss = 0.f, v[8];
    #pragma unroll
    for (int j=0; j<8; ++j) {
        v[j] = x[t+j*128];
        ss = __fadd_rn(ss,__fmul_rn(v[j],v[j]));
    }
    const float sum = block_reduce_sum_par(ss,sums);
    const float scale = __fdiv_rn(1.f,sqrtf(__fadd_rn(sum/1024.f,2.44140625e-10f)));
    #pragma unroll
    for (int j=0; j<8; ++j) {
        const int i = t+j*128;
        const int dst = (i&~255) + (i&4)*32 + ((i&248)>>1) + (i&3);
        y[dst] = __fmul_rn(__fmul_rn(v[j],scale),gain[i]);
    }
}

__device__ __forceinline__ void q8_choose(float& best, int& id, float v, int i) {
    if (v > best || (v == best && i < id)) { best = v; id = i; }
}

__device__ __forceinline__ void q8_warp_best(float& best, int& id) {
    #pragma unroll
    for (int d=16; d; d/=2) {
        const float v = __shfl_down_sync(0xffffffffu,best,d);
        const int i = __shfl_down_sync(0xffffffffu,id,d);
        q8_choose(best,id,v,i);
    }
}

// Tied logits choose the lowest vocabulary index. Vectorize all 16,384
// reads and reduce 16 warp winners with one block-wide barrier.
__global__ void q8_greedy(const float4* logits, int* cursor) {
    __shared__ float scores[16];
    __shared__ int ids[16];
    const int t = threadIdx.x;
    float best = -CUDART_INF_F;
    int id = 0x7fffffff;
    #pragma unroll
    for (int j=0; j<8; ++j) {
        const int index = t+j*512;
        const float4 v = logits[index];
        q8_choose(best,id,v.x,index*4);
        q8_choose(best,id,v.y,index*4+1);
        q8_choose(best,id,v.z,index*4+2);
        q8_choose(best,id,v.w,index*4+3);
    }
    q8_warp_best(best,id);
    if (!(t&31)) { scores[t/32] = best; ids[t/32] = id; }
    __syncthreads();
    if (t<32) {
        best = scores[t%16]; id = ids[t%16];
        q8_warp_best(best,id);
        if (!t) {
            const int next = *cursor+1;
            cursor[next+1] = id < 16384 ? id : 0;
            *cursor = next;
        }
    }
}

#ifdef NANO_CUDA_SM75_EXPERIMENT
#include "cuda_sm75_self.cuh"
#endif

class Q8Decoder {
    static constexpr int context = 512, frames = 512, layers = 4;
    static constexpr float eps = 2.44140625e-10f;
    struct State {
        float x[1024], h[1024], qkv[2048], attn[1024], gate[3072], logits[16384];
        float partial[8*4*128], mx[8*4], sum[8*4];
        float self_k[layers][context*512], self_v[layers][context*512];
        __half cross_k[layers][frames*1024], cross_v[layers][frames*1024];
        float bridge[frames*1024], k[frames*1024], v[frames*1024];
        float rotor[2][context*64];
        int sequence[2+context];  // frame count, position, prompt IDs, generated IDs
    };
    struct Layer {
        Q8View q, k, v, o, cq, ck, cv, co, gate, up, down;
        const float *sn, *qn, *kn, *cn, *cqn, *ckn, *fn;
    };
    DeviceBuffer arena;
    Layer layer[layers]{};
    Q8View embedding{}, bridge{};
    const float* final_gain = nullptr;
    cudaStream_t stream = nullptr;
    // Keyed by cross/self 128-frame chunk counts. Exact lengths are device inputs.
#ifdef NANO_CUDA_SM75_EXPERIMENT
    // Bucket 5 is the grouped prompt. Keep a separate entry for a
    // different template using the stock single-position prompt graph.
    cudaGraphExec_t graph[4][6]{};
#else
    cudaGraphExec_t graph[4][5]{};
#endif
    int active_frames = 0;
    size_t captures = 0, replays = 0, reads = 0, handoffs = 0;
    bool ready = false;

    void clear_graphs() {
        for (auto& group : graph) for (auto& exec : group) {
            if (exec) cudaGraphExecDestroy(exec);
            exec = nullptr;
        }
    }

    template<class Gain>
    void bind(Q8Engine& engine, const Model& model, Gain gain) {
        if (ready) return;
        arena.reserve(sizeof(State));
        if (!stream) check(cudaStreamCreate(&stream), "create Q8 decoder stream");
        const std::string root = "transf_decoder._decoder.";
        embedding = engine.view(model.get(root+"embedding.token_embedding.weight"),false);
        bridge = engine.view(model.get(root+"encoder_bridge.weight"),true);
        final_gain = gain(model.get(root+"final_norm.weight"));
        for (int i = 0; i < layers; ++i) {
            const auto base = root+"layers."+std::to_string(i)+".";
            auto proj = [&](const std::string& name, bool columns = false) {
                return engine.view(model.get(base+name+"_proj.weight"),columns);
            };
            auto norm = [&](const std::string& name) { return gain(model.get(base+name+"_norm.weight")); };
            layer[i] = {proj("self_attention.q"),proj("self_attention.k"),proj("self_attention.v"),
                proj("self_attention.o"),proj("cross_attention.q"),proj("cross_attention.k",true),
                proj("cross_attention.v",true),proj("cross_attention.o"),proj("ffn.gate"),
                proj("ffn.up"),proj("ffn.down"),norm("self"),norm("self_attention.q"),
                norm("self_attention.k"),norm("cross"),norm("cross_attention.q"),
                norm("cross_attention.k"),norm("ffn")};
        }
        std::vector<float> tables(2*context*64);
        for (int j = 0; j < 64; ++j) {
            const double frequency = 1.0 / std::pow(10000.0, 2.0*j/128);
            for (int t = 0; t < context; ++t) {
                tables[t*64+j] = float(std::cos(t*frequency));
                tables[(t+context)*64+j] = float(std::sin(t*frequency));
            }
        }
        check(cudaMemcpy(arena.data<State>()->rotor, tables.data(), tables.size()*sizeof(float),
                         cudaMemcpyHostToDevice), "upload Q8 decoder rotary table");
        ready = true;
    }

#ifdef NANO_CUDA_SM75_EXPERIMENT
    // Only the six-token template uses this graph. The five forced
    // positions share weights, while causal cache writes stay in order.
    // Cross K/V construction is finished, so bridge storage is now free.
    void prefill() {
        constexpr int m = 5, w = 1024;
        State* s = arena.data<State>();
        int* positions = s->sequence + 2 + context - m;
        float* x = s->bridge;
        float* h = x + m*w;
        float* qkv = h + m*w;
        float* attn = qkv + m*2*w;
        float* gate = attn + m*w;
        static_assert(8*m <= frames);
        const int cross_chunks = (active_frames+127)/128;
        auto norm = [&](const float* gain) {
            for (int j=0; j<m; ++j)
                q8_sm75_norm<<<1,128,0,stream>>>(x+j*w,h+j*w,gain);
        };
        q8_sm75_prompt_input<<<m,256,0,stream>>>(embedding,s->sequence+1,positions,x);
        for (int i=0; i<layers; ++i) {
            const auto& l = layer[i];
            norm(l.sn);
            if (i==layers-1) {
                q8_sm75_proj<Q8MV::QKV,w,true,m><<<256,128,0,stream>>>(l.k,l.v,{},h,qkv);
                for (int j=0; j<m; ++j)
                    decoder_cache_write<<<4,128,0,stream>>>(qkv+j*w,qkv+j*w+512,s->self_k[i],s->self_v[i],
                        l.kn,s->rotor[0],s->rotor[1],128,eps,positions+j);
                break;
            }
            q8_sm75_proj<Q8MV::QKV,w,true,m><<<512,128,0,stream>>>(l.q,l.k,l.v,h,qkv);
            for (int j=0; j<m; ++j)
                q8_sm75_self_one<true><<<8,512,0,stream>>>(qkv+2*j*w,s->self_k[i],s->self_v[i],
                    l.qn,positions+j,attn+j*w,s->mx,s->sum,s->rotor[0],s->rotor[1],l.kn);
            q8_sm75_proj<Q8MV::Residual,w,false,m><<<256,128,0,stream>>>(l.o,{},{},attn,x);
            norm(l.cn);
            q8_sm75_proj<Q8MV::Linear,w,true,m><<<256,128,0,stream>>>(l.cq,{},{},h,qkv);
            auto attend = [&](auto count) {
                constexpr int n = decltype(count)::value;
                for (int j=0; j<m; ++j) {
                    q8_cross128<n><<<8*n,512,0,stream>>>(qkv+j*w,s->cross_k[i],s->cross_v[i],l.cqn,
                        s->sequence,n == 1 ? attn+j*w : s->partial,s->mx,s->sum);
                    if constexpr (n != 1)
                        attn_fused2_reduce<<<8,128,0,stream>>>(s->partial,s->mx,s->sum,attn+j*w,8,128,n);
                }
            };
            switch (cross_chunks) {
                case 1: attend(std::integral_constant<int,1>{}); break;
                case 2: attend(std::integral_constant<int,2>{}); break;
                case 3: attend(std::integral_constant<int,3>{}); break;
                default: attend(std::integral_constant<int,4>{}); break;
            }
            q8_sm75_proj<Q8MV::Residual,w,false,m><<<256,128,0,stream>>>(l.co,{},{},attn,x);
            norm(l.fn);
            q8_sm75_proj<Q8MV::SwiGLU,w,true,m><<<1536,128,0,stream>>>(l.gate,l.up,{},h,gate);
            q8_sm75_proj<Q8MV::Residual,3072,false,m><<<256,128,0,stream>>>(l.down,{},{},gate,x);
        }
        check(cudaGetLastError(), "submit SM75 prompt prefill");
    }
#endif

    void step(Q8Engine& engine, int bucket) {
#ifdef NANO_CUDA_SM75_EXPERIMENT
        if (bucket == 5) { prefill(); return; }
#endif
        State* s = arena.data<State>();
        int* cursor = s->sequence+1;
        const int chunks = std::max(1,bucket), cross_chunks = (active_frames+127)/128;
        const float scale = 1.f / std::sqrt(128.f);
        auto norm = [&](const float* gain) {
#ifdef NANO_CUDA_SM75_EXPERIMENT
            if (engine.fast_norm(s->x,s->h,gain,stream)) return;
#endif
            q8_decoder_norm<<<1,128,0,stream>>>(s->x,s->h,gain);
        };
        auto reduce = [&](int count) {
            attn_fused2_reduce<<<8,128,0,stream>>>(s->partial,s->mx,s->sum,s->attn,8,128,count);
        };
        q8_embedding_row<<<1,256,0,stream>>>(embedding,0,s->x,cursor);
        for (int i = 0; i < layers; ++i) {
            const auto& w = layer[i];
            norm(w.sn);
            // A forced prompt token produces no logits. At the final layer
            // only its K/V survive into later positions. Pack those two rows
            // into the usual cache-writer input and omit the unused query.
            const bool cache_only = bucket == 0 && i == layers-1;
            if (cache_only)
                engine.mv<Q8MV::QKV,true>(w.k,s->h,s->qkv+1024,w.v,{},1,stream);
            else
                engine.mv<Q8MV::QKV,true>(w.q,s->h,s->qkv,w.k,w.v,1,stream);
#ifdef NANO_CUDA_SM75_EXPERIMENT
            const bool fast_self = !cache_only && engine.fast_self();
            if (!fast_self)
#endif
                decoder_cache_write<<<4,128,0,stream>>>(s->qkv+1024,s->qkv+1536,s->self_k[i],s->self_v[i],
                w.kn,s->rotor[0],s->rotor[1],128,eps,cursor);
            if (cache_only) break;
#ifdef NANO_CUDA_SM75_EXPERIMENT
            if (fast_self) {
                auto attend_self = [&](auto count) {
                    constexpr int n = decltype(count)::value;
                    q8_sm75_self<n,true><<<8*n,512,0,stream>>>(s->qkv,s->self_k[i],s->self_v[i],
                        w.qn,cursor,n == 1 ? s->attn : s->partial,s->mx,s->sum,s->rotor[0],s->rotor[1],w.kn);
                };
                switch (chunks) {
                    case 1:
                        q8_sm75_self_one<true><<<8,512,0,stream>>>(s->qkv,s->self_k[i],s->self_v[i],w.qn,
                            cursor,s->attn,s->mx,s->sum,s->rotor[0],s->rotor[1],w.kn);
                        break;
                    case 2: attend_self(std::integral_constant<int,2>{}); break;
                    case 3: attend_self(std::integral_constant<int,3>{}); break;
                    default: attend_self(std::integral_constant<int,4>{}); break;
                }
            } else
#endif
                attn_fused2_kernel<2,true><<<8*chunks,256,0,stream>>>(s->qkv,s->self_k[i],s->self_v[i],
                chunks == 1 ? s->attn : s->partial,s->mx,s->sum,8,4,128,512,0,scale,chunks,
                w.qn,s->rotor[0],s->rotor[1],eps,cursor);
            if (chunks != 1) reduce(chunks);
            engine.mv<Q8MV::Residual>(w.o,s->attn,s->x,{},{},1,stream);
            norm(w.cn);
            engine.mv<Q8MV::Linear,true>(w.cq,s->h,s->qkv,{},{},1,stream);
            auto attend = [&](auto count) {
                constexpr int n = decltype(count)::value;
                q8_cross128<n><<<8*n,512,0,stream>>>(s->qkv,s->cross_k[i],s->cross_v[i],w.cqn,
                    s->sequence,n == 1 ? s->attn : s->partial,s->mx,s->sum);
            };
            switch (cross_chunks) {
                case 1: attend(std::integral_constant<int,1>{}); break;
                case 2: attend(std::integral_constant<int,2>{}); break;
                case 3: attend(std::integral_constant<int,3>{}); break;
                default: attend(std::integral_constant<int,4>{}); break;
            }
            if (cross_chunks != 1) reduce(cross_chunks);
            engine.mv<Q8MV::Residual>(w.co,s->attn,s->x,{},{},1,stream);
            norm(w.fn);
            engine.mv<Q8MV::SwiGLU,true>(w.gate,s->h,s->gate,w.up,{},1,stream);
            engine.mv<Q8MV::Residual>(w.down,s->gate,s->x,{},{},1,stream);
        }
        if (bucket == 0) {
            q8_prompt_advance<<<1,1,0,stream>>>(cursor);
        } else {
            norm(final_gain);
            engine.mv<Q8MV::Linear,true>(embedding,s->h,s->logits,{},{},1,stream);
            q8_greedy<<<1,512,0,stream>>>(reinterpret_cast<const float4*>(s->logits),cursor);
        }
        check(cudaGetLastError(), "submit CUDA Q8 decoder step");
    }

    void submit(Q8Engine& engine, int bucket, bool eager) {
        if (eager) { step(engine,bucket); return; }
        auto& exec = graph[(active_frames-1)/128][bucket];
        if (!exec) {
            cudaGraph_t captured = nullptr;
            check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal), "capture Q8 token graph");
            try { step(engine,bucket); }
            catch (...) {
                cudaStreamEndCapture(stream,&captured);
                if (captured) cudaGraphDestroy(captured);
                throw;
            }
            check(cudaStreamEndCapture(stream,&captured), "finish Q8 token graph");
            const auto status = cudaGraphInstantiate(&exec,captured,0);
            cudaGraphDestroy(captured);
            check(status, "compile Q8 token graph");
            ++captures;
        }
        check(cudaGraphLaunch(exec,stream), "replay CUDA Q8 decoder");
        ++replays;
    }

public:
    ~Q8Decoder() {
        clear_graphs();
        if (stream) cudaStreamDestroy(stream);
        if (ready) std::fprintf(stderr,"CUDA Q8 decoder captures=%zu replays=%zu token_reads=%zu handoffs=%zu arena_bytes=%zu\n",
                                captures,replays,reads,handoffs,sizeof(State));
    }

    template<class Gain>
    void run(Q8Engine& engine, const Model& model, const Matrix& encoder, Q8Rows resident, int te,
             const std::vector<int>& prompt,
             int limit, int eos, std::vector<int>& generated, Gain gain) {
        const int plen = int(prompt.size());
        if (te < 1 || te > frames || (!resident.q && encoder.cols != 768) || plen < 1 || plen > 128 ||
            limit < 1 || limit > context-plen)
            throw std::runtime_error("Unsupported CUDA Q8 decoder shape or generation limit");
        bind(engine,model,gain);
        active_frames = te;
        State* s = arena.data<State>();
        // Stream 0 builds cross KV once. A blocking decoder stream observes
        // those writes before executing the prompt, including on graph reuse.
        if (resident.q) {
            ++handoffs;
        } else {
            check(cudaMemcpy(s->k,encoder.data.data(),size_t(te)*768*sizeof(float),cudaMemcpyHostToDevice),
                  "upload Q8 encoder features");
            resident = engine.quantize(s->k,te,768,768);
        }
        engine.project<Q8Op::Linear>(resident,te,{bridge,nullptr,s->bridge});
        const auto memory = engine.quantize(s->bridge,te,1024,1024);
        for (int i = 0; i < layers; ++i) {
            const auto& w = layer[i];
            engine.project<Q8Op::KV>(memory,te,{w.ck,nullptr,s->k},{w.cv,nullptr,s->v});
            q8_pack_cross<<<te*8,128>>>(s->k,s->v,w.ckn,s->cross_k[i],s->cross_v[i]);
            check(cudaGetLastError(), "normalize and pack Q8 cross cache");
        }
        int initial[130]{te,0};
        std::copy(prompt.begin(),prompt.end(),initial+2);
        check(cudaMemcpy(s->sequence,initial,(plen+2)*sizeof(int),cudaMemcpyHostToDevice),"seed Q8 prompt");
        const char* flag = std::getenv("NANO_CUDA_Q8_GRAPH");
        const bool eager = flag && std::strcmp(flag,"0")==0;
#ifdef NANO_CUDA_SM75_EXPERIMENT
        if (engine.fast_prompt(plen)) submit(engine,5,eager);
        else
#endif
            for (int i = 1; i < plen; ++i) submit(engine,0,eager);
        // Two-token bursts never cross a 128-key boundary and discard
        // at most one unused step after the first EOS.
        for (int pos = plen-1, end = pos+limit; pos < end;) {
            const int count = std::min({2,128-pos%128,end-pos});
            for (int i = 0; i < count; ++i) submit(engine,1+pos/128,eager);
            int ids[2];
            check(cudaMemcpyAsync(ids,s->sequence+3+pos,count*sizeof(int),cudaMemcpyDeviceToHost,stream),
                  "read Q8 token group");
            check(cudaStreamSynchronize(stream),"complete Q8 token group");
            ++reads;
            for (int i = 0; i < count; ++i) {
                if (ids[i] == eos) return;
                generated.push_back(ids[i]);
            }
            pos += count;
        }
    }
};
