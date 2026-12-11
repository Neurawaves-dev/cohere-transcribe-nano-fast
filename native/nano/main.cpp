#include "nano.hpp"
#include <nlohmann/json.hpp>
#include <cblas.h>
#include <unicode/uchar.h>
#include <unicode/utf8.h>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <sys/resource.h>

#ifdef NANO_CUDA
namespace nano { void configure_cuda(); }
#endif
#ifdef NANO_VULKAN
namespace nano { void configure_vulkan(); }
#endif
namespace {
using json = nlohmann::json;
using Clock = std::chrono::steady_clock;
using namespace nano;
double elapsed(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now()-start).count();
}
struct Request {
    std::string path, language="auto", mode="verbatim", timing="none", dump_dir;
    std::optional<std::string> supplied;
    int max_new_tokens=506;
};

// Upstream CohereAsrFeatureExtractor splits a long clip on a 100 ms minimum-energy
// window within the last 5 seconds of a 35 second chunk. The chunks do not overlap.
std::vector<size_t> boundaries(const std::vector<float>& pcm) {
    constexpr size_t chunk=35*16000, context=5*16000, window=1600;
    std::vector<size_t> cuts{0};
    while (pcm.size()-cuts.back()>chunk) {
        auto end=cuts.back()+chunk, best=end-context;
        double least=std::numeric_limits<double>::infinity();
        for (auto i=end-context; i<end-window; i+=window) {
            double energy=0;
            for (size_t j=i; j<i+window; ++j) energy+=double(pcm[j])*pcm[j];
            if (energy<least) {least=energy; best=i;}
        }
        cuts.push_back(best);
    }
    cuts.push_back(pcm.size());
    return cuts;
}
bool mostly_cjk(const std::vector<std::string>& parts) {
    int letters=0, cjk=0;
    for (const auto& part:parts) {
        for (int32_t i=0,n=static_cast<int32_t>(part.size()); i<n;) {
            UChar32 c;
            U8_NEXT(reinterpret_cast<const uint8_t*>(part.data()),i,n,c);
            if (!u_isalpha(c)) continue;
            ++letters;
            if ((c>=0x3400 && c<=0x4dbf) || (c>=0x4e00 && c<=0x9fff) ||
                (c>=0x20000 && c<=0x2a6df) || (c>=0x2a700 && c<=0x2ceaf) ||
                (c>=0xf900 && c<=0xfaff) || (c>=0x2f800 && c<=0x2fa1f) ||
                (c>=0x3040 && c<=0x30ff) || (c>=0x31f0 && c<=0x31ff) ||
                (c>=0xff66 && c<=0xff9f)) ++cjk;
        }
    }
    return 2*cjk>letters;
}
void dump_matrix(const std::string& dir,const char* name,const Matrix& matrix) {
    std::ofstream out(std::filesystem::path(dir)/(std::string(name)+".f32"),std::ios::binary);
    if (!out.write(reinterpret_cast<const char*>(matrix.data.data()),matrix.data.size()*sizeof(float)))
        throw std::runtime_error("Could not write parity matrix");
}
json transcribe(const Model& model,const std::string& directory,const Request& req) {
    if (req.timing!="none" && req.timing!="boundary" && req.timing!="ctc")
        throw std::invalid_argument("Expected none, boundary, or ctc for timestamps");
    if (req.supplied && req.timing=="none") throw std::invalid_argument("Alignment requires timestamps");
    if (req.max_new_tokens<0 || req.max_new_tokens>4096) throw std::invalid_argument("Invalid token limit");
    const auto begin=Clock::now();
    const auto pcm=read_audio(req.path);
    const auto cuts=boundaries(pcm);
    const auto read_s=elapsed(begin);
    std::vector<AlignmentChunk> retained;
    std::vector<std::string> parts;
    double feature_s=0, encoder_s=0, decoder_s=0, alignment_s=0;
    const bool timing=req.timing!="none", dump=!req.dump_dir.empty();
    if (dump && cuts.size()!=2) throw std::invalid_argument("Use single-chunk audio for parity dumps");
    for (size_t i=1; i<cuts.size(); ++i) {
        auto start=Clock::now();
        Matrix mel;
        Encoded states;
        bool have=false;
        if (!dump) {
            double feat_s=0;
            const float* pcm_ptr = pcm.data() + (cuts.size()==2 ? 0 : cuts[i-1]);
            const std::size_t pcm_len = cuts.size()==2 ? pcm.size() : cuts[i]-cuts[i-1];
            have = encode_pcm_device(model, pcm_ptr, pcm_len, timing, mel, states, &feat_s);
            if (have) {
                feature_s+=feat_s;
                encoder_s+=elapsed(start)-feat_s;
            }
        }
        if (!have) {
            mel=cuts.size()==2 ? features(model,pcm) :
                features(model,{pcm.begin()+cuts[i-1],pcm.begin()+cuts[i]});
            feature_s+=elapsed(start);
            start=Clock::now();
            states=encode(model,mel,timing || dump);
            encoder_s+=elapsed(start);
        }
        if (dump) {
            std::filesystem::create_directories(req.dump_dir);
            dump_matrix(req.dump_dir,"mel",mel);
            dump_matrix(req.dump_dir,"encoder",states.output);
            dump_matrix(req.dump_dir,"ctc_state",states.ctc_state);
            dump_matrix(req.dump_dir,"boundary_state",states.boundary_state);
        }
        if (!req.supplied) {
            start=Clock::now();
            auto part=decode(model,states.output,directory,req.language,req.mode,req.max_new_tokens);
            if (!part.empty()) parts.push_back(std::move(part));
            decoder_s+=elapsed(start);
        }
        if (timing) {
            states.output=Matrix();
            retained.push_back({std::move(mel),std::move(states)});
        }
    }
    const bool spaced=req.language!="ja" && req.language!="zh" && (req.language!="auto" || !mostly_cjk(parts));
    std::string text=req.supplied.value_or("");
    for (const auto& part:parts) {
        if (spaced && !text.empty()) text+=" ";
        text+=part;
    }
    json words=json::array();
    std::string error;
    if (timing) {
        auto start=Clock::now();
        const bool refine=req.timing=="boundary";
        const auto aligned=retained.size()==1 ?
            align(model,retained[0].mel,retained[0].encoded,directory,text,req.language,refine,&error) :
            align_chunks(model,retained,directory,text,req.language,refine,&error);
        for (const auto& w:aligned) words.push_back({{"text",w.text},{"timestamp",{w.start,w.end}}});
        alignment_s=elapsed(start);
    }
    struct rusage usage{};
    getrusage(RUSAGE_SELF,&usage);
    return {{"text",text},{"chunks",words},{"alignment_error",error.empty()?json(nullptr):json(error)},
            {"input",req.path},{"audio_seconds",pcm.size()/16000.0},{"audio_chunks",cuts.size()-1},
            {"stages_s",{{"read_and_split",read_s},{"features",feature_s},{"encoder",encoder_s},
                         {"decoder",decoder_s},{"alignment",alignment_s}}},
            {"inference_s",elapsed(begin)},{"peak_rss_kib",usage.ru_maxrss}};
}
}
int main(int argc,char** argv) {
    try {
        std::string model_dir="models/cohere-transcribe-2.0-nano",device="cpu";
        bool server=false;
        int threads=0, repeats=1;
        Request request;
        for (int i=1;i<argc;++i) {
            const std::string opt=argv[i];
            auto arg=[&]() -> std::string {
                if (++i>=argc) throw std::invalid_argument("Missing value for "+opt);
                return argv[i];
            };
            if (opt=="--help" || opt=="-h") {
                std::cout<<"nano [--model DIR] [--threads N] [--language LANG] [--mode verbatim|clean]\n"
                    "     [--timestamps | --timing none|boundary|ctc] [--align TEXT]\n"
                    "     [--benchmark N] [--max-new-tokens N] [--device cpu|cuda] WAV\n"
                    "     --jsonl reads one request per line, with a required audio path field.\n";
                return 0;
            } else if (opt=="--model") model_dir=arg();
            else if (opt=="--device") device=arg();
            else if (opt=="--threads") {threads=std::stoi(arg()); if (threads<1) throw std::invalid_argument("Expected positive threads");}
            else if (opt=="--language") request.language=arg();
            else if (opt=="--mode") request.mode=arg();
            else if (opt=="--timestamps") request.timing="boundary";
            else if (opt=="--timing") request.timing=arg();
            else if (opt=="--align") request.supplied=arg();
            else if (opt=="--max-new-tokens") request.max_new_tokens=std::stoi(arg());
            else if (opt=="--benchmark") repeats=std::stoi(arg());
            else if (opt=="--dump-dir") request.dump_dir=arg();
            else if (opt=="--jsonl") server=true;
            else if (opt.starts_with("-") || !request.path.empty()) throw std::invalid_argument("Unexpected argument "+opt);
            else request.path=opt;
        }
        if ((!server && request.path.empty()) || (server && !request.path.empty()) || repeats<1)
            throw std::invalid_argument("Provide one audio file or use --jsonl; see --help");
        if (device!="cpu") {
#ifdef NANO_CUDA
            if (device=="cuda") nano::configure_cuda();
            else
#endif
#ifdef NANO_VULKAN
            if (device=="vulkan") nano::configure_vulkan();
            else
#endif
            throw std::invalid_argument("Device unavailable in this build: "+device);
        }
#ifdef NANO_PANEL
        // Panel GEMM regions alternate with OpenBLAS pools; default to
        // sleeping OpenMP workers so the two pools do not spin against
        // each other. Respect explicit user settings.
        setenv("GOMP_SPINCOUNT", "0", 0);
        setenv("OMP_WAIT_POLICY", "PASSIVE", 0);
#endif
        if (threads==0 && !std::getenv("OPENBLAS_NUM_THREADS")) threads=6;
        if (threads) openblas_set_num_threads(threads);
        const auto start=Clock::now();
        nano::Model model(model_dir);
        const double load_s=elapsed(start);
        auto emit=[&](const Request& req){
            auto result=transcribe(model,model_dir,req);
            result["device"]=device;
            result["load_s"]=load_s;
            result["threads"]=openblas_get_num_threads();
            std::cout<<result.dump()<<std::endl;
        };
        if (server) {
            for (std::string line;std::getline(std::cin,line);) {
                try {
                    const auto row=json::parse(line);
                    auto req=request;
                    req.path=row.at("audio").get<std::string>();
                    req.language=row.value("language",req.language);
                    req.mode=row.value("mode",req.mode);
                    req.timing=row.value("timing",req.timing);
                    req.max_new_tokens=row.value("max_new_tokens",req.max_new_tokens);
                    if (row.contains("align")) req.supplied=row.at("align").get<std::string>();
                    if (req.supplied && !row.contains("timing") && req.timing=="none") req.timing="boundary";
                    emit(req);
                } catch (const std::exception& e) {std::cout<<json{{"error",e.what()}}.dump()<<std::endl;}
            }
        } else {
            if (request.supplied && request.timing=="none") request.timing="boundary";
            for (int i=0;i<repeats;++i) emit(request);
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr<<"nano: "<<e.what()<<"\n";
        return 1;
    }
}
