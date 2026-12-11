#include "nano.hpp"
#include <sndfile.h>
#include <samplerate.h>
#include <fftw3.h>
#include <cblas.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>

namespace nano {
std::vector<float> read_audio(const std::string& path) {
    SF_INFO info{};
    std::unique_ptr<SNDFILE, decltype(&sf_close)> f(sf_open(path.c_str(), SFM_READ, &info), sf_close);
    if (!f) throw std::runtime_error("Cannot decode " + path + ": " + sf_strerror(nullptr));
    if (info.frames <= 0 || info.samplerate <= 0 || info.channels <= 0)
        throw std::runtime_error("Audio has no usable frames");
    std::vector<float> mono(info.frames), buffer(size_t(info.channels)*4096);
    for (sf_count_t i=0; i<info.frames;) {
        auto n = std::min<sf_count_t>(4096, info.frames-i);
        if (sf_readf_float(f.get(), buffer.data(), n) != n) throw std::runtime_error("Incomplete audio stream");
        for (int j=0; j<n; ++j) {
            const auto* frame = buffer.data()+size_t(j)*info.channels;
            mono[i+j] = std::accumulate(frame,frame+info.channels,0.0f)/info.channels;
            if (!std::isfinite(mono[i+j])) throw std::runtime_error("Non-finite audio sample");
        }
        i += n;
    }
    if (info.samplerate == 16000) return mono;
    const double ratio = 16000.0/info.samplerate;
    std::vector<float> output(size_t(std::ceil(mono.size()*ratio))+1);
    SRC_DATA task{};
    task.data_in = mono.data();
    task.input_frames = info.frames;
    task.data_out = output.data();
    task.output_frames = static_cast<long>(output.size());
    task.src_ratio = ratio;
    task.end_of_input = 1;
    const auto err = src_simple(&task, SRC_SINC_BEST_QUALITY, 1);
    if (err || task.input_frames_used != info.frames)
        throw std::runtime_error(std::string("Resampling failed: ") + src_strerror(err));
    output.resize(task.output_frames_gen);
    return output;
}

Matrix features(const Model& model, const std::vector<float>& pcm) {
    constexpr int fft = 512, bins = fft/2+1, hop = 160, window_size = 400;
    if (pcm.size()/hop > size_t(std::numeric_limits<int>::max()))
        throw std::runtime_error("Audio has too many frames");
    const int frames = static_cast<int>(pcm.size()/hop);
    if (frames < 2) throw std::runtime_error("Nano normalization requires at least two valid Mel frames");
    const auto& window = model.get("preprocessor.featurizer.window").data;
    const auto& filter = model.get("preprocessor.featurizer.fb").data;
    float input[fft]{};
    fftwf_complex spectrum[bins];
    // FFTW_ESTIMATE performs no autotuning and leaves the input intact.
    std::unique_ptr<fftwf_plan_s,decltype(&fftwf_destroy_plan)> plan(
        fftwf_plan_dft_r2c_1d(fft,input,spectrum,FFTW_ESTIMATE),fftwf_destroy_plan);
    if (!plan) throw std::runtime_error("Could not initialize real FFT");
    std::vector<float> emphasized(pcm.size());
    emphasized[0] = pcm[0];
    for (size_t i=1; i<pcm.size(); ++i) emphasized[i] = pcm[i] - 0.97f*pcm[i-1];
    Matrix powers(frames,bins), mel(frames,128);
    for (int t=0; t<frames; ++t) {
        for (int k=0; k<window_size; ++k) {
            auto i = int64_t(t)*hop - window_size/2 + k;
            input[(fft-window_size)/2+k] = i>=0 && size_t(i)<pcm.size() ? emphasized[i]*window[k] : 0;
        }
        fftwf_execute(plan.get());
        for (int j=0; j<bins; ++j)
            powers.row(t)[j] = spectrum[j][0]*spectrum[j][0] + spectrum[j][1]*spectrum[j][1];
    }
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,frames,128,bins,1,powers.data.data(),
                bins,filter.data(),bins,0,mel.data.data(),128);
    for (auto& x : mel.data) x = std::log(x + 0x1p-24f);
    for (int j=0; j<128; ++j) {
        double sum=0, ss=0;
        for (int t=0; t<frames; ++t) sum += mel.row(t)[j];
        const double mean = sum/frames;
        for (int t=0; t<frames; ++t) {
            const double d = mel.row(t)[j]-mean;
            ss += d*d;
        }
        const double inv = 1.0/(std::sqrt(ss/(frames-1))+1e-5);
        for (int t=0; t<frames; ++t) mel.row(t)[j] = float((mel.row(t)[j]-mean)*inv);
    }
    return mel;
}
}
