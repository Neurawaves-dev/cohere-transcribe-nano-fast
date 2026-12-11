#include <crispasr.h>
#include <crispasr_session.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

static uint16_t read_u16le(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

static uint32_t read_u32le(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

static bool load_pcm16_mono_16khz(const char* path, std::vector<float>& pcm, std::string& error) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        error = "cannot open WAV file";
        return false;
    }
    const std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(file)), {});
    if (bytes.size() < 12 || std::memcmp(bytes.data(), "RIFF", 4) != 0 ||
        std::memcmp(bytes.data() + 8, "WAVE", 4) != 0) {
        error = "expected a RIFF/WAVE file";
        return false;
    }

    uint16_t format = 0, channels = 0, bits_per_sample = 0;
    uint32_t sample_rate = 0;
    const uint8_t* audio = nullptr;
    size_t audio_bytes = 0;
    for (size_t pos = 12; pos + 8 <= bytes.size();) {
        const uint8_t* header = bytes.data() + pos;
        const uint32_t chunk_size = read_u32le(header + 4);
        const size_t data_pos = pos + 8;
        if (chunk_size > bytes.size() - data_pos) {
            error = "truncated WAV chunk";
            return false;
        }
        if (std::memcmp(header, "fmt ", 4) == 0 && chunk_size >= 16) {
            format = read_u16le(bytes.data() + data_pos);
            channels = read_u16le(bytes.data() + data_pos + 2);
            sample_rate = read_u32le(bytes.data() + data_pos + 4);
            bits_per_sample = read_u16le(bytes.data() + data_pos + 14);
        } else if (std::memcmp(header, "data", 4) == 0) {
            audio = bytes.data() + data_pos;
            audio_bytes = chunk_size;
        }
        pos = data_pos + chunk_size + (chunk_size & 1U);
    }

    if (format != 1 || channels != 1 || sample_rate != 16000 || bits_per_sample != 16 || !audio ||
        audio_bytes % 2 != 0) {
        error = "expected PCM16, mono, 16 kHz WAV (the bundled smoke fixture format)";
        return false;
    }

    pcm.resize(audio_bytes / 2);
    for (size_t i = 0; i < pcm.size(); ++i) {
        const uint16_t raw = read_u16le(audio + i * 2);
        int16_t sample;
        std::memcpy(&sample, &raw, sizeof(sample));
        pcm[i] = static_cast<float>(sample) / 32768.0f;
    }
    return true;
}

int main(int argc, char** argv) {
    if (argc < 3 || argc > 4) {
        std::fprintf(stderr, "usage: %s MODEL.gguf AUDIO.wav [LANG]\n", argv[0]);
        return 2;
    }

    std::vector<float> pcm;
    std::string error;
    if (!load_pcm16_mono_16khz(argv[2], pcm, error)) {
        std::fprintf(stderr, "%s: %s\n", argv[2], error.c_str());
        return 2;
    }

    crispasr_session* session = crispasr_session_open_explicit(argv[1], "cohere_v2", 4);
    if (!session) {
        std::fprintf(stderr, "failed to open Cohere V2 model: %s\n", argv[1]);
        return 1;
    }
    std::printf("CrispASR C ABI: version=%s backend=%s\n", whisper_version(),
                crispasr_session_backend(session));

    const char* language = argc == 4 ? argv[3] : "auto";
    crispasr_session_result* result =
        crispasr_session_transcribe_lang(session, pcm.data(), static_cast<int>(pcm.size()), language);
    if (!result) {
        std::fprintf(stderr, "CrispASR ABI transcription failed\n");
        crispasr_session_close(session);
        return 1;
    }

    const int count = crispasr_session_result_n_segments(result);
    for (int i = 0; i < count; ++i) {
        const char* text = crispasr_session_result_segment_text(result, i);
        if (text)
            std::puts(text);
    }

    crispasr_session_result_free(result);
    crispasr_session_close(session);
    return 0;
}
