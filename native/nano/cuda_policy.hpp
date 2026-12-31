#pragma once

// Host-only policy, shared by the CUDA backend and no-GPU unit tests.
// Device ordinals are the CUDA runtime's visible ordinals, not physical IDs.
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace nano::cuda_policy {

struct Device {
    int ordinal;
    std::string name;
    int major, minor, warp_size, max_threads_per_block;
    std::size_t shared_mem_per_block;
    bool prohibited;
};

inline bool compatible(const Device& d) {
    return !d.prohibited && d.minor >= 0 &&
        (d.major > 7 || (d.major == 7 && d.minor >= 5)) &&
        d.warp_size == 32 && d.max_threads_per_block >= 1024 &&
        d.shared_mem_per_block >= 16u * 1024u;
}

// This is a qualification list, not a GPU capability list. Add a device
// class only after native parity and matched performance qualification.
inline bool qualified_default(const Device& d) {
    return compatible(d) && d.major == 7 && d.minor == 5 &&
        (d.name == "NVIDIA GeForce GTX 1650 Ti" ||
         d.name == "GeForce GTX 1650 Ti" ||
         // T4: matched native full 28, +7.50% warm wall, exact stock
         // using the same combined DP4A/CUDA-core route (not INT8 WMMA).
         d.name == "Tesla T4" ||
         d.name == "NVIDIA Tesla T4" ||
         d.name == "NVIDIA T4");
}

inline int parse_ordinal(const char* requested) {
    if (!requested || !*requested) {
        throw std::invalid_argument("NANO_CUDA_DEVICE must be a nonnegative visible CUDA ordinal");
    }
    int ordinal = 0;
    for (const char* p = requested; *p; ++p) {
        if (*p < '0' || *p > '9' ||
            ordinal > (std::numeric_limits<int>::max() - (*p - '0')) / 10) {
            throw std::invalid_argument("NANO_CUDA_DEVICE must be a nonnegative visible CUDA ordinal");
        }
        ordinal = ordinal * 10 + (*p - '0');
    }
    return ordinal;
}

// The caller enumerates via cudaGetDeviceCount/cudaGetDeviceProperties.
// This list already reflects CUDA_VISIBLE_DEVICES and its ordinal remapping.
inline int select_device(const std::vector<Device>& devices,
                         const char* requested_visible_ordinal) {
    if (requested_visible_ordinal) {
        const int ordinal = parse_ordinal(requested_visible_ordinal);
        for (const Device& d : devices) {
            if (d.ordinal != ordinal) continue;
            if (!compatible(d)) {
                throw std::runtime_error("Requested visible CUDA device " +
                    std::to_string(ordinal) + " is incompatible with Nano");
            }
            return ordinal;
        }
        throw std::runtime_error("Requested CUDA device " + std::to_string(ordinal) +
            " is not visible; check NANO_CUDA_DEVICE and CUDA_VISIBLE_DEVICES");
    }

    const Device* selected = nullptr;
    for (const Device& d : devices) {
        if (!compatible(d)) continue;
        if (selected) {
            throw std::runtime_error("Multiple compatible CUDA devices are visible; "
                                     "set NANO_CUDA_DEVICE to a visible ordinal or narrow CUDA_VISIBLE_DEVICES");
        }
        selected = &d;
    }
    if (!selected) {
        throw std::runtime_error("No compatible CUDA device is visible; Nano requires compute capability "
                                 "7.5 or newer, 32-thread warps, 1024 threads per block, "
                                 "16 KiB shared memory per block, and a usable compute mode");
    }
    return selected->ordinal;
}

enum class Mode { Stock, All, R4, Warp, Norm, Self, Gelu, Prompt, Proj };

inline const char* mode_name(Mode mode) {
    switch (mode) {
    case Mode::Stock: return "stock";
    case Mode::All: return "all";
    case Mode::R4: return "r4";
    case Mode::Warp: return "warp";
    case Mode::Norm: return "norm";
    case Mode::Self: return "self";
    case Mode::Gelu: return "gelu";
    case Mode::Prompt: return "prompt";
    case Mode::Proj: return "proj";
    }
    return "unknown";
}

struct ModeDecision {
    Mode mode;
    const char* request;
    const char* reason;
};

inline ModeDecision decide_mode(const Device& device, bool compiled_optimized,
                                const char* selector) {
    if (!compatible(device)) {
        throw std::runtime_error("Cannot select CUDA kernels on an incompatible device");
    }

    const std::string_view request = selector ? selector : "auto";
    const bool qualified = qualified_default(device);
    if (request == "auto") {
        if (!compiled_optimized) return {Mode::Stock, "auto", "optimized kernels not built"};
        if (qualified) return {Mode::All, "auto", "qualified device default"};
        return {Mode::Stock, "auto", "device not qualified for optimized default"};
    }

    if (request == "0" || request == "stock") {
        return {Mode::Stock, "stock", "explicit stock request"};
    }

    Mode mode;
    if (request == "1" || request == "all" || request == "full") mode = Mode::All;
    else if (request == "r4") mode = Mode::R4;
    else if (request == "warp") mode = Mode::Warp;
    else if (request == "norm") mode = Mode::Norm;
    else if (request == "self") mode = Mode::Self;
    else if (request == "gelu") mode = Mode::Gelu;
    else if (request == "prompt") mode = Mode::Prompt;
    else if (request == "proj") mode = Mode::Proj;
    else throw std::invalid_argument("Unknown NANO_CUDA_SM75 selector; use auto, 0, 1, "
                                     "r4, warp, norm, self, gelu, prompt or proj");

    if (!compiled_optimized) return {Mode::Stock, mode_name(mode), "optimized kernels not built"};
    return {mode, mode_name(mode), qualified ? "explicit qualified experiment" : "explicit unqualified experiment"};
}

} // namespace nano::cuda_policy
