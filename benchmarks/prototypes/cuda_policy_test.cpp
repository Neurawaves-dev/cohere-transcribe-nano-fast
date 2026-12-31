// No CUDA toolkit or device needed: g++ -std=c++17 -Wall -Wextra -Werror
// benchmarks/prototypes/cuda_policy_test.cpp -o /tmp/nano-cuda-policy-test
#include "../../native/nano/cuda_policy.hpp"

#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace nano::cuda_policy;

namespace {
void require(bool ok, const char* label) {
    if (!ok) throw std::runtime_error(label);
}
template<class Fn>
void require_failure(Fn fn, const char* label) {
    try { fn(); }
    catch (const std::exception&) { return; }
    throw std::runtime_error(label);
}
Device device(int ordinal, int major, int minor, const std::string& name) {
    return {ordinal, name, major, minor, 32, 1024, 48u * 1024u, false};
}
}

int main() {
    try {
        const auto qualified = device(0, 7, 5, "NVIDIA GeForce GTX 1650 Ti");
        const auto sm75_other = device(1, 7, 5, "NVIDIA GeForce RTX 2060");
        const std::vector<Device> newer = {
            device(4, 8, 0, "NVIDIA A100"),
            device(5, 8, 6, "NVIDIA GeForce RTX 3090"),
            device(6, 8, 9, "NVIDIA GeForce RTX 4090"),
            device(7, 9, 0, "NVIDIA H100"),
            device(8, 12, 0, "NVIDIA GeForce RTX 5090"),
            device(9, 13, 0, "Future NVIDIA device")
        };
        require(compatible(qualified) && qualified_default(qualified), "qualified SM75");
        require(compatible(sm75_other) && !qualified_default(sm75_other), "unqualified SM75");
        require(decide_mode(qualified, true, nullptr).mode == Mode::All, "optimized qualified auto");
        require(decide_mode(qualified, true, "auto").mode == Mode::All, "explicit auto");
        require(decide_mode(qualified, true, "0").mode == Mode::Stock, "stock override");
        require(decide_mode(qualified, false, nullptr).mode == Mode::Stock, "compiled-off auto");
        auto fallback = decide_mode(qualified, false, "1");
        require(fallback.mode == Mode::Stock &&
                std::string(fallback.reason) == "optimized kernels not built", "compiled-off request diagnostic");
        for (const auto& d : newer) {
            require(compatible(d) && !qualified_default(d), "newer GPU compatibility");
            require(decide_mode(d, true, nullptr).mode == Mode::Stock, "unqualified stock default");
            auto choice = decide_mode(d, true, "1");
            require(choice.mode == Mode::All &&
                    std::string(choice.reason) == "explicit unqualified experiment", "unqualified opt-in diagnostic");
        }
        for (const auto* name : {"Tesla T4", "NVIDIA Tesla T4", "NVIDIA T4"}) {
            const auto t4 = device(1, 7, 5, name);
            require(compatible(t4) && qualified_default(t4), "qualified T4 product");
            require(decide_mode(t4, true, nullptr).mode == Mode::All, "T4 auto CUDA-core bundle");
            require(decide_mode(t4, true, "0").mode == Mode::Stock, "T4 stock escape hatch");
            require(decide_mode(t4, false, "1").mode == Mode::Stock, "T4 compiled-off stock");
        }
        require(!qualified_default(device(1, 8, 0, "Tesla T4")), "T4 name not enough");
        require(!qualified_default(device(1, 7, 5, "Other T4")), "no fuzzy T4 approval");
        require(decide_mode(sm75_other, true, "auto").mode == Mode::Stock, "other SM75 auto");
        require(decide_mode(sm75_other, true, "all").mode == Mode::All, "all alias");
        require(decide_mode(sm75_other, true, "full").mode == Mode::All, "full alias");
        for (Mode m : {Mode::R4, Mode::Warp, Mode::Norm, Mode::Self, Mode::Gelu, Mode::Prompt, Mode::Proj}) {
            require(decide_mode(qualified, true, mode_name(m)).mode == m, "individual selector");
        }
        require_failure([&]{ decide_mode(qualified, true, "bogus"); }, "unknown mode rejected");

        auto old = device(2, 7, 0, "NVIDIA V100");
        auto narrow = device(3, 8, 0, "bad warp"); narrow.warp_size = 16;
        auto threads = device(3, 8, 0, "bad block"); threads.max_threads_per_block = 512;
        auto shared = device(3, 8, 0, "bad shared"); shared.shared_mem_per_block = 16383;
        auto unavailable = device(3, 8, 0, "prohibited"); unavailable.prohibited = true;
        for (const auto& d : {old, narrow, threads, shared, unavailable}) {
            require(!compatible(d), "incompatible device rejected");
            require_failure([&]{ select_device({d}, nullptr); }, "no compatible device error");
        }
        require_failure([&]{ decide_mode(old, true, "1"); }, "incompatible mode");
        require(select_device({old, qualified}, nullptr) == 0, "only compatible device");
        require(select_device({old, newer[1]}, nullptr) == 5, "visible ordinal not vector index");
        require(select_device({qualified, newer[0]}, "4") == 4, "explicit multi-GPU device");
        require(select_device({qualified, newer[0]}, "0") == 0, "explicit zero device");
        require_failure([&]{ select_device({}, nullptr); }, "empty device list error");
        require_failure([&]{ select_device({qualified, newer[0]}, nullptr); }, "ambiguous device error");
        require_failure([&]{ select_device({old, qualified}, "2"); }, "explicit unsupported device error");
        require_failure([&]{ select_device({qualified}, "5"); }, "invisible device error");
        for (const char* bad : {"", "-1", "+0", " 0", "0 ", "1x", "999999999999999999999999"}) {
            require_failure([&]{ select_device({qualified}, bad); }, "malformed ordinal error");
        }
        std::cout << "PASS: CUDA policy capability, visible ordinal and selector tests\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
