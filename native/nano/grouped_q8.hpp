#pragma once

#include "nano.hpp"
#include <initializer_list>

namespace nano {

// Only bias-free, same-input single-token decoder projections are eligible.
// A false return leaves every destination untouched; use linear() as before.
struct Q8Projection {
    const Tensor& weight;
    Matrix& output;
};
bool cpu_grouped_q8_enabled();
bool cpu_grouped_q8(const Matrix& x, std::initializer_list<Q8Projection> outputs);

} // namespace nano
