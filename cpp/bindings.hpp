#pragma once
// What the files with bindings share.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <chrono>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "sparse_lines.hpp"

namespace feed {

template <typename T>
using Array = pybind11::array_t<T, pybind11::array::c_style | pybind11::array::forcecast>;

template <typename T>
std::span<const T> view(const Array<T>& array, int expected_size, const char* name) {
    if (array.ndim() != 1 || array.size() != expected_size)
        throw std::invalid_argument(std::string(name) + " must be a vector of length " +
                                    std::to_string(expected_size));
    return {array.data(), static_cast<size_t>(array.size())};
}

template <typename T>
std::vector<T> to_vector(const Array<T>& array) {
    return {array.data(), array.data() + array.size()};
}

template <typename T>
Array<T> to_array(const std::vector<T>& values) {
    return Array<T>(static_cast<pybind11::ssize_t>(values.size()), values.data());
}

inline SparseLines to_lines(const Array<int>& offsets, const Array<int>& indices) {
    return {to_vector(offsets), to_vector(indices)};
}

/// Lets Ctrl-C end a long batch, without asking for the GIL at every shot. Use it as `keep_going`
/// while the GIL is released.
class SignalCheck {
  public:
    bool operator()() {
        if (Clock::now() < next_) return true;
        next_ = Clock::now() + kInterval;
        const pybind11::gil_scoped_acquire acquire;
        interrupted_ = PyErr_CheckSignals() != 0;
        return !interrupted_;
    }
    /// With the GIL, after the batch
    void rethrow() const {
        if (interrupted_) throw pybind11::error_already_set();
    }

  private:
    using Clock = std::chrono::steady_clock;
    static constexpr std::chrono::milliseconds kInterval{100};
    Clock::time_point next_ = Clock::now() + kInterval;
    bool interrupted_ = false;
};

namespace atom_loss {
void bind(pybind11::module_& m);  // atom_loss/bindings.cpp
}

}  // namespace feed
