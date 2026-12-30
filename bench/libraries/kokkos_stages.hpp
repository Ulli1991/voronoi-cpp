#pragma once

// Kernel times by label of a Kokkos code for libbench's stage split: while a staged run is on, every parallel_for,
// reduce and scan is timed from its launch to its end (device synchronized at both ends; Kokkos Tools callbacks).
// Used by: library_bench.cpp (voronoi-cpp), peclet_voro.cpp.

#include "libbench.hpp"

#include <Kokkos_Core.hpp>

namespace libbench::kokkos_stages {

struct Kernel {
    std::string label;
    double start, seconds;  // start: libbench::now()
};
inline std::vector<Kernel>& kernels() {
    static std::vector<Kernel> k;
    return k;
}
inline double& began() {
    static double t = 0;
    return t;
}
inline void sync() {
#ifdef LIBBENCH_HAS_CUDA
    cudaDeviceSynchronize();
#endif
}
inline void begin(const char* label, std::uint32_t, std::uint64_t*) {
    sync();
    began() = now();
    kernels().push_back({label, began(), 0});
}
inline void end(std::uint64_t) {
    sync();
    if (!kernels().empty()) kernels().back().seconds = now() - began();
}

// Start (or stop) timing kernels; start clears the list.
inline void enable(bool on) {
    namespace E = Kokkos::Tools::Experimental;
    kernels().clear();
    E::set_begin_parallel_for_callback(on ? begin : nullptr);
    E::set_end_parallel_for_callback(on ? end : nullptr);
    E::set_begin_parallel_reduce_callback(on ? begin : nullptr);
    E::set_end_parallel_reduce_callback(on ? end : nullptr);
    E::set_begin_parallel_scan_callback(on ? begin : nullptr);
    E::set_end_parallel_scan_callback(on ? end : nullptr);
}

// Move the time of kernels [first, last) of the list (run in a lap of stage `from`) to stage_of(label, index), under
// its label; an empty stage leaves it in `from`, which also keeps the lap's time outside kernels.
inline void classify(const std::string& from,
                     const std::function<std::string(const std::string&, std::size_t)>& stage_of, std::size_t first = 0,
                     std::size_t last = SIZE_MAX) {
    for (std::size_t i = first; i < std::min(last, kernels().size()); ++i) {
        const std::string to = stage_of(kernels()[i].label, i);
        if (!to.empty()) stages().move(from, to, kernels()[i].label, kernels()[i].seconds);
    }
}

}  // namespace libbench::kokkos_stages
