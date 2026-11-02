#pragma once

#include "euler.hpp"

#include <Kokkos_Core.hpp>

#include <cstdint>
#include <cstring>
#include <type_traits>
#if defined(KOKKOS_ENABLE_CUDA)
#include <cuda_fp16.h>
#endif

// Precision study (research_notes/precision_2026-11-02.md; not for merging
// as is): the hydro's reduced-precision variants. The conserved state Q,
// the volumes, the primitive conversion W = primitive(Q / V) and the flux
// accumulation stay double in every variant; what a variant changes:
//   Grad     the real type of the least-squares gradients and the limiter
//   store    how the limited gradients are stored between the two kernels:
//            f64, f32, or f16 (IEEE half, 15 values per cell, with one
//            power-of-two exponent per variable group rho, v, P, so that
//            the largest component of a group sits in [2^14, 2^15))
//   Recon    the real type of the face states (cell value, half step and
//            extrapolation; the cell value is W rounded to Recon)
//   Riemann  the real type of the Riemann solve (float: the face states
//            are taken in the face frame before the solve and the flux is
//            brought to the lab frame in double)
//   Geo      the real type of the packed face geometry (area, |area|,
//            face centroid) and cell centroids the kernels read
//   Flux     the real type of the stored face fluxes (summed in double)
// Every variant (even all double) reads packed rows (LayoutRight, 32-byte
// aligned): Main is the unchanged code of main.
namespace hydro {

enum class Store { f64, f32, f16 };

struct Main {
    static constexpr bool packed = false;
    using Grad = double;
    static constexpr Store store = Store::f64;
    using Recon = double;
    using Riemann = double;
    using Geo = double;
    using Flux = double;
    using GradStorage = double;
};

template <class Grad_, Store store_, class Recon_, class Riemann_, class Geo_, class Flux_>
struct Mixed {
    static constexpr bool packed = true;
    using Grad = Grad_;
    static constexpr Store store = store_;
    using Recon = Recon_;
    using Riemann = Riemann_;
    using Geo = Geo_;
    using Flux = Flux_;
    using GradStorage = std::conditional_t<store == Store::f64, double,
                                           std::conditional_t<store == Store::f32, float, std::uint16_t>>;
};

namespace half {

// float -> IEEE binary16 bits, round to nearest even; and back.
KOKKOS_INLINE_FUNCTION std::uint16_t from_float(float f) {
#if defined(__CUDA_ARCH__)
    return __half_as_ushort(__float2half_rn(f));
#else
    const std::uint32_t x = Kokkos::bit_cast<std::uint32_t>(f);
    const std::uint32_t sign = (x >> 16) & 0x8000u;
    const int exponent = int((x >> 23) & 0xff) - 127 + 15;
    std::uint32_t mantissa = x & 0x7fffffu;
    if (((x >> 23) & 0xff) == 0xff) return std::uint16_t(sign | 0x7c00u | (mantissa ? 0x200u : 0u));
    if (exponent >= 31) return std::uint16_t(sign | 0x7c00u);
    if (exponent <= 0) {
        if (exponent < -10) return std::uint16_t(sign);
        mantissa |= 0x800000u;
        const int shift = 14 - exponent;
        std::uint32_t h = mantissa >> shift;
        const std::uint32_t rest = mantissa & ((1u << shift) - 1), halfway = 1u << (shift - 1);
        if (rest > halfway || (rest == halfway && (h & 1))) ++h;
        return std::uint16_t(sign | h);
    }
    std::uint32_t h = std::uint32_t(exponent) << 10 | mantissa >> 13;
    const std::uint32_t rest = mantissa & 0x1fffu;
    if (rest > 0x1000u || (rest == 0x1000u && (h & 1))) ++h;
    return std::uint16_t(sign | h);
#endif
}
KOKKOS_INLINE_FUNCTION float to_float(std::uint16_t h) {
#if defined(__CUDA_ARCH__)
    return __half2float(__ushort_as_half(h));
#else
    const std::uint32_t sign = std::uint32_t(h & 0x8000u) << 16;
    const int exponent = (h >> 10) & 0x1f;
    std::uint32_t mantissa = h & 0x3ffu;
    if (exponent == 0x1f) return Kokkos::bit_cast<float>(sign | 0x7f800000u | mantissa << 13);
    if (exponent == 0) {
        if (mantissa == 0) return Kokkos::bit_cast<float>(sign);
        int e = -1;
        do {
            mantissa <<= 1;
            ++e;
        } while (!(mantissa & 0x400u));
        return Kokkos::bit_cast<float>(sign | std::uint32_t(127 - 15 - e) << 23 | (mantissa & 0x3ffu) << 13);
    }
    return Kokkos::bit_cast<float>(sign | std::uint32_t(exponent - 15 + 127) << 23 | mantissa << 13);
#endif
}

// 2^k for k in [-126, 127].
KOKKOS_INLINE_FUNCTION float power_of_two(int k) { return Kokkos::bit_cast<float>(std::uint32_t(k + 127) << 23); }

// The exponent k of a group whose largest magnitude is m: m 2^k in
// [2^14, 2^15) (k = 0 for m = 0), within [-114, 126].
KOKKOS_INLINE_FUNCTION int group_exponent(float m) {
    if (!(m > 0)) return 0;
    const int e = int((Kokkos::bit_cast<std::uint32_t>(m) >> 23) & 0xff) - 127;
    return Kokkos::clamp(14 - e, -114, 126);
}

}  // namespace half

// The variable groups of the 15 gradient components (3 v + d): rho, v, P.
KOKKOS_INLINE_FUNCTION int gradient_group(int component) { return component < 3 ? 0 : component < 12 ? 1 : 2; }

}  // namespace hydro
