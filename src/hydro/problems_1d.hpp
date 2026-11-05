#pragma once

#include "finite_volume_1d.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

// LUNA's three 1D tests: scripts/luna_1d_run.py has the file:line of each.
namespace hydro::problems_1d {

constexpr double gamma_gas = 1.4;

// One of LUNA's problems: the line, its walls, t_end, and the exact average
// of the conserved initial state over [a, b] (in the problem's coordinates).
struct Problem {
    double L, origin, t_end;
    Walls walls;
    State<1> (*average)(double a, double b);
    bool periodic = false;  // diagnosis: the periodic smooth problems
};

// Diagnosis (branch dim-1d-diag): the amplitude and strength of the smooth problems and the pure shock.
inline double diag_amp = 0.1, diag_mach = 1.75;

inline State<1> conserved(double rho, double u, double p) { return {rho, rho * u, p / (gamma_gas - 1) + 0.5 * rho * u * u}; }
inline double fraction_below(double x, double a, double b) { return std::clamp((x - a) / (b - a), 0.0, 1.0); }

// Sod: exact cell averages of the jump at t -> 0 (LUNA:
// er.cell_average(..., t=1e-12)); at t = 0 that is the volume fraction.
inline State<1> sod(double a, double b) {
    const double f = fraction_below(0.5, a, b);
    const State<1> l = conserved(1.0, 0.0, 1.0), r = conserved(0.125, 0.0, 0.1);
    return {f * l[0] + (1 - f) * r[0], f * l[1] + (1 - f) * r[1], f * l[2] + (1 - f) * r[2]};
}
// Shu-Osher, LUNA's exact cell averages (shu_osher.py:26-46) on [a, b].
inline State<1> shu_osher(double a, double b) {
    constexpr double amp = 0.2, k = 5, x0 = -4, rhoL = 3.857143, uL = 2.629369, pL = 10.33333;
    const double h = b - a, f = fraction_below(x0, a, b), lo = std::max(a, x0);
    double rho = f * rhoL + (1 - f);
    if (b > lo) rho += amp * (std::cos(k * lo) - std::cos(k * b)) / k / h;
    return {rho, f * rhoL * uL, f * (pL / (gamma_gas - 1) + 0.5 * rhoL * uL * uL) + (1 - f) / (gamma_gas - 1)};
}
// Woodward-Colella, LUNA's exact cell averages (woodward_colella.py:14-27).
inline State<1> woodward_colella(double a, double b) {
    const double f1 = fraction_below(0.1, a, b), f2 = fraction_below(0.9, a, b);
    const double p = f1 * 1000 + (f2 - f1) * 0.01 + (1 - f2) * 100;
    return {1.0, 0.0, p / (gamma_gas - 1)};
}

// Diagnosis. 4-point Gauss-Legendre cell average of a pointwise conserved state.
template <class F>
inline State<1> gauss_average(double a, double b, const F& f) {
    static constexpr double x[4] = {-0.8611363115940526, -0.3399810435848563, 0.3399810435848563, 0.8611363115940526};
    static constexpr double w[4] = {0.3478548451374538, 0.6521451548625461, 0.6521451548625461, 0.3478548451374538};
    State<1> u{0, 0, 0};
    for (int q = 0; q < 4; ++q) {
        const State<1> at = f(0.5 * (a + b) + 0.5 * (b - a) * x[q]);
        for (int v = 0; v < 3; ++v) u[v] += 0.5 * w[q] * at[v];
    }
    return u;
}
constexpr double two_pi = 6.283185307179586;
// Linear sound wave on [0, 1): c = 1, amplitude diag_amp, right-going.
inline State<1> sound(double a, double b) {
    return gauss_average(a, b, [](double x) {
        const double s = diag_amp * std::sin(two_pi * x), p0 = 1.0 / gamma_gas;
        return conserved(1 + s, s, p0 * (1 + gamma_gas * s));
    });
}
// Exact nonlinear isentropic simple wave on [0, 1): c = 1 + a sin(2 pi x), u = 5 (c - 1), rho = c^5, P = rho^gamma / gamma.
inline State<1> simple_wave(double a, double b) {
    return gauss_average(a, b, [](double x) {
        const double c = 1 + diag_amp * std::sin(two_pi * x), rho = std::pow(c, 2 / (gamma_gas - 1));
        return conserved(rho, 2 / (gamma_gas - 1) * (c - 1), std::pow(rho, gamma_gas) / gamma_gas);
    });
}
// Entropy wave: rho = 1 + amp sin(2 pi x), v and P uniform (v from --boost).
inline State<1> entropy_wave(double a, double b) {
    return gauss_average(a, b, [](double x) { return conserved(1 + diag_amp * std::sin(two_pi * x), 0.0, 1.0); });
}
// A pure shock at x = 0.1 on [0, 1) of Mach diag_mach into (1, 0, 1), moving right, Rankine-Hugoniot.
inline State<1> pure_shock(double a, double b) {
    const double f = fraction_below(0.1, a, b), m2 = diag_mach * diag_mach, g = gamma_gas;
    const double c1 = std::sqrt(g), s = diag_mach * c1;
    const double rho2 = (g + 1) * m2 / ((g - 1) * m2 + 2), p2 = (2 * g * m2 - (g - 1)) / (g + 1), v2 = s * (1 - 1 / rho2);
    const State<1> l = conserved(rho2, v2, p2), r = conserved(1.0, 0.0, 1.0);
    return {f * l[0] + (1 - f) * r[0], f * l[1] + (1 - f) * r[1], f * l[2] + (1 - f) * r[2]};
}

inline Problem problem(const std::string& name) {
    const Walls outflow{Wall::outflow, Wall::outflow};
    if (name == "sound") return {1.0, 0.0, 1.0, {}, sound, true};
    if (name == "simple") return {1.0, 0.0, 0.2, {}, simple_wave, true};
    if (name == "entropy") return {1.0, 0.0, 1.0, {}, entropy_wave, true};
    if (name == "shock") return {1.0, 0.0, 0.25, outflow, pure_shock};
    // Shu-Osher, the inflow side 10 longer: no wave of the reference reaches it, no grown cell in [-5, 5] by t_end.
    if (name == "shu-osher-wide") return {20.0, -15.0, 1.8, outflow, shu_osher};
    if (name == "sod") return {1.0, 0.0, 0.25, outflow, sod};
    if (name == "shu-osher") return {10.0, -5.0, 1.8, outflow, shu_osher};
    if (name == "woodward-colella")
        return {1.0, 0.0, 0.038, Walls{Wall::reflective, Wall::reflective}, woodward_colella};
    throw std::invalid_argument("hydro_1d: unknown problem " + name);
}

}  // namespace hydro::problems_1d
