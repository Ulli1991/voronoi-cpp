#pragma once

#include <Kokkos_Core.hpp>

// The Euler equations of an ideal gas, per cell and per face: conversions,
// the MUSCL-Hancock half step and the HLL flux along a face normal.
//
// Conventions are LUNA's (src/luna/hydro/conversions.py:1): primitives
// W = (rho, vx, vy, vz, P), conserved U = (rho, rho vx, rho vy, rho vz, E)
// per unit volume. Line references (LUNA file:line, AREPO file:line) are in
// research_notes/hydro_stage1_2026-10-31.md.
//
// Precision study (research_notes/precision_2026-11-02.md): the half step,
// the face states and the Riemann solvers are templates on the real type,
// double everywhere except the study's float variants. Every literal is
// written R(...) so a float instantiation does no double arithmetic.
namespace hydro {

template <class Real>
using StateT = Kokkos::Array<Real, 5>;
using State = StateT<double>;

template <class Real>
struct Vec3T {
    Real x, y, z;
};
using Vec3 = Vec3T<double>;
template <class R>
KOKKOS_INLINE_FUNCTION Vec3T<R> operator+(Vec3T<R> a, Vec3T<R> b) {
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}
template <class R>
KOKKOS_INLINE_FUNCTION Vec3T<R> operator-(Vec3T<R> a, Vec3T<R> b) {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}
template <class R>
KOKKOS_INLINE_FUNCTION Vec3T<R> operator*(Vec3T<R> a, R s) {
    return {a.x * s, a.y * s, a.z * s};
}
template <class R>
KOKKOS_INLINE_FUNCTION R dot(Vec3T<R> a, Vec3T<R> b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
template <class To, class From>
KOKKOS_INLINE_FUNCTION Vec3T<To> cast(Vec3T<From> a) {
    return {To(a.x), To(a.y), To(a.z)};
}
template <class To, class From>
KOKKOS_INLINE_FUNCTION StateT<To> cast(const StateT<From>& a) {
    return {To(a[0]), To(a[1]), To(a[2]), To(a[3]), To(a[4])};
}

// Ideal gas with LUNA's RAMSES floors (template_config.py:41-42): density
// at least smallr, specific internal energy at least smallc^2 / (gamma
// (gamma - 1)); applied to primitives, never to the conserved state.
struct Gas {
    double gamma = 5.0 / 3.0;
    double smallr = 1e-10, smallc = 1e-10;
};

// U -> W with the floors (conversions.py:28-36, cons_to_prim_floored).
KOKKOS_INLINE_FUNCTION State primitive(const State& U, const Gas& gas) {
    const double rho = Kokkos::fmax(U[0], gas.smallr);
    const double inv_rho = 1.0 / rho;
    const double vx = U[1] * inv_rho, vy = U[2] * inv_rho, vz = U[3] * inv_rho;
    const double smalle = gas.smallc * gas.smallc / gas.gamma / (gas.gamma - 1.0);
    const double kinetic = 0.5 * rho * (vx * vx + vy * vy + vz * vz);
    const double e = Kokkos::fmax(U[4] - kinetic, smalle * rho);
    return {rho, vx, vy, vz, (gas.gamma - 1.0) * e};
}

// W -> U (conversions.py:39-48).
KOKKOS_INLINE_FUNCTION State conserved(const State& W, const Gas& gas) {
    const double rho = W[0];
    const double kinetic = 0.5 * rho * (W[1] * W[1] + W[2] * W[2] + W[3] * W[3]);
    return {rho, rho * W[1], rho * W[2], rho * W[3], W[4] / (gas.gamma - 1.0) + kinetic};
}

KOKKOS_INLINE_FUNCTION double sound_speed(const State& W, const Gas& gas) { return Kokkos::sqrt(gas.gamma * W[4] / W[0]); }

// Gradients of the primitives: g[v] = grad W[v].
template <class Real>
using GradientT = Kokkos::Array<Vec3T<Real>, 5>;
using Gradient = GradientT<double>;

// MUSCL-Hancock half step: W - dt/2 sum_d A_d(W) dW/dx_d, with the
// primitive-variable Jacobians of jacobian.py:84-97 summed over x, y, z in
// that order as muscl_hancock.py:105-116 does.
template <class R>
KOKKOS_INLINE_FUNCTION StateT<R> half_step(const StateT<R>& W, const GradientT<R>& g, R dt, const Gas& gas) {
    const R rho = W[0], P = W[4], inv_rho = R(1) / W[0], rho_c2 = R(gas.gamma) * P;
    StateT<R> A{0, 0, 0, 0, 0};
    for (int d = 0; d < 3; ++d) {
        auto component = [](const Vec3T<R>& v, int k) { return k == 0 ? v.x : k == 1 ? v.y : v.z; };
        const R vn = W[1 + d];
        A[0] += vn * component(g[0], d) + rho * component(g[1 + d], d);
        for (int k = 0; k < 3; ++k) {
            R row = vn * component(g[1 + k], d);
            if (k == d) row = row + inv_rho * component(g[4], d);
            A[1 + k] += row;
        }
        A[4] += rho_c2 * component(g[1 + d], d) + vn * component(g[4], d);
    }
    StateT<R> half;
    for (int v = 0; v < 5; ++v) half[v] = W[v] - R(0.5) * dt * A[v];
    return half;
}

// Riemann solvers along the unit normal n of a face moving with velocity w
// (w = 0 on a static mesh): the states' velocities are taken relative to
// w, the Riemann problem is solved along n, and the flux returned is the
// lab-frame flux through the moving face (F(U) - (w.n) U for equal
// states). Flux per unit area, from L to R. Wave speeds after Davis as
// LUNA (fluxes.py:146-147, 65-66).
//
// LUNA rotates the states into (normal, two tangents), solves, and rotates
// the flux back (fluxes.py:9-48). Here the vectors stay in box axes: every
// branch of HLL and HLLC is chosen by scalars (S_L, S_M, S_R) that do not
// depend on the frame, and within a branch each flux component is the same
// linear combination of the corresponding components of F, U and U*, so
// rotating is the identity up to rounding; for HLLC the star momentum is
// rho* (v_t + S_M n), the tangential velocity v_t = v - (v.n) n carried
// through, which is LUNA's rho* (S_M, vt1, vt2) in box axes. CTest `hydro`
// checks both against LUNA's values and under random rotations.
namespace detail {

template <class R>
struct Side {
    Vec3T<R> v;      // velocity relative to the face
    R vn, c, E;      // normal velocity, sound speed (0 if c^2 <= 0), energy
    StateT<R> F, U;  // flux along n and conserved state
};

template <class R>
KOKKOS_INLINE_FUNCTION Side<R> side(const StateT<R>& W, Vec3T<R> n, Vec3T<R> w, const Gas& gas) {
    Side<R> s;
    s.v = Vec3T<R>{W[1], W[2], W[3]} - w;
    s.vn = dot(s.v, n);
    const R c2 = R(gas.gamma) * W[4] / W[0];
    s.c = c2 > 0 ? Kokkos::sqrt(c2) : R(0);
    s.E = W[4] / R(gas.gamma - 1.0) + W[0] * (R(0.5) * dot(s.v, s.v));
    const R m = W[0] * s.vn;
    s.F = {m, m * s.v.x + W[4] * n.x, m * s.v.y + W[4] * n.y, m * s.v.z + W[4] * n.z, (s.E + W[4]) * s.vn};
    s.U = {W[0], W[0] * s.v.x, W[0] * s.v.y, W[0] * s.v.z, s.E};
    return s;
}

// From the face frame to the lab frame, as AREPO next generation's
// flux_convert_to_lab_frame (mesh_fluxes.cc:492-498): energy + w.F_momentum
// + |w|^2 / 2 F_rho, momentum + w F_rho.
template <class R>
KOKKOS_INLINE_FUNCTION StateT<R> to_lab(StateT<R> F, Vec3T<R> w) {
    F[4] += w.x * F[1] + w.y * F[2] + w.z * F[3] + R(0.5) * dot(w, w) * F[0];
    F[1] += w.x * F[0];
    F[2] += w.y * F[0];
    F[3] += w.z * F[0];
    return F;
}

}  // namespace detail

// HLL, LUNA's _hll_core (fluxes.py:135-167).
struct HLL {
    template <class T>
    KOKKOS_INLINE_FUNCTION static StateT<T> flux(const StateT<T>& L, const StateT<T>& R, Vec3T<T> n, Vec3T<T> w,
                                                 const Gas& gas) {
        const detail::Side<T> l = detail::side(L, n, w, gas), r = detail::side(R, n, w, gas);
        const T SL = Kokkos::fmin(l.vn - l.c, r.vn - r.c);
        const T SR = Kokkos::fmax(l.vn + l.c, r.vn + r.c);
        StateT<T> F;
        if (SL >= 0) {
            F = l.F;
        } else if (SR <= 0) {
            F = r.F;
        } else {
            const T inv_dS = T(1) / (SR - SL);
            for (int v = 0; v < 5; ++v) F[v] = (SR * l.F[v] - SL * r.F[v] + SL * SR * (r.U[v] - l.U[v])) * inv_dS;
        }
        return detail::to_lab(F, w);
    }
};

// HLLC, LUNA's _hllc_core (fluxes.py:51-106; Toro 2009, ch. 10), with its
// guards: c^2 < 0 on either side takes F_R (fluxes.py:62, 88-94),
// divisions are kept off zero by 1e-20 (fluxes.py:71-72).
struct HLLC {
    template <class T>
    KOKKOS_INLINE_FUNCTION static T nonzero(T d) {
        constexpr T eps = T(1e-20);
        return Kokkos::fabs(d) < eps ? (d < 0 ? -eps : eps) : d;
    }
    template <class T>
    KOKKOS_INLINE_FUNCTION static StateT<T> flux(const StateT<T>& L, const StateT<T>& R, Vec3T<T> n, Vec3T<T> w,
                                                 const Gas& gas) {
        // Wave speeds and the contact speed from the normal velocities and
        // sound speeds alone; the flux is then built for one side only.
        const T gamma = T(gas.gamma);
        const T vnL = dot(Vec3T<T>{L[1], L[2], L[3]} - w, n), vnR = dot(Vec3T<T>{R[1], R[2], R[3]} - w, n);
        const T c2L = gamma * L[4] / L[0], c2R = gamma * R[4] / R[0];
        const bool ok = c2L >= 0 && c2R >= 0;
        const T cL = c2L > 0 ? Kokkos::sqrt(c2L) : T(0), cR = c2R > 0 ? Kokkos::sqrt(c2R) : T(0);
        const T SL = Kokkos::fmin(vnL - cL, vnR - cR);
        const T SR = Kokkos::fmax(vnL + cL, vnR + cR);
        const T denomL = L[0] * (SL - vnL), denomR = R[0] * (SR - vnR);
        const T SM = (R[4] - L[4] + denomL * vnL - denomR * vnR) / nonzero(denomL - denomR);
        // LUNA's branch order (fluxes.py:88-94): F_L, F*_L, F*_R, F_R.
        const bool left = ok && (SL >= 0 || SM >= 0);
        const bool star = ok && SL < 0 && (SM >= 0 || SR > 0);
        const StateT<T>& W = left ? L : R;
        const detail::Side<T> s = detail::side(W, n, w, gas);
        if (!star) return detail::to_lab(s.F, w);
        // The star state: rho*, rho* (v_t + S_M n), rho* E*.
        const T S = left ? SL : SR, denom = left ? denomL : denomR;
        const T rho_star = denom / nonzero(S - SM);
        const T E_star = s.E * (T(1) / W[0]) + (SM - s.vn) * (SM + W[4] * (T(1) / nonzero(denom)));
        const Vec3T<T> v_star = s.v + n * (SM - s.vn);
        const StateT<T> U_star{rho_star, rho_star * v_star.x, rho_star * v_star.y, rho_star * v_star.z,
                               rho_star * E_star};
        StateT<T> F;
        for (int v = 0; v < 5; ++v) F[v] = s.F[v] + S * (U_star[v] - s.U[v]);
        return detail::to_lab(F, w);
    }
};

}  // namespace hydro
