// Diagnosis: a serial 1D scheme with free face positions, to test what the Voronoi construction and the mesh velocity add.
// MUSCL-Hancock as finite_volume_1d.hpp (gradients through the centroids, face limiter, half step, shift by dt/2 w), HLLC.
//
//   lagr <N> <mach> <courant> <mode> <out.npy> [flatten] [wide]
// flatten: as --flatten of hydro_1d; wide = 1: a cell also takes the strongest flattening of its two neighbours.
// mode 0: w = mean of the two cell velocities (as the Voronoi mesh), mode 1: w = HLLC contact speed (exactly Lagrangian,
// no mass flux), mode 2: mode 1 with the first-order states in the contact speed. Pure shock of hydro_1d, Courant by V / c.
// Build: g++ -O2 -std=c++17 lagr.cpp -o lagr
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <vector>
constexpr double G = 1.4;
struct W3 {
    double r, u, p;
};
struct F3 {
    double m, mom, e, s;
};
static double cs(const W3& w) { return std::sqrt(G * w.p / w.r); }
static F3 flux(const W3& L, const W3& R, double* wp) {
    // HLLC in the frame w; if wp < 0 sentinel handled by caller. Returns lab flux and contact speed in s.
    const double w = *wp;
    const double uL = L.u - w, uR = R.u - w, cL = cs(L), cR = cs(R);
    const double SL = std::min(uL - cL, uR - cR), SR = std::max(uL + cL, uR + cR);
    const double dL = L.r * (SL - uL), dR = R.r * (SR - uR);
    const double SM = (R.p - L.p + dL * uL - dR * uR) / (dL - dR);
    const auto side = [&](const W3& s, double u) {
        const double E = s.p / (G - 1) + 0.5 * s.r * u * u;
        return F3{s.r * u, s.r * u * u + s.p, (E + s.p) * u, E};
    };
    const auto star = [&](const W3& s, double u, double S) {
        F3 f = side(s, u);
        const double E = f.s, rs = s.r * (S - u) / (S - SM);
        const double Es = rs * (E / s.r + (SM - u) * (SM + s.p / (s.r * (S - u))));
        f.m += S * (rs - s.r);
        f.mom += S * (rs * SM - s.r * u);
        f.e += S * (Es - E);
        return f;
    };
    F3 f = SL >= 0 ? side(L, uL) : SR <= 0 ? side(R, uR) : SM >= 0 ? star(L, uL, SL) : star(R, uR, SR);
    f.e += w * f.mom + 0.5 * w * w * f.m;
    f.mom += w * f.m;
    f.s = SM + w;
    return f;
}
int main(int argc, char** a) {
    const int n = atoi(a[1]);
    const double M = atof(a[2]), C = atof(a[3]);
    const int mode = atoi(a[4]);
    const double flatten = argc > 6 ? atof(a[6]) : 0;
    const int wide = argc > 7 ? atoi(a[7]) : 0;
    std::vector<double> chi(n, 0.0);
    const double m2 = M * M, c1 = std::sqrt(G), s = M * c1;
    const double rho2 = (G + 1) * m2 / ((G - 1) * m2 + 2), p2 = (2 * G * m2 - (G - 1)) / (G + 1), v2 = s * (1 - 1 / rho2);
    std::vector<double> xf(n + 1), m(n), mo(n), en(n), nm(n), nmo(n), ne(n), nx(n + 1), w(n + 1), g0(n), g1(n), g2(n);
    std::vector<W3> W(n), Lf(n + 1), Rf(n + 1);
    for (int i = 0; i <= n; ++i) xf[i] = double(i) / n;
    for (int i = 0; i < n; ++i) {
        const double f = std::clamp((0.1 - xf[i]) / (xf[i + 1] - xf[i]), 0.0, 1.0), V = xf[i + 1] - xf[i];
        const double r = f * rho2 + (1 - f), mv = f * rho2 * v2, E = f * (p2 / (G - 1) + 0.5 * rho2 * v2 * v2) + (1 - f) / (G - 1);
        m[i] = r * V, mo[i] = mv * V, en[i] = E * V;
    }
    double t = 0;
    long steps = 0;
    const double tend = 0.25;
    while (t < tend * (1 - 1e-12)) {
        double dt = 1e9;
        for (int i = 0; i < n; ++i) {
            const double V = xf[i + 1] - xf[i], r = m[i] / V, u = mo[i] / m[i], p = (G - 1) * (en[i] / V - 0.5 * r * u * u);
            W[i] = {r, u, p};
            dt = std::min(dt, C * V / cs(W[i]));
        }
        dt = std::min(dt, tend - t);
        for (int i = 0; i < n; ++i) {
            const int l = std::max(i - 1, 0), r = std::min(i + 1, n - 1);
            chi[i] = 0;
            if (flatten > 0 && W[r].u < W[l].u) {
                const double z = std::abs(W[r].p - W[l].p) / std::min(W[l].p, W[r].p);
                chi[i] = std::clamp((z - flatten) / (2 * flatten), 0.0, 1.0);
            }
        }
        for (int i = 0; i < n; ++i) {
            const int l = std::max(i - 1, 0), r = std::min(i + 1, n - 1);
            const double fl = wide ? std::max({chi[l], chi[i], chi[r]}) : chi[i];
            const double xc = 0.5 * (xf[i] + xf[i + 1]);
            const double xl = i ? 0.5 * (xf[l] + xf[l + 1]) : 2 * xf[0] - xc, xr = i < n - 1 ? 0.5 * (xf[r] + xf[r + 1]) : 2 * xf[n] - xc;
            double vals[3][3] = {{W[l].r, W[i].r, W[r].r}, {W[l].u, W[i].u, W[r].u}, {W[l].p, W[i].p, W[r].p}};
            double gr[3];
            for (int v = 0; v < 3; ++v) {
                double gg = (vals[v][2] - vals[v][0]) / (xr - xl);
                gg *= 1 - fl;
                const double lo = std::min(vals[v][0], vals[v][2]), hi = std::max(vals[v][0], vals[v][2]), wi = vals[v][1];
                for (double dx : {xf[i] - xc, xf[i + 1] - xc}) {
                    const double dp = gg * dx;
                    if (dp > 0 && wi + dp > hi) gg *= hi > wi ? (hi - wi) / dp : 0;
                    else if (dp < 0 && wi + dp < lo) gg *= lo < wi ? (lo - wi) / dp : 0;
                }
                gr[v] = gg;
            }
            g0[i] = gr[0], g1[i] = gr[1], g2[i] = gr[2];
        }
        const auto fs = [&](int i, double x) {
            const W3& q = W[i];
            const double xc = 0.5 * (xf[i] + xf[i + 1]), h = 0.5 * dt;
            W3 o{q.r - h * (q.u * g0[i] + q.r * g1[i]) + g0[i] * (x - xc), q.u - h * (q.u * g1[i] + g2[i] / q.r) + g1[i] * (x - xc),
                 q.p - h * (G * q.p * g1[i] + q.u * g2[i]) + g2[i] * (x - xc)};
            return o.r > 0 && o.p > 0 ? o : q;
        };
        for (int f = 1; f < n; ++f) {
            double wf = 0.5 * (W[f - 1].u + W[f].u);
            if (mode >= 1) {
                W3 L = mode == 2 ? W[f - 1] : fs(f - 1, xf[f]), R = mode == 2 ? W[f] : fs(f, xf[f]);
                double zero = wf;
                wf = flux(L, R, &zero).s;
                if (mode == 1) {  // once more at the shifted face
                    L = fs(f - 1, xf[f] + 0.5 * dt * wf), R = fs(f, xf[f] + 0.5 * dt * wf);
                    zero = wf;
                    wf = flux(L, R, &zero).s;
                }
            }
            w[f] = wf;
        }
        w[0] = w[n] = 0;
        std::vector<F3> F(n + 1);
        for (int f = 0; f <= n; ++f) {
            double wf = w[f];
            const W3 L = f ? fs(f - 1, xf[f] + 0.5 * dt * wf) : W[0], R = f < n ? fs(f, xf[f] + 0.5 * dt * wf) : W[n - 1];
            F[f] = flux(f ? L : W[0], f < n ? R : W[n - 1], &wf);
        }
        for (int i = 0; i < n; ++i) {
            m[i] -= dt * (F[i + 1].m - F[i].m);
            mo[i] -= dt * (F[i + 1].mom - F[i].mom);
            en[i] -= dt * (F[i + 1].e - F[i].e);
        }
        for (int f = 1; f < n; ++f) xf[f] += dt * w[f];
        t += dt;
        ++steps;
    }
    std::vector<double> rows;
    for (int i = 0; i < n; ++i) {
        const double V = xf[i + 1] - xf[i], r = m[i] / V, u = mo[i] / m[i], p = (G - 1) * (en[i] / V - 0.5 * r * u * u), c = 0.5 * (xf[i] + xf[i + 1]);
        for (double v : {c, c, V, r, u, p}) rows.push_back(v);
    }
    char header[128];
    int length = snprintf(header, sizeof header, "{'descr': '<f8', 'fortran_order': False, 'shape': (%d, 6), }", n);
    while ((10 + length + 1) % 64 != 0) header[length++] = ' ';
    header[length++] = '\n';
    std::ofstream file(a[5], std::ios::binary);
    file.write("\x93NUMPY\x01\x00", 8);
    const unsigned short size = (unsigned short)length;
    file.write((const char*)&size, 2);
    file.write(header, length);
    file.write((const char*)rows.data(), rows.size() * 8);
    printf("%ld\n", steps);
}
