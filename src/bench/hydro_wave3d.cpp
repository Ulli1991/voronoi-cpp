// Diagnosis (branch dim-1d-diag): order of the 3D scheme on problems with an exact solution, default code paths only.
//
//   hydro_wave3d <sound|simple|vortex|tube> <nx> [--moving] [--courant=c] [--jitter=spacings] [--amp=a] [--limiter=face|none]
//                [--out=file.npy] [--max-steps=m]
//
// sound: a linear wave as hydro_1d sound, --amp, box as simple, t = 1 (amp 0: a uniform state on the moving mesh).
// simple: the exact isentropic simple wave of hydro_1d along x in [0, 1) x [0, 1/4)^2, nx * nx/4 * nx/4 cells, gamma 1.4, t = 0.2.
// vortex: Yee's isentropic vortex (beta 5, gamma 1.4) in [-5, 5)^2 x [0, 2.5), nx * nx * nx/4 cells, t = 10.
// tube: periodic Sod, left state in [0.5, 1.5) of [0, 2) x [0, 1/4)^2, 2 nx * nx/4 * nx/4 cells, t = 0.25.
// Cells start from the point value at the centroid. Rows of the .npy: centroid x, y, V, rho, vx, vy, P, in id order.

#include "finite_volume.hpp"
#include "support.hpp"

#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace support;
using FV = hydro::FiniteVolume<3, Exec, hydro::HLLC>;
using State = hydro::State<3>;
constexpr double G = 1.4;
constexpr double two_pi = 6.283185307179586;

std::string flag(int argc, char** argv, const char* name, const char* fallback) {
    const std::size_t length = std::strlen(name);
    for (int a = 3; a < argc; ++a)
        if (std::strncmp(argv[a], name, length) == 0 && argv[a][length] == '=') return argv[a] + length + 1;
    return fallback;
}
bool has(int argc, char** argv, const char* name) {
    for (int a = 3; a < argc; ++a)
        if (std::strcmp(argv[a], name) == 0) return true;
    return false;
}

State initial(const std::string& p, double x, double y, double amp) {
    if (p == "simple") {
        const double c = 1 + amp * std::sin(two_pi * x), rho = std::pow(c, 5.0);
        return {rho, 5 * (c - 1), 0, 0, std::pow(rho, G) / G};
    }
    if (p == "sound") {  // right-going linear wave along x, c = 1, as hydro_1d
        const double w = amp * std::sin(two_pi * x);
        return {1 + w, w, 0, 0, (1 + G * w) / G};
    }
    if (p == "vortex") {
        const double beta = 5, r2 = x * x + y * y, e = std::exp(1 - r2);
        const double T = 1 - (G - 1) * beta * beta / (8 * G * two_pi * two_pi / 4) * e;
        const double rho = std::pow(T, 1 / (G - 1)), w = beta / two_pi * std::exp(0.5 * (1 - r2));
        return {rho, -w * y, w * x, 0, rho * T};
    }
    const bool left = x >= 0.5 && x < 1.5;
    return left ? State{1, 0, 0, 0, 1} : State{0.125, 0, 0, 0, 0.1};
}

}  // namespace

int main(int argc, char** argv) {
    Kokkos::ScopeGuard kokkos(argc, argv);
    const std::string problem = argv[1];
    const int nx = std::stoi(argv[2]);
    const double courant = std::stod(flag(argc, argv, "--courant", "0.3")), jitter = std::stod(flag(argc, argv, "--jitter", "0.1"));
    const double amp = std::stod(flag(argc, argv, "--amp", "0.1"));
    const long long max_steps = std::stoll(flag(argc, argv, "--max-steps", "0"));
    const bool moving = has(argc, argv, "--moving");
    const std::string out = flag(argc, argv, "--out", "");
    std::array<int, 3> cells = {nx, nx / 4, nx / 4};
    std::array<double, 3> side = {1, 0.25, 0.25}, origin = {0, 0, 0};
    double t_end = problem == "sound" ? 1.0 : 0.2;
    if (problem == "vortex") {
        cells = {nx, nx, nx / 4};
        side = {10, 10, 2.5};
        origin = {-5, -5, 0};
        t_end = 10;
    } else if (problem == "tube") {
        cells = {2 * nx, nx / 4, nx / 4};
        side = {2, 0.25, 0.25};
        t_end = 0.25;
    }
    t_end = std::stod(flag(argc, argv, "--t-end", std::to_string(t_end).c_str()));
    const Box box(side[0], side[1], side[2]);
    const hydro::Gas gas{G};
    Points points;
    std::mt19937_64 rng(1);
    std::uniform_real_distribution<double> shift(-jitter, jitter);
    for (int i = 0; i < cells[0]; ++i)
        for (int j = 0; j < cells[1]; ++j)
            for (int k = 0; k < cells[2]; ++k) {
                const int index[3] = {i, j, k};
                Point p;
                for (int a = 0; a < 3; ++a) {
                    const double h = side[a] / cells[a];
                    p[a] = std::fmod((index[a] + 0.5 + shift(rng)) * h + side[a], side[a]);
                }
                points.push_back(p);
            }
    const long long n = static_cast<long long>(points.size());
    const Exec exec;
    FV::Mesh mesh(exec, box);
    mesh.update(to_device(points));
    mesh.update_cells();
    FV fv(exec, mesh, gas, 1, hydro::Update::per_face, has(argc, argv, "--limiter=none") ? hydro::Limiter::none : hydro::Limiter::face_centroid,
          moving ? hydro::Motion::moving : hydro::Motion::static_mesh);
    fv.two_pass = has(argc, argv, "--two-pass");
    fv.regularise = !has(argc, argv, "--no-regularise");
    fv.flat.z = std::stod(flag(argc, argv, "--flatten", "0"));
    fv.flat.wide = has(argc, argv, "--wide");
    {
        const auto x = to_host(mesh.positions());
        const auto c = to_host(mesh.centroid());
        const auto V = to_host(mesh.volume());
        auto Q = Kokkos::create_mirror_view(fv.state());
        for (long long i = 0; i < n; ++i) {
            double at[2];
            for (int a = 0; a < 2; ++a) at[a] = std::fmod(x(i, a) + c(i, a) + 2 * side[a], side[a]) + origin[a];
            const State u = hydro::conserved(initial(problem, at[0], at[1], amp), gas);
            for (int v = 0; v < 5; ++v) Q(i, v) = u[v] * V(i);
        }
        Kokkos::deep_copy(fv.state(), Q);
    }
    Kokkos::Timer timer;
    double t = 0;
    long long steps = 0;
    while (t < t_end * (1 - 1e-12) && (max_steps == 0 || steps < max_steps)) {
        const double dt = std::min(fv.time_step(courant), t_end - t);
        fv.step(dt);
        t += dt;
        ++steps;
    }
    exec.fence();
    const double wall = timer.seconds();
    const hydro::MeshStats& ms = fv.mesh_stats();
    std::cout << "ours3d: problem=" << problem << " nx=" << nx << " n=" << n << " moving=" << moving << " courant=" << courant << " jitter=" << jitter
              << " steps=" << steps << " t=" << t << " rebuilds=" << ms.rebuilds << " wall_s=" << wall << " M_cell_updates_per_s=" << n * steps / wall / 1e6 << "\n";
    const std::string out2 = flag(argc, argv, "--out2", "");
    if (!out2.empty()) {  // generator xyz, centroid xyz, V, rho, vx, vy, vz, P, box coordinates plus the origin, id order
        mesh.update_cells();
        const auto x = to_host(mesh.positions());
        const auto c = to_host(mesh.centroid());
        const auto V = to_host(mesh.volume());
        const auto Q = to_host(fv.state());
        std::vector<std::array<double, 12>> rows(static_cast<std::size_t>(n));
        for (long long i = 0; i < n; ++i) {
            const State W = hydro::primitive(State{Q(i, 0) / V(i), Q(i, 1) / V(i), Q(i, 2) / V(i), Q(i, 3) / V(i), Q(i, 4) / V(i)}, gas);
            auto& r = rows[static_cast<std::size_t>(i)];
            for (int a = 0; a < 3; ++a) {
                r[a] = x(i, a) + origin[a];
                r[3 + a] = x(i, a) + c(i, a) + origin[a];
            }
            r[6] = V(i);
            for (int v = 0; v < 5; ++v) r[7 + v] = W[v];
        }
        char header[128];
        int length = std::snprintf(header, sizeof header, "{'descr': '<f8', 'fortran_order': False, 'shape': (%zu, 12), }", rows.size());
        while ((10 + length + 1) % 64 != 0) header[length++] = ' ';
        header[length++] = '\n';
        std::ofstream file(out2, std::ios::binary);
        file.write("\x93NUMPY\x01\x00", 8);
        const unsigned short size = static_cast<unsigned short>(length);
        file.write(reinterpret_cast<const char*>(&size), 2);
        file.write(header, length);
        file.write(reinterpret_cast<const char*>(rows.data()), static_cast<std::streamsize>(rows.size() * sizeof rows[0]));
    }
    if (!out.empty()) {
        mesh.update_cells();
        const auto x = to_host(mesh.positions());
        const auto c = to_host(mesh.centroid());
        const auto V = to_host(mesh.volume());
        const auto Q = to_host(fv.state());
        std::vector<std::array<double, 7>> rows;
        rows.reserve(static_cast<std::size_t>(n));
        for (long long i = 0; i < n; ++i) {
            const State W = hydro::primitive(State{Q(i, 0) / V(i), Q(i, 1) / V(i), Q(i, 2) / V(i), Q(i, 3) / V(i), Q(i, 4) / V(i)}, gas);
            rows.push_back({std::fmod(x(i, 0) + c(i, 0) + 2 * side[0], side[0]) + origin[0], std::fmod(x(i, 1) + c(i, 1) + 2 * side[1], side[1]) + origin[1],
                            V(i), W[0], W[1], W[2], W[4]});
        }
        char header[128];
        int length = std::snprintf(header, sizeof header, "{'descr': '<f8', 'fortran_order': False, 'shape': (%zu, 7), }", rows.size());
        while ((10 + length + 1) % 64 != 0) header[length++] = ' ';
        header[length++] = '\n';
        std::ofstream file(out, std::ios::binary);
        file.write("\x93NUMPY\x01\x00", 8);
        const unsigned short size = static_cast<unsigned short>(length);
        file.write(reinterpret_cast<const char*>(&size), 2);
        file.write(header, length);
        file.write(reinterpret_cast<const char*>(rows.data()), static_cast<std::streamsize>(rows.size() * sizeof rows[0]));
    }
    return 0;
}
