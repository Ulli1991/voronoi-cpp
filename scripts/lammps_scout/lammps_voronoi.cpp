// Driver for the LAMMPS scout (research_notes/lammps_voronoi_2026-11-12.md), not part of the library: reads LAMMPS
// text dumps (id x y z, sorted by id), builds the mesh of the first, updates it through the others, times each call,
// and writes per-atom volume, face counts and surface for comparison with compute voronoi/atom (compare.py).

#include "voronoi_mesh.hpp"

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <functional>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Exec = Kokkos::DefaultExecutionSpace;
using Memory = Exec::memory_space;
using XView = Kokkos::View<double* [3], Kokkos::LayoutRight, Memory>;

// One dump frame: box and positions in id order, wrapped into [0, L).
struct Frame {
    double lo[3] = {0, 0, 0}, side[3] = {0, 0, 0};
    std::vector<double> x;  // 3 per atom
    long step = 0;
};

// Reads the first frame of a LAMMPS text dump with columns id x y z (any order of rows; sorted by id here).
Frame read_dump(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open " + path);
    Frame f;
    std::string line;
    long n = 0;
    while (std::getline(in, line)) {
        if (line.rfind("ITEM: TIMESTEP", 0) == 0) {
            std::getline(in, line);
            f.step = std::stol(line);
        } else if (line.rfind("ITEM: NUMBER OF ATOMS", 0) == 0) {
            std::getline(in, line);
            n = std::stol(line);
        } else if (line.rfind("ITEM: BOX BOUNDS", 0) == 0) {
            for (int a = 0; a < 3; ++a) {
                double lo, hi;
                in >> lo >> hi;
                f.lo[a] = lo;
                f.side[a] = hi - lo;
            }
            std::getline(in, line);
        } else if (line.rfind("ITEM: ATOMS", 0) == 0) {
            f.x.assign(3 * n, 0.0);
            std::vector<char> seen(n, 0);
            for (long k = 0; k < n; ++k) {
                long id;
                double p[3];
                in >> id >> p[0] >> p[1] >> p[2];
                std::getline(in, line);
                if (id < 1 || id > n || seen[id - 1]) throw std::runtime_error("ids must be 1..n once each");
                seen[id - 1] = 1;
                for (int a = 0; a < 3; ++a) {
                    double u = std::fmod(p[a] - f.lo[a], f.side[a]);
                    if (u < 0) u += f.side[a];
                    if (u >= f.side[a]) u = 0;
                    f.x[3 * (id - 1) + a] = u;
                }
            }
            break;
        }
    }
    return f;
}

// Per-atom results on the host: volume, faces of any area, faces above relative area thresholds, surface.
void write_atoms(const voronoi::Mesh<3>& mesh, const std::string& path, double area_unit) {
    const int n = mesh.particles();
    const auto volume = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, mesh.volume());
    const auto start = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, mesh.cell_face_start());
    const auto list = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, mesh.cell_face());
    const auto area = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, mesh.area());
    const double thresholds[4] = {0.0, 1e-12, 1e-6, 1e-3};  // relative to area_unit; 0 means area > 0 exactly
    std::vector<double> rows(static_cast<std::size_t>(n) * 7);
    for (int i = 0; i < n; ++i) {
        int counts[4] = {0, 0, 0, 0};
        double surface = 0;
        for (int e = start(i); e < start(i + 1); ++e) {
            const int f = voronoi::Mesh<3>::list_face(list(e));
            const double a = std::sqrt(area(f, 0) * area(f, 0) + area(f, 1) * area(f, 1) + area(f, 2) * area(f, 2));
            surface += a;
            for (int t = 0; t < 4; ++t) counts[t] += a > thresholds[t] * area_unit;
        }
        double* r = &rows[7 * static_cast<std::size_t>(i)];
        r[0] = volume(i);
        r[1] = start(i + 1) - start(i);
        for (int t = 0; t < 4; ++t) r[2 + t] = counts[t];
        r[6] = surface;
    }
    std::FILE* out = std::fopen(path.c_str(), "wb");
    if (!out) throw std::runtime_error("cannot write " + path);
    std::fwrite(rows.data(), sizeof(double), rows.size(), out);
    std::fclose(out);
}

// Wall seconds of `work` between fences.
double seconds_of(const std::function<void()>& work) {
    Kokkos::fence();
    Kokkos::Timer timer;
    work();
    Kokkos::fence();
    return timer.seconds();
}

// Frame positions into the device view x(i, a).
void copy_in(const Frame& f, const XView& x) {
    auto h = Kokkos::create_mirror_view(x);
    for (std::size_t i = 0; i < h.extent(0); ++i)
        for (int a = 0; a < 3; ++a) h(i, a) = f.x[3 * i + a];
    Kokkos::deep_copy(x, h);
}

}  // namespace

// lammps_voronoi <out prefix> <repeats> <dump0> [dump1 ...]
int main(int argc, char** argv) {
    Kokkos::ScopeGuard kokkos(argc, argv);
    if (argc < 4) {
        std::cerr << "usage: lammps_voronoi <out prefix> <repeats> <dump0> [dump1 ...]\n";
        return 1;
    }
    const std::string prefix = argv[1];
    const int repeats = std::max(1, std::atoi(argv[2]));
    std::vector<Frame> frames;
    for (int k = 3; k < argc; ++k) frames.push_back(read_dump(argv[k]));
    const Frame& f0 = frames[0];
    const int n = static_cast<int>(f0.x.size() / 3);
    const double area_unit = std::pow(f0.side[0] * f0.side[1] * f0.side[2] / n, 2.0 / 3.0);
    std::printf("atoms %d box %.17g %.17g %.17g exec %s\n", n, f0.side[0], f0.side[1], f0.side[2], Exec::name());

    XView x("x", n);
    voronoi::Mesh<3> mesh(Exec{}, exact_predicates::Box(f0.side[0], f0.side[1], f0.side[2]));
    const double h2d = seconds_of([&] { copy_in(f0, x); });
    std::printf("copy-in dump0: %.3f ms\n", 1e3 * h2d);

    // Builds of frame 0: the first includes allocation; the rest are mesh.rebuild on the same input.
    for (int r = 0; r < repeats + 1; ++r) {
        voronoi::Report rep;
        voronoi::Timings ph;
        const double t = seconds_of([&] {
            rep = r == 0 ? mesh.update(x, &ph) : mesh.rebuild(x, &ph);
            mesh.update_cells(&ph);
        });
        std::printf("build dump0 %s: %.3f ms  %.2f M cells/s  faces %d  [build %.1f geometry %.1f cells %.1f ms]\n",
                    r == 0 ? "first" : "again", 1e3 * t, n / t * 1e-6, rep.faces, ph.build, ph.geometry, ph.cells);
    }
    write_atoms(mesh, prefix + "_0.bin", area_unit);

    // For each later frame: rebuild the mesh of frame k - 1 (untimed), then time update(frame k) + update_cells.
    XView xprev("xprev", n);
    for (std::size_t k = 1; k < frames.size(); ++k) {
        if (static_cast<int>(frames[k].x.size() / 3) != n) throw std::runtime_error("atom count changed");
        copy_in(frames[k - 1], xprev);
        copy_in(frames[k], x);
        for (int r = 0; r < repeats; ++r) {
            mesh.rebuild(xprev);
            mesh.update_cells();
            voronoi::Report rep;
            voronoi::Timings ph;
            const double t = seconds_of([&] {
                rep = mesh.update(x, &ph);
                mesh.update_cells(&ph);
            });
            std::printf(
                "update dump%zu (step %ld -> %ld): %.3f ms  %.2f M cells/s  flips %lld rounds %d stuck %d "
                "rebuilt %d host_flips %lld  [repair %.1f fallback %.1f build %.1f geometry %.1f cells %.1f ms]\n",
                k, frames[k - 1].step, frames[k].step, 1e3 * t, n / t * 1e-6, rep.flips, rep.rounds, rep.stuck,
                static_cast<int>(rep.rebuilt), rep.host_flips, ph.repair, ph.fallback, ph.build, ph.geometry, ph.cells);
        }
        write_atoms(mesh, prefix + "_" + std::to_string(k) + ".bin", area_unit);
        for (int r = 0; r < repeats; ++r) {
            const double t = seconds_of([&] {
                mesh.rebuild(x);
                mesh.update_cells();
            });
            std::printf("rebuild dump%zu: %.3f ms  %.2f M cells/s\n", k, 1e3 * t, n / t * 1e-6);
        }
    }
    return 0;
}
