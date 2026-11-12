// Prototype bench for idea D (docs/ideas.md): the exact start built Delaunay-first, without clipping.
// `insert`: tet_insert (design 1) through Mesh::set_start, against main's start; `motion`: start from the lattice's mesh and move the points to their positions through Mesh::update (design 2).
// Each mode also times main's exact start on the same points and compares the meshes bit for bit.

#include "device_memory.hpp"
#include "support.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

namespace {

using namespace support;

// FNV-1a over 64-bit words. Used by: the checksums.
struct Hash {
    std::uint64_t h = 1469598103934665603ull;
    void mix(std::uint64_t u) { h = (h ^ u) * 1099511628211ull; }
    void mix(double d) {
        std::uint64_t u;
        std::memcpy(&u, &d, sizeof u);
        mix(u);
    }
};

// The bits of volumes and centroids (as voronoi_bench's geometry_checksum), faces sorted by (owner, neighbour) with
// area and centroid bits (faces_checksum), and each cell's sorted neighbour ids (lists). Used by: main's modes.
struct Checksums {
    std::uint64_t geometry = 0, faces = 0, lists = 0;
    bool operator==(const Checksums& o) const { return geometry == o.geometry && faces == o.faces && lists == o.lists; }
};
Checksums checksums(Mesh& mesh) {
    mesh.update_cells();
    Checksums c;
    const auto volume = to_host(mesh.volume());
    const auto centroid = to_host(mesh.centroid());
    Hash g;
    for (int i = 0; i < mesh.particles(); ++i) {
        g.mix(volume(i));
        for (int a = 0; a < 3; ++a) g.mix(centroid(i, a));
    }
    c.geometry = g.h;
    const auto owner = to_host(mesh.owner());
    const auto neighbour = to_host(mesh.neighbour());
    const auto area = to_host(mesh.area());
    const auto fc = to_host(mesh.face_centroid());
    std::vector<int> order(mesh.faces());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        return std::make_pair(owner(a), neighbour(a)) < std::make_pair(owner(b), neighbour(b));
    });
    Hash f;
    for (const int k : order) {
        f.mix(static_cast<std::uint64_t>(owner(k)) << 32 | static_cast<std::uint32_t>(neighbour(k)));
        for (int a = 0; a < 3; ++a) f.mix(area(k, a));
        for (int a = 0; a < 3; ++a) f.mix(fc(k, a));
    }
    c.faces = f.h;
    std::vector<std::vector<int>> others(mesh.particles());
    for (int k = 0; k < mesh.faces(); ++k) {
        others[owner(k)].push_back(neighbour(k));
        others[neighbour(k)].push_back(owner(k));
    }
    Hash l;
    for (auto& o : others) {
        std::sort(o.begin(), o.end());
        l.mix(static_cast<std::uint64_t>(o.size()));
        for (int j : o) l.mix(static_cast<std::uint64_t>(j));
    }
    c.lists = l.h;
    return c;
}

std::ostream& operator<<(std::ostream& out, const Checksums& c) {
    return out << "geometry_checksum=" << c.geometry << " faces_checksum=" << c.faces << " lists_checksum=" << c.lists;
}

// Main's exact start on x: the warm start_ms of voronoi_bench (clipping with rings and tet_start::build), median of
// three, then a Mesh built by update() for the checksums. Used by: main's modes.
Checksums main_start(const Positions& x, const Box& box, int n) {
    const Exec exec;
    double start_ms = 0;
    tet_start::Stats start;
    {  // freed before the Mesh: at 256³ both do not fit
        const auto list = cell_list(x, box);
        const auto grid = shell_voronoi::make_grid(list);
        auto cells = cells_with_rings(list);
        tet_mesh::Mesh<Memory> tets;
        shell_voronoi::construct_warp(exec, grid, cells);
        start = tet_start::build(exec, grid, cells, tets);
        start_ms = median_ms(3, [&] {
            shell_voronoi::construct_warp(exec, grid, cells);
            start = tet_start::build(exec, grid, cells, tets);
        });
    }
    Mesh mesh(exec, box);
    voronoi::Timings t;
    mesh.update(x, &t);
    const Checksums c = checksums(mesh);
    std::cout << "main_start: start_ms=" << start_ms << " Mcells_s=" << n / start_ms / 1e3 << " exact=" << start.exact
              << " tets=" << start.tets << " first_update_ms=" << t.build + t.geometry << " " << c << "\n";
    return c;
}

// Design 2: points paired with lattice sites by rank in slot order, the lattice's mesh built (by clipping here; a
// closed form would replace it), then moved in equal steps of at most `step` spacings per update.
int motion(const std::string& kind, int requested, double step, int most) {
    const Box box;
    const Points target = in_slot_order(make_points(kind, requested, box), box);
    const Points lattice = in_slot_order(make_points("lattice", requested, box), box);
    const int n = static_cast<int>(target.size());
    if (static_cast<int>(lattice.size()) != n) {
        std::cout << "motion: " << kind << " n=" << n << " is not a lattice size\n";
        return 1;
    }
    const double spacing = std::cbrt(1.0 / n);
    std::vector<Point> shift(n);
    double largest = 0, mean = 0;
    for (int i = 0; i < n; ++i) {
        double r2 = 0;
        for (int a = 0; a < 3; ++a) {
            shift[i][a] = nearest_image(target[i][a] - lattice[i][a]);
            r2 += shift[i][a] * shift[i][a];
        }
        largest = std::max(largest, std::sqrt(r2) / spacing);
        mean += std::sqrt(r2) / spacing / n;
    }
    const int steps = std::min(most, std::max(1, static_cast<int>(std::ceil(largest / step))));
    std::cout << "# motion kind=" << kind << " n=" << n << " largest_shift=" << largest << " mean_shift=" << mean
              << " spacings, steps=" << steps << " (at most " << step << " spacings each)\n";
    const Positions xt = to_device(target);
    const Checksums reference = main_start(xt, box, n);
    const Exec exec;
    Mesh mesh(exec, box);
    voronoi::Timings t0;
    mesh.update(to_device(lattice), &t0);
    std::cout << "lattice_start: ms=" << t0.build + t0.geometry << " (clipping)\n";
    double repair_ms = 0, geometry_ms = 0;
    long long flips = 0, rounds = 0, stuck = 0, host_flips = 0, rebuilds = 0;
    Points x(n);
    for (int s = 1; s <= steps; ++s) {
        const double f = double(s) / steps;
        for (int i = 0; i < n; ++i)
            for (int a = 0; a < 3; ++a) x[i][a] = s == steps ? target[i][a] : wrap(lattice[i][a] + f * shift[i][a]);
        const Positions xd = to_device(x);
        voronoi::Timings t;
        const voronoi::Report r = mesh.update(xd, &t);
        repair_ms += t.repair + t.fallback;
        geometry_ms += t.geometry;
        flips += r.flips, rounds += r.rounds, stuck += r.stuck, host_flips += r.host_flips, rebuilds += r.rebuilt;
        if (s <= 3 || s == steps || r.rebuilt || r.stuck)
            std::cout << "motion_step: s=" << s << " repair_ms=" << t.repair << " host_ms=" << t.fallback
                      << " geometry_ms=" << t.geometry << " flips=" << r.flips << " rounds=" << r.rounds
                      << " stuck=" << r.stuck << " host_flips=" << r.host_flips << " rebuilt=" << r.rebuilt
                      << " overlapped=" << r.overlapped << "\n";
    }
    const Checksums c = checksums(mesh);
    // The motion's own cost: repairs of every step and one geometry at the end (the last step's).
    const double last_geometry = geometry_ms / steps;
    const double total = repair_ms + last_geometry;
    std::cout << "motion: kind=" << kind << " steps=" << steps << " repair_ms=" << repair_ms
              << " geometry_last_ms=" << last_geometry << " total_ms=" << total << " Mcells_s=" << n / total / 1e3
              << " flips_per_cell=" << double(flips) / n << " rounds=" << rounds << " stuck=" << stuck
              << " host_flips=" << host_flips << " rebuilds=" << rebuilds << " " << c
              << " same_as_main=" << (c == reference) << "\n";
    return c == reference ? 0 : 1;
}

// Median of `repeats` warm rebuilds of `mesh` from x: build and geometry ms. Used by: insert.
std::pair<double, double> rebuild_ms(Mesh& mesh, const Positions& x, int repeats) {
    std::vector<double> build, geometry;
    for (int r = 0; r < repeats; ++r) {
        voronoi::Timings t;
        mesh.rebuild(x, &t);
        build.push_back(t.build);
        geometry.push_back(t.geometry);
    }
    std::sort(build.begin(), build.end());
    std::sort(geometry.begin(), geometry.end());
    return {build[repeats / 2], geometry[repeats / 2]};
}

// Design 1: main's start and the Delaunay-first start on the same points, warm, with the peak device memory of a
// first build of each, the insertion rounds and the checksums of both meshes.
int insert(const std::string& kind, int requested, int stride) {
    const Box box;
    const Exec exec;
    const Positions x = to_device(in_slot_order(make_points(kind, requested, box), box));
    const int n = static_cast<int>(x.extent(0));
    std::cout << "# insert kind=" << kind << " n=" << n << " stride=" << stride << "\n";
    main_start(x, box, n);
    Checksums sums[2];
    bool delaunay_exact = false;
    for (int d = 0; d < 2; ++d) {
        DeviceMemory<Memory>::phase("before", n, false);
        Mesh mesh(exec, box);
        mesh.set_start(d ? voronoi::Start::delaunay : voronoi::Start::clipping, stride);
        mesh.update(x);
        DeviceMemory<Memory>::phase(d ? "delaunay_first_build" : "main_build", n, false);
        // Delaunay-first takes seconds at 256³: one warm rebuild there.
        const auto [build, geometry] = rebuild_ms(mesh, x, d && n > (1 << 22) ? 1 : 3);
        sums[d] = checksums(mesh);
        std::cout << (d ? "delaunay" : "main") << ": build_ms=" << build << " geometry_ms=" << geometry
                  << " build_Mcells_s=" << n / build / 1e3 << " total_Mcells_s=" << n / (build + geometry) / 1e3 << " "
                  << sums[d] << "\n";
        if (!d) continue;
        const tet_insert::Stats& s = mesh.insert_stats();
        delaunay_exact = s.exact;
        std::cout << "insert_stats: exact=" << s.exact << " coarse=" << s.coarse << " rounds=" << s.rounds
                  << " flips_per_cell=" << double(s.flips) / n << " flip_rounds=" << s.flip_rounds
                  << " walk_steps_per_cell=" << double(s.walk_steps) / n << " stuck=" << s.stuck << " left=" << s.left
                  << " tets_per_cell=" << double(s.tets) / n << " coarse_ms=" << s.coarse_ms
                  << " locate_ms=" << s.locate_ms << " split_ms=" << s.split_ms << " flip_ms=" << s.flip_ms
                  << " host_ms=" << s.host_ms << " host_rebuilds=" << s.host_rebuilds << " finish_ms=" << s.finish_ms
                  << "\n";
        for (std::size_t r = 0; r < s.per_round.size(); ++r) {
            const auto& q = s.per_round[r];
            std::cout << "insert_round: r=" << r << " inserted=" << q.inserted << " left=" << q.left
                      << " degenerate=" << q.degenerate << " walk_steps=" << q.walk_steps << " flips=" << q.flips
                      << " flip_rounds=" << q.flip_rounds << " stuck=" << q.stuck
                      << " host_rebuilds=" << q.host_rebuilds << " host_stuck=" << q.host_stuck << "\n";
        }
    }
    // A Delaunay-first build that did not finish exactly fell back to clipping: then the sums agree by construction.
    std::cout << "insert: kind=" << kind << " delaunay_exact=" << delaunay_exact
              << " same_as_main=" << (sums[0] == sums[1]) << "\n";
    return sums[0] == sums[1] ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    Kokkos::ScopeGuard kokkos(argc, argv);
    const std::vector<std::string> args(argv + 1, argv + argc);
    if (std::find(args.begin(), args.end(), "--memory") != args.end()) DeviceMemory<Memory>::start();
    try {
        if (args.size() >= 3 && args[0] == "insert")
            return insert(args[2], std::stoi(args[1]), args.size() > 3 && args[3][0] != '-' ? std::stoi(args[3]) : 64);
        if (args.size() >= 4 && args[0] == "motion")
            return motion(args[2], std::stoi(args[1]), std::stod(args[3]), args.size() > 4 ? std::stoi(args[4]) : 1000);
    } catch (const std::exception& e) {
        std::cout << std::flush;
        std::cerr << "dfirst_bench: " << e.what() << "\n";
        return 3;
    }
    std::cerr << "usage: dfirst_bench insert <n> <kind> [stride] [--memory]\n"
                 "       dfirst_bench motion <n> <kind> <spacings per step> [most steps]\n";
    return 2;
}
