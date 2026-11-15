// voronoi-cpp in the library benchmark (docs/library_benchmark.md), and the writer of its shared inputs.
// Modes: points, trajectory, build, step, lloyd (blue noise); usage() lists their arguments.
// File formats and the record of each timed run: bench/libraries/libbench.hpp.

#include "../../bench/libraries/kokkos_stages.hpp"
#include "../../bench/libraries/libbench.hpp"
#include "device_memory.hpp"
#include "support.hpp"

#include <numeric>

namespace {

using namespace support;
using Mesh = voronoi::Mesh<3>;

#ifdef KOKKOS_ENABLE_CUDA
using Peak = libbench::DevicePeak;
const char* const device_name = "A100-SXM4-40GB";
#else
using Peak = libbench::HostPeak;
const char* const device_name = "2x Xeon Platinum 8360Y";
#endif

Points to_points(const double* xyz, std::uint64_t n) {
    Points p(n);
    for (std::uint64_t i = 0; i < n; ++i) p[i] = {xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2]};
    return p;
}

std::vector<double> flat(const Points& points) {
    std::vector<double> xyz;
    xyz.reserve(points.size() * 3);
    for (const auto& p : points) xyz.insert(xyz.end(), p.begin(), p.end());
    return xyz;
}

// The commit, from the environment of the run script (git rev-parse).
std::string version() { return libbench::env("LIBBENCH_COMMIT", "unknown"); }

libbench::Setup setup(const std::string& variant, const std::string& outputs, const std::string& timed) {
    libbench::Setup s;
    s.library = "voronoi-cpp";
    s.variant = variant;
    s.version = version();
    s.device = device_name;
    s.threads = Exec().concurrency();
#ifdef KOKKOS_ENABLE_CUDA
    s.threads = 1;
#endif
    s.outputs = outputs;
    s.periodic = "native";
    s.precision = "double, exact predicates on the 2^-30 grid";
    s.timed = timed;
    return s;
}

// Stages of construct_warp's lap: the per-thread kernel of the cells the warp kernel left (overflow) and the pool's
// second pass relaunch; the face output is written by the warp kernel itself and stays in "cells".
std::string warp_stage(const std::string& label, int& warp_passes) {
    if (label.rfind("shell_voronoi::construct_warp", 0) == 0) return ++warp_passes > 1 ? "relaunch" : "";
    if (label == "shell_voronoi::construct" || label == "shell_voronoi::count_overflows") return "relaunch";
    return "";
}

// Peak memory of one call of f: process-wide (sampled device use or host resident set) and, as an extra field, the
// Kokkos arrays alone (DeviceMemory, Kokkos Tools callbacks).
template <class F>
double peak_of(const F& f) {
    Peak peak;
    DeviceMemory<Memory>::current = DeviceMemory<Memory>::peak = 0;
    DeviceMemory<Memory>::live.clear();
    peak.start();
    f();
    Exec().fence();
    return peak.stop();
}

int build(int argc, char** argv) {
    const std::string file = argv[2];
    const std::string path = libbench::option(argc, argv, "path", "warp");
    const int repeats = std::stoi(libbench::option(argc, argv, "repeats", "3"));
    const auto frames = libbench::read_frames(file);
    const std::uint64_t n = frames.n;
    const Positions x = to_device(to_points(frames.frame(0), n));
    const Box box{};
    const Exec exec;
    std::vector<double> volume(n);
    const Points host = to_points(frames.frame(0), n);  // the warp-host path's input
    // One build; with copy, its volumes to `volume` (outside the clock: timed runs do not copy).
    std::function<void(bool)> body;
    libbench::Setup s;
    if (path == "warp") {
        s = setup("warp clipping rebuild (cell list + construct_warp)", "volumes faces areas centroids",
                  "points on the device to cells on the device: cell list, grid, cell arrays, clipping");
        body = [&](bool copy) {
            neighbor_search::CellList<Exec> list;
            neighbor_search::configure(list, static_cast<int>(n), box, std::cbrt(1.0 / double(n)));
            neighbor_search::build(exec, list, x);
            libbench::lap("search", "cell list (configure, Morton keys, radix sort, slots, levels)");
            shell_voronoi::Cells<Memory> cells(static_cast<int>(n), false);
            libbench::lap("prepare", "cell arrays (allocation)");
            const std::size_t first = libbench::kokkos_stages::kernels().size();
            shell_voronoi::construct_warp(exec, shell_voronoi::make_grid(list), cells);
            exec.fence();
            libbench::lap("cells", "construct_warp");
            int passes = 0;
            libbench::kokkos_stages::classify(
                "cells", [&](const std::string& l, std::size_t) { return warp_stage(l, passes); }, first);
            if (!copy) return;
            const auto v = to_host(cells.volume);
            for (std::uint64_t i = 0; i < n; ++i) volume[i] = v(i);
        };
    } else if (path == "warp-host" || path == "warp-host-vc") {
        if (path == "warp-host")
            s = setup("warp clipping rebuild, host to host (copy in, cell list + construct_warp, copy out)",
                      "volumes faces areas centroids",
                      "points in host memory to cells in host memory: points copied to the device, cell list, grid, "
                      "cell arrays, clipping, then volumes, centroids, per-cell face starts and counts and the whole "
                      "face pool (neighbours, area vectors, face centroids) copied back");
        else
            s = setup("warp clipping rebuild, host to host, volumes and centroids copied out",
                      "volumes centroids (faces built on the device, not copied back)",
                      "points in host memory to volumes and centroids in host memory: points copied to the device, "
                      "cell list, grid, cell arrays, clipping (faces included), volumes and centroids copied back");
        body = [&](bool copy) {
            const Positions xd = to_device(host);
            libbench::lap("transfer_in", "points to the device");
            neighbor_search::CellList<Exec> list;
            neighbor_search::configure(list, static_cast<int>(n), box, std::cbrt(1.0 / double(n)));
            neighbor_search::build(exec, list, xd);
            libbench::lap("search", "cell list (configure, Morton keys, radix sort, slots, levels)");
            shell_voronoi::Cells<Memory> cells(static_cast<int>(n), false);
            libbench::lap("prepare", "cell arrays (allocation)");
            const std::size_t first = libbench::kokkos_stages::kernels().size();
            shell_voronoi::construct_warp(exec, shell_voronoi::make_grid(list), cells);
            libbench::lap("cells", "construct_warp");
            int passes = 0;
            libbench::kokkos_stages::classify(
                "cells", [&](const std::string& l, std::size_t) { return warp_stage(l, passes); }, first);
            const auto v = to_host(cells.volume);
            const auto c = to_host(cells.centroid);
            if (path == "warp-host-vc") {  // the outputs of the volumes-only codes: volumes and centroids
                libbench::lap("transfer_out", "volumes and centroids to the host");
                if (copy)
                    for (std::uint64_t i = 0; i < n; ++i) volume[i] = v(i);
                return;
            }
            const auto start = to_host(cells.face_start);
            const auto count = to_host(cells.owned_count);
            const auto nb = to_host(cells.neighbour);
            const auto area = to_host(cells.area);
            const auto fc = to_host(cells.face_centroid);
            libbench::lap("transfer_out", "volumes, centroids and the face pool to the host");
            if (!copy) return;
            for (std::uint64_t i = 0; i < n; ++i) volume[i] = v(i);
        };
    } else {
        s = setup("exact start (Mesh::update from scratch + update_cells)",
                  "Delaunay tetrahedra, volumes faces areas centroids, per-cell face lists",
                  "points on the device to mesh and cells on the device: Mesh construction, update, update_cells");
        body = [&](bool copy) {
            Mesh mesh(exec, box);
            libbench::lap("prepare", "Mesh construction");
            const voronoi::Report r = mesh.update(x);
            libbench::lap("exact", "Mesh::update (host time and allocation outside kernels)");
            const std::size_t built = libbench::kokkos_stages::kernels().size();
            mesh.update_cells();
            exec.fence();
            libbench::lap("faces", "update_cells");
            // In update: snap and cell list, warp clipping with rings, its overflow cells, then the exact start
            // (from_rings = tet_mesh assembly, check, exact rebuilds of bad cells) and the mesh's faces (geometry).
            int passes = 0;
            bool started = false;
            std::size_t last_start = 0;
            for (std::size_t i = 0; i < built; ++i)
                if (libbench::kokkos_stages::kernels()[i].label.rfind("tet_start::", 0) == 0 ||
                    libbench::kokkos_stages::kernels()[i].label == "tet_mesh::represent")
                    last_start = i;
            libbench::kokkos_stages::classify(
                "exact",
                [&](const std::string& l, std::size_t i) -> std::string {
                    if (l == "voronoi::snap" || l.rfind("cell_list::", 0) == 0) return "search";
                    if (l.rfind("tet_repair::", 0) == 0) return "prepare";  // the moving mesh's repair state
                    if (l.rfind("tet_start::", 0) == 0) started = true;
                    if (started && l.rfind("shell_voronoi::", 0) == 0) return "relaunch";
                    if (!started && l.rfind("shell_voronoi::", 0) == 0)
                        return warp_stage(l, passes).empty() ? "cells" : "relaunch";
                    if (started && i > last_start) return "faces";
                    return "";  // from_rings, check: stays in "exact"
                },
                0, built);
            if (!copy) return;
            if (r.resorted) throw std::runtime_error("unexpected re-sort");
            const auto v = to_host(mesh.volume());
            for (std::uint64_t i = 0; i < n; ++i) volume[i] = v(i);
        };
    }
    libbench::stages().method = "steady_clock laps, device fenced at stage ends; inside a call, Kokkos kernels by "
                                "label (Kokkos Tools callbacks, fenced)";
    const std::function<void()> timed_body = [&] { body(false); };
    body(true);  // warm-up, and the volumes
    libbench::write_volumes(libbench::option(argc, argv, "volumes"), volume);
    double kokkos_peak = 0;
    libbench::run_protocol(
        s, file, n, "build", repeats,
        [&] {
            const double p = peak_of(timed_body);
            kokkos_peak = double(DeviceMemory<Memory>::peak);
            return p;
        },
        [&] {
            libbench::kokkos_stages::enable(libbench::stages().on);
            const double t0 = libbench::start_clock();
            timed_body();
            const double t = libbench::now() - t0;
            libbench::kokkos_stages::enable(false);
            return t;
        });
    std::cout << "{\"library\":\"voronoi-cpp\",\"variant\":\"" << s.variant
              << "\",\"kokkos_arrays_peak_bytes\":" << kokkos_peak << ",\"n\":" << n << "}" << '\n' << std::flush;
    return 0;
}

// Moving mesh: the first frame builds (untimed), then each later frame is one update + update_cells, timed per step.
int step(int argc, char** argv) {
    const std::string file = argv[2];
    const auto frames = libbench::read_frames(file);
    const std::uint64_t n = frames.n;
    const Exec exec;
    auto s =
        setup("moving-mesh step (Mesh::update + update_cells)", "Delaunay tetrahedra, volumes faces areas centroids",
              "positions on the device to repaired mesh and cells on the device, per step");
    Mesh mesh(exec, Box{});
    std::vector<int> label(n);
    std::iota(label.begin(), label.end(), 0);
    auto follow = [&](const voronoi::Report& r) {
        if (!r.resorted) return;
        const auto p = to_host(mesh.permutation());
        std::vector<int> relabel(n);
        for (std::uint64_t i = 0; i < n; ++i) relabel[i] = label[p(i)];
        label.swap(relabel);
    };
    auto positions = [&](std::uint64_t f) {  // frame f in the mesh's current cell order
        Points p(n);
        const double* xyz = frames.frame(f);
        for (std::uint64_t i = 0; i < n; ++i) p[i] = {xyz[3 * label[i]], xyz[3 * label[i] + 1], xyz[3 * label[i] + 2]};
        return to_device(p);
    };
    // Peak memory from before the first build: the mesh's start and its steps, process-wide and Kokkos arrays.
    Peak peak;
    peak.start();
    follow(mesh.update(positions(0)));
    mesh.update_cells();
    const std::uint64_t built = DeviceMemory<Memory>::current;
    DeviceMemory<Memory>::peak = built;
    for (std::uint64_t f = 1; f < frames.frames; ++f) {
        const Positions x = positions(f);
        exec.fence();
        const double t0 = libbench::now();
        const voronoi::Report r = mesh.update(x);
        mesh.update_cells();
        exec.fence();
        const double seconds = libbench::now() - t0;
        follow(r);
        std::ostringstream extra;
        extra << ",\"flips\":" << r.flips << ",\"stuck\":" << r.stuck << ",\"rebuilt\":" << r.rebuilt;
        libbench::record(s, file, libbench::input_name(file), n, "step", static_cast<int>(f), seconds, -1, extra.str());
    }
    std::cout << "{\"library\":\"voronoi-cpp\",\"variant\":\"" << s.variant
              << "\",\"start_and_steps_peak_bytes\":" << peak.stop() << ",\"kokkos_arrays_after_start_bytes\":" << built
              << ",\"kokkos_arrays_step_peak_bytes\":" << DeviceMemory<Memory>::peak << ",\"n\":" << n << "}"
              << '\n' << std::flush;
    const auto v = to_host(mesh.volume());
    std::vector<double> volume(n);
    for (std::uint64_t i = 0; i < n; ++i) volume[label[i]] = v(i);
    libbench::write_volumes(libbench::option(argc, argv, "volumes"), volume);
    return 0;
}

// Blue noise as in Ray et al. 2018 and Basselin et al. 2021 (centroidal Voronoi tessellation): Lloyd iterations from
// the points of `in` in the periodic unit box, each moving every point to its cell's centroid (the warp build's centroid
// is relative to the generator), wrapped and snapped to the 2^-30 grid. Prints the rms spread of the cell volumes
// (relative to the mean) every 10 iterations.
int lloyd(const std::string& in, int iterations, const std::string& out) {
    const auto frames = libbench::read_frames(in);
    const std::uint64_t n = frames.n;
    Points p = to_points(frames.frame(0), n);
    const Exec exec;
    const Box box{};
    for (int it = 1; it <= iterations; ++it) {
        const Positions x = to_device(p);
        neighbor_search::CellList<Exec> list;
        neighbor_search::configure(list, static_cast<int>(n), box, std::cbrt(1.0 / double(n)));
        neighbor_search::build(exec, list, x);
        shell_voronoi::Cells<Memory> cells(static_cast<int>(n), false);
        shell_voronoi::construct_warp(exec, shell_voronoi::make_grid(list), cells);
        const auto c = to_host(cells.centroid);
        const auto v = to_host(cells.volume);
        double s1 = 0, s2 = 0;
        for (std::uint64_t i = 0; i < n; ++i) {
            for (int a = 0; a < 3; ++a) p[i][a] = wrap(p[i][a] + c(i, a));
            const double r = v(i) * double(n);
            s1 += r, s2 += r * r;
        }
        to_grid(p);
        if (it % 10 == 0 || it == iterations)
            std::cout << "lloyd: iteration " << it << " volume/mean: rms spread "
                      << std::sqrt(std::max(0.0, s2 / double(n) - (s1 / double(n)) * (s1 / double(n)))) << "\n";
    }
    libbench::write_frames(out, n, flat(p));
    std::cout << "wrote " << n << " points to " << out << "\n";
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    Kokkos::ScopeGuard kokkos(argc, argv);
    DeviceMemory<Memory>::start();
    const std::string mode = argc > 1 ? argv[1] : "";
    if (mode == "points" && argc >= 5) {
        const Points p = make_points(argv[3], std::stoi(argv[2]));
        libbench::write_frames(argv[4], p.size(), flat(p));
        std::cout << "wrote " << p.size() << " points to " << argv[4] << "\n";
        return 0;
    }
    if (mode == "trajectory" && argc >= 7) {
        Points p = in_slot_order(make_points(argv[3], std::stoi(argv[2])));
        const double spacing = std::cbrt(1.0 / double(p.size()));
        const double distance = std::stod(argv[4]) * spacing;
        std::vector<double> xyz = flat(p);
        const Flow flow;
        for (int s = 0; s < std::stoi(argv[5]); ++s) {
            flow.advect(p, distance);
            const auto f = flat(p);
            xyz.insert(xyz.end(), f.begin(), f.end());
        }
        libbench::write_frames(argv[6], p.size(), xyz);
        std::cout << "wrote " << xyz.size() / (3 * p.size()) << " frames of " << p.size() << " points to " << argv[6]
                  << "\n";
        return 0;
    }
    if (mode == "lloyd" && argc >= 5) return lloyd(argv[2], std::stoi(argv[3]), argv[4]);
    if (mode == "build" && argc >= 3) return build(argc, argv);
    if (mode == "step" && argc >= 3) return step(argc, argv);
    std::cerr << "usage: library_bench points <n> <distribution> <file>\n"
                 "       library_bench trajectory <n> <distribution> <spacings> <steps> <file>\n"
                 "       library_bench build <points file> [--path=warp|warp-host|warp-host-vc|exact] [--repeats=3] "
                 "[--volumes=file]\n"
                 "       library_bench step <trajectory file> [--volumes=file]\n"
                 "       library_bench lloyd <points file> <iterations> <file>\n";
    return 2;
}
