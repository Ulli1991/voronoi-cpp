#pragma once

#include "exact_predicates.hpp"
#include "mesh_order.hpp"
#include "neighbor_search.hpp"
#include "shell_voronoi_warp.hpp"
#include "tet_cells.hpp"
#include "tet_flips.hpp"
#include "tet_local.hpp"
#include "tet_mesh.hpp"
#include "tet_repair.hpp"
#include "tet_start.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

// Top level (the interface luna-cpp's finite-volume code calls): Mesh<3>::update drives snap -> index -> start -> repair -> geometry (tet_*.hpp).
// Particles are named by id (index); cospherical ties break by id; topology and geometry both come from positions
// snapped to the 2³⁰ grid. Faces are stored once, by the lower id.
namespace voronoi {

namespace ep = exact_predicates;

namespace detail {
// Keeps `exec`'s CUDA device's default stream-ordered memory pool at its high-water mark when ExecSpace is
// Kokkos::Cuda (never touching CUDA for host execution spaces in a CUDA build, querying `exec.cuda_device()` rather
// than the calling host thread's active device, and setting the per-device bit only when `cudaMemPoolSetAttribute`
// succeeds). Safe no-op on non-CUDA execution spaces. Used by: Mesh<3> constructor.
template <class ExecSpace>
inline void keep_cuda_mempool(const ExecSpace& exec) {
#if defined(KOKKOS_ENABLE_CUDA)
    if constexpr (std::is_same_v<ExecSpace, Kokkos::Cuda>) {
        static std::atomic<std::uint64_t> configured_mask{0};
        const int device = exec.cuda_device();
        if (device >= 0 && device < 64) {
            const std::uint64_t bit = std::uint64_t(1) << device;
            if ((configured_mask.load(std::memory_order_relaxed) & bit) == 0) {
                cudaMemPool_t pool{};
                if (cudaDeviceGetDefaultMemPool(&pool, device) == cudaSuccess) {
                    std::uint64_t threshold = ~std::uint64_t(0);
                    if (cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &threshold) == cudaSuccess)
                        configured_mask.fetch_or(bit, std::memory_order_relaxed);
                }
            }
        }
    }
#else
    (void)exec;
#endif
}

// Trims unused cached slabs from `exec`'s CUDA default mempool (called after rebuild frees its ~20 GB temporaries).
// Safe no-op on non-CUDA execution spaces. Used by: Mesh<3>::rebuild.
template <class ExecSpace>
inline void trim_cuda_mempool(const ExecSpace& exec) {
#if defined(KOKKOS_ENABLE_CUDA)
    if constexpr (std::is_same_v<ExecSpace, Kokkos::Cuda>) {
        exec.fence();
        const int device = exec.cuda_device();
        if (device >= 0 && device < 64) {
            cudaMemPool_t pool{};
            if (cudaDeviceGetDefaultMemPool(&pool, device) == cudaSuccess) cudaMemPoolTrimTo(pool, 0);
        }
    }
#else
    (void)exec;
#endif
}

// Stage 1, snap: positions = x quantised to the grid (whole grid steps), so all later tests are exact; with a `point`
// of n rows, also its whole grid steps in the same pass (#69): quantising k * step gives k back (ep::snap), so point
// equals what a pass of ep::snap over the positions would write. A thread per coordinate, the padding column too
// (zero): consecutive threads write consecutive words, so every 32-byte sector is written whole by one instruction
// and none is first read from DRAM (a thread per row wrote each sector in pieces).
// Used by: Mesh::snap (from update with the repair's tet_repair_point; rebuild and clip without).
template <class ExecSpace, class X>
void snap_positions(const ExecSpace& exec, const X& x, const ep::Box& box,
                    const tet_mesh::Points4<typename ExecSpace::memory_space>& positions,
                    const ep::Points<typename ExecSpace::memory_space>& point = {}) {
    const double unit = box.step;
    double* const out = positions.data();
    int* const steps = point.extent(0) == positions.extent(0) ? point.view.data() : nullptr;
    const std::int64_t words = 4 * static_cast<std::int64_t>(positions.extent(0));
    Kokkos::parallel_for(
        "voronoi::snap", Kokkos::RangePolicy<ExecSpace, Kokkos::IndexType<std::int64_t>>(exec, 0, words),
        KOKKOS_LAMBDA(std::int64_t w) {
            const int a = static_cast<int>(w & 3);
            const int k = a < 3 ? ep::snap(x(w >> 2, a), box, a) : 0;
            out[w] = k * unit;
            if (steps) steps[w] = k;
        });
}

// Counts live tetrahedra in the first `count` slots. Used by: Mesh::geometry when total volume came from faces().
template <class ExecSpace, class Alive>
int count_live(const ExecSpace& exec, const Alive& alive, int count) {
    int live = 0;
    Kokkos::parallel_reduce(
        "voronoi::count_live", Kokkos::RangePolicy<ExecSpace>(exec, 0, count),
        KOKKOS_LAMBDA(int i, int& tets) { tets += alive(i) != 0; }, live);
    return live;
}

// The sum of the cell volumes, and the live tetrahedra of the first `count` slots (count >= cells).
// Used by: Mesh::geometry, for the checks that the mesh fills the box once and numbers each edge once.
template <class ExecSpace, class Volume, class Alive>
double total_volume(const ExecSpace& exec, const Volume& volume, const Alive& alive, int count, int& live) {
    double total = 0;
    const int n = static_cast<int>(volume.extent(0));
    Kokkos::parallel_reduce(
        "voronoi::total_volume", Kokkos::RangePolicy<ExecSpace>(exec, 0, Kokkos::max(count, n)),
        KOKKOS_LAMBDA(int i, double& sum, int& tets) {
            if (i < n) sum += volume(i);
            if (i < count) tets += alive(i) != 0;
        },
        total, live);
    return total;
}

// Particles on one position of the 2³⁰ grid, found by sorting on the host (a refusal only): "" if none, else the
// error naming a pair. Such particles have no bisector, so no cell, and voronoi::Mesh refuses them.
// Used by: not_exact.
template <class Positions>
std::string coincident(const Positions& positions) {
    const auto x = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, positions);
    std::vector<int> id(x.extent(0));
    std::iota(id.begin(), id.end(), 0);
    const bool third = x.extent(1) > 2;  // D = 2 or 3
    auto key = [&](int i) { return std::array<double, 3>{x(i, 0), x(i, 1), third ? x(i, 2) : 0.0}; };
    std::sort(id.begin(), id.end(), [&](int a, int b) { return std::make_pair(key(a), a) < std::make_pair(key(b), b); });
    long long extra = 0;
    int first = -1, second = -1;
    for (std::size_t i = 1; i < id.size(); ++i) {
        if (key(id[i]) != key(id[i - 1])) continue;
        if (extra++ == 0) {
            first = id[i - 1];
            second = id[i];
        }
    }
    if (extra == 0) return "";
    return "voronoi::Mesh: particles " + std::to_string(first) + " and " + std::to_string(second) +
           " are on one position of the snapping grid (" + std::to_string(extra) + " coincident in all" +
           "): a doubled particle has no Voronoi cell; move or merge them";
}

// Why a start failed: coincident particles, cells the clipping could not certify (in one periodic image, see
// shell_voronoi::level_reach), or else not exact. `cells` are the clipping's per-cell results (status).
// Used by: Mesh::rebuild, when tet_start::build is not exact (the message goes into the thrown runtime_error).
template <class Cells, class Positions>
std::string not_exact(const Cells& cells, const Positions& positions) {
    const std::string pair = coincident(positions);
    if (!pair.empty()) return pair;
    const auto status = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, cells.status);
    long long count[shell_voronoi::status_count] = {};
    for (std::size_t i = 0; i < status.extent(0); ++i) ++count[status(i)];
    if (count[shell_voronoi::uncertified] > 0)
        return "voronoi::Mesh: " + std::to_string(count[shell_voronoi::uncertified]) +
               " cells reach too far to be certified in one periodic image: " + shell_voronoi::reach_rule(3) +
               "; too few particles across the box";
    const long long overflow = count[shell_voronoi::plane_overflow] + count[shell_voronoi::vertex_overflow];
    if (overflow > 0)
        return "voronoi::Mesh: " + std::to_string(overflow) + " cells need more than the clipping's " +
               std::to_string(shell_voronoi::huge_planes) + " planes or " + std::to_string(shell_voronoi::huge_vertices) +
               " vertices (too many particles around one cell)";
    return "voronoi::Mesh: the start is not exact (clipping statuses: " + std::to_string(count[0]) + " ok, " +
           std::to_string(count[shell_voronoi::face_overflow]) + " out of pool room, " +
           std::to_string(count[shell_voronoi::degenerate]) + " degenerate)";
}

// The box sides measured to give finite, correct geometry (#32). The double geometry multiplies up to four lengths:
// exact from 1e-76 to 3e77 with 907 points, from 1e-75 with 262144 (smaller cells), wrong past 1e78. Float face rows
// hold areas (exact 3e-17 to 1e20). Returns a copy of `box`, or throws
// std::invalid_argument naming the range.
// Used by: the Mesh<3> and Mesh<2> constructors.
template <int D>
exact_predicates::BoxN<D> usable(const exact_predicates::BoxN<D>& box, bool float_rows) {
    double low = 1e-75, high = 3e77;
    const char* why = "the double geometry";
    if (float_rows) {
        low = 1e-16, high = 1e20;
        why = "float face rows";
    }
    for (int a = 0; a < D; ++a)
        if (!(box.side[a] >= low && box.side[a] <= high)) {
            std::ostringstream text;
            text << "voronoi::Mesh: a box side of " << box.side[a] << " is outside [" << low << ", " << high
                 << "], where " << why << " would over- or underflow; rescale the units";
            throw std::invalid_argument(text.str());
        }
    return box;
}
}  // namespace detail

// What an update did: filled by update() and rebuild(), returned to the caller.
struct Report {
    bool rebuilt = false;          // built from scratch (first update, rebuild(), or the guard)
    tet_start::Stats start;        // of that build
    long long flips = 0;           // device flips
    int rounds = 0;                // device repair rounds
    int stuck = 0;                 // triangles the device repair could not repair
    bool overlapped = false;       // the repair's mesh did not fill the box once: rebuilt
    bool miscounted = false;       // the repair's faces were not cells + tetrahedra (Euler, #48): rebuilt
    long long host_flips = 0;      // flips and local rebuilds of the host fallback
    long long host_rebuilds = 0;
    int local_cells = 0;      // cells the local repair clipped exactly (tet_local), 0 if it did not run
    int local_tets = 0;       // tetrahedra it created
    int local_attempts = 0;   // its attempts (2: exact cells, 3: also widened)
    bool local_done = false;  // the local repair finished the mesh
    int faces = 0;
    bool resorted = false;  // cell ids changed: cell i is the particle the caller passed as Mesh::permutation()(i)
};

// Phase times of an update, in ms, for the benchmark: given to update(), the phases are fenced and timed.
// Used by: Mesh::lap, from update, rebuild, geometry, update_cells.
struct Timings {
    double repair = 0, fallback = 0, local = 0, geometry = 0, build = 0, cells = 0, resort = 0;
};

// What update() does when the device repair leaves triangles it cannot repair: clip the cells around them exactly on
// the device and stitch them in (local, tet_local), repair around them on the host (tet_flips), or rebuild from
// scratch; each falls back to a rebuild if it does not finish. cheapest: local up to n / local_share stuck entries,
// else rebuild. No clock decides: the same input takes the same path. The host stops after host_budget tetrahedra of
// local Delaunay builds (about a second on one core) and the mesh is rebuilt instead (#33).
enum class Fallback { cheapest, host, rebuild, local };
constexpr long long local_share = 64;
constexpr long long host_budget = 1LL << 20;
using Curve = mesh_order::Curve;

// Memory layout of Mesh<3> (#34). A re-sort renumbers cells along `curve`, then tetrahedra and faces; it is due every
// `every` updates (default 25), once device flips since the last reach `flips` per cell (flip counts vary run to run),
// or when over `far` of faces join cells 64+ ids apart (0: off). `at_build`: builds too. See Report::resorted.
struct Layout {
    Curve curve = Curve::hilbert;
    double flips = 0;
    int every = 25;
    double far = 0;
    bool at_build = false;
    bool owner_faces = false;  // faces numbered by owner (Mesh::owned_start), then by their slot
    bool owner_bit = false;    // cell_face entries of faces the cell does not own have bit 31 set (Mesh::list_face)
    // update() does not store face areas and centroids (R14, opt-in): computed where read (Mesh::face_geometry), stored
    // only when a caller asks for area(), face_centroid() or volume(). Off: update() stores them.
    bool faces_on_read = false;
    // Face centroids stored as float (12 B a face, face_centroid32()), not double; areas stay double, so cells close
    // as before; cell centroids are summed from the float rows. 3D, stored faces.
    bool float_centroids = false;
    // Scalar |A_f| (8 B/face, area_magnitude()) instead of 3-vector area (24 B/face); normal is (x_j - x_o)/|x_j - x_o|.
    bool scalar_areas = false;
    // Face centroids packed as FP16[2] tangent offsets around 0.5*d in Duff ONB (4 B/face, face_centroid_tan()). 3D.
    bool tangent_centroids = false;
    // The geometry (faces, cell sums, the volume check) and the clipping's per-thread kernel round every operation on
    // its own (tet_mesh::Rounded): a GPU gives the host's bits, at some cost in the step (TESTING.md, "Bits across
    // backends"). Off: written arithmetic, which nvcc fuses (the fastest). voronoi::Engine turns it on for hybrid.
    bool same_bits_as_host = false;
    bool resorts() const { return flips > 0 || every > 0 || far > 0; }
};

// The mesh in D dimensions: one interface, an engine per D (3D tetrahedra, 2D voronoi_mesh_2d.hpp, 1D sorted_mesh.hpp).
//
// Workflow of the 3D mesh (public methods in call order):
//   update(x)        every step. First call, changed count, or failure -> rebuild(x); else
//                    snap -> tet_repair::move_screened -> tet_repair::repair (device) -> tet_local::repair or
//                    tet_flips::finish (Fallback, if stuck) -> geometry() (tet_mesh); not filling the box once -> rebuild(x).
//   rebuild(x)       from scratch: snap -> index -> shell_voronoi clipping -> tet_start::build -> repair::prepare
//                    -> geometry(). Throws std::runtime_error if the start is not exact.
//   update_cells()   optional, after update/rebuild: per-cell face lists, volumes, centroids.
//   accessors        faces(), owner(), neighbour(), face_geometry(), area(), volume(), ... read the last update's
//                    result; area(), face_centroid() and (before update_cells) volume() store the faces on first use.
//   clip(x, cells)   independent of the above: snap -> index -> clipping of the listed cells only.
//
// FaceReal = float adds one float row per face (face_rows()) for a reduced-precision solver.
template <int D, class ExecSpace = Kokkos::DefaultExecutionSpace, class FaceReal = double>
class Mesh;

// Mesh<3>: the 3D Voronoi mesh (tets + shell clipping); the contract is described above.
// Used by: luna-cpp and the tests, through Mesh<3>; Mesh<2> is in voronoi_mesh_2d.hpp.
template <class ExecSpace, class FaceReal>
class Mesh<3, ExecSpace, FaceReal> {
public:
    static_assert(std::is_same_v<FaceReal, double> || std::is_same_v<FaceReal, float>, "FaceReal: double or float");
    static constexpr int dimensions = 3;
    static constexpr bool float_rows = std::is_same_v<FaceReal, float>;
    using Memory = typename ExecSpace::memory_space;
    template <class T>
    using View = Kokkos::View<T, Memory>;
    using Positions = tet_mesh::Points4<Memory>;
    using Rows = Kokkos::View<const double* [3], Kokkos::LayoutRight, Memory>;  // area, centroids
    using FaceRows = Kokkos::View<const float* [8], Kokkos::LayoutRight, Memory>;

    // A periodic box of sides box.side[a] (see exact_predicates::Box: sides are rounded to whole grid steps, side[]
    // holds them), or a cube.
    // Sides outside detail::usable are a std::invalid_argument.
    Mesh(const ExecSpace& exec, const ep::Box& box) : exec_(exec), box_(detail::usable(box, float_rows)) {
        detail::keep_cuda_mempool(exec_);
    }
    Mesh(const ExecSpace& exec, double box) : Mesh(exec, ep::Box(box)) {}
    const ExecSpace& execution_space() const { return exec_; }

    // New positions of all particles, x(i, a) in [0, side[a]) (any device view). Repairs the mesh, or builds it on the
    // first call or when the particle count changed; exact on return, or a std::runtime_error saying what is wrong.
    // After a refusal there is no mesh and the next update() builds from scratch; no particles is a std::invalid_argument
    // and leaves the object as it was.
    template <class X>
    Report update(const X& x, Timings* timings = nullptr) {
        if (!built() || static_cast<int>(x.extent(0)) != n_) return rebuild(x, timings);
        Report report;
        resorted_ = false;
        ++since_sort_;
        local_ = tet_local::Stats{};
        Kokkos::Timer timer;
        const bool snapped = snap(x, true);
        lend_repair_lists();
        tet_repair::move_screened(exec_, positions_, box_, tets_, state_, snapped);
        centres_clobbered_ = false;
        const tet_repair::Stats device = tet_repair::repair(exec_, tets_, state_, repair_rounds_);
        report.flips = device.flips23 + device.flips32;
        flips_since_sort_ += report.flips;
        report.rounds = static_cast<int>(device.rounds);
        report.stuck = device.stuck;
        lap(timer, timings, &Timings::repair);
        bool stuck = device.stuck > 0 || device.unfinished;
        const bool local = fallback_ == Fallback::local || (fallback_ == Fallback::cheapest &&
                                                            static_cast<long long>(device.stuck) * local_share <= n_);
        if (stuck && !device.unfinished && local) {
            Kokkos::Timer clock;
            index(positions_);
            exec_.fence();
            const double index_ms = clock.seconds() * 1e3;
            try {  // out of memory before it writes (its arrays are freed): the step rebuilds
                local_ =
                    tet_local::repair(exec_, shell_voronoi::make_grid(list_), tets_, state_, layout_.same_bits_as_host);
            } catch (const std::exception&) {
                local_ = tet_local::Stats{};
            }
            local_.index_ms = index_ms;
            const tet_local::Stats& patch = local_;
            list_ = neighbor_search::CellList<ExecSpace>{};  // as after a rebuild: memory only while used
            report.local_cells = patch.cells;
            report.local_tets = patch.created;
            report.local_done = patch.done;
            report.local_attempts = patch.attempts;
            report.flips += patch.flips;
            stuck = !patch.done;
            lap(timer, timings, &Timings::local);
        } else if (stuck && !device.unfinished && fallback_ == Fallback::host) {
            tet_flips::Stats host;
            try {
                host = tet_flips::finish(exec_, tets_, state_, host_budget);
            } catch (const std::exception&) {
                host.stuck = 1;
            }
            report.host_flips = host.flips23 + host.flips32;
            report.host_rebuilds = host.rebuilt;
            stuck = host.stuck > 0;
            lap(timer, timings, &Timings::fallback);
        }
        if (!stuck) {
            const bool exact_live = !report.local_done && report.host_rebuilds == 0 && report.host_flips == 0;
            if (exact_live) live_tets_ += static_cast<int>(device.flips23 - device.flips32);
            if ((layout_.flips > 0 && static_cast<double>(flips_since_sort_) >= layout_.flips * n_) ||
                (layout_.every > 0 && since_sort_ >= layout_.every) || (layout_.far > 0 && far_share_ > layout_.far)) {
                resort(timings);
                live_tets_ = state_.count;
            }
            report.resorted = resorted_;
            report.faces = geometry(timings, !exact_live && !resorted_);
            // A step of order the box leaves tetrahedra whose corners see each other through different images: every
            // local test passes and the mesh covers the torus many times.
            report.overlapped = !(Kokkos::abs(total_volume_ / box_.volume() - 1) < 1e-6);
            report.miscounted = !euler(report.faces);
            if (!report.overlapped && !report.miscounted) return report;
        }
        // A rebuild, also for what the host left: from x as given, so a re-sort of this update is undone.
        Report rebuilt = rebuild(x, timings);
        rebuilt.flips = report.flips;
        rebuilt.rounds = report.rounds;
        rebuilt.stuck = report.stuck;
        rebuilt.host_flips = report.host_flips;
        rebuilt.host_rebuilds = report.host_rebuilds;
        rebuilt.local_cells = report.local_cells;
        rebuilt.local_tets = report.local_tets;
        rebuilt.local_attempts = report.local_attempts;
        rebuilt.overlapped = report.overlapped;
        rebuilt.miscounted = report.miscounted;
        return rebuilt;
    }

    // The exact mesh of positions x from scratch: clipping with face rings, the exact start (tet_start), then geometry.
    // Used by: update (first call, changed count, stuck or overlapping repair); also callable directly.
    template <class X>
    Report rebuild(const X& x, Timings* timings = nullptr) {
        if (x.extent(0) == 0) throw std::invalid_argument("voronoi::Mesh: no particles");
        Kokkos::Timer timer;
        Report report;
        report.rebuilt = true;
        const int particles = static_cast<int>(x.extent(0));
        forget();
        resorted_ = false;
        n_ = particles;
        state_.point = ep::Points<Memory>(
            typename ep::Points<Memory>::View(
                Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string("tet_repair_point")), n_),
            box_.period);
        snap(x, true);
        {
            index(positions_);
            auto cells = shell_voronoi::Cells<Memory>::with_rings(n_, ring_entries_ > 0 ? ring_entries_ : 64LL * n_);
            const auto grid = shell_voronoi::make_grid(list_);
            shell_voronoi::construct_warp(exec_, grid, cells, layout_.same_bits_as_host);
            report.start = tet_start::build(exec_, grid, cells, tets_, state_.point);
            if (!report.start.exact && cells.needed() > cells.capacity()) {
                cells = shell_voronoi::Cells<Memory>::with_rings(n_, cells.needed() + cells.needed() / 16);
                shell_voronoi::construct_warp(exec_, grid, cells, layout_.same_bits_as_host);
                report.start = tet_start::build(exec_, grid, cells, tets_, state_.point);
            }
            ring_entries_ = cells.capacity();
            list_ = neighbor_search::CellList<ExecSpace>{};  // index() builds it again for the next clipping
            if (!report.start.exact) {
                const std::string why = detail::not_exact(cells, positions_);
                forget();
                throw std::runtime_error(why);
            }
        }
        detail::trim_cuda_mempool(exec_);
        // Capacities: 1/32 more tetrahedra and faces than the starting mesh (ring pools 1/4 more); repair grows them.
        const int tets = static_cast<int>(tets_.vertex.extent(0));
        const int faces = static_cast<int>(tets_.owner.extent(0)) + static_cast<int>(tets_.owner.extent(0)) / 32;
        const int entries = static_cast<int>(tets_.ring.extent(0));
        tets_.owner = tets_.neighbour = tets_.ring_start = tets_.ring_length = tets_.ring = {};
        state_ =
            tet_repair::prepare(exec_, positions_, box_, tets_, tets + tets / 32, n_ / 4 + 1024, state_.point, true);
        // Each ring pool holds 1.25 times the start's entries (1.5 until 2026-11-19): 83 B/cell less, 0.5 to 2.3 % slower
        // over 500 steps, as appended rings reach the end sooner and the compaction runs more often (tried.md, M3).
        rings_ = tet_mesh::make_face_rings<Memory>(tets + tets / 32, faces, entries + entries / 4);
        using Areas = typename tet_mesh::Geometry<Memory>::Areas;
        const int stored = stores_faces() ? faces : 0;
        const int tan_c = layout_.tangent_centroids ? stored : 0;
        const int halves = (!layout_.tangent_centroids && layout_.float_centroids) ? stored : 0;
        const int scalar_a = layout_.scalar_areas ? stored : 0;
        geometry_ = {Areas("face_area", stored - scalar_a),
                     Areas("face_centroid", stored - halves - tan_c),
                     View<double*>("cell_volume", n_),
                     tet_mesh::FaceRows<Memory>("face_rows", float_rows ? faces : 0),
                     typename tet_mesh::Geometry<Memory>::Centroids32("face_centroid32", halves),
                     View<double*>(),
                     View<double*>("face_area_mag", scalar_a),
                     View<std::uint32_t*>("face_centroid_tan", tan_c)};
        cells_ = {View<int*>("cell_face_start", n_ + 1),
                  View<int*>("cell_face", 0),
                  View<int*>("cell_face_cursor", n_),
                  geometry_.volume,
                  Areas("cell_centroid", n_),
                  {},
                  {}};
        lap(timer, timings, &Timings::build);
        if (layout_.at_build) resort(timings);
        report.resorted = resorted_;
        report.faces = geometry(timings);
        if (!euler(report.faces)) {
            const std::string why = "voronoi::Mesh: a build numbered " + std::to_string(report.faces) + " faces for " +
                                    std::to_string(live_tets_) + " tetrahedra of " + std::to_string(n_) +
                                    " cells; an edge has no face or two (#48)";
            forget();
            throw std::runtime_error(why);
        }
        detail::trim_cuda_mempool(exec_);
        return report;
    }

    // The memory layout (see Layout); the next update_cells() builds every list. Off by default.
    void set_layout(const Layout& layout) {
        layout_ = layout;
        updates_since_lists_ = 1;
        cells_current_ = false;
    }
    const Layout& layout() const { return layout_; }
    // Layout::same_bits_as_host alone, as Mesh<2> has it. Used by: voronoi::Engine.
    void set_same_bits_as_host(bool on) {
        Layout l = layout_;
        l.same_bits_as_host = on;
        set_layout(l);
    }

    // After an update that re-sorted (Report::resorted): cell i is the particle the caller passed as permutation()(i).
    // The caller renumbers its per-particle arrays, positions too, before the next update (permute does it).
    View<const int*> permutation() const { return permutation_; }
    // Row i of the managed view v (rank 1 or 2, one row per particle) becomes row permutation()(i); v is reallocated.
    template <class V>
    void permute(V& v) const {
        V out(Kokkos::view_alloc(Kokkos::WithoutInitializing, v.label()), v.layout());
        permute(v, out);
        v = out;
    }
    // The same into another view: out(i) = in(permutation()(i)), rows of rank 1 or 2.
    template <class In, class Out>
    void permute(const In& in, const Out& out) const {
        mesh_order::gather(exec_, permutation_, in, out);
        exec_.fence();
    }
    // The same in place, without allocating: staged in the spare ring pool (scratch(), grown only if smaller than v)
    // and copied back on `exec` (or `exec_` by default). Between updates, as scratch(); for callers that follow every
    // re-sort (luna-cpp's follow_resort). When `fence` is false, the caller pre-sizes `scratch(max_bytes)` once,
    // routes every permutation in the batch through one execution instance `exec`, and fences `exec` once at the end.
    template <class V>
    void permute_in_place(const ExecSpace& exec, const V& v, bool fence = true) {
        const auto room = scratch(v.span() * sizeof(typename V::non_const_value_type));
        permute_through(exec, permutation_, v, mesh_order::Arena<Memory>{room.data(), room.extent(0), 0});
        if (fence) exec.fence();
    }
    template <class V>
    void permute_in_place(const V& v, bool fence = true) {
        permute_in_place(exec_, v, fence);
    }

    // Local rebuild by clipping: the cells of the particles `cells` at positions x, independent of the persistent mesh.
    // Each face of a listed cell is returned once: by the lower id if both are listed, else by the listed one (Cells:
    // owned faces of each listed particle, neighbour ids, area vectors, centroids relative to it).
    // Used by: callers such as luna-cpp; not part of update().
    template <class X>
    const shell_voronoi::Cells<Memory>& clip(const X& x, const View<const int*>& cells) {
        if (x.extent(0) == 0) throw std::invalid_argument("voronoi::Mesh::clip: no particles");
        n_ = n_ > 0 ? n_ : static_cast<int>(x.extent(0));
        if (static_cast<int>(x.extent(0)) != n_) throw std::invalid_argument("voronoi::Mesh::clip: other particles");
        snap(x);
        index(positions_);
        const int count = static_cast<int>(cells.extent(0));
        View<int*> slots("clip_slots", count);
        View<char*> listed("clip_listed", n_);
        View<int*> slot_of(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string("clip_slot_of")), n_);
        const auto order = list_.order;
        Kokkos::parallel_for(
            "voronoi::slot_of", Kokkos::RangePolicy<ExecSpace>(exec_, 0, n_), KOKKOS_LAMBDA(int q) { slot_of(order(q)) = q; });
        Kokkos::parallel_for(
            "voronoi::listed", Kokkos::RangePolicy<ExecSpace>(exec_, 0, count), KOKKOS_LAMBDA(int i) {
                slots(i) = slot_of(cells(i));
                listed(cells(i)) = 1;
            });
        local_cells_ = shell_voronoi::Cells<Memory>(n_, false, 10, count);
        // Exact cells: nothing checks a rounded one here (#30).
        shell_voronoi::construct(exec_, shell_voronoi::make_grid(list_), local_cells_, {slots, listed}, true);
        return local_cells_;
    }

    // Scratch memory the caller may use between updates: the spare ring pool, grown to `bytes` (below any pinned tail).
    using Scratch = Kokkos::View<char*, Memory, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    Scratch scratch(std::size_t bytes) {
        geometry_.pyramid = {};  // it lived there (borrow_pyramid)
        rings_.kept_ints = 0;
        rings_.renumber_valid = false;
        tet_mesh::grow_spare(rings_, (bytes + sizeof(int) - 1) / sizeof(int));
        auto& spare = rings_.pool[1 - rings_.in_use];
        return Scratch(reinterpret_cast<char*>(spare.data()), bytes);
    }

    // Pins `bytes` at the very end of the spare ring pool across an update() and update_cells() (all repair/renumber/pyramid
    // scratch stays below the pinned tail, and grow_spare / compact_rings preserves it). Call unpin_tail() when done.
    Scratch pin_tail(std::size_t bytes, std::size_t headroom_bytes = 0) {
        geometry_.pyramid = {};
        rings_.kept_ints = 0;
        rings_.renumber_valid = false;
        const std::size_t tail_ints = ((bytes + 7) / 8) * 2;  // 8-byte aligned
        const std::size_t head_ints = (headroom_bytes + sizeof(int) - 1) / sizeof(int);
        rings_.tail_pinned_ints = 0;
        tet_mesh::grow_spare(rings_, head_ints + tail_ints);
        rings_.tail_pinned_ints = tail_ints;
        auto& spare = rings_.pool[1 - rings_.in_use];
        return Scratch(reinterpret_cast<char*>(spare.data() + (spare.extent(0) - tail_ints)), bytes);
    }
    Scratch pinned_tail() const {
        const auto& spare = rings_.pool[1 - rings_.in_use];
        return Scratch(
            reinterpret_cast<char*>(const_cast<int*>(spare.data() + (spare.extent(0) - rings_.tail_pinned_ints))),
            rings_.tail_pinned_ints * sizeof(int));
    }
    void unpin_tail() { rings_.tail_pinned_ints = 0; }
    std::size_t scratch_capacity_bytes() const { return rings_.pool[1 - rings_.in_use].extent(0) * sizeof(int); }

    // Raw bytes of tets_.centre (172 B/cell, dead between geometry() and the next update() when faces are stored):
    // borrowers may alias it for hydro fluxes or cell-list temporaries; ensure_centres() recomputes lazily if ever read.
    std::size_t centre_scratch_bytes() const {
        return faces_stored_ ? tets_.centre.span() * sizeof(double) : 0;
    }
    Scratch centre_scratch() {
        centres_clobbered_ = true;
        return Scratch(reinterpret_cast<char*>(tets_.centre.data()), tets_.centre.span() * sizeof(double));
    }

    // The per-cell face lists, and volumes and centroids summed over them in fixed order (bit-reproducible), for the
    // faces of the last update; does nothing if they are current. Incremental when few entries were touched.
    // Used by: callers after update(); runs tet_mesh::cells_incremental, cells.
    void update_cells(Timings* timings = nullptr) {
        if (cells_current_) return;
        if (!built()) throw std::logic_error("voronoi::Mesh::update_cells: no mesh (no update yet, or it was refused)");
        Kokkos::Timer timer;
        // Its temporaries live in tets_.centre (dead once faces_stored_ is true) or the spare ring pool below pyramid.
        const auto& spare = rings_.pool[1 - rings_.in_use];
        const std::size_t table = sizeof(int) * rings_.kept_ints;
        const char* const base = reinterpret_cast<const char*>(spare.data());
        const char* const top =
            geometry_.pyramid.data()
                ? reinterpret_cast<const char*>(geometry_.pyramid.data())
                : reinterpret_cast<const char*>(spare.data() + (spare.extent(0) - rings_.tail_pinned_ints));
        const std::size_t room = top - base;
        const std::size_t inc_bytes = tet_mesh::incremental_scratch_bytes(n_, rings_.renumbered, faces());
        const bool inc_in_centre = faces_stored_ && centre_scratch_bytes() >= inc_bytes;
        const bool incremental = lists_of_last_update_ && rings_.renumber_valid && state_.touched_entries >= 0 &&
                                 state_.touched_entries <= n_ / 2 &&
                                 (inc_in_centre ? table <= room : (table + inc_bytes <= room));
        const std::size_t all_bytes = tet_mesh::cells_scratch_bytes(faces());
        const bool all_in_centre = !incremental && faces_stored_ && centre_scratch_bytes() >= all_bytes;
        // The sums read the stored faces if there are, else compute each face from its ring (the same bits).
        auto lists = [&](const auto& geometry) {
            if (incremental) {
                char* const lists_ptr = inc_in_centre ? centre_scratch().data() : nullptr;
                tet_mesh::cells_incremental(
                    exec_, positions_, box_, owner(), neighbour(), tets_, state_.alive,
                    Kokkos::subview(state_.touched_list, std::make_pair(0, state_.touched_entries)), rings_, geometry,
                    cells_, reinterpret_cast<char*>(spare.data()), layout_.owner_bit, layout_.same_bits_as_host,
                    lists_ptr);
            } else {
                char* const tmp = all_in_centre ? centre_scratch().data()
                                                : (all_bytes <= room ? reinterpret_cast<char*>(spare.data())
                                                                     : scratch(all_bytes).data());
                tet_mesh::cells(exec_, positions_, box_, owner(), neighbour(), geometry, cells_, tmp, layout_.owner_bit,
                                layout_.same_bits_as_host);
            }
        };
        if (faces_stored_)
            lists(geometry_);
        else
            lists(face_geometry());
        updates_since_lists_ = 0;
        cells_current_ = true;
        lap(timer, timings, &Timings::cells);
    }

    bool cells_current() const { return cells_current_; }
    void set_fallback(Fallback f) { fallback_ = f; }
    // The most rounds of the device repair in one update; for tests.
    void set_repair_rounds(int rounds) { repair_rounds_ = rounds; }

    int particles() const { return n_; }
    // The box; box() is the side of a cubic one.
    const ep::Box& sides() const { return box_; }
    double box() const {
        if (!box_.cubic()) throw std::logic_error("voronoi::Mesh::box: the box is not a cube; use sides()");
        return box_.side[0];
    }
    // Faces f < faces(). owner() and neighbour() have exactly faces() rows;
    // area() and face_centroid() may hold more (spare capacity): loop to
    // faces(), never to their extent.
    int faces() const { return static_cast<int>(tets_.owner.extent(0)); }
    View<const int*> owner() const { return face_owner_; }
    View<const int*> neighbour() const { return face_neighbour_; }
    // Layout::owner_faces: cell i owns faces owned_start(i) .. owned_start(i + 1) - 1; empty otherwise.
    View<const int*> owned_start() const { return layout_.owner_faces ? owner_faces_.owned_start : View<const int*>(); }
    // One kernel over the faces: visit(f, owner, neighbour, area, centroid) once per face, the geometry in registers,
    // read from the stored rows or, with Layout::faces_on_read and none stored, computed once from the ring. Same bits.
    template <class Visit>
    void for_each_face(const Visit& visit, const std::string& label = "voronoi::for_each_face") const {
        const auto owner = face_owner_, neighbour = face_neighbour_;
        const auto area = geometry_.area, centroid = geometry_.centroid;
        const auto area_mag = geometry_.area_mag;
        const auto centroid32 = geometry_.centroid32;
        const auto centroid_tan = geometry_.centroid_tan;
        const auto pos = positions_;
        const ep::Box box = box_;
        const bool rows = faces_stored_ || !built(), half = centroid32.extent(0) > 0, tan_c = centroid_tan.extent(0) > 0,
                   scalar_a = area_mag.extent(0) > 0;
        const auto ring = face_geometry();
        Kokkos::parallel_for(
            label, Kokkos::RangePolicy<ExecSpace>(exec_, 0, faces()), KOKKOS_LAMBDA(int f) {
                tet_mesh::Vec3 a, c;
                if (!rows) {
                    ring.face(f, a, c);
                } else {
                    tet_mesh::Vec3 d{};
                    double dist = 0.0, inv = 0.0;
                    if (scalar_a || tan_c) {
                        const int o = owner(f), j = neighbour(f);
                        d = tet_mesh::snapped_difference<3>(
                            tet_mesh::row<3>(pos, j) - tet_mesh::row<3>(pos, o), box);
                        const double d2 = d.x * d.x + d.y * d.y + d.z * d.z;
                        if (d2 > 0.0) {
                            dist = Kokkos::sqrt(d2);
                            inv = 1.0 / dist;
                        }
                    }
                    if (scalar_a) {
                        const double sc = area_mag(f) * inv;
                        a = {d.x * sc, d.y * sc, d.z * sc};
                    } else {
                        a = {area(f, 0), area(f, 1), area(f, 2)};
                    }
                    if (tan_c)
                        c = dist > 0.0 ? tet_mesh::unpack_tangent_centroid(d, dist, {d.x * inv, d.y * inv, d.z * inv}, centroid_tan(f))
                                       : tet_mesh::Vec3{};
                    else if (half)
                        c = tet_mesh::Vec3{centroid32(f, 0), centroid32(f, 1), centroid32(f, 2)};
                    else
                        c = tet_mesh::Vec3{centroid(f, 0), centroid(f, 1), centroid(f, 2)};
                }
                visit(f, owner(f), neighbour(f), a, c);
            });
    }
    // Face f's area vector (owner to neighbour) and centroid (relative to the owner) in a kernel:
    // face_geometry().face(f, area, centroid), from its ring; the bits area() and face_centroid() hold. Valid until the
    // next update, like the views below.
    tet_mesh::FaceGeometry<Memory> face_geometry() const {
        ensure_centres();
        auto g = layout_.owner_faces
                     ? tet_mesh::face_geometry(positions_, box_, tets_,
                                               View<const int*>(Kokkos::subview(owner_faces_.slot[owner_faces_.current],
                                                                                std::make_pair(0, faces()))))
                     : tet_mesh::face_geometry(positions_, box_, tets_);
        g.rounded = layout_.same_bits_as_host;
        return g;
    }
    // Stored by update(), or with Layout::faces_on_read here on the first call after an update.
    Rows area() const {
        store_faces();
        return geometry_.area;
    }
    // Layout::scalar_areas: scalar |A_f| (8 B/face); area() is then empty and normal is (x_j - x_o)/|x_j - x_o|.
    View<const double*> area_magnitude() const {
        store_faces();
        return geometry_.area_mag;
    }
    Rows face_centroid() const {
        store_faces();
        return geometry_.centroid;
    }
    // Layout::float_centroids: the face centroids as float (relative to the owner); face_centroid() is then empty.
    Kokkos::View<const float* [3], Kokkos::LayoutRight, Memory> face_centroid32() const {
        store_faces();
        return geometry_.centroid32;
    }
    // Layout::tangent_centroids: face centroids packed as FP16[2] tangent offsets (4 B/face); centroid/centroid32 empty.
    View<const std::uint32_t*> face_centroid_tan() const {
        store_faces();
        return geometry_.centroid_tan;
    }
    // FaceReal = float: the float rows of the faces (tet_mesh::FaceRows); empty otherwise.
    FaceRows face_rows() const { return geometry_.rows; }
    // Cell volumes (see update_cells); after update_cells() also the
    // centroids (relative to the generator) and the faces of cell i,
    // cell_face(cell_face_start(i)) .. cell_face(cell_face_start(i + 1) - 1).
    View<const double*> volume() const {
        if (!cells_current_ && !volumes_stored_) store_faces(true);
        return geometry_.volume;
    }
    Rows centroid() const { return cells_.centroid; }
    View<const int*> cell_face_start() const { return cells_.start; }
    View<const int*> cell_face() const { return cells_.face; }
    // The face of list entry e, and whether the cell owns it (Layout::owner_bit; without it, compare owner()).
    static KOKKOS_INLINE_FUNCTION int list_face(int e) { return tet_mesh::list_face(e); }
    static KOKKOS_INLINE_FUNCTION bool list_owned(int e) { return e >= 0; }
    // The snapped positions the geometry is computed from (padded to 32 bytes).
    tet_mesh::Points4<Memory> positions() const { return positions_; }

    // Internals, for tests and the benchmark.
    const tet_mesh::Mesh<Memory>& tetrahedra() const {
        ensure_centres();
        return tets_;
    }
    const tet_repair::State<Memory>& repair_state() const { return state_; }
    const tet_local::Stats& local_stats() const { return local_; }  // the last local repair's
#if defined(VORONOI_MEASURE)
    const tet_mesh::FaceRings<Memory>& face_rings() const { return rings_; }  // measurement build only
#endif

private:
    bool built() const { return state_.alive.extent(0) > 0; }
    bool stores_faces() const { return !layout_.faces_on_read || float_rows; }

    // The repair's dirty list and votes in the spare ring pool, which is free from here to this update's face rings;
    // the votes start cleared, as lock_votes leaves them.
    // Used by: update, before move_screened.
    void lend_repair_lists() {
        const std::size_t slots = state_.alive.extent(0);
        const std::size_t dirty_bytes = (slots + 3) / 4 * 4;
        const std::size_t dirty_ints = dirty_bytes / sizeof(int);
        const std::size_t wcap = static_cast<std::size_t>(n_) / 4 + 1024;
        const std::size_t plan_ints = (sizeof(tet_repair::detail::Packed) / sizeof(int)) * wcap;
        // listed (slots) + lock (slots) + dirty (dirty_ints) + work (2*wcap) + freed (wcap) + stuck (2*wcap) + plans (9*wcap)
        const std::size_t total_ints = 2 * slots + dirty_ints + 5 * wcap + plan_ints + 8;
        geometry_.pyramid = {};
        tet_mesh::grow_spare(rings_, total_ints);
        auto& spare = rings_.pool[1 - rings_.in_use];
        int* base = spare.data();
        state_.listed = View<int*>(base, slots);
        base += slots;
        state_.lock = View<unsigned*>(reinterpret_cast<unsigned*>(base), slots);
        base += slots;
        state_.dirty = View<char*>(reinterpret_cast<char*>(base), dirty_bytes);
        base += dirty_ints;
        state_.work = Kokkos::View<int* [2], Memory>(base, wcap);
        base += 2 * wcap;
        state_.freed = View<int*>(base, wcap);
        base += wcap;
        state_.stuck = Kokkos::View<int* [2], Memory>(base, wcap);
        base += 2 * wcap;
        state_.plans = Kokkos::View<tet_repair::detail::Packed*, Memory>(
            reinterpret_cast<tet_repair::detail::Packed*>(base), wcap);
        Kokkos::deep_copy(exec_, state_.lock, 0u);
        Kokkos::deep_copy(exec_, state_.dirty, static_cast<char>(0));
        state_.lock_base = state_.round;
    }

    // Recomputes tets_.centre if a caller borrowed it via centre_scratch() and then reads face_geometry() or tetrahedra().
    void ensure_centres() const {
        if (!centres_clobbered_ || !built()) return;
        tet_mesh::circumcentres(exec_, positions_, box_, tets_, state_.count);
        centres_clobbered_ = false;
    }

    // |A.d| per face (Geometry::pyramid) in the tail of the spare ring pool (just below any pinned tail), above the room
    // update_cells() needs there: written by the faces kernel, read by the cell sums, gone with the next scratch().
    void borrow_pyramid(int count) {
        const std::size_t need_bytes = std::max(tet_mesh::incremental_scratch_bytes(n_, rings_.renumbered, count),
                                                tet_mesh::cells_scratch_bytes(count));
        const bool lists_in_centre = stores_faces() && tets_.centre.span() * sizeof(double) >= need_bytes;
        const std::size_t lists = lists_in_centre ? 0 : (need_bytes / sizeof(int) + 1);
        const std::size_t doubles = 2 * static_cast<std::size_t>(count);
        tet_mesh::grow_spare(rings_, rings_.kept_ints + lists + doubles + 2);
        const auto& spare = rings_.pool[1 - rings_.in_use];
        const std::size_t usable_end = spare.extent(0) - rings_.tail_pinned_ints;
        const std::size_t at = (usable_end - doubles) / 2 * 2;  // an even int: 8-byte aligned
        geometry_.pyramid = View<double*>(reinterpret_cast<double*>(spare.data() + at), count);
    }

    // The face areas and centroids of the last update (tet_mesh::faces); writes per-cell volumes only when requested
    // (`need_volume`), otherwise accumulates scalar total volume into `total_vol` without 260M per-cell atomics.
    void store_faces(bool need_volume = false, double* total_vol = nullptr) const {
        if (!built()) return;
        if (faces_stored_ && (!need_volume || volumes_stored_ || cells_current_)) return;
        const int count = faces();
        const int cap = static_cast<int>(layout_.scalar_areas ? geometry_.area_mag.extent(0) : geometry_.area.extent(0));
        if (count > cap) {
            if (layout_.scalar_areas)
                Kokkos::realloc(Kokkos::WithoutInitializing, geometry_.area_mag, count + count / 32);
            else
                Kokkos::realloc(Kokkos::WithoutInitializing, geometry_.area, count + count / 32);
            if (layout_.tangent_centroids)
                Kokkos::realloc(Kokkos::WithoutInitializing, geometry_.centroid_tan, count + count / 32);
            else if (layout_.float_centroids)
                Kokkos::realloc(Kokkos::WithoutInitializing, geometry_.centroid32, count + count / 32);
            else
                Kokkos::realloc(Kokkos::WithoutInitializing, geometry_.centroid, count + count / 32);
            if (float_rows) Kokkos::realloc(Kokkos::WithoutInitializing, geometry_.rows, count + count / 32);
        }
        auto out = geometry_;
        const bool write_vol = need_volume && !cells_current_;
        if (!write_vol) out.volume = {};
        const auto slot = face_geometry().slot;
        if (!write_vol && total_vol != nullptr) {
            constexpr int n_buf = tet_mesh::total_vol_stripes * tet_mesh::total_vol_stride;
            if (total_vol_dev_.extent(0) < static_cast<std::size_t>(n_buf))
                total_vol_dev_ = Kokkos::View<double*, Memory>(Kokkos::view_alloc(exec_, "voronoi_total_vol"), n_buf);
            tet_mesh::faces(exec_, positions_, box_, tets_, out, slot, layout_.same_bits_as_host, total_vol_dev_);
            auto h = Kokkos::create_mirror_view(Kokkos::HostSpace{}, total_vol_dev_);
            Kokkos::deep_copy(exec_, h, total_vol_dev_);
            exec_.fence();
            double sum = 0;
            for (int s = 0; s < tet_mesh::total_vol_stripes; ++s) sum += h(s * tet_mesh::total_vol_stride);
            *total_vol = sum;
        } else {
            tet_mesh::faces(exec_, positions_, box_, tets_, out, slot, layout_.same_bits_as_host);
        }
        faces_stored_ = true;
        if (write_vol) volumes_stored_ = true;
    }
    // On the torus V - E + F - T = 0 and F = 2T: a mesh has cells + tetrahedra edges, each one face.
    // Used by: update, rebuild, after geometry.
    bool euler(int faces) const { return static_cast<long long>(faces) == static_cast<long long>(n_) + live_tets_; }

    // No mesh any more: the next update() builds from scratch.
    // Used by: rebuild (start and on refusal).
    void forget() {
        exec_.fence();
        tets_ = tet_mesh::Mesh<Memory>{};
        state_ = tet_repair::State<Memory>{};
        rings_ = tet_mesh::FaceRings<Memory>{};
        geometry_ = tet_mesh::Geometry<Memory>{};
        cells_ = tet_mesh::CellFaces<Memory>{};
        owner_faces_ = tet_mesh::OwnerFaces<Memory>{};
        face_owner_ = face_neighbour_ = {};
        since_sort_ = 0;
        flips_since_sort_ = 0;
        far_share_ = 0;
        n_ = 0;
        cells_current_ = false;
        faces_stored_ = false;
        volumes_stored_ = false;
        centres_clobbered_ = false;
        updates_since_lists_ = 1;
        lists_of_last_update_ = false;
    }

    // With timings: fence, add the time since `timer` started to the phase `field`, restart the timer.
    // Used by: update, rebuild, update_cells, geometry.
    void lap(Kokkos::Timer& timer, Timings* timings, double Timings::*field) const {
        if (!timings) return;
        exec_.fence();
        timings->*field += timer.seconds() * 1e3;
        timer.reset();
    }

    // Stage 1: positions_ = x quantised to the grid (reallocated if the count changed); with `points` also the repair's
    // grid steps state_.point in the same pass, if it holds the n_ particles. Returns whether it wrote them.
    // Used by: update (points), rebuild, clip.
    template <class X>
    bool snap(const X& x, bool points = false) {
        if (static_cast<int>(positions_.extent(0)) != n_)
            positions_ = tet_mesh::Points4<Memory>(  // every word, padding too, is written below
                Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string("positions")), n_);
        const bool both = points && static_cast<int>(state_.point.extent(0)) == n_;
        detail::snap_positions(exec_, x, box_, positions_, both ? state_.point : ep::Points<Memory>());
        return both;
    }

    // Stage 2: the cell list (spatial grid) of positions p, for the neighbour search of the clipping.
    // Used by: rebuild, clip, update (local repair).
    template <class P>
    void index(const P& p) {
        if (list_.n != n_) neighbor_search::configure(list_, n_, box_, box_.cubic() ? box_.side[0] * std::cbrt(1.0 / n_)
                                                                                   : std::cbrt(box_.volume() / n_));
        neighbor_search::build(exec_, list_, p);
    }

    // Stage 5: circumcentres of the created tetrahedra, face rings, face areas/centroids and cell volumes (tet_mesh).
    // Returns the face count. `created` = entries touched by the repair, or empty for all (first build).
    // Used by: update, rebuild.
    int geometry(Timings* timings, bool recount_live = true) {
        Kokkos::Timer timer;
        geometry_.pyramid = {};
        if (state_.listed_borrowed) {
            state_.listed = {};
            state_.lock = {};
            state_.dirty = {};
            state_.work = {};
            state_.freed = {};
            state_.stuck = {};
            state_.plans = {};
        }
        lists_of_last_update_ = updates_since_lists_ == 0;
        ++updates_since_lists_;
        const Kokkos::View<const int*, Memory> created =
            state_.touched_entries < 0 ? Kokkos::View<const int*, Memory>()
                                       : Kokkos::subview(state_.touched_list, std::make_pair(0, state_.touched_entries));
        if (rings_.faces < 0)
            tet_mesh::circumcentres(exec_, positions_, box_, tets_, state_.count);
        else
            tet_mesh::circumcentres(exec_, positions_, box_, tets_, state_.count, created);
        centres_clobbered_ = false;
        const int faces = tet_mesh::update_face_rings(exec_, tets_, state_.count, state_.touched, created, rings_,
                                                      View<const char*>(state_.alive));
        face_owner_ = tets_.owner;
        face_neighbour_ = tets_.neighbour;
        if (layout_.owner_faces) {
            tet_mesh::number_by_owner(exec_, rings_, faces, n_, owner_faces_, cells_.cursor);
            const auto used = std::make_pair(0, faces);
            face_owner_ = Kokkos::subview(owner_faces_.owner, used);
            face_neighbour_ = Kokkos::subview(owner_faces_.neighbour, used);
        } else {
            owner_faces_ = tet_mesh::OwnerFaces<Memory>{};
        }
        cells_current_ = false;
        faces_stored_ = false;
        volumes_stored_ = false;
        centres_clobbered_ = false;
        // The checks need the cell volumes only if a circumradius reaches a quarter of the box (or faces are stored).
        bool small = false;
        if (!stores_faces())
            total_volume_ = tet_mesh::tet_volumes(exec_, positions_, box_, tets_, View<const char*>(state_.alive),
                                                  state_.count, live_tets_, small, layout_.same_bits_as_host);
        if (!small) {
            borrow_pyramid(faces);
            double vol = 0;
            store_faces(false, &vol);
            total_volume_ = vol;
            if (recount_live) live_tets_ = detail::count_live(exec_, state_.alive, state_.count);
        }
        if (layout_.far > 0 && since_sort_ % 16 == 0)
            far_share_ = mesh_order::far_share(exec_, face_owner_, face_neighbour_);
        Kokkos::deep_copy(exec_, state_.touched, 0);
        lap(timer, timings, &Timings::geometry);
        return faces;
    }

    // Renumbers the cells along layout_.curve and sorts the tetrahedra after them (mesh_order); positions follow, and
    // permutation_ maps the new ids to the caller's. The next geometry walks every face; update_cells builds every list.
    // Used by: update (when due), rebuild.
    void resort(Timings* timings) {
        Kokkos::Timer timer;
        // The rings are walked again after a re-sort (faces = -1), so both ring pools are free while it runs: their room
        // holds the keys, the sorts' buffers, the rank and every staged array. Nothing is allocated when they hold it.
        using Arena = mesh_order::Arena<Memory>;
        auto room = [&](int p) {
            auto& pool = rings_.pool[p];
            const std::size_t cap = pool.extent(0) - (p != rings_.in_use ? rings_.tail_pinned_ints : 0);
            return Arena{reinterpret_cast<char*>(pool.data()), cap * sizeof(int), 0};
        };
        Arena first = room(rings_.in_use), second = room(1 - rings_.in_use);
        if (static_cast<int>(permutation_.extent(0)) != n_)
            permutation_ = View<int*>(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string("cell_order")), n_);
        const View<int*> order =
            permutation_;  // one re-sort per update: a rebuild after it starts again from the caller's order
        View<int*> rank = first.template take<int>(n_);
        if (!rank.data())
            rank = View<int*>(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string("cell_rank")), n_);
        {
            Arena keys = first;  // the cell keys and their sort, then free for the tetrahedra's
            if (layout_.curve == Curve::rcm)
                mesh_order::rcm(exec_, tets_, state_.alive, state_.count, n_, order);
            else
                mesh_order::cell_order(exec_, state_.point, n_, layout_.curve, order, &keys);
            mesh_order::invert(exec_, View<const int*>(order), rank);
            exec_.fence();
        }
        // Positions and quantised points gathered into the second room, then copied back.
        permute_through(order, positions_, second);
        permute_through(order, state_.point.view, second);
        mesh_order::order_tetrahedra(exec_, View<const int*>(rank), tets_, state_, &first, &second);
        rings_.faces = -1;
        rings_.used = rings_.tets = rings_.dirty_count = 0;
        rings_.renumber_valid = false;
        owner_faces_.faces = -1;
        exec_.fence();
        resorted_ = true;
        since_sort_ = 0;
        flips_since_sort_ = 0;
        far_share_ = 0;
        lap(timer, timings, &Timings::resort);
    }

    // v(i) := v(order(i)) row by row on `exec`, staged in `room` when it has space (else in a temporary) and copied back.
    template <class Order, class V>
    void permute_through(const ExecSpace& exec, const Order& order, const V& v, mesh_order::Arena<Memory> room) const {
        using Value = typename V::non_const_value_type;
        using Staged = typename V::non_const_type;
        auto flat = room.template take<Value>(v.span());
        Staged staged;
        if (flat.data()) {
            staged = Staged(flat.data(), v.layout());  // unmanaged: wraps the room
        } else {
            staged = Staged(Kokkos::view_alloc(Kokkos::WithoutInitializing, v.label()), v.layout());
        }
        mesh_order::gather(exec, order, v, staged);
        Kokkos::deep_copy(exec, v, staged);
    }
    template <class Order, class V>
    void permute_through(const Order& order, const V& v, mesh_order::Arena<Memory> room) const {
        permute_through(exec_, order, v, room);
    }

    ExecSpace exec_;
    ep::Box box_;
    int n_ = 0;
    long long ring_entries_ = 0;  // ring pool size of the last start
    Fallback fallback_ = Fallback::cheapest;
    int repair_rounds_ = 1000;
    double total_volume_ = 0;  // of the cells, from the last geometry()
    int live_tets_ = 0;        // tetrahedra, from the last geometry()
    bool cells_current_ = false;
    int updates_since_lists_ = 1;       // updates since the last update_cells()
    bool lists_of_last_update_ = false;  // the cell lists have the numbers of the update before the last
    tet_mesh::Points4<Memory> positions_;
    neighbor_search::CellList<ExecSpace> list_;
    tet_mesh::Mesh<Memory> tets_;
    tet_repair::State<Memory> state_;
    tet_mesh::FaceRings<Memory> rings_;
    mutable tet_mesh::Geometry<Memory> geometry_;  // the stored faces; volume shared with cells_
    mutable bool faces_stored_ = false;            // geometry_'s faces are the last update's
    mutable bool volumes_stored_ = false;          // geometry_.volume holds per-cell volumes from faces()
    mutable bool centres_clobbered_ = false;       // tets_.centre was aliased via centre_scratch()
    mutable Kokkos::View<double*, Memory> total_vol_dev_;
    tet_mesh::CellFaces<Memory> cells_;
    tet_mesh::OwnerFaces<Memory> owner_faces_;
    View<const int*> face_owner_, face_neighbour_;  // by face number: tets_'s, or owner_faces_'s
    Layout layout_;
    View<int*> permutation_;  // of the last re-sort
    bool resorted_ = false;   // by the update running
    int since_sort_ = 0;      // updates since the last build or re-sort
    long long flips_since_sort_ = 0;  // device flips since then
    double far_share_ = 0;            // far_faces() at the last check
    shell_voronoi::Cells<Memory> local_cells_;
    tet_local::Stats local_;
};

}  // namespace voronoi
#include "sorted_mesh.hpp"  // Mesh<1>
#include "voronoi_mesh_2d.hpp"  // Mesh<2>
