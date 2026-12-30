#pragma once

#include "exact_predicates.hpp"
#include "neighbor_search.hpp"
#include "shell_cell.hpp"
#include "shell_grid.hpp"
#include "shell_limits.hpp"

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cmath>
#include <atomic>
#include <cstdint>
#ifdef __linux__
#include <sched.h>
#endif
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

// Clipping, the thread-per-cell kernel (3D): feeds the start (tet_start::build) on rebuilds and Mesh::clip, and runs on
// host for overflow cells. Each cell is walked on a grid, clipped nearest-first, and its volume, centroid and owned
// faces (or face rings) are stored. Callers: voronoi_mesh.hpp via shell_voronoi_warp.hpp, tet_start.hpp.
namespace shell_voronoi {

// Per-cell results indexed by particle (CellList::order), as are the neighbours and rings. Cell t's owned
// faces are face_start(t) + [0, owned_count(t)), each with neighbour, area vector (out of t) and centroid
// (relative to t's generator); a ring build records rings in a second pool and no face geometry. A cell whose
// pool chunk is full is face_overflow, and the construct functions build again with a pool of needed() entries.
// Used by: construct*, tet_start::build (rings), Mesh::clip (faces).
template <class MemorySpace>
struct Cells {
    Kokkos::View<int*, MemorySpace> status;
    Kokkos::View<int*, MemorySpace> face_count;   // all faces of the cell
    Kokkos::View<int*, MemorySpace> owned_count;  // faces stored (or ring faces)
    Kokkos::View<double*, MemorySpace> volume;
    Kokkos::View<double* [3], MemorySpace> centroid;
    // Owned faces; size 0 in a build with face rings.
    Kokkos::View<int*, MemorySpace> face_start;
    Kokkos::View<int*, MemorySpace> neighbour;
    Kokkos::View<double* [3], MemorySpace> area, face_centroid;
    Kokkos::View<unsigned*, MemorySpace> face_used;  // per chunk
    // Face rings, size 0 = off.
    Kokkos::View<int*, MemorySpace> rings;
    Kokkos::View<long long*, MemorySpace> ring_start;
    Kokkos::View<unsigned*, MemorySpace> ring_used;  // per chunk
    // Optional diagnostics, size 0 = off: |sum of area vectors| / sum of |area|, and work per cell (batches of grid
    // cells walked, candidates clipped, cuts).
    Kokkos::View<double*, MemorySpace> closure;
    Kokkos::View<int* [3], MemorySpace> work;
    // Rounded cells whose surface did not close (status unclosed), built again exactly by the last build (#64).
    Kokkos::View<long long, Kokkos::HostSpace> unclosed_cells{"cell_unclosed_cells"};
#if defined(VORONOI_MEASURE)
    // Measurement build only: per-cell counters of the warp kernel (measure::*), and the candidates of every
    // sample_every-th slot in clipping order, at most sample_cap each (the internal note measure_2026-11-10).
    Kokkos::View<long long**, MemorySpace> measure;
    Kokkos::View<double* [3], MemorySpace> sample;
    Kokkos::View<int*, MemorySpace> sample_count;
    int sample_every = 0, sample_cap = 0;
    bool balls = false;  // also count particles and grid cells outside every vertex ball (plume P1)
#endif

    Cells() = default;

    // Cells of n particles with owned faces, room for faces_per_cell per built cell on average (about 8 are needed) and
    // a part-used block per warp; built: cells to build (all by default, fewer for a local rebuild).
    Cells(int n, bool with_diagnostics, int faces_per_cell = 10, int built = -1) : Cells(n) {
        if (built < 0) built = n;
        face_start = Kokkos::View<int*, MemorySpace>("cell_face_start", n);  // zeroed: copied whole (#47)
        face_used = Kokkos::View<unsigned*, MemorySpace>("cell_face_used", 1);
        reallocate(static_cast<long long>(faces_per_cell) * built +
                   static_cast<long long>(face_block) * Kokkos::min(built, 8192));
        closure = Kokkos::View<double*, MemorySpace>("cell_closure", with_diagnostics ? n : 0);
        work = Kokkos::View<int* [3], MemorySpace>("cell_work", with_diagnostics ? n : 0);
    }

    // Cells that record face rings, room for `entries` (about 60 per cell).
    static Cells with_rings(int n, long long entries) {
        Cells c(n);
        c.ring_start = Kokkos::View<long long*, MemorySpace>("cell_ring_start", n);  // zeroed: copied whole (#47)
        c.ring_used = Kokkos::View<unsigned*, MemorySpace>("cell_ring_used", chunks(n));
        c.reallocate(entries);
        return c;
    }

    // Cells that keep status, volumes and centroids only: no face counts, faces or rings.
    static Cells volumes_only(int n) { return Cells(n, Counts{false}); }

    bool with_rings() const { return ring_used.extent(0) > 0; }
    // Neither faces nor rings are recorded (volumes_only, or a default Cells).
    KOKKOS_INLINE_FUNCTION bool without_faces() const { return face_used.extent(0) == 0 && ring_used.extent(0) == 0; }

    // Entries of the pool in use (faces or ring entries) the last build
    // needed: every chunk as large as the fullest.
    long long needed() const {
        const auto used =
            Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, with_rings() ? ring_used : face_used);
        unsigned most = 0;
        for (std::size_t c = 0; c < used.extent(0); ++c) most = Kokkos::max(most, used(c));
        return static_cast<long long>(most) * static_cast<long long>(used.extent(0));
    }
    long long capacity() const { return static_cast<long long>(with_rings() ? rings.extent(0) : neighbour.extent(0)); }

    // A pool of `entries`; the contents are dropped.
    void reallocate(long long entries) {
        if (with_rings()) {
            rings = {};
            rings = Kokkos::View<int*, MemorySpace>(uninitialized("cell_rings"), entries);
            return;
        }
        neighbour = {};
        area = face_centroid = {};
        neighbour = Kokkos::View<int*, MemorySpace>(uninitialized("face_neighbour"), entries);
        area = Kokkos::View<double* [3], MemorySpace>(uninitialized("face_area"), entries);
        face_centroid = Kokkos::View<double* [3], MemorySpace>(uninitialized("face_centroid"), entries);
    }

private:
    static int chunks(int n) { return Kokkos::max(1, n / 1024); }
    static auto uninitialized(const char* label) {
        return Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string(label));
    }
    struct Counts {
        bool kept;
    };
    explicit Cells(int n, Counts counts = {true})
        : status("cell_status", n),
          face_count("cell_face_count", counts.kept ? n : 0),
          owned_count("cell_owned_count", counts.kept ? n : 0),
          volume("cell_volume", n),
          centroid("cell_centroid", n) {}
};

// The cells a build constructs: every cell, or the slots `slots` only.
// With `listed` (flags by particle), a listed cell also stores the faces it
// shares with unlisted particles, so a local rebuild returns each face of
// the listed cells once.
// Used by: construct_pass, Mesh::clip.
template <class MemorySpace>
struct Selection {
    Kokkos::View<const int*, MemorySpace> slots;
    Kokkos::View<const char*, MemorySpace> listed;
    KOKKOS_INLINE_FUNCTION bool all() const { return slots.data() == nullptr; }
    KOKKOS_INLINE_FUNCTION int count(int n) const { return all() ? n : static_cast<int>(slots.extent(0)); }
    KOKKOS_INLINE_FUNCTION int slot(int i) const { return all() ? i : slots(i); }
    // Whether cell `id` stores its face with particle `other` (the owner rule).
    KOKKOS_INLINE_FUNCTION bool owns(int id, int other) const {
        return other > id || (listed.data() != nullptr && !listed(other));
    }
};

// The pool chunk of cell t: a multiplicative hash, as slot order is spatial
// and t % chunks can pick, say, only the cells at one box face.
KOKKOS_INLINE_FUNCTION unsigned pool_chunk(int t, unsigned chunks) {
    return static_cast<unsigned>((static_cast<unsigned long long>(static_cast<unsigned>(t) * 2654435761u) * chunks) >>
                                 32);
}

// Claim `need` entries of a pool of `capacity` for cell t: sets start,
// returns false if its chunk is full.
// Used by: claim_rings, claim_faces, the warp kernel, polygon_clip::construct_pass.
template <class Used, class Index>
KOKKOS_INLINE_FUNCTION bool claim(const Used& used, long long capacity, int t, int need, Index& start) {
    const unsigned chunks = static_cast<unsigned>(used.extent(0));
    const long long chunk = capacity / chunks;
    const unsigned c = pool_chunk(t, chunks);
    const unsigned at = Kokkos::atomic_fetch_add(&used(c), static_cast<unsigned>(need));
    start = static_cast<Index>(c * chunk + at);
    return static_cast<long long>(at) + need <= chunk;
}

// Claims need ring entries of cell t from the shared ring pool; false if its chunk is full.
// Used by: construct_pass, the warp kernel (shell_voronoi_warp.hpp).
template <class MemorySpace>
KOKKOS_INLINE_FUNCTION bool claim_rings(const Cells<MemorySpace>& out, int t, int need) {
    return claim(out.ring_used, static_cast<long long>(out.rings.extent(0)), t, need, out.ring_start(t));
}
// Claims need face entries of cell t from the shared face pool; false if its chunk is full.
// Used by: construct_pass.
template <class MemorySpace>
KOKKOS_INLINE_FUNCTION bool claim_faces(const Cells<MemorySpace>& out, int t, int need) {
    return claim(out.face_used, static_cast<long long>(out.neighbour.extent(0)), t, need, out.face_start(t));
}
namespace detail {

namespace ep = exact_predicates;

// The id of the particle of the plane after `plane` at vertex v, as unsigned (a box plane's last).
// Used by: construct_pass (the vertex a canonical ring starts at).
template <class C>
KOKKOS_INLINE_FUNCTION unsigned next_id(const C& cell, int v, int plane) {
    const int at = cell.corner[v][0] == plane ? 0 : cell.corner[v][1] == plane ? 1 : 2;
    return static_cast<unsigned>(cell.id[cell.corner[v][(at + 2) % 3]]);
}

// Sorts the `count` plane indices at `planes` by increasing particle id (as unsigned): a heap sort, as a huge cell has
// thousands of planes. Used by: construct_pass (canonical face order of rings).
template <class C>
KOKKOS_INLINE_FUNCTION void sort_by_id(const C& cell, std::int16_t* planes, int count) {
    auto key = [&](int i) { return static_cast<unsigned>(cell.id[planes[i]]); };
    auto sift = [&](int root, int end) {
        while (2 * root + 1 < end) {
            int child = 2 * root + 1;
            if (child + 1 < end && key(child + 1) > key(child)) ++child;
            if (key(root) >= key(child)) return;
            Kokkos::kokkos_swap(planes[root], planes[child]);
            root = child;
        }
    };
    for (int root = count / 2 - 1; root >= 0; --root) sift(root, count);
    for (int end = count - 1; end > 0; --end) {
        Kokkos::kokkos_swap(planes[0], planes[end]);
        sift(0, end);
    }
}

// A particle that may cut the cell, sorted by distance.
// Used by: construct_pass.
struct Candidate {
    double distance2;  // sort key and reach
    int slot;
    std::int8_t image[3];  // periodic image of the slot, in box lengths
};

// Which of the selected cells a pass builds: all, those not ok, those that overflowed the usual capacities, those not
// ok that did not overflow (uncertain), or those a walk left past the clip budget (deferred, #60).
// Used by: construct_cells, construct_huge, finish_failed.
enum class Pass { all, failed, overflowed, uncertain, deferred };

// A thread's cell: on its stack, the host's huge ones (over a megabyte) on
// the heap, as an OpenMP thread may have little more than that.
// Used by: construct_pass (the per-thread `holder`).
template <class Cell, bool on_heap = (sizeof(Cell) > (1 << 20))>
struct Held {
    Cell cell;
};
// Heap specialization: allocates the cell on the host in the constructor and frees it in the destructor.
// Used by: Held<Cell> in construct_pass.
template <class Cell>
struct Held<Cell, true> {
    Cell* held;
    Cell& cell;
    KOKKOS_FUNCTION static Cell* make() {
        Cell* made = nullptr;
        KOKKOS_IF_ON_HOST((made = new Cell;))
        return made;
    }
    KOKKOS_FUNCTION Held() : held(make()), cell(*held) {}
    KOKKOS_FUNCTION ~Held() { KOKKOS_IF_ON_HOST((delete held;)) }
    Held(const Held&) = delete;
    Held& operator=(const Held&) = delete;
};

// Cells per thread: dynamic chunks of 16 on host backends (cell costs vary; 7 to 17 % faster on 72 cores than
// static), the default policy elsewhere. Used by: construct_pass.
template <class ExecSpace>
auto cell_policy(const ExecSpace& exec, int count) {
    if constexpr (Kokkos::SpaceAccessibility<Kokkos::HostSpace, typename ExecSpace::memory_space>::accessible)
        return Kokkos::RangePolicy<ExecSpace, Kokkos::Schedule<Kokkos::Dynamic>>(exec, 0, count, Kokkos::ChunkSize(16));
    else
        return Kokkos::RangePolicy<ExecSpace>(exec, 0, count);
}

// Whether a cell with prior status `before` should be built in `pass`. Used by: construct_pass.
KOKKOS_INLINE_FUNCTION bool pass_wants(Pass pass, int before) {
    const bool overflow = before == vertex_overflow || before == plane_overflow;
    if ((pass == Pass::failed && (before == ok || before == face_overflow || before == deferred)) ||
        (pass == Pass::overflowed && !overflow) ||
        (pass == Pass::uncertain &&
         (before == ok || before == face_overflow || overflow || before == deferred || before == unclosed)) ||
        (pass == Pass::deferred && before != deferred))
        return false;
    return true;
}

// gcc's SLP vectoriser pairs the doubles of a spilled Vec3 into one 16-byte load behind their 8-byte stores, which
// cannot be forwarded: the load waits for the stores to retire, once per vertex of every face. A kernel marked with
// this is compiled on its own without that pass (the same operations, so the same bits). Used by: construct_one.
#if defined(__GNUC__) && !defined(__clang__) && !defined(__INTEL_COMPILER) && !defined(__CUDACC__)
#define VORONOI_WITHOUT_SLP __attribute__((noinline, optimize("no-tree-slp-vectorize")))
#else
#define VORONOI_WITHOUT_SLP
#endif

// One cell's clipping walk and face/ring emission into `cell` (stack on host, global scratch on GPU -> 0 B stack).
template <class Cell, bool filtered, class Ar, class ExecSpace>
VORONOI_WITHOUT_SLP KOKKOS_INLINE_FUNCTION void construct_one(
    int i, Cell& cell, const Grid<typename ExecSpace::memory_space>& grid,
    const Stencil<typename ExecSpace::memory_space>& stencil, const Cells<typename ExecSpace::memory_space>& out,
    const Selection<typename ExecSpace::memory_space>& selection, const ep::Box& box, double unit, double half,
    bool with_closure, bool with_rings, bool with_faces) {
    const int n = grid.n;
    const auto positions = grid.positions;
    const int t = selection.slot(i);
    const int id = grid.order(t);
    const Vec3 p{positions(t, 0), positions(t, 1), positions(t, 2)};
    ep::i64 self[3] = {0, 0, 0};
    if (Cell::exact)
        for (int k = 0; k < 3; ++k) self[k] = ep::snap(positions(t, k), box, k);

    start_cube(cell, half, unit, n);
#if defined(VORONOI_VERTEX64)
            if constexpr (!Cell::exact) {
                cell.v64 = vertex64::Record{};
                cell.v64.slot[0] = t;
            }
#endif
            double reach2 = cell.reach2(unit);
            int status = ok;
            bool certified = false;
            Candidate buffer[ring_buffer];
            int buffered = 0, batches = 0, clipped = 0, cuts = 0;
            [[maybe_unused]] Cylinder bound{};

            // Clip with the buffered particles nearest-first, until the rest are too far to cut.
            auto flush = [&]() {
                for (int a = 1; a < buffered; ++a) {
                    const Candidate c = buffer[a];
                    int b = a;
                    for (; b > 0 && buffer[b - 1].distance2 > c.distance2; --b) buffer[b] = buffer[b - 1];
                    buffer[b] = c;
                }
                for (int a = 0; a < buffered && status == ok; ++a) {
                    const Candidate& c = buffer[a];
                    if (c.distance2 >= reach2) break;
                    ep::Offset e{};
                    Vec3 d{0, 0, 0};
                    if constexpr (Cell::exact)
                        for (int k = 0; k < 3; ++k)
                            e[k] = ep::snap(positions(c.slot, k), box, k) + c.image[k] * box.period[k] - self[k];
                    else
                        d = {Ar::sub(Ar::add(positions(c.slot, 0), Ar::mul(c.image[0], box.side[0])), p.x),
                             Ar::sub(Ar::add(positions(c.slot, 1), Ar::mul(c.image[1], box.side[1])), p.y),
                             Ar::sub(Ar::add(positions(c.slot, 2), Ar::mul(c.image[2], box.side[2])), p.z)};
                    const int planes_before = cell.planes, vertices_before = cell.vertices;
                    // Exact cuts break ties by particle id; rounded cells keep the slot until the walk is done (one
                    // load fewer per cut).
                    const int other = Cell::exact ? grid.order(c.slot) : c.slot;
                    status = clip<filtered, Ar>(cell, e, d, other, id);
                    ++clipped;
                    if (cell.planes == planes_before && cell.vertices == vertices_before) continue;
                    ++cuts;
                    reach2 = cell.reach2(unit);
                }
                buffered = 0;
            };

            // The walk (see Stencil), ring_buffer grid cells at a time.
            int level = grid.level(t), home[3], finer = -1;
            home_cell(p, grid, level, home);
            // NOLINTNEXTLINE(bugprone-infinite-loop): `status` is set inside the loop body (by the lambdas above and below).
            while (status == ok) {
                const double width = grid.narrowest / (1 << level);
                const int reach = level_reach(level, grid.fewest), entries = stencil.ends(reach);
                for (int first = 0; first < entries && status == ok && !certified; first += ring_buffer) {
                    ++batches;
                    // Rounded cells check the budget every batch, exact ones (the start's patches) at level changes.
                    if constexpr (!filtered && !Cell::exact)
                        if (clipped > heavy_clips) {
                            status = deferred;
                            break;
                        }
                    // The cell only shrinks, so a bound from its vertices now holds for the whole batch.
                    if constexpr (filtered) bound = cylinder(cell, unit);
                    for (int e = first; e < Kokkos::min(first + ring_buffer, entries) && status == ok; ++e) {
                        if (double(stencil.bound2(e)) * width * width >= reach2) {
                            certified = true;
                            break;
                        }
                        int begin = 0, end = 0, packed = 0;
                        if (!stencil_cell(grid, level, home, finer, stencil.offsets(e), p, reach2, begin, end, packed))
                            continue;
                        if constexpr (filtered)
                            if (!admits(grid, bound, level, home, stencil.offsets(e), p)) continue;
                        const int shift[3] = {image(packed, 0), image(packed, 1), image(packed, 2)};
                        for (int q = begin; q < end; ++q) {
                            if (q == t) continue;
                            const double dx = Ar::sub(Ar::add(positions(q, 0), Ar::mul(shift[0], box.side[0])), p.x);
                            const double dy = Ar::sub(Ar::add(positions(q, 1), Ar::mul(shift[1], box.side[1])), p.y);
                            const double dz = Ar::sub(Ar::add(positions(q, 2), Ar::mul(shift[2], box.side[2])), p.z);
                            const double d2 = Ar::dot(Vec3{dx, dy, dz}, Vec3{dx, dy, dz});
                            if (!(d2 < reach2)) continue;  // never a non-finite distance
                            if constexpr (filtered)
                                if (!bound.admits(Vec3{dx, dy, dz}, d2)) continue;
                            if (buffered == ring_buffer) flush();
                            using Image = std::int8_t;
                            buffer[buffered++] = {d2, q, {Image(shift[0]), Image(shift[1]), Image(shift[2])}};
                        }
                    }
                    flush();
                }
                if (status != ok || certified) break;
                // Cells outside the stencil are at least `reach` widths away.
                if (reach * width * reach * width >= reach2) {
                    certified = true;
                    break;
                }
                if (level == 2) break;
                if constexpr (!filtered && Cell::exact)
                    if (clipped > heavy_clips) {
                        status = deferred;
                        break;
                    }
                finer = (home[0] & 1) | (home[1] & 1) << 1 | (home[2] & 1) << 2;
                for (int k = 0; k < 3; ++k) home[k] >>= 1;
                --level;
            }
            if (status == ok && !certified) status = uncertified;
            for (int v = 0; v < cell.vertices && status == ok; ++v)
                for (int k = 0; k < 3; ++k)
                    if (live(cell, v) && cell.corner[v][k] < box_planes) status = uncertified;

            if (!Cell::exact)
                for (int plane = box_planes; plane < cell.planes; ++plane) cell.id[plane] = grid.order(cell.id[plane]);

            // A block for the owned faces: one entry per owned plane, or with rings a neighbour, a length and one entry
            // per vertex each.
            long long ring_at = 0;
            int face_at = 0;
            if (status == ok) compact_planes(cell);
            if (status == ok && with_faces) {
                int need = 0;
                for (int plane = box_planes; plane < cell.planes; ++plane)
                    need += (with_rings ? 2 : 1) * selection.owns(id, cell.id[plane]);
                if (with_rings)
                    for (int v = 0; v < cell.vertices; ++v)
                        if (live(cell, v))
                            for (int k = 0; k < 3; ++k) need += selection.owns(id, cell.id[cell.corner[v][k]]);
                if (!(with_rings ? claim_rings(out, id, need) : claim_faces(out, id, need))) status = face_overflow;
                if (with_rings)
                    ring_at = out.ring_start(id);
                else
                    face_at = out.face_start(id);
            }

            // Faces: walk each plane's vertices in order, integrating the face area vector and centroid and the cell
            // volume and centroid.
            int faces = 0, owned = 0, ring_used = 0, triangles = 0;
            double volume = 0, area_magnitude = 0;
            Vec3 moment{0, 0, 0}, area_sum{0, 0, 0};
            const double sliver = 64 * Kokkos::Experimental::epsilon_v<double> * cell.radius2_in_box(unit);
            // With rings, each face is walked from the vertex whose next neighbour has the least id, and the faces go
            // in increasing neighbour id (the warp kernel's canonical rings); without, as before.
            std::int16_t first_vertex[Cell::planes_capacity], face_order[Cell::planes_capacity];
            if (status == ok) {
                for (int plane = 0; plane < cell.planes; ++plane) {
                    first_vertex[plane] = -1;
                    face_order[plane] = static_cast<std::int16_t>(plane);
                }
                for (int v = 0; v < cell.vertices; ++v)
                    if (live(cell, v))
                        for (int k = 0; k < 3; ++k) {
                            const int plane = cell.corner[v][k], best = first_vertex[plane];
                            if (with_rings && best >= 0 && next_id(cell, best, plane) < next_id(cell, v, plane))
                                continue;
                            first_vertex[plane] = static_cast<std::int16_t>(v);
                        }
                if (with_rings) sort_by_id(cell, face_order + box_planes, cell.planes - box_planes);
            }
            for (int f = box_planes; f < cell.planes && status == ok; ++f) {
                const int plane = face_order[f];
                const int start = first_vertex[plane];
                if (start < 0) continue;

                const Vec3 normal = cell.face_normal(plane);
                const Vec3 first = cell.position(start, unit);
                Vec3 previous = first, area{0, 0, 0}, face_moment{0, 0, 0};
                double weight = 0;
                int current = start, length = 0;
                const int neighbour = cell.id[plane];
                const bool own = selection.owns(id, neighbour), record = with_rings && own;
                do {
                    int at = 0;
                    while (at < 3 && cell.corner[current][at] != plane) ++at;
                    if (at == 3 || length == Cell::vertices_capacity) {
                        status = degenerate;
                        break;
                    }
                    // The plane shared with the next vertex bounds the face there.
                    if (record)
                        out.rings(ring_at + ring_used + 2 + length) = cell.id[cell.corner[current][(at + 2) % 3]];
                    ++length;
                    const int next = cell.adjacent[current][(at + 2) % 3];
                    const Vec3 x = cell.position(next, unit);
                    const Vec3 twice = Ar::cross(Ar::sub(previous, first), Ar::sub(x, first));
                    area = Ar::add(area, Ar::mul(twice, 0.5));
                    const double w = Ar::dot(twice, normal);
                    weight += w;
                    const Vec3 corners = Ar::add(Ar::add(first, previous), x);
                    face_moment = Ar::add(face_moment, Ar::mul(corners, w / 3.0));
                    const double tetra = Ar::dot(first, Ar::cross(previous, x)) / 6.0;
                    volume += tetra;
                    moment = Ar::add(moment, Ar::mul(corners, tetra / 4.0));
                    previous = x;
                    current = next;
                } while (current != start);
                if (status != ok) break;
                area_sum = area_sum + area;
                triangles += length;
                // Faces below rounding level (cospherical generators) carry no flux and are left out of the face
                // geometry; exact rings keep every face (topology).
                const double magnitude = Kokkos::sqrt(dot(area, area));
                if (!(Cell::exact && with_rings) && magnitude <= sliver) continue;
                ++faces;
                area_magnitude += magnitude;
                if (!own) continue;
                if (with_rings) {
                    out.rings(ring_at + ring_used) = neighbour;
                    out.rings(ring_at + ring_used + 1) = length;
                    ring_used += 2 + length;
                } else if (with_faces) {
                    // A sliver face has no meaningful centroid; use a vertex.
                    const Vec3 c = weight > 0 ? face_moment * (1.0 / weight) : first;
                    const int f = face_at + owned;
                    out.neighbour(f) = neighbour;
                    out.area(f, 0) = area.x;
                    out.area(f, 1) = area.y;
                    out.area(f, 2) = area.z;
                    out.face_centroid(f, 0) = c.x;
                    out.face_centroid(f, 1) = c.y;
                    out.face_centroid(f, 2) = c.z;
                }
                ++owned;
            }
            if (status == ok && !(volume > 0)) status = degenerate;
            // A rounded cell whose surface does not close is built again exactly (#64).
            if constexpr (!Cell::exact)
                if (status == ok && surface_open(area_sum, triangles, cell.radius2)) status = unclosed;

            // A deferred cell that overflows stays deferred, for the next capacity.
            if (filtered && (status == plane_overflow || status == vertex_overflow) &&
                Cell::planes_capacity < huge_planes)
                status = deferred;
            out.status(id) = status;
            if (with_faces) {
                out.face_count(id) = status == ok ? faces : 0;
                out.owned_count(id) = status == ok ? owned : 0;
            }
            out.volume(id) = status == ok ? volume : 0.0;
            const Vec3 c = status == ok ? moment * (1.0 / volume) : Vec3{0, 0, 0};
            out.centroid(id, 0) = c.x;
            out.centroid(id, 1) = c.y;
            out.centroid(id, 2) = c.z;
            if (with_closure) {
                out.closure(id) = status == ok ? Kokkos::sqrt(dot(area_sum, area_sum)) / area_magnitude : 0.0;
                out.work(id, 0) = batches;
                out.work(id, 1) = clipped;
                out.work(id, 2) = cuts;
            }
#if defined(VORONOI_VERTEX64)
            if constexpr (Cell::exact) {
                double r2 = 0;
                for (int v = 0; v < cell.vertices; ++v)
                    if (live(cell, v)) r2 = Kokkos::max(r2, cell.r2[v] / (1 + 1e-12));
                vertex64::write_exact(id, Kokkos::sqrt(r2) * unit);
            } else {
                vertex64::write(id, cell.v64, Kokkos::sqrt(cell.radius2));
            }
#endif
}

// The per-thread kernel, with cells of type Cell (RoundedCell or ExactCell): stack-allocated on host, global worker
// scratch on GPU (0 B per-thread local stack so CUDA never reserves GBs of persistent thread stack).
// Used by: construct_cells, construct_huge, finish_failed.
template <class Cell, bool filtered = false, class Ar = Fused, class ExecSpace>
void construct_pass(const ExecSpace& exec, const Grid<typename ExecSpace::memory_space>& grid,
                    const Stencil<typename ExecSpace::memory_space>& stencil,
                    const Cells<typename ExecSpace::memory_space>& out, Pass pass,
                    const Selection<typename ExecSpace::memory_space>& selection) {
    using Memory = typename ExecSpace::memory_space;
    const int n = grid.n;
    const ep::Box box = grid.box;
    const double unit = box.step, half = start_half_width(box);
    if (n <= 0 || out.status.extent(0) != static_cast<std::size_t>(n))
        throw std::invalid_argument("shell_voronoi::construct: invalid grid or output size");
    const bool with_closure = out.closure.extent(0) > 0;
    const bool with_rings = out.with_rings(), with_faces = !out.without_faces();
    const int total = selection.count(n);
    if (total <= 0) return;

    if constexpr (Kokkos::SpaceAccessibility<Kokkos::HostSpace, Memory>::accessible) {
        Kokkos::parallel_for(
            "shell_voronoi::construct", cell_policy(exec, total), KOKKOS_LAMBDA(int i) {
                if (!pass_wants(pass, out.status(grid.order(selection.slot(i))))) return;
                Held<Cell> holder;
                construct_one<Cell, filtered, Ar, ExecSpace>(i, holder.cell, grid, stencil, out, selection, box, unit,
                                                             half, with_closure, with_rings, with_faces);
            });
    } else {
        const bool all_pass = (pass == Pass::all);
        int active = total;
        Kokkos::View<int*, Memory> active_idx;
        if (!all_pass) {
            active = 0;
            Kokkos::parallel_reduce(
                "shell_voronoi::count_pass", Kokkos::RangePolicy<ExecSpace>(exec, 0, total),
                KOKKOS_LAMBDA(int i, int& sum) {
                    sum += pass_wants(pass, out.status(grid.order(selection.slot(i)))) ? 1 : 0;
                },
                active);
            if (active == 0) return;
            active_idx = Kokkos::View<int*, Memory>(
                Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string("shell_active_idx")), active);
            Kokkos::View<int, Memory> cursor(Kokkos::view_alloc(exec, "shell_active_cursor"));
            Kokkos::parallel_for(
                "shell_voronoi::compact_pass", Kokkos::RangePolicy<ExecSpace>(exec, 0, total), KOKKOS_LAMBDA(int i) {
                    if (pass_wants(pass, out.status(grid.order(selection.slot(i)))))
                        active_idx(Kokkos::atomic_fetch_inc(&cursor())) = i;
                });
        }
        const int workers = Kokkos::min(active, 4096);
        Kokkos::View<Cell*, Memory> scratch(
            Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string("shell_cell_scratch")), workers);
        Kokkos::parallel_for(
            "shell_voronoi::construct", Kokkos::RangePolicy<ExecSpace>(exec, 0, workers), KOKKOS_LAMBDA(int w) {
                Cell& cell = scratch(w);
                for (int idx = w; idx < active; idx += workers) {
                    const int i = all_pass ? idx : active_idx(idx);
                    construct_one<Cell, filtered, Ar, ExecSpace>(i, cell, grid, stencil, out, selection, box, unit,
                                                                 half, with_closure, with_rings, with_faces);
                }
            });
        exec.fence();
    }
}

// A host copy of view `from`, of type To (the host's layout); an empty view
// stays empty.
// Used by: construct_huge.
template <class To, class From>
To host_copy(const From& from) {
    if (from.data() == nullptr) return To{};
    const auto mirror = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, from);
    To to(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string(from.label())), from.extent(0));
    Kokkos::deep_copy(to, mirror);
    return to;
}

// Device view `to` = host view `from`.
// Used by: construct_huge.
template <class From, class To>
void copy_back(const From& from, const To& to) {
    if (to.data() == nullptr) return;
    const auto mirror = Kokkos::create_mirror_view(Kokkos::HostSpace{}, to);
    Kokkos::deep_copy(mirror, from);
    Kokkos::deep_copy(to, mirror);
}

// A host pool of the size of device pool `from`, not copied: the host pass only adds entries (#47).
// Used by: construct_huge.
template <class To, class From>
To host_pool(const From& from) {
    if (from.data() == nullptr) return To{};
    return To(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string(from.label())), from.extent(0));
}

// Device pool `to` = host pool `from` at the entries the host pass added: per chunk c of `chunks`, from `before(c)` to
// `after(c)` (at most the chunk). The rest of a pool is capacity no build wrote, and is not copied (#47).
// Used by: construct_huge.
template <class From, class To, class Used>
void copy_back_added(const From& from, const To& to, const Used& before, const Used& after) {
    if (to.data() == nullptr) return;
    const std::size_t chunks = before.extent(0), chunk = to.extent(0) / chunks;
    for (std::size_t c = 0; c < chunks; ++c) {
        const auto rows = std::make_pair(c * chunk + std::min<std::size_t>(before(c), chunk),
                                         c * chunk + std::min<std::size_t>(after(c), chunk));
        if (rows.second <= rows.first) continue;
        if constexpr (To::rank() == 1) {
            Kokkos::deep_copy(Kokkos::subview(to, rows), Kokkos::subview(from, rows));
        } else {
            Kokkos::View<typename To::non_const_value_type*, Kokkos::HostSpace> column("column",
                                                                                       rows.second - rows.first);
            for (int a = 0; a < static_cast<int>(to.extent(1)); ++a) {
                Kokkos::deep_copy(column, Kokkos::subview(from, rows, a));
                Kokkos::deep_copy(Kokkos::subview(to, rows, a), column);
            }
        }
    }
}

// The overflowed cells of `selection` in huge cells on the host. A serial host space builds them one cell at a time on
// every core the process may use, each with its own instance (#49: 5525 such cells took 408 s on one core).
// Used by: construct_huge.
template <class Huge, class HostMemory>
void huge_on_host(const Grid<HostMemory>& grid, const Cells<HostMemory>& out, const Selection<HostMemory>& selection) {
    using Host = Kokkos::DefaultHostExecutionSpace;
    const auto stencil = make_stencil(Host{});
#if defined(KOKKOS_ENABLE_SERIAL)
    if constexpr (std::is_same_v<Host, Kokkos::Serial>) {
#ifdef __linux__
        cpu_set_t usable;
        const int cores = sched_getaffinity(0, sizeof usable, &usable) == 0 ? CPU_COUNT(&usable) : 1;
#else
        const int cores = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
#endif
        std::vector<int> todo;
        for (int i = 0; i < selection.count(grid.n); ++i) {
            const int s = out.status(grid.order(selection.slot(i)));
            if (s == vertex_overflow || s == plane_overflow) todo.push_back(selection.slot(i));
        }
        const int threads = Kokkos::min(cores, static_cast<int>(todo.size()));
        if (threads > 1) {
            const Kokkos::View<const int*, HostMemory, Kokkos::MemoryUnmanaged> slots(todo.data(), todo.size());
            std::atomic<int> next{0};
            std::vector<std::thread> pool;
            for (int k = 0; k < threads; ++k)
                pool.emplace_back([&] {
                    const Kokkos::Serial own(Kokkos::NewInstance{});
                    for (int i = next++; i < static_cast<int>(todo.size()); i = next++)
                        construct_pass<Huge>(own, grid, stencil, out, Pass::overflowed,
                                             {Kokkos::subview(slots, std::make_pair(i, i + 1)), selection.listed});
                });
            for (auto& thread : pool) thread.join();
            return;
        }
    }
#endif
    construct_pass<Huge>(Host{}, grid, stencil, out, Pass::overflowed, selection);
}

// The cells that overflowed big exact cells: exact cells of huge capacity, on
// the host, with the grid and the results copied there and back unless they
// are there already. A rare path: its cost per cell grows as faces x vertices.
// Used by: construct_cells.
template <class ExecSpace>
void construct_huge(const Grid<typename ExecSpace::memory_space>& grid,
                    const Cells<typename ExecSpace::memory_space>& out,
                    const Selection<typename ExecSpace::memory_space>& selection) {
    using Memory = typename ExecSpace::memory_space;
    using Host = Kokkos::DefaultHostExecutionSpace;
    using HostMemory = typename Host::memory_space;
    using Huge = ExactCell<huge_planes, huge_vertices>;
    if constexpr (std::is_same_v<Memory, HostMemory>) {
        huge_on_host<Huge>(grid, out, selection);
        construct_pass<Huge, true>(Host{}, grid, make_stencil(Host{}), out, Pass::deferred, selection);
    } else {
        Grid<HostMemory> g;
        g.positions = host_copy<decltype(g.positions)>(grid.positions);
        g.order = host_copy<decltype(g.order)>(grid.order);
        g.cell_offsets = host_copy<decltype(g.cell_offsets)>(grid.cell_offsets);
        g.fine = host_copy<decltype(g.fine)>(grid.fine);
        g.level = host_copy<decltype(g.level)>(grid.level);
        g.n = grid.n;
        g.levels = grid.levels;
        g.box = grid.box;
        g.narrowest = grid.narrowest;
        g.fewest = grid.fewest;
        for (int a = 0; a < 3; ++a) {
            g.tiles[a] = grid.tiles[a];
            g.width[a] = grid.width[a];
        }
        Cells<HostMemory> c;
        c.status = host_copy<decltype(c.status)>(out.status);
        c.face_count = host_copy<decltype(c.face_count)>(out.face_count);
        c.owned_count = host_copy<decltype(c.owned_count)>(out.owned_count);
        c.volume = host_copy<decltype(c.volume)>(out.volume);
        c.centroid = host_copy<decltype(c.centroid)>(out.centroid);
        c.face_start = host_copy<decltype(c.face_start)>(out.face_start);
        c.neighbour = host_pool<decltype(c.neighbour)>(out.neighbour);
        c.area = host_pool<decltype(c.area)>(out.area);
        c.face_centroid = host_pool<decltype(c.face_centroid)>(out.face_centroid);
        c.face_used = host_copy<decltype(c.face_used)>(out.face_used);
        c.rings = host_pool<decltype(c.rings)>(out.rings);
        c.ring_start = host_copy<decltype(c.ring_start)>(out.ring_start);
        c.ring_used = host_copy<decltype(c.ring_used)>(out.ring_used);
        const auto face_before = host_copy<decltype(c.face_used)>(out.face_used);
        const auto ring_before = host_copy<decltype(c.ring_used)>(out.ring_used);
        const Selection<HostMemory> s{host_copy<Kokkos::View<int*, HostMemory>>(selection.slots),
                                      host_copy<Kokkos::View<char*, HostMemory>>(selection.listed)};
        huge_on_host<Huge>(g, c, s);
        construct_pass<Huge, true>(Host{}, g, make_stencil(Host{}), c, Pass::deferred, s);
        copy_back(c.status, out.status);
        copy_back(c.face_count, out.face_count);
        copy_back(c.owned_count, out.owned_count);
        copy_back(c.volume, out.volume);
        copy_back(c.centroid, out.centroid);
        copy_back(c.face_start, out.face_start);
        copy_back_added(c.neighbour, out.neighbour, face_before, c.face_used);
        copy_back_added(c.area, out.area, face_before, c.face_used);
        copy_back_added(c.face_centroid, out.face_centroid, face_before, c.face_used);
        copy_back(c.face_used, out.face_used);
        copy_back_added(c.rings, out.rings, ring_before, c.ring_used);
        copy_back(c.ring_start, out.ring_start);
        copy_back(c.ring_used, out.ring_used);
    }
}

// Build the cells of `pass` with cells of kind Cell (RoundedCell or ExactCell), then those that overflowed the usual
// capacities once more with big ones, and exact cells that overflowed those with huge ones; deferred cells (#60) go
// filtered from the big capacity on.
// Used by: construct, tet_start::build.
template <template <int, int> class Cell, class Ar = Fused, class ExecSpace>
void construct_cells(const ExecSpace& exec, const Grid<typename ExecSpace::memory_space>& grid,
                     const Stencil<typename ExecSpace::memory_space>& stencil,
                     const Cells<typename ExecSpace::memory_space>& out, Pass pass,
                     const Selection<typename ExecSpace::memory_space>& selection = {}) {
    construct_pass<Cell<max_planes, max_vertices>, false, Ar>(exec, grid, stencil, out, pass, selection);
    const auto status = out.status;
    const auto order = grid.order;
    auto overflowed = [&] {
        int count = 0;
        Kokkos::parallel_reduce(
            "shell_voronoi::count_overflows", Kokkos::RangePolicy<ExecSpace>(exec, 0, selection.count(grid.n)),
            KOKKOS_LAMBDA(int i, int& sum) {
                const int s = status(order(selection.slot(i)));
                sum += s == vertex_overflow || s == plane_overflow || s == deferred;
            },
            count);
        return count > 0;
    };
    if (!overflowed()) return;
    construct_pass<Cell<big_planes, big_vertices>, false, Ar>(exec, grid, stencil, out, Pass::overflowed, selection);
    construct_pass<Cell<big_planes, big_vertices>, true, Ar>(exec, grid, stencil, out, Pass::deferred, selection);
    if constexpr (Cell<big_planes, big_vertices>::exact)
        if (overflowed()) construct_huge<ExecSpace>(grid, out, selection);
}

// Cells a rounded build left neither ok nor out of pool room, built again exactly: a rounded cut can see a face's own
// vertices beyond its plane, as when a coarser level re-reads a particle it clipped (#60). Exact cells decide by sign.
// Used by: construct, construct_warp.
template <class ExecSpace>
void exact_where_failed(const ExecSpace& exec, const Grid<typename ExecSpace::memory_space>& grid,
                        const Stencil<typename ExecSpace::memory_space>& stencil,
                        const Cells<typename ExecSpace::memory_space>& out,
                        const Selection<typename ExecSpace::memory_space>& selection = {}) {
    const auto status = out.status;
    const auto order = grid.order;
    long long failed = 0;  // cells to build exactly, plus 2^32 per unclosed one among them
    Kokkos::parallel_reduce(
        "shell_voronoi::count_failed", Kokkos::RangePolicy<ExecSpace>(exec, 0, selection.count(grid.n)),
        KOKKOS_LAMBDA(int i, long long& sum) {
            const int s = status(order(selection.slot(i)));
            sum +=
                static_cast<long long>(s != ok && s != face_overflow) + (static_cast<long long>(s == unclosed) << 32);
        },
        failed);
    out.unclosed_cells() = failed >> 32;
    if ((failed & 0xffffffffLL) > 0) construct_cells<ExactCell>(exec, grid, stencil, out, Pass::failed, selection);
}

// The cells the warp kernel gave up, with rounded cells: uncertified ones at the usual capacities, then every
// overflowed one at big capacities at once (the warp's capacities are not smaller than the usual ones), and deferred
// ones filtered (#60). The same cells and bits as construct_cells(Pass::failed). Used by: construct_warp.
template <class Ar = Fused, class ExecSpace>
void finish_failed(const ExecSpace& exec, const Grid<typename ExecSpace::memory_space>& grid,
                   const Stencil<typename ExecSpace::memory_space>& stencil,
                   const Cells<typename ExecSpace::memory_space>& out) {
    const auto status = out.status;
    long long counts = 0;  // low 32: uncertain; high 32: overflowed | deferred
    Kokkos::parallel_reduce(
        "shell_voronoi::count_warp_failed", Kokkos::RangePolicy<ExecSpace>(exec, 0, grid.n),
        KOKKOS_LAMBDA(int i, long long& sum) {
            const int s = status(i);
            const bool ov = (s == vertex_overflow || s == plane_overflow || s == deferred);
            const bool unc = (s != ok && s != face_overflow && !ov && s != unclosed);
            sum += static_cast<long long>(unc) + (static_cast<long long>(ov) << 32);
        },
        counts);
    if ((counts & 0xffffffffLL) > 0) {
        construct_pass<RoundedCell<max_planes, max_vertices>, false, Ar>(exec, grid, stencil, out, Pass::uncertain, {});
        int count = 0;
        Kokkos::parallel_reduce(
            "shell_voronoi::count_overflows", Kokkos::RangePolicy<ExecSpace>(exec, 0, grid.n),
            KOKKOS_LAMBDA(int i, int& sum) {
                sum += status(i) == vertex_overflow || status(i) == plane_overflow || status(i) == deferred;
            },
            count);
        if (count == 0) return;
    } else if ((counts >> 32) == 0) {
        return;
    }
    construct_pass<RoundedCell<big_planes, big_vertices>, false, Ar>(exec, grid, stencil, out, Pass::overflowed, {});
    construct_pass<RoundedCell<big_planes, big_vertices>, true, Ar>(exec, grid, stencil, out, Pass::deferred, {});
}

// Run build() on an empty pool; if the pool turned out too small (cells
// face_overflow), again on one that fits.
// Used by: construct, construct_warp.
template <class ExecSpace, class MemorySpace, class Build>
void until_pool_fits(const ExecSpace& exec, Cells<MemorySpace>& out, const Build& build) {
    for (int attempt = 0; attempt < 3; ++attempt) {
        Kokkos::deep_copy(exec, out.with_rings() ? out.ring_used : out.face_used, 0u);
        build();
        const long long needed = out.needed();
        if (needed <= out.capacity()) return;
        out.reallocate(needed + needed / 8);
    }
}

}  // namespace detail

// Build the selected cells (default: all) with one thread per cell: the portable kernel (rounded cells, as the warp
// kernel; those it cannot finish exactly), or all exactly (detail::ExactCell) if `exact`. Rounded cells are guesses:
// near-equal bisectors can break one with status ok (#30), so use them only under an exact check, as tet_start does.
// `rounded`: rounded cells in Rounded arithmetic, the host's bits on a GPU (Layout::same_bits_as_host).
// Used by: construct_warp (non-CUDA), tests.
template <class ExecSpace>
void construct(const ExecSpace& exec, const Grid<typename ExecSpace::memory_space>& grid,
               Cells<typename ExecSpace::memory_space>& out,
               const Selection<typename ExecSpace::memory_space>& selection = {}, bool exact = false,
               bool rounded = false) {
    const auto stencil = make_stencil(exec);
    detail::until_pool_fits(exec, out, [&] {
        if (exact)
            detail::construct_cells<detail::ExactCell>(exec, grid, stencil, out, detail::Pass::all, selection);
        else {
            if (rounded)
                detail::construct_cells<detail::RoundedCell, Rounded>(exec, grid, stencil, out, detail::Pass::all,
                                                                      selection);
            else
                detail::construct_cells<detail::RoundedCell>(exec, grid, stencil, out, detail::Pass::all, selection);
            detail::exact_where_failed(exec, grid, stencil, out, selection);
        }
    });
}

}  // namespace shell_voronoi
