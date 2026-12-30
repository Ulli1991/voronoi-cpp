#pragma once

#include "neighbor_search.hpp"

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

// Clipping stage, the grid and the walk (3D): the vectors, Grid, Stencil and the per-cell stencil walk helpers that
// shell_voronoi.hpp (construct_pass) and shell_voronoi_warp.hpp (warp kernel) share.
namespace shell_voronoi {

// Double-precision 3D vector of the rounded cell geometry and the face arrays.
// Used by: RoundedCell, Cells, detail::construct_pass.
struct Vec3 {
    double x, y, z;
};
KOKKOS_INLINE_FUNCTION Vec3 operator+(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
KOKKOS_INLINE_FUNCTION Vec3 operator-(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
KOKKOS_INLINE_FUNCTION Vec3 operator*(Vec3 a, double s) { return {a.x * s, a.y * s, a.z * s}; }
KOKKOS_INLINE_FUNCTION double dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
// Cross product a x b of two 3D vectors; the Vec3 operators above are plain componentwise arithmetic.
// Used by: the Vec3 geometry of shell_cell, shell_voronoi and shell_voronoi_warp.
KOKKOS_INLINE_FUNCTION Vec3 cross(Vec3 a, Vec3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
// The 2D vector of the face and cell arrays (tet_mesh::cells in 2D).
struct Vec2 {
    double x, y;
};
KOKKOS_INLINE_FUNCTION Vec2 operator+(Vec2 a, Vec2 b) { return {a.x + b.x, a.y + b.y}; }
KOKKOS_INLINE_FUNCTION Vec2 operator-(Vec2 a, Vec2 b) { return {a.x - b.x, a.y - b.y}; }
KOKKOS_INLINE_FUNCTION Vec2 operator*(Vec2 a, double s) { return {a.x * s, a.y * s}; }
KOKKOS_INLINE_FUNCTION double dot(Vec2 a, Vec2 b) { return a.x * b.x + a.y * b.y; }
// The point type of dimension D: Vec2 for D == 2, Vec3 for D == 3.
template <int D>
using VecN = std::conditional_t<D == 2, Vec2, Vec3>;

// v rounded to a whole number, ties to even: Kokkos::nearbyint in the default rounding mode (the library's), same bits.
// On x86-64 without SSE4.1 that is a call into libm per coordinate of the step's geometry; there |v| + 2^52 - 2^52
// rounds the same way below 2^52, and from there a double is whole. Used by: tet_mesh, polygon_clip, the derivatives.
KOKKOS_INLINE_FUNCTION double nearest(double v) {
#if defined(__x86_64__) && !defined(__SSE4_1__) && !defined(__FAST_MATH__) && !defined(__CUDA_ARCH__) && \
    !defined(__HIP_DEVICE_COMPILE__)
    const double whole = 4503599627370496.0, a = Kokkos::abs(v);  // 2^52
    return Kokkos::copysign(a < whole ? (a + whole) - whole : a, v);
#else
    return Kokkos::nearbyint(v);
#endif
}

// Operations rounded one by one, never fused into a multiply-add, so what is computed with them has the same bits
// wherever it runs: in any kernel it is inlined into, on the host, and on a GPU whose compiler fuses a * b + c by
// default (nvcc --fmad=true; TESTING.md, "Bits across backends").
// Used by: the stored circumcentres (tet_mesh, tet_repair), Arithmetic below.
namespace rounded {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
KOKKOS_INLINE_FUNCTION double mul(double a, double b) { return __dmul_rn(a, b); }
KOKKOS_INLINE_FUNCTION double add(double a, double b) { return __dadd_rn(a, b); }
KOKKOS_INLINE_FUNCTION double sub(double a, double b) { return __dsub_rn(a, b); }
#else
// a * b, rounded. A host compiler fuses only where the target has FMA (__FP_FAST_FMA); there the product is stored.
KOKKOS_INLINE_FUNCTION double mul(double a, double b) {
#if defined(__FP_FAST_FMA)
    const volatile double r = a * b;
    return r;
#else
    return a * b;
#endif
}
KOKKOS_INLINE_FUNCTION double add(double a, double b) { return a + b; }
KOKKOS_INLINE_FUNCTION double sub(double a, double b) { return a - b; }
#endif
// The vector operations of shell_grid.hpp, each component rounded on its own.
KOKKOS_INLINE_FUNCTION Vec3 add(Vec3 a, Vec3 b) { return {add(a.x, b.x), add(a.y, b.y), add(a.z, b.z)}; }
KOKKOS_INLINE_FUNCTION Vec3 sub(Vec3 a, Vec3 b) { return {sub(a.x, b.x), sub(a.y, b.y), sub(a.z, b.z)}; }
KOKKOS_INLINE_FUNCTION Vec3 mul(Vec3 a, double s) { return {mul(a.x, s), mul(a.y, s), mul(a.z, s)}; }
KOKKOS_INLINE_FUNCTION Vec2 add(Vec2 a, Vec2 b) { return {add(a.x, b.x), add(a.y, b.y)}; }
KOKKOS_INLINE_FUNCTION Vec2 sub(Vec2 a, Vec2 b) { return {sub(a.x, b.x), sub(a.y, b.y)}; }
KOKKOS_INLINE_FUNCTION Vec2 mul(Vec2 a, double s) { return {mul(a.x, s), mul(a.y, s)}; }
// a x b and a . b, each operation rounded.
KOKKOS_INLINE_FUNCTION Vec3 cross(Vec3 a, Vec3 b) {
    return {sub(mul(a.y, b.z), mul(a.z, b.y)), sub(mul(a.z, b.x), mul(a.x, b.z)), sub(mul(a.x, b.y), mul(a.y, b.x))};
}
KOKKOS_INLINE_FUNCTION double dot(Vec3 a, Vec3 b) { return add(add(mul(a.x, b.x), mul(a.y, b.y)), mul(a.z, b.z)); }
KOKKOS_INLINE_FUNCTION double dot(Vec2 a, Vec2 b) { return add(mul(a.x, b.x), mul(a.y, b.y)); }
}  // namespace rounded

// The arithmetic of the geometry kernels, a template argument: Fused writes a * b + c as it stands, so a compiler may
// fuse it (nvcc does by default; the fastest, and main's bits); Rounded rounds every operation on its own (`rounded`),
// so a GPU gives the host's bits. Mesh picks one at run time (Layout::same_bits_as_host); both are compiled in.
// Used by: wrap, FaceGeometry, faces, tet_volumes, tet_cells, tri_mesh, tri_repair, the clipping's per-thread kernel.
template <bool exact_rounding>
struct Arithmetic {
    static constexpr bool is_rounded = exact_rounding;
    KOKKOS_INLINE_FUNCTION static double mul(double a, double b) {
        if constexpr (is_rounded)
            return rounded::mul(a, b);
        else
            return a * b;
    }
    KOKKOS_INLINE_FUNCTION static double add(double a, double b) {
        if constexpr (is_rounded)
            return rounded::add(a, b);
        else
            return a + b;
    }
    KOKKOS_INLINE_FUNCTION static double sub(double a, double b) {
        if constexpr (is_rounded)
            return rounded::sub(a, b);
        else
            return a - b;
    }
    // The vector operations (Vec3 and Vec2 only: a template would also take an int).
    KOKKOS_INLINE_FUNCTION static Vec3 add(Vec3 a, Vec3 b) {
        if constexpr (is_rounded)
            return rounded::add(a, b);
        else
            return a + b;
    }
    KOKKOS_INLINE_FUNCTION static Vec3 sub(Vec3 a, Vec3 b) {
        if constexpr (is_rounded)
            return rounded::sub(a, b);
        else
            return a - b;
    }
    KOKKOS_INLINE_FUNCTION static Vec3 mul(Vec3 a, double s) {
        if constexpr (is_rounded)
            return rounded::mul(a, s);
        else
            return a * s;
    }
    KOKKOS_INLINE_FUNCTION static Vec2 add(Vec2 a, Vec2 b) {
        if constexpr (is_rounded)
            return rounded::add(a, b);
        else
            return a + b;
    }
    KOKKOS_INLINE_FUNCTION static Vec2 sub(Vec2 a, Vec2 b) {
        if constexpr (is_rounded)
            return rounded::sub(a, b);
        else
            return a - b;
    }
    KOKKOS_INLINE_FUNCTION static Vec2 mul(Vec2 a, double s) {
        if constexpr (is_rounded)
            return rounded::mul(a, s);
        else
            return a * s;
    }
    KOKKOS_INLINE_FUNCTION static Vec3 cross(Vec3 a, Vec3 b) {
        if constexpr (is_rounded)
            return rounded::cross(a, b);
        else
            return shell_voronoi::cross(a, b);
    }
    KOKKOS_INLINE_FUNCTION static double dot(Vec3 a, Vec3 b) {
        if constexpr (is_rounded)
            return rounded::dot(a, b);
        else
            return shell_voronoi::dot(a, b);
    }
    KOKKOS_INLINE_FUNCTION static double dot(Vec2 a, Vec2 b) {
        if constexpr (is_rounded)
            return rounded::dot(a, b);
        else
            return shell_voronoi::dot(a, b);
    }
};
using Fused = Arithmetic<false>;
using Rounded = Arithmetic<true>;

// A cylinder around the cell, for the filtered walks (#60): axis u through the generator and the farthest vertex,
// extent [low, high] along u, radius `radius` about it. A particle at d can cut only if d.d / 2 < bound(d).
struct Cylinder {
    Vec3 u;
    double low, high, radius, margin;  // margin: room for the rounding of vertices cut later
    // Largest x.d over the cylinder, plus the margin.
    KOKKOS_INLINE_FUNCTION double bound(double along, double across, double length) const {
        return Kokkos::max(high * along, low * along) + radius * across + margin * length;
    }
    // Whether a particle at offset d (d2 = d.d) may cut the cell.
    KOKKOS_INLINE_FUNCTION bool admits(Vec3 d, double d2) const {
        const double along = dot(d, u);
        const Vec3 across = d - u * along;
        return 0.5 * d2 < bound(along, Kokkos::sqrt(dot(across, across)), Kokkos::sqrt(d2));
    }
    // Whether some particle in the box [lo, lo + width] (offsets) may cut the cell; gap2: its squared distance.
    KOKKOS_INLINE_FUNCTION bool admits(const double (&lo)[3], const double (&width)[3], double gap2) const {
        const double e[3] = {0.5 * width[0], 0.5 * width[1], 0.5 * width[2]};
        const Vec3 centre{lo[0] + e[0], lo[1] + e[1], lo[2] + e[2]};
        const double along = dot(centre, u),
                     spread = e[0] * Kokkos::abs(u.x) + e[1] * Kokkos::abs(u.y) + e[2] * Kokkos::abs(u.z);
        const Vec3 across = centre - u * along;
        const double half = Kokkos::sqrt(e[0] * e[0] + e[1] * e[1] + e[2] * e[2]);
        const double most = Kokkos::max(bound(along + spread, 0, 0), bound(along - spread, 0, 0));
        return 0.5 * gap2 < most + radius * (Kokkos::sqrt(dot(across, across)) + half) +
                                margin * (Kokkos::sqrt(dot(centre, centre)) + half);
    }
};

// Read-only inputs, all in slot order, from a built neighbor_search::CellList.
// Used by: every walk below (construct_pass, warp kernel).
template <class MemorySpace>
struct Grid {
    Kokkos::View<double* [3], MemorySpace> positions;
    Kokkos::View<int*, MemorySpace> order;         // the particle in each slot
    Kokkos::View<int*, MemorySpace> cell_offsets;  // base cells in Morton order
    Kokkos::View<std::uint32_t*, MemorySpace> fine;
    Kokkos::View<std::uint8_t*, MemorySpace> level;
    int n = 0;
    int levels = 2;  // base grid: 2^levels cells per tile side
    exact_predicates::Box box;
    int tiles[3] = {1, 1, 1};     // tiles per axis (neighbor_search::CellList)
    double width[3] = {1, 1, 1};  // tile widths, box.side[a] / tiles[a]
    double narrowest = 1;         // the smallest width
    int fewest = 1;               // the fewest tiles along an axis

    // One tile, a cube: the walk can take the cube's shorter arithmetic.
    bool cube() const { return tiles[0] * tiles[1] * tiles[2] == 1 && box.cubic(); }

    // The first base cell, in cell_offsets, of grid cell (x, y, z) at
    // `level` <= levels (tiles[a] 2^level cells along axis a).
    template <bool cubic = false>
    KOKKOS_INLINE_FUNCTION int cell(int level, int x, int y, int z) const {
        if constexpr (cubic) return static_cast<int>(neighbor_search::morton_short(x, y, z)) << (3 * (levels - level));
        const int mask = (1 << level) - 1;
        const int tile = ((x >> level) * tiles[1] + (y >> level)) * tiles[2] + (z >> level);
        return tile << (3 * levels) | static_cast<int>(neighbor_search::morton_short(x & mask, y & mask, z & mask))
                                          << (3 * (levels - level));
    }

    // The slots [begin, end) of grid cell (x, y, z) at `level` (2^level
    // cells per tile side): a block of base cells, or part of one base cell.
    template <bool cubic = false>
    KOKKOS_INLINE_FUNCTION void range(int level, int x, int y, int z, int& begin, int& end) const {
        const int below = level - levels;
        if (below <= 0) {
            const int span = -3 * below;
            const int first = cell<cubic>(level, x, y, z);
            begin = cell_offsets(first);
            end = cell_offsets(first + (1 << span));
            return;
        }
        const int base = cell<cubic>(levels, x >> below, y >> below, z >> below);
        begin = cell_offsets(base);
        end = cell_offsets(base + 1);
        if (begin == end) return;
        const int mask = (1 << below) - 1, drop = 3 * (neighbor_search::fine_levels - below);
        const std::uint32_t key = neighbor_search::morton_short(x & mask, y & mask, z & mask) << drop;
        begin = neighbor_search::lower_bound(fine, begin, end, key);
        end = neighbor_search::lower_bound(fine, begin, end, key + (std::uint32_t(1) << drop));
    }
};

// Views the cell list's sorted positions and cell offsets as a Grid.
// Used by: Mesh<3>::update (start), Mesh<3>::clip, tet_start::build.
template <class ExecSpace>
Grid<typename ExecSpace::memory_space> make_grid(const neighbor_search::CellList<ExecSpace>& list) {
    Grid<typename ExecSpace::memory_space> g{list.positions, list.order, list.cell_offsets, list.fine,
                                             list.level,     list.n,     list.levels,       list.box};
    g.narrowest = list.box.side[0];
    g.fewest = list.tiles[0];
    for (int a = 0; a < 3; ++a) {
        g.tiles[a] = list.tiles[a];
        g.width[a] = list.box.side[a] / list.tiles[a];
        g.narrowest = std::min(g.narrowest, g.width[a]);
        g.fewest = std::min(g.fewest, g.tiles[a]);
    }
    return g;
}

// The walk goes over grid cells on a level whose cells hold about one particle; if the stencil ends uncertified it
// goes one level coarser, skipping covered cells. Stencil: offsets (4 bits per axis, biased by 8) sorted by squared
// smallest distance in widths from the home cell; ends(r) counts those closer than r.
constexpr int max_reach = 4;
// The sorted stencil: offsets[i] is a packed cell offset, bound2[i] its squared smallest distance in widths.
// Used by: make_stencil (builds it), construct_pass, the warp kernel (shell_voronoi_warp.hpp), polygon_clip.hpp (2D).
template <class MemorySpace>
struct Stencil {
    Kokkos::View<int*, MemorySpace> offsets;
    Kokkos::View<float*, MemorySpace> bound2;
    Kokkos::View<int*, MemorySpace> ends;
};

// Builds the sorted stencil table (see above).
// Used by: construct, construct_huge, construct_warp, tet_start::build.
template <class ExecSpace>
Stencil<typename ExecSpace::memory_space> make_stencil(const ExecSpace& exec) {
    std::vector<std::pair<int, int>> entries;
    auto beyond = [](int d) { return std::max(std::abs(d) - 1, 0); };
    for (int dx = -max_reach; dx <= max_reach; ++dx)
        for (int dy = -max_reach; dy <= max_reach; ++dy)
            for (int dz = -max_reach; dz <= max_reach; ++dz) {
                const int gaps = beyond(dx) * beyond(dx) + beyond(dy) * beyond(dy) + beyond(dz) * beyond(dz);
                if (gaps < max_reach * max_reach) entries.push_back({gaps, (dx + 8) | (dy + 8) << 4 | (dz + 8) << 8});
            }
    std::sort(entries.begin(), entries.end());
    using Memory = typename ExecSpace::memory_space;
    Stencil<Memory> s{Kokkos::View<int*, Memory>("shell_stencil", entries.size()),
                      Kokkos::View<float*, Memory>("shell_stencil_bound2", entries.size()),
                      Kokkos::View<int*, Memory>("shell_stencil_ends", max_reach + 1)};
    auto offsets = Kokkos::create_mirror_view(s.offsets);
    auto bound2 = Kokkos::create_mirror_view(s.bound2);
    auto ends = Kokkos::create_mirror_view(s.ends);
    Kokkos::deep_copy(ends, 0);
    for (std::size_t i = 0; i < entries.size(); ++i) {
        offsets(i) = entries[i].second;
        // Round down so that scaling never overstates a distance.
        bound2(i) = std::nextafter(float(entries[i].first), 0.0f);
        for (int r = 0; r <= max_reach; ++r)
            if (entries[i].first < r * r) ends(r) = static_cast<int>(i) + 1;
    }
    Kokkos::deep_copy(exec, s.offsets, offsets);
    Kokkos::deep_copy(exec, s.bound2, bound2);
    Kokkos::deep_copy(exec, s.ends, ends);
    return s;
}

// Cells closer than this many widths are walked at `level`: max_reach, or less where 2 reach + 1 cells
// along the shortest axis (`fewest` tiles) would visit a cell twice. Certification therefore holds within one
// periodic image only; see reach_rule for the radius that follows.
// Used by: the walk in construct_pass and its warp twin, reach_rule.
KOKKOS_INLINE_FUNCTION int level_reach(int level, int fewest = 1) {
    return Kokkos::min(int{max_reach}, ((fewest << level) - 1) / 2);
}

// The largest certified radius, in words, for D = 2 or 3 (#31). A walk ends at level 2 (4 cells per tile side, reach
// 1: R < 1/8 of a tile) and certifies most at level 3 (reach 3 of 8: R < 3/16); a particle starts at level 2 where its
// tile holds fewer than 2^(2.5 D) particles (CellList::level), and the walk only goes coarser.
// Used by: the refusals of Mesh<3> and Mesh<2>.
inline std::string reach_rule(int dimensions) {
    return std::string(
               "a cell's radius must stay below 3/16 of the shortest tile side, and below 1/8 of it where a "
               "tile holds fewer than about ") +
           (dimensions == 2 ? "32" : "180") +
           " particles (a tile is side / round(side / shortest side) along each axis; a cube is one tile)";
}

// Squared gap, in child widths, between a finer home cell and a child at offset d (0 if they touch or coincide).
// Used by: stencil_cell, polygon_clip::construct_pass (the covered-cell test).
KOKKOS_INLINE_FUNCTION int beyond2(int d) {
    const int b = Kokkos::max(Kokkos::abs(d) - 1, 0);
    return b * b;
}

// Periodic image (-1, 0, 1 per axis) packed into 6 bits.
KOKKOS_INLINE_FUNCTION int pack_image(int x, int y, int z) { return (x + 1) | (y + 1) << 2 | (z + 1) << 4; }
KOKKOS_INLINE_FUNCTION int image(int packed, int axis) { return ((packed >> (2 * axis)) & 3) - 1; }

// The home cell of generator p at `level` (2^level cells per tile side).
// cubic (Grid::cube(), known at compile time): one tile, equal sides.
// Used by: construct_pass, warp kernel.
template <bool cubic = false, class MemorySpace>
KOKKOS_INLINE_FUNCTION void home_cell(const Vec3& p, const Grid<MemorySpace>& grid, int level, int (&home)[3]) {
    const double* side = grid.box.side;
    home[0] = neighbor_search::grid_coordinate(p.x, side[0], cubic ? 1 << level : grid.tiles[0] << level);
    home[1] = neighbor_search::grid_coordinate(p.y, side[cubic ? 0 : 1], cubic ? 1 << level : grid.tiles[1] << level);
    home[2] = neighbor_search::grid_coordinate(p.z, side[cubic ? 0 : 2], cubic ? 1 << level : grid.tiles[2] << level);
}

// The grid cell at stencil offset `code` of the walk at `level` around
// generator p in cell `home`: false if it lies beyond 2R (reach2 = 4R^2) or
// inside the finished walk one level finer, whose home cell is 2 home + bit
// a of `finer` along axis a (finer < 0: none); else its slots and the
// periodic image they are seen in.
// Used by: the walk in construct_pass and the warp kernel.
template <bool adaptive = true, bool cubic = false, class MemorySpace>
KOKKOS_INLINE_FUNCTION bool stencil_cell(const Grid<MemorySpace>& grid, int level, const int (&home)[3], int finer,
                                         int code, const Vec3& p, double reach2, int& begin, int& end, int& packed) {
    const double fraction = 1.0 / (1 << level);  // of a tile
    const int u[3] = {home[0] + (code & 15) - 8, home[1] + ((code >> 4) & 15) - 8, home[2] + ((code >> 8) & 15) - 8};
    const double q[3] = {p.x, p.y, p.z};
    double gap2 = 0;
    for (int a = 0; a < 3; ++a) {
        const double width = cubic ? grid.width[0] / (1 << level) : grid.width[a] * fraction;
        const double g = Kokkos::max(0.0, Kokkos::max(u[a] * width - q[a], q[a] - (u[a] + 1) * width));
        gap2 += g * g;
    }
    if (gap2 >= reach2) return false;
    if (finer >= 0) {
        // Covered if all 8 children of u are: per axis the farther child, seen from the finer home cell.
        int gaps = 0;
        for (int a = 0; a < 3; ++a) {
            const int child = 2 * (u[a] - home[a]) - ((finer >> a) & 1);
            gaps += Kokkos::max(beyond2(child), beyond2(child + 1));
        }
        const int covered = level_reach(level + 1, cubic ? 1 : grid.fewest);
        if (gaps < covered * covered) return false;
    }
    int shift[3], w[3];  // periodic image and wrapped coordinate
    for (int a = 0; a < 3; ++a) {
        const int side = cubic ? 1 << level : grid.tiles[a] << level;
        shift[a] = u[a] < 0 ? -1 : u[a] >= side ? 1 : 0;
        w[a] = cubic ? u[a] & (side - 1) : u[a] - shift[a] * side;
    }
    packed = pack_image(shift[0], shift[1], shift[2]);
    if constexpr (adaptive) {
        grid.template range<cubic>(level, w[0], w[1], w[2], begin, end);
    } else {
        const int key = grid.template cell<cubic>(level, w[0], w[1], w[2]);
        begin = grid.cell_offsets(key);
        end = grid.cell_offsets(key + 1);
    }
    return begin < end;
}

// Whether grid cell `code` of the walk at `level` around generator p in cell `home` may hold a particle that cuts a cell
// inside `bound`; the grid cell is widened by more than the rounding of the cell list.
// Used by: construct_pass and the filtered warp kernel, past the clip budget (#60).
template <bool cubic = false, class MemorySpace>
KOKKOS_INLINE_FUNCTION bool admits(const Grid<MemorySpace>& grid, const Cylinder& bound, int level,
                                   const int (&home)[3], int code, const Vec3& p) {
    const double q[3] = {p.x, p.y, p.z};
    double lo[3], wide[3], gap2 = 0;
    for (int a = 0; a < 3; ++a) {
        const double w = (cubic ? grid.width[0] : grid.width[a]) / (1 << level);
        const double slack = 64 * Kokkos::Experimental::epsilon_v<double> * grid.box.side[cubic ? 0 : a];
        lo[a] = (home[a] + ((code >> (4 * a)) & 15) - 8) * w - q[a] - slack;
        wide[a] = w + 2 * slack;
        const double g = Kokkos::max(0.0, Kokkos::max(lo[a], -(lo[a] + wide[a])));
        gap2 += g * g;
    }
    return bound.admits(lo, wide, gap2);
}

}  // namespace shell_voronoi
