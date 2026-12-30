#pragma once

#include "exact_predicates.hpp"
#include "shell_voronoi.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#if defined(__CUDA_ARCH__)
#include <cooperative_groups.h>
#include <cuda_fp16.h>
#endif
#if defined(KOKKOS_ENABLE_CUDA)
#include <cub/device/device_scan.cuh>
#include <cub/device/device_select.cuh>
#include <thrust/iterator/counting_iterator.h>
#elif defined(KOKKOS_ENABLE_HIP)
#include <hipcub/device/device_scan.hpp>
#include <hipcub/device/device_select.hpp>
#include <rocprim/iterator/counting_iterator.hpp>
#endif

// Stage 5 (geometry) plus the mesh data structure of stages 3-4: built by tet_start, edited by tet_repair/tet_flips.
// Mesh::update calls circumcentres -> update_face_rings -> faces; per step: one circumcentre per new tetrahedron, face
// geometry; repair only where Delaunay fails. Per-cell lists (update_cells) are in tet_cells.hpp.
namespace tet_mesh {

using shell_voronoi::Vec2;
using shell_voronoi::Vec3;
using shell_voronoi::VecN;

// Adds `value` to the counter at `counter` and returns its old value plus what the calling threads before this one
// added: on CUDA one atomic per group of threads that call it together (all must name the same counter), else one each.
KOKKOS_INLINE_FUNCTION int claim(int* counter, int value) {
#if defined(__CUDA_ARCH__)
    namespace cg = cooperative_groups;
    const cg::coalesced_group g = cg::coalesced_threads();
    int inclusive = value;
    for (int d = 1; d < static_cast<int>(g.size()); d <<= 1) {
        const int before = g.shfl_up(inclusive, d);
        if (static_cast<int>(g.thread_rank()) >= d) inclusive += before;
    }
    int base = 0;
    if (g.thread_rank() == g.size() - 1) base = atomicAdd(counter, inclusive);
    return g.shfl(base, g.size() - 1) + inclusive - value;
#else
    return Kokkos::atomic_fetch_add(counter, value);
#endif
}

// One tetrahedron's entries are contiguous (row-major on every backend): a random access touches one memory sector.
template <class MemorySpace>
using Quads = Kokkos::View<int* [4], Kokkos::LayoutRight, MemorySpace>;
// Positions padded to 32 bytes (one memory sector per point).
template <class MemorySpace>
using Points4 = Kokkos::View<double* [4], Kokkos::LayoutRight, MemorySpace>;
// 3D circumcentres without the register-only squared radius.
template <class MemorySpace>
using Points3 = Kokkos::View<double* [3], Kokkos::LayoutRight, MemorySpace>;

// The tetrahedral mesh of the particles: vertices, adjacency, circumcentres, and the owned Voronoi faces with their rings.
// Used by: voronoi_mesh::Mesh<3>, tet_start, tet_repair, tet_flips.
template <class MemorySpace>
struct Mesh {
    Quads<MemorySpace> vertex;     // particles
    Quads<MemorySpace> adjacent;   // tetrahedron across the face opposite vertex k, -1 if none
    Points3<MemorySpace> centre;   // circumcentre in grid steps in [0, period)
    // Owned faces (owner < neighbour); face f's ring is ring[ring_start(f), ring_start(f) + ring_length(f)).
    Kokkos::View<int*, MemorySpace> owner, neighbour, ring_start, ring_length, ring;
    // Bit k: this tetrahedron represents its edge k (see edge_ends), the Voronoi face of that pair.
    // Every edge has exactly one representative, so a scan over the bits numbers the faces.
    Kokkos::View<std::uint8_t*, MemorySpace> edges;
};

// One float row per face (32 bytes): area vector (owner to neighbour) in [0, D), centroid (relative to the owner)
// in [3, 3 + D), owner and neighbour (int bits) in 6 and 7; written only when allocated.
template <class MemorySpace>
using FaceRows = Kokkos::View<float* [8], Kokkos::LayoutRight, MemorySpace>;

// IEEE-754 float <-> half conversion (native hardware PTX on CUDA, exact bit-level on host).
KOKKOS_INLINE_FUNCTION std::uint16_t f32_to_fp16(float x) {
#if defined(__CUDA_ARCH__)
    return __half_as_ushort(__float2half_rn(x));
#else
    const std::uint32_t b = Kokkos::bit_cast<std::uint32_t>(x);
    const std::uint32_t sign = (b >> 16) & 0x8000u;
    const int exp = static_cast<int>((b >> 23) & 0xffu) - 127 + 15;
    std::uint32_t mant = b & 0x7fffffu;
    if (exp >= 31) return static_cast<std::uint16_t>(sign | 0x7c00u);
    if (exp <= 0) {
        if (exp < -10) return static_cast<std::uint16_t>(sign);
        mant = (mant | 0x800000u) >> (14 - exp);
        return static_cast<std::uint16_t>(sign | ((mant + 1u) >> 1));
    }
    const std::uint32_t rounded = mant + 0x1000u - 1u + ((mant >> 13) & 1u);
    return static_cast<std::uint16_t>(sign | ((static_cast<std::uint32_t>(exp) << 10) + (rounded >> 13)));
#endif
}

// IEEE-754 half to float conversion (native hardware PTX on CUDA, exact bit-level on host).
KOKKOS_INLINE_FUNCTION float fp16_to_f32(std::uint16_t h) {
#if defined(__CUDA_ARCH__)
    return __half2float(__ushort_as_half(h));
#else
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16;
    std::uint32_t exp = (h >> 10) & 0x1fu;
    std::uint32_t mant = h & 0x3ffu;
    if (exp == 0) {
        if (mant == 0) return Kokkos::bit_cast<float>(sign);
        exp = 127 - 14;
        while ((mant & 0x400u) == 0) {
            mant <<= 1;
            --exp;
        }
        mant &= 0x3ffu;
        return Kokkos::bit_cast<float>(sign | (exp << 23) | (mant << 13));
    }
    if (exp == 31) return Kokkos::bit_cast<float>(sign | 0x7f800000u | (mant << 13));
    return Kokkos::bit_cast<float>(sign | ((exp + (127 - 15)) << 23) | (mant << 13));
#endif
}

// Packs a 3D Voronoi face centroid `c` (relative to owner) as two dimensionless FP16 tangent coordinates in the Duff (2017)
// branchless ONB of unit normal n = d/|d|, scaled by 1/|d| around midpoint 0.5*d (4 B/face, scale-invariant, never clips).
KOKKOS_INLINE_FUNCTION std::uint32_t pack_tangent_centroid(const Vec3& d, const Vec3& c) {
    const double d2 = d.x * d.x + d.y * d.y + d.z * d.z;
    if (!(d2 > 0.0)) return 0u;
#if defined(__CUDA_ARCH__)
    const double inv_dist = rsqrt(d2);
#else
    const double inv_dist = 1.0 / Kokkos::sqrt(d2);
#endif
    const float nx = static_cast<float>(d.x * inv_dist);
    const float ny = static_cast<float>(d.y * inv_dist);
    const float nz = static_cast<float>(d.z * inv_dist);
    const float s = Kokkos::copysign(1.0f, nz);
    const float a = -1.0f / (s + nz);
    const float b = nx * ny * a;
    const float tx = static_cast<float>((c.x - 0.5 * d.x) * inv_dist);
    const float ty = static_cast<float>((c.y - 0.5 * d.y) * inv_dist);
    const float tz = static_cast<float>((c.z - 0.5 * d.z) * inv_dist);
    const float u = tx * (1.0f + s * nx * nx * a) + ty * (s * b) + tz * (-s * nx);
    const float v = tx * b + ty * (s + ny * ny * a) + tz * (-ny);
    return static_cast<std::uint32_t>(f32_to_fp16(u)) | (static_cast<std::uint32_t>(f32_to_fp16(v)) << 16);
}

// Unpacks a tangent centroid given separation d, |d|, and owner-to-neighbour unit normal n (0 FP64 divs, FP32 Duff ONB).
KOKKOS_INLINE_FUNCTION Vec3 unpack_tangent_centroid(const Vec3& d, double dist, const Vec3& n, std::uint32_t packed) {
    const double u = static_cast<double>(fp16_to_f32(static_cast<std::uint16_t>(packed & 0xffffu))) * dist;
    const double v = static_cast<double>(fp16_to_f32(static_cast<std::uint16_t>(packed >> 16))) * dist;
    const float nx = static_cast<float>(n.x), ny = static_cast<float>(n.y), nz = static_cast<float>(n.z);
    const float s = Kokkos::copysign(1.0f, nz);
    const float a = -1.0f / (s + nz);
    const float b = nx * ny * a;
    return Vec3{0.5 * d.x + u * static_cast<double>(1.0f + s * nx * nx * a) + v * static_cast<double>(b),
                0.5 * d.y + u * static_cast<double>(s * b) + v * static_cast<double>(s + ny * ny * a),
                0.5 * d.z + u * static_cast<double>(-s * nx) + v * static_cast<double>(-ny)};
}

// Unpacks a tangent centroid relative to cell i given d_ij = x(other) - x(i) and whether i owns the face (1 rsqrt, 0 FP64 div).
KOKKOS_INLINE_FUNCTION Vec3 unpack_tangent_centroid_side(const Vec3& d_ij, bool owned, std::uint32_t packed) {
    const double d2 = d_ij.x * d_ij.x + d_ij.y * d_ij.y + d_ij.z * d_ij.z;
    if (!(d2 > 0.0)) return Vec3{};
#if defined(__CUDA_ARCH__)
    const double inv = rsqrt(d2);
#else
    const double inv = 1.0 / Kokkos::sqrt(d2);
#endif
    const double dist = d2 * inv;
    const double sgn = owned ? inv : -inv;
    return unpack_tangent_centroid(d_ij, dist, Vec3{d_ij.x * sgn, d_ij.y * sgn, d_ij.z * sgn}, packed);
}

// Unpacks a tangent centroid from owner-to-neighbour separation d alone.
KOKKOS_INLINE_FUNCTION Vec3 unpack_tangent_centroid(const Vec3& d, std::uint32_t packed) {
    return unpack_tangent_centroid_side(d, true, packed);
}

// Face area vectors (owner to neighbour), centroids (relative to the owner) and one cell volume per particle,
// in D = 2 or 3 dimensions; rows are contiguous (LayoutRight on every backend).
template <class MemorySpace, int D = 3>
struct Geometry {
    using Areas = Kokkos::View<double* [D], Kokkos::LayoutRight, MemorySpace>;
    Areas area, centroid;
    Kokkos::View<double*, MemorySpace> volume;
    FaceRows<MemorySpace> rows;  // optional float copy of area and centroid
    // Optional (Layout::float_centroids): face centroids as float, relative to the owner; `centroid` is then empty.
    using Centroids32 = Kokkos::View<float* [D], Kokkos::LayoutRight, MemorySpace>;
    Centroids32 centroid32;
    // Optional (3D): |A . d| per face, d between the generators: 2D times the volume of either cell's pyramid over it
    // (-d is exact, so both cells' sums read it). Lets update_cells skip the area and, for the owner, the positions.
    Kokkos::View<double*, MemorySpace> pyramid;
    // Optional (Layout::scalar_areas): scalar |A_f| per face (8 B/face) instead of 3-vector area (24 B/face); normal is d_oj/|d_oj|.
    Kokkos::View<double*, MemorySpace> area_mag;
    // Optional (Layout::tangent_centroids): packed FP16[2] tangent centroid offset around 0.5*d (4 B/face).
    Kokkos::View<std::uint32_t*, MemorySpace> centroid_tan;
};

// The corners of local edge k: (0,1) (0,2) (0,3) (1,2) (1,3) (2,3).
KOKKOS_INLINE_FUNCTION void edge_ends(int k, int& a, int& b) {
    a = k < 3 ? 0 : k < 5 ? 1 : 2;
    b = k < 3 ? k + 1 : k < 5 ? k - 1 : 3;
}
// Index 0..5 of the edge joining corners a and b, the inverse of edge_ends.
// Used by: assemble, edge_face, tet_repair::move_screened, tet_flips::finish.
KOKKOS_INLINE_FUNCTION int edge_index(int a, int b) {  // corners a != b
    if (a > b) Kokkos::kokkos_swap(a, b);
    return a == 0 ? b - 1 : a == 1 ? b + 1 : 5;
}

// Topology queries shared by the device repair and the host fallback; m has vertex(t, k) and adjacent(t, k).

// Corner of tetrahedron t holding particle v, or -1.
template <class M>
KOKKOS_INLINE_FUNCTION int position(const M& m, int t, int v) {
    for (int k = 0; k < 4; ++k)
        if (m.vertex(t, k) == v) return k;
    return -1;
}

// The particle of u that t lacks, or -1. Used by: tet_repair::plan/repair, tet_flips::detail::fails.
template <class M>
KOKKOS_INLINE_FUNCTION int far_vertex(const M& m, int t, int u) {
    for (int k = 0; k < 4; ++k)
        if (position(m, t, m.vertex(u, k)) < 0) return m.vertex(u, k);
    return -1;
}

// The face of tetrahedron v opposite corner k, its particles sorted. Used by: tet_repair (plan), tet_flips.
// Selects, not a running index, so f stays in registers on the device.
KOKKOS_INLINE_FUNCTION void sorted_face(const int* v, int k, int* f) {
    f[0] = k == 0 ? v[1] : v[0];
    f[1] = k <= 1 ? v[2] : v[1];
    f[2] = k <= 2 ? v[3] : v[2];
    if (f[0] > f[1]) Kokkos::kokkos_swap(f[0], f[1]);
    if (f[1] > f[2]) Kokkos::kokkos_swap(f[1], f[2]);
    if (f[0] > f[1]) Kokkos::kokkos_swap(f[0], f[1]);
}

KOKKOS_INLINE_FUNCTION bool same_face(const int* a, const int* b) { return a[0] == b[0] && a[1] == b[1] && a[2] == b[2]; }

// The corner of tetrahedron t opposite its face f (sorted particles). Used by: tet_flips::finish.
template <class M>
KOKKOS_INLINE_FUNCTION int opposite(const M& m, int t, const int* f) {
    for (int k = 0; k < 3; ++k) {
        const int v = m.vertex(t, k);
        if (v != f[0] && v != f[1] && v != f[2]) return k;
    }
    return 3;
}

// The same for the face of particles a, b, c in any order. Used by: tet_repair (apply_flip).
template <class M>
KOKKOS_INLINE_FUNCTION int opposite(const M& m, int t, int a, int b, int c) {
    const int f[3] = {a, b, c};
    return opposite(m, t, f);
}

// Bound on walks around an edge, not a limit on faces: on a checked mesh a ring closes within n - 2 tetrahedra.
// It only stops a walk on broken adjacency, whose ring then fails to fit the pool (Kokkos::abort).
constexpr int max_ring_length = 1 << 30;

// The tetrahedron after `current` around edge i-j (particles of current),
// away from `before`; -1 at an open face.
template <class M>
KOKKOS_INLINE_FUNCTION int next_around_edge(const M& m, int current, int before, int i, int j) {
    for (int c = 0; c < 4; ++c) {
        const int v = m.vertex(current, c);
        if (v == i || v == j) continue;
        const int w = m.adjacent(current, c);
        if (w >= 0 && w != before) return w;
    }
    return -1;
}

// Tetrahedra around edge i-j from t, in order and t first, written to ring[]
// unless it is null. Returns the number of steps (the ring length when it
// closes).
template <class M>
KOKKOS_INLINE_FUNCTION int walk_edge(const M& m, int t, int i, int j, int* ring = nullptr) {
    int current = t, before = -1, steps = 0;
    do {
        if (ring) ring[steps] = current;
        const int next = next_around_edge(m, current, before, i, j);
        if (next < 0 || ++steps > max_ring_length) break;
        before = current;
        current = next;
    } while (current != t);
    return steps;
}

// The lowest-numbered tetrahedron around edge i-j of t.
template <class M>
KOKKOS_INLINE_FUNCTION int lowest_around_edge(const M& m, int t, int i, int j) {
    int lowest = t, current = t, before = -1;
    for (int steps = 0; steps <= max_ring_length; ++steps) {
        lowest = Kokkos::min(lowest, current);
        const int next = next_around_edge(m, current, before, i, j);
        if (next < 0 || next == t) break;
        before = current;
        current = next;
    }
    return lowest;
}

// The other two particles of u (not i, j), smaller first, packed: the key of the canonical ring order.
template <class M>
KOKKOS_INLINE_FUNCTION long long ring_key(const M& m, int u, int i, int j) {
    int lo = -1, hi = -1;
    for (int c = 0; c < 4; ++c) {
        const int v = m.vertex(u, c);
        if (v == i || v == j) continue;
        if (lo < 0)
            lo = v;
        else
            hi = v;
    }
    if (lo > hi) Kokkos::kokkos_swap(lo, hi);
    return (static_cast<long long>(lo) << 32) | static_cast<unsigned>(hi);
}

// The ring of edge i-j from t written to ring[] in canonical order: from the tetrahedron whose other two particle ids
// (smaller first, ring_key) are least, towards the smaller of its two ring neighbours, so face sums do not depend on
// which tetrahedron represents the face. Open rings: walk_edge from t. Ring is an int* or gives room via ring(steps).
// Returns the number of steps, as walk_edge.
template <class M, class Ring>
KOKKOS_INLINE_FUNCTION int walk_edge_canonical(const M& m, int t, int i, int j, Ring ring) {
    auto key = [&](int u) { return ring_key(m, u, i, j); };
    // First walk: the least key, its predecessor and successor on the ring.
    int current = t, before = -1, steps = 0, best = -1, best_before = -1, best_after = -1, last = -1;
    long long best_key = 0, before_key = 0, after_key = 0, last_key = 0, first_key = 0;
    bool closed = false;
    for (;;) {
        const long long k = key(current);
        if (steps == 0) first_key = k;
        if (best >= 0 && best_after < 0) {
            best_after = current;
            after_key = k;
        }
        if (best < 0 || k < best_key) {
            best = current;
            best_key = k;
            best_before = before;
            before_key = last_key;
            best_after = -1;
        }
        const int next = next_around_edge(m, current, before, i, j);
        ++steps;
        if (next < 0 || steps > max_ring_length) break;
        last = current;
        last_key = k;
        before = current;
        current = next;
        if (current == t) {
            closed = true;
            break;
        }
    }
    if constexpr (!std::is_pointer_v<Ring>) {  // Ring: place(steps) gives the room
        if (!closed || steps < 3) {
            const int length = walk_edge(m, t, i, j);
            int* room = ring(length + 1);
            if (room) walk_edge(m, t, i, j, room);
            return length;
        }
    } else {
        if (!closed || steps < 3) return walk_edge(m, t, i, j, ring);
    }
    if (best_before < 0) {  // best is t: its predecessor is the last
        best_before = last;
        before_key = last_key;
    }
    if (best_after < 0) {  // best is the last: its successor is t
        best_after = t;
        after_key = first_key;
    }
    // Second walk from best, away from the larger neighbour.
    current = best;
    before = after_key < before_key ? best_before : best_after;
    int* out;
    if constexpr (std::is_pointer_v<Ring>)
        out = ring;
    else
        out = ring(steps);
    if (!out) return steps;
    for (int s = 0; s < steps; ++s) {
        out[s] = current;
        const int next = next_around_edge(m, current, before, i, j);
        before = current;
        current = next;
    }
    return steps;
}

// Sorts the four corners v by particle id; returns the permutation parity (+1 even, -1 odd). Used by: tet_repair::move_screened.
// Circumcentres from sorted corners are the same bits whatever order the flips built the tetrahedron in.
KOKKOS_INLINE_FUNCTION int sort_corners(int* v) {
    int parity = 1;
    for (int a = 1; a < 4; ++a)
        for (int b = a; b > 0 && v[b - 1] > v[b]; --b) {
            const int t = v[b - 1];
            v[b - 1] = v[b];
            v[b] = t;
            parity = -parity;
        }
    return parity;
}

// The arithmetic policies of the geometry (shell_grid.hpp): Fused, Rounded, and the rounded operations.
namespace rounded = shell_voronoi::rounded;
using shell_voronoi::Arithmetic;
using shell_voronoi::Fused;
using shell_voronoi::Rounded;

using Box = exact_predicates::Box;

// A coordinate difference in a periodic box, to the nearest image; multiplies by 1 / side, so it differs from a
// division only if d is within an ulp of half a side.
template <class A = Fused>
KOKKOS_INLINE_FUNCTION double wrap(double d, double side, double inverse) {
    return A::sub(d, A::mul(side, shell_voronoi::nearest(A::mul(d, inverse))));
}

// The 2D wrap of a vector d to the nearest image in `box`.
// Used by: tri_mesh::faces.
template <class A = Fused>
KOKKOS_INLINE_FUNCTION Vec2 wrap(Vec2 d, const exact_predicates::BoxN<2>& box) {
    return {wrap<A>(d.x, box.side[0], box.inverse[0]), wrap<A>(d.y, box.side[1], box.inverse[1])};
}

// x_b - x_a of snapped positions, in the nearest image, as a whole number of grid steps times the step. Their plain
// difference has the rounding of two products k * step, a large error on neighbours a few steps apart (#29).
template <int D>
KOKKOS_INLINE_FUNCTION double snapped_difference(double delta, const exact_predicates::BoxN<D>& box, int a) {
    return (shell_voronoi::nearest(delta * box.per_step) -
            static_cast<double>(box.period[a]) * shell_voronoi::nearest(delta * box.inverse[a])) *
           box.step;
}
// The same per axis.
template <int D>
KOKKOS_INLINE_FUNCTION VecN<D> snapped_difference(VecN<D> d, const exact_predicates::BoxN<D>& box) {
    if constexpr (D == 3)
        return {snapped_difference(d.x, box, 0), snapped_difference(d.y, box, 1), snapped_difference(d.z, box, 2)};
    else
        return {snapped_difference(d.x, box, 0), snapped_difference(d.y, box, 1)};
}

// Row i of positions or centres x, in D dimensions.
template <int D = 3, class X>
KOKKOS_INLINE_FUNCTION VecN<D> row(const X& x, int i) {
    if constexpr (D == 3)
        return {x(i, 0), x(i, 1), x(i, 2)};
    else
        return {x(i, 0), x(i, 1)};
}
// Stores v as row i of x.
template <class X>
KOKKOS_INLINE_FUNCTION void store(const X& x, int i, Vec3 v) {
    x(i, 0) = v.x;
    x(i, 1) = v.y;
    x(i, 2) = v.z;
}
// Stores the 2D v as row i of x.
// Used by: tri_mesh::faces, tri_repair::centres, tri_repair::Screen, CellLists::finish (D = 2).
template <class X>
KOKKOS_INLINE_FUNCTION void store(const X& x, int i, Vec2 v) {
    x(i, 0) = v.x;
    x(i, 1) = v.y;
}

namespace detail {
// The point equidistant from the origin and a, b, c.
KOKKOS_INLINE_FUNCTION Vec3 circumcentre(Vec3 a, Vec3 b, Vec3 c) {
    const Vec3 bc = cross(b, c), ca = cross(c, a), ab = cross(a, b);
    const double scale = 0.5 / dot(a, bc);
    return (bc * dot(a, a) + ca * dot(b, b) + ab * dot(c, c)) * scale;
}

// Whether a tetrahedron with edge vectors d[0..2] from one corner is too flat for that formula: sets volume6 (six times
// its volume) and shape (product of the edge lengths) and returns true if volume6 is tiny against shape.
KOKKOS_INLINE_FUNCTION bool sliver(const Vec3* d, double& volume6, double& shape) {
    volume6 = dot(d[0], cross(d[1], d[2]));
    shape = Kokkos::sqrt(dot(d[0], d[0]) * dot(d[1], d[1]) * dot(d[2], d[2]));
    return !(Kokkos::abs(volume6) > 1e-4 * shape);
}
}  // namespace detail

namespace detail {

// Tetrahedron (i, j, p, q) of face i-j's ring is emitted by that face iff i-j are its two smallest particles (i < j).
KOKKOS_INLINE_FUNCTION bool emits(int j, int p, int q) { return j < p && j < q; }

// m + 1 around a ring of length k (no division).
KOKKOS_INLINE_FUNCTION int after(int m, int k) { return m + 1 == k ? 0 : m + 1; }

// The first face to particle b in the ring block of a cell (`faces` faces from pool entry `at`): returns its index in
// the cell (-1 if none) and sets ring (pool entry of its first ring particle), length and the slots before it.
template <class Pool>
KOKKOS_INLINE_FUNCTION int find_face(const Pool& rings, long long at, int faces, int b, long long& ring, int& length,
                                     int& slots) {
    slots = 0;
    for (int f = 0; f < faces; ++f) {
        const int j = rings(at), k = rings(at + 1);
        if (j == b) {
            ring = at + 2;
            length = k;
            return f;
        }
        slots += k;
        at += 2 + k;
    }
    return -1;
}

// What a lookup reads of a cell, in one memory sector: its ring block, faces, and first face, slot and tetrahedron.
struct alignas(32) CellBlock {
    long long ring;
    int faces, face, slot, tet;
};

// The first `size` entries of `store`, grown by 1/64 when too small (contents dropped). Used by: assemble.
template <class V>
auto take(V& store, std::size_t size, const char* label) {
    if (store.extent(0) < size) {
        store = V();
        store = V(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string(label)), size + size / 64);
    }
    if constexpr (V::rank() == 1)
        return Kokkos::subview(store, std::make_pair(std::size_t(0), size));
    else
        return Kokkos::subview(store, std::make_pair(std::size_t(0), size), Kokkos::ALL);
}

// The last entry of the sorted `start` (count entries) at or below `value`: the face of a ring slot, the cell of a face.
template <class Starts>
KOKKOS_INLINE_FUNCTION int bisect(const Starts& start, int count, int value) {
    int low = 0;
    for (int high = count; high - low > 1;) {
        const int middle = (low + high) / 2;
        (start(middle) <= value ? low : high) = middle;
    }
    return low;
}

// Faces, ring slots and tetrahedra of an assembly.
struct AssemblyCounts {
    int faces = 0, slots = 0, tets = 0;
    KOKKOS_INLINE_FUNCTION AssemblyCounts& operator+=(const AssemblyCounts& o) {
        faces += o.faces;
        slots += o.slots;
        tets += o.tets;
        return *this;
    }
};

}  // namespace detail

// What assemble keeps besides the mesh: per cell the faces, ring slots and tetrahedra before it (n + 1 each); per face
// its first tetrahedron and the pool entry of its ring; per tetrahedron its emitting slot.
// Used by: assemble, tet_start::build.
template <class MemorySpace>
struct Assembly {
    Kokkos::View<int*, MemorySpace> face_start, slot_start, tet_start, first_tet, tet_slot;
    Kokkos::View<long long*, MemorySpace> face_ring;
    Kokkos::View<detail::CellBlock*, MemorySpace> block;
    Kokkos::View<char*, MemorySpace> redone;    // incremental: per tetrahedron, adjacency looked up again
    Kokkos::View<int, MemorySpace> unresolved;  // ring slots and adjacencies not resolved
    detail::AssemblyCounts counts;
    // Storage kept from round to round (the views above and the mesh's are its first entries): freeing and
    // allocating gigabytes between rounds stalls cudaMalloc. Two sets of tetrahedra and slots for incremental rounds.
    struct Store {
        Kokkos::View<int*, MemorySpace> owner, neighbour, length, ring_start, first_tet, tet_slot, ring[2];
        Kokkos::View<long long*, MemorySpace> face_ring;
        Kokkos::View<char*, MemorySpace> redone;
        Quads<MemorySpace> vertex[2], adjacent[2];
        Points3<MemorySpace> centre;
        Kokkos::View<std::uint8_t*, MemorySpace> edges;
        int side = 0;  // the set the mesh views
    } store;
};

// The round before an incremental assemble: its tetrahedra, ring slots and per-cell starts, and the cells re-clipped
// since (changed). Cells whose block names no changed cell keep their lookups, renumbered. Empty: a full assemble.
// Used by: assemble, tet_start::build.
template <class MemorySpace>
struct Previous {
    Quads<MemorySpace> vertex, adjacent;
    Kokkos::View<int*, MemorySpace> ring, slot_start, tet_start;
    Kokkos::View<const int*, MemorySpace> changed;  // by particle
};

// Stage 3: tetrahedra (i, j, q_m, q_m+1), each emitted by the face of its two smallest particles, and their adjacency,
// read from the clipping's ring blocks without hashing (how_it_works.md). With `previous`, only cells naming a changed
// cell look up again; the arrays equal a full round's. Syncs only for the counts. Used by: assemble, tet_start::build.
template <class ExecSpace>
void assemble(const ExecSpace& exec, const shell_voronoi::Cells<typename ExecSpace::memory_space>& cells,
              Mesh<typename ExecSpace::memory_space>& mesh, Assembly<typename ExecSpace::memory_space>& a,
              const Previous<typename ExecSpace::memory_space>& previous = {}) {
    using Memory = typename ExecSpace::memory_space;
    using Range = Kokkos::RangePolicy<ExecSpace>;
    using detail::emits;
    using Ints = Kokkos::View<int*, Memory>;
    auto uninitialized = [](const char* label) {
        return Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string(label));
    };
    // Host backends loop over a cell's faces and a face's slots in one thread; a device takes a thread for each.
    constexpr bool host = Kokkos::SpaceAccessibility<Kokkos::HostSpace, Memory>::accessible;
    const int n = static_cast<int>(cells.owned_count.extent(0));
    const auto rings = cells.rings;
    const auto cell_ring = cells.ring_start;
    const auto owned = cells.owned_count;
    const bool incremental = previous.changed.extent(0) > 0;
    const auto changed = previous.changed;
    const auto old_vertex = previous.vertex, old_adjacent = previous.adjacent;
    const auto old_ring = previous.ring, old_slot_start = previous.slot_start, old_tet_start = previous.tet_start;
    // dirty(t): cell t is changed or its block names a changed particle (incremental only).
    const Kokkos::View<char*, Memory> dirty(uninitialized("assemble_dirty"), incremental ? n : 0);

    // Per cell: faces, slots and emitted tetrahedra, then their running sums.
    // Per-cell starts: new each round (an incremental round reads the last ones).
    a.face_start = Ints(uninitialized("face_start"), n + 1);
    a.slot_start = Ints(uninitialized("assemble_slot_start"), n + 1);
    a.tet_start = Ints(uninitialized("assemble_tet_start"), n + 1);
    if (static_cast<int>(a.block.extent(0)) != n)
        a.block = Kokkos::View<detail::CellBlock*, Memory>(uninitialized("assemble_block"), n);
    const auto face_start = a.face_start, slot_start = a.slot_start, tet_start = a.tet_start;
    const auto block = a.block;
    Kokkos::parallel_for(
        "tet_mesh::cell_counts", Range(exec, 0, n), KOKKOS_LAMBDA(int t) {
            long long at = cell_ring(t);
            int slots = 0, tets = 0;
            bool names = incremental && changed(t);
            for (int f = 0; f < owned(t); ++f) {
                const int j = rings(at), k = rings(at + 1);
                if (incremental) names |= changed(j) != 0;
                for (int m = 0; m < k; ++m) {
                    const int p = rings(at + 2 + m);
                    tets += emits(j, p, rings(at + 2 + detail::after(m, k)));
                    if (incremental) names |= changed(p) != 0;
                }
                slots += k;
                at += 2 + k;
            }
            slot_start(t) = slots;
            tet_start(t) = tets;
            if (incremental) dirty(t) = names;
        });
    detail::AssemblyCounts total;
    Kokkos::parallel_scan(
        "tet_mesh::cell_starts", Range(exec, 0, n),
        KOKKOS_LAMBDA(int t, detail::AssemblyCounts& sum, bool last) {
            const detail::AssemblyCounts here{owned(t), slot_start(t), tet_start(t)};
            if (last) {
                face_start(t) = sum.faces;
                slot_start(t) = sum.slots;
                tet_start(t) = sum.tets;
                block(t) = {cell_ring(t), here.faces, sum.faces, sum.slots, sum.tets};
            }
            sum += here;
            if (last && t == n - 1) {
                face_start(n) = sum.faces;
                slot_start(n) = sum.slots;
                tet_start(n) = sum.tets;
            }
        },
        total);
    a.counts = total;
    const int faces = total.faces, slots = total.slots, tets = total.tets;

    // Per face its pair, ring and first tetrahedron; per slot its face.
    auto& store = a.store;
    const Ints owner = detail::take(store.owner, faces, "face_owner"),
               neighbour = detail::take(store.neighbour, faces, "face_neighbour"),
               length = detail::take(store.length, faces, "face_length"),
               ring_start = detail::take(store.ring_start, faces, "face_ring_start");
    a.first_tet = detail::take(store.first_tet, faces, "assemble_first_tet");
    a.face_ring = detail::take(store.face_ring, faces, "assemble_face_ring");

    const auto first_tet = a.first_tet;
    const auto face_ring = a.face_ring;
    // On a device a thread per face, so the writes are coalesced: its owner by bisection, then the walk of the owner's
    // block. On a host a thread per cell walks its block once and writes each of its faces (the same entries).
    if constexpr (host) {
        Kokkos::parallel_for(
            "tet_mesh::faces_of_cells", Range(exec, 0, n), KOKKOS_LAMBDA(int t) {
                long long at = cell_ring(t);
                int slot = slot_start(t), tet = tet_start(t);
                for (int g = face_start(t); g < face_start(t + 1); ++g) {
                    const int j = rings(at), k = rings(at + 1);
                    owner(g) = t;
                    neighbour(g) = j;
                    length(g) = k;
                    ring_start(g) = slot;
                    first_tet(g) = tet;
                    face_ring(g) = at + 2;
                    for (int m = 0; m < k; ++m) tet += emits(j, rings(at + 2 + m), rings(at + 2 + detail::after(m, k)));
                    slot += k;
                    at += 2 + k;
                }
            });
    } else {
        Kokkos::parallel_for(
            "tet_mesh::faces_of_cells", Range(exec, 0, faces), KOKKOS_LAMBDA(int g) {
                const int t = detail::bisect(face_start, n, g);
                long long at = cell_ring(t);
                int slot = slot_start(t), tet = tet_start(t);
                for (int f = face_start(t); f < g; ++f) {
                    const int j = rings(at), k = rings(at + 1);
                    for (int m = 0; m < k; ++m) tet += emits(j, rings(at + 2 + m), rings(at + 2 + detail::after(m, k)));
                    slot += k;
                    at += 2 + k;
                }
                owner(g) = t;
                neighbour(g) = rings(at);
                length(g) = rings(at + 1);
                ring_start(g) = slot;
                first_tet(g) = tet;
                face_ring(g) = at + 2;
            });
    }

    // An incremental round writes the other set; the previous round's mesh views this one.
    if (incremental) store.side = 1 - store.side;
    mesh.vertex = detail::take(store.vertex[store.side], tets, "tet_vertex");
    mesh.adjacent = detail::take(store.adjacent[store.side], tets, "tet_adjacent");
    mesh.owner = owner;
    mesh.neighbour = neighbour;
    mesh.ring_start = ring_start;
    mesh.ring_length = length;
    mesh.ring = detail::take(store.ring[store.side], slots, "face_ring");
    a.tet_slot = detail::take(store.tet_slot, tets, "assemble_tet_slot");
    detail::take(store.centre, tets, "tet_centre");  // for allocate_centres, now while nothing is freed
    detail::take(store.edges, tets, "tet_edges");
    a.unresolved = Kokkos::View<int, Memory>("assemble_unresolved");
    a.redone = detail::take(store.redone, incremental ? tets : 0, "assemble_redone");
    const auto vertex = mesh.vertex;
    const auto adjacent = mesh.adjacent;
    const auto ring = mesh.ring;
    const auto tet_slot = a.tet_slot;
    const auto unresolved = a.unresolved;

    // Emit and name every ring slot by its tetrahedron (read from the ring block of its two smallest particles).
    // On a device a thread per ring slot (bisection); on a host a thread per face walks its slots without bisection.
    if constexpr (host) {
        Kokkos::parallel_for(
            "tet_mesh::emit", Range(exec, 0, faces), KOKKOS_LAMBDA(int g) {
                const int i = owner(g), j = neighbour(g), k = length(g), first = ring_start(g);
                const long long base = face_ring(g);
                int before = 0;
                for (int m = 0; m < k; ++m) {
                    const int s = first + m;
                    const int p = rings(base + m), q = rings(base + detail::after(m, k));
                    if (emits(j, p, q)) {
                        const int e = first_tet(g) + before;
                        vertex(e, 0) = i;
                        vertex(e, 1) = j;
                        vertex(e, 2) = p;
                        vertex(e, 3) = q;
                        ring(s) = e;
                        tet_slot(e) = s;
                        ++before;
                        continue;
                    }
                    int v[4] = {i, j, p, q};
                    for (int c = 1; c < 4; ++c)
                        for (int b = c; b > 0 && v[b - 1] > v[b]; --b) Kokkos::kokkos_swap(v[b - 1], v[b]);
                    int id = -1;
                    if (incremental && !dirty(i)) {
                        id = old_ring(s - slot_start(i) + old_slot_start(i));
                        if (id >= 0) id += tet_start(v[0]) - old_tet_start(v[0]);
                    } else {
                        long long at;
                        int kh, before_slots;
                        const detail::CellBlock c = block(v[0]);
                        const int f = detail::find_face(rings, c.ring, c.faces, v[1], at, kh, before_slots);
                        if (f >= 0) {
                            id = first_tet(c.face + f);
                            for (int r = 0;; ++r) {
                                if (r == kh) {
                                    id = -1;
                                    break;
                                }
                                const int u = rings(at + r), w = rings(at + detail::after(r, kh));
                                const bool emitted = emits(v[1], u, w);
                                if (emitted && ((u == v[2] && w == v[3]) || (u == v[3] && w == v[2]))) break;
                                id += emitted;
                            }
                        } else {
                            id = -1;
                        }
                    }
                    ring(s) = id;
                    if (id < 0) Kokkos::atomic_inc(&unresolved());
                }
            });
    } else {
        Kokkos::parallel_for(
            "tet_mesh::emit", Range(exec, 0, slots), KOKKOS_LAMBDA(int s) {
                const int g = detail::bisect(ring_start, faces, s), i = owner(g), j = neighbour(g), k = length(g),
                          m = s - ring_start(g);
                const long long base = face_ring(g);
                const int p = rings(base + m), q = rings(base + detail::after(m, k));
                if (emits(j, p, q)) {
                    int e = first_tet(g);
                    for (int r = 0; r < m; ++r) e += emits(j, rings(base + r), rings(base + r + 1));
                    vertex(e, 0) = i;
                    vertex(e, 1) = j;
                    vertex(e, 2) = p;
                    vertex(e, 3) = q;
                    ring(s) = e;
                    tet_slot(e) = s;
                    return;
                }
                int v[4] = {i, j, p, q};
                for (int c = 1; c < 4; ++c)
                    for (int b = c; b > 0 && v[b - 1] > v[b]; --b) Kokkos::kokkos_swap(v[b - 1], v[b]);
                int id = -1;
                if (incremental && !dirty(i)) {
                    id = old_ring(s - slot_start(i) + old_slot_start(i));
                    if (id >= 0) id += tet_start(v[0]) - old_tet_start(v[0]);
                } else {
                    long long at;
                    int kh, before_slots;
                    const detail::CellBlock c = block(v[0]);
                    const int f = detail::find_face(rings, c.ring, c.faces, v[1], at, kh, before_slots);
                    if (f >= 0) {
                        id = first_tet(c.face + f);
                        for (int r = 0;; ++r) {
                            if (r == kh) {
                                id = -1;
                                break;
                            }
                            const int u = rings(at + r), w = rings(at + detail::after(r, kh));
                            const bool emitted = emits(v[1], u, w);
                            if (emitted && ((u == v[2] && w == v[3]) || (u == v[3] && w == v[2]))) break;
                            id += emitted;
                        }
                    } else {
                        id = -1;
                    }
                }
                ring(s) = id;
                if (id < 0) Kokkos::atomic_inc(&unresolved());
            });
    }

    // Neighbours across edge i-j's ring and across the other two triangles (clean cells keep renumbered adjacency).
    // On a host a thread per face walks its tetrahedra; on a device a thread per tetrahedron finds its face by bisection.
    const auto redone = a.redone;
    if constexpr (host) {
        Kokkos::parallel_for(
            "tet_mesh::adjacency", Range(exec, 0, faces), KOKKOS_LAMBDA(int g) {
                const int end = g + 1 < faces ? first_tet(g + 1) : tets;
                const int k = length(g), base = ring_start(g);
                for (int e = first_tet(g); e < end; ++e) {
                    const int s = tet_slot(e), m = s - base;
                    const int next = ring(base + detail::after(m, k)), prior = ring(base + (m == 0 ? k : m) - 1);
                    adjacent(e, 2) = next;
                    adjacent(e, 3) = prior;
                    int missing = next < 0 || prior < 0;
                    const int v[4] = {vertex(e, 0), vertex(e, 1), vertex(e, 2), vertex(e, 3)};
                    const bool again = !incremental || dirty(v[0]) || dirty(v[1]);
                    if (incremental) redone(e) = again;
                    for (int drop = 0; drop < 2; ++drop) {
                        int other = -1;
                        if (!again) {
                            other = old_adjacent(e - tet_start(v[0]) + old_tet_start(v[0]), drop);
                            if (other >= 0) {
                                const int c = old_vertex(other, 0);
                                other += tet_start(c) - old_tet_start(c);
                            }
                        } else {
                            int tri[3];
                            sorted_face(v, drop, tri);
                            long long at;
                            int kh, before_slots;
                            const detail::CellBlock c = block(tri[0]);
                            if (detail::find_face(rings, c.ring, c.faces, tri[1], at, kh, before_slots) >= 0)
                                for (int r = 0; r < kh; ++r)
                                    if (rings(at + r) == tri[2]) {
                                        // Tetrahedra at slots r - 1 and r share this triangle.
                                        const int first = c.slot + before_slots;
                                        const int before = ring(first + (r == 0 ? kh : r) - 1), after = ring(first + r);
                                        other = before == e ? after : before;
                                        break;
                                    }
                        }
                        adjacent(e, drop) = other;
                        missing += other < 0;
                    }
                    if (missing) Kokkos::atomic_add(&unresolved(), missing);
                }
            });
    } else {
        Kokkos::parallel_for(
            "tet_mesh::adjacency", Range(exec, 0, tets), KOKKOS_LAMBDA(int e) {
                const int s = tet_slot(e), g = detail::bisect(ring_start, faces, s), k = length(g),
                          base = ring_start(g), m = s - base;
                const int next = ring(base + detail::after(m, k)), prior = ring(base + (m == 0 ? k : m) - 1);
                adjacent(e, 2) = next;
                adjacent(e, 3) = prior;
                int missing = next < 0 || prior < 0;
                const int v[4] = {vertex(e, 0), vertex(e, 1), vertex(e, 2), vertex(e, 3)};
                const bool again = !incremental || dirty(v[0]) || dirty(v[1]);
                if (incremental) redone(e) = again;
                for (int drop = 0; drop < 2; ++drop) {
                    int other = -1;
                    if (!again) {
                        other = old_adjacent(e - tet_start(v[0]) + old_tet_start(v[0]), drop);
                        if (other >= 0) {
                            const int c = old_vertex(other, 0);
                            other += tet_start(c) - old_tet_start(c);
                        }
                    } else {
                        int tri[3];
                        sorted_face(v, drop, tri);
                        long long at;
                        int kh, before_slots;
                        const detail::CellBlock c = block(tri[0]);
                        if (detail::find_face(rings, c.ring, c.faces, tri[1], at, kh, before_slots) >= 0)
                            for (int r = 0; r < kh; ++r)
                                if (rings(at + r) == tri[2]) {
                                    // Tetrahedra at slots r - 1 and r share this triangle.
                                    const int first = c.slot + before_slots;
                                    const int before = ring(first + (r == 0 ? kh : r) - 1), after = ring(first + r);
                                    other = before == e ? after : before;
                                    break;
                                }
                    }
                    adjacent(e, drop) = other;
                    missing += other < 0;
                }
                if (missing) Kokkos::atomic_add(&unresolved(), missing);
            });
    }
}

// Zeroed circumcentres and edge bits for the tetrahedra of an assemble, from its storage. Used by: assemble,
// tet_start::build.
template <class ExecSpace>
void allocate_centres(const ExecSpace& exec, Mesh<typename ExecSpace::memory_space>& mesh,
                      Assembly<typename ExecSpace::memory_space>& a) {
    const auto tets = mesh.vertex.extent(0);
    mesh.centre = detail::take(a.store.centre, tets, "tet_centre");
    mesh.edges = detail::take(a.store.edges, tets, "tet_edges");
    Kokkos::deep_copy(exec, mesh.centre, 0.0);
    Kokkos::deep_copy(exec, mesh.edges, std::uint8_t(0));
}

// A full assemble with zeroed centres and edge bits, returning the number of ring slots or adjacencies not resolved
// (one host synchronisation). Used by: from_rings.
template <class ExecSpace>
int assemble(const ExecSpace& exec, const shell_voronoi::Cells<typename ExecSpace::memory_space>& cells,
             Mesh<typename ExecSpace::memory_space>& mesh,
             Kokkos::View<int*, typename ExecSpace::memory_space>& face_start) {
    Assembly<typename ExecSpace::memory_space> a;
    assemble(exec, cells, mesh, a);
    allocate_centres(exec, mesh, a);
    face_start = a.face_start;
    int unresolved = 0;
    Kokkos::deep_copy(exec, unresolved, a.unresolved);
    exec.fence();
    return unresolved;
}

// After assemble, on a mesh that passed tet_start::check: every edge is represented by the lowest-numbered
// tetrahedron around it. From the tetrahedra alone: two faces of one pair in a rounded cell gave two (#48).
// Used by: tet_start::build, from_rings.
template <class ExecSpace>
void represent(const ExecSpace& exec, const Mesh<typename ExecSpace::memory_space>& mesh) {
    const auto edges = mesh.edges;
    Kokkos::parallel_for(
        "tet_mesh::represent", Kokkos::RangePolicy<ExecSpace>(exec, 0, static_cast<int>(mesh.vertex.extent(0))),
        KOKKOS_LAMBDA(int e) {
            int bits = 0;
            for (int k = 0; k < 6; ++k) {
                int ka, kb;
                edge_ends(k, ka, kb);
                const int a = mesh.vertex(e, ka), b = mesh.vertex(e, kb);
                // Walk until a lower tetrahedron: most walks stop after a step or two.
                int current = e, before = -1;
                for (int steps = 0; steps < max_ring_length; ++steps) {
                    const int next = next_around_edge(mesh, current, before, a, b);
                    if (next < 0 || next == e) {
                        bits |= 1 << k;
                        break;
                    }
                    if (next < e) break;
                    before = current;
                    current = next;
                }
            }
            edges(e) = static_cast<std::uint8_t>(bits);
        });
    exec.fence();  // the caller drops views next
}

// assemble, then represent if it resolved everything; returns assemble's unresolved count.
template <class ExecSpace>
int from_rings(const ExecSpace& exec, const shell_voronoi::Cells<typename ExecSpace::memory_space>& cells,
               Mesh<typename ExecSpace::memory_space>& mesh) {
    Kokkos::View<int*, typename ExecSpace::memory_space> face_start;
    const int unresolved = assemble(exec, cells, mesh, face_start);
    if (unresolved == 0) represent(exec, mesh);
    return unresolved;
}

// The new number of each face of the last update, or -1 if it has none: table(g) when a table is given (faces by
// owner), else -1 for the faces `gone`, g below `faces`, moved(g - faces) above. Used by: update_cells, number_by_owner.
template <class MemorySpace>
struct Renumber {
    using Borrowed = Kokkos::View<int*, MemorySpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    Borrowed table, moved;
    Kokkos::View<char*, MemorySpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> gone;
    int faces = 0;
    KOKKOS_INLINE_FUNCTION int operator()(int g) const {
        if (table.data()) return table(g);
        if (gone(g)) return -1;
        return g < faces ? g : moved(g - faces);
    }
};

// Face numbers and rings kept from step to step: face of the rank-th edge of numbered(t) is ids(start(t) + rank), its
// ring pool[ring_start(f), + ring_length(f)). Two pools, the spare is scratch (update_face_rings, update_cells, hydro).
// Used by: Mesh<3>::rebuild (make_face_rings), Mesh::geometry, Mesh::scratch.
template <class MemorySpace>
struct FaceRings {
    using Ints = Kokkos::View<int*, MemorySpace>;
    using Borrowed = Kokkos::View<int*, MemorySpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    Ints start, ring_start, ring_length, pool[2];
    Ints owner, neighbour;
    Ints ids;                                           // face numbers, a block per tetrahedron
    Kokkos::View<std::uint8_t*, MemorySpace> numbered;  // edge bits each block numbers
    Ints counts;                                        // device counters of the renumbering (detail::renumber)
    Kokkos::View<char*, MemorySpace> cub_temp;          // CUB's temporary storage (detail::select_flagged)
    Borrowed dirty;                                     // faces to walk this step, in the spare pool
    Kokkos::View<int, MemorySpace> listed;              // their number
    Kokkos::View<int, MemorySpace> appended;            // ring entries they appended to the pool
    int faces = -1;       // -1: none yet, every face is walked
    int in_use = 0;       // pool[in_use] holds the rings
    int used = 0;         // its entries in use, superseded rings included
    int ids_used = 0;     // entries of ids in use, superseded blocks included
    bool ids_identity = false;  // ids(s) == s (number_slots): lookups skip ids
    int tets = 0;         // tetrahedra numbered by the last update
    int dirty_count = 0;  // entries of `dirty`
    // Whether `renumber` maps the faces of the last update but one (`renumbered` of them) to the last update's; it
    // and `dirty` are the first `kept_ints` ints of the spare pool.
    bool renumber_valid = false;
    int renumbered = 0;
    std::size_t kept_ints = 0, tail_pinned_ints = 0;
    Renumber<MemorySpace> renumber;
};

// An empty FaceRings sized for `tets` tetrahedra, `faces` faces and `entries` ring entries (both pools).
// Used by: Mesh<3>::rebuild (voronoi_mesh.hpp).
template <class MemorySpace>
FaceRings<MemorySpace> make_face_rings(int tets, int faces, int entries) {
    using Ints = Kokkos::View<int*, MemorySpace>;
    FaceRings<MemorySpace> r;
    r.start = Ints("face_rings_start", tets + 1);
    r.numbered = Kokkos::View<std::uint8_t*, MemorySpace>("face_rings_numbered", tets);
    r.ring_start = Ints("face_rings_ring_start", faces);
    r.ring_length = Ints("face_rings_ring_length", faces);
    for (int b = 0; b < 2; ++b)
        r.pool[b] = Ints(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string("face_rings_pool")), entries);
    r.owner = Ints("face_rings_owner", faces);
    r.neighbour = Ints("face_rings_neighbour", faces);
    r.ids = Ints(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string("face_rings_ids")), faces + faces / 4);
    r.counts = Ints("face_rings_counts", 8);
    r.listed = Kokkos::View<int, MemorySpace>("face_rings_listed");
    r.appended = Kokkos::View<int, MemorySpace>("face_rings_appended");
    return r;
}

// The spare pool with room for `ints` usable ints below any pinned tail (`rings.tail_pinned_ints`): grown if smaller,
// keeping both its first `rings.kept_ints` ints and its last `rings.tail_pinned_ints` ints intact at the new end.
template <class MemorySpace>
void grow_spare(FaceRings<MemorySpace>& rings, std::size_t ints) {
    auto& spare = rings.pool[1 - rings.in_use];
    const std::size_t tail = rings.tail_pinned_ints, want = ints + tail;
    if (spare.extent(0) >= want) return;
    const std::size_t new_cap = want + want / 64;
    const std::size_t kept = Kokkos::min(rings.kept_ints, spare.extent(0));
    using Ints = typename FaceRings<MemorySpace>::Ints;
    if (kept == 0 && tail == 0) {
        spare = Ints();
        spare = Ints(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string("face_rings_pool")), new_cap);
        rings.renumber.table = {};
        rings.renumber.moved = {};
        rings.renumber.gone = {};
        rings.dirty = {};
        return;
    }
    const Ints grown(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string("face_rings_pool")), new_cap);
    if (kept > 0)
        Kokkos::deep_copy(Kokkos::subview(grown, std::make_pair(std::size_t(0), kept)),
                          Kokkos::subview(spare, std::make_pair(std::size_t(0), kept)));
    if (tail > 0 && spare.extent(0) >= tail)
        Kokkos::deep_copy(Kokkos::subview(grown, std::make_pair(grown.extent(0) - tail, grown.extent(0))),
                          Kokkos::subview(spare, std::make_pair(spare.extent(0) - tail, spare.extent(0))));
    const int* from = spare.data();
    int* to = grown.data();
    auto moved = [&](auto& v) {
        using V = std::remove_reference_t<decltype(v)>;
        using T = typename V::value_type;
        const auto* at = reinterpret_cast<const int*>(v.data());
        if (at >= from && at < from + spare.extent(0))  // views elsewhere (a table by owner) stay
            v = V(reinterpret_cast<T*>(reinterpret_cast<char*>(to) +
                                       (reinterpret_cast<const char*>(v.data()) - reinterpret_cast<const char*>(from))),
                  v.extent(0));
    };
    moved(rings.renumber.table);
    moved(rings.renumber.moved);
    moved(rings.renumber.gone);
    moved(rings.dirty);
    spare = grown;
}

// The face of edge i-j (particles of tetrahedron t) and its representative, by walking around the edge. Returns -1 if
// the walk does not reach it, or first meets a touched tetrahedron numbered below t (touched(u) != 0), which finds the
// face itself. Used by: update_face_rings.
template <class M, class Rings, class Touched>
KOKKOS_INLINE_FUNCTION int edge_face(const M& m, const Rings& rings, const Touched& touched, int t, int i, int j,
                                     int& representative) {
    for (int current = t, before = -1, steps = 0; steps < max_ring_length; ++steps) {
        const int bits = m.edges(current);
        const int a = position(m, current, i), b = position(m, current, j);
        if (a < 0 || b < 0) return -1;
        const int bit = 1 << edge_index(a, b);
        if (bits & bit) {
            representative = current;
            const int s =
                rings.start(current) + Kokkos::Experimental::popcount_builtin(static_cast<unsigned>(bits & (bit - 1)));
            return rings.ids.data() ? rings.ids(s) : s;
        }
        if (current < t && touched(current)) return -1;
        const int next = next_around_edge(m, current, before, i, j);
        if (next < 0 || next == t) return -1;
        before = current;
        current = next;
    }
    return -1;
}

namespace detail {
// The face numbers of tetrahedra, ids(start(t) + rank) (see FaceRings), for edge_face; no ids: start(t) + rank.
template <class Ints>
struct FaceIds {
    Ints start, ids;
};

// The owner and neighbour of the edge of rank `rank` among `bits` of tetrahedron t.
template <class M>
KOKKOS_INLINE_FUNCTION void edge_pair(const M& m, int t, int bits, int rank, int& i, int& j) {
    for (int r = 0; r < rank; ++r) bits &= bits - 1;
    int ka, kb;
    edge_ends(Kokkos::Experimental::countr_zero_builtin(static_cast<unsigned>(bits)), ka, kb);
    i = m.vertex(t, ka);
    j = m.vertex(t, kb);
    if (i > j) Kokkos::kokkos_swap(i, j);
}

// A new face f, edge `rank` of t's `bits`: its pair, no ring yet (dirty_faces lists it), and its representative
// (ring_length ~t, until append_rings). Used by: renumber.
template <class M, class Ints>
KOKKOS_INLINE_FUNCTION void new_face(const M& m, const Ints& owner, const Ints& neighbour, const Ints& ring_start,
                                     const Ints& ring_length, int t, int bits, int rank, int f) {
    int i, j;
    edge_pair(m, t, bits, rank, i, j);
    owner(f) = i;
    neighbour(f) = j;
    ring_start(f) = 0;
    ring_length(f) = ~t;
}

// Moves the live blocks of `ids` (numbered bits; a growing tetrahedron's are its old ones) to its front through `room`
// (rings.faces ints), with room for `added` more. Used by: renumber.
template <class ExecSpace>
void compact_ids(const ExecSpace& exec, FaceRings<typename ExecSpace::memory_space>& rings, int count, int added,
                 int* room) {
    using Borrowed = typename FaceRings<typename ExecSpace::memory_space>::Borrowed;
    const auto start = rings.start, ids = rings.ids;
    const auto numbered = rings.numbered;
    const Borrowed to(room, rings.faces);
    int live = 0;
    Kokkos::parallel_scan(
        "tet_mesh::face_ids_compact", Kokkos::RangePolicy<ExecSpace>(exec, 0, count),
        KOKKOS_LAMBDA(int t, int& sum, bool final) {
            const int has = Kokkos::Experimental::popcount_builtin(static_cast<unsigned>(numbered(t)));
            if (final && has > 0) {
                for (int r = 0; r < has; ++r) to(sum + r) = ids(start(t) + r);
                start(t) = sum;
            }
            sum += has;
        },
        live);
    const std::size_t want = static_cast<std::size_t>(live) + added;
    if (rings.ids.extent(0) < want + want / 8) Kokkos::realloc(Kokkos::WithoutInitializing, rings.ids, want + want / 4);
    Kokkos::deep_copy(exec, Kokkos::subview(rings.ids, std::make_pair(0, live)),
                      Kokkos::subview(to, std::make_pair(0, live)));
    rings.ids_used = live;
}

// Number every face from the edge bits (a build or after a re-sort): face start(t) + rank, its ring to be walked
// (ring_start ~t, ring_length the walk's steps). Writes at most the face capacity; returns the number of faces.
// Used by: update_face_rings.
template <class ExecSpace>
int number_faces(const ExecSpace& exec, const Mesh<typename ExecSpace::memory_space>& mesh, int count,
                 const FaceRings<typename ExecSpace::memory_space>& rings) {
    using Range = Kokkos::RangePolicy<ExecSpace>;
    const auto edges = mesh.edges;
    const auto start = rings.start;
    const auto all_ring_start = rings.ring_start, all_ring_length = rings.ring_length;
    const auto owner = rings.owner, neighbour = rings.neighbour;
    const int face_capacity = static_cast<int>(owner.extent(0));
    int faces = 0;
    Kokkos::parallel_scan(
        "tet_mesh::face_numbers", Range(exec, 0, count),
        KOKKOS_LAMBDA(int t, int& sum, bool final) {
            int bits = edges(t);
            const int first = sum;
            sum += Kokkos::Experimental::popcount_builtin(static_cast<unsigned>(bits));
            if (!final) return;
            start(t) = first;
            if (t == count - 1) start(count) = sum;
            for (int f = first; bits && f < face_capacity; ++f, bits &= bits - 1) {
                int ka, kb;
                edge_ends(Kokkos::Experimental::countr_zero_builtin(static_cast<unsigned>(bits)), ka, kb);
                int i = mesh.vertex(t, ka), j = mesh.vertex(t, kb);
                if (i > j) Kokkos::kokkos_swap(i, j);
                owner(f) = i;
                neighbour(f) = j;
                all_ring_start(f) = ~t;
                all_ring_length(f) = walk_edge(mesh, t, i, j);
            }
        },
        faces);
    return faces;
}

// Face numbers in slot order after number_faces or renumber_all: face start(t) + rank is ids(start(t) + rank), each
// tetrahedron numbers its bits, the slots past the count none (a re-sort drops slots). Used by: update_face_rings.
template <class ExecSpace>
void number_slots(const ExecSpace& exec, const Mesh<typename ExecSpace::memory_space>& mesh, int count, int faces,
                  FaceRings<typename ExecSpace::memory_space>& rings) {
    if (static_cast<int>(rings.ids.extent(0)) < faces + faces / 8)
        Kokkos::realloc(Kokkos::WithoutInitializing, rings.ids, faces + faces / 4);
    if (static_cast<int>(rings.numbered.extent(0)) < count)
        Kokkos::realloc(Kokkos::WithoutInitializing, rings.numbered, count + count / 32);
    const auto ids = rings.ids;
    const auto numbered = rings.numbered, edges = mesh.edges;
    const int slots = static_cast<int>(numbered.extent(0));
    Kokkos::parallel_for(
        "tet_mesh::face_ids", Kokkos::RangePolicy<ExecSpace>(exec, 0, Kokkos::max(slots, faces)), KOKKOS_LAMBDA(int s) {
            if (s < faces) ids(s) = s;
            if (s < slots) numbered(s) = s < count ? edges(s) : 0;
        });
    rings.ids_used = faces;
    rings.ids_identity = true;
}

// Every face in slot order (defined below; renumber falls back to it).
template <class ExecSpace>
int renumber_all(const ExecSpace& exec, const Mesh<typename ExecSpace::memory_space>& mesh, int count,
                 const Kokkos::View<char*, typename ExecSpace::memory_space>& touched,
                 FaceRings<typename ExecSpace::memory_space>& rings);

// Running sums of renumber's scan over the touched slots.
struct Offsets {
    int released = 0, added = 0, growing = 0, placed = 0;
    KOKKOS_INLINE_FUNCTION Offsets& operator+=(const Offsets& o) {
        released += o.released;
        added += o.added;
        growing += o.growing;
        placed += o.placed;
        return *this;
    }
};

// Counters of renumber, in FaceRings::counts.
namespace face_count {
constexpr int low = 0, moved = 1, selected = 7;
}

// The slots t < count with flag(t) set, in slot order, into `all` (room for count), the first out.extent(0) also into
// `out`; returns how many. CUB's select on CUDA (a tenth of a Kokkos scan's time); -1 elsewhere: the caller scans.
template <class ExecSpace, class Flags, class Ints>
int select_flagged(const ExecSpace& exec, const Flags& flag, int count, const Ints& all, const Ints& out,
                   FaceRings<typename ExecSpace::memory_space>& rings) {
#if defined(KOKKOS_ENABLE_CUDA)
    if constexpr (std::is_same_v<ExecSpace, Kokkos::Cuda>) {
        int* selected = rings.counts.data() + face_count::selected;
        const thrust::counting_iterator<int> slot(0);
        std::size_t bytes = 0;
        cub::DeviceSelect::Flagged(nullptr, bytes, slot, flag.data(), all.data(), selected, count, exec.cuda_stream());
        if (rings.cub_temp.extent(0) < bytes)
            Kokkos::realloc(Kokkos::WithoutInitializing, rings.cub_temp, bytes + bytes / 4);
        bytes = rings.cub_temp.extent(0);
        cub::DeviceSelect::Flagged(rings.cub_temp.data(), bytes, slot, flag.data(), all.data(), selected, count,
                                   exec.cuda_stream());
        int found = 0;
        Kokkos::deep_copy(exec, Kokkos::View<int, Kokkos::HostSpace>(&found),
                          Kokkos::subview(rings.counts, face_count::selected));
        exec.fence();
        const int copied = Kokkos::min(found, static_cast<int>(out.extent(0)));
        Kokkos::deep_copy(exec, Kokkos::subview(out, std::make_pair(0, copied)),
                          Kokkos::subview(all, std::make_pair(0, copied)));
        return found;
    }
#elif defined(KOKKOS_ENABLE_HIP)
    if constexpr (std::is_same_v<ExecSpace, Kokkos::HIP>) {
        int* selected = rings.counts.data() + face_count::selected;
        const rocprim::counting_iterator<int> slot(0);
        std::size_t bytes = 0;
        (void)hipcub::DeviceSelect::Flagged(nullptr, bytes, slot, flag.data(), all.data(), selected, count, exec.hip_stream());
        if (rings.cub_temp.extent(0) < bytes)
            Kokkos::realloc(Kokkos::WithoutInitializing, rings.cub_temp, bytes + bytes / 4);
        bytes = rings.cub_temp.extent(0);
        (void)hipcub::DeviceSelect::Flagged(rings.cub_temp.data(), bytes, slot, flag.data(), all.data(), selected, count,
                                            exec.hip_stream());
        int found = 0;
        Kokkos::deep_copy(exec, Kokkos::View<int, Kokkos::HostSpace>(&found),
                          Kokkos::subview(rings.counts, face_count::selected));
        exec.fence();
        const int copied = Kokkos::min(found, static_cast<int>(out.extent(0)));
        Kokkos::deep_copy(exec, Kokkos::subview(out, std::make_pair(0, copied)),
                          Kokkos::subview(all, std::make_pair(0, copied)));
        return found;
    }
#endif
    (void)exec, (void)flag, (void)count, (void)all, (void)out, (void)rings;
    return -1;
}

// Faces of touched tetrahedra get new numbers (one with no more faces than before reuses its own), the others keep
// theirs; freed numbers below the new count take new faces, then faces from above it. Sets the new faces' pairs and
// rings.renumber; returns the face count. Used by: update_face_rings.
template <class ExecSpace>
int renumber(const ExecSpace& exec, const Mesh<typename ExecSpace::memory_space>& mesh, int count,
             const Kokkos::View<char*, typename ExecSpace::memory_space>& touched,
             FaceRings<typename ExecSpace::memory_space>& rings) {
    using Memory = typename ExecSpace::memory_space;
    using Range = Kokkos::RangePolicy<ExecSpace>;
    using Borrowed = typename FaceRings<Memory>::Borrowed;
    namespace c = face_count;
    const int old_faces = rings.faces;
    // The spare pool: gone flags, then (from `temps`) the freed numbers, those below the new count, the touched slots,
    // their offsets, the growing ones with their first new face and block; the moved table and the dirty list later
    // take the room after the flags.
    const std::size_t flags = (static_cast<std::size_t>(old_faces) + 3) / 4, temps = flags + old_faces;
    // Room for count/8 touched slots (more: renumber_all); a slot frees at most 6 numbers.
    const int cap = count / 8 + 1024, freeable = static_cast<int>(Kokkos::min<long long>(old_faces, 6LL * cap));
    const std::size_t need =
        temps + 2 * static_cast<std::size_t>(freeable) + 5 * static_cast<std::size_t>(cap) + old_faces;
    grow_spare(rings, need);
    auto& spare = rings.pool[1 - rings.in_use];
    int* at = spare.data();
    const Kokkos::View<char*, Memory, Kokkos::MemoryTraits<Kokkos::Unmanaged>> gone(reinterpret_cast<char*>(at),
                                                                                    old_faces);
    int* temp = at + temps;
    const Borrowed released(temp, freeable), low(temp + freeable, freeable), slots(temp + 2 * freeable, cap),
        offset(temp + 2 * freeable + cap, cap), fresh(temp + 2 * freeable + 2 * cap, cap),
        first(temp + 2 * freeable + 3 * cap, cap), block(temp + 2 * freeable + 4 * cap, cap);
    int* room = temp + 2 * freeable + 5 * cap;  // compact_ids
    Kokkos::deep_copy(exec, gone, char(0));
    Kokkos::deep_copy(exec, rings.counts, 0);
    if (static_cast<int>(rings.start.extent(0)) < count + 1) Kokkos::resize(rings.start, count + 1 + count / 32);
    if (static_cast<int>(rings.numbered.extent(0)) < count) Kokkos::resize(rings.numbered, count + count / 32);
    const auto start = rings.start, ids = rings.ids, counts = rings.counts;
    const auto numbered = rings.numbered, edges = mesh.edges;
    const auto owner = rings.owner, neighbour = rings.neighbour;
    const auto ring_start = rings.ring_start, ring_length = rings.ring_length;
    // The touched slots in slot order, then per slot by a scan (no atomics, slot order): where its freed numbers go,
    // and for one with more faces than before its place among the growing, its first new face and its block.
    int listed_slots = -1;
    if (count <= old_faces)  // faces = cells + live tetrahedra: the room holds every slot
        listed_slots = select_flagged(exec, touched, count, Borrowed(room, count), slots, rings);
    if (listed_slots < 0) {
        listed_slots = 0;
        Kokkos::parallel_scan(
            "tet_mesh::face_touched", Range(exec, 0, count),
            KOKKOS_LAMBDA(int t, int& sum, bool final) {
                if (!touched(t)) return;
                if (final && sum < cap) slots(sum) = t;
                ++sum;
            },
            listed_slots);
    }
    if (listed_slots > cap) return renumber_all(exec, mesh, count, touched, rings);
    Offsets total;
    Kokkos::parallel_scan(
        "tet_mesh::face_offsets", Range(exec, 0, listed_slots),
        KOKKOS_LAMBDA(int k, Offsets& sum, bool final) {
            const int t = slots(k);
            const int had = Kokkos::Experimental::popcount_builtin(static_cast<unsigned>(numbered(t)));
            const int has = Kokkos::Experimental::popcount_builtin(static_cast<unsigned>(edges(t)));
            if (final) {
                offset(k) = sum.released;
                if (has > had) {
                    fresh(sum.growing) = t;
                    first(sum.growing) = sum.added;
                    block(sum.growing) = sum.placed;
                }
            }
            if (has > had) {
                ++sum.growing;
                sum.added += has - had;
                sum.placed += has;
            } else {
                sum.released += had - has;
            }
        },
        total);
    Kokkos::parallel_for(
        "tet_mesh::face_release", Range(exec, 0, 6 * listed_slots), KOKKOS_LAMBDA(int e) {
            const int k = e / 6, r = e % 6, t = slots(k);
            const int had = Kokkos::Experimental::popcount_builtin(static_cast<unsigned>(numbered(t)));
            const int has = Kokkos::Experimental::popcount_builtin(static_cast<unsigned>(edges(t)));
            if (r >= had) return;
            const int g = ids(start(t) + r);
            gone(g) = 1;
            if (r < has) {  // its own number, for its edge of the same rank
                new_face(mesh, owner, neighbour, ring_start, ring_length, t, edges(t), r, g);
            } else {
                owner(g) = -1;
                released(offset(k) + r - has) = g;
            }
        });
    const int freed = total.released, added = total.added, growing = total.growing, placed = total.placed;
    const int faces = old_faces + added - freed;
    if (faces > static_cast<int>(owner.extent(0))) {
        const int capacity = faces + faces / 32;
        for (auto* v : {&rings.owner, &rings.neighbour, &rings.ring_start, &rings.ring_length})
            Kokkos::resize(*v, capacity);
    }
    Kokkos::parallel_for(
        "tet_mesh::face_numbered", Range(exec, 0, listed_slots), KOKKOS_LAMBDA(int k) {
            const int t = slots(k), bits = edges(t);
            if (Kokkos::Experimental::popcount_builtin(static_cast<unsigned>(bits)) <=
                Kokkos::Experimental::popcount_builtin(static_cast<unsigned>(numbered(t))))
                numbered(t) = bits;
        });
    if (rings.ids_used + placed > static_cast<int>(ids.extent(0))) compact_ids(exec, rings, count, placed, room);
    const auto all_owner = rings.owner, all_neighbour = rings.neighbour;
    const auto all_ring_start = rings.ring_start, all_ring_length = rings.ring_length;
    const auto all_ids = rings.ids;
    const int base = rings.ids_used;
    // New faces take the freed numbers below the new count in slot order (nearby slots, nearby numbers).
    Kokkos::parallel_scan(
        "tet_mesh::face_low", Range(exec, 0, freed), KOKKOS_LAMBDA(int r, int& sum, bool final) {
            const bool below = released(r) < faces;
            if (final && below) low(sum) = released(r);
            sum += below;
            if (final && r == freed - 1) counts(c::low) = sum;
        });
    Kokkos::parallel_for(
        "tet_mesh::face_assign", Range(exec, 0, growing), KOKKOS_LAMBDA(int s) {
            const int t = fresh(s), bits = edges(t), lows = counts(c::low), at = base + block(s);
            const int had = Kokkos::Experimental::popcount_builtin(static_cast<unsigned>(numbered(t)));
            const int has = Kokkos::Experimental::popcount_builtin(static_cast<unsigned>(bits));
            for (int r = 0; r < had; ++r) all_ids(at + r) = all_ids(start(t) + r);
            for (int r = had; r < has; ++r) {
                const int a = first(s) + r - had, f = a < lows ? low(a) : old_faces + a - lows;
                all_ids(at + r) = f;
                new_face(mesh, all_owner, all_neighbour, all_ring_start, all_ring_length, t, bits, r, f);
            }
            start(t) = at;
            numbered(t) = bits;
        });
    rings.ids_used = base + placed;
    // Faces above the new count fill the freed numbers below it that new faces left.
    const std::size_t moves = faces < old_faces ? static_cast<std::size_t>(old_faces - faces) : 0;
    const Borrowed moved(at + flags, moves);
    if (moves > 0) {
        const auto pool = rings.pool[rings.in_use];
        Kokkos::parallel_for(
            "tet_mesh::face_move", Range(exec, faces, old_faces), KOKKOS_LAMBDA(int g) {
                if (all_owner(g) < 0) return;
                const int to = low(added + claim(&counts(c::moved), 1));
                const int i = all_owner(g), j = all_neighbour(g), begin = all_ring_start(g),
                          length = all_ring_length(g);
                all_owner(to) = i;
                all_neighbour(to) = j;
                all_ring_start(to) = begin;
                all_ring_length(to) = length;
                moved(g - faces) = to;
                // Its number's place: in its representative, the new face's own or a kept face's untouched one.
                auto place = [&](int u) {
                    const int a = position(mesh, u, i), b = position(mesh, u, j);
                    if (a < 0 || b < 0) return false;
                    const int bit = 1 << edge_index(a, b), bits = edges(u);
                    if (!(bits & bit)) return false;
                    all_ids(start(u) +
                            Kokkos::Experimental::popcount_builtin(static_cast<unsigned>(bits & (bit - 1)))) = to;
                    return true;
                };
                if (length < 0) {
                    place(~length);
                    return;
                }
                for (int m = begin; m < begin + length; ++m)
                    if (!touched(pool(m)) && place(pool(m))) return;
            });
    }
    rings.renumber = {Borrowed(), moved, gone, faces};
    rings.ids_identity = false;
    rings.kept_ints = flags + moves;
    return faces;
}

// Renumbers every face in slot order (start(t) + rank), as a build does, keeping the rings of faces whose representative
// is not touched: cheaper than renumber when many tetrahedra are, and it restores the order. Sets rings.renumber to
// a table; returns the face count. Used by: update_face_rings.
template <class ExecSpace>
int renumber_all(const ExecSpace& exec, const Mesh<typename ExecSpace::memory_space>& mesh, int count,
                 const Kokkos::View<char*, typename ExecSpace::memory_space>& touched,
                 FaceRings<typename ExecSpace::memory_space>& rings) {
    using Range = Kokkos::RangePolicy<ExecSpace>;
    using Borrowed = typename FaceRings<typename ExecSpace::memory_space>::Borrowed;
    // The spare pool: the renumbering table, then the last numbers (start of each tetrahedron, rings of each face).
    const std::size_t table = static_cast<std::size_t>(rings.faces), tets = static_cast<std::size_t>(rings.tets) + 1;
    grow_spare(rings, 3 * table + tets);
    auto& spare = rings.pool[1 - rings.in_use];
    int* at = spare.data();
    const Borrowed renumber(at, table), old_start(at + table, tets), old_ring_start(at + table + tets, table),
        old_ring_length(at + 2 * table + tets, table);
    Kokkos::deep_copy(exec, old_start, Kokkos::subview(rings.start, std::make_pair(std::size_t(0), tets)));
    Kokkos::deep_copy(exec, old_ring_start, Kokkos::subview(rings.ring_start, std::make_pair(std::size_t(0), table)));
    Kokkos::deep_copy(exec, old_ring_length, Kokkos::subview(rings.ring_length, std::make_pair(std::size_t(0), table)));
    if (static_cast<int>(rings.start.extent(0)) < count + 1) Kokkos::resize(rings.start, count + 1 + count / 32);
    const int old_tets = rings.tets;
    auto number = [&] {
        const auto edges = mesh.edges, numbered = rings.numbered;
        const auto ids = rings.ids, start = rings.start;
        const auto owner = rings.owner, neighbour = rings.neighbour;
        const auto ring_start = rings.ring_start, ring_length = rings.ring_length;
        const int capacity = static_cast<int>(owner.extent(0));
        int faces = 0;
        Kokkos::parallel_scan(
            "tet_mesh::face_numbers", Range(exec, 0, count),
            KOKKOS_LAMBDA(int t, int& sum, bool final) {
                int bits = edges(t);
                const int first = sum;
                sum += Kokkos::Experimental::popcount_builtin(static_cast<unsigned>(bits));
                if (!final) return;
                start(t) = first;
                const bool kept = !touched(t);
                // The faces of a touched tetrahedron's last contents have no new number.
                if (!kept && t < old_tets)
                    for (int r = 0; r < Kokkos::Experimental::popcount_builtin(static_cast<unsigned>(numbered(t))); ++r)
                        renumber(ids(old_start(t) + r)) = -1;
                for (int f = first, rank = 0; bits && f < capacity; ++f, ++rank, bits &= bits - 1) {
                    int ka, kb;
                    edge_ends(Kokkos::Experimental::countr_zero_builtin(static_cast<unsigned>(bits)), ka, kb);
                    int i = mesh.vertex(t, ka), j = mesh.vertex(t, kb);
                    if (i > j) Kokkos::kokkos_swap(i, j);
                    owner(f) = i;
                    neighbour(f) = j;
                    if (kept) {
                        const int was = ids(old_start(t) + rank);
                        ring_start(f) = old_ring_start(was);
                        ring_length(f) = old_ring_length(was);
                        renumber(was) = f;
                    } else {
                        ring_start(f) = 0;  // dirty_faces walks it; no old room (ring_length < 0)
                        ring_length(f) = ~t;
                    }
                }
            },
            faces);
        return faces;
    };
    int faces = number();
    if (faces > static_cast<int>(rings.owner.extent(0))) {
        const int capacity = faces + faces / 32;
        for (auto* v : {&rings.owner, &rings.neighbour, &rings.ring_start, &rings.ring_length})
            Kokkos::realloc(Kokkos::WithoutInitializing, *v, capacity);
        faces = number();
    }
    number_slots(exec, mesh, count, faces, rings);
    rings.renumber = {renumber, {}, {}, faces};
    rings.kept_ints = table;
    return faces;
}
}  // namespace detail

// Renumber the faces after a repair and update their rings in place: a face keeps its ring unless a touched
// tetrahedron lies on it (`touched_list`; empty handle: all touched). Sets mesh.owner/neighbour/ring_*; returns the face count.
// Used by: Mesh<3>::geometry, after circumcentres.
template <class ExecSpace>
int update_face_rings(const ExecSpace& exec, Mesh<typename ExecSpace::memory_space>& mesh, int count,
                      const Kokkos::View<char*, typename ExecSpace::memory_space>& touched,
                      const Kokkos::View<const int*, typename ExecSpace::memory_space>& touched_list,
                      FaceRings<typename ExecSpace::memory_space>& rings,
                      const Kokkos::View<const char*, typename ExecSpace::memory_space>& alive = {}) {
    using Memory = typename ExecSpace::memory_space;
    using Range = Kokkos::RangePolicy<ExecSpace>;
    using Borrowed = typename FaceRings<Memory>::Borrowed;
    const bool all = rings.faces < 0;
    // These references would hold on to what is reallocated below.
    mesh.owner = mesh.neighbour = mesh.ring_start = mesh.ring_length = mesh.ring = {};
    int faces;
    if (all) {
        rings.renumber_valid = false;
        rings.kept_ints = 0;
        if (static_cast<int>(rings.start.extent(0)) < count + 1)
            Kokkos::realloc(Kokkos::WithoutInitializing, rings.start, count + 1 + count / 32);
        if (static_cast<int>(rings.numbered.extent(0)) < count)
            Kokkos::realloc(Kokkos::WithoutInitializing, rings.numbered, count + count / 32);
        faces = detail::number_faces(exec, mesh, count, rings);
        if (faces > static_cast<int>(rings.owner.extent(0))) {
            const int capacity = faces + faces / 32;
            for (auto* v : {&rings.owner, &rings.neighbour, &rings.ring_start, &rings.ring_length})
                Kokkos::realloc(Kokkos::WithoutInitializing, *v, capacity);
            faces = detail::number_faces(exec, mesh, count, rings);
        }
        detail::number_slots(exec, mesh, count, faces, rings);
    } else {
        rings.renumbered = rings.faces;
        // Few created tetrahedra: numbers of the others kept; many (or a full list): all in slot order (#53).
        const bool few = touched_list.data() != nullptr && static_cast<int>(touched_list.extent(0)) <= count / 16;
        faces = few ? detail::renumber(exec, mesh, count, touched, rings)
                    : detail::renumber_all(exec, mesh, count, touched, rings);
        rings.renumber_valid = true;
        // Room for the dirty list and its old starts after the kept ints (the renumbering and any pinned tail keep their places).
        grow_spare(rings, rings.kept_ints + 2 * static_cast<std::size_t>(faces));
    }
    const detail::FaceIds<typename FaceRings<Memory>::Ints> numbers{
        rings.start, rings.ids_identity ? typename FaceRings<Memory>::Ints() : rings.ids};
    const auto all_ring_start = rings.ring_start, all_ring_length = rings.ring_length;
    const auto owner = rings.owner, neighbour = rings.neighbour;
    const auto ring_start = Kokkos::subview(all_ring_start, std::make_pair(0, faces));
    const auto ring_length = Kokkos::subview(all_ring_length, std::make_pair(0, faces));
    const auto listed = rings.listed;

    // The dirty list follows the kept ints, over the renumbering's temporaries, done with.
    rings.dirty = all ? Borrowed() : Borrowed(rings.pool[1 - rings.in_use].data() + rings.kept_ints, faces);
    const auto dirty = rings.dirty;

    // Dirty faces (a touched tetrahedron on their ring), each once: ring_start ~representative marks it, `dirty` lists
    // it, and the thread that marked it walks its ring once and writes it canonically into the old room if it fits,
    // else appends it. Its new start goes to `was` (-1: no room; it stays marked for the compaction).
    Kokkos::deep_copy(exec, listed, 0);
    Kokkos::deep_copy(exec, rings.appended, 0);
    int dirty_faces = 0, dirty_entries = 0;
    const Borrowed was = all ? Borrowed() : Borrowed(rings.dirty.data() + faces, faces);
    if (!all) {
        const bool from_list = touched_list.data() != nullptr;
        const auto pool = rings.pool[rings.in_use];
        const auto appended = rings.appended;
        const int base = rings.used, room = static_cast<int>(pool.extent(0));
        // A thread per edge of each touched tetrahedron, so a warp's walks are alike (one thread per tetrahedron: 1.9x
        // slower). 64-bit indices: six per tetrahedron overflow int past 357M tetrahedra.
        Kokkos::parallel_reduce(
            "tet_mesh::dirty_rings",
            Kokkos::RangePolicy<ExecSpace, Kokkos::IndexType<long long>>(
                exec, 0, 6LL * (from_list ? static_cast<long long>(touched_list.extent(0)) : count)),
            KOKKOS_LAMBDA(long long e, int& listed_faces, int& sum) {
                const int s = static_cast<int>(e / 6), k = static_cast<int>(e - 6 * s);
                const int t = from_list ? touched_list(s) : s;
                // The list keeps tetrahedra a later flip of the step freed; their adjacency is stale.
                if ((!from_list && !touched(t)) || (alive.data() && !alive(t))) return;
                int ka, kb, representative = -1;
                edge_ends(k, ka, kb);
                const int a = mesh.vertex(t, ka), b = mesh.vertex(t, kb), i = Kokkos::min(a, b), j = Kokkos::max(a, b);
                const int f = edge_face(mesh, numbers, touched, t, a, b, representative);
                if (f < 0) return;
                const int old_start = Kokkos::atomic_exchange(&ring_start(f), ~representative);
                if (old_start < 0) return;
                const int listed_at = claim(&listed(), 1);
                ++listed_faces;
                const int old_length = ring_length(f);
                int at = -1;
                auto place = [&](int length) -> int* {
                    if (old_length >= length) {
                        at = old_start;
                    } else {
                        at = base + claim(&appended(), length);
                        sum += length;
                    }
                    return at + length <= room ? &pool(at) : nullptr;
                };
                // One walk from the representative: the ring, and the place of its least key (ring_key).
                constexpr int held = 32;
                int ring[held];
                int current = representative, before = -1, steps = 0, best = 0;
                long long best_key = 0;
                bool closed = false;
                for (; steps < held; ++steps) {
                    ring[steps] = current;
                    const long long key = ring_key(mesh, current, i, j);
                    if (steps == 0 || key < best_key) {
                        best = steps;
                        best_key = key;
                    }
                    const int next = next_around_edge(mesh, current, before, i, j);
                    if (next < 0) break;
                    before = current;
                    current = next;
                    if (current == representative) {
                        closed = true;
                        ++steps;
                        break;
                    }
                }
                int length = steps;
                if (!closed || steps < 3) {
                    length = walk_edge_canonical(mesh, representative, i, j, place);
                } else if (int* out = place(steps)) {
                    // From the least key towards the smaller of its two neighbours, as walk_edge_canonical.
                    const long long after = ring_key(mesh, ring[(best + 1) % steps], i, j),
                                    prior = ring_key(mesh, ring[(best + steps - 1) % steps], i, j);
                    const int step = after < prior ? 1 : steps - 1;
                    for (int r = 0, k = best; r < steps; ++r, k = (k + step) % steps) out[r] = ring[k];
                }
                ring_length(f) = length;
                was(listed_at) = at + length <= room ? at : -1;
                // Faces without an old number: ~f in the list.
                dirty(listed_at) = touched(representative) ? ~f : f;
            },
            dirty_faces, dirty_entries);
        // The starts last: a face's mark must stay until every thread around its edge has seen it.
        Kokkos::parallel_for(
            "tet_mesh::dirty_starts", Range(exec, 0, dirty_faces), KOKKOS_LAMBDA(int s) {
                if (was(s) >= 0) ring_start(dirty(s) < 0 ? ~dirty(s) : dirty(s)) = was(s);
            });
    }
    if (!all && rings.used + dirty_entries <= static_cast<int>(rings.pool[rings.in_use].extent(0))) {
        rings.used += dirty_entries;
    } else {
        // Rewrite every ring into the spare pool: copy the clean ones, walk the dirty ones.
        rings.renumber_valid = false;
        int entries = 0;
        Kokkos::parallel_reduce(
            "tet_mesh::ring_entries", Range(exec, 0, faces),
            KOKKOS_LAMBDA(int f, int& sum) { sum += ring_length(f); }, entries);
        {
            auto& spare = rings.pool[1 - rings.in_use];
            const std::size_t tail = rings.tail_pinned_ints;
            if (static_cast<std::size_t>(entries) + tail > spare.extent(0))
                grow_spare(rings, static_cast<std::size_t>(entries) + entries / 4);
            const auto from = rings.pool[rings.in_use];
            const auto pool = spare;
            const int capacity = static_cast<int>(pool.extent(0) - tail);
            rings.in_use = 1 - rings.in_use;
            Kokkos::parallel_scan(
                "tet_mesh::compact_rings", Range(exec, 0, faces),
                KOKKOS_LAMBDA(int f, int& sum, bool final) {
                    const int begin = ring_start(f), length = ring_length(f);
                    if (final && sum + length > capacity) Kokkos::abort("update_face_rings: ring capacity exceeded");
                    if (final && begin < 0) {
                        walk_edge_canonical(mesh, ~begin, owner(f), neighbour(f), &pool(sum));
                        ring_start(f) = sum;
                    }
                    if (final && begin >= 0) {
                        for (int r = 0; r < length; ++r) pool(sum + r) = from(begin + r);
                        ring_start(f) = sum;
                    }
                    sum += length;
                },
                entries);
            rings.used = entries;
        }
        // The emptied pool is the next spare; if a pinned tail existed in the old spare (`pool`), copy it to the new spare's tail!
        {
            auto& spare = rings.pool[1 - rings.in_use];
            const auto& pool = rings.pool[rings.in_use];
            const std::size_t tail = rings.tail_pinned_ints;
            if (tail > 0) {
                // Keep the smaller pool as active rings and the larger pool (holding pinned `tail` untouched!) as spare.
                if (spare.extent(0) < static_cast<std::size_t>(entries) + entries / 4) {
                    using Pool = std::decay_t<decltype(spare)>;
                    spare = Pool();
                    spare = Pool(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string("face_rings_pool")),
                                 std::min<std::size_t>(static_cast<std::size_t>(entries) + entries / 4,
                                                       pool.extent(0) > tail ? pool.extent(0) - tail : static_cast<std::size_t>(entries)));
                }
                Kokkos::deep_copy(exec, Kokkos::subview(spare, std::make_pair(std::size_t(0), static_cast<std::size_t>(entries))),
                                  Kokkos::subview(pool, std::make_pair(std::size_t(0), static_cast<std::size_t>(entries))));
                rings.in_use = 1 - rings.in_use;
            } else if (spare.extent(0) < pool.extent(0)) {
                if (static_cast<std::size_t>(entries) + entries / 4 > spare.extent(0))
                    Kokkos::realloc(Kokkos::WithoutInitializing, spare,
                                    std::min<std::size_t>(entries + entries / 2, pool.extent(0)));
                Kokkos::deep_copy(exec, Kokkos::subview(spare, std::make_pair(0, entries)),
                                  Kokkos::subview(pool, std::make_pair(0, entries)));
                rings.in_use = 1 - rings.in_use;
            }
        }
    }
    rings.faces = faces;
    rings.tets = count;
    rings.dirty_count = dirty_faces;
    rings.kept_ints += dirty_faces;
    mesh.owner = Kokkos::subview(owner, std::make_pair(0, faces));
    mesh.neighbour = Kokkos::subview(neighbour, std::make_pair(0, faces));
    mesh.ring_start = ring_start;
    mesh.ring_length = ring_length;
    mesh.ring = rings.pool[rings.in_use];
    return faces;
}

// Faces numbered by owner, then slot (voronoi::Layout::owner_faces), over the numbers of FaceRings (slots):
// slot[current](f) is face f's slot, id(s) the inverse, owner and neighbour by face, owned_start(i) cell i's first face.
// Used by: Mesh<3>::geometry (number_by_owner, faces), Mesh::owned_start.
template <class MemorySpace>
struct OwnerFaces {
    using Ints = Kokkos::View<int*, MemorySpace>;
    Ints slot[2], id, owner, neighbour, owned_start;
    int current = 0;
    int faces = -1;  // numbered by the last update, -1: none
};

// Numbers the `faces` faces of `rings` (slots) by owner, then slot; cursor: room for n ints. When the rings carry a
// renumbering (rings.renumber_valid: last slot -> new slot, and ~slot for new faces in rings.dirty), it becomes a table
// in face numbers (rings.renumber.table), as update_cells' incremental path reads it. Used by: Mesh<3>::geometry.
template <class ExecSpace>
void number_by_owner(const ExecSpace& exec, FaceRings<typename ExecSpace::memory_space>& rings, int faces, int n,
                     OwnerFaces<typename ExecSpace::memory_space>& out,
                     const Kokkos::View<int*, typename ExecSpace::memory_space>& cursor) {
    using Range = Kokkos::RangePolicy<ExecSpace>;
    const int now = 1 - out.current, last = out.current;
    for (auto* v : {&out.slot[now], &out.id, &out.owner, &out.neighbour})
        if (static_cast<int>(v->extent(0)) < faces)
            *v = typename OwnerFaces<typename ExecSpace::memory_space>::Ints(
                Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string("owner_faces")), faces + faces / 32);
    if (static_cast<int>(out.owned_start.extent(0)) != n + 1)
        out.owned_start = typename OwnerFaces<typename ExecSpace::memory_space>::Ints("owned_start", n + 1);
    const auto slot_owner = rings.owner, slot_neighbour = rings.neighbour;
    const auto start = out.owned_start, slot = out.slot[now], id = out.id, owner = out.owner, neighbour = out.neighbour;
    Kokkos::deep_copy(exec, start, 0);
    Kokkos::parallel_for(
        "tet_mesh::owned_counts", Range(exec, 0, faces),
        KOKKOS_LAMBDA(int s) { Kokkos::atomic_inc(&start(slot_owner(s))); });
    Kokkos::parallel_scan(
        "tet_mesh::owned_start", Range(exec, 0, n + 1), KOKKOS_LAMBDA(int i, int& sum, bool final) {
            const int count = i < n ? start(i) : 0;
            if (final) {
                start(i) = sum;
                if (i < n) cursor(i) = sum;
            }
            sum += count;
        });
    Kokkos::parallel_for(
        "tet_mesh::owned_fill", Range(exec, 0, faces),
        KOKKOS_LAMBDA(int s) { slot(Kokkos::atomic_fetch_inc(&cursor(slot_owner(s)))) = s; });
    // Each owner's faces in slot order (insertion sort on the slots themselves: about 7 per cell, no gathers), then the
    // numbers both ways.
    Kokkos::parallel_for(
        "tet_mesh::owned_sort", Range(exec, 0, n), KOKKOS_LAMBDA(int i) {
            for (int a = start(i) + 1; a < start(i + 1); ++a) {
                const int s = slot(a);
                int b = a;
                for (; b > start(i) && slot(b - 1) > s; --b) slot(b) = slot(b - 1);
                slot(b) = s;
            }
        });
    Kokkos::parallel_for(
        "tet_mesh::owned_numbers", Range(exec, 0, faces), KOKKOS_LAMBDA(int f) {
            const int s = slot(f);
            id(s) = f;
            owner(f) = slot_owner(s);
            neighbour(f) = slot_neighbour(s);
        });
    if (rings.renumber_valid && out.faces == rings.renumbered) {
        // The table, last face -> new face, built in place of the last slots; update_cells reads it there.
        using Borrowed = typename FaceRings<typename ExecSpace::memory_space>::Borrowed;
        const auto renumber = rings.renumber;
        const auto before = out.slot[last];
        Kokkos::parallel_for(
            "tet_mesh::owned_renumber", Range(exec, 0, rings.renumbered), KOKKOS_LAMBDA(int g) {
                const int t = renumber(before(g));
                before(g) = t < 0 ? -1 : id(t);
            });
        rings.renumber.table = Borrowed(before.data(), rings.renumbered);
        const auto dirty = rings.dirty;
        Kokkos::parallel_for(
            "tet_mesh::owned_dirty", Range(exec, 0, rings.dirty_count), KOKKOS_LAMBDA(int d) {
                if (dirty(d) < 0) dirty(d) = ~id(~dirty(d));
            });
    } else {
        rings.renumber_valid = false;
    }
    out.current = now;
    out.faces = faces;
}

// The circumcentre of particles v[0..3] relative to x(v[0]), given the
// offsets d[k] = x(v[k + 1]) - x(v[0]) (nearest images).
template <class X>
KOKKOS_INLINE_FUNCTION Vec3 circumcentre(const X& x, const Box& box, const int* v, const Vec3* d) {
    double volume6, shape;
    const Vec3 c = detail::circumcentre(d[0], d[1], d[2]);
    if (!detail::sliver(d, volume6, shape)) return c;
    // Redo it on the snapped grid with exact integers, dividing once at the end.
    namespace ep = exact_predicates;
    ep::Offset g[3];
    for (int k = 0; k < 3; ++k)
        for (int a = 0; a < 3; ++a)
            g[k][a] = ep::delta(ep::snap(x(v[0], a), box, a), ep::snap(x(v[k + 1], a), box, a), box.period[a]);
    ep::i128 n[3];
    const ep::i128 det = ep::circumcentre(g[0], g[1], g[2], n);
    if (det == 0) return c;
    const double unit = box.step / (2 * double(det));
    return {double(n[0]) * unit, double(n[1]) * unit, double(n[2]) * unit};
}


// The pieces of a stored circumcentre (Mesh::centre), each operation rounded on its own (`rounded`).

namespace R = rounded;

// Offsets d[k] = x(v[k + 1]) - x(v[0]) (nearest images) of corners v, in whole grid steps, from int4 exact_predicates::Points.
// Also returns corner v[0]'s integer grid coordinates in `p0` so store_centre_p0 avoids a second global load.
template <class MemorySpace>
KOKKOS_INLINE_FUNCTION void rounded_offsets_int(const exact_predicates::Points<MemorySpace, 3>& pt, const Box& box, const int* v,
                                                Vec3* d, int* p0) {
#if defined(__CUDA_ARCH__)
    const int4 r0 = __ldg(reinterpret_cast<const int4*>(&pt.view(v[0], 0)));
    p0[0] = r0.x; p0[1] = r0.y; p0[2] = r0.z;
#else
    for (int a = 0; a < 3; ++a) p0[a] = pt(v[0], a);
#endif
    for (int k = 0; k < 3; ++k) {
        int pk[3];
#if defined(__CUDA_ARCH__)
        const int4 rk = __ldg(reinterpret_cast<const int4*>(&pt.view(v[k + 1], 0)));
        pk[0] = rk.x; pk[1] = rk.y; pk[2] = rk.z;
#else
        for (int a = 0; a < 3; ++a) pk[a] = pt(v[k + 1], a);
#endif
        d[k] = {static_cast<double>(exact_predicates::delta(p0[0], pk[0], box.period[0])),
                static_cast<double>(exact_predicates::delta(p0[1], pk[1], box.period[1])),
                static_cast<double>(exact_predicates::delta(p0[2], pk[2], box.period[2]))};
    }
}

// Fused no-sqrt sliver test + suspect orientation test + rounded circumcentre (reuses bc, aa, bb, cc; no overflow in grid steps).
KOKKOS_INLINE_FUNCTION bool rounded_sliver_and_centre(const Vec3* d, int parity, Vec3& c, bool& suspect) {
    const Vec3 bc = R::cross(d[1], d[2]);
    const double volume6 = R::dot(d[0], bc);
    const double aa = R::dot(d[0], d[0]), bb = R::dot(d[1], d[1]), cc = R::dot(d[2], d[2]);
    const double shape2 = R::mul(R::mul(aa, bb), cc);
    const double v2 = R::mul(volume6, volume6);
    if (!(v2 > R::mul(1e-8, shape2))) return true;
    suspect = !(parity * volume6 > 0.0 && v2 > R::mul(1e-6, shape2));
    const Vec3 ca = R::cross(d[2], d[0]), ab = R::cross(d[0], d[1]);
    const double scale = 0.5 / volume6;
    c = {R::mul(R::add(R::add(R::mul(bc.x, aa), R::mul(ca.x, bb)), R::mul(ab.x, cc)), scale),
         R::mul(R::add(R::add(R::mul(bc.y, aa), R::mul(ca.y, bb)), R::mul(ab.y, cc)), scale),
         R::mul(R::add(R::add(R::mul(bc.z, aa), R::mul(ca.z, bb)), R::mul(ab.z, cc)), scale)};
    return false;
}

// Offsets d[k] = x(v[k + 1]) - x(v[0]) (nearest images) of corners v, in whole grid steps.
template <class X>
KOKKOS_INLINE_FUNCTION void rounded_offsets(const X& x, const Box& box, const int* v, Vec3* d) {
    double e[3][3];
    for (int k = 0; k < 3; ++k)
        for (int a = 0; a < 3; ++a) {
            const double delta = R::sub(x(v[k + 1], a), x(v[0], a));
            e[k][a] = R::sub(
                shell_voronoi::nearest(R::mul(delta, box.per_step)),
                R::mul(static_cast<double>(box.period[a]), shell_voronoi::nearest(R::mul(delta, box.inverse[a]))));
        }
    for (int k = 0; k < 3; ++k) d[k] = {e[k][0], e[k][1], e[k][2]};
}

// Six times the signed volume and the shape scale of detail::sliver; true
// for a sliver (centre computed exactly).
KOKKOS_INLINE_FUNCTION bool rounded_sliver(const Vec3* d, double& volume6, double& shape) {
    volume6 = R::dot(d[0], R::cross(d[1], d[2]));
    shape = Kokkos::sqrt(R::mul(R::mul(R::dot(d[0], d[0]), R::dot(d[1], d[1])), R::dot(d[2], d[2])));
    return !(Kokkos::abs(volume6) > R::mul(1e-4, shape));
}

// The circumcentre relative to corner 0 (detail::circumcentre, rounded).
KOKKOS_INLINE_FUNCTION Vec3 rounded_circumcentre(const Vec3* d, double volume6) {
    const Vec3 bc = R::cross(d[1], d[2]), ca = R::cross(d[2], d[0]), ab = R::cross(d[0], d[1]);
    const double scale = 0.5 / volume6, aa = R::dot(d[0], d[0]), bb = R::dot(d[1], d[1]), cc = R::dot(d[2], d[2]);
    return {R::mul(R::add(R::add(R::mul(bc.x, aa), R::mul(ca.x, bb)), R::mul(ab.x, cc)), scale),
            R::mul(R::add(R::add(R::mul(bc.y, aa), R::mul(ca.y, bb)), R::mul(ab.y, cc)), scale),
            R::mul(R::add(R::add(R::mul(bc.z, aa), R::mul(ca.z, bb)), R::mul(ab.z, cc)), scale)};
}

// A stored centre row (Mesh::centre) kept in registers by the kernel that wrote it.
struct CentreRow {
    double c[4];
};

// Stores centre c relative to corner v0 (grid steps) as Mesh::centre row t: wrapped into [0, period) and rounded once,
// so equal centres get equal bits whatever corner and image they came from (#45); and the squared radius (box units).
// Returns the row as stored.
template <class X, class Centre>
KOKKOS_INLINE_FUNCTION CentreRow store_centre(const X& x, const Box& box, int v0, Vec3 c, const Centre& centre, int t) {
    const double g[3] = {c.x, c.y, c.z};
    CentreRow row;
    for (int a = 0; a < 3; ++a) {
        const double k = shell_voronoi::nearest(R::mul(x(v0, a), box.per_step)),
                     period = static_cast<double>(box.period[a]);
        double at = R::add(k, g[a]);
        if (!(at >= 0 && at < period)) {  // k - n * period is a whole number, exact
            const double n = Kokkos::floor(at / period);
            at = R::add(R::sub(k, R::mul(n, period)), g[a]);
            if (at >= period) at = R::add(R::sub(k, R::mul(n + 1, period)), g[a]);
        }
        row.c[a] = at;
        centre(t, a) = at;
    }
    row.c[3] = R::mul(R::mul(R::dot(c, c), box.step), box.step);
    return row;
}

// Same as store_centre, taking preloaded integer grid steps `p0` from rounded_offsets_int (avoids duplicate int4 load).
template <class Centre>
KOKKOS_INLINE_FUNCTION CentreRow store_centre_p0(const int* p0, const Box& box, Vec3 c, const Centre& centre, int t) {
    const double g[3] = {c.x, c.y, c.z};
    CentreRow row;
    for (int a = 0; a < 3; ++a) {
        const double k = static_cast<double>(p0[a]), period = static_cast<double>(box.period[a]);
        double at = R::add(k, g[a]);
        if (!(at >= 0 && at < period)) {
            const double n = Kokkos::floor(at / period);
            at = R::add(R::sub(k, R::mul(n, period)), g[a]);
            if (at >= period) at = R::add(R::sub(k, R::mul(n + 1, period)), g[a]);
        }
        row.c[a] = at;
        centre(t, a) = at;
    }
    row.c[3] = R::mul(R::mul(R::dot(c, c), box.step), box.step);
    return row;
}

// Whole grid steps k and periods of a point, for from_point. Used by: faces, tet_repair::move_screened.
struct GridPoint {
    double k[3], period[3];
    template <class X>
    KOKKOS_INLINE_FUNCTION GridPoint(const X& x, int i, const Box& box) {
        for (int a = 0; a < 3; ++a) {
            k[a] = shell_voronoi::nearest(x(i, a) * box.per_step);
            period[a] = static_cast<double>(box.period[a]);
        }
    }
    template <class MemorySpace>
    KOKKOS_INLINE_FUNCTION GridPoint(const exact_predicates::Points<MemorySpace, 3>& pt, int i, const Box& box) {
#if defined(__CUDA_ARCH__)
        const int4 r = __ldg(reinterpret_cast<const int4*>(&pt.view(i, 0)));
        k[0] = static_cast<double>(r.x);
        k[1] = static_cast<double>(r.y);
        k[2] = static_cast<double>(r.z);
#else
        for (int a = 0; a < 3; ++a) k[a] = static_cast<double>(pt(i, a));
#endif
        for (int a = 0; a < 3; ++a) period[a] = static_cast<double>(box.period[a]);
    }
};

// Stored centre of row t minus point q, nearest image, in box units: exact up to one rounding.
// Used by: faces, tet_repair::move_screened.
template <class Centre>
KOKKOS_INLINE_FUNCTION Vec3 from_point(const Centre& centre, int t, const GridPoint& q, double step) {
    double d[3];
    for (int a = 0; a < 3; ++a) {  // both in [0, period): one shift at most, and no division
        const double e = centre(t, a) - q.k[a], p = q.period[a];
        d[a] = (e > 0.5 * p ? e - p : e < -0.5 * p ? e + p : e) * step;
    }
    return {d[0], d[1], d[2]};
}

// The same from a row in registers (store_centre's result). Used by: tet_repair::move_screened.
KOKKOS_INLINE_FUNCTION Vec3 from_point(const CentreRow& row, const GridPoint& q, double step) {
    double d[3];
    for (int a = 0; a < 3; ++a) {
        const double e = row.c[a] - q.k[a], p = q.period[a];
        d[a] = (e > 0.5 * p ? e - p : e < -0.5 * p ? e + p : e) * step;
    }
    return {d[0], d[1], d[2]};
}

// The circumcentre offset c relative to the lowest corner v0 (grid steps) of tetrahedron `corners` (any order);
// slivers exactly on the snapped grid, as circumcentre(). Returns v0 through `lowest`.
template <class X>
KOKKOS_INLINE_FUNCTION Vec3 circumcentre_offset(const X& x, const Box& box, const int* corners, int& lowest) {
    int v[4] = {corners[0], corners[1], corners[2], corners[3]};
    sort_corners(v);
    lowest = v[0];
    Vec3 d[3];
    rounded_offsets(x, box, v, d);
    double volume6, shape;
    if (!rounded_sliver(d, volume6, shape)) return rounded_circumcentre(d, volume6);
    namespace ep = exact_predicates;
    ep::Offset g[3];
    for (int k = 0; k < 3; ++k)
        for (int a = 0; a < 3; ++a)
            g[k][a] = ep::delta(ep::snap(x(v[0], a), box, a), ep::snap(x(v[k + 1], a), box, a), box.period[a]);
    ep::i128 n[3];
    const ep::i128 det = ep::circumcentre(g[0], g[1], g[2], n);
    if (det != 0) {
        const double unit = 1 / (2 * double(det));
        return {double(n[0]) * unit, double(n[1]) * unit, double(n[2]) * unit};
    }
    return rounded_circumcentre(d, volume6);
}

// Squared circumradius (box units) of tetrahedron `corners`, matching CentreRow::c[3] of store_centre.
template <class X>
KOKKOS_INLINE_FUNCTION double circumradius2(const X& x, const Box& box, const int* corners) {
    int v0 = 0;
    const Vec3 c = circumcentre_offset(x, box, corners, v0);
    return R::mul(R::mul(R::dot(c, c), box.step), box.step);
}

// The stored circumcentre of tetrahedron t with corners `corners` (any
// order); slivers exactly on the snapped grid, as circumcentre().
template <class X, class Centre>
KOKKOS_INLINE_FUNCTION void stored_centre(const X& x, const Box& box, const int* corners, const Centre& centre, int t) {
    int v0 = 0;
    const Vec3 c = circumcentre_offset(x, box, corners, v0);
    store_centre(x, box, v0, c, centre, t);
}

// 1. Circumcentres, one thread per tetrahedron: of the first `count` (all if negative) or of those listed in `only`.
// Used by: Mesh<3>::geometry; tet_repair::repair (only for the first `count`, all dirty ones).
template <class ExecSpace, class X>
void circumcentres(const ExecSpace& exec, const X& x, const Box& box,
                   const Mesh<typename ExecSpace::memory_space>& mesh, int count = -1,
                   const Kokkos::View<const int*, typename ExecSpace::memory_space>& only = {}) {
    const bool listed = only.data() != nullptr;
    if (listed) count = static_cast<int>(only.extent(0));
    Kokkos::parallel_for(
        "tet_mesh::circumcentres",
        Kokkos::RangePolicy<ExecSpace>(exec, 0, count < 0 ? static_cast<int>(mesh.vertex.extent(0)) : count),
        KOKKOS_LAMBDA(int s) {
            const int t = listed ? only(s) : s;
            const int v[4] = {mesh.vertex(t, 0), mesh.vertex(t, 1), mesh.vertex(t, 2), mesh.vertex(t, 3)};
            stored_centre(x, box, v, mesh.centre, t);
        });
}

// One face's geometry from its ring of circumcentres: area vector (owner to neighbour) and centroid (relative to the
// owner), as faces() stores them; face f is slot `slot(f)` if given. Copy into kernels; valid until the next update.
// Used by: faces, update_cells' sums (tet_cells.hpp) and callers, through Mesh<3>::face_geometry().
template <class MemorySpace, class X = Points4<MemorySpace>>
struct FaceGeometry {
    using Ints = Kokkos::View<const int*, MemorySpace>;
    X x;
    Box box;
    Kokkos::View<const double* [3], Kokkos::LayoutRight, MemorySpace> centre;
    Ints owner, neighbour, ring_start, ring_length, ring, slot;
    bool rounded = false;  // Rounded arithmetic (Layout::same_bits_as_host), else Fused

    // Face f's area and centroid; returns area . (neighbour - owner), at least 0.
    KOKKOS_INLINE_FUNCTION double face(int f, Vec3& area, Vec3& centroid) const {
        return rounded ? face_as<Rounded>(f, area, centroid) : face_as<Fused>(f, area, centroid);
    }
    // The same in arithmetic A (Fused or Rounded), also returning owner-to-neighbour separation dj.
    template <class A>
    KOKKOS_INLINE_FUNCTION double face_as(int f, Vec3& area, Vec3& centroid, Vec3& dj_out) const {
        const int s = slot.data() ? slot(f) : f;
        const int i = owner(s), j = neighbour(s);
        const int begin = ring_start(s), end = begin + ring_length(s);
        const Vec3 p = row(x, i);
        const GridPoint q(x, i, box);
        auto vertex = [&](int m) { return from_point(centre, ring(m), q, box.step); };
        // Computed in place: a copy of the three doubles is one 16-byte load behind 8-byte stores, which stalls (gcc).
        dj_out = snapped_difference<3>(row(x, j) - p, box);
        const Vec3& dj = dj_out;
        // Fan triangles (first, previous, v): twice the area vector and (previous + v) weighted by the triangle's
        // area projected on dj, divided once per face (idea from Doug Rennehan's plume, commit 6cbb429).
        const Vec3 first = vertex(begin);
        Vec3 previous = vertex(begin + 1), twice_area{0, 0, 0}, weighted{0, 0, 0};
        double weight = 0;
        for (int m = begin + 2; m < end; ++m) {
            const Vec3 v = vertex(m);
            const Vec3 twice = A::cross(A::sub(previous, first), A::sub(v, first));
            twice_area = A::add(twice_area, twice);
            const double w = Kokkos::abs(A::dot(twice, dj));
            weight += w;
            weighted = A::add(weighted, A::mul(A::add(previous, v), w));
            previous = v;
        }
        area = A::mul(twice_area, 0.5);
        double projected = A::dot(area, dj);
        if (projected < 0) {
            area = A::mul(area, -1.0);
            projected = -projected;
        }
        // The last product rounded on its own in both: a caller adding to it must not fuse it (the stored bits).
        const Vec3 sum = A::add(first, A::mul(weighted, 1.0 / weight));
        centroid =
            weight > 0 ? Vec3{R::mul(sum.x, 1.0 / 3.0), R::mul(sum.y, 1.0 / 3.0), R::mul(sum.z, 1.0 / 3.0)} : first;
        return projected;
    }
    template <class A>
    KOKKOS_INLINE_FUNCTION double face_as(int f, Vec3& area, Vec3& centroid) const {
        Vec3 dj;
        return face_as<A>(f, area, centroid, dj);
    }
};

// The FaceGeometry of the mesh's faces, numbered through `slot` if given.
template <class MemorySpace, class X>
FaceGeometry<MemorySpace, X> face_geometry(const X& x, const Box& box, const Mesh<MemorySpace>& mesh,
                                           const Kokkos::View<const int*, MemorySpace>& slot = {}) {
    return {x, box, mesh.centre, mesh.owner, mesh.neighbour, mesh.ring_start, mesh.ring_length, mesh.ring, slot};
}

// 2. Face area vectors (owner to neighbour), centroids (relative to the owner) and, if out.volume is allocated,
// Padded stripe layout for lock-free device total-volume reduction in faces_as (128 B cache line per stripe).
inline constexpr int total_vol_stripes = 1024;
inline constexpr int total_vol_stride = 16;

namespace detail {

// Per-face geometry kernel functor: avoids capturing a KOKKOS_LAMBDA inside another (disallowed by NVCC).
// Used by: tet_mesh::faces_as.
template <class A, bool Host, class FaceGeo, class MeshType, class OutType, class VolDev>
struct FacesKernel {
    FaceGeo geometry;
    MeshType mesh;
    OutType out;
    VolDev vol_dev;
    bool with_volume, with_total_vol, with_rows, with_float, with_tan, with_pyramid, with_mag;

    KOKKOS_INLINE_FUNCTION void operator()(int f, double& total) const {
        Vec3 area, centroid, dj;
        const double projected = geometry.template face_as<A>(f, area, centroid, dj);
        if (with_mag) {
            out.area_mag(f) = Kokkos::sqrt(A::dot(area, area));
        } else {
            out.area(f, 0) = area.x;
            out.area(f, 1) = area.y;
            out.area(f, 2) = area.z;
        }
        if (with_tan) {
            out.centroid_tan(f) = pack_tangent_centroid(dj, centroid);
        } else if (with_float) {
            out.centroid32(f, 0) = static_cast<float>(centroid.x);
            out.centroid32(f, 1) = static_cast<float>(centroid.y);
            out.centroid32(f, 2) = static_cast<float>(centroid.z);
        } else {
            out.centroid(f, 0) = centroid.x;
            out.centroid(f, 1) = centroid.y;
            out.centroid(f, 2) = centroid.z;
        }
        if (with_pyramid) out.pyramid(f) = Kokkos::abs(projected);
        if (with_total_vol) {
            double vsum = A::mul(projected, 1.0 / 3.0);
#if defined(__CUDA_ARCH__)
            const int stripe = (static_cast<int>(blockIdx.x) & (total_vol_stripes - 1)) * total_vol_stride;
            const unsigned mask = __activemask();
            if (mask == 0xffffffffu) {
                for (int off = 16; off > 0; off >>= 1) vsum += __shfl_down_sync(mask, vsum, off);
                unsigned lane = 0;
                asm("mov.u32 %0, %%laneid;" : "=r"(lane));
                if (lane == 0) atomicAdd(&vol_dev(stripe), vsum);
            } else {
                atomicAdd(&vol_dev(stripe), vsum);
            }
#else
            if constexpr (Host) {
                total += vsum;
            } else {
                const int stripe = (f & (total_vol_stripes - 1)) * total_vol_stride;
                Kokkos::atomic_add(&vol_dev(stripe), vsum);
            }
#endif
        }
        if (!with_rows && !with_volume) return;
        const int s = geometry.slot.data() ? geometry.slot(f) : f;
        const int i = mesh.owner(s), j = mesh.neighbour(s);
        if (with_rows) {
            const float row[8] = {float(area.x),
                                  float(area.y),
                                  float(area.z),
                                  float(centroid.x),
                                  float(centroid.y),
                                  float(centroid.z),
                                  Kokkos::bit_cast<float>(i),
                                  Kokkos::bit_cast<float>(j)};
            for (int c = 0; c < 8; ++c) out.rows(f, c) = row[c];
        }
        if (!with_volume) return;
        const double pyramid = A::mul(projected, 1.0 / 6.0);
        Kokkos::atomic_add(&out.volume(i), pyramid);
        Kokkos::atomic_add(&out.volume(j), pyramid);
    }
    KOKKOS_INLINE_FUNCTION void operator()(int f) const {
        double unused = 0;
        (*this)(f, unused);
    }
};

}  // namespace detail

// Every Voronoi face's oriented area vector, centroid relative to the owner, and (if out.volume is non-empty) per-cell
// volumes; if out.volume is empty and vol_dev has >= total_vol_stripes*total_vol_stride entries, sums total volume.
// Used by: Mesh<3>::geometry and the stored faces of Mesh<3> (area(), face_centroid()), after update_face_rings.
template <class A, class ExecSpace, class X>
void faces_as(const ExecSpace& exec, const X& x, const Box& box, const Mesh<typename ExecSpace::memory_space>& mesh,
              const Geometry<typename ExecSpace::memory_space>& out,
              const Kokkos::View<const int*, typename ExecSpace::memory_space>& slot,
              const Kokkos::View<double*, typename ExecSpace::memory_space>& vol_dev = {}) {
    const bool with_volume = out.volume.extent(0) > 0;
    const bool with_total_vol = !with_volume && vol_dev.extent(0) >= static_cast<std::size_t>(total_vol_stripes) * total_vol_stride;
    const bool with_rows = out.rows.extent(0) > 0;
    const bool with_float = out.centroid32.extent(0) > 0;
    const bool with_tan = out.centroid_tan.extent(0) > 0;
    const bool with_pyramid = out.pyramid.extent(0) > 0;
    const bool with_mag = out.area_mag.extent(0) > 0;
    const auto geometry = face_geometry(x, box, mesh, slot);
    if (with_volume) Kokkos::deep_copy(exec, out.volume, 0.0);
    if (with_total_vol) Kokkos::deep_copy(exec, vol_dev, 0.0);
    // A host sums the total volume as a reduction (`total`): an atomic per face costs a quarter of the kernel there.
    constexpr bool host = Kokkos::SpaceAccessibility<Kokkos::HostSpace, typename ExecSpace::memory_space>::accessible;
    using Kernel = detail::FacesKernel<A, host, decltype(geometry), Mesh<typename ExecSpace::memory_space>,
                                       Geometry<typename ExecSpace::memory_space>,
                                       Kokkos::View<double*, typename ExecSpace::memory_space>>;
    const Kernel kernel{geometry, mesh, out, vol_dev, with_volume, with_total_vol, with_rows, with_float, with_tan,
                        with_pyramid, with_mag};
    // At most 80 registers (78 unbounded): 6 blocks of 128 per SM, 7 % faster on the A100; 64 registers spill.
    const Kokkos::RangePolicy<ExecSpace, Kokkos::LaunchBounds<128, 6>> policy(exec, 0, mesh.owner.extent(0));
    if constexpr (host) {
        if (with_total_vol) {  // the whole sum in the first stripe, the others zero
            double total = 0;
            Kokkos::parallel_reduce("tet_mesh::faces", policy, kernel, total);
            vol_dev(0) = total;
            return;
        }
    }
    Kokkos::parallel_for("tet_mesh::faces", policy, kernel);
}
// The same in the arithmetic `rounded` picks (Rounded, else Fused). Used by: Mesh<3>::geometry, area(), face_centroid().
template <class ExecSpace, class X>
void faces(const ExecSpace& exec, const X& x, const Box& box, const Mesh<typename ExecSpace::memory_space>& mesh,
           const Geometry<typename ExecSpace::memory_space>& out,
           const Kokkos::View<const int*, typename ExecSpace::memory_space>& slot = {}, bool rounded = false,
           const Kokkos::View<double*, typename ExecSpace::memory_space>& vol_dev = {}) {
    if (rounded)
        faces_as<Rounded>(exec, x, box, mesh, out, slot, vol_dev);
    else
        faces_as<Fused>(exec, x, box, mesh, out, slot, vol_dev);
}

// What the checks of an update need without the faces: the live tetrahedra of the first `count` slots, the sum of
// their signed volumes (box units) and whether every circumradius is under a quarter of the shortest period: then each
// edge and circumcentre is seen through its nearest image (else the cell volumes must decide, from faces()).
// Used by: Mesh<3>::geometry when the faces are not stored.
template <class ExecSpace, class X>
double tet_volumes(const ExecSpace& exec, const X& x, const Box& box,
                   const Mesh<typename ExecSpace::memory_space>& mesh,
                   const Kokkos::View<const char*, typename ExecSpace::memory_space>& alive, int count, int& live,
                   bool& small, bool rounded = false) {
    double total = 0;
    double largest = 0;
    const double period = Kokkos::min(Kokkos::min(box.period[0], box.period[1]), box.period[2]);
    const double limit = 0.24 * 0.24 * period * period, unit = box.step * box.step * box.step / 6;
    Kokkos::parallel_reduce(
        "tet_mesh::tet_volumes", Kokkos::RangePolicy<ExecSpace>(exec, 0, count),
        KOKKOS_LAMBDA(int t, double& sum, int& tets, double& r2) {
            if (!alive(t)) return;
            const int v[4] = {mesh.vertex(t, 0), mesh.vertex(t, 1), mesh.vertex(t, 2), mesh.vertex(t, 3)};
            Vec3 d[3];
            rounded_offsets(x, box, v, d);
            double rr;      // the squared circumradius in grid steps; a flat one's is infinite: too large
            if (rounded) {  // the host's bits, so the same path on every backend
                const double volume6 = R::dot(d[0], R::cross(d[1], d[2]));
                sum += R::mul(volume6, unit);
                const Vec3 c = rounded_circumcentre(d, volume6);
                rr = R::dot(c, c);
            } else {
                sum += dot(d[0], cross(d[1], d[2])) * unit;
                const Vec3 c = detail::circumcentre(d[0], d[1], d[2]);
                rr = dot(c, c);
            }
            ++tets;
            r2 = Kokkos::fmax(r2, rr == rr ? rr : Kokkos::Experimental::infinity_v<double>);
        },
        total, live, Kokkos::Max<double>(largest));
    small = largest < limit;
    return total;
}

}  // namespace tet_mesh
