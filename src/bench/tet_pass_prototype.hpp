#pragma once
// Issue #67 prototype (bench only, fixed topology): one tetrahedron-centric pass that screens each tetrahedron,
// computes its circumcentre once and adds its share of its six faces' area and centroid, and of its four cells'
// volume and centroid, by atomics. Measured against screen + face_numbers + faces + cell_sums (voronoi_bench --tetpass).

#include "tet_mesh.hpp"

#include <Kokkos_Core.hpp>

#include <cstdint>

namespace tet_pass {

using tet_mesh::Vec3;

// Accumulators: per face area (3), centroid moment (3) and weight; per cell volume and centroid moment (relative to
// the generator). Used by: run, compare.
template <class Memory>
struct Sums {
    Kokkos::View<double* [8], Kokkos::LayoutRight, Memory> face;  // area xyz, moment xyz, weight, padding
    Kokkos::View<double* [4], Kokkos::LayoutRight, Memory> cell;  // volume, moment xyz
    Kokkos::View<std::uint8_t*, Memory> dirty;                    // the screen's verdict per tetrahedron
};

// The face number of each tetrahedron's six edges (local edge k as tet_mesh::edge_ends), from the mesh's rings: on a
// fixed topology this stands for the numbering a pass with flips would keep. Used by: run (set up, not timed).
template <class ExecSpace>
Kokkos::View<int* [6], Kokkos::LayoutRight, typename ExecSpace::memory_space>
edge_faces(const ExecSpace& exec, const tet_mesh::Mesh<typename ExecSpace::memory_space>& m, int count, int faces) {
    Kokkos::View<int* [6], Kokkos::LayoutRight, typename ExecSpace::memory_space> map("tet_pass_edge_face", count);
    Kokkos::deep_copy(exec, map, -1);
    Kokkos::parallel_for(
        "tet_pass::edge_faces", Kokkos::RangePolicy<ExecSpace>(exec, 0, faces), KOKKOS_LAMBDA(int f) {
            const int i = m.owner(f), j = m.neighbour(f), begin = m.ring_start(f), end = begin + m.ring_length(f);
            for (int r = begin; r < end; ++r) {
                const int t = m.ring(r);
                const int a = tet_mesh::position(m, t, i), b = tet_mesh::position(m, t, j);
                if (a >= 0 && b >= 0) map(t, tet_mesh::edge_index(a, b)) = f;
            }
        });
    return map;
}

// Circumcentre of the triangle (0, b, c) (offsets from its first corner). Used by: run.
KOKKOS_INLINE_FUNCTION Vec3 triangle_centre(Vec3 b, Vec3 c) {
    const Vec3 n = cross(b, c);
    return cross(b * dot(c, c) - c * dot(b, b), n) * (-0.5 / dot(n, n));
}

// The pass: one thread per live tetrahedron of the first `count` slots. Face f's polygon is the fan of triangles
// (m, q_in, c_t), (m, c_t, q_out) over its ring, m the edge's midpoint, c_t the circumcentres and q the circumcentres
// of the ring's triangles (on the Voronoi edges between consecutive c_t): each tetrahedron computes its own two
// triangles per edge. `snap_move` is the screen's margin (largest move by quantising, box units).
template <class ExecSpace, class X>
void run(const ExecSpace& exec, const X& x, const tet_mesh::Box& box,
         const tet_mesh::Mesh<typename ExecSpace::memory_space>& m,
         const Kokkos::View<const char*, typename ExecSpace::memory_space>& alive, int count,
         const Kokkos::View<const int* [6], Kokkos::LayoutRight, typename ExecSpace::memory_space>& edge_face,
         const Sums<typename ExecSpace::memory_space>& out, double snap_move) {
    Kokkos::deep_copy(exec, out.face, 0.0);
    Kokkos::deep_copy(exec, out.cell, 0.0);
    Kokkos::parallel_for(
        "tet_pass::pass", Kokkos::RangePolicy<ExecSpace>(exec, 0, count), KOKKOS_LAMBDA(int t) {
            if (!alive(t)) return;
            const int v[4] = {m.vertex(t, 0), m.vertex(t, 1), m.vertex(t, 2), m.vertex(t, 3)};
            const Vec3 p0 = tet_mesh::row(x, v[0]);
            Vec3 P[4] = {{0, 0, 0}, {}, {}, {}};
            for (int k = 1; k < 4; ++k) P[k] = tet_mesh::snapped_difference<3>(tet_mesh::row(x, v[k]) - p0, box);
            const Vec3 c = tet_mesh::detail::circumcentre(P[1], P[2], P[3]);
            const double r2 = dot(c, c);
            const double sigma = dot(P[1], cross(P[2], P[3])) > 0 ? 1.0 : -1.0;
            // Screen: a neighbour's far vertex inside or near the circumsphere.
            bool suspect = false;
            const double margin = 2 * Kokkos::sqrt(r2) * snap_move + snap_move * snap_move;
            for (int k = 0; k < 4; ++k) {
                const int u = m.adjacent(t, k);
                if (u < 0) continue;
                int far = -1;
                for (int j = 0; j < 4; ++j) {
                    const int w = m.vertex(u, j);
                    if (far < 0 && w != v[0] && w != v[1] && w != v[2] && w != v[3]) far = w;
                }
                if (far < 0) continue;
                const Vec3 e = tet_mesh::snapped_difference<3>(tet_mesh::row(x, far) - p0, box) - c;
                suspect |= dot(e, e) < r2 + margin;
            }
            out.dirty(t) = suspect;
            // Faces and cells.
            double volume[4] = {0, 0, 0, 0};
            Vec3 moment[4] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
            for (int e = 0; e < 6; ++e) {
                int ka, kb;
                tet_mesh::edge_ends(e, ka, kb);
                // (ka, kb, kc, kd) an even permutation of (0, 1, 2, 3): its orientation is the tetrahedron's.
                int kc = e == 0 ? 2 : e == 1 ? 3 : e == 2 ? 1 : e == 3 ? 0 : e == 4 ? 2 : 0;
                int kd = 6 - ka - kb - kc;
                if (v[ka] > v[kb]) {  // the owner (lower id) first; swapping both pairs keeps the permutation even
                    Kokkos::kokkos_swap(ka, kb);
                    Kokkos::kokkos_swap(kc, kd);
                }
                const Vec3 a = P[ka], u = P[kb] - a, mid = a + u * 0.5;
                const Vec3 qc = a + triangle_centre(u, P[kc] - a), qd = a + triangle_centre(u, P[kd] - a);
                // Around u, right-handed: the ring goes from triangle (a, b, c) through t to (a, b, d) when t's
                // orientation is positive.
                const Vec3 in = sigma > 0 ? qc : qd, out_q = sigma > 0 ? qd : qc;
                const Vec3 A1 = cross(in - mid, c - mid) * 0.5, A2 = cross(c - mid, out_q - mid) * 0.5;
                const double w1 = dot(A1, u), w2 = dot(A2, u);
                const Vec3 g1 = (mid + in + c) * (1.0 / 3), g2 = (mid + c + out_q) * (1.0 / 3);
                const Vec3 area = A1 + A2, fm = (g1 - a) * w1 + (g2 - a) * w2;
                const int f = edge_face(t, e);
                if (f >= 0) {
                    Kokkos::atomic_add(&out.face(f, 0), area.x);
                    Kokkos::atomic_add(&out.face(f, 1), area.y);
                    Kokkos::atomic_add(&out.face(f, 2), area.z);
                    Kokkos::atomic_add(&out.face(f, 3), fm.x);
                    Kokkos::atomic_add(&out.face(f, 4), fm.y);
                    Kokkos::atomic_add(&out.face(f, 5), fm.z);
                    Kokkos::atomic_add(&out.face(f, 6), w1 + w2);
                }
                // Pyramids over the two fan triangles from each generator: volume A . u / 6 each side, centroid
                // (apex + three corners) / 4.
                const double v1 = w1 / 6, v2 = w2 / 6;
                const Vec3 b = P[kb];
                volume[ka] += v1 + v2;
                volume[kb] += v1 + v2;
                moment[ka] = moment[ka] + (g1 * 3 - a * 3) * (v1 / 4) + (g2 * 3 - a * 3) * (v2 / 4);
                moment[kb] = moment[kb] + (g1 * 3 - b * 3) * (v1 / 4) + (g2 * 3 - b * 3) * (v2 / 4);
            }
            for (int k = 0; k < 4; ++k) {
                Kokkos::atomic_add(&out.cell(v[k], 0), volume[k]);
                Kokkos::atomic_add(&out.cell(v[k], 1), moment[k].x);
                Kokkos::atomic_add(&out.cell(v[k], 2), moment[k].y);
                Kokkos::atomic_add(&out.cell(v[k], 3), moment[k].z);
            }
        });
}

}  // namespace tet_pass
