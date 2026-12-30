#pragma once

#include "exact_predicates.hpp"

#include <Kokkos_Core.hpp>
#include <mpi.h>

#include <array>
#include <cstdint>
#include <set>
#include <vector>

// The domains of the ranks: the periodic box cut into one brick per rank by recursive bisection (a k-d tree), on the
// integer grid of the exact predicates, so a particle's rank is decided by integers and every rank decides alike.
// Used by: voronoi::DistributedMesh.
namespace voronoi::distributed {

using i64 = exact_predicates::i64;

// The tree: node 0 is the root (none with one rank); a child below zero is the leaf of rank -1 - child. Particles with
// grid coordinate below `cut` along `axis` go left. lo/hi are every rank's brick, [lo, hi) in grid steps.
// Used by: DistributedMeshN (owner of a particle, ranks a ghost layer overlaps).
template <class MemorySpace, int D = 3>
struct Tree {
    static_assert(D == 2 || D == 3, "voronoi::distributed::Tree: 2 or 3 dimensions");
    int ranks = 0;
    std::vector<int> axis, cut, left, right;
    std::vector<std::array<i64, D>> lo, hi;
    Kokkos::View<int* [4], Kokkos::LayoutRight, MemorySpace> nodes;  // axis, cut, left, right, for kernels

    // The ranks whose bricks meet the box [from, from + extent) taken periodically (period steps per axis), into `out`.
    void overlapping(const i64* from, const i64* extent, const i64* period, std::set<int>& out) const {
        // Per axis one interval, or two where it wraps.
        i64 a[3][2] = {{0, 0}, {0, 0}, {0, 0}}, b[3][2] = {{0, 0}, {0, 0}, {0, 0}};
        int pieces[3] = {1, 1, 1};
        for (int d = 0; d < D; ++d) {
            const i64 s = ((from[d] % period[d]) + period[d]) % period[d];
            if (extent[d] >= period[d]) {
                a[d][0] = 0, b[d][0] = period[d], pieces[d] = 1;
            } else if (s + extent[d] <= period[d]) {
                a[d][0] = s, b[d][0] = s + extent[d], pieces[d] = 1;
            } else {
                a[d][0] = s, b[d][0] = period[d];
                a[d][1] = 0, b[d][1] = s + extent[d] - period[d], pieces[d] = 2;
            }
        }
        for (int x = 0; x < pieces[0]; ++x)
            for (int y = 0; y < pieces[1]; ++y)
                for (int z = 0; z < pieces[2]; ++z) {
                    const i64 qa[3] = {a[0][x], a[1][y], a[2][z]}, qb[3] = {b[0][x], b[1][y], b[2][z]};
                    descend(ranks > 1 ? 0 : -1, qa, qb, out);
                }
    }

private:
    void descend(int node, const i64* qa, const i64* qb, std::set<int>& out) const {
        if (node < 0) {
            out.insert(-1 - node);
            return;
        }
        if (qa[axis[node]] < cut[node]) descend(left[node], qa, qb, out);
        if (qb[axis[node]] > cut[node]) descend(right[node], qa, qb, out);
    }
};

// The rank whose brick holds grid point k (D coordinates), from the tree's node rows. Used by: migration.
template <class Nodes>
KOKKOS_INLINE_FUNCTION int owner(const Nodes& nodes, bool single, const int* k) {
    int node = single ? -1 : 0;
    while (node >= 0) node = k[nodes(node, 0)] < nodes(node, 1) ? nodes(node, 2) : nodes(node, 3);
    return -1 - node;
}

// Cuts the box of `period` steps per axis into one brick per rank of `comm`, each holding about the same number of
// the particles k(i, 0..D-1), i < n (grid steps; every rank passes its own). A node of ranks [r0, r1) is cut across its
// longest side where the left part holds its share (r1 - r0) / 2 of r1 - r0 of the node's particles; the cut is found
// by counting particles in 64 bins of a bracket that narrows 64 times a round, summed over the ranks, for all nodes of
// a level at once: 5 rounds a level on the 2^30 grid, log2(ranks) levels, each round one pass over the particles and
// one MPI_Allreduce of 64 counts per open node. Nothing is gathered on one rank.
// Used by: DistributedMeshN (first update, and when the ranks' loads have drifted apart).
template <int D = 3, class ExecSpace, class K>
Tree<typename ExecSpace::memory_space, D> bisect(MPI_Comm comm, const ExecSpace& exec, const K& k, int n,
                                                 const i64* period) {
    using Memory = typename ExecSpace::memory_space;
    constexpr int bins = 64;
    Tree<Memory, D> tree;
    MPI_Comm_size(comm, &tree.ranks);
    tree.lo.resize(tree.ranks);
    tree.hi.resize(tree.ranks);
    struct Open {
        int r0, r1, node, axis;
        std::array<i64, D> lo, hi;
        long long count, target, below, upto;
        i64 a, b;
    };
    long long local = n, total = 0;
    MPI_Allreduce(&local, &total, 1, MPI_LONG_LONG, MPI_SUM, comm);
    std::array<i64, D> zeros{}, whole{};
    for (int d = 0; d < D; ++d) whole[d] = period[d];
    std::vector<Open> open;
    if (tree.ranks == 1) {
        tree.lo[0] = zeros;
        tree.hi[0] = whole;
    } else {
        open.push_back({0, tree.ranks, 0, 0, zeros, whole, total, 0, 0, 0, 0, 0});
        tree.axis.push_back(0), tree.cut.push_back(0), tree.left.push_back(0), tree.right.push_back(0);
    }
    Kokkos::View<int*, Memory> part("domain_part", n);  // the open node of each particle, -1 once in a leaf
    while (!open.empty()) {
        const int count = static_cast<int>(open.size());
        for (Open& o : open) {
            o.axis = 0;
            for (int d = 1; d < D; ++d)
                if (o.hi[d] - o.lo[d] > o.hi[o.axis] - o.lo[o.axis]) o.axis = d;
            const int half = (o.r1 - o.r0) / 2;
            o.target = static_cast<long long>(static_cast<exact_predicates::i128>(o.count) * half / (o.r1 - o.r0));
            o.a = o.lo[o.axis], o.b = o.hi[o.axis];
            o.below = 0, o.upto = o.count;
        }
        Kokkos::View<long long* [3], Memory> bracket("domain_bracket", count);  // a, b, axis
        Kokkos::View<long long**, Kokkos::LayoutRight, Memory> histogram("domain_histogram", count, bins);
        auto bracket_host = Kokkos::create_mirror_view(bracket);
        auto histogram_host = Kokkos::create_mirror_view(histogram);
        std::vector<long long> summed(static_cast<std::size_t>(count) * bins);
        for (;;) {
            bool wide = false;
            for (int o = 0; o < count; ++o) {
                bracket_host(o, 0) = open[o].a, bracket_host(o, 1) = open[o].b, bracket_host(o, 2) = open[o].axis;
                wide = wide || open[o].b - open[o].a > 1;
            }
            if (!wide) break;
            Kokkos::deep_copy(bracket, bracket_host);
            Kokkos::deep_copy(histogram, 0);
            Kokkos::parallel_for(
                "distributed::histogram", Kokkos::RangePolicy<ExecSpace>(exec, 0, n), KOKKOS_LAMBDA(int i) {
                    const int o = part(i);
                    if (o < 0) return;
                    const long long a = bracket(o, 0), b = bracket(o, 1), c = k(i, static_cast<int>(bracket(o, 2)));
                    if (c < a || c >= b) return;
                    const long long width = b - a, used = width < bins ? width : bins;
                    long long j = (c - a) * used / width;  // bin j is [a + width j / used, a + width (j + 1) / used)
                    while (j + 1 < used && a + width * (j + 1) / used <= c) ++j;
                    while (j > 0 && a + width * j / used > c) --j;
                    Kokkos::atomic_add(&histogram(o, static_cast<int>(j)), 1LL);
                });
            Kokkos::deep_copy(histogram_host, histogram);
            MPI_Allreduce(histogram_host.data(), summed.data(), count * bins, MPI_LONG_LONG, MPI_SUM, comm);
            for (int o = 0; o < count; ++o) {
                Open& node = open[o];
                const i64 width = node.b - node.a, used = width < bins ? width : bins;
                if (width <= 1) continue;
                // The last bin edge with no more than the target below it.
                long long below = node.below;
                int j = 0;
                while (j + 1 < used && below + summed[static_cast<std::size_t>(o) * bins + j] <= node.target)
                    below += summed[static_cast<std::size_t>(o) * bins + j++];
                node.upto = below + summed[static_cast<std::size_t>(o) * bins + j];
                node.below = below;
                const i64 a = node.a;
                node.a = a + width * j / used;
                node.b = a + width * (j + 1) / used;
            }
        }
        // The cut of each open node, its children, and the particles' next nodes.
        std::vector<Open> next;
        Kokkos::View<int* [4], Memory> step("domain_step", count);  // axis, cut, left part, right part
        auto step_host = Kokkos::create_mirror_view(step);
        for (int o = 0; o < count; ++o) {
            Open& node = open[o];
            const bool low = node.target - node.below <= node.upto - node.target;
            i64 cut = low ? node.a : node.b;
            long long left = low ? node.below : node.upto;
            // Both parts keep a step of the side: the bracket is one step wide, so the other end is the cut then.
            if (cut <= node.lo[node.axis]) cut = node.b, left = node.upto;
            if (cut >= node.hi[node.axis]) cut = node.a, left = node.below;
            const int middle = node.r0 + (node.r1 - node.r0) / 2;
            tree.axis[node.node] = node.axis;
            tree.cut[node.node] = static_cast<int>(cut);
            step_host(o, 0) = node.axis, step_host(o, 1) = static_cast<int>(cut);
            for (int side = 0; side < 2; ++side) {
                const int r0 = side ? middle : node.r0, r1 = side ? node.r1 : middle;
                std::array<i64, D> lo = node.lo, hi = node.hi;
                (side ? lo : hi)[node.axis] = cut;
                int child, part_of;
                if (r1 - r0 == 1) {
                    child = -1 - r0, part_of = -1;
                    tree.lo[r0] = lo, tree.hi[r0] = hi;
                } else {
                    child = static_cast<int>(tree.axis.size());
                    part_of = static_cast<int>(next.size());
                    tree.axis.push_back(0), tree.cut.push_back(0), tree.left.push_back(0), tree.right.push_back(0);
                    next.push_back({r0, r1, child, 0, lo, hi, side ? node.count - left : left, 0, 0, 0, 0, 0});
                }
                (side ? tree.right : tree.left)[node.node] = child;
                step_host(o, 2 + side) = part_of;
            }
        }
        Kokkos::deep_copy(step, step_host);
        Kokkos::parallel_for(
            "distributed::descend", Kokkos::RangePolicy<ExecSpace>(exec, 0, n), KOKKOS_LAMBDA(int i) {
                const int o = part(i);
                if (o >= 0) part(i) = k(i, step(o, 0)) < step(o, 1) ? step(o, 2) : step(o, 3);
            });
        open = std::move(next);
    }
    const int nodes = static_cast<int>(tree.axis.size());
    tree.nodes = Kokkos::View<int* [4], Kokkos::LayoutRight, Memory>("domain_nodes", nodes);
    auto rows = Kokkos::create_mirror_view(tree.nodes);
    for (int i = 0; i < nodes; ++i)
        rows(i, 0) = tree.axis[i], rows(i, 1) = tree.cut[i], rows(i, 2) = tree.left[i], rows(i, 3) = tree.right[i];
    Kokkos::deep_copy(tree.nodes, rows);
    return tree;
}

}  // namespace voronoi::distributed
